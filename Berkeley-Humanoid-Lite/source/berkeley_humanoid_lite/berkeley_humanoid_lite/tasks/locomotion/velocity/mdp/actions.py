"""Joint position action with an obs->actuation delay (real robot: Arduino SLCAN loop, ~40 ms).

Action a_k is computed from the observation at t_k and only reaches the motors at t_k + D.
D is sampled per environment at every reset, in physics steps, from ``delay_range_steps``
(inclusive). D may exceed one policy step (decimation); older actions are kept in a history buffer.
At physics sub-step s of policy step k the applied target is a_{k - ceil((D - s) / decimation)}
(or a_k once s >= D). Before the first actions after a reset, the default joint positions are held.

Optional joint friction (``joint_friction_range``, Nm): Coulomb friction -F*tanh(qd/v0) added as a
feed-forward effort on the same joints (implicit PD passes joint efforts through). F is sampled per
env and joint at every reset. Real legs measured ~0.5-0.8 Nm (hanging step tests, 2026-11-29).

Optional motor torque lag (``motor_lag_range_s``, 2026-12-04): the PD torque is computed here (explicit,
every physics step) and passed through a first-order lag tau sampled per env at reset, then clipped and
applied as joint effort. The actuator's implicit stiffness/damping must be 0 for these joints.
Real-log fit (sim_real_replica, scripts/sim2sim/fit_real_stand.py): ~30 ms reproduces the real 5 Hz
pitch bobbing (onset, frequency, joint/target ratio). A lag on the position target or on the kp term
only does NOT reproduce it, so the whole PD torque is lagged. Stable at sim.dt 5 ms for tau >= 10 ms.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg
from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


class DelayedJointPositionAction(JointPositionAction):
    cfg: "DelayedJointPositionActionCfg"

    def __init__(self, cfg: "DelayedJointPositionActionCfg", env: "ManagerBasedEnv"):
        super().__init__(cfg, env)
        self._decimation = env.cfg.decimation
        lo, hi = cfg.delay_range_steps
        assert 0 <= lo <= hi
        self._hist_len = math.ceil(hi / self._decimation) + 1
        # history[:, 0] = newest processed action
        self._history = self._default_targets().unsqueeze(1).repeat(1, self._hist_len, 1)
        self._delay = torch.randint(lo, hi + 1, (self.num_envs,), device=self.device)
        self._substep = 0
        self._friction = torch.zeros(self.num_envs, len(self._joint_ids) if not isinstance(self._joint_ids, slice)
                                     else self._asset.num_joints, device=self.device)
        self._sample_friction(slice(None))
        # calibration error: the motor reports q + cal_offset and tracks targets in that frame,
        # so the true target is (processed action - cal_offset). Sampled per env/joint at reset.
        self._cal_offset = torch.zeros_like(self._friction)
        self._sample_cal_offset(slice(None))
        # explicit PD + torque lag
        self._physics_dt = env.cfg.sim.dt
        self._tq = torch.zeros_like(self._friction)
        self._lag_alpha = torch.ones(self.num_envs, 1, device=self.device)
        self._kp_s = torch.ones_like(self._friction)
        self._kd_s = torch.ones_like(self._friction)
        self._sample_lag(slice(None))
        # raw action history for the smoothness (2nd difference) penalty: [:, 0] = a_t, 1 = a_t-1, 2 = a_t-2
        self._raw_hist = torch.zeros(self.num_envs, 3, self._friction.shape[1], device=self.device)
        self._raw_valid = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

    @property
    def action_second_diff(self) -> torch.Tensor:
        """a_t - 2 a_t-1 + a_t-2 (raw policy output); 0 until 3 actions exist after a reset."""
        d = self._raw_hist[:, 0] - 2 * self._raw_hist[:, 1] + self._raw_hist[:, 2]
        return d * (self._raw_valid >= 3).unsqueeze(1)

    def _sample_lag(self, env_ids):
        if self.cfg.motor_lag_range_s is None:
            return
        n = self.num_envs if isinstance(env_ids, slice) else len(env_ids)
        lo, hi = self.cfg.motor_lag_range_s
        tau = lo + (hi - lo) * torch.rand(n, 1, device=self.device)
        self._lag_alpha[env_ids] = 1.0 - torch.exp(-self._physics_dt / tau)
        g0, g1 = self.cfg.pd_gain_scale_range
        self._kp_s[env_ids] = g0 + (g1 - g0) * torch.rand(n, self._kp_s.shape[1], device=self.device)
        self._kd_s[env_ids] = g0 + (g1 - g0) * torch.rand(n, self._kd_s.shape[1], device=self.device)
        self._tq[env_ids] = 0.0

    def _sample_cal_offset(self, env_ids):
        if not self.cfg.cal_offset_range:
            return
        n = self.num_envs if isinstance(env_ids, slice) else len(env_ids)
        r = self.cfg.cal_offset_range
        self._cal_offset[env_ids] = (2 * torch.rand(n, self._cal_offset.shape[1], device=self.device) - 1) * r

    @property
    def cal_offset(self) -> torch.Tensor:
        return self._cal_offset

    def _sample_friction(self, env_ids):
        if self.cfg.joint_friction_range is None:
            return
        lo, hi = self.cfg.joint_friction_range
        n = self.num_envs if isinstance(env_ids, slice) else len(env_ids)
        self._friction[env_ids] = lo + (hi - lo) * torch.rand(n, self._friction.shape[1], device=self.device)

    def _default_targets(self) -> torch.Tensor:
        return self._asset.data.default_joint_pos[:, self._joint_ids].clone()

    def process_actions(self, actions: torch.Tensor):
        super().process_actions(actions)
        self._raw_hist = torch.roll(self._raw_hist, shifts=1, dims=1)
        self._raw_hist[:, 0] = self._raw_actions
        self._raw_valid = torch.clamp(self._raw_valid + 1, max=3)
        self._history = torch.roll(self._history, shifts=1, dims=1)
        self._history[:, 0] = self._processed_actions
        self._substep = 0

    def apply_actions(self):
        s = self._substep
        age = torch.clamp(torch.div(self._delay - s + self._decimation - 1, self._decimation, rounding_mode="floor"), min=0)
        age = torch.clamp(age, max=self._hist_len - 1)
        idx = age.view(-1, 1, 1).expand(-1, 1, self._history.shape[-1])
        target = torch.gather(self._history, 1, idx).squeeze(1) - self._cal_offset
        self._asset.set_joint_position_target(target, joint_ids=self._joint_ids)
        if self.cfg.motor_lag_range_s is not None:
            q = self._asset.data.joint_pos[:, self._joint_ids]
            qd = self._asset.data.joint_vel[:, self._joint_ids]
            tq = self.cfg.pd_kp * self._kp_s * (target - q) - self.cfg.pd_kd * self._kd_s * qd
            lim = self.cfg.pd_effort_limit
            tq = torch.clamp(tq, -lim, lim)
            self._tq += self._lag_alpha * (tq - self._tq)
            eff = self._tq
            if self.cfg.joint_friction_range is not None:
                eff = eff - self._friction * torch.tanh(qd / self.cfg.friction_vel_scale)
            self._asset.set_joint_effort_target(eff, joint_ids=self._joint_ids)
        elif self.cfg.joint_friction_range is not None:
            qd = self._asset.data.joint_vel[:, self._joint_ids]
            self._asset.set_joint_effort_target(-self._friction * torch.tanh(qd / self.cfg.friction_vel_scale),
                                                joint_ids=self._joint_ids)
        self._substep += 1

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        super().reset(env_ids)
        if env_ids is None:
            env_ids = slice(None)
        self._history[env_ids] = self._default_targets()[env_ids].unsqueeze(1)
        lo, hi = self.cfg.delay_range_steps
        n = self.num_envs if isinstance(env_ids, slice) else len(env_ids)
        self._delay[env_ids] = torch.randint(lo, hi + 1, (n,), device=self.device)
        self._sample_friction(env_ids)
        self._sample_cal_offset(env_ids)
        self._sample_lag(env_ids)
        self._raw_hist[env_ids] = 0.0
        self._raw_valid[env_ids] = 0


@configclass
class DelayedJointPositionActionCfg(JointPositionActionCfg):
    class_type: type = DelayedJointPositionAction
    delay_range_steps: tuple[int, int] = (4, 10)
    """Obs->actuation delay range in physics steps (inclusive)."""
    joint_friction_range: tuple[float, float] | None = None
    """Coulomb joint friction range in Nm (sampled per env/joint at reset). None = off."""
    friction_vel_scale: float = 0.05
    """Velocity (rad/s) of the tanh smoothing of the friction sign."""
    cal_offset_range: float = 0.0
    """Joint calibration error, uniform +-range rad per env/joint (resampled at reset). Use together with the
    observation term ``joint_pos_rel_cal`` so the policy sees q + offset. 0 = off."""
    motor_lag_range_s: tuple[float, float] | None = None
    """First-order torque lag range [s] of the explicit PD (sampled per env at reset). None = implicit PD."""
    pd_kp: float = 20.0
    pd_kd: float = 2.0
    pd_effort_limit: float = 10.0
    pd_gain_scale_range: tuple[float, float] = (0.8, 1.2)
    """Per env/joint scale of kp and kd (replaces randomize_actuator_gains, which acts on the implicit gains)."""

