from __future__ import annotations

import torch
from typing import TYPE_CHECKING, Literal

from isaaclab.assets import Articulation
from isaaclab.envs.mdp.events import _randomize_prop_by_op
from isaaclab.managers import SceneEntityCfg
import isaaclab.utils.math as math_utils

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def randomize_joint_default_pos(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    pos_distribution_params: tuple[float, float] | None = None,
    operation: Literal["add", "scale", "abs"] = "abs",
    distribution: Literal["uniform", "log_uniform", "gaussian"] = "uniform",
):
    """
    Randomize the joint default positions which may be different from URDF due to calibration errors.
    """
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]

    # resolve environment ids
    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device=asset.device)

    # resolve joint indices
    if asset_cfg.joint_ids == slice(None):
        joint_ids = slice(None)  # for optimization purposes
    else:
        joint_ids = torch.tensor(asset_cfg.joint_ids, dtype=torch.int, device=asset.device)

    if pos_distribution_params is not None:
        pos = asset.data.default_joint_pos.to(asset.device).clone()
        pos = _randomize_prop_by_op(
            pos, pos_distribution_params, env_ids, joint_ids, operation=operation, distribution=distribution
        )[env_ids][:, joint_ids]

        if env_ids != slice(None) and joint_ids != slice(None):
            env_ids = env_ids[:, None]
        asset.data.default_joint_pos[env_ids, joint_ids] = pos


def randomize_actuator_torque_constant(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    torque_constant_params: tuple[float, float] | None = None,
    operation: Literal["add", "scale", "abs"] = "abs",
    distribution: Literal["uniform", "log_uniform", "gaussian"] = "uniform",
):
    """
    Randomize the friction parameters used in joint friction model.
    """
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]

    # resolve environment ids
    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device=asset.device)

    # resolve joint indices
    if asset_cfg.joint_ids == slice(None):
        joint_ids = slice(None)  # for optimization purposes
    else:
        joint_ids = torch.tensor(asset_cfg.joint_ids, dtype=torch.int, device=asset.device)

    # sample joint properties from the given ranges and set into the physics simulation
    # -- friction
    if torque_constant_params is not None:
        for actuator in asset.actuators.values():
            actuator_joint_ids = [joint_id in joint_ids for joint_id in actuator.joint_indices]
            if sum(actuator_joint_ids) > 0:
                stiffness = actuator.stiffness.to(asset.device).clone()
                damping = actuator.damping.to(asset.device).clone()
                scale = _randomize_prop_by_op(
                    torch.ones_like(stiffness, device=asset.device),
                    torque_constant_params,
                    env_ids,
                    actuator_joint_ids,
                    operation=operation,
                    distribution=distribution,
                )
                stiffness[env_ids[:, None], actuator_joint_ids] *= scale[env_ids[:, None], actuator_joint_ids]
                damping[env_ids[:, None], actuator_joint_ids] *= scale[env_ids[:, None], actuator_joint_ids]

                asset.write_joint_stiffness_to_sim(stiffness, joint_ids=actuator.joint_indices, env_ids=env_ids)
                asset.write_joint_damping_to_sim(damping, joint_ids=actuator.joint_indices, env_ids=env_ids)


def calm_start(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    fraction: float = 0.5,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    """Reset a random `fraction` of the given envs to a calm, upright start: default joint pose, zero joint and
    base velocities (base position/yaw from the previous reset terms are kept, roll/pitch removed).
    Matches how the real robot starts ('i' then 'p'); the default resets never produce this state, and policies
    learned a strong 'recovery kick' at every episode start (2026-11-30)."""
    asset: Articulation = env.scene[asset_cfg.name]
    if env_ids is None or len(env_ids) == 0:
        return
    pick = env_ids[torch.rand(len(env_ids), device=env_ids.device) < fraction]
    if len(pick) == 0:
        return
    jp = asset.data.default_joint_pos[pick].clone()
    jv = torch.zeros_like(jp)
    asset.write_joint_state_to_sim(jp, jv, env_ids=pick)
    root = asset.data.root_state_w[pick].clone()
    yaw = math_utils.euler_xyz_from_quat(root[:, 3:7])[2]
    zeros = torch.zeros_like(yaw)
    root[:, 3:7] = math_utils.quat_from_euler_xyz(zeros, zeros, yaw)
    root[:, 7:13] = 0.0
    asset.write_root_pose_to_sim(root[:, 0:7], env_ids=pick)
    asset.write_root_velocity_to_sim(root[:, 7:13], env_ids=pick)


def randomize_imu_tilt(env, env_ids, max_tilt_rad: float = 0.087, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    """Per-env fixed IMU mounting error: roll and pitch uniform +-max_tilt_rad (read by observations.*_tilt)."""
    from .observations import _imu_mount
    asset = env.scene[asset_cfg.name]
    q = _imu_mount(env, asset)
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=asset.device)
    n = len(env_ids)
    roll = (2 * torch.rand(n, device=asset.device) - 1) * max_tilt_rad
    pitch = (2 * torch.rand(n, device=asset.device) - 1) * max_tilt_rad
    q[env_ids] = math_utils.quat_from_euler_xyz(roll, pitch, torch.zeros_like(roll))


def randomize_leg_mass_per_side(env, env_ids, scale_range: tuple[float, float] = (0.6, 1.1),
                                asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    """Scale the mass (and inertia) of all bodies of each leg by one factor per env and side (startup).

    2026-12-04: the real robot has parts missing on the right leg (sim fit: right leg ~1.5 kg lighter =
    scale ~0.63), so the left/right mass balance is randomized as a whole leg, not per body.
    """
    asset = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device="cpu")
    else:
        env_ids = env_ids.cpu()
    masses = asset.root_physx_view.get_masses()
    inertias = asset.root_physx_view.get_inertias()
    for pattern in ("leg_left_.*", "leg_right_.*"):
        ids, _ = asset.find_bodies(pattern)
        ids = torch.tensor(ids, dtype=torch.long)
        f = scale_range[0] + (scale_range[1] - scale_range[0]) * torch.rand(len(env_ids), 1)
        masses[env_ids[:, None], ids] = asset.data.default_mass[env_ids[:, None], ids] * f
        inertias[env_ids[:, None], ids] = asset.data.default_inertia[env_ids[:, None], ids] * f[..., None]
    asset.root_physx_view.set_masses(masses, env_ids)
    asset.root_physx_view.set_inertias(inertias, env_ids)
