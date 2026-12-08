"""Humanoid (with arms) / legs-only policy / real-robot actuation delay.

Differences from config/humanoid (22-joint policy):
  * actions + joint obs: 12 leg joints only (same interface as checkpoints/policy_humanoid_legs.onnx:
    obs 45 = cmd 3, ang_vel 3, gravity 3, leg pos 12, leg vel 12, last action 12; act 12)
  * arms: not driven by the policy. Held at 0 by their actuator, with stiffness randomized down to 0
    because on the real robot build/main does not drive the arm motors (they hang free).
  * actions reach the motors 30-50 ms after the observation (real: ~40 ms, Arduino SLCAN loop),
    see mdp/actions.py. sim dt 5 ms -> 6..10 physics steps.

Real-robot control parameters (source/berkeley_humanoid_lite_lowlevel, build/main + Recoil firmware):
  * policy / control period 0.04 s (control_dt = policy_dt = 0.04) -> decimation 8 x sim.dt 0.005
  * leg PD kp 20 Nm/rad, kd 2 Nms/rad, torque limit 6 Nm (written to every motor at startup)
  * arm PD (training hold) kp 10, kd 2, limit 4; real arms are not driven -> stiffness randomized to ~0
  * firmware PD runs at 2 kHz with a 3 ms torque EMA; this is closer to PhysX's implicit PD than to an
    explicit PD evaluated every 5 ms, so the implicit actuator is kept (sim2sim ablation: no effect).
"""

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

import berkeley_humanoid_lite.tasks.locomotion.velocity.mdp as mdp
from berkeley_humanoid_lite.tasks.locomotion.velocity.config.humanoid.env_cfg import BerkeleyHumanoidLiteEnvCfg
from berkeley_humanoid_lite_assets.robots.berkeley_humanoid_lite import (
    HUMANOID_LITE_ARM_JOINTS,
    HUMANOID_LITE_LEG_JOINTS,
)

DELAY_RANGE_STEPS = (6, 10)  # x sim.dt 5 ms = 30..50 ms (real ~40 ms)

# values used on the real robot (configs/policy_humanoid_legs.yaml of the lowlevel package)
REAL_CONTROL_DT = 0.04
REAL_LEG_KP, REAL_LEG_KD = 20.0, 2.0
# run 5 (2026-11-29): 6 -> 10 Nm (hardware: MJCF forcerange 20, driver current limit ~27 Nm); real config updated too
REAL_LEG_TORQUE_LIMIT = 10.0
# measured on the real legs (hanging step tests): ~0.5-0.8 Nm Coulomb friction
JOINT_FRICTION_RANGE = (0.3, 1.0)


@configclass
class HumanoidLegsDelayEnvCfg(BerkeleyHumanoidLiteEnvCfg):

    def __post_init__(self):
        super().__post_init__()

        # real-robot control timing and motor gains
        assert abs(self.sim.dt * self.decimation - REAL_CONTROL_DT) < 1e-9
        for name in ("legs", "ankles"):
            act = self.scene.robot.actuators[name]
            act.stiffness, act.damping, act.effort_limit = REAL_LEG_KP, REAL_LEG_KD, REAL_LEG_TORQUE_LIMIT

        # camera for training videos: follow robot of env 0
        self.viewer.origin_type = "asset_root"
        self.viewer.asset_name = "robot"
        self.viewer.env_index = 0
        self.viewer.eye = (1.8, 1.8, 0.9)
        self.viewer.lookat = (0.0, 0.0, 0.4)

        legs = SceneEntityCfg("robot", joint_names=HUMANOID_LITE_LEG_JOINTS, preserve_order=True)

        self.actions.joint_pos = mdp.DelayedJointPositionActionCfg(
            asset_name="robot",
            joint_names=HUMANOID_LITE_LEG_JOINTS,
            scale=0.25,
            preserve_order=True,
            use_default_offset=True,
            delay_range_steps=DELAY_RANGE_STEPS,
            joint_friction_range=JOINT_FRICTION_RANGE,
        )

        for group in (self.observations.policy, self.observations.critic):
            group.joint_pos.params = {"asset_cfg": legs}
            group.joint_vel.params = {"asset_cfg": legs}

        # arms are not controllable by this policy -> no deviation penalty
        self.rewards.joint_deviation_shoulder = None
        self.rewards.joint_deviation_elbow = None

        # run 1 (-0.001) jittered strongly at the policy rate; run 2 (-0.01) stopped walking -> in between
        self.rewards.action_rate_l2.weight = -0.003

        # arms: from held (kp 10) down to free-hanging
        self.events.arm_gains = EventTerm(
            func=mdp.randomize_actuator_gains,
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=HUMANOID_LITE_ARM_JOINTS),
                "stiffness_distribution_params": (0.01, 1.0),
                "damping_distribution_params": (0.25, 1.0),
                "operation": "scale",
            },
            mode="startup",
        )


# === Low-latency variant (2026-11-30) ===============================================================
# build/main now exchanges CAN in batches (3 pairs, ~14 ms for 12 motors) and applies the policy reply right
# away: obs -> targets applied ~2-17 ms (first batch ~2-9 ms, second ~9-17 ms). The original official policy
# stays calm in this regime (sim2sim) but on the real robot the knees hit the 6 Nm limit almost every step
# (robot likely heavier than the 16.3 kg model). Changes vs the 40 ms task:
LOWLAT_DELAY_RANGE_STEPS = (0, 4)          # x 5 ms = 0..20 ms
LOWLAT_TORQUE_LIMIT = 10.0                 # real config raised to 10 Nm together with this policy
LOWLAT_BASE_MASS_ADD = (-1.0, 4.0)         # kg added to the torso (real robot heavier than the model)
LOWLAT_CALM_START_FRACTION = 0.5


@configclass
class HumanoidLegsLowLatEnvCfg(HumanoidLegsDelayEnvCfg):

    def __post_init__(self):
        super().__post_init__()
        for name in ("legs", "ankles"):
            self.scene.robot.actuators[name].effort_limit = LOWLAT_TORQUE_LIMIT
        self.actions.joint_pos.delay_range_steps = LOWLAT_DELAY_RANGE_STEPS
        self.events.add_base_mass.params["mass_distribution_params"] = LOWLAT_BASE_MASS_ADD
        self.events.calm_start = EventTerm(
            func=mdp.calm_start,
            params={"fraction": LOWLAT_CALM_START_FRACTION},
            mode="reset",
        )


# === Standing variant (2026-11-30) =================================================================
# The low-latency policy walks well but fidgets when commanded to stand: the official command config gives
# a zero command to only 2 % of envs, so standing is barely trained. Fine-tune from it with:
#   * 25 % standing envs
#   * stand_still_calm penalty: leg joint motion while commanded to stand, gated by a calm base, so steps
#     taken to recover from a disturbance stay free
#   * random pushes (were disabled in the official config) so the policy must still learn to recover
STAND_REL_STANDING_ENVS = 0.25
STAND_STILL_WEIGHT = -0.05
STAND_PUSH_VEL = 0.3          # m/s (0.5 m/s is too much for a 0.4 m-leg robot)
STAND_PUSH_INTERVAL_S = (6.0, 12.0)


@configclass
class HumanoidLegsStandEnvCfg(HumanoidLegsLowLatEnvCfg):

    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.rel_standing_envs = STAND_REL_STANDING_ENVS
        self.rewards.stand_still_calm = RewTerm(
            func=mdp.stand_still_calm,
            weight=STAND_STILL_WEIGHT,
            params={
                "command_name": "base_velocity",
                "asset_cfg": SceneEntityCfg("robot", joint_names=HUMANOID_LITE_LEG_JOINTS, preserve_order=True),
            },
        )
        self.events.push_robot = EventTerm(
            func=mdp.push_by_setting_velocity,
            params={"velocity_range": {"x": (-STAND_PUSH_VEL, STAND_PUSH_VEL), "y": (-STAND_PUSH_VEL, STAND_PUSH_VEL)}},
            mode="interval",
            interval_range_s=STAND_PUSH_INTERVAL_S,
        )


# === History + sensor-bias variant (2026-11-30) ====================================================
# Real-replica sensitivity sweep (official policy, batched timing): standing breaks with a joint calibration
# error of +-3..8 deg, an IMU mounting tilt of ~5 deg or a constant ~10 N pull (cables); mass/COM/friction
# had no effect. These are constant biases -> randomize them and give the policy an observation history
# (10 frames = 0.4 s) so it can infer them. Warm-started from the official policy (history weights = 0).
HIST_LEN = 10
HIST_CAL_OFFSET = 0.10        # rad (~6 deg) per leg joint
HIST_IMU_TILT = 0.087         # rad (5 deg) roll and pitch
HIST_EXT_FORCE = 10.0         # N, constant on the torso, resampled at reset


@configclass
class HumanoidLegsHistEnvCfg(HumanoidLegsStandEnvCfg):

    def __post_init__(self):
        super().__post_init__()
        legs = SceneEntityCfg("robot", joint_names=HUMANOID_LITE_LEG_JOINTS, preserve_order=True)
        self.actions.joint_pos.cal_offset_range = HIST_CAL_OFFSET
        pol = self.observations.policy
        pol.base_ang_vel = ObsTerm(func=mdp.base_ang_vel_tilt, noise=Unoise(n_min=-0.3, n_max=0.3))
        pol.projected_gravity = ObsTerm(func=mdp.projected_gravity_tilt, noise=Unoise(n_min=-0.05, n_max=0.05))
        pol.joint_pos = ObsTerm(func=mdp.joint_pos_rel_cal, params={"asset_cfg": legs},
                                noise=Unoise(n_min=-0.05, n_max=0.05))
        pol.history_length = HIST_LEN
        pol.flatten_history_dim = True
        self.events.imu_tilt = EventTerm(func=mdp.randomize_imu_tilt, params={"max_tilt_rad": HIST_IMU_TILT},
                                         mode="reset")
        self.events.base_external_force_torque.params["force_range"] = (-HIST_EXT_FORCE, HIST_EXT_FORCE)


# === Motor-lag variant (2026-12-04) ================================================================
# Real test 2026-12-03 (upright start): the hist policy stood, then bobbed in pitch at ~5.4 Hz. Sim fit to
# the real log (scripts/sim2sim/fit_real_stand.py): IMU mount error (-3, +5 deg), right leg ~1.5 kg lighter,
# torso COM +3/+3 cm, and a ~30 ms first-order lag of the motor torque reproduce it; the hist policy then
# oscillates and the official one falls. Training had no such lag (implicit PD). Fine-tune from hist with:
#   * explicit PD (kp 20, kd 2, +-20 %) with a torque lag of 10..50 ms (mdp/actions.py)
#   * whole-leg mass scale per side 0.6..1.1, torso COM +-4 cm (x: -2..+5 cm)
#   * IMU mount tilt +-7 deg (fit needed +5 deg pitch, at the edge of the old +-5 deg)
#   * stand_still_calm also gated by base tilt (3 deg): leaning is not calm, stepping is free
LAG_RANGE_S = (0.020, 0.070)  # 2026-12-06: was (0.010, 0.050); real robot still oscillated at 6 Hz when walking
LAG_LEG_MASS_SCALE = (0.6, 1.1)
LAG_COM_RANGE = {"x": (-0.02, 0.05), "y": (-0.04, 0.04), "z": (-0.02, 0.04)}
LAG_IMU_TILT = 0.035  # 2026-12-06: was 0.12 (+-7 deg) -> policy ignored a real 5-10 deg lean; IMU zero is now trimmed live on the robot page
LAG_CALM_TILT = 0.05
LAG_SMOOTH_WEIGHT = -0.005  # action_smoothness_l2 (2nd difference), 2026-12-06


@configclass
class HumanoidLegsLagEnvCfg(HumanoidLegsHistEnvCfg):

    def __post_init__(self):
        super().__post_init__()
        for name in ("legs", "ankles"):
            act = self.scene.robot.actuators[name]
            act.stiffness, act.damping = 0.0, 0.0
        a = self.actions.joint_pos
        a.motor_lag_range_s = LAG_RANGE_S
        a.pd_kp, a.pd_kd, a.pd_effort_limit = REAL_LEG_KP, REAL_LEG_KD, REAL_LEG_TORQUE_LIMIT
        # gains are randomized inside the action term now (implicit gains are 0)
        self.events.scale_all_actuator_torque_constant = None
        self.events.leg_mass_per_side = EventTerm(func=mdp.randomize_leg_mass_per_side,
                                                  params={"scale_range": LAG_LEG_MASS_SCALE}, mode="startup")
        self.events.base_com = EventTerm(func=mdp.randomize_rigid_body_com, mode="startup",
                                         params={"asset_cfg": SceneEntityCfg("robot", body_names="base"),
                                                 "com_range": LAG_COM_RANGE})
        self.events.imu_tilt.params["max_tilt_rad"] = LAG_IMU_TILT
        self.rewards.stand_still_calm.params["tilt_scale"] = LAG_CALM_TILT
        self.rewards.action_smoothness = RewTerm(func=mdp.action_smoothness_l2, weight=LAG_SMOOTH_WEIGHT,
                                                 params={"action_name": "joint_pos"})
