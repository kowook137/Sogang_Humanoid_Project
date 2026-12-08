import gymnasium as gym

from . import env_cfg, agents

# Humanoid (arms attached), policy drives the 12 leg joints only (obs 45 / act 12, same interface as
# checkpoints/policy_humanoid_legs.onnx), trained with the real robot's obs->actuation delay.
gym.register(
    id="Velocity-Berkeley-Humanoid-Lite-Legs-Delay-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": env_cfg.HumanoidLegsDelayEnvCfg,
        "rsl_rl_cfg_entry_point": agents.rsl_rl_ppo_cfg.HumanoidLegsDelayPPORunnerCfg,
    },
)

# Same, for the batched low-latency build/main (obs -> action ~2-17 ms), 10 Nm, heavier torso, calm starts.
gym.register(
    id="Velocity-Berkeley-Humanoid-Lite-Legs-LowLat-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": env_cfg.HumanoidLegsLowLatEnvCfg,
        "rsl_rl_cfg_entry_point": agents.rsl_rl_ppo_cfg.HumanoidLegsLowLatPPORunnerCfg,
    },
)

# Low-latency + trained standing (25 % zero commands, calm-gated stand-still penalty, small pushes).
gym.register(
    id="Velocity-Berkeley-Humanoid-Lite-Legs-Stand-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": env_cfg.HumanoidLegsStandEnvCfg,
        "rsl_rl_cfg_entry_point": agents.rsl_rl_ppo_cfg.HumanoidLegsStandPPORunnerCfg,
    },
)

# + calibration / IMU-tilt / constant-force randomization and a 10-frame policy observation history.
gym.register(
    id="Velocity-Berkeley-Humanoid-Lite-Legs-Hist-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": env_cfg.HumanoidLegsHistEnvCfg,
        "rsl_rl_cfg_entry_point": agents.rsl_rl_ppo_cfg.HumanoidLegsHistPPORunnerCfg,
    },
)

# + explicit PD with motor torque lag 10..50 ms, per-side leg mass, COM, wider IMU tilt, tilt-gated stand penalty.
gym.register(
    id="Velocity-Berkeley-Humanoid-Lite-Legs-Lag-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": env_cfg.HumanoidLegsLagEnvCfg,
        "rsl_rl_cfg_entry_point": agents.rsl_rl_ppo_cfg.HumanoidLegsLagPPORunnerCfg,
    },
)
