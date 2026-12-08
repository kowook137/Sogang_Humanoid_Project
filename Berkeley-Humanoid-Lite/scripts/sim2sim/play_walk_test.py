# Walking test launcher for Berkeley Humanoid Lite (MuJoCo sim2sim).
#
# This mirrors scripts/sim2sim/play_mujoco.py but replaces the physical gamepad
# (Se2Gamepad, which requires a connected XInput controller) with a scripted
# command source so the robot receives a constant forward velocity and we can
# actually observe walking without any hardware.
#
# Run from the repository root, e.g.:
#   PYTHONPATH=source/berkeley_humanoid_lite:source/berkeley_humanoid_lite_lowlevel \
#   .venv_sim2sim/bin/python scripts/sim2sim/play_walk_test.py \
#       --config configs/policy_biped_25hz_a.yaml --vx 0.4

import argparse

import numpy as np
import torch
import mujoco
from omegaconf import OmegaConf

# Patch the gamepad BEFORE the simulator module instantiates it.
import berkeley_humanoid_lite.environments.mujoco as mj


class ScriptedGamepad:
    """Drop-in replacement for Se2Gamepad that emits a fixed velocity command."""

    def __init__(self, vx=0.4, vy=0.0, vyaw=0.0, *args, **kwargs):
        self.commands = {
            "velocity_x": float(vx),
            "velocity_y": float(vy),
            "velocity_yaw": float(vyaw),
            "mode_switch": 0,  # keep default RL control mode (3.0)
        }

    def run(self):
        pass

    def stop(self):
        pass


def main():
    parser = argparse.ArgumentParser(description="MuJoCo walking test for Berkeley Humanoid Lite")
    parser.add_argument("--config", type=str, default="configs/policy_biped_25hz_a.yaml")
    parser.add_argument("--vx", type=float, default=0.4, help="Forward velocity command [m/s]")
    parser.add_argument("--vy", type=float, default=0.0, help="Lateral velocity command [m/s]")
    parser.add_argument("--vyaw", type=float, default=0.0, help="Yaw rate command [rad/s]")
    args = parser.parse_args()

    # Install scripted command source (replaces the hardware gamepad class).
    mj.Se2Gamepad = lambda *a, **k: ScriptedGamepad(args.vx, args.vy, args.vyaw)

    from berkeley_humanoid_lite.environments import MujocoSimulator
    from berkeley_humanoid_lite_lowlevel.policy.rl_controller import RlController

    cfg = OmegaConf.load(args.config)
    print(f"[INFO] Loaded config: {args.config}")
    print(f"[INFO] Command velocity (vx, vy, vyaw) = ({args.vx}, {args.vy}, {args.vyaw})")

    robot = MujocoSimulator(cfg)
    # Belt-and-suspenders: force the command source to the scripted one even if a
    # real Se2Gamepad got constructed (its hardware-polling thread dies harmlessly).
    try:
        robot.command_controller.stop()
    except Exception:
        pass
    robot.command_controller = ScriptedGamepad(args.vx, args.vy, args.vyaw)

    # Make the viewer camera follow the robot's base so it does not walk out of frame.
    base_id = mujoco.mj_name2id(robot.mj_model, mujoco.mjtObj.mjOBJ_BODY, "base")
    if base_id < 0:
        base_id = 1
    cam = robot.mj_viewer.cam
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = base_id
    cam.distance = 2.5
    cam.azimuth = 120.0
    cam.elevation = -15.0
    print(f"[INFO] Camera tracking body 'base' (id={base_id})")

    obs = robot.reset()

    controller = RlController(cfg)
    controller.load_policy()

    default_actions = np.array(cfg.default_joint_positions, dtype=np.float32)[robot.cfg.action_indices]

    try:
        while True:
            actions = controller.update(obs.numpy())
            if actions is None:
                actions = default_actions
            obs = robot.step(torch.tensor(actions))
    except KeyboardInterrupt:
        print("\n[INFO] Stopped by user.")


if __name__ == "__main__":
    main()
