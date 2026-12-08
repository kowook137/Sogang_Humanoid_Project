# Headless locomotion video recorder for Berkeley Humanoid Lite (MuJoCo sim2sim).
#
# Uses the same PD control / observation pipeline as MujocoSimulator + RlController,
# but renders offscreen (EGL) and pipes frames into ffmpeg instead of opening a viewer.
#
# Run from the repository root:
#   MUJOCO_GL=egl PYTHONPATH=source/berkeley_humanoid_lite:source/berkeley_humanoid_lite_lowlevel \
#   .venv_sim2sim/bin/python scripts/sim2sim/record_walk_video.py \
#       --config configs/policy_biped_25hz_a.yaml --out videos/bhl_locomotion.mp4

import argparse
import os
import subprocess
import sys

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import mujoco
from omegaconf import OmegaConf

from berkeley_humanoid_lite_lowlevel.policy.rl_controller import RlController


# (duration [s], vx [m/s], vy [m/s], vyaw [rad/s], caption)
DEFAULT_SCHEDULE = [
    (2.0, 0.0, 0.0, 0.0, "stand"),
    (6.0, 0.4, 0.0, 0.0, "forward 0.4 m/s"),
    (5.0, 0.3, 0.0, 0.5, "forward + turn left"),
    (4.0, 0.0, 0.3, 0.0, "lateral left"),
    (4.0, 0.0, 0.0, -0.6, "turn in place"),
    (5.0, 0.5, 0.0, 0.0, "forward 0.5 m/s"),
    (2.0, 0.0, 0.0, 0.0, "stop"),
]


def quat_rotate_inverse(q, v):
    q_w, q_vec = q[0], q[1:4]
    return v * (2.0 * q_w ** 2 - 1.0) - np.cross(q_vec, v) * q_w * 2.0 + q_vec * np.dot(q_vec, v) * 2.0


class HeadlessBiped:
    """Mirror of berkeley_humanoid_lite.environments.mujoco.MujocoSimulator without the viewer."""

    def __init__(self, cfg, width, height):
        self.cfg = cfg
        xml = ("source/berkeley_humanoid_lite_assets/data/mjcf/bhl_scene.xml" if cfg.num_joints == 22
               else "source/berkeley_humanoid_lite_assets/data/mjcf/bhl_biped_scene.xml")
        self.model = mujoco.MjModel.from_xml_path(xml)
        self.model.opt.timestep = cfg.physics_dt
        self.model.vis.global_.offwidth = max(width, self.model.vis.global_.offwidth)
        self.model.vis.global_.offheight = max(height, self.model.vis.global_.offheight)
        self.data = mujoco.MjData(self.model)

        self.substeps = int(np.round(cfg.policy_dt / cfg.physics_dt))
        self.nj = cfg.num_joints
        self.sensordata_dof_size = 3 * self.model.nu
        self.kp = np.array(cfg.joint_kp, dtype=np.float64) * np.ones(self.nj)
        self.kd = np.array(cfg.joint_kd, dtype=np.float64) * np.ones(self.nj)
        self.effort = np.array(cfg.effort_limits, dtype=np.float64) * np.ones(self.nj)
        self.action_idx = np.array(cfg.action_indices)
        self.mode = 3.0
        self.cmd = np.zeros(3)

    def reset(self):
        self.data.qpos[0:3] = self.cfg.default_base_position
        self.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qpos[7:] = self.cfg.default_joint_positions
        self.data.qvel[:] = 0
        mujoco.mj_forward(self.model, self.data)
        return self.obs()

    def joint_pos(self):
        return self.data.sensordata[0:self.nj]

    def joint_vel(self):
        return self.data.sensordata[self.nj:2 * self.nj]

    def base_quat(self):
        s = self.sensordata_dof_size
        return self.data.sensordata[s:s + 4]

    def apply_actions(self, actions):
        target = np.zeros(self.nj)
        target[self.action_idx] = actions
        tau = self.kp * (target - self.joint_pos()) + self.kd * (-self.joint_vel())
        self.data.ctrl[:] = np.clip(tau, -self.effort, self.effort)

    def obs(self):
        s = self.sensordata_dof_size
        # Same scaling of lateral command as MujocoSimulator._get_observations
        cmd = np.array([self.cmd[0], self.cmd[1] * 0.5, self.cmd[2]])
        return np.concatenate([
            self.base_quat(),
            self.data.sensordata[s + 4:s + 7],
            self.joint_pos()[self.action_idx],
            self.joint_vel()[self.action_idx],
            [self.mode], cmd,
        ]).astype(np.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/policy_biped_25hz_a.yaml")
    p.add_argument("--out", default="videos/bhl_locomotion.mp4")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=int, default=50)
    args = p.parse_args()

    cfg = OmegaConf.load(args.config)
    sim = HeadlessBiped(cfg, args.width, args.height)
    ctrl = RlController(cfg)
    ctrl.load_policy()

    renderer = mujoco.Renderer(sim.model, height=args.height, width=args.width)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    base_id = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_BODY, "base")
    cam.trackbodyid = base_id if base_id >= 0 else 1
    cam.distance, cam.azimuth, cam.elevation = 2.2, 135.0, -15.0
    opt = mujoco.MjvOption()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    ff = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{args.width}x{args.height}", "-r", str(args.fps), "-i", "-",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", args.out],
        stdin=subprocess.PIPE)

    frame_dt = 1.0 / args.fps
    next_frame_t = 0.0
    obs = sim.reset()
    t = 0.0
    fell = False
    for dur, vx, vy, vyaw, name in DEFAULT_SCHEDULE:
        sim.cmd[:] = (vx, vy, vyaw)
        print(f"[{t:5.1f}s] {name}: cmd=({vx}, {vy}, {vyaw})")
        seg_end = t + dur
        while t < seg_end - 1e-9:
            actions = ctrl.update(obs)
            for _ in range(sim.substeps):
                sim.apply_actions(actions)
                mujoco.mj_step(sim.model, sim.data)
                t = sim.data.time
                if t >= next_frame_t:
                    # Slowly orbit the camera for a nicer shot
                    cam.azimuth = 135.0 + 8.0 * t
                    renderer.update_scene(sim.data, cam, opt)
                    ff.stdin.write(renderer.render().tobytes())
                    next_frame_t += frame_dt
            obs = sim.obs()
            if sim.data.qpos[2] < -0.25 and not fell:
                print(f"[WARN] base dropped (z={sim.data.qpos[2]:.2f}) at t={t:.1f}s — robot may have fallen")
                fell = True
        bp = sim.data.qpos[0:3]
        print(f"         -> base pos = ({bp[0]:+.2f}, {bp[1]:+.2f}, {bp[2]:+.2f})")

    ff.stdin.close()
    ff.wait()
    renderer.close()
    print(f"[INFO] Saved {args.out} ({t:.1f}s sim)")
    sys.exit(1 if fell else 0)


if __name__ == "__main__":
    main()
