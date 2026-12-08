"""Evaluate a checkpoint in Isaac Lab with fixed forward-velocity commands (deterministic actor).

Envs are split into groups, one per commanded vx. Reports measured forward velocity (body frame),
fall rate and foot-lift activity per group.
  python scripts/rsl_rl/eval_fixed_cmd.py --checkpoint <model.pt> [--vx 0 0.3 0.5] [--seconds 12]
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Velocity-Berkeley-Humanoid-Lite-Legs-Delay-v0")
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--vx", type=float, nargs="+", default=[0.0, 0.3, 0.5])
parser.add_argument("--envs_per_cmd", type=int, default=32)
parser.add_argument("--seconds", type=float, default=12.0)
parser.add_argument("--no_disturbance", action="store_true", help="disable external force/torque event")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
app = AppLauncher(args).app

import gymnasium as gym
import torch
import torch.nn as nn

import berkeley_humanoid_lite.tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg


def main():
    n = args.envs_per_cmd * len(args.vx)
    cfg = parse_env_cfg(args.task, device=args.device, num_envs=n)
    cmd = cfg.commands.base_velocity
    cmd.heading_command = False
    cmd.rel_standing_envs = 0.0
    cmd.rel_heading_envs = 0.0
    cmd.resampling_time_range = (1e6, 1e6)
    cmd.ranges.lin_vel_y = (0.0, 0.0)
    cmd.ranges.ang_vel_z = (0.0, 0.0)
    if args.no_disturbance and hasattr(cfg.events, "base_external_force_torque"):
        cfg.events.base_external_force_torque = None
    cfg.episode_length_s = args.seconds + 5.0
    env = gym.make(args.task, cfg=cfg).unwrapped

    sd = torch.load(args.checkpoint, map_location="cpu", weights_only=False)["model_state_dict"]
    actor = nn.Sequential(nn.Linear(45, 256), nn.ELU(), nn.Linear(256, 128), nn.ELU(),
                          nn.Linear(128, 128), nn.ELU(), nn.Linear(128, 12))
    actor.load_state_dict({k[6:]: v for k, v in sd.items() if k.startswith("actor.")})
    actor = actor.to(env.device).eval()

    vx_cmd = torch.tensor(args.vx, device=env.device).repeat_interleave(args.envs_per_cmd)
    obs, _ = env.reset()
    term = env.command_manager.get_term("base_velocity")

    def set_cmd():
        term.vel_command_b[:, 0] = vx_cmd
        term.vel_command_b[:, 1:] = 0.0

    set_cmd()
    obs = env.observation_manager.compute()
    robot = env.scene["robot"]
    steps = int(args.seconds / env.step_dt)
    warm = int(2.0 / env.step_dt)
    fell = torch.zeros(n, dtype=torch.bool, device=env.device)
    v_sum = torch.zeros(n, device=env.device)
    v_cnt = torch.zeros(n, device=env.device)
    x0 = None
    jit = torch.zeros(n, device=env.device)
    a_prev = None
    for k in range(steps):
        with torch.inference_mode():
            a = actor(obs["policy"])
        if a_prev is not None and k >= warm:
            jit += torch.where(~fell, (a - a_prev).abs().mean(dim=1), torch.zeros_like(jit))
        a_prev = a.clone()
        obs, _, terminated, _, _ = env.step(a)
        set_cmd()
        obs = env.observation_manager.compute()
        fell |= terminated
        if k == warm:
            x0 = robot.data.root_pos_w[:, :2].clone()
        if k >= warm:
            ok = ~fell
            v_sum += torch.where(ok, robot.data.root_lin_vel_b[:, 0], torch.zeros_like(v_sum))
            v_cnt += ok.float()
    disp = (robot.data.root_pos_w[:, :2] - x0).norm(dim=1)
    dur = (steps - warm) * env.step_dt
    print(f"\n=== {args.checkpoint}")
    print(f"{'cmd vx':>7} {'meas vx(body)':>14} {'disp/t':>8} {'fall':>6} {'jitter':>7}")
    for i, v in enumerate(args.vx):
        s = slice(i * args.envs_per_cmd, (i + 1) * args.envs_per_cmd)
        ok = ~fell[s]
        mv = (v_sum[s][ok] / v_cnt[s][ok].clamp(min=1)).mean().item() if ok.any() else float("nan")
        dd = (disp[s][ok] / dur).mean().item() if ok.any() else float("nan")
        jt = (jit[s][ok] / v_cnt[s][ok].clamp(min=1)).mean().item() if ok.any() else float("nan")
        print(f"{v:7.2f} {mv:14.3f} {dd:8.3f} {fell[s].float().mean().item()*100:5.0f}% {jt:7.3f}", flush=True)
    import sys; sys.stdout.flush()
    env.close()


if __name__ == "__main__":
    main()
    app.close()
