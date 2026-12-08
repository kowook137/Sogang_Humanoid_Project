# Policy bridge for the C++ main controller (build/main), no gamepad.
#
#   build/main  --(35 float obs, UDP :10000)-->  this script  --(12 float joint targets, UDP :10001)-->  build/main
#
# obs layout (csrc/real_humanoid.cpp): quat(4) ang_vel(3) joint_pos(12) joint_vel(12) mode(1) cmd_vel(3)
# Velocity commands come from the keyboard handler inside build/main (obs[32:35]).
#
# While main is NOT in RL_RUNNING, we reply with the RL init pose (default joint positions) and reset the
# action history, so the first policy step after 'p' starts from a clean state and main never holds a
# stale action computed while idle.
#
# Run from the lowlevel directory (checkpoint path in the config is relative):
#   ../../.venv_sim2sim/bin/python scripts/run_policy_udp.py --config configs/policy_humanoid_legs.yaml

import socket
import sys
import time

import numpy as np

sys.path.insert(0, ".")
from berkeley_humanoid_lite_lowlevel.policy.config import Cfg  # noqa: E402
from berkeley_humanoid_lite_lowlevel.policy.rl_controller import RlController  # noqa: E402

N_STATES = 35
N_COMMANDS = 12
STATE_RL_RUNNING = 3
MODE_NAMES = {0: "ERROR", 1: "IDLE", 2: "RL_INIT", 3: "RL_RUNNING"}

import os
LOG_PATH = os.environ.get("POLICY_LOG", "policy_log.npz")
log_t, log_obs, log_act = [], [], []


LOG_DIR = "policy_logs"   # 2026-12-07: every session also kept as policy_logs/policy_log_<start time>.npz (no overwrite)
SESSION_PATH = os.path.join(LOG_DIR, time.strftime("policy_log_%Y%m%d_%H%M%S.npz"))
log_imu_trim = []         # (t, trim pitch, trim roll) from imu_trim.txt whenever it changes


def save_log():
    if log_t:
        np.savez(LOG_PATH, t=np.array(log_t), obs=np.array(log_obs), act=np.array(log_act))
        os.makedirs(LOG_DIR, exist_ok=True)
        np.savez(SESSION_PATH, t=np.array(log_t), obs=np.array(log_obs), act=np.array(log_act),
                 imu_trim=np.array(log_imu_trim).reshape(-1, 3), config=cfg_path_used)
        print(f"saved {len(log_t)} samples to {LOG_PATH} and {SESSION_PATH}")


cfg = Cfg.from_arguments()
cfg_path_used = " ".join(sys.argv[1:])
controller = RlController(cfg)
controller.load_policy()
assert cfg.num_actions == N_COMMANDS, f"policy has {cfg.num_actions} actions, main expects {N_COMMANDS}"
print(f"policy {cfg.policy_checkpoint_path}: obs {cfg.num_observations} x {cfg.history_length + 1} frames, actions {cfg.num_actions}, "
      f"policy_dt {cfg.policy_dt}s")

init_pose = controller.default_joint_positions.astype(np.float32).copy()

# Soft start (2026-11-30): for soft_start_s after entering RL_RUNNING the target sent to main is blended from the
# held RL_INIT pose to the policy output (alpha 0 -> 1, linear). Afterwards the policy runs unmodified.
# Sim (real replica, batched timing): suppresses the startup kick; the policy then stays in its calm standing mode.
# 0 = off. The policy's own last-action input is left untouched (it sees its raw output).
SOFT_START_S = float(cfg.get("soft_start_s", 0.0) or 0.0)
running_steps = 0
print(f"soft start: {SOFT_START_S:.2f} s" if SOFT_START_S > 0 else "soft start: off")

rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
rx.bind(("0.0.0.0", cfg.ip_policy_obs_port))
tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
dst = (cfg.ip_robot_addr, cfg.ip_policy_acs_port)
print(f"listening obs on :{cfg.ip_policy_obs_port}, sending actions to {dst[0]}:{dst[1]}")

n = 0
t_last = time.time()
prev_mode = -1
try:
    while True:
        data, _ = rx.recvfrom(4096)
        if len(data) != 4 * N_STATES:
            print(f"[warn] unexpected packet size {len(data)}")
            continue
        obs = np.frombuffer(data, dtype=np.float32)
        mode = int(round(obs[31]))

        if mode == STATE_RL_RUNNING:
            actions = controller.update(obs).astype(np.float32)
            if SOFT_START_S > 0:
                alpha = min(1.0, (running_steps + 1) * float(cfg.policy_dt) / SOFT_START_S)
                actions = ((1.0 - alpha) * init_pose + alpha * actions).astype(np.float32)
            running_steps += 1
            log_t.append(time.time())
            if running_steps % 25 == 1:   # IMU trim in use (~1 s resolution)
                try:
                    tr = [float(v) for v in open("imu_trim.txt").read().split()[:2]]
                    if not log_imu_trim or log_imu_trim[-1][1:] != tr:
                        log_imu_trim.append([time.time()] + tr)
                except Exception:
                    pass
            log_obs.append(obs.copy())
            log_act.append(actions.copy())
        else:
            controller.prev_actions[:] = 0.0
            controller.policy_observations[:] = 0.0
            controller.fill_history = True
            running_steps = 0
            actions = init_pose

        tx.sendto(actions.tobytes(), dst)
        n += 1

        if mode != prev_mode:
            print(f"[mode] {MODE_NAMES.get(prev_mode, prev_mode)} -> {MODE_NAMES.get(mode, mode)}")
            prev_mode = mode
        now = time.time()
        if now - t_last >= 1.0:
            q = obs[0:4]
            g = RlController.quat_rotate_inverse(q, np.array([0, 0, -1], dtype=np.float32))
            print(f"{n / (now - t_last):5.1f} Hz | mode {MODE_NAMES.get(mode, mode):10s} | grav {g[0]:+.2f} {g[1]:+.2f} {g[2]:+.2f}"
                  f" | cmd {obs[32]:+.2f} {obs[33]:+.2f} {obs[34]:+.2f} | act [{actions.min():+.2f}, {actions.max():+.2f}]",
                  flush=True)
            n = 0
            t_last = now
except KeyboardInterrupt:
    pass
finally:
    save_log()
