"""Does the head resonance (IMU on a 3D-printed rod) reproduce the real 12 Hz oscillation, and does a gyro notch fix it?
usage (repo root): .venv_sim2sim/bin/python scripts/sim2sim/head_res_test.py <cfg.yaml> [seeds] [vx]"""
import sys, os, numpy as np
from multiprocessing import Pool
sys.path.insert(0, "scripts/sim2sim")
import sim_real_replica as R
from omegaconf import OmegaConf
CFG = sys.argv[1]; SEEDS = int(sys.argv[2]) if len(sys.argv) > 2 else 3; VX = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
HEAD = dict(fx=42.0, zx=0.03, fy=25.0, zy=0.04, k=1.0)
C = [("no head (old sim)", {}),
     ("head + lin L=0.15", dict(head_res=dict(HEAD, kl=6.7))),
     ("head + lin L=0.08", dict(head_res=dict(HEAD, kl=12.5))),
     ("head + lin L=0.15 + notch25", dict(head_res=dict(HEAD, kl=6.7), gyro_notch=dict(f0=25.0, q=2.0))),
     ("head + lin L=0.08 + notch25", dict(head_res=dict(HEAD, kl=12.5), gyro_notch=dict(f0=25.0, q=2.0))),
     ("head 25Hz k1", dict(head_res=HEAD)),
]
EXTRA = eval(os.environ.get("EXTRA", "{}"))
def job(a):
    name, extra, seed = a
    if hasattr(R.run_episode, "_pol"): del R.run_episode._pol
    cfg = OmegaConf.load(CFG); cfg.policy_checkpoint_path = os.path.join(R.LOWLEVEL, cfg.policy_checkpoint_path)
    opt = dict(R.PRESETS["batched"], **extra, **EXTRA)
    if float(cfg.get("soft_start_s", 0) or 0) > 0: opt["soft_start"] = float(cfg.soft_start_s)
    log, fell = R.run_episode(cfg, opt, 8.0, np.array([VX, 0, 0], np.float32), seed=seed, verbose=False)
    s = R.summarize(log, fell, 8.0)
    a_ = log["act"]; da = np.diff(a_, axis=0); flip = (da[1:] * da[:-1] < 0).mean() if len(da) > 2 else np.nan
    return name, s, flip
if __name__ == "__main__":
    with Pool(int(os.environ.get("NPROC", "4"))) as p:
        res = p.map(job, [(n, e, s) for n, e in C for s in range(SEEDS)])
    print(f"{CFG.split('/')[-1]} vx {VX} {EXTRA} | falls  survive  jitter  dq_rms  flip  tilt_max")
    for n, _ in C:
        ss = [(s, f) for m, s, f in res if m == n]
        print(f"{n:28s} {sum(s['fell'] for s, _ in ss)}/{len(ss)}  {np.mean([s['survive'] for s, _ in ss]):4.1f}s  "
              f"{np.mean([s['act_jitter'] for s, _ in ss]):.3f}  {np.mean([s['dq_rms'] for s, _ in ss]):5.2f}  "
              f"{np.mean([f for _, f in ss]):.2f}  {np.mean([s['tilt_max'] for s, _ in ss]):5.1f}", flush=True)
