"""Sensitivity of a policy (real-replica, batched timing, standing) to unmodeled sim2real factors.
usage (repo root): .venv_sim2sim/bin/python sens_sweep.py <cfg.yaml> [seeds] [vx]"""
import sys, os, numpy as np
from multiprocessing import Pool
sys.path.insert(0, "scripts/sim2sim")
import sim_real_replica as R
from omegaconf import OmegaConf
CFG = sys.argv[1]; SEEDS = int(sys.argv[2]) if len(sys.argv) > 2 else 4; VX = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
C = [("baseline", {})]
ONLY_F = os.environ.get("ONLY_F")
C += [(f"cal err +-{d} deg", dict(cal_off_deg=d)) for d in (3, 5, 8, 12)]
C += [(f"imu pitch {p:+d} deg", dict(imu_tilt=(0, p))) for p in (-5, -3, 3, 5, 8)]
C += [(f"imu roll {r:+d} deg", dict(imu_tilt=(r, 0))) for r in (-5, 5)]
C += [(f"com x {x*100:+.0f} cm", dict(com_shift=(x, 0, 0))) for x in (-0.04, -0.02, 0.02, 0.04)]
C += [(f"mass +{m} kg", dict(mass_add=m)) for m in (2, 4)]
C += [(f"joint friction {f} Nm", dict(joint_fric=f)) for f in (0.5, 1.0)]
C_F = [(f"force {n} N", dict(ext_force=f)) for n, f in (("fwd 5", (5, 0, 0)), ("back 5", (-5, 0, 0)), ("fwd 10", (10, 0, 0)),
                                                         ("back 10", (-10, 0, 0)), ("down 20", (0, 0, -20)), ("side 5", (0, 5, 0)), ("fwd 20", (20, 0, 0)), ("back 20", (-20, 0, 0)))]
C += C_F
C += [("combo: cal5 imu3 fric0.7 +2kg", dict(cal_off_deg=5, imu_tilt=(0, 3), joint_fric=0.7, mass_add=2))]
def job(a):
    name, extra, seed = a
    if hasattr(R.run_episode, "_pol"): del R.run_episode._pol
    cfg = OmegaConf.load(CFG); cfg.policy_checkpoint_path = os.path.join(R.LOWLEVEL, cfg.policy_checkpoint_path)
    opt = dict(R.PRESETS["batched"], **extra, **eval(os.environ.get("EXTRA", "{}")))
    if float(cfg.get("soft_start_s", 0) or 0) > 0: opt["soft_start"] = float(cfg.soft_start_s)
    log, fell = R.run_episode(cfg, opt, 10.0, np.array([VX, 0, 0], np.float32), seed=seed, verbose=False)
    s = R.summarize(log, fell, 10.0)
    s["dq05"] = float(np.abs(log["dq"][:13]).max()) if "dq" in log else np.nan
    k = log["act"][:, [3, 9]]  # knee actions
    f = np.abs(np.fft.rfft(k - k.mean(0), axis=0)).sum(1); fr = np.fft.rfftfreq(len(k), 0.04)
    s["fpk"] = fr[1:][np.argmax(f[1:])] if len(k) > 8 else np.nan
    return name, s
if ONLY_F: C = [C[0]] + C_F
if __name__ == "__main__":
    with Pool(int(os.environ.get('NPROC', '6'))) as p:
        res = p.map(job, [(n, e, s) for n, e in C for s in range(SEEDS)])
    print(f"{CFG.split('/')[-1]} vx {VX}, {SEEDS} seeds | falls  survive  jitter  dq_rms  tq_sat  tilt_max  knee_f(Hz)  maxdq_0.5s")
    for n, _ in C:
        ss = [s for m, s in res if m == n]
        print(f"{n:32s} {sum(s['fell'] for s in ss)}/{len(ss)}  {np.mean([s['survive'] for s in ss]):5.1f}s  "
              f"{np.mean([s['act_jitter'] for s in ss]):.3f}  {np.mean([s['dq_rms'] for s in ss]):5.2f}  "
              f"{100*np.mean([s['tq_sat'] for s in ss]):5.1f}%  {np.mean([s['tilt_max'] for s in ss]):5.1f}  "
              f"{np.mean([s['fpk'] for s in ss]):4.1f}  {np.mean([s['dq05'] for s in ss]):5.2f}", flush=True)