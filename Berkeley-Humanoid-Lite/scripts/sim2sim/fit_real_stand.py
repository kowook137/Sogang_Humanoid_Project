# Fit the sim (COM / leg mass / joint tracking lag) to a real standing log (2026-12-03).
# Usage (repo root): NPROC=6 .venv_sim2sim/bin/python scripts/sim2sim/fit_real_stand.py <cfg.yaml> <cases.py> [out.pkl]
#   cases.py defines CASES = [(name, opt_extra_dict), ...]
import sys, os, pickle, numpy as np
sys.path.insert(0, "scripts/sim2sim")
import sim_real_replica as R
from omegaconf import OmegaConf
from multiprocessing import Pool

DF = np.array([0, 0, -.2, .4, -.3, 0] * 2)
J = dict(Lhr=0, Lkn=3, Lap=4, Lar=5, Rhr=6, Rkn=9, Rap=10, Rar=11)
REAL = dict(pitch=5.0, roll=-4.3, Lhr=4.3, Lkn=-3.2, Lap=-4.3, Lar=-2.8, Rhr=-0.1, Rkn=-0.4, Rap=-0.5, Rar=-1.1, close=10.7,
            qLhr=3.0, qLhp=-2.8, qLkn=-6.5, qLap=11.1, qRhp=4.2, qRkn=-2.7, qRap=8.6)
QJ = dict(qLhr=0, qLhp=2, qLkn=3, qLap=4, qRhp=8, qRkn=9, qRap=10)
BASE = dict(head_res=dict(fx=42.0, zx=0.03, fy=25.0, zy=0.04, k=1.0, kl=12.5), gyro_notch=dict(f0=25.0, q=2.0))


def metrics(log, fell):
    g = log["obs_grav"]; n = len(g)
    pitch = np.degrees(np.arcsin(np.clip(g[:, 0], -1, 1))); roll = np.degrees(np.arcsin(np.clip(-g[:, 1], -1, 1)))
    tau = 20 * (log["tgt"] - log["mq"]) - 2 * log["mdq"]
    s = slice(60, n) if n > 80 else slice(max(n - 20, 0), n)
    m = dict(fell=fell, n=n, pitch=pitch[s].mean(), roll=roll[s].mean())
    for k, j in J.items():
        m[k] = tau[s, j].mean()
    for k, j in QJ.items():
        m[k] = float(np.degrees(log["mq"][s, j] - DF[j]).mean())
    cl = []
    for j in (2, 3, 4, 8, 9, 10):
        i = np.arange(5, min(40, n - 1)); e = log["tgt"][i, j] - log["mq"][i, j]; d = log["mq"][i + 1, j] - log["mq"][i, j]
        cl.append(np.polyfit(e, d, 1)[0] * 100)
    m["close"] = float(np.mean(cl))
    gy = log["gyro"][12:, 1]
    m["gy_rms"] = float(np.sqrt(np.mean(gy ** 2))) if len(gy) else np.nan
    m["tgt_std"] = float(np.degrees(np.diff(log["tgt"][12:, [3, 4, 9, 10]], axis=0).std())) if n > 14 else np.nan
    return m


def run(args):
    name, extra, seed, cfgp = args
    cfg = OmegaConf.load(cfgp); cfg.policy_checkpoint_path = os.path.join(R.LOWLEVEL, cfg.policy_checkpoint_path)
    extra = dict(extra); cmd = np.array(extra.pop("cmd", (0, 0, 0)), np.float32); dur = extra.pop("dur", 6.5)
    opt = dict(R.PRESETS["batched"], **BASE); opt.update(extra); opt["soft_start"] = 0.5
    if hasattr(R.run_episode, "_pol"): del R.run_episode._pol
    log, fell = R.run_episode(cfg, opt, dur, cmd, seed=seed, verbose=False)
    return name, seed, metrics(log, fell)


def score(m):
    w = dict(pitch=1, roll=1, Lhr=1, Lkn=1, Lap=1, Lar=1, Rhr=1, Rkn=1, Rap=1, close=0.3,
             qLhr=0.3, qLhp=0.3, qLkn=0.3, qLap=0.3, qRhp=0.3, qRkn=0.3, qRap=0.3)
    return float(np.sqrt(sum(w[k] * (m[k] - REAL[k]) ** 2 for k in w) / sum(w.values())))


if __name__ == "__main__":
    cfgp, casep = sys.argv[1], sys.argv[2]
    ns = {}; exec(open(casep).read(), ns); cases = ns["CASES"]; seeds = ns.get("SEEDS", (0, 1))
    jobs = [(nm, ex, sd, cfgp) for nm, ex in cases for sd in seeds]
    with Pool(int(os.environ.get("NPROC", 6))) as p:
        res = p.map(run, jobs, chunksize=1)
    out = {}
    for nm, sd, m in res:
        out.setdefault(nm, []).append(m)
    if len(sys.argv) > 3:
        pickle.dump(out, open(sys.argv[3], "wb"))
    keys = ["pitch", "roll", "Lhr", "Lkn", "Lap", "Lar", "Rhr", "Rkn", "Rap", "qLhr", "qLhp", "qLkn", "qLap", "qRhp", "qRkn", "qRap", "close", "gy_rms", "tgt_std"]
    print(f"{'case':40s} fall " + " ".join(f"{k:>5s}" for k in keys) + "  score")
    print(f"{'REAL':40s}  -   " + " ".join(f"{REAL.get(k, np.nan):5.1f}" for k in keys))
    rows = []
    for nm, ms in out.items():
        avg = {k: float(np.mean([m[k] for m in ms])) for k in keys}
        nf = sum(m["fell"] is not None for m in ms)
        rows.append((score(avg), nm, nf, len(ms), avg))
    for sc, nm, nf, nn, avg in sorted(rows, key=lambda r: r[0]):
        print(f"{nm:40s} {nf}/{nn}  " + " ".join(f"{avg[k]:5.1f}" if k not in ('gy_rms',) else f"{avg[k]:5.2f}" for k in keys) + f"  {sc:5.2f}")
