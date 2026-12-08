"""BHL arm page: teach-by-hand (kinesthetic) recording + replay for both arms (2026-12-09).

  http://localhost:8766

Arms only: can0 = left arm, can1 = right arm, CAN IDs 1..5 each. Never touches the leg buses (can2/can3),
so it can run while the leg session (build/main, imu_monitor.py on 8765) is running.

Reference (zero) rule, agreed with the user 2026-12-09:
  * Arms hanging straight down (relaxed, by gravity) = reference pose. Always power the arm drivers on in this pose.
  * Motor encoders are single-turn (15:1 -> 24 deg ambiguity), so raw positions re-reference at every power-up.
    All recordings are RELATIVE to the reference: q_rel = raw - ref_raw.
  * After every power-up: arms hanging -> press "기준 확인". If it matches the stored reference (< 0.12 rad on all
    joints) the stored reference is reused; otherwise the page shows the differences and offers to save a new one.
  * If any motor stops answering for > 1 s (power off / driver reset) the reference is marked unconfirmed again.

Recording: motors IDLE (torque off), positions read over SDO at ~50 Hz while the user moves the arms by hand.
Everything is recorded, nothing is planned (user decision 2026-12-09): e.g. "rest -> home" is itself a recording that
starts from the hanging pose; later task recordings start where the previous one ended (chain them by playing in order).
Replay: POSITION mode with page gains (RAM only, never stored to flash). Playback starts only if the current pose is
Playback first moves slowly (cosine, <= APPROACH_V rad/s, >= 1 s) from the current pose to the recording's first frame
(user request 2026-12-09: small mismatches must not block playback), then plays. Refused only if > APPROACH_MAX away.
At the end the last frame is held (so the next recording can start from it) until "토크 끄기" or HOLD_TIMEOUT.
Safety: |target - measured| > 0.6 rad for 0.3 s, or a motor silent for 0.2 s -> damping -> idle. 정지 button = same.

Files (lowlevel dir): arm_data/reference.yaml, arm_data/recordings/*.npz

usage (lowlevel dir):  ../../.venv_sim2sim/bin/python scripts/arm_page.py
"""
import json, os, struct, sys, threading, time, collections
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs
import numpy as np
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import berkeley_humanoid_lite_lowlevel.recoil as r                       # noqa: E402
from berkeley_humanoid_lite_lowlevel.recoil.core import CANFrame, Function  # noqa: E402

P, Mode = r.Parameter, r.Mode
HTTP_PORT = 8766
BUSES = [("can0", "왼팔"), ("can1", "오른팔")]
IDS = [1, 2, 3, 4, 5]
JNAMES = ["shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_yaw"]   # ID order (assumed, not yet verified)
N = len(BUSES) * len(IDS)
LABELS = [f"{arm} ID{i} {j}" for _, arm in BUSES for i, j in zip(IDS, JNAMES)]

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "arm_data")
REC_DIR = os.path.join(DATA, "recordings")
REF_YAML = os.path.join(DATA, "reference.yaml")
GAINS_YAML = os.path.join(DATA, "gains.yaml")
SESSION_JSON = os.path.join(DATA, "session.json")   # last raw positions, to keep the reference across page restarts
os.makedirs(REC_DIR, exist_ok=True)

DT = 0.02
REF_TOL = 0.12          # rad, stored reference reused if every joint within this
START_TOL = 0.2         # rad, recordings within this of the current pose are marked "바로 시작" on the page
APPROACH_V = 0.4        # rad/s, max speed when moving to the recording's first frame
APPROACH_MAX = 2.5      # rad, refuse if the first frame is farther (likely wrong reference)
ERR_LIM, ERR_TIME = 0.6, 0.3
SILENT_POS = 0.2        # s without reply while in POSITION -> stop
SILENT_REF = 1.0        # s without reply -> reference unconfirmed
HOLD_TIMEOUT = 300.0    # s holding after a motion -> release automatically
REC_MAX = 300.0
GAIN_MAX = dict(kp=20.0, kd=1.0, tlim=4.0)
MODE_NAMES = {0: "DISABLED", 1: "IDLE", 2: "DAMPING", 5: "CALIB", 0x10: "CURRENT", 0x11: "TORQUE", 0x12: "VELOCITY", 0x13: "POSITION"}

lock = threading.RLock()
S = dict(
    raw=np.full(N, np.nan), seen=np.zeros(N), mode=[None] * N, err=[None] * N,
    ref=None, ref_ok=False, ref_check=None, ref_pending=None,
    gains=dict(kp=20.0, kd=0.5, tlim=4.0),   # overwritten by arm_data/gains.yaml (saved from the page)
    ctrl="idle",              # desired motor state for both buses: idle | position | damping
    target_raw=None,          # np.array(N) while ctrl == position
    traj=None, traj_t0=0.0,   # (tt, qq_rel) dense trajectory
    phase="대기",              # human readable state
    busy=False, op="", msg="", level="info",
    rec=None,                 # dict(name, t0, rows) while recording
    hold_since=None, release_at=None,
    fault=None,
    bus_mode=[None, None],
    last_played=None,        # file of the last playback (recorded as "prev" by 이어서 녹화)   # actual state of each bus after its last transition
)
hist = collections.deque(maxlen=750)     # (t, q_rel list) ~15 s at 50 Hz


def set_msg(m, level="info"):
    with lock:
        S["msg"], S["level"] = m, level


# ---------------------------------------------------------------- files
def load_ref():
    try:
        d = yaml.safe_load(open(REF_YAML))
        return np.array(d["raw"], float)
    except Exception:
        return None


def save_yaml(path, obj):
    if os.path.exists(path):
        os.replace(path, path.replace(".yaml", time.strftime("_before_%Y%m%d_%H%M%S.yaml")))
    with open(path, "w") as f:
        yaml.safe_dump(obj, f, allow_unicode=True, sort_keys=False)


def list_recs():
    out = []
    for fn in sorted(os.listdir(REC_DIR), reverse=True):
        if fn.endswith(".npz"):
            try:
                d = np.load(os.path.join(REC_DIR, fn))
                out.append(dict(file=fn, dur=float(d["t"][-1]) if len(d["t"]) else 0.0, n=int(len(d["t"])),
                                q0=d["q"][0].tolist(), q1=d["q"][-1].tolist()))
            except Exception:
                pass
    return out


# ---------------------------------------------------------------- CAN
class SafeBus(r.Bus):
    """recoil.Bus whose receive() honors timeout as a total deadline."""
    def receive(self, filter_device_id=None, filter_function=None, timeout=None):
        raw = self._Bus__bus
        deadline = None if timeout is None else time.time() + timeout
        while True:
            remaining = None if deadline is None else max(0.0, deadline - time.time())
            if deadline is not None and remaining == 0.0:
                return None
            msg = raw.recv(timeout=remaining)
            if not msg:
                return None
            if msg.is_error_frame:
                continue
            frame = CANFrame(device_id=msg.arbitration_id & CANFrame.DEVICE_ID_MSK,
                             func_id=msg.arbitration_id >> CANFrame.FUNC_ID_POS, size=msg.dlc, data=msg.data)
            if filter_device_id and frame.device_id != filter_device_id:
                continue
            if filter_function and frame.func_id != filter_function:
                continue
            return frame


def sdo_read(bus, dev, pid, fmt="<f", timeout=0.03):
    while bus.receive(timeout=0.0005):
        pass
    bus.transmit(CANFrame(dev, Function.RECEIVE_SDO, size=3, data=struct.pack("<BH", 0x40, pid)))
    f = bus.receive(filter_device_id=dev, filter_function=Function.TRANSMIT_SDO, timeout=timeout)
    return None if f is None else struct.unpack(fmt, bytes(f.data[0:4]))[0]


def sdo_write_f(bus, dev, pid, v):
    bus.transmit(CANFrame(dev, Function.RECEIVE_SDO, size=8, data=struct.pack("<BHB", 0x20, pid, 0) + struct.pack("<f", float(v))))
    time.sleep(0.003)


def set_mode_verified(bus, dev, mode):
    for _ in range(5):
        bus.set_mode(dev, mode)
        time.sleep(0.005)
        m = sdo_read(bus, dev, P.MODE, "<L", timeout=0.05)
        if m is not None and (m & 0xFF) == mode:
            return True
    return False


def bus_loop(bi, ch):
    """Owns one arm bus. Follows S['ctrl']; reads positions (SDO in idle/damping, PDO2 reply in position)."""
    sl = slice(bi * 5, bi * 5 + 5)
    bus = None
    cur = None
    last_feed = 0.0
    rr = 0
    while True:
        t_loop = time.time()
        try:
            if bus is None:
                bus = SafeBus(ch)
                cur = None
            with lock:
                want = S["ctrl"]
            if want != cur:
                ok = transition(bus, ch, sl, want)
                if not ok and want == "position":
                    fault(f"{ch}: POSITION 전환 실패 (게인 쓰기 또는 모드 확인 실패)")
                    continue
                cur = want
                with lock:
                    S["bus_mode"][bi] = cur
            now = time.time()
            if now - last_feed > 0.2:
                for d in IDS:
                    bus.feed(d)
                last_feed = now
            if cur == "position":
                with lock:
                    tgt = None if S["target_raw"] is None else S["target_raw"][sl].copy()
                if tgt is None:
                    with lock:
                        tgt = S["raw"][sl].copy()
                for k, d in enumerate(IDS):
                    bus.transmit_pdo_2(d, float(tgt[k]), 0.0)
                    f = bus.receive(filter_device_id=d, filter_function=Function.TRANSMIT_PDO_2, timeout=0.01)
                    if f is not None:
                        q = struct.unpack("<ff", bytes(f.data[0:8]))[0]
                        with lock:
                            S["raw"][sl.start + k] = q
                            S["seen"][sl.start + k] = time.time()
            else:
                for k, d in enumerate(IDS):
                    q = sdo_read(bus, d, P.POSITION_CONTROLLER_POSITION_MEASURED)
                    if q is not None:
                        with lock:
                            S["raw"][sl.start + k] = q
                            S["seen"][sl.start + k] = time.time()
                # status of one motor per cycle
                d = IDS[rr % 5]
                m = sdo_read(bus, d, P.MODE, "<L")
                e = sdo_read(bus, d, P.ERROR, "<L")
                with lock:
                    S["mode"][sl.start + rr % 5] = None if m is None else (m & 0xFF)
                    S["err"][sl.start + rr % 5] = e
                rr += 1
        except Exception as ex:   # bus went away (slcand restarted, ...)
            set_msg(f"{ch} 통신 오류: {ex}", "bad")
            try:
                bus.stop()
            except Exception:
                pass
            bus = None
            time.sleep(1.0)
        sl_t = DT - (time.time() - t_loop)
        if sl_t > 0:
            time.sleep(sl_t)


def transition(bus, ch, sl, want):
    if want == "position":
        with lock:
            g = dict(S["gains"])
            q0 = S["raw"][sl].copy()
        for k, d in enumerate(IDS):
            sdo_write_f(bus, d, P.POSITION_CONTROLLER_POSITION_KP, g["kp"])
            sdo_write_f(bus, d, P.POSITION_CONTROLLER_VELOCITY_KP, g["kd"])
            sdo_write_f(bus, d, P.POSITION_CONTROLLER_TORQUE_LIMIT, g["tlim"])
            rb = (sdo_read(bus, d, P.POSITION_CONTROLLER_POSITION_KP, timeout=0.05),
                  sdo_read(bus, d, P.POSITION_CONTROLLER_TORQUE_LIMIT, timeout=0.05))
            if None in rb or abs(rb[0] - g["kp"]) > 1e-3 or abs(rb[1] - g["tlim"]) > 1e-3:
                return False
            if np.isnan(q0[k]):
                return False
            sdo_write_f(bus, d, P.POSITION_CONTROLLER_POSITION_TARGET, q0[k])
        for d in IDS:
            bus.feed(d)
            if not set_mode_verified(bus, d, Mode.POSITION):
                return False
        return True
    mode = Mode.DAMPING if want == "damping" else Mode.IDLE
    ok = True
    for d in IDS:
        bus.feed(d)
        ok &= set_mode_verified(bus, d, mode)
    return ok


# ---------------------------------------------------------------- motion
def fault(m):
    with lock:
        S["fault"] = m
    release(m, "bad")


def release(m="토크를 끕니다 (damping → idle)", level="info"):
    with lock:
        if S["ctrl"] == "position":
            S["ctrl"] = "damping"
            S["release_at"] = time.time() + 2.0
        S["traj"] = None
        S["target_raw"] = None
        S["hold_since"] = None
        S["phase"] = "토크 끄는 중" if S["ctrl"] == "damping" else "대기"
    set_msg(m, level)


def q_rel_now():
    with lock:
        raw = S["raw"].copy()
        ref = S["ref"]
    return raw - ref if ref is not None else raw


def approach_seg(q_from, q_to):
    """Slow straight joint-space move to the recording's first frame (cosine profile, peak speed <= APPROACH_V)."""
    T = max(1.0, float(np.max(np.abs(q_to - q_from))) * (np.pi / 2) / APPROACH_V)
    tt = np.arange(0.0, T + 1e-9, DT)
    a = 0.5 - 0.5 * np.cos(np.pi * np.clip(tt / T, 0, 1))
    return tt, q_from[None, :] + a[:, None] * (q_to - q_from)[None, :]


def concat(segs):
    tt_all, qq_all, t_off = [], [], 0.0
    for tt, qq in segs:
        tt_all.append(tt + t_off)
        qq_all.append(qq)
        t_off += tt[-1] + DT
    return np.concatenate(tt_all), np.concatenate(qq_all)


def start_traj(tt, qq, phase):
    with lock:
        S["traj"] = (tt, qq)
        S["traj_t0"] = time.time() + 0.3
        S["target_raw"] = qq[0] + S["ref"]
        S["hold_since"] = None
        S["release_at"] = None
        S["fault"] = None
        S["phase"] = phase
        S["ctrl"] = "position"


def sequencer():
    errt = np.zeros(N)
    while True:
        t = time.time()
        with lock:
            ctrl, traj, ref = S["ctrl"], S["traj"], S["ref"]
            raw, seen = S["raw"].copy(), S["seen"].copy()
            # reference validity: any motor silent > SILENT_REF -> unconfirmed
            if S["ref_ok"] and np.any(t - seen > SILENT_REF):
                S["ref_ok"] = False
                S["msg"], S["level"] = "모터 응답이 끊겼습니다 (전원 꺼짐/재시작?). 팔을 늘어뜨리고 기준 확인을 다시 하세요.", "warn"
            if S["ref_ok"] and t - S.get("_sess_t", 0) > 1.0 and not np.any(np.isnan(raw)):
                S["_sess_t"] = t
                try:
                    with open(SESSION_JSON, "w") as f:
                        json.dump(dict(t=t, raw=raw.tolist()), f)
                except Exception:
                    pass
            if S["release_at"] and t > S["release_at"]:
                S["release_at"] = None
                S["ctrl"] = "idle"
                S["phase"] = "대기 (토크 꺼짐)"
            hold_since = S["hold_since"]
            rec = S["rec"]
        if rec is not None:
            q = raw - ref
            with lock:
                if S["rec"] is not None:
                    S["rec"]["rows"].append([t - rec["t0"], *q.tolist()])
                    if t - rec["t0"] > REC_MAX:
                        threading.Thread(target=rec_stop, daemon=True).start()
        if ref is not None and not np.any(np.isnan(raw)):
            hist.append((t, (raw - ref).tolist()))
        if ctrl == "position" and traj is not None and ref is not None:
            tt, qq = traj
            with lock:
                if S["bus_mode"] != ["position", "position"]:   # still switching -> keep the clock at the start
                    S["traj_t0"] = t + 0.1
                s = t - S["traj_t0"]
            if s >= tt[-1]:
                tgt_rel = qq[-1]
                if hold_since is None:
                    with lock:
                        S["hold_since"] = t
                        S["phase"] = "유지 중 (토크 켜짐)"
                    set_msg(f"동작 완료. 마지막 자세를 유지합니다. '토크 끄기'를 누르세요 ({HOLD_TIMEOUT:.0f}초 후 자동).", "ok")
                elif t - hold_since > HOLD_TIMEOUT:
                    release("유지 시간 초과 → 토크를 끕니다")
            else:
                k = min(max(int(s / DT), 0), len(tt) - 1)
                tgt_rel = qq[k]
            tgt_raw = tgt_rel + ref
            with lock:
                S["target_raw"] = tgt_raw
            if s > 0.1:
                err = np.abs(raw - tgt_raw)
                errt = np.where(err > ERR_LIM, errt + DT, 0.0)
                if np.any(errt > ERR_TIME):
                    i = int(np.argmax(errt))
                    fault(f"안전 정지: {LABELS[i]} 추종 오차 {err[i]:.2f} rad")
                    errt[:] = 0
                silent = t - seen > SILENT_POS
                if np.any(silent):
                    fault(f"안전 정지: {LABELS[int(np.argmax(silent))]} 응답 없음")
        else:
            errt[:] = 0
        time.sleep(DT)


# ---------------------------------------------------------------- operations
def job(fn):
    def run(*a):
        try:
            fn(*a)
        except Exception as e:
            set_msg(f"오류: {e}", "bad")
        finally:
            with lock:
                S["busy"] = False
    return run


def start(op, fn, *a, need_ref=True, need_idle=True):
    with lock:
        if S["busy"]:
            return False, "다른 작업이 진행 중입니다."
        if need_idle and S["ctrl"] != "idle":
            return False, "토크가 켜져 있습니다. 먼저 '토크 끄기'를 누르세요."
        if need_ref and not S["ref_ok"]:
            return False, "기준이 확인되지 않았습니다. 팔을 아래로 늘어뜨리고 '기준 확인'을 먼저 하세요."
        if S["rec"] is not None:
            return False, "녹화 중입니다."
        S["busy"], S["op"] = True, op
    set_msg(op + " 진행 중...")
    threading.Thread(target=fn, args=a, daemon=True).start()
    return True, ""


def sample_raw(dur):
    rows = []
    t0 = time.time()
    while time.time() - t0 < dur:
        with lock:
            rows.append(S["raw"].copy())
        time.sleep(DT)
    a = np.array(rows)
    return np.nanmean(a, 0), np.nanstd(a, 0), np.isnan(a).any(0)


@job
def op_ref_check():
    m, sd, missing = sample_raw(1.0)
    if missing.any():
        set_msg("응답 없는 모터가 있습니다: " + ", ".join(LABELS[i] for i in np.where(missing)[0]), "bad")
        return
    if np.max(sd) > 0.01:
        set_msg("팔이 움직이는 중입니다. 늘어뜨린 채로 가만히 두고 다시 누르세요.", "warn")
        return
    ref = load_ref()
    if ref is None:
        save_yaml(REF_YAML, dict(raw=[round(float(x), 5) for x in m], saved=time.strftime("%Y-%m-%d %H:%M:%S"),
                                 note="arms hanging straight down; raw driver positions (joint rad, gear -15)", labels=LABELS))
        with lock:
            S["ref"], S["ref_ok"], S["ref_check"], S["ref_pending"] = m, True, [0.0] * N, None
        set_msg("기준을 처음으로 저장했습니다. 이제 녹화와 재생을 할 수 있습니다.", "ok")
        return
    d = m - ref
    with lock:
        S["ref_check"] = d.tolist()
    if np.max(np.abs(d)) < REF_TOL:
        with lock:
            S["ref"], S["ref_ok"], S["ref_pending"] = ref, True, None
        set_msg(f"기준 일치 (최대 차이 {np.degrees(np.max(np.abs(d))):.1f}°). 저장된 기준을 그대로 씁니다.", "ok")
    else:
        with lock:
            S["ref_ok"], S["ref_pending"] = False, m.tolist()
        i = int(np.argmax(np.abs(d)))
        set_msg(f"저장된 기준과 다릅니다 (최대 {LABELS[i]} {np.degrees(d[i]):+.1f}°). 팔이 확실히 늘어뜨린 자세면 "
                "'이 자세를 새 기준으로 저장'을 누르세요. 기존 녹화는 새 기준에 맞춰 재생됩니다.", "warn")


@job
def op_ref_save():
    m, sd, missing = sample_raw(1.0)
    if missing.any() or np.max(sd) > 0.01:
        set_msg("응답 없는 모터가 있거나 팔이 움직이는 중입니다. 다시 시도하세요.", "bad")
        return
    save_yaml(REF_YAML, dict(raw=[round(float(x), 5) for x in m], saved=time.strftime("%Y-%m-%d %H:%M:%S"),
                             note="arms hanging straight down; raw driver positions (joint rad, gear -15)", labels=LABELS))
    with lock:
        S["ref"], S["ref_ok"], S["ref_check"], S["ref_pending"] = m, True, [0.0] * N, None
    set_msg("새 기준을 저장했습니다.", "ok")


@job
def op_play(fn, speed):
    d = np.load(os.path.join(REC_DIR, fn))
    rt, rq = d["t"], d["q"]
    if len(rt) < 5:
        set_msg("녹화가 너무 짧습니다.", "bad")
        return
    q = q_rel_now()
    if np.any(np.isnan(q)):
        set_msg("응답 없는 모터가 있어 재생할 수 없습니다.", "bad")
        return
    diff = q - rq[0]
    if np.max(np.abs(diff)) > APPROACH_MAX:
        i = int(np.argmax(np.abs(diff)))
        set_msg(f"재생 거부: 녹화 시작 자세가 너무 멉니다 ({LABELS[i]} {np.degrees(diff[i]):+.0f}°). 기준이 맞는지 확인하세요.", "bad")
        return
    # resample the recording at DT on the playback time axis
    pt = np.arange(0.0, rt[-1] / speed, DT)
    pq = np.stack([np.interp(pt * speed, rt, rq[:, j]) for j in range(N)], 1)
    seg0 = approach_seg(q, pq[0])
    tt, qq = concat([seg0, (pt, pq)])
    start_traj(tt, qq, f"재생 중: {fn}")
    with lock:
        S["last_played"] = fn
    set_msg(f"재생: 시작 자세로 이동 {seg0[0][-1]:.1f}초 (최대 차이 {np.degrees(np.max(np.abs(diff))):.0f}°) → {fn} {pt[-1]:.1f}초 (x{speed}). "
            "끝나면 마지막 자세를 유지합니다.")


def rec_start(name):
    with lock:
        if S["busy"] or S["ctrl"] != "idle" or not S["ref_ok"] or S["rec"] is not None:
            return False, "토크가 꺼져 있고 기준이 확인된 상태에서만 녹화할 수 있습니다."
        name = "".join(c for c in (name or "motion") if c.isalnum() or c in "-_가-힣") or "motion"
        S["rec"] = dict(name=name, t0=time.time(), rows=[])
        S["phase"] = "녹화 중 (토크 꺼짐)"
    set_msg("녹화 중입니다. 팔을 손으로 움직이세요. 끝나면 '녹화 정지'.", "info")
    return True, ""


def rec_continue(name):
    """While holding the last frame of a playback: torque off immediately and start recording from that exact pose."""
    with lock:
        if S["busy"] or S["rec"] is not None or not S["ref_ok"]:
            return False, "기준이 확인되고 다른 작업/녹화가 없을 때만 됩니다."
        if not (S["ctrl"] == "position" and S["hold_since"] is not None):
            return False, "재생이 끝나 마지막 자세를 유지하고 있을 때만 이어서 녹화할 수 있습니다."
        name = "".join(c for c in (name or "motion") if c.isalnum() or c in "-_가-힣") or "motion"
        S["traj"] = None
        S["target_raw"] = None
        S["hold_since"] = None
        S["release_at"] = None
        S["ctrl"] = "idle"          # straight to IDLE (no damping phase): the user is holding the arms
        S["rec"] = dict(name=name, t0=time.time(), rows=[], prev=S["last_played"])
        S["phase"] = "이어서 녹화 중 (토크 꺼짐)"
    set_msg(f"토크를 끄고 이어서 녹화합니다 (이전: {S['rec']['prev']}). 팔을 손으로 움직이세요. 끝나면 '녹화 정지'.", "info")
    return True, ""


def rec_stop():
    with lock:
        rec, S["rec"] = S["rec"], None
        S["phase"] = "대기"
    if rec is None:
        return False, "녹화 중이 아닙니다."
    a = np.array(rec["rows"])
    if len(a) < 10:
        set_msg("녹화가 너무 짧아 저장하지 않았습니다.", "warn")
        return True, ""
    ok = ~np.isnan(a[:, 1:]).any(1)
    a = a[ok]
    fn = f"{time.strftime('%Y%m%d_%H%M%S')}_{rec['name']}.npz"
    with lock:
        ref = S["ref"]
    np.savez(os.path.join(REC_DIR, fn), t=a[:, 0] - a[0, 0], q=a[:, 1:], ref=ref, labels=np.array(LABELS),
             prev=np.array(rec.get("prev") or ""))
    set_msg(f"저장했습니다: {fn} ({a[-1, 0] - a[0, 0]:.1f}초, {len(a)}프레임, 누락 제외 {int((~ok).sum())}개)", "ok")
    return True, ""


def restore_session():
    """Keep the confirmed reference across a page restart if the drivers were not power-cycled meanwhile.
    A power cycle re-references raw to within +-0.21 rad of the power-on pose, so if every joint still reads within
    0.05 rad of the last value saved while the reference was confirmed, the drivers kept counting -> still valid."""
    try:
        last = np.array(json.load(open(SESSION_JSON))["raw"], float)
    except Exception:
        return
    t0 = time.time()
    while time.time() - t0 < 5.0:
        with lock:
            raw = S["raw"].copy()
        if not np.any(np.isnan(raw)):
            d = np.abs(raw - last)
            if S["ref"] is not None and np.max(d) < 0.05:
                with lock:
                    S["ref_ok"] = True
                set_msg(f"페이지 재시작: 모터가 계속 켜져 있었고 자세도 그대로입니다 (최대 {np.degrees(np.max(d)):.1f}°). 기준을 유지합니다.", "ok")
            else:
                set_msg("페이지 재시작: 마지막 기록과 자세가 다릅니다. 팔을 늘어뜨리고 기준 확인을 하세요.", "warn")
            return
        time.sleep(0.2)


# ---------------------------------------------------------------- web
PAGE = r"""<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>BHL 상지 페이지</title>
<style>
:root{--bg:#0f1115;--card:#181b22;--fg:#e8eaf0;--mut:#8a90a0;--ok:#3fb950;--warn:#d29922;--bad:#f85149;--line:#2a2f3a;--acc:#1f6feb}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.45 system-ui,sans-serif;padding:16px;max-width:1200px;margin:auto}
h1{font-size:18px;margin:0 0 12px;display:flex;gap:10px;align-items:center;flex-wrap:wrap}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:12px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px}.mut{color:var(--mut);font-size:13px}
.badge{display:inline-block;padding:3px 10px;border-radius:99px;font-weight:600;font-size:13px;background:#333}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:13px}td,th{padding:4px 5px;border-bottom:1px solid var(--line);text-align:right}td:first-child,th:first-child{text-align:left}
button.act{padding:9px 14px;border-radius:8px;border:0;background:var(--acc);color:#fff;font-size:15px;cursor:pointer;margin:4px 4px 0 0}
button.act:disabled{opacity:.4;cursor:default}button.sec{background:#30363d}button.red{background:var(--bad);font-weight:700}
.msg{padding:10px 12px;border-radius:8px;margin-bottom:12px;border:1px solid var(--line)}
.step{display:flex;gap:12px;align-items:flex-start}.num{flex:0 0 30px;height:30px;border-radius:50%;background:#30363d;display:flex;align-items:center;justify-content:center;font-weight:700}
.num.done{background:var(--ok)}input,select{background:#0f1115;color:var(--fg);border:1px solid var(--line);border-radius:6px;padding:6px}
canvas{width:100%;display:block}ol{margin:6px 0 0 18px;padding:0}li{margin:2px 0}.recrow{cursor:pointer}.recrow.on{background:#1f6feb33}
#stopbtn{position:sticky;top:8px;z-index:9;width:100%;padding:14px;font-size:18px}
</style></head><body>
<h1>BHL 상지 페이지 <span id="phase" class="badge">-</span> <span id="refb" class="badge">-</span></h1>
<button class="act red" id="stopbtn" onclick="post('stop')">■ 정지 (토크 끄기)</button>
<div id="msg" class="msg" style="margin-top:10px">-</div>
<div class="grid">
 <div class="card"><div class="step"><div class="num" id="n1">1</div><div style="flex:1">
  <b>기준 확인 (전원을 켤 때마다)</b>
  <ol><li>양팔을 <b>아래로 축 늘어뜨린 자세</b>로 둔 채 팔 전원을 켭니다.</li><li>팔을 건드리지 않은 채 버튼을 누릅니다 (1초).</li></ol>
  <button class="act" onclick="post('refcheck')">기준 확인</button>
  <button class="act sec" id="refsave" style="display:none" onclick="if(confirm('지금 자세(팔을 축 늘어뜨린 자세)를 새 기준으로 저장할까요?'))post('refsave')">이 자세를 새 기준으로 저장</button>
  <div class="mut" id="refinfo"></div></div></div></div>
 <div class="card"><div class="step"><div class="num" id="n2">2</div><div style="flex:1">
  <b>녹화 이어 붙이기 (모든 동작은 녹화로)</b>
  <ol><li>첫 녹화: 팔을 늘어뜨린 자세에서 시작해 <b>home 자세까지</b> 손으로 옮깁니다 (예: <code>rest_to_home</code>).</li>
  <li>다음 녹화: home 자세에서 시작해 작업 동작을 합니다. 끝 자세가 다음 녹화의 시작 자세가 됩니다.</li>
  <li>재생: 지금 자세에서 녹화 시작 자세로 <b>천천히 먼저 이동</b>(최대 0.4 rad/s)한 뒤 녹화를 재생합니다.</li>
  <li>재생이 끝나면 마지막 자세를 유지하므로, 바로 다음 녹화를 재생하면 됩니다.</li></ol></div></div></div>
 <div class="card"><div class="step"><div class="num" id="n3">3</div><div style="flex:1">
  <b>녹화 (토크 꺼짐, 손으로 움직이기)</b>
  <div style="margin-top:6px"><input id="recname" placeholder="동작 이름 (예: pick)" style="width:60%"></div>
  <button class="act" id="recbtn" onclick="post('recstart',{name:document.getElementById('recname').value})">녹화 시작</button>
  <button class="act sec" onclick="post('recstop')">녹화 정지 및 저장</button>
  <button class="act" id="contbtn" style="background:#8957e5" onclick="if(confirm('팔을 손으로 받치고 있나요? 누르면 토크가 바로 꺼지고 지금 자세에서 녹화가 시작됩니다.'))post('reccont',{name:document.getElementById('recname').value})">이어서 녹화 (재생 끝 자세에서)</button>
  <div class="mut">이어서 녹화: 재생이 끝나 마지막 자세를 유지하는 동안, <b>팔을 손으로 받친 뒤</b> 누르세요. 토크가 바로 꺼집니다.</div>
  <div class="mut" id="recinfo">최대 300초. 녹화는 토크가 꺼진 상태에서만 됩니다.</div></div></div></div>
 <div class="card"><div class="step"><div class="num" id="n4">4</div><div style="flex:1">
  <b>재생</b><div class="mut">녹화를 고르고 재생합니다. 시작 자세가 다르면 먼저 천천히 그 자세로 이동합니다.</div>
  <table id="recs" style="margin-top:6px"></table>
  <div style="margin-top:6px">속도 <select id="speed"><option value="0.25">x0.25</option><option value="0.5" selected>x0.5</option><option value="0.75">x0.75</option><option value="1">x1.0</option></select>
</div>
  <button class="act" onclick="play()">재생</button>
  <button class="act sec" onclick="post('stop')">토크 끄기 (팔이 천천히 내려옴)</button>
  <button class="act sec" onclick="delrec()">선택 녹화 삭제</button>
  <canvas id="recplot" width="1000" height="160" style="margin-top:6px"></canvas></div></div></div>
</div>
<div class="card" style="margin-top:12px"><div class="mut">최근 15초 관절 위치 (기준 대비, deg) — 왼팔 실선, 오른팔 점선</div><canvas id="plot" width="1100" height="220"></canvas></div>
<div class="grid" style="margin-top:12px">
 <div class="card"><b>모터 상태</b><table id="mot" style="margin-top:6px"></table></div>
 <div class="card"><b>재생 게인</b> <span class="mut">(RAM에만 씀, 드라이버 플래시 저장 안 함. 다음 토크 켜기부터 적용)</span>
  <div style="margin-top:6px">kp <input id="kp" size="4"> kd <input id="kd" size="4"> 토크 제한(Nm) <input id="tlim" size="4">
  <button class="act sec" onclick="post('gains',{kp:+kp.value,kd:+kd.value,tlim:+tlim.value})">적용</button></div>
  <div class="mut" style="margin-top:6px">kp 3 / 토크 1 Nm는 팔꿈치를 들어 올리지 못했습니다 (12-09). 안전장치: 추종 오차 0.6 rad 0.3초, 응답 없음 0.2초 → 정지.</div></div>
</div>
<script>
const C={ok:'#3fb950',warn:'#d29922',bad:'#f85149',info:'#58a6ff'};const COL=['#58a6ff','#f0883e','#3fb950','#d2a8ff','#ff7b72'];
let SEL=null,gainsInit=false,RECS=[];
async function post(op,body){const r=await fetch('/api/'+op,{method:'POST',body:JSON.stringify(body||{})});const j=await r.json();if(!j.ok)alert(j.msg)}
function play(){if(!SEL){alert('녹화를 선택하세요');return}post('play',{file:SEL,speed:+document.getElementById('speed').value})}
function delrec(){if(!SEL){alert('녹화를 선택하세요');return}if(confirm(SEL+' 를 삭제할까요?'))post('delete',{file:SEL}).then(()=>{SEL=null})}
async function selrec(f){SEL=f;const d=await (await fetch('/rec?f='+encodeURIComponent(f))).json();drawLines(document.getElementById('recplot'),d.t,d.q,d.t[d.t.length-1]||1,0)}
function drawLines(cv,ts,qs,span,t0){const g=cv.getContext('2d'),W=cv.width,H=cv.height;g.clearRect(0,0,W,H);if(!ts.length)return;
 let lo=1e9,hi=-1e9;qs.forEach(q=>q.forEach(v=>{lo=Math.min(lo,v);hi=Math.max(hi,v)}));lo=Math.min(lo,-10);hi=Math.max(hi,10);
 const y=v=>H-8-(v-lo)/(hi-lo)*(H-16);g.strokeStyle='#2a2f3a';g.beginPath();g.moveTo(0,y(0));g.lineTo(W,y(0));g.stroke();g.fillStyle='#8a90a0';g.fillText(hi.toFixed(0)+'°',2,12);g.fillText(lo.toFixed(0)+'°',2,H-2);
 for(let j=0;j<10;j++){g.strokeStyle=COL[j%5];g.setLineDash(j<5?[]:[5,4]);g.beginPath();ts.forEach((t,i)=>{const X=(t-t0)/span*W,Y=y(qs[i][j]);i?g.lineTo(X,Y):g.moveTo(X,Y)});g.stroke()}g.setLineDash([])}
async function tick(){let r;try{r=await (await fetch('/state')).json()}catch(e){document.getElementById('msg').textContent='페이지 서버 연결 안 됨';return}
 const ph=document.getElementById('phase');ph.textContent=r.phase;ph.style.background=r.ctrl=='position'?'#1f6feb':r.rec?'#8957e5':'#333';
 const rb=document.getElementById('refb');rb.textContent=r.ref_ok?'기준 확인됨':'기준 미확인';rb.style.background=r.ref_ok?'#238636':'#9e6a03';
 const ms=document.getElementById('msg');ms.textContent=r.msg||'팔을 늘어뜨린 채 전원을 켜고, 1번 기준 확인부터 하세요.';ms.style.borderColor=C[r.level]||'#2a2f3a';ms.style.color=C[r.level]||'';
 document.getElementById('n1').classList.toggle('done',r.ref_ok);
 document.getElementById('refsave').style.display=r.ref_pending?'':'none';
 document.getElementById('refinfo').textContent=r.ref_check?'저장된 기준과 차이(°): '+r.ref_check.map(v=>(v*57.3).toFixed(1)).join(', '):(r.ref_saved?'저장된 기준: '+r.ref_saved:'저장된 기준 없음 (첫 확인 때 저장됩니다)');
 document.getElementById('recinfo').textContent=r.rec?`녹화 중: ${r.rec.name} ${r.rec.dur.toFixed(1)}초`:'최대 300초. 녹화는 토크가 꺼진 상태에서만 됩니다.';
 document.getElementById('contbtn').disabled=!r.holding;
 if(!gainsInit){['kp','kd','tlim'].forEach(k=>document.getElementById(k).value=r.gains[k]);gainsInit=true}
 RECS=r.recs;const md=a=>{if(r.q.some(v=>v==null))return null;return Math.max(...a.map((v,i)=>Math.abs(v-r.q[i])))};
 document.getElementById('recs').innerHTML='<tr><th>녹화</th><th>길이</th><th>시작 자세와 차이</th></tr>'+(r.recs.map(x=>{const d=md(x.q0);const ok=d!=null&&d<=r.start_tol;
  return `<tr class="recrow" data-f="${x.file}"><td>${x.file}</td><td>${x.dur.toFixed(1)}초</td><td style="color:${d==null?'':ok?C.ok:C.warn}">${d==null?'-':(d*57.3).toFixed(0)+'°'+(ok?' 바로 시작':' 이동 후 시작')}</td></tr>`}).join('')||'<tr><td>녹화 없음</td><td></td><td></td></tr>');
 document.querySelectorAll('.recrow').forEach(e=>e.classList.toggle('on',e.dataset.f==SEL));
 document.getElementById('mot').innerHTML='<tr><th>관절</th><th>위치(°)</th><th>목표(°)</th><th>응답</th><th>모드</th><th>에러</th></tr>'+r.labels.map((l,i)=>{const ok=r.age[i]<1;return `<tr><td>${l}</td><td>${r.q[i]==null?'-':(r.q[i]*57.3).toFixed(1)}</td><td>${r.tgt?(r.tgt[i]*57.3).toFixed(1):'-'}</td><td style="color:${ok?C.ok:C.bad}">${ok?'OK':'없음'}</td><td>${r.mode[i]??'-'}</td><td style="color:${r.err[i]?C.warn:''}">${r.err[i]??'-'}</td></tr>`}).join('');
 const h=r.hist;if(h.length){drawLines(document.getElementById('plot'),h.map(e=>e[0]),h.map(e=>e[1].map(v=>v*57.3)),15,r.now-15)}}
document.getElementById('recs').onmousedown=e=>{const tr=e.target.closest('.recrow');if(tr)selrec(tr.dataset.f)};
setInterval(tick,200);tick();
</script></body></html>"""


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def reply(self, obj=None, body=None, ctype="application/json"):
        body = body if body is not None else json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        if u.path == "/state":
            now = time.time()
            with lock:
                ref = S["ref"]
                q = S["raw"] - ref if ref is not None else S["raw"]
                tgt = None if S["target_raw"] is None or ref is None else (S["target_raw"] - ref).tolist()
                st = dict(now=now, phase=S["phase"], ctrl=S["ctrl"], ref_ok=S["ref_ok"], ref_check=S["ref_check"],
                          ref_pending=S["ref_pending"] is not None, start_tol=START_TOL, msg=S["msg"], level=S["level"], gains=S["gains"],
                          q=[None if np.isnan(x) else float(x) for x in q], tgt=tgt,
                          age=[float(now - s) for s in S["seen"]], labels=LABELS,
                          mode=[None if m is None else MODE_NAMES.get(m, hex(m)) for m in S["mode"]], err=S["err"],
                          holding=S["ctrl"] == "position" and S["hold_since"] is not None,
                          rec=None if S["rec"] is None else dict(name=S["rec"]["name"], dur=now - S["rec"]["t0"]))
            try:
                st["ref_saved"] = yaml.safe_load(open(REF_YAML)).get("saved")
            except Exception:
                st["ref_saved"] = None
            st["recs"] = list_recs()
            st["hist"] = [(t, q) for t, q in list(hist)[::2]]
            self.reply(st)
        elif u.path == "/rec":
            fn = os.path.basename(parse_qs(u.query).get("f", [""])[0])
            try:
                d = np.load(os.path.join(REC_DIR, fn))
                step = max(1, len(d["t"]) // 600)
                self.reply(dict(t=d["t"][::step].tolist(), q=np.degrees(d["q"][::step]).tolist()))
            except Exception:
                self.reply(dict(t=[], q=[]))
        else:
            self.reply(body=PAGE.encode(), ctype="text/html; charset=utf-8")

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0) or 0)
        try:
            arg = json.loads(self.rfile.read(n) or b"{}")
        except Exception:
            arg = {}
        op = self.path.rsplit("/", 1)[-1]
        if op == "stop":
            with lock:
                rec_on = S["rec"] is not None
            if rec_on:
                rec_stop()
            release("정지: 토크를 끕니다 (damping → idle)", "warn")
            ok, msg = True, ""
        elif op == "refcheck":
            ok, msg = start("기준 확인", op_ref_check, need_ref=False)
        elif op == "refsave":
            ok, msg = start("기준 저장", op_ref_save, need_ref=False)
        elif op == "recstart":
            ok, msg = rec_start(str(arg.get("name", "")))
        elif op == "reccont":
            ok, msg = rec_continue(str(arg.get("name", "")))
        elif op == "recstop":
            ok, msg = rec_stop()
        elif op == "play":
            fn = os.path.basename(str(arg.get("file", "")))
            sp = float(arg.get("speed", 0.5))
            if not os.path.exists(os.path.join(REC_DIR, fn)):
                ok, msg = False, "녹화 파일이 없습니다."
            elif not 0.1 <= sp <= 1.0:
                ok, msg = False, "속도는 0.1~1.0"
            else:
                ok, msg = start("재생 준비", op_play, fn, sp, need_idle=False)
        elif op == "delete":
            fn = os.path.basename(str(arg.get("file", "")))
            p = os.path.join(REC_DIR, fn)
            if fn.endswith(".npz") and os.path.exists(p):
                os.replace(p, p + ".deleted")
                ok, msg = True, ""
            else:
                ok, msg = False, "파일이 없습니다."
        elif op == "gains":
            try:
                g = {k: float(arg[k]) for k in ("kp", "kd", "tlim")}
                bad = [k for k in g if not 0 < g[k] <= GAIN_MAX[k]]
                if bad:
                    ok, msg = False, f"범위 초과: {bad} (최대 {GAIN_MAX})"
                else:
                    with lock:
                        S["gains"] = g
                    with open(GAINS_YAML, "w") as f:
                        yaml.safe_dump(g, f)
                    ok, msg = True, ""
                    set_msg(f"게인 변경: kp {g['kp']} kd {g['kd']} 토크 {g['tlim']} Nm (다음 토크 켜기부터 적용)")
            except Exception:
                ok, msg = False, "숫자를 입력하세요"
        else:
            ok, msg = False, "알 수 없는 요청"
        self.reply(dict(ok=ok, msg=msg))


if __name__ == "__main__":
    S["ref"] = load_ref()
    try:
        S["gains"].update({k: float(v) for k, v in yaml.safe_load(open(GAINS_YAML)).items() if k in GAIN_MAX})
    except Exception:
        pass
    threading.Thread(target=restore_session, daemon=True).start()
    for bi, (ch, _) in enumerate(BUSES):
        threading.Thread(target=bus_loop, args=(bi, ch), daemon=True).start()
    threading.Thread(target=sequencer, daemon=True).start()
    print(f"BHL arm page: http://localhost:{HTTP_PORT}  (arms only: can0 left, can1 right; legs untouched)", flush=True)
    ThreadingHTTPServer(("0.0.0.0", HTTP_PORT), H).serve_forever()
