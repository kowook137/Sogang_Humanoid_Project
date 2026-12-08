"""BHL robot page: live posture (IMU) monitor + joint zero calibration (2026-12-03).

  http://localhost:8765

Posture tab: listens to the state packets build/main already sends every control loop to UDP 10002, so it runs
alongside build/main without touching the IMU or CAN. Orientation = exactly what the policy sees (D435i axes mapped
to the robot frame, mount tilt removed (17.9 deg, 2026-12-06 19:06 zero), Mahony filter, gyro after the 25 Hz notch).

Calibration tab: talks to the leg motors over CAN (read-only: position readings, no motion). Only allowed while
build/main is NOT running. Must be redone after every motor power-up (single-turn encoders).
  knees       : limit method (fully straight = 0), 15 s flex/extend recording, limit = most extended reading
  hips, ankle pitch, ankle roll : pose method, legs straight and both soles flat on the floor = 0
  (2026-12-03: the ankle-roll limit method was off by up to 6.7 deg when the foot was pressed hard -> pose method)
Writes calibration.yaml (cwd = lowlevel dir) and keeps timestamped copies in recoil_fw_builds/.

usage (lowlevel dir):  ../../.venv_sim2sim/bin/python scripts/imu_monitor.py
"""
import json, math, os, shutil, socket, struct, sys, threading, time, collections
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import numpy as np
import yaml

sys.path.insert(0, ".")
import berkeley_humanoid_lite_lowlevel.recoil as r          # noqa: E402
from berkeley_humanoid_lite_lowlevel.recoil.core import CANFrame  # noqa: E402

UDP_PORT, HTTP_PORT, N = 10002, 8765, 35
JOINTS = ["L hip_roll", "L hip_yaw", "L hip_pitch", "L knee", "L ankle_pitch", "L ankle_roll",
          "R hip_roll", "R hip_yaw", "R hip_pitch", "R knee", "R ankle_pitch", "R ankle_roll"]
RL_INIT = [0, 0, -0.2, 0.4, -0.3, 0, 0, 0, -0.2, 0.4, -0.3, 0]
MODES = {0: "ERROR", 1: "IDLE", 2: "RL_INIT", 3: "RL_RUNNING"}
# CAN map (bus, id) in humanoid.py order, verified 2026-11-19; joint directions measured 2026-11-19
CAN_MAP = [("can2", 6), ("can2", 1), ("can2", 2), ("can2", 3), ("can2", 4), ("can2", 5),
           ("can3", 2), ("can3", 4), ("can3", 6), ("can3", 8), ("can3", 12), ("can3", 14)]
DIR = np.array([-1, 1, -1, -1, -1, -1, 1, -1, -1, -1, 1, -1], dtype=float)
KNEES = [3, 9]
POSE = [0, 1, 2, 4, 5, 6, 7, 8, 10, 11]
CAL_YAML = "calibration.yaml"
SESSION = "calibration_session.json"
BACKUP_DIR = "/home/wook/Airlab/project/recoil_fw_builds"

lock = threading.Lock()
latest = None
hist = collections.deque(maxlen=25 * 20)   # 20 s at 25 Hz


# ---------------------------------------------------------------- posture (UDP from build/main)
def projected_gravity(q):
    w, x, y, z = q
    return -2 * (x * z - w * y), -2 * (y * z + w * x), -(w * w - x * x - y * y + z * z)


def udp_loop():
    global latest
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("0.0.0.0", UDP_PORT))
    while True:
        data, _ = s.recvfrom(4096)
        if len(data) != 4 * N:
            continue
        v = struct.unpack(f"{N}f", data)
        gx, gy, gz = projected_gravity(v[0:4])
        n = math.sqrt(gx * gx + gy * gy + gz * gz) or 1.0
        gx, gy, gz = gx / n, gy / n, gz / n
        st = dict(t=time.time(),
                  pitch=math.degrees(math.asin(max(-1, min(1, gx)))),     # + = leaning forward
                  roll=math.degrees(math.asin(max(-1, min(1, -gy)))),     # + = leaning right
                  tilt=math.degrees(math.acos(max(-1, min(1, -gz)))),
                  gyro=list(v[4:7]), q=list(v[7:19]), dq=list(v[19:31]),
                  mode=MODES.get(int(round(v[31])), str(v[31])), cmd=list(v[32:35]))
        with lock:
            latest = st
            hist.append((st["t"], st["pitch"], st["roll"], max(abs(st["gyro"][0]), abs(st["gyro"][1]))))


def main_running():
    with lock:
        return latest is not None and time.time() - latest["t"] < 1.0


# ---------------------------------------------------------------- calibration (CAN, read-only)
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


cal = dict(busy=False, op="", progress=0.0, live=None, msg="", level="info", status=None, angles=None, pose=None)
cal_lock = threading.Lock()


TRIM_FILE = "imu_trim.txt"   # read live by build/main every 0.5 s (csrc/imu_d435i.cpp poll_trim)


def read_trim():
    try:
        p, r = [float(x) for x in open(TRIM_FILE).read().split()[:2]]
        return p, r
    except Exception:
        return 0.0, 0.0


def write_trim(p, r):
    p, r = max(-15.0, min(15.0, p)), max(-15.0, min(15.0, r))
    with open(TRIM_FILE + ".tmp", "w") as f:
        f.write(f"{p:.3f} {r:.3f}\n")
    os.replace(TRIM_FILE + ".tmp", TRIM_FILE)
    with open(os.path.join(BACKUP_DIR, "imu_trim_history.txt"), "a") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {p:.3f} {r:.3f}\n")
    return p, r


def load_session():
    """Knee results older than 1 h are dropped (the zero is lost at every motor power-up)."""
    try:
        s = json.load(open(SESSION))
    except Exception:
        return {}
    now = time.time()
    return {k: v for k, v in s.items() if isinstance(v, dict) and now - v.get("t", 0) < 3600}


def save_session(s):
    json.dump(s, open(SESSION, "w"), indent=1)


def set_msg(m, level="info"):
    cal["msg"], cal["level"] = m, level


def open_buses():
    return {ch: SafeBus(ch) for ch in ("can2", "can3")}


def close_buses(b):
    for x in b.values():
        try:
            x.stop()
        except Exception:
            pass


def read_pos(b, i):
    ch, d = CAN_MAP[i]
    v = b[ch]._read_parameter_f32(d, r.Parameter.POSITION_CONTROLLER_POSITION_MEASURED, timeout=0.05)
    return None if v is None else v * DIR[i]


def sample_all(b, dur=1.0):
    s = {i: [] for i in range(12)}
    t0 = time.time()
    while time.time() - t0 < dur:
        for i in range(12):
            v = read_pos(b, i)
            if v is not None:
                s[i].append(v)
    return s


def offsets_now():
    try:
        return list(yaml.safe_load(open(CAL_YAML))["position_offsets"])
    except Exception:
        return None


def write_offsets(off, tag):
    ts = time.strftime("%Y%m%d_%H%M%S")
    if os.path.exists(CAL_YAML):
        shutil.copy(CAL_YAML, os.path.join(BACKUP_DIR, f"calibration_before_{ts}.yaml"))
    yaml.dump({"position_offsets": [float(o) for o in off]}, open(CAL_YAML, "w"))
    shutil.copy(CAL_YAML, os.path.join(BACKUP_DIR, f"calibration_{tag}_{ts}.yaml"))
    return ts


def job(fn):
    def run(*a):
        try:
            fn(*a)
        except Exception as e:
            set_msg(f"오류: {e}", "bad")
        finally:
            cal["busy"] = False
            cal["live"] = None
    return run


@job
def op_status():
    b = open_buses()
    P = r.Parameter
    rows = []
    try:
        for i, (ch, d) in enumerate(CAN_MAP):
            bus = b[ch]

            def rd(p, kind="f"):
                f = {"f": bus._read_parameter_f32, "u": bus._read_parameter_u32}[kind]
                for _ in range(4):
                    v = f(d, getattr(P, p), timeout=0.15)
                    if v is not None:
                        return v
                return None
            pos = rd("POSITION_CONTROLLER_POSITION_MEASURED")
            if pos is None:      # no reply: skip the other reads (keeps the check fast when power is off)
                rows.append(dict(name=JOINTS[i], bus=f"{ch}:{d}", ok=False, err=None, gear=None, vbus=None))
                cal["progress"] = (i + 1) / 12
                continue
            rows.append(dict(name=JOINTS[i], bus=f"{ch}:{d}", ok=True, err=rd("ERROR", "u"),
                             gear=rd("POSITION_CONTROLLER_GEAR_RATIO"), vbus=rd("POWERSTAGE_BUS_VOLTAGE_MEASURED")))
            cal["progress"] = (i + 1) / 12
    finally:
        close_buses(b)
    cal["status"] = rows
    bad = [x["name"] for x in rows if not x["ok"]]
    if bad:
        if len(bad) == 12:
            set_msg("12개 모두 응답 없음: 모터 전원이 꺼져 있거나, PC 재부팅 후 CAN을 아직 안 올린 상태입니다 "
                    "(sudo bash /home/wook/Airlab/project/recoil_fw_builds/can_up.sh). 전원 직후라면 몇 초 뒤 다시 확인하세요.", "bad")
        else:
            set_msg("응답 없는 모터: " + ", ".join(bad) + ". 전원 직후라면 몇 초 뒤 다시 확인하세요.", "bad")
    elif any(x["err"] not in (0, None) for x in rows):
        set_msg("에러 코드가 있는 드라이버가 있습니다 (표 참고).", "warn")
    else:
        set_msg("12개 모터 모두 정상 응답 (에러 0).", "ok")


@job
def op_knee(i, dur):
    b = open_buses()
    vals = []
    t0 = time.time()
    try:
        while time.time() - t0 < dur:
            v = read_pos(b, i)
            if v is not None:
                vals.append(v)
                cal["live"] = v
            cal["progress"] = (time.time() - t0) / dur
            time.sleep(0.02)
    finally:
        close_buses(b)
    if not vals:
        set_msg(f"{JOINTS[i]}: 데이터 없음 (모터 응답 없음).", "bad")
        return
    lo, hi = min(vals), max(vals)
    rng = math.degrees(hi - lo)
    ext, inside = 0, False
    for x in vals:
        if x < lo + 0.02 and not inside:
            ext, inside = ext + 1, True
        elif x > lo + 0.1:
            inside = False
    s = load_session()
    s[str(i)] = dict(limit=lo, range_deg=rng, extensions=ext, last=vals[-1], t=time.time())
    save_session(s)
    if rng < 20:
        set_msg(f"{JOINTS[i]}: 움직인 범위가 {rng:.1f}° 뿐입니다. 다른 다리를 움직였거나 움직이지 않은 것 같습니다. 다시 측정하세요.", "bad")
    elif ext < 2 and math.degrees(vals[-1] - lo) > 3:
        set_msg(f"{JOINTS[i]}: 범위 {rng:.0f}°, 끝까지 편 값에 {ext}번 도달. 끝까지 편 상태로 끝내지 않았습니다. "
                f"리밋은 저장했지만, 확실하게 하려면 다시 측정하세요.", "warn")
    else:
        set_msg(f"{JOINTS[i]}: 정상. 범위 {rng:.0f}°, 끝까지 편 값에 {ext}번 도달.", "ok")


@job
def op_pose():
    s = load_session()
    miss = [JOINTS[i] for i in KNEES if str(i) not in s]
    if miss:
        set_msg("먼저 무릎 측정을 하세요: " + ", ".join(miss), "bad")
        return
    b = open_buses()
    try:
        cal["progress"] = 0.3
        smp = sample_all(b, 1.0)
    finally:
        close_buses(b)
    if any(len(smp[i]) == 0 for i in range(12)):
        set_msg("응답 없는 모터가 있어 저장하지 않았습니다.", "bad")
        return
    mean = [float(np.mean(smp[i])) for i in range(12)]
    off = [0.0] * 12
    for i in POSE:
        off[i] = mean[i]
    for i in KNEES:
        off[i] = s[str(i)]["limit"]            # ideal straight knee = 0
    ts = write_offsets(off, "page")
    s["written"] = dict(ts=ts, t=time.time())
    save_session(s)
    cal["pose"] = mean
    cal["angles"] = [math.degrees(mean[i] - off[i]) for i in range(12)]
    kn = [cal["angles"][i] for i in KNEES]
    if max(abs(x) for x in kn) > 3:
        set_msg(f"저장 완료 ({CAL_YAML}). 무릎이 지금 {kn[0]:+.1f}° / {kn[1]:+.1f}°입니다. 무릎을 끝까지 편 상태가 맞다면 "
                "아래 '선택한 관절을 지금 자세 기준 0°로'에서 무릎을 선택해 맞추세요.", "warn")
    else:
        set_msg(f"저장 완료 ({CAL_YAML}, 백업 {BACKUP_DIR}). 캘리브레이션이 끝났습니다.", "ok")


@job
def op_angles():
    off = offsets_now()
    if off is None:
        set_msg(f"{CAL_YAML}이 없습니다.", "bad")
        return
    b = open_buses()
    try:
        smp = sample_all(b, 0.5)
    finally:
        close_buses(b)
    cal["angles"] = [None if not smp[i] else math.degrees(float(np.mean(smp[i])) - off[i]) for i in range(12)]
    set_msg("현재 관절 각도를 읽었습니다 (저장된 캘리브레이션 기준).", "info")


@job
def op_zero(idx):
    off = offsets_now()
    if off is None:
        set_msg(f"{CAL_YAML}이 없습니다.", "bad")
        return
    b = open_buses()
    try:
        smp = sample_all(b, 1.0)
    finally:
        close_buses(b)
    for i in idx:
        if smp[i]:
            off[i] = float(np.mean(smp[i]))
    write_offsets(off, "zero")
    cal["angles"] = [None if not smp[i] else math.degrees(float(np.mean(smp[i])) - off[i]) for i in range(12)]
    set_msg("지금 자세를 0°로 맞췄습니다: " + ", ".join(JOINTS[i] for i in idx), "ok")


def start(op, fn, *a):
    with cal_lock:
        if cal["busy"]:
            return False, "다른 작업이 진행 중입니다."
        if main_running():
            return False, "build/main이 실행 중입니다. 터미널 2를 종료한 뒤 캘리브레이션하세요 (CAN을 같이 쓰면 안 됩니다)."
        cal.update(busy=True, op=op, progress=0.0, live=None)
        set_msg(op + " 진행 중...", "info")
    threading.Thread(target=fn, args=a, daemon=True).start()
    return True, ""


# ---------------------------------------------------------------- web
PAGE = r"""<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>BHL 로봇 페이지</title>
<style>
:root{--bg:#0f1115;--card:#181b22;--fg:#e8eaf0;--mut:#8a90a0;--ok:#3fb950;--warn:#d29922;--bad:#f85149;--line:#2a2f3a;--acc:#1f6feb}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.45 system-ui,sans-serif;padding:16px;max-width:1200px;margin:auto}
h1{font-size:18px;margin:0 0 12px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:12px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px}
.big{font-size:44px;font-weight:700;font-variant-numeric:tabular-nums}.mut{color:var(--mut);font-size:13px}
.row{display:flex;justify-content:space-between;gap:8px;font-variant-numeric:tabular-nums}
.badge{display:inline-block;padding:3px 10px;border-radius:99px;font-weight:600;font-size:13px}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:13px}td,th{padding:4px 5px;border-bottom:1px solid var(--line);text-align:right}td:first-child,th:first-child{text-align:left}
canvas{width:100%;display:block}
.tabs{display:flex;gap:6px;margin-bottom:12px}.tab{padding:8px 14px;border-radius:8px;border:1px solid var(--line);background:var(--card);color:var(--fg);cursor:pointer;font-size:15px}
.tab.on{background:var(--acc);border-color:var(--acc)}
button.act{padding:9px 14px;border-radius:8px;border:0;background:var(--acc);color:#fff;font-size:15px;cursor:pointer}
button.act:disabled{opacity:.4;cursor:default}button.sec{background:#30363d}
.step{display:flex;gap:12px;align-items:flex-start}.num{flex:0 0 30px;height:30px;border-radius:50%;background:#30363d;display:flex;align-items:center;justify-content:center;font-weight:700}
.num.done{background:var(--ok)}.msg{padding:10px 12px;border-radius:8px;margin-bottom:12px;border:1px solid var(--line)}
.bar{height:8px;background:#30363d;border-radius:4px;overflow:hidden;margin-top:6px}.bar>div{height:100%;background:var(--acc)}
ol{margin:6px 0 0 18px;padding:0}li{margin:2px 0}
</style></head><body>
<h1>BHL 로봇 페이지 <span id="mode" class="badge" style="background:#333">-</span> <span id="age" class="mut"></span></h1>
<div class="tabs"><button class="tab on" id="t1" onclick="tab(1)">자세 모니터</button><button class="tab" id="t2" onclick="tab(2)">관절 캘리브레이션</button></div>

<div id="p1"><div class="grid">
 <div class="card"><div class="mut">몸통 기울기 (정책이 보는 값)</div><div id="verdict" class="big">-</div>
  <div class="row"><span>앞뒤 (pitch)</span><b id="pitch">-</b></div><div class="row"><span>좌우 (roll)</span><b id="roll">-</b></div>
  <div class="row"><span>전체 기울기</span><b id="tilt">-</b></div>
  <div class="mut" style="margin-top:8px">초록 1.5° 이내 · 노랑 4° 이내 · 빨강 4° 초과. <b>p를 누르기 전 초록으로 맞추세요.</b></div></div>
 <div class="card"><div class="mut">IMU 영점 (build/main 실행 중 실시간 적용, 1~2초에 걸쳐 부드럽게 바뀜)</div>
  <div class="row"><span>현재 보정값</span><b id="trim">-</b></div>
  <button class="act" style="margin-top:6px;width:100%" onclick="if(confirm('지금 자세를 똑바름(0°)으로 정합니다. 로봇이 실제로 똑바른가요?'))post('trimzero')">지금 자세 = 똑바름 (0°)</button>
  <div class="mut" style="margin-top:8px">미세 조정: 정책이 보는 기울기를 0.5°씩 옮깁니다</div>
  <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;margin-top:4px">
   <button class="act sec" onclick="post('trimnudge',{dp:-0.5})">앞으로 기운 것으로 +0.5°</button><button class="act sec" onclick="post('trimnudge',{dp:0.5})">뒤로 기운 것으로 +0.5°</button>
   <button class="act sec" onclick="post('trimnudge',{dr:-0.5})">오른쪽 기운 것으로 +0.5°</button><button class="act sec" onclick="post('trimnudge',{dr:0.5})">왼쪽 기운 것으로 +0.5°</button></div>
  <button class="act sec" style="margin-top:6px" onclick="if(confirm('보정값을 0으로 되돌릴까요?'))post('trimreset')">보정 0으로</button></div>
 <div class="card"><div class="mut">수평계 (위에서 본 기울기, 원 하나 = 2°)</div><canvas id="level" width="300" height="300"></canvas></div>
 <div class="card"><div class="mut">몸통 각속도 (rad/s, 25 Hz 노치 필터 후)</div>
  <div class="row"><span>roll rate</span><b id="gx">-</b></div><div class="row"><span>pitch rate</span><b id="gy">-</b></div><div class="row"><span>yaw rate</span><b id="gz">-</b></div>
  <div class="mut" style="margin-top:6px">안전장치: roll/pitch rate 3.0 rad/s 2스텝 연속 → 댐핑. 조용히 서 있으면 0.1 이하.</div>
  <div class="mut" style="margin-top:6px">명령 vx / vy / yaw: <b id="cmd">-</b> (서 있기 시험이면 모두 0이어야 함)</div></div>
 <div class="card" style="grid-column:1/-1"><div class="mut">최근 20초: 앞뒤(파랑, 앞+) · 좌우(주황, 오른쪽+) [°], 각속도 최대(회색, rad/s×2)</div><canvas id="plot" width="1000" height="220"></canvas></div>
 <div class="card" style="grid-column:1/-1"><div class="mut">관절 각도 (deg) — RL init 자세와의 차이</div>
  <table><thead><tr><th>관절</th><th>현재</th><th>init</th><th>차이</th><th>속도 (rad/s)</th></tr></thead><tbody id="joints"></tbody></table></div>
</div><div class="mut" style="margin-top:10px">자세 모니터는 터미널 2의 <code>sudo ./build/main</code>이 실행 중일 때만 표시됩니다 (IMU는 build/main이 읽습니다).</div></div>

<div id="p2" style="display:none">
 <div id="cmsg" class="msg">-</div>
 <div class="card" style="margin-bottom:12px"><div class="mut">언제 하나요?</div>
  <b>모터 전원을 껐다 켤 때마다</b> 다시 해야 합니다. <b>build/main(터미널 2)은 종료</b>한 상태에서 하세요. 정책 서버(터미널 1)는 상관없습니다. 모터는 움직이지 않고 위치만 읽습니다. 로봇은 행거에 건 채로, 다리는 손으로 움직입니다.</div>
 <div class="grid">
  <div class="card"><div class="step"><div class="num" id="n0">0</div><div style="flex:1">
   <b>모터 상태 확인</b><div class="mut">12개 모두 응답하고 에러 0인지 봅니다.</div>
   <button class="act sec" onclick="post('status')">상태 확인</button>
   <table id="stat" style="margin-top:8px"></table></div></div></div>
  <div class="card"><div class="step"><div class="num" id="n1">1</div><div style="flex:1">
   <b>왼쪽 무릎 (15초)</b><ol><li>왼쪽 무릎을 끝까지 편 상태에서 버튼을 누릅니다.</li><li>15초 동안 굽혔다가 <b>끝까지 펴기</b>를 3~4번 반복합니다.</li><li><b>끝까지 편 상태로 끝냅니다.</b></li></ol>
   <button class="act" onclick="post('knee',{i:3})">왼쪽 무릎 측정 시작</button><div id="r3" class="mut"></div></div></div></div>
  <div class="card"><div class="step"><div class="num" id="n2">2</div><div style="flex:1">
   <b>오른쪽 무릎 (15초)</b><ol><li>오른쪽 무릎을 끝까지 편 상태에서 버튼을 누릅니다.</li><li>15초 동안 굽혔다가 <b>끝까지 펴기</b>를 3~4번 반복합니다.</li><li><b>끝까지 편 상태로 끝냅니다.</b></li></ol>
   <button class="act" onclick="post('knee',{i:9})">오른쪽 무릎 측정 시작</button><div id="r9" class="mut"></div></div></div></div>
  <div class="card"><div class="step"><div class="num" id="n3">3</div><div style="flex:1">
   <b>바른 자세 (1초) → 저장</b><ol><li>양쪽 다리를 곧게 펴고(무릎 끝까지), 정면을 향하게 합니다.</li><li>행거를 내려 <b>양쪽 발바닥을 바닥에 평평하게</b> 대고, 몸통은 똑바로 세웁니다.</li><li>그 자세로 버튼을 누르고 1초 유지합니다.</li></ol>
   <div class="mut">고관절 3개, 발목 pitch, 발목 roll은 이 자세가 0°가 됩니다. 무릎은 1, 2단계 값을 씁니다.</div>
   <button class="act" onclick="post('pose')">바른 자세 측정 및 저장</button></div></div></div>
 </div>
 <div class="card" style="margin-top:12px"><div class="row"><b>현재 관절 각도 (저장된 캘리브레이션 기준, deg)</b><button class="act sec" onclick="post('angles')">다시 읽기</button></div>
  <div class="mut">바른 자세에서 모두 0° 근처(±2°)면 정상입니다. 손으로 확실히 바른 자세를 잡았는데 어떤 관절이 크게 다르면, 체크하고 아래 버튼으로 그 관절만 지금 자세 기준 0°로 맞출 수 있습니다.</div>
  <table id="ang" style="margin-top:6px"></table>
  <button class="act sec" style="margin-top:8px" onclick="zeroSel()">선택한 관절을 지금 자세 기준 0°로</button></div>
 <div class="card" style="margin-top:12px"><b id="busyop">대기 중</b><div class="bar"><div id="prog" style="width:0%"></div></div><div class="mut" id="live"></div></div>
</div>
<script>
const C={ok:'#3fb950',warn:'#d29922',bad:'#f85149',info:'#58a6ff'};let NAMES=[];
function tab(n){[1,2].forEach(k=>{document.getElementById('p'+k).style.display=k==n?'':'none';document.getElementById('t'+k).classList.toggle('on',k==n)})}
function col(a){a=Math.abs(a);return a<1.5?C.ok:a<4?C.warn:C.bad}
function dir(v,p,n){return (Math.abs(v)<0.05?'0.0°':(v>0?p:n)+' '+Math.abs(v).toFixed(1)+'°')}
async function post(op,body){const r=await fetch('/cal/'+op,{method:'POST',body:JSON.stringify(body||{})});const j=await r.json();if(!j.ok)alert(j.msg)}
function zeroSel(){const idx=[...document.querySelectorAll('.zsel:checked')].map(e=>+e.value);if(!idx.length){alert('관절을 선택하세요');return}
 if(confirm('선택한 관절을 지금 자세 기준 0°로 맞춥니다. 그 관절이 정말 바른 자세(무릎은 끝까지 편 상태, 발바닥은 바닥에 평평)인가요?'))post('zero',{idx})}
async function tick(){
 let r;try{r=await (await fetch('/state')).json()}catch(e){document.getElementById('age').textContent='페이지 서버 연결 안 됨';return}
 NAMES=r.names;const s=r.latest,live=s&&(r.now-s.t)<0.5;
 if(r.trim)document.getElementById('trim').textContent='pitch '+(r.trim[0]>=0?'+':'')+r.trim[0].toFixed(2)+'°, roll '+(r.trim[1]>=0?'+':'')+r.trim[1].toFixed(2)+'°';
 document.getElementById('age').textContent=live?'build/main 실행 중 (실시간)':'build/main 꺼짐';
 const m=document.getElementById('mode');m.textContent=live?s.mode:'-';m.style.background=live&&s.mode=='RL_RUNNING'?'#1f6feb':live&&s.mode=='RL_INIT'?'#8957e5':'#333';
 if(live){
  const v=document.getElementById('verdict');v.textContent=s.tilt<1.5?'똑바름':s.tilt<4?'조금 기울어짐':'많이 기울어짐';v.style.color=col(s.tilt);
  const P=document.getElementById('pitch');P.textContent=dir(s.pitch,'앞으로','뒤로');P.style.color=col(s.pitch);
  const R=document.getElementById('roll');R.textContent=dir(s.roll,'오른쪽','왼쪽');R.style.color=col(s.roll);
  document.getElementById('tilt').textContent=s.tilt.toFixed(1)+'°';
  ['gx','gy','gz'].forEach((k,i)=>{const e=document.getElementById(k);e.textContent=s.gyro[i].toFixed(2);e.style.color=(i<2&&Math.abs(s.gyro[i])>1.5)?C.bad:''});
  document.getElementById('cmd').textContent=s.cmd.map(x=>x.toFixed(2)).join(' / ');
  const cv=document.getElementById('level'),g=cv.getContext('2d'),W=cv.width,c=W/2,sc=(W/2-10)/8;g.clearRect(0,0,W,W);g.strokeStyle='#2a2f3a';
  for(let k=1;k<=4;k++){g.beginPath();g.arc(c,c,k*2*sc,0,7);g.stroke()}g.beginPath();g.moveTo(c,0);g.lineTo(c,W);g.moveTo(0,c);g.lineTo(W,c);g.stroke();
  g.fillStyle='#8a90a0';g.font='12px system-ui';g.fillText('앞',c+4,14);g.fillText('뒤',c+4,W-4);g.fillText('왼',4,c-4);g.fillText('오른',W-28,c-4);
  const x=c+Math.max(-8,Math.min(8,s.roll))*sc,y=c-Math.max(-8,Math.min(8,s.pitch))*sc;g.fillStyle=col(s.tilt);g.beginPath();g.arc(x,y,10,0,7);g.fill();
  document.getElementById('joints').innerHTML=s.q.map((q,i)=>{const d=(q-r.init[i])*57.2958;return `<tr><td>${NAMES[i]}</td><td>${(q*57.2958).toFixed(1)}</td><td>${(r.init[i]*57.2958).toFixed(1)}</td><td style="color:${Math.abs(d)>5?C.warn:''}">${d>=0?'+':''}${d.toFixed(1)}</td><td>${s.dq[i].toFixed(2)}</td></tr>`}).join('');
 }else{document.getElementById('verdict').textContent='데이터 없음';document.getElementById('verdict').style.color=C.mut}
 const pc=document.getElementById('plot'),p=pc.getContext('2d'),PW=pc.width,PH=pc.height,h=r.hist;p.clearRect(0,0,PW,PH);
 const t0=r.now-20,ys=v=>PH/2-v*(PH/2-10)/10;p.strokeStyle='#2a2f3a';[-10,-5,0,5,10].forEach(v=>{p.beginPath();p.moveTo(0,ys(v));p.lineTo(PW,ys(v));p.stroke();p.fillStyle='#8a90a0';p.fillText(v+'°',2,ys(v)-2)});
 [[1,'#58a6ff',1],[2,'#f0883e',1],[3,'#8a90a0',2]].forEach(([i,cl,k])=>{p.strokeStyle=cl;p.beginPath();let first=true;h.forEach(e=>{if(e[0]<t0)return;const X=(e[0]-t0)/20*PW,Y=ys(e[i]*k);first?p.moveTo(X,Y):p.lineTo(X,Y);first=false});p.stroke()});
 // calibration
 const c2=r.cal,ms=document.getElementById('cmsg');ms.textContent=c2.msg||'버튼을 눌러 시작하세요.';ms.style.borderColor=C[c2.level]||'#2a2f3a';ms.style.color=C[c2.level]||'';
 document.querySelectorAll('#p2 button.act').forEach(b=>b.disabled=c2.busy||live);
 if(live&&!c2.busy){ms.textContent='build/main이 실행 중입니다. 터미널 2를 종료해야 캘리브레이션할 수 있습니다.';ms.style.borderColor=C.warn;ms.style.color=C.warn}
 document.getElementById('busyop').textContent=c2.busy?c2.op+' 진행 중':'대기 중';document.getElementById('prog').style.width=(c2.busy?Math.round(c2.progress*100):0)+'%';
 document.getElementById('live').textContent=c2.live==null?'':'현재 값: '+(c2.live*57.2958).toFixed(1)+'° (원시)';
 const se=c2.session||{};[3,9].forEach(i=>{const x=se[i];document.getElementById('r'+i).textContent=x?`측정됨: 범위 ${x.range_deg.toFixed(0)}°, 끝까지 편 값 도달 ${x.extensions}번`:'';});
 document.getElementById('n1').classList.toggle('done',!!se[3]);document.getElementById('n2').classList.toggle('done',!!se[9]);document.getElementById('n3').classList.toggle('done',!!se.written);
 if(c2.status){document.getElementById('n0').classList.toggle('done',c2.status.every(x=>x.ok&&!x.err));
  document.getElementById('stat').innerHTML='<tr><th>관절</th><th>CAN</th><th>응답</th><th>에러</th><th>기어비</th><th>전압</th></tr>'+c2.status.map(x=>`<tr><td>${x.name}</td><td>${x.bus}</td><td style="color:${x.ok?C.ok:C.bad}">${x.ok?'OK':'없음'}</td><td style="color:${x.err?C.bad:''}">${x.err??'-'}</td><td>${x.gear??'-'}</td><td>${x.vbus==null?'-':x.vbus.toFixed(1)}</td></tr>`).join('')}
 if(c2.angles){const sel=new Set([...document.querySelectorAll('.zsel:checked')].map(e=>+e.value));
  document.getElementById('ang').innerHTML='<tr><th>관절</th><th>각도</th><th>0°로 맞추기</th></tr>'+c2.angles.map((a,i)=>`<tr><td>${NAMES[i]}</td><td style="color:${a==null?C.bad:Math.abs(a)>2?C.warn:C.ok}">${a==null?'응답 없음':(a>=0?'+':'')+a.toFixed(1)}</td><td><input type="checkbox" class="zsel" value="${i}" ${sel.has(i)?'checked':''}></td></tr>`).join('')}
}
setInterval(tick,150);tick();
</script></body></html>"""


def op_trim(op, arg):
    tp, tr = read_trim()
    if op == "trimreset":
        write_trim(0.0, 0.0)
        return True, ""
    if op == "trimnudge":
        write_trim(tp + float(arg.get("dp", 0)), tr + float(arg.get("dr", 0)))
        return True, ""
    with lock:
        live = latest is not None and time.time() - latest["t"] < 0.5
        rec = [h for h in hist if h[0] > time.time() - 1.0]
    if not live or len(rec) < 5:
        return False, "build/main이 실행 중이 아닙니다"
    gmax = max(h[3] for h in rec)
    if gmax > 0.3:
        return False, f"몸통이 흔들리는 중입니다 (각속도 {gmax:.2f} rad/s). 멈춘 상태에서 다시 누르세요"
    p = sum(h[1] for h in rec) / len(rec); r = sum(h[2] for h in rec) / len(rec)
    write_trim(tp + p, tr + r)
    return True, ""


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
        if self.path.startswith("/state"):
            with lock:
                st = dict(now=time.time(), latest=latest, hist=list(hist), names=JOINTS, init=RL_INIT)
            st["cal"] = dict(cal, session=load_session())
            st["trim"] = read_trim()
            self.reply(st)
        else:
            self.reply(body=PAGE.encode(), ctype="text/html; charset=utf-8")

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0) or 0)
        try:
            arg = json.loads(self.rfile.read(n) or b"{}")
        except Exception:
            arg = {}
        op = self.path.rsplit("/", 1)[-1]
        if op == "status":
            ok, msg = start("모터 상태 확인", op_status)
        elif op == "knee" and int(arg.get("i", -1)) in KNEES:
            i = int(arg["i"])
            ok, msg = start(JOINTS[i] + " 측정 (15초)", op_knee, i, 15.0)
        elif op == "pose":
            ok, msg = start("바른 자세 측정", op_pose)
        elif op == "angles":
            ok, msg = start("관절 각도 읽기", op_angles)
        elif op == "zero":
            idx = [int(x) for x in arg.get("idx", []) if 0 <= int(x) < 12]
            ok, msg = start("선택 관절 0° 맞추기", op_zero, idx) if idx else (False, "관절을 선택하세요")
        elif op in ("trimzero", "trimnudge", "trimreset"):
            ok, msg = op_trim(op, arg)
        else:
            ok, msg = False, "알 수 없는 요청"
        self.reply(dict(ok=ok, msg=msg))


if __name__ == "__main__":
    threading.Thread(target=udp_loop, daemon=True).start()
    print(f"BHL robot page: http://localhost:{HTTP_PORT}  (posture from build/main on UDP {UDP_PORT}; calibration over CAN)", flush=True)
    ThreadingHTTPServer(("0.0.0.0", HTTP_PORT), H).serve_forever()
