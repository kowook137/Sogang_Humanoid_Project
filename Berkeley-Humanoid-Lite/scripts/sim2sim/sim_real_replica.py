# Real-robot replica sim2sim for Berkeley Humanoid Lite (policy_humanoid_legs).
#
# Reproduces, in MuJoCo, the timing / sensing / actuation pipeline of the REAL robot stack
# (build/main + scripts/run_policy_udp.py + Recoil firmware), so we can check whether the
# "seizure" on the real robot is caused by the pipeline itself.
#
# Real pipeline modelled here (preset "real"):
#   * control loop period = control_dt from the lowlevel config (0.04 s, policy every loop)
#   * CAN exchange per loop: 6 leg pairs (L_j, R_j), ~24.5 ms total -> pair j is written/read
#     at t_k + j * PAIR_DT. Each motor gets its new target and reports its position at that moment.
#   * IMU sampled after the CAN exchange (t_k + 24.5 ms), obs sent to the policy, the reply is
#     used as target from the NEXT loop (t_{k+1}) -> ~40 ms action latency (training: 0).
#   * Recoil firmware: encoder AS5600 4096 cpr on the motor side, gear 15, velocity by finite
#     difference at 10 kHz + EMA (alpha 0.7154), PD at 2 kHz, torque EMA (alpha 0.1454), clamp 6 Nm.
#   * D435i IMU: gyro 400 Hz, accel 250 Hz, Mahony (Kp 1.0, no integral), gyro passed through.
#   * Arms: build/main does not drive the arm motors -> arms hang free (training held them at 0, kp 10).
#
# Preset "ideal" = what the policy saw in training: obs and action at the same instant, ideal PD at
# every physics step on true joint states, true IMU orientation, arms held at 0.
#
# Run from the repository root:
#   .venv_sim2sim/bin/python scripts/sim2sim/sim_real_replica.py --preset real
#   .venv_sim2sim/bin/python scripts/sim2sim/sim_real_replica.py --ablation          # table of factors
#   MUJOCO_GL=egl .venv_sim2sim/bin/python scripts/sim2sim/sim_real_replica.py --preset real --video videos/real.mp4

import argparse
import os
import subprocess
import sys

import numpy as np
import mujoco
from omegaconf import OmegaConf

sys.path.insert(0, "source/berkeley_humanoid_lite_lowlevel")
from berkeley_humanoid_lite_lowlevel.policy.rl_controller import RlController  # noqa: E402

LOWLEVEL = "source/berkeley_humanoid_lite_lowlevel"
SCENE = "source/berkeley_humanoid_lite_assets/data/mjcf/bhl_scene.xml"

PHYS_DT = 1e-4            # 10 kHz = firmware commutation / encoder rate
POS_DIV = 5               # firmware position (PD) loop 2 kHz
GEAR = 15.0
CPR = 4096
VEL_ALPHA = 0.7153904     # encoder velocity EMA (flash value)
TQ_ALPHA = 0.145364       # position-controller torque EMA (flash value)
CAN_TOTAL = 0.0245        # measured: 12 SLCAN round trips per loop
IMU_GYRO_DT = 1.0 / 400   # D435i gyro: 398 samples/s measured 2026-12-03
IMU_ACC_DT = 1.0 / 250
MAHONY_KP = 1.0

PRESETS = {
    "ideal": dict(latency=0, stagger=0, motor="ideal", imu="ideal", arms="hold"),
    "real":  dict(latency=1, stagger=1, motor="firmware", imu="mahony", arms="free"),
    # build/main after 2026-11-29: batched CAN (3 pairs/batch, ~7.5 ms per batch) + policy reply applied at once
    "batched": dict(latency=2, stagger=1, motor="firmware", imu="mahony", arms="free"),
}
BATCH_DT = 0.0075      # one batch of 3 L/R pairs (measured: 2 batches = 15.3 ms median)
POLICY_RTT = 0.002     # obs UDP -> policy -> reply


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1*w2 - x1*x2 - y1*y2 - z1*z2, w1*x2 + x1*w2 + y1*z2 - z1*y2,
                     w1*y2 - x1*z2 + y1*w2 + z1*x2, w1*z2 + x1*y2 - y1*x2 + z1*w2])


class Mahony:
    """Same update as csrc/imu_d435i.cpp (q = body -> world, no integral term)."""
    def __init__(self, q0):
        self.q = np.array(q0, dtype=np.float64)
        self.acc = None

    def update(self, g, dt):
        q = self.q
        gx, gy, gz = g
        if self.acc is not None:
            an = np.linalg.norm(self.acc)
            if an > 1e-3:
                ax, ay, az = self.acc / an
                vx = 2 * (q[1]*q[3] - q[0]*q[2])
                vy = 2 * (q[0]*q[1] + q[2]*q[3])
                vz = q[0]**2 - q[1]**2 - q[2]**2 + q[3]**2
                gx += MAHONY_KP * (ay*vz - az*vy)
                gy += MAHONY_KP * (az*vx - ax*vz)
                gz += MAHONY_KP * (ax*vy - ay*vx)
        h = 0.5 * dt
        q0, q1, q2, q3 = q
        q = q + h * np.array([-q1*gx - q2*gy - q3*gz, q0*gx + q2*gz - q3*gy,
                              q0*gy - q1*gz + q3*gx, q0*gz + q1*gy - q2*gx])
        self.q = q / np.linalg.norm(q)


class ReplicaSim:
    def __init__(self, cfg, opt, seed=0):
        self.cfg, self.opt = cfg, opt
        self.rng = np.random.default_rng(seed)
        self.m = mujoco.MjModel.from_xml_path(SCENE)
        self.m.opt.timestep = PHYS_DT
        self.d = mujoco.MjData(self.m)

        names = list(cfg.joints)
        self.qadr = np.array([self.m.joint(n).qposadr[0] for n in names])
        self.dadr = np.array([self.m.joint(n).dofadr[0] for n in names])
        self.act = np.array([self.m.actuator(n).id for n in names])
        self.leg = np.arange(10, 22)       # config indices of the 12 leg joints
        self.arm = np.arange(0, 10)
        self.kp = np.array(cfg.joint_kp, dtype=np.float64)
        self.kd = np.array(cfg.joint_kd, dtype=np.float64)
        self.tlim = np.array(cfg.effort_limits, dtype=np.float64)
        self.default = np.array(cfg.default_joint_positions, dtype=np.float64)

        s = lambda n: self.m.sensor(n).adr[0]
        self.s_quat, self.s_gyro, self.s_acc, self.s_pos = s("imu_quat"), s("imu_gyro"), s("imu_acc"), s("frame_pos")

        # pair j = (L_j, R_j) -> leg-local indices j and j+6
        self.pair_dt = CAN_TOTAL / 6 if opt["stagger"] else 0.0
        self.target = self.default.copy()               # per-joint target held by the motor
        self.pin = None
        # --- sim2real perturbations (opt keys, all optional) ---
        #   cal_off_deg : calibration error, per leg joint uniform +-X deg (motor reports q + off, PD uses it too)
        #   imu_tilt    : (roll, pitch) deg, fixed IMU mounting error (reported orientation = true * tilt)
        #   com_shift   : (x, y, z) m, torso COM offset
        #   mass_add    : kg added to the torso
        #   ext_force   : (fx, fy, fz) N constant force on the torso (cable pull)
        #   joint_fric  : Nm Coulomb friction on the leg joints
        self.cal_off = np.zeros(22)
        if opt.get("cal_off_deg"):
            self.cal_off[self.leg] = np.radians(self.rng.uniform(-1, 1, 12) * opt["cal_off_deg"])
        if opt.get("cal_off") is not None:       # explicit per-leg-joint calibration error [deg], 12 values
            self.cal_off[self.leg] += np.radians(np.asarray(opt["cal_off"], dtype=np.float64))
        r, pch = np.radians(opt.get("imu_tilt", (0.0, 0.0)))
        qr = np.array([np.cos(r/2), np.sin(r/2), 0, 0]); qp = np.array([np.cos(pch/2), 0, np.sin(pch/2), 0])
        self.imu_mount = quat_mul(qr, qp)
        base = self.m.body("base").id
        if opt.get("com_shift") is not None:
            self.m.body_ipos[base] += np.array(opt["com_shift"])
        if opt.get("mass_add"):
            m0 = self.m.body_mass[base]
            self.m.body_mass[base] = m0 + opt["mass_add"]
            self.m.body_inertia[base] *= (m0 + opt["mass_add"]) / m0
        if opt.get("joint_fric"):
            self.m.dof_frictionloss[self.dadr[self.leg]] = opt["joint_fric"]
        self.ext_force = np.array(opt.get("ext_force", (0.0, 0.0, 0.0)), dtype=np.float64)
        self.base_id = base
        # leg_mass (2026-12-03): dict(L=kg, R=kg) added to (negative: removed from) each leg, spread
        #   proportionally over its 6 bodies (real robot: parts missing on the right leg)
        if opt.get("leg_mass"):
            for side, dm in opt["leg_mass"].items():
                ids = [self.m.body(f"leg_{'left' if side == 'L' else 'right'}_{b}").id for b in
                       ("hip_roll", "hip_yaw", "hip_pitch", "knee_pitch", "ankle_pitch", "ankle_roll")]
                tot = sum(self.m.body_mass[i] for i in ids)
                for i in ids:
                    f = 1.0 + dm / tot
                    self.m.body_mass[i] *= f; self.m.body_inertia[i] *= f
        # gearbox (2026-12-03): joint tracking lag. dict(bl=deg backlash, k=Nm/rad gear stiffness,
        #   zeta, jm=kg m^2 reflected rotor inertia). The motor is a separate state: the encoder and the
        #   PD act on the motor side, the joint only receives torque through the (dead-band) gear spring.
        self.gb = opt.get("gearbox")
        if self.gb:
            self.gb_jm = self.gb.get("jm", 0.005)
            self.m.dof_armature[self.dadr[self.leg]] = 0.0005
        # motor_tau (2026-12-03): extra first-order lag [s] on the motor torque (current loop / driver)
        self.mtau = opt.get("motor_tau", 0.0)
        self.cmd_vel = np.zeros(3, dtype=np.float32)

    # ---------- state ----------
    def reset(self):
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[0:3] = self.cfg.default_base_position
        self.d.qpos[3:7] = [1, 0, 0, 0]
        self.d.qpos[self.qadr] = self.default
        # RL_INIT pose offset (real: rl_init_positions in real_humanoid.h), applied to pose and held target
        self.init_off = np.zeros(22)
        if self.opt.get("init_off") is not None:
            self.init_off[self.leg] = np.asarray(self.opt["init_off"], dtype=np.float64)
        self.d.qpos[self.qadr] += self.init_off
        mujoco.mj_forward(self.m, self.d)
        # firmware state
        q = self.d.qpos[self.qadr]
        self.enc_raw = self._enc_quant(q)
        self.enc_vel = np.zeros(22)
        self.tq_set = np.zeros(22)
        self.tq_out = np.zeros(22)
        self.step_i = 0
        self.mahony = Mahony(self.d.sensordata[self.s_quat:self.s_quat+4])
        self.gyro_latest = np.zeros(3)
        self.t_gyro = self.t_acc = 0.0
        # head_res (2026-12-03): IMU sits on a head held by a 3D-printed rod -> lightly damped rotational resonance
        #   measured by tap test: pitch 25 Hz, roll 42 Hz, zeta ~0.04. Gyro reads torso rate + head bending rate.
        #   dict(fx, zx, fy, zy, k): base-excited oscillator driven by torso angular acceleration (gain k).
        self.head = self.opt.get("head_res")
        self.th = np.zeros(2); self.thd = np.zeros(2); self.w_prev = None
        # gyro_notch (2026-12-03): biquad notch dict(f0, q) on raw gyro samples (before Mahony and the policy)
        #   gyro_notch2 (2026-12-07): optional second notch (same dict), e.g. 6 Hz real-robot limit cycle
        self.notch = []
        for key in ("gyro_notch", "gyro_notch2"):
            if self.opt.get(key):
                nf = self.opt[key]; fs = 1.0 / IMU_GYRO_DT
                w0 = 2*np.pi*nf["f0"]/fs; al = np.sin(w0)/(2*nf["q"]); c = np.cos(w0)
                b = np.array([1, -2*c, 1]) / (1+al); a_ = np.array([1, -2*c/(1+al), (1-al)/(1+al)])
                self.notch.append((b, a_, np.zeros((2, 3)), np.zeros((2, 3))))   # x[n-1],x[n-2] ; y[n-1],y[n-2]
        self.target = self.default + self.init_off
        self.mot_q = self.d.qpos[self.qadr].copy(); self.mot_v = np.zeros(22); self.tq_lag = np.zeros(22)
        self.tgt_lag = self.target.copy(); self.kp_lag = np.zeros(22)

    def _enc_quant(self, q):
        # AS5600 on the motor shaft: motor angle = joint * gear, 4096 counts/rev
        return np.round(q * GEAR * CPR / (2*np.pi))

    def meas(self):
        """Joint position / velocity as reported by the motor driver."""
        if self.opt["motor"] == "firmware":
            return self.enc_raw * (2*np.pi) / CPR / GEAR + self.cal_off, self.enc_vel / GEAR
        return self.d.qpos[self.qadr].copy() + self.cal_off, self.d.qvel[self.dadr].copy()

    def imu(self):
        if self.opt["imu"] == "mahony":
            q, g = self.mahony.q.copy(), self.gyro_latest.copy()
        else:
            sd = self.d.sensordata
            q, g = sd[self.s_quat:self.s_quat+4].copy(), sd[self.s_gyro:self.s_gyro+3].copy()
        return quat_mul(q, self.imu_mount), g

    # ---------- one physics tick (10 kHz) ----------
    def tick(self):
        t = self.d.time
        firmware = self.opt["motor"] == "firmware"
        if firmware:
            raw = self._enc_quant(self.mot_q if self.gb else self.d.qpos[self.qadr])
            vel = (raw - self.enc_raw) * (2*np.pi) / CPR / PHYS_DT
            self.enc_vel += VEL_ALPHA * (vel - self.enc_vel)
            self.enc_raw = raw
            if self.step_i % POS_DIV == 0:
                pos, v = self.meas()
                tgt = self.target
                if self.opt.get("target_tau"):     # first-order lag on the position target (2026-12-04)
                    self.tgt_lag += (POS_DIV * PHYS_DT / self.opt["target_tau"]) * (self.target - self.tgt_lag)
                    tgt = self.tgt_lag
                if self.opt.get("kp_tau"):        # lag only the stiffness torque (training-side model, 2026-12-04)
                    self.kp_lag += (POS_DIV * PHYS_DT / self.opt["kp_tau"]) * (self.kp * (tgt - pos) - self.kp_lag)
                    tq = self.kp_lag - self.kd * v
                else:
                    tq = self.kp * (tgt - pos) - self.kd * v
                self.tq_set = np.clip(TQ_ALPHA * tq + (1 - TQ_ALPHA) * self.tq_set, -self.tlim, self.tlim)
            self.tq_out = self.tq_set.copy()
        else:
            pos, v = self.d.qpos[self.qadr] + self.cal_off, self.d.qvel[self.dadr]
            self.tq_out = np.clip(self.kp * (self.target - pos) - self.kd * v, -self.tlim, self.tlim)

        if self.opt["arms"] == "free":
            self.tq_out[self.arm] = 0.0
        if self.mtau > 0:
            self.tq_lag += (PHYS_DT / self.mtau) * (self.tq_out - self.tq_lag)
            self.tq_out = self.tq_lag.copy()
        if self.gb:
            L = self.leg; qj = self.d.qpos[self.qadr][L]; vj = self.d.qvel[self.dadr][L]
            bl = np.radians(self.gb.get("bl", 0.0)) / 2; k = self.gb["k"]; jm = self.gb_jm
            dlt = self.mot_q[L] - qj
            dz = np.sign(dlt) * np.maximum(np.abs(dlt) - bl, 0.0)
            c = 2 * self.gb.get("zeta", 0.3) * np.sqrt(k * jm)
            tr = k * dz + c * (self.mot_v[L] - vj) * (np.abs(dlt) > bl)
            self.mot_v[L] += (self.tq_out[L] - tr) / jm * PHYS_DT
            self.mot_q[L] += self.mot_v[L] * PHYS_DT
            self.mot_q[self.arm] = self.d.qpos[self.qadr][self.arm]
            self.tq_out = self.tq_out.copy(); self.tq_out[L] = tr
        self.d.ctrl[self.act] = self.tq_out

        # external force only once the hanger lets go (while pinned it would corrupt the accelerometer)
        self.d.xfrc_applied[self.base_id, 0:3] = self.ext_force if self.pin is None else 0.0
        mujoco.mj_step(self.m, self.d)
        self.step_i += 1
        if self.pin is not None:          # hanger holds the torso (RL_INIT phase)
            self.d.qpos[0:7] = self.pin
            self.d.qvel[0:6] = 0.0

        if self.head:
            w = self.d.qvel[3:6].copy()
            if self.w_prev is not None:
                al_ = (w - self.w_prev) / PHYS_DT
                # torso linear acceleration in the body frame (bends the rod: head lags behind)
                Rb = self.d.xmat[self.base_id].reshape(3, 3)
                lin = Rb.T @ self.d.qacc[0:3]
                kl = self.head.get("kl", 0.0)          # 1 / (rod + head lever length) [1/m]
                drive_lin = np.array([kl * lin[1], -kl * lin[0]])   # roll: +a_y, pitch: -a_x
                for i, (f, z) in enumerate(((self.head["fx"], self.head["zx"]), (self.head["fy"], self.head["zy"]))):
                    om = 2*np.pi*f
                    thdd = -2*z*om*self.thd[i] - om*om*self.th[i] - self.head.get("k", 1.0)*al_[i] + drive_lin[i]
                    self.thd[i] += thdd*PHYS_DT; self.th[i] += self.thd[i]*PHYS_DT
            self.w_prev = w
        if self.opt["imu"] == "mahony":
            sd = self.d.sensordata
            t = self.d.time
            if t - self.t_acc >= IMU_ACC_DT - 1e-9:
                self.mahony.acc = sd[self.s_acc:self.s_acc+3] + self.rng.normal(0, 0.05, 3)
                self.t_acc = t
            if t - self.t_gyro >= IMU_GYRO_DT - 1e-9:
                g = sd[self.s_gyro:self.s_gyro+3] + self.rng.normal(0, 0.005, 3)
                if self.head:
                    g = g + np.array([self.thd[0], self.thd[1], 0.0])
                for b, a_, X, Y in self.notch:
                    y = b[0]*g + b[1]*X[0] + b[2]*X[1] - a_[1]*Y[0] - a_[2]*Y[1]
                    X[1] = X[0].copy(); X[0] = g; Y[1] = Y[0].copy(); Y[0] = y; g = y
                self.mahony.update(g, t - self.t_gyro)
                self.gyro_latest = g
                self.t_gyro = t

    def run_for(self, dur):
        n = int(round(dur / PHYS_DT))
        for _ in range(n):
            self.tick()

    def torso_height(self):
        return self.d.sensordata[self.s_pos + 2]

    def tilt_deg(self):
        q = self.d.sensordata[self.s_quat:self.s_quat+4]
        up_z = q[0]**2 - q[1]**2 - q[2]**2 + q[3]**2
        return np.degrees(np.arccos(np.clip(up_z, -1, 1)))


def run_episode(cfg, opt, duration, cmd, settle=1.0, seed=0, video=None, verbose=True):
    sim = ReplicaSim(cfg, opt, seed)
    ctrl = RlController(cfg)
    ctrl.load_policy() if not hasattr(run_episode, "_pol") else None
    if hasattr(run_episode, "_pol"):
        ctrl.policy = run_episode._pol
    run_episode._pol = ctrl.policy
    sim.reset()

    renderer = ff = None
    if video:
        os.makedirs(os.path.dirname(video) or ".", exist_ok=True)
        W, H, fps = 960, 540, 50
        sim.m.vis.global_.offwidth, sim.m.vis.global_.offheight = W, H
        renderer = mujoco.Renderer(sim.m, height=H, width=W)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        cam.trackbodyid = sim.m.body("base").id
        cam.distance, cam.azimuth, cam.elevation = 2.0, 135.0, -15.0
        ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                               "-s", f"{W}x{H}", "-r", str(fps), "-i", "-", "-c:v", "libx264",
                               "-pix_fmt", "yuv420p", "-crf", "22", video], stdin=subprocess.PIPE)
        next_frame = [0.0]

        def frame_hook():
            if sim.d.time >= next_frame[0]:
                renderer.update_scene(sim.d, cam)
                ff.stdin.write(renderer.render().tobytes())
                next_frame[0] += 1.0 / fps
    else:
        frame_hook = None

    def advance(dur):
        n = int(round(dur / PHYS_DT))
        for _ in range(n):
            sim.tick()
            if frame_hook:
                frame_hook()

    # RL_INIT finished: torso held by the hanger, feet on the ground, init pose held by the motors.
    # Let it settle, then release the hanger the moment 'p' is pressed.
    sim.pin = sim.d.qpos[0:7].copy()
    advance(settle)
    sim.pin = None

    control_dt = float(cfg.control_dt)
    leg = sim.leg
    hold_leg = sim.target[leg].copy()      # RL_INIT target held before 'p'
    prev_leg = hold_leg.copy()
    pending = None          # policy output waiting for the next loop (latency=1)
    log = dict(t=[], act=[], q=[], dq=[], tq=[], h=[], tilt=[], obs_grav=[], xy=[], gyro=[], mdq=[], tgt=[], mq=[])
    fell_at = None
    n_loops = int(round(duration / control_dt))
    for k in range(n_loops):
        t0 = sim.d.time
        # loop start: position_target = latest policy output
        if opt["latency"] and pending is not None:
            new_target = pending
        else:
            new_target = None
        meas_q = np.zeros(12)
        meas_dq = np.zeros(12)
        if opt["latency"] == 2:
            # exchange 1: re-send current targets, read state (batch b: joints 3b..3b+2 of both legs)
            for b in range(2):
                advance(BATCH_DT)
                q, dq = sim.meas()
                for j in range(3*b, 3*b+3):
                    meas_q[[j, j+6]] = q[leg[[j, j+6]]]; meas_dq[[j, j+6]] = dq[leg[[j, j+6]]]
            quat, gyro = sim.imu()
            obs = np.concatenate([quat, gyro, meas_q, meas_dq, [3.0], cmd]).astype(np.float32)
            a = ctrl.update(obs).astype(np.float64)
            # soft start (deployment-side): blend from the held RL_INIT target to the policy target
            #   soft_start=T [s]: alpha ramps 0->1 linearly over T ;  rate_limit=r [rad/step]: clamp target change
            if opt.get("authority") is not None:      # scaled authority: target = hold + beta * (policy - hold)
                a = hold_leg + opt["authority"] * (a - hold_leg)
            if opt.get("soft_start"):
                al = min(1.0, (k + 1) * control_dt / opt["soft_start"])
                a = (1 - al) * hold_leg + al * a
            if opt.get("rate_limit") and k * control_dt < opt.get("rate_limit_T", 1e9):
                a = prev_leg + np.clip(a - prev_leg, -opt["rate_limit"], opt["rate_limit"])
            prev_leg = a.copy()
            advance(POLICY_RTT)
            # exchange 2: apply new targets batch by batch (a batch's writes land at its start)
            for b in range(2):
                for j in range(3*b, 3*b+3):
                    sim.target[leg[[j, j+6]]] = a[[j, j+6]]
                advance(BATCH_DT)
            advance(control_dt - (sim.d.time - t0))
        elif opt["latency"]:
            # CAN exchange: pair j written + read at t0 + j*pair_dt
            for j in range(6):
                if sim.pair_dt > 0 and j > 0:
                    advance(sim.pair_dt)
                if new_target is not None:
                    sim.target[leg[[j, j+6]]] = new_target[[j, j+6]]
                q, dq = sim.meas()
                meas_q[[j, j+6]] = q[leg[[j, j+6]]]
                meas_dq[[j, j+6]] = dq[leg[[j, j+6]]]
            if sim.pair_dt > 0:
                advance(sim.pair_dt)          # last pair's round trip
            quat, gyro = sim.imu()
            obs = np.concatenate([quat, gyro, meas_q, meas_dq, [3.0], cmd]).astype(np.float32)
            pending = ctrl.update(obs).astype(np.float64)
            advance(control_dt - (sim.d.time - t0))
        else:
            q, dq = sim.meas()
            quat, gyro = sim.imu()
            obs = np.concatenate([quat, gyro, q[leg], dq[leg], [3.0], cmd]).astype(np.float32)
            a = ctrl.update(obs).astype(np.float64)
            delay = opt.get("delay", 0.0)      # pure obs->action delay (< control_dt), for sweeps
            if delay > 0:
                advance(delay)
            sim.target[leg] = a
            advance(control_dt - (sim.d.time - t0))

        g = RlController.quat_rotate_inverse(obs[0:4], np.array([0, 0, -1.0]))
        log["t"].append(t0); log["act"].append(ctrl.prev_actions.copy())
        log["q"].append(sim.d.qpos[sim.qadr[leg]].copy()); log["dq"].append(sim.d.qvel[sim.dadr[leg]].copy())
        log["tq"].append(sim.tq_out[leg].copy()); log["h"].append(sim.torso_height())
        log["tilt"].append(sim.tilt_deg()); log["obs_grav"].append(g); log["gyro"].append(obs[4:7].copy()); log["mdq"].append(obs[19:31].copy()); log["tgt"].append(sim.target[leg].copy()); log["mq"].append(obs[7:19].copy()); log["xy"].append(sim.d.qpos[0:2].copy())
        if fell_at is None and (sim.torso_height() < 0.45 or sim.tilt_deg() > 50):
            fell_at = k * control_dt
            if verbose:
                print(f"  fell at {fell_at:.2f}s (h={sim.torso_height():.2f}, tilt={sim.tilt_deg():.0f}deg)")
            if not video:
                break

    if ff:
        ff.stdin.close(); ff.wait(); renderer.close()
    log = {k_: np.array(v) for k_, v in log.items()}
    log["tlim"] = sim.tlim[leg]
    return log, fell_at


def summarize(log, fell_at, duration):
    a = log["act"]
    da = np.abs(np.diff(a, axis=0)).mean() if len(a) > 1 else np.nan
    # sign flips of action increments = chattering at the policy rate
    d = np.diff(a, axis=0)
    flips = (np.sign(d[1:]) * np.sign(d[:-1]) < 0).mean() if len(d) > 2 else np.nan
    sat = (np.abs(log["tq"]) >= 0.999 * log.get("tlim", 6.0)).mean()
    return dict(survive=(fell_at if fell_at is not None else duration), fell=fell_at is not None,
                act_jitter=da, flip=flips, dq_rms=np.sqrt((log["dq"]**2).mean()), tq_sat=sat,
                tilt_max=log["tilt"].max(), h_min=log["h"].min(),
                vx=(log["xy"][-1, 0] - log["xy"][0, 0]) / max(len(a) * 0.04, 1e-6))


def fmt(name, s):
    return (f"{name:34s} {'FELL' if s['fell'] else 'ok  '} {s['survive']:5.1f}s  "
            f"jitter {s['act_jitter']:.3f}  flip {s['flip']:.2f}  dq_rms {s['dq_rms']:5.2f}  "
            f"tq_sat {100*s['tq_sat']:4.1f}%  tilt_max {s['tilt_max']:5.1f}  vx {s['vx']:+.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=f"{LOWLEVEL}/configs/policy_humanoid_legs.yaml")
    ap.add_argument("--preset", choices=list(PRESETS), default="real")
    ap.add_argument("--latency", type=int, choices=[0, 1, 2])
    ap.add_argument("--stagger", type=int, choices=[0, 1])
    ap.add_argument("--motor", choices=["ideal", "firmware"])
    ap.add_argument("--imu", choices=["ideal", "mahony"])
    ap.add_argument("--arms", choices=["hold", "free"])
    ap.add_argument("--delay-ms", type=float, help="pure obs->action delay (with --latency 0), e.g. 5 for USB-CAN")
    ap.add_argument("--delay-sweep", action="store_true", help="real preset with delay 0..40 ms instead of the CAN loop")
    ap.add_argument("--control-dt", type=float, help="override control/policy period (s)")
    ap.add_argument("--vx", type=float, default=0.0)
    ap.add_argument("--vy", type=float, default=0.0)
    ap.add_argument("--vyaw", type=float, default=0.0)
    ap.add_argument("--duration", type=float, default=10.0)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--ablation", action="store_true", help="run ideal -> real one factor at a time")
    ap.add_argument("--video", help="mp4 output (needs MUJOCO_GL=egl)")
    ap.add_argument("--save", help="npz log output")
    args = ap.parse_args()

    cfg = OmegaConf.load(args.config)
    cfg.policy_checkpoint_path = os.path.join(LOWLEVEL, cfg.policy_checkpoint_path)
    if args.control_dt:
        cfg.control_dt = cfg.policy_dt = args.control_dt
    assert abs(cfg.control_dt - cfg.policy_dt) < 1e-9, "replica assumes policy every control loop"
    cmd = np.array([args.vx, args.vy, args.vyaw], dtype=np.float32)
    print(f"control_dt {cfg.control_dt}s, kp {cfg.joint_kp[10]} kd {cfg.joint_kd[10]} effort {cfg.effort_limits[10]}, "
          f"cmd {cmd.tolist()}, duration {args.duration}s")

    if args.ablation:
        steps = [("ideal (training-like)", dict(PRESETS["ideal"])),
                 ("+ latency 1 loop", dict(PRESETS["ideal"], latency=1)),
                 ("+ CAN stagger", dict(PRESETS["ideal"], latency=1, stagger=1)),
                 ("ideal + firmware motor only", dict(PRESETS["ideal"], motor="firmware")),
                 ("ideal + Mahony IMU only", dict(PRESETS["ideal"], imu="mahony")),
                 ("ideal + free arms only", dict(PRESETS["ideal"], arms="free")),
                 ("real - free arms (arms held)", dict(PRESETS["real"], arms="hold")),
                 ("real - latency", dict(PRESETS["real"], latency=0, stagger=0)),
                 ("real (all)", dict(PRESETS["real"]))]
        for name, opt in steps:
            ss = [summarize(*run_episode(cfg, opt, args.duration, cmd, seed=s, verbose=False), args.duration)
                  for s in range(args.seeds)]
            s = {k: (np.mean([x[k] for x in ss]) if k != "fell" else any(x[k] for x in ss)) for k in ss[0]}
            print(fmt(name, s), flush=True)
        return

    if args.delay_sweep:
        for ms in [0, 5, 10, 15, 20, 25, 30, 35]:
            opt = dict(PRESETS["real"], latency=0, stagger=0, delay=ms / 1000)
            ss = [summarize(*run_episode(cfg, opt, args.duration, cmd, seed=s, verbose=False), args.duration)
                  for s in range(args.seeds)]
            s = {k: (np.mean([x[k] for x in ss]) if k != "fell" else any(x[k] for x in ss)) for k in ss[0]}
            print(fmt(f"real, delay {ms:2d} ms", s), flush=True)
        opt = dict(PRESETS["real"])
        ss = [summarize(*run_episode(cfg, opt, args.duration, cmd, seed=s, verbose=False), args.duration)
              for s in range(args.seeds)]
        s = {k: (np.mean([x[k] for x in ss]) if k != "fell" else any(x[k] for x in ss)) for k in ss[0]}
        print(fmt("real, current CAN loop (~40 ms)", s), flush=True)
        return

    opt = dict(PRESETS[args.preset])
    for k in ["latency", "stagger", "motor", "imu", "arms"]:
        if getattr(args, k) is not None:
            opt[k] = getattr(args, k)
    if args.delay_ms is not None:
        opt.update(latency=0, stagger=0, delay=args.delay_ms / 1000)
    print("options:", opt)
    log, fell_at = run_episode(cfg, opt, args.duration, cmd, video=args.video)
    print(fmt(args.preset, summarize(log, fell_at, args.duration)))
    if args.save:
        np.savez(args.save, **log)
        print("saved", args.save)
    if args.video:
        print("video", args.video)


if __name__ == "__main__":
    main()
