// Copyright (c) 2025, The Berkeley Humanoid Lite Project Developers.

#include <sys/ioctl.h>

#include "real_humanoid.h"
#include <time.h>

#define POLICY_REPLY_WAIT_MS 10   // max wait for the policy reply after sending an observation

// timing report (CAN exchange / policy reply wait), printed every 5 s
static double now_ms() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec * 1e-6; }
static double g_xchg_sum = 0, g_xchg_max = 0, g_wait_sum = 0, g_wait_max = 0; static int g_xchg_n = 0, g_wait_n = 0;
static double g_report_t = 0;

#include "motor_controller_conf.h"


static float linear_interpolate(float start, float end, float percentage) {
  float target;
  percentage = std::fmin(std::fmax(percentage, 0.0f), 1.0f);
  target = start * (1.f - percentage) + end * percentage;
  return target;
}


RealHumanoid::RealHumanoid() {
  imu = nullptr;
  state = STATE_IDLE;
  next_state = STATE_IDLE;

  for (size_t i=0; i<N_JOINTS; i+=1) {
    position_target[i] = 0;
    position_measured[i] = 0;
    velocity_measured[i] = 0;
  }

  for (size_t i=0; i<N_LOWLEVEL_COMMANDS; i+=1) {
    lowlevel_commands[i] = 0;
  }
  for (size_t i=0; i<N_LOWLEVEL_STATES; i+=1) {
    lowlevel_states[i] = 0;
  }


  const std::string config_path = "calibration.yaml";
  YAML::Node config = YAML::LoadFile(config_path);
  for (size_t i=0; i<N_JOINTS; i+=1) {
    position_offsets[i] = config["position_offsets"][i].as<float>();
  }

  printf("loaded joint offsets: ");
  for (size_t i=0; i<N_JOINTS; i+=1) {
    printf("%.3f ", position_offsets[i]);
  }
  printf("\n");

  const std::string policy_config_path = POLICY_CONFIG_PATH;
  YAML::Node policy_config = YAML::LoadFile(policy_config_path);
  // humanoid configs list 22 joints (10 arm + 12 leg); this controller drives the 12 legs only
  const size_t gain_offset = (policy_config["joint_kp"].size() == N_JOINTS + 10) ? 10 : 0;
  for (size_t i=0; i<N_JOINTS; i+=1) {
    joint_kp[i] = policy_config["joint_kp"][i + gain_offset].as<float>();
    joint_kd[i] = policy_config["joint_kd"][i + gain_offset].as<float>();
    torque_limit[i] = policy_config["effort_limits"][i + gain_offset].as<float>();
  }
  printf("loaded policy config %s (gain offset %zu): kp %.1f kd %.1f effort %.1f\n",
    policy_config_path.c_str(), gain_offset, joint_kp[0], joint_kd[0], torque_limit[0]);
  config_control_dt_ = policy_config["control_dt"].as<float>();
  config_policy_dt_ = policy_config["policy_dt"].as<float>();
}

RealHumanoid::~RealHumanoid() {
  delete imu;
}


// Safety check (added 2026-11-24 after an encoder-wire break left R hip_pitch frozen while the policy kept running):
// a joint is faulted if its raw position AND velocity stay bit-identical for SAFETY_STALE_LOOPS loops
// while |target - measured| > SAFETY_STALE_ERR. On fault: all joints -> damping, state -> idle.
#define SAFETY_STALE_LOOPS  10     // 10 x 40 ms = 0.4 s
#define SAFETY_STALE_ERR    0.15f  // rad
static const char *JOINT_NAMES[N_JOINTS] = {
  "L hip_roll", "L hip_yaw", "L hip_pitch", "L knee", "L ankle_pitch", "L ankle_roll",
  "R hip_roll", "R hip_yaw", "R hip_pitch", "R knee", "R ankle_pitch", "R ankle_roll"};

// Start-pose check: plausible joint ranges while the robot hangs with straight legs (rad, calibrated frame).
// A missing calibration or a driver reset shifts a joint by k * 0.419 rad, which lands outside these ranges.
static const float START_POSE_MIN[N_JOINTS] = {-0.30f, -0.30f, -0.35f, -0.15f, -0.50f, -0.30f,
                                               -0.30f, -0.30f, -0.35f, -0.15f, -0.50f, -0.30f};
static const float START_POSE_MAX[N_JOINTS] = { 0.30f,  0.30f,  0.35f,  0.45f,  0.50f,  0.30f,
                                                0.30f,  0.30f,  0.35f,  0.45f,  0.50f,  0.30f};

bool RealHumanoid::check_start_pose() {
  bool ok = true;
  printf("[START CHECK] joint angles (deg), allowed range in brackets:\n");
  for (int i = 0; i < N_JOINTS; i += 1) {
    float q = position_measured[i];
    bool in = (q >= START_POSE_MIN[i]) && (q <= START_POSE_MAX[i]);
    printf("  %-14s %+7.1f  [%+5.0f, %+5.0f] %s\n", JOINT_NAMES[i], q * 57.2958f,
      START_POSE_MIN[i] * 57.2958f, START_POSE_MAX[i] * 57.2958f, in ? "" : "<-- OUT OF RANGE");
    if (!in) ok = false;
  }
  if (!ok) {
    printf("[START CHECK] WARNING: joint(s) out of the hanging range -> check calibration "
           "(re-run it after every power-up / driver reset). Init continues.\n");
  }
  return ok;
}

// Tracking guard: |target - measured| > SAFETY_TRACK_ERR for SAFETY_TRACK_LOOPS loops -> damping all.
#define SAFETY_TRACK_LOOPS  10     // 10 x 40 ms = 0.4 s
#define SAFETY_TRACK_ERR    0.6f   // rad

bool RealHumanoid::check_joint_safety() {
  bool ok = true;
  for (int i = 0; i < N_JOINTS; i += 1) {
    float terr = std::fabs(position_target[i] - position_measured[i]);
    safety_track_count_[i] = (terr > SAFETY_TRACK_ERR) ? safety_track_count_[i] + 1 : 0;
    if (safety_track_count_[i] >= SAFETY_TRACK_LOOPS) {
      printf("[SAFETY] %s (idx %d) stays %.2f rad away from target (measured %.3f, target %.3f) -> DAMPING ALL\n",
        JOINT_NAMES[i], i, terr, position_measured[i], position_target[i]);
      ok = false;
    }

    float rp = joint_ptrs[i]->get_measured_position();
    float rv = joint_ptrs[i]->get_measured_velocity();
    bool same = (rp == safety_prev_raw_pos_[i]) && (rv == safety_prev_raw_vel_[i]);
    bool far = std::fabs(position_target[i] - position_measured[i]) > SAFETY_STALE_ERR;
    safety_stale_count_[i] = (same && far) ? safety_stale_count_[i] + 1 : 0;
    safety_prev_raw_pos_[i] = rp;
    safety_prev_raw_vel_[i] = rv;
    if (safety_stale_count_[i] >= SAFETY_STALE_LOOPS) {
      printf("[SAFETY] %s (idx %d) reading frozen at %.3f while target %.3f -> DAMPING ALL\n",
        JOINT_NAMES[i], i, position_measured[i], position_target[i]);
      ok = false;
    }
  }
  return ok;
}

// Mode switch for all joints (2026-11-29). Sending 12-24 SDO frames 5 us apart overflowed the Arduino SLCAN
// bridges (3 TX buffers) and some motors silently stayed in their old mode (e.g. R ankle_pitch stayed DAMPING
// during RL init). Now: 1.5 ms between frames, whole sequence repeated 3x (idempotent), then stray rx flushed.
#define MODE_SWITCH_REPEAT 3
void RealHumanoid::set_all_modes(uint8_t mode, bool feed_first) {
  #if DEBUG_DISABLE_TRANSPORTS == 0
    for (int rep = 0; rep < MODE_SWITCH_REPEAT; rep += 1) {
      for (int i = 0; i < N_JOINTS; i += 1) {
        if (feed_first) { joint_ptrs[i]->feed(); usleep(1500); }
        joint_ptrs[i]->set_mode(mode);
        usleep(1500);
      }
    }
    usleep(3000);
    left_leg_bus.flush();
    right_leg_bus.flush();
  #endif
}

// Motion guard (2026-12-03). The 2026-12-03 run went into a growing 12 Hz fit (gyro 12 rad/s, joint targets
// up to 9 rad away, tilt 38 deg) because the IMU head on its 3D-printed rod resonates at 25 Hz.
// Thresholds vs the real-replica sim at normal operation (stand, 10 N pushes, walk 0.3/0.5 m/s, 5 deg cal error):
//   max gyro roll/pitch 1.8 rad/s, tilt 8.6 deg, joint vel 9.9 rad/s, oscillation events 2 per 6 steps.
// The fit log would have tripped the gyro check at 1.08 s and the oscillation check at 1.15 s.
#define SAFETY_GYRO_LIM      3.0f   // rad/s, |roll rate| or |pitch rate|
#define SAFETY_GYRO_LOOPS    2      // consecutive loops (40 ms each)
#define SAFETY_TILT_DEG      30.0f  // immediate
#define SAFETY_DQ_LIM        15.0f  // rad/s, any leg joint
#define SAFETY_DQ_LOOPS      2
#define SAFETY_OSC_STEP      0.25f  // rad: a target step this large followed by one this large in the other direction
#define SAFETY_OSC_EVENTS    3      // such reversals within the last 6 steps on one joint
// 2026-12-09: the reversal check alone also tripped on real fast stepping (~2-3 Hz, joints follow 20-40 deg).
// Trip only if the joint barely follows: measured peak-to-peak < SAFETY_OSC_FOLLOW x target peak-to-peak over
// the last 7 samples. Real logs: 6 Hz limit cycles (12-07 21:56) ratio 0.09-0.15, stepping trips 0.21-0.57.
#define SAFETY_OSC_FOLLOW    0.17f
// Joint target clamp (URDF limits), applied to every policy target. The fit produced targets up to 9 rad.
static const float JOINT_LIM_LO[12] = {-0.175f, -0.982f, -1.898f, 0.0f, -0.785f, -0.262f,
                                       -1.571f, -0.589f, -1.898f, 0.0f, -0.785f, -0.262f};
static const float JOINT_LIM_HI[12] = { 1.571f,  0.589f,  0.982f, 2.443f, 0.785f, 0.262f,
                                        0.175f,  0.982f,  0.982f, 2.443f, 0.785f, 0.262f};

void RealHumanoid::reset_motion_safety() {
  safety_gyro_count_ = 0;
  safety_dq_count_ = 0;
  safety_have_prev_tgt_ = false;
  for (int i = 0; i < N_JOINTS; i += 1) { safety_prev_dtgt_[i] = 0; safety_osc_hist_[i] = 0; }
  safety_buf_n_ = 0;
}

bool RealHumanoid::check_motion_safety() {
  bool ok = true;
  // body tilt from the IMU orientation (q = body -> world, w x y z): world up in body frame z = w^2 - x^2 - y^2 + z^2
  const float *q = imu->quaternion;
  float upz = q[0]*q[0] - q[1]*q[1] - q[2]*q[2] + q[3]*q[3];
  float tilt = std::acos(std::fmax(-1.0f, std::fmin(1.0f, upz))) * 57.2958f;
  if (tilt > SAFETY_TILT_DEG) {
    printf("[SAFETY] body tilt %.1f deg > %.0f -> DAMPING ALL\n", tilt, SAFETY_TILT_DEG);
    ok = false;
  }
  float gmax = std::fmax(std::fabs(imu->angular_velocity[0]), std::fabs(imu->angular_velocity[1]));
  safety_gyro_count_ = (gmax > SAFETY_GYRO_LIM) ? safety_gyro_count_ + 1 : 0;
  if (safety_gyro_count_ >= SAFETY_GYRO_LOOPS) {
    printf("[SAFETY] body rate %.2f rad/s > %.1f for %d loops -> DAMPING ALL\n", gmax, SAFETY_GYRO_LIM, SAFETY_GYRO_LOOPS);
    ok = false;
  }
  float vmax = 0; int vidx = 0;
  for (int i = 0; i < N_JOINTS; i += 1) {
    if (std::fabs(velocity_measured[i]) > vmax) { vmax = std::fabs(velocity_measured[i]); vidx = i; }
  }
  safety_dq_count_ = (vmax > SAFETY_DQ_LIM) ? safety_dq_count_ + 1 : 0;
  if (safety_dq_count_ >= SAFETY_DQ_LOOPS) {
    printf("[SAFETY] %s velocity %.1f rad/s > %.0f -> DAMPING ALL\n", JOINT_NAMES[vidx], vmax, SAFETY_DQ_LIM);
    ok = false;
  }
  // target oscillation: consecutive policy target steps of opposite sign, both larger than SAFETY_OSC_STEP,
  // AND the joint barely follows (see SAFETY_OSC_FOLLOW)
  {
    int slot = safety_buf_n_ % 7;
    for (int i = 0; i < N_JOINTS; i += 1) {
      safety_tgt_buf_[slot][i] = position_target[i];
      safety_pos_buf_[slot][i] = position_measured[i];
    }
    safety_buf_n_ += 1;
  }
  if (safety_have_prev_tgt_) {
    int nb = safety_buf_n_ < 7 ? safety_buf_n_ : 7;
    for (int i = 0; i < N_JOINTS; i += 1) {
      float d = position_target[i] - safety_prev_tgt_[i];
      bool ev = (d * safety_prev_dtgt_[i] < 0) && std::fabs(d) > SAFETY_OSC_STEP && std::fabs(safety_prev_dtgt_[i]) > SAFETY_OSC_STEP;
      safety_osc_hist_[i] = ((safety_osc_hist_[i] << 1) | (ev ? 1u : 0u)) & 0x3Fu;
      safety_prev_dtgt_[i] = d;
      if (__builtin_popcount(safety_osc_hist_[i]) >= SAFETY_OSC_EVENTS) {
        float tlo = 1e9f, thi = -1e9f, plo = 1e9f, phi = -1e9f;
        for (int k = 0; k < nb; k += 1) {
          tlo = std::fmin(tlo, safety_tgt_buf_[k][i]); thi = std::fmax(thi, safety_tgt_buf_[k][i]);
          plo = std::fmin(plo, safety_pos_buf_[k][i]); phi = std::fmax(phi, safety_pos_buf_[k][i]);
        }
        float ratio = (phi - plo) / std::fmax(thi - tlo, 1e-3f);
        if (ratio < SAFETY_OSC_FOLLOW) {
          printf("[SAFETY] %s target oscillating (%d reversals > %.2f rad in 6 steps, joint follows %.0f%%) -> DAMPING ALL\n",
            JOINT_NAMES[i], __builtin_popcount(safety_osc_hist_[i]), SAFETY_OSC_STEP, 100.0f * ratio);
          ok = false;
        }
      }
    }
  }
  for (int i = 0; i < N_JOINTS; i += 1) safety_prev_tgt_[i] = position_target[i];
  safety_have_prev_tgt_ = true;
  return ok;
}

void RealHumanoid::control_loop() {
  if (state == STATE_RL_RUNNING && !check_motion_safety()) {
    state = STATE_IDLE;
    next_state = STATE_IDLE;
    set_all_modes(MODE_DAMPING, false);
    reset_motion_safety();
  }
  if ((state == STATE_RL_INIT || state == STATE_RL_RUNNING) && !check_joint_safety()) {
    state = STATE_IDLE;
    next_state = STATE_IDLE;
    set_all_modes(MODE_DAMPING, false);
    for (int i = 0; i < N_JOINTS; i += 1) {
      safety_stale_count_[i] = 0;
      safety_track_count_[i] = 0;
    }
  }

  switch (state) {
    case STATE_IDLE:
      /* In this state, the motor positions are held at the current measured positions */
      /* When Y is pressed, the robot will switch to RL initialization mode */

      for (int i = 0; i < N_JOINTS; i += 1) {
        position_target[i] = position_measured[i];
      }
      if (next_state == STATE_RL_INIT) {
        check_start_pose();   // warning only (user request 2026-11-29): prints the table, never blocks init
      }
      if (next_state == STATE_RL_INIT) {
        printf("Switching to RL initialization mode\n");
        state = next_state;

        set_all_modes(MODE_POSITION, true);
        for (int i = 0; i < N_JOINTS; i += 1) {
          starting_positions[i] = position_target[i];
        }
        init_percentage = 0.0;
      }
      break;

    case STATE_RL_INIT:
      /* In this state, the robot will hold the getup position */
      // printf("init: %.3f\n", init_percentage);

      if (init_percentage < 1.0) {
        init_percentage += 1 / 200.0;
        init_percentage = init_percentage < 1.0 ? init_percentage : 1.0;

        for (size_t i=0; i<12; i+=1) {
          position_target[i] = linear_interpolate(starting_positions[i], rl_init_positions[i], init_percentage);
        }
      }
      else {
        if (next_state == STATE_RL_RUNNING) {
          printf("Switching to RL running mode\n");
          reset_motion_safety();
          state = next_state;
        }
        if (next_state == STATE_IDLE) {
          printf("Switching to idle mode\n");
          state = next_state;

          set_all_modes(MODE_DAMPING, false);
        }
      }
      break;

    case STATE_RL_RUNNING:
      /* In this state, the robot will follow the policy */
      for (int i = 0; i < N_LOWLEVEL_COMMANDS; i += 1) {
        position_target[i] = std::fmax(JOINT_LIM_LO[i], std::fmin(JOINT_LIM_HI[i], lowlevel_commands[i]));
      }

      if (next_state == STATE_IDLE) {
        printf("Switching to idle mode\n");
        state = next_state;

        set_all_modes(MODE_DAMPING, false);
      }

      break;
  }

  #if DEBUG_DISABLE_TRANSPORTS == 0
    update_joints();
  #endif

  #if DEBUG_JOINT_DATA_LOGGING == 1
    printf("%d %.2f \t%.2f \t%.2f \t- %.2f \t- %.2f \t%.2f \t",
      control_loop_count,
      position_measured[0], position_measured[1], position_measured[2],
      position_measured[3],
      position_measured[4], position_measured[5]);
    // printf(" %.2f \t%.2f \t%.2f \t- %.2f \t- %.2f \t%.2f",
    //   position_target[0], position_target[1], position_target[2],
    //   position_target[3],
    //   position_target[4], position_target[5]);
    printf("\n");
  #endif

  /* base_quat */
  lowlevel_states[0] = imu->quaternion[0];
  lowlevel_states[1] = imu->quaternion[1];
  lowlevel_states[2] = imu->quaternion[2];
  lowlevel_states[3] = imu->quaternion[3];

  /* base_ang_vel */
  lowlevel_states[4] = imu->angular_velocity[0];
  lowlevel_states[5] = imu->angular_velocity[1];
  lowlevel_states[6] = imu->angular_velocity[2];

  /* joint_positions */
  for (int i = 0; i < N_JOINTS; i += 1) {
    lowlevel_states[7 + i] = position_measured[i];
  }

  /* joint_velocities */
  for (int i = 0; i < N_JOINTS; i += 1) {
    lowlevel_states[19 + i] = velocity_measured[i];
  }

  /* mode */
  lowlevel_states[31] = state;

  /* command velocity */
  lowlevel_states[32] = stick_command_velocity_x_;
  lowlevel_states[33] = stick_command_velocity_y_;
  lowlevel_states[34] = stick_command_velocity_yaw_;

  // execute every 4 control loops
  if (control_loop_count >= (int)std::round(config_policy_dt_/ config_control_dt_)) {
    if (state == STATE_IDLE || state == STATE_RL_RUNNING) {
      uint32_t seq_before = policy_reply_seq_.load();
      size_t expected_bytes = sizeof(float) * N_LOWLEVEL_STATES;
      ssize_t actual_bytes = sendto(udp.sockfd, lowlevel_states, expected_bytes, 0, (const struct sockaddr *)&udp.send_addr, sizeof(udp.send_addr));

      if (actual_bytes < 0 || actual_bytes != expected_bytes) {
        printf("[Error] <UDP> Error sending: %s\n", strerror(errno));
      }

      // Apply the policy reply right away (2026-11-29). Before, it was applied at the start of the next loop,
      // i.e. ~40 ms after the observation; now ~2 ms (policy) + the batched exchange (~15 ms incl. stagger).
      if (state == STATE_RL_RUNNING && actual_bytes == (ssize_t)expected_bytes) {
        timespec t0, t1; clock_gettime(CLOCK_MONOTONIC, &t0);
        bool got = false;
        while (true) {
          if (policy_reply_seq_.load() != seq_before) { got = true; break; }
          clock_gettime(CLOCK_MONOTONIC, &t1);
          if ((t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) * 1e-6 > POLICY_REPLY_WAIT_MS) break;
          usleep(100);
        }
        if (got) {
          clock_gettime(CLOCK_MONOTONIC, &t1);
          double w = (t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) * 1e-6;
          g_wait_sum += w; g_wait_n += 1; if (w > g_wait_max) g_wait_max = w;
          for (int i = 0; i < N_LOWLEVEL_COMMANDS; i += 1)
            position_target[i] = std::fmax(JOINT_LIM_LO[i], std::fmin(JOINT_LIM_HI[i], lowlevel_commands[i]));
          #if DEBUG_DISABLE_TRANSPORTS == 0
            update_joints();
          #endif
        } else {
          policy_reply_miss_ += 1;
          if (policy_reply_miss_ % 25 == 1) printf("[WARN] policy reply not received within %d ms (%d misses)\n", POLICY_REPLY_WAIT_MS, policy_reply_miss_);
        }
      }
    }
    size_t expected_bytes = sizeof(float) * N_LOWLEVEL_STATES;
    struct sockaddr_in visualize_addr = {0};
    visualize_addr.sin_family = AF_INET;
    visualize_addr.sin_port = htons(VISUALIZE_PORT);
    visualize_addr.sin_addr.s_addr = inet_addr(HOST_IP_ADDR);
    ssize_t actual_bytes = sendto(udp.sockfd, lowlevel_states, expected_bytes, 0, (const struct sockaddr *)&visualize_addr, sizeof(visualize_addr));
    control_loop_count = 0;
  }

  control_loop_count += 1;
}

void RealHumanoid::imu_loop() {
  imu->update_reading();
}

// ---- keyboard teleop (no gamepad) ----
//   i : RL init (stand-up pose)    p : RL running (policy)    w : idle (damping)
//   Up/Down    : forward velocity  +/- 0.1 m/s
//   l / r      : lateral velocity  +/- 0.05 m/s (l = step left, r = step right)
//   Left/Right : yaw rate          +/- 0.1 rad/s (Left = turn left)
//   s / space  : zero all velocity commands
// Limits = training command ranges (humanoid env_cfg): vx +-1.0, vy +-0.5, wz +-1.5
static termios g_term_orig;
static bool g_term_raw = false;

static void restore_terminal() {
  if (g_term_raw) {
    tcsetattr(0, TCSANOW, &g_term_orig);
    g_term_raw = false;
  }
}

static float clampf(float v, float lim) { return std::fmax(-lim, std::fmin(lim, v)); }

void RealHumanoid::keyboard_loop() {
  if (!g_term_raw) {
    tcgetattr(0, &g_term_orig);
    termios raw = g_term_orig;
    raw.c_lflag &= ~(ICANON | ECHO);  // keep ISIG so Ctrl+C still works
    raw.c_cc[VMIN] = 0;
    raw.c_cc[VTIME] = 0;
    tcsetattr(0, TCSANOW, &raw);
    g_term_raw = true;
    atexit(restore_terminal);
    printf("[Keyboard] i=init p=policy w=idle | Up/Down=fwd/back l/r=step left/right Left/Right=turn s/space=stop\n");
  }

  unsigned char buf[32];
  ssize_t n = read(0, buf, sizeof(buf));
  if (n <= 0) return;

  bool cmd_changed = false;
  for (ssize_t i = 0; i < n; i += 1) {
    unsigned char c = buf[i];
    if (c == 0x1b && i + 2 < n && buf[i + 1] == '[') {  // arrow keys: ESC [ A/B/C/D
      switch (buf[i + 2]) {
        case 'A': stick_command_velocity_x_ += 0.1f; break;
        case 'B': stick_command_velocity_x_ -= 0.1f; break;
        case 'D': stick_command_velocity_yaw_ += 0.1f; break;
        case 'C': stick_command_velocity_yaw_ -= 0.1f; break;
      }
      i += 2;
      cmd_changed = true;
      continue;
    }
    switch (c) {
      case 'i': next_state = STATE_RL_INIT;    printf("[Keyboard] -> RL init\n"); break;
      case 'p': next_state = STATE_RL_RUNNING; printf("[Keyboard] -> RL running\n"); break;
      case 'w':
        next_state = STATE_IDLE;
        stick_command_velocity_x_ = stick_command_velocity_y_ = stick_command_velocity_yaw_ = 0.0f;
        printf("[Keyboard] -> idle (commands zeroed)\n");
        break;
      case 'l': stick_command_velocity_y_ += 0.05f; cmd_changed = true; break;
      case 'r': stick_command_velocity_y_ -= 0.05f; cmd_changed = true; break;
      case 's': case ' ':
        stick_command_velocity_x_ = stick_command_velocity_y_ = stick_command_velocity_yaw_ = 0.0f;
        cmd_changed = true;
        break;
    }
  }
  if (cmd_changed) {
    stick_command_velocity_x_ = clampf(stick_command_velocity_x_, 1.0f);
    stick_command_velocity_y_ = clampf(stick_command_velocity_y_, 0.5f);
    stick_command_velocity_yaw_ = clampf(stick_command_velocity_yaw_, 1.5f);
    // snap tiny float residue to 0
    if (std::fabs(stick_command_velocity_x_) < 1e-4f) stick_command_velocity_x_ = 0.0f;
    if (std::fabs(stick_command_velocity_y_) < 1e-4f) stick_command_velocity_y_ = 0.0f;
    if (std::fabs(stick_command_velocity_yaw_) < 1e-4f) stick_command_velocity_yaw_ = 0.0f;
    printf("[Keyboard] cmd vx %+.2f  vy %+.2f  yaw %+.2f\n",
      stick_command_velocity_x_, stick_command_velocity_y_, stick_command_velocity_yaw_);
  }
}

void RealHumanoid::joystick_loop() {
  size_t expected_bytes = 13;
  uint8_t udp_buffer[13];
  ssize_t actual_bytes = recvfrom(udp_joystick.sockfd, udp_buffer, expected_bytes, MSG_WAITALL, NULL, NULL);

  if (actual_bytes < 0 || actual_bytes != expected_bytes) {
    printf("[Error] <UDPStick> Error receiving: %s\n", strerror(errno));

    return;
  }

  uint8_t command_mode = udp_buffer[0];
  stick_command_velocity_x_ = *(float *)(udp_buffer + 1);
  stick_command_velocity_y_ = *(float *)(udp_buffer + 5);
  stick_command_velocity_yaw_ = *(float *)(udp_buffer + 9);

  if (command_mode != 0) {
    switch (command_mode) {
      case 1:
        next_state = STATE_IDLE;
        break;
      case 2:
        next_state = STATE_RL_INIT;
        break;
      case 3:
        next_state = STATE_RL_RUNNING;
        break;
      default:
        next_state = STATE_IDLE;
    }
  }
}

void RealHumanoid::process_actions() {

}

void RealHumanoid::process_observations() {

}

void RealHumanoid::policy_forward() {

}

void RealHumanoid::udp_recv() {
  size_t expected_bytes = sizeof(float) * N_LOWLEVEL_COMMANDS;
  ssize_t actual_bytes = recvfrom(udp.sockfd, lowlevel_commands, expected_bytes, MSG_WAITALL, NULL, NULL);

  if (actual_bytes < 0 || actual_bytes != expected_bytes) {
    printf("[Error] <UDP> Error receiving: %s\n", strerror(errno));
  } else {
    policy_reply_seq_.fetch_add(1);
  }
  //TODO: detect if the action is delayed

}

// Batched CAN exchange (2026-11-29). Old scheme: per L/R pair write+wait, 6 round trips = ~25 ms on the
// Arduino SLCAN bridges. Now 3 pairs are written back to back, then their replies are collected (matched by
// device id), 2 batches = ~15 ms. More than 3 frames in flight overflows the bridge (MCP2515 has 3 TX buffers).
static const int LEFT_LEG_IDX[6]  = {LEG_LEFT_HIP_ROLL_JOINT, LEG_LEFT_HIP_YAW_JOINT, LEG_LEFT_HIP_PITCH_JOINT,
                                     LEG_LEFT_KNEE_PITCH_JOINT, LEG_LEFT_ANKLE_PITCH_JOINT, LEG_LEFT_ANKLE_ROLL_JOINT};
static const int RIGHT_LEG_IDX[6] = {LEG_RIGHT_HIP_ROLL_JOINT, LEG_RIGHT_HIP_YAW_JOINT, LEG_RIGHT_HIP_PITCH_JOINT,
                                     LEG_RIGHT_KNEE_PITCH_JOINT, LEG_RIGHT_ANKLE_PITCH_JOINT, LEG_RIGHT_ANKLE_ROLL_JOINT};
#define CAN_BATCH 3

void RealHumanoid::read_batch(SocketCan &bus, const int *joint_idx, int n) {
  bool pending[CAN_BATCH];
  int left = n;
  for (int k = 0; k < n; k += 1) pending[k] = true;
  for (int attempt = 0; attempt < n + 3 && left > 0; attempt += 1) {
    can_frame f = bus.read();
    if (f.can_id == 0 && f.len == 0) break;   // timeout
    for (int k = 0; k < n; k += 1) {
      if (pending[k] && joint_ptrs[joint_idx[k]]->accept_pdo_2(f)) { pending[k] = false; left -= 1; break; }
    }
  }
}

void RealHumanoid::update_joints() {
  double t_start = now_ms();
  /* set target positions to joint controller */
  for (size_t i = 0; i < N_JOINTS; i += 1) {
    joint_ptrs[i]->set_target_position((position_target[i] + position_offsets[i]) * joint_axis_directions[i]);
  }

  for (int b = 0; b < 6; b += CAN_BATCH) {
    for (int k = 0; k < CAN_BATCH; k += 1) {
      joint_ptrs[LEFT_LEG_IDX[b + k]]->write_pdo_2();
      joint_ptrs[RIGHT_LEG_IDX[b + k]]->write_pdo_2();
    }
    read_batch(left_leg_bus, LEFT_LEG_IDX + b, CAN_BATCH);
    read_batch(right_leg_bus, RIGHT_LEG_IDX + b, CAN_BATCH);
  }

  /* update measured positions from joint controller */
  for (size_t i = 0; i < N_JOINTS; i += 1) {
    position_measured[i] = joint_ptrs[i]->get_measured_position() * joint_axis_directions[i] - position_offsets[i];
    velocity_measured[i] = joint_ptrs[i]->get_measured_velocity() * joint_axis_directions[i];
  }
  double dt = now_ms() - t_start; g_xchg_sum += dt; g_xchg_n += 1; if (dt > g_xchg_max) g_xchg_max = dt;
  if (now_ms() - g_report_t > 5000.0) {
    if (g_xchg_n > 0)
      printf("[TIMING] CAN exchange avg %.1f ms max %.1f ms (n=%d) | policy reply wait avg %.1f ms max %.1f ms (n=%d)\n",
        g_xchg_sum / g_xchg_n, g_xchg_max, g_xchg_n, g_wait_n ? g_wait_sum / g_wait_n : 0.0, g_wait_max, g_wait_n);
    g_xchg_sum = g_xchg_max = g_wait_sum = g_wait_max = 0; g_xchg_n = g_wait_n = 0; g_report_t = now_ms();
  }
}


void RealHumanoid::stop() {
  if (stopped == 0) {
    stopped = 1;

    restore_terminal();

    loop_udp_recv->shutdown();
    loop_control->shutdown();
    loop_keyboard->shutdown();
    loop_joystick->shutdown();

    set_all_modes(MODE_DAMPING, false);

    printf("Entered damping mode. Press Ctrl+C again to exit.\n");
  }
  else if (stopped == 1) {
    printf("exiting...\n");

    set_all_modes(MODE_IDLE, false);

    stopped = 2;

    sleep(1);
  }


  printf("RealHumanoid stopped\n");
}

void RealHumanoid::initialize() {
  ssize_t status;

  #if DEBUG_DISABLE_TRANSPORTS == 0
    // // left arm
    // left_arm_bus.open("can0");
    // if (!left_arm_bus.isOpen()) {
    //   printf("[ERROR] <Main>: Error initializing left arm transport\n");
    //   exit(1);
    // }

    // // right arm
    // right_arm_bus.open("can1");
    // if (!right_arm_bus.isOpen()) {
    //   printf("[ERROR] <Main>: Error initializing right arm transport\n");
    //   exit(1);
    // }

    // left leg  (CAN numbering follows the official Joint ID Mapping: can0 L-arm, can1 R-arm, can2 L-leg, can3 R-leg)
    left_leg_bus.open("can2");
    if (!left_leg_bus.isOpen()) {
      printf("[ERROR] <Main>: Error initializing left leg transport\n");
      exit(1);
    }

    // right leg
    right_leg_bus.open("can3");
    if (!right_leg_bus.isOpen()) {
      printf("[ERROR] <Main>: Error initializing right leg transport\n");
      exit(1);
    }
  #endif

  // // left arm
  // joint_ptrs[ARM_LEFT_SHOULDER_PITCH_JOINT] = std::make_shared<MotorController>(&left_arm_bus, 1);
  // joint_ptrs[ARM_LEFT_SHOULDER_ROLL_JOINT] = std::make_shared<MotorController>(&left_arm_bus, 3);
  // joint_ptrs[ARM_LEFT_SHOULDER_YAW_JOINT] = std::make_shared<MotorController>(&left_arm_bus, 5);
  // joint_ptrs[ARM_LEFT_ELBOW_PITCH_JOINT] = std::make_shared<MotorController>(&left_arm_bus, 7);
  // joint_ptrs[ARM_LEFT_ELBOW_ROLL_JOINT] = std::make_shared<MotorController>(&left_arm_bus, 9);

  // // right arm
  // joint_ptrs[ARM_RIGHT_SHOULDER_PITCH_JOINT] = std::make_shared<MotorController>(&right_arm_bus, 2);
  // joint_ptrs[ARM_RIGHT_SHOULDER_ROLL_JOINT] = std::make_shared<MotorController>(&right_arm_bus, 4);
  // joint_ptrs[ARM_RIGHT_SHOULDER_YAW_JOINT] = std::make_shared<MotorController>(&right_arm_bus, 6);
  // joint_ptrs[ARM_RIGHT_ELBOW_PITCH_JOINT] = std::make_shared<MotorController>(&right_arm_bus, 8);
  // joint_ptrs[ARM_RIGHT_ELBOW_ROLL_JOINT] = std::make_shared<MotorController>(&right_arm_bus, 10);

  // left leg
  // left leg motor IDs (hand/motion-verified 2026-11-19): hip_roll 6, hip_yaw 1, hip_pitch 2, knee 3, ankle_pitch 4, ankle_roll 5
  joint_ptrs[LEG_LEFT_HIP_ROLL_JOINT] = std::make_shared<MotorController>(&left_leg_bus, 6);
  joint_ptrs[LEG_LEFT_HIP_YAW_JOINT] = std::make_shared<MotorController>(&left_leg_bus, 1);
  joint_ptrs[LEG_LEFT_HIP_PITCH_JOINT] = std::make_shared<MotorController>(&left_leg_bus, 2);
  joint_ptrs[LEG_LEFT_KNEE_PITCH_JOINT] = std::make_shared<MotorController>(&left_leg_bus, 3);
  joint_ptrs[LEG_LEFT_ANKLE_PITCH_JOINT] = std::make_shared<MotorController>(&left_leg_bus, 4);
  joint_ptrs[LEG_LEFT_ANKLE_ROLL_JOINT] = std::make_shared<MotorController>(&left_leg_bus, 5);

  // right leg
  joint_ptrs[LEG_RIGHT_HIP_ROLL_JOINT] = std::make_shared<MotorController>(&right_leg_bus, 2);
  joint_ptrs[LEG_RIGHT_HIP_YAW_JOINT] = std::make_shared<MotorController>(&right_leg_bus, 4);
  joint_ptrs[LEG_RIGHT_HIP_PITCH_JOINT] = std::make_shared<MotorController>(&right_leg_bus, 6);
  joint_ptrs[LEG_RIGHT_KNEE_PITCH_JOINT] = std::make_shared<MotorController>(&right_leg_bus, 8);
  joint_ptrs[LEG_RIGHT_ANKLE_PITCH_JOINT] = std::make_shared<MotorController>(&right_leg_bus, 12);
  joint_ptrs[LEG_RIGHT_ANKLE_ROLL_JOINT] = std::make_shared<MotorController>(&right_leg_bus, 14);


  set_all_modes(MODE_IDLE, false);

  imu = new IMU(IMU_PATH, IMU_BAUDRATE);

  status = imu->init();
  if (status < 0) {
    printf("[ERROR] <Main>: Error initializing IMU\n");
    exit(1);
  }

  status = initialize_udp(&udp, "0.0.0.0", POLICY_ACS_PORT, ROBOT_IP_ADDR, POLICY_OBS_PORT);
  if (status < 0) {
    printf("[ERROR] <Main>: Error initializing UDP\n");
    exit(1);
  }

  // Initialize joystick UDP socket to listen on ROBOT_IP:10011 and send to ROBOT_IP:10011
  status = initialize_udp(&udp_joystick, "0.0.0.0", JOYSTICK_PORT, "127.0.0.1", JOYSTICK_PORT);
  if (status < 0) {
    printf("[ERROR] <Main>: Error initializing UDP joystick\n");
    exit(1);
  }

  // 500 Hz UDP receive
  loop_udp_recv = std::make_shared<LoopFunc>("loop_udp_recv", 0.002, [this] { udp_recv(); }, 1, true, 49);

  // 500 Hz IMU input
  loop_imu = std::make_shared<LoopFunc>("loop_imu", 0.002, [this] { imu_loop(); }, 1, true, 49);

  // 20 Hz keyboard input
  loop_keyboard = std::make_shared<LoopFunc>("loop_keyboard", 0.05, [this] { keyboard_loop(); }, 0, true, 19);

  // 20 Hz joystick input
  loop_joystick = std::make_shared<LoopFunc>("loop_joystick", 0.05, [this] { joystick_loop(); }, 1, true, 19);

  // we want to ensure all packages are transmitted before killing this thread
  // 100 Hz control loop
  loop_control = std::make_shared<LoopFunc>("loop_control", config_control_dt_,  /* was 0.004; SLCAN round trips take ~24 ms */ [this] { control_loop(); }, 0, false, 50, true);
}


void RealHumanoid::run() {
  initialize();

  printf("Enabling motors...\n");

  printf("read config joint_kp:\n [");
  for (int i = 0; i < N_JOINTS; i += 1) {
    printf("%.3f ", joint_kp[i]);
  }
  printf("]\n");
  printf("read config joint_kd:\n [");
  for (int i = 0; i < N_JOINTS; i += 1) {
    printf("%.3f ", joint_kd[i]);
  }
  printf("]\n");
  printf("read config torque_limit:\n [");
  for (int i = 0; i < N_JOINTS; i += 1) {
    printf("%.3f ", torque_limit[i]);
  }
  printf("]\n");

  #if DEBUG_DISABLE_TRANSPORTS == 0
    // Arduino SLCAN is slow (~0.5 ms/frame over serial): pace the frames (was 10-100 us gaps),
    // otherwise the socket tx queue overflows and gain writes are silently dropped
    // 2026-11-29: whole gain write done twice (a single dropped frame left R ankle_pitch at the flash 0.2 Nm once)
    for (int rep = 0; rep < 2; rep += 1)
    for (int i = 0; i < N_JOINTS; i += 1) {
      usleep(3000);
      joint_ptrs[i]->write_position_kp(joint_kp[i]);
      usleep(3000);
      joint_ptrs[i]->write_position_kd(joint_kd[i]);
      usleep(3000);
      joint_ptrs[i]->write_torque_limit(torque_limit[i]);
      usleep(3000);
      joint_ptrs[i]->feed();
      usleep(3000);
      joint_ptrs[i]->set_mode(MODE_DAMPING);
    }
    usleep(100000);
    int flushed = left_leg_bus.flush() + right_leg_bus.flush();
    printf("flushed %d pending rx frames\n", flushed);
  #endif

  printf("Motors enabled\n");

  loop_udp_recv->start();
  loop_keyboard->start();
  loop_joystick->start();
  loop_imu->start();
  loop_control->start();

  while (stopped != 2) {
    sleep(1);
  }
}
