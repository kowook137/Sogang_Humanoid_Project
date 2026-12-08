// Intel RealSense D435i IMU reader (Linux kernel hid-sensor IIO, buffered mode).
// Drop-in replacement for the official IMU class (same public members/methods).
// Requires root (writes IIO sysfs + opens /dev/iio:deviceN).
//
// Output (robot base frame: x forward, y left, z up):
//   quaternion       : base orientation (w, x, y, z), Mahony filter (yaw drifts; policy uses only projected gravity)
//   angular_velocity : base angular velocity, rad/s

#pragma once

#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <termios.h>
#include <unistd.h>

// Raw D435i HID axes -> robot axes, measured 2026-11-24 (lens facing forward):
//   forward = -raw_z, left = +raw_x, up = -raw_y
// Mount tilt: "up" direction measured at rest (robot hanging upright) in the mapped frame,
// camera intentionally pitched down ~17 deg. Rotation aligning this to (0,0,1) is applied.
#define D435I_MOUNT_UP_FWD   (-0.3069f)  // 2026-12-06 19:06 zero (rollouts #1-5 stood 15-17 s); 19:12 zero (-0.2310, 0.0382, 0.9722) reverted; orig -0.291
#define D435I_MOUNT_UP_LEFT  ( 0.0263f)  // (orig -0.013)
#define D435I_MOUNT_UP_UP    ( 0.9514f)  // (orig 0.957)

// live trim file (relative to the cwd of build/main = lowlevel dir), written by scripts/imu_monitor.py
#define D435I_TRIM_FILE "imu_trim.txt"

#define D435I_ACCEL_HZ  250
#define D435I_GYRO_HZ   400
#define D435I_MAHONY_KP 1.0f
// Gyro notch (2026-12-03): the D435i sits on the head, held by a 3D-printed rod. Tap test: head pitch resonance
// 25.0 Hz (roll 42 Hz), lightly damped. 25 Hz = the 25 Hz control rate -> the policy fed on the head ringing and
// went into a growing 12 Hz fit. Biquad notch on every raw gyro sample (before Mahony and the policy).
// Real-replica sim: head model fits without the notch, stands/walks normally with it. 0 = off.
#define D435I_GYRO_NOTCH_HZ 25.0f
#define D435I_GYRO_NOTCH_Q  2.0f
// Second gyro notch (2026-12-07): real robot (policy smooth7997) goes into a growing ~6 Hz limit cycle (targets 6.1-6.5 Hz,
// gyro the same; motor-side joints barely move). Log replay: gyro is the driving input (notch Q1.5 halves the policy's
// 6 Hz reaction; joint pos/vel filtering does nothing). Real-replica sim: stand/walk unchanged, push fwd 10 N / walk 0.3 better.
// Phase cost at 1.5 Hz (gait) ~ -10 deg. 0 = off.
#define D435I_GYRO_NOTCH2_HZ 6.2f
#define D435I_GYRO_NOTCH2_Q  1.5f

class IMU {
  public:
    float quaternion[4];        // quaternion, (w, x, y, z)
    float angular_velocity[3];  // angular velocity, (x, y, z), rad/s
    float gravity_vector[3];    // latest accelerometer (robot frame), m/s^2

    IMU(const char *path, speed_t baudrate);  // args ignored (kept for API compatibility)
    ~IMU();

    ssize_t init();
    void update_reading();

    uint64_t n_accel = 0, n_gyro = 0;

  private:
    int dev_accel_ = -1, dev_gyro_ = -1;     // iio device index
    int fd_accel_ = -1, fd_gyro_ = -1;
    float scale_accel_ = 0, scale_gyro_ = 0;
    float R_[3][3];                          // mapped frame -> robot frame (mount tilt + live trim)
    float Rm_[3][3];                         // mount tilt only
    float trim_p_ = 0, trim_r_ = 0;
    int trim_poll_ = 0;
    void poll_trim(bool force);
    float acc_[3] = {0, 0, 0};
    bool have_acc_ = false;
    int64_t last_gyro_ts_ = 0;

    void to_robot(const int32_t raw[3], float scale, float out[3]);
    void mahony(const float g[3], float dt);
    void notch(float g[3], float dt);
    void notch_stage(int s, float f0, float q, float g[3], float dt);
    float nx1_[2][3] = {}, nx2_[2][3] = {}, ny1_[2][3] = {}, ny2_[2][3] = {};   // [stage][axis]
    bool notch_init_[2] = {false, false};
};
