// Intel RealSense D435i IMU reader. See imu_d435i.h.

#include "imu_d435i.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <string>

static const char *IIO = "/sys/bus/iio/devices/";

static std::string read_attr(const std::string &p) {
  FILE *f = fopen(p.c_str(), "r");
  if (!f) return "";
  char buf[128] = {0};
  if (!fgets(buf, sizeof(buf), f)) buf[0] = 0;
  fclose(f);
  std::string s(buf);
  while (!s.empty() && (s.back() == '\n' || s.back() == ' ')) s.pop_back();
  return s;
}

static bool write_attr(const std::string &p, const std::string &v) {
  FILE *f = fopen(p.c_str(), "w");
  if (!f) { printf("[ERROR] <IMU>: cannot open %s: %s\n", p.c_str(), strerror(errno)); return false; }
  bool ok = fputs(v.c_str(), f) >= 0;
  ok = (fclose(f) == 0) && ok;
  if (!ok) printf("[ERROR] <IMU>: write %s=%s failed: %s\n", p.c_str(), v.c_str(), strerror(errno));
  return ok;
}

static int find_dev(const char *name) {
  for (int i = 0; i < 16; i++) {
    if (read_attr(std::string(IIO) + "iio:device" + std::to_string(i) + "/name") == name) return i;
  }
  return -1;
}

static int open_buffer(int dev, const char *chan, int hz, float *scale) {
  std::string d = std::string(IIO) + "iio:device" + std::to_string(dev) + "/";
  std::string c = chan;
  write_attr(d + "buffer/enable", "0");
  if (!write_attr(d + "in_" + c + "_sampling_frequency", std::to_string(hz))) return -1;
  for (const char *a : {"x", "y", "z"}) {
    if (!write_attr(d + "scan_elements/in_" + c + "_" + a + "_en", "1")) return -1;
  }
  if (!write_attr(d + "scan_elements/in_timestamp_en", "1")) return -1;
  write_attr(d + "buffer/length", "128");
  if (!write_attr(d + "buffer/enable", "1")) return -1;
  *scale = atof(read_attr(d + "in_" + c + "_scale").c_str());
  printf("[INFO] <IMU>: iio:device%d %s %s Hz, scale %g\n", dev, chan,
         read_attr(d + "in_" + c + "_sampling_frequency").c_str(), *scale);
  std::string dn = "/dev/iio:device" + std::to_string(dev);
  int fd = open(dn.c_str(), O_RDONLY | O_NONBLOCK);
  if (fd < 0) printf("[ERROR] <IMU>: open %s: %s\n", dn.c_str(), strerror(errno));
  return fd;
}

// scan layout (le): s32 x, s32 y, s32 z, pad 4, s64 timestamp(ns)
struct __attribute__((packed)) Scan { int32_t v[3]; int32_t pad; int64_t ts; };

// Rotation R that maps the unit vector along u onto z = (0,0,1) (Rodrigues). Returns the angle in degrees.
static float align_to_z(const float u_in[3], float R[3][3]) {
  float u[3] = {u_in[0], u_in[1], u_in[2]};
  float n = sqrtf(u[0]*u[0] + u[1]*u[1] + u[2]*u[2]);
  for (float &x : u) x /= n;
  float k[3] = {u[1], -u[0], 0};             // u x z
  float s = sqrtf(k[0]*k[0] + k[1]*k[1]), c = u[2];
  for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) R[i][j] = (i == j);
  if (s > 1e-6f) {
    for (float &x : k) x /= s;
    float K[3][3] = {{0, -k[2], k[1]}, {k[2], 0, -k[0]}, {-k[1], k[0], 0}};
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) {
      float kk = 0;
      for (int m = 0; m < 3; m++) kk += K[i][m] * K[m][j];
      R[i][j] += s * K[i][j] + (1 - c) * kk;
    }
  }
  return atan2f(s, c) * 180.0f / M_PI;
}

// Live IMU trim (2026-12-06): D435I_TRIM_FILE holds "pitch_deg roll_deg" (robot-page convention:
// pitch + = leaning forward, roll + = leaning right). A pose that reads (pitch, roll) with trim 0 reads 0 with
// this trim. Re-read every ~0.5 s, so the robot page can change it while build/main runs; the Mahony filter
// (kp 1) then moves the estimate to the new zero over ~1-2 s (no step into the policy).
void IMU::poll_trim(bool force) {
  if (!force && ++trim_poll_ < 250) return;
  trim_poll_ = 0;
  float p = 0, r = 0;
  FILE *f = fopen(D435I_TRIM_FILE, "r");
  if (f) { if (fscanf(f, "%f %f", &p, &r) != 2) { p = 0; r = 0; } fclose(f); }
  if (p > 15) p = 15; if (p < -15) p = -15; if (r > 15) r = 15; if (r < -15) r = -15;
  if (!force && p == trim_p_ && r == trim_r_) return;
  float sp = sinf(p * M_PI / 180), sr = sinf(r * M_PI / 180);
  float ut[3] = {-sp, sr, sqrtf(fmaxf(1e-6f, 1 - sp*sp - sr*sr))};   // world-up of that pose, robot frame
  float C[3][3], Rn[3][3];
  align_to_z(ut, C);
  for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) {
    Rn[i][j] = 0;
    for (int m = 0; m < 3; m++) Rn[i][j] += C[i][m] * Rm_[m][j];
  }
  memcpy(R_, Rn, sizeof(R_));
  trim_p_ = p; trim_r_ = r;
  printf("[INFO] <IMU>: trim pitch %+.2f roll %+.2f deg (%s)\n", p, r, D435I_TRIM_FILE);
}

IMU::IMU(const char *, speed_t) {}

IMU::~IMU() {
  if (fd_accel_ >= 0) close(fd_accel_);
  if (fd_gyro_ >= 0) close(fd_gyro_);
  for (int d : {dev_accel_, dev_gyro_}) {
    if (d >= 0) write_attr(std::string(IIO) + "iio:device" + std::to_string(d) + "/buffer/enable", "0");
  }
}

ssize_t IMU::init() {
  quaternion[0] = 1; quaternion[1] = quaternion[2] = quaternion[3] = 0;
  for (int i = 0; i < 3; i++) { angular_velocity[i] = 0; gravity_vector[i] = 0; }

  // mount rotation: rotate measured up vector u onto z = (0,0,1) (Rodrigues)
  float u[3] = {D435I_MOUNT_UP_FWD, D435I_MOUNT_UP_LEFT, D435I_MOUNT_UP_UP};
  float tilt = align_to_z(u, Rm_);
  printf("[INFO] <IMU>: D435i mount tilt correction %.1f deg\n", tilt);
  poll_trim(true);

  dev_accel_ = find_dev("accel_3d");
  dev_gyro_ = find_dev("gyro_3d");
  if (dev_accel_ < 0 || dev_gyro_ < 0) {
    printf("[ERROR] <IMU>: D435i IIO devices not found (accel %d, gyro %d)\n", dev_accel_, dev_gyro_);
    return -1;
  }
  fd_accel_ = open_buffer(dev_accel_, "accel", D435I_ACCEL_HZ, &scale_accel_);
  fd_gyro_ = open_buffer(dev_gyro_, "anglvel", D435I_GYRO_HZ, &scale_gyro_);
  if (fd_accel_ < 0 || fd_gyro_ < 0) return -1;

  // wait for the first accel sample and initialise orientation from gravity
  for (int i = 0; i < 100 && !have_acc_; i++) { usleep(10000); update_reading(); }
  if (!have_acc_) { printf("[ERROR] <IMU>: no accel data\n"); return -1; }
  const float *a = acc_;
  float an = sqrtf(a[0]*a[0] + a[1]*a[1] + a[2]*a[2]);
  float roll = atan2f(a[1], a[2]);
  float pitch = atan2f(-a[0], sqrtf(a[1]*a[1] + a[2]*a[2]));
  float cr = cosf(roll / 2), sr = sinf(roll / 2), cp = cosf(pitch / 2), sp = sinf(pitch / 2);
  quaternion[0] = cr * cp; quaternion[1] = sr * cp; quaternion[2] = cr * sp; quaternion[3] = -sr * sp;
  printf("[INFO] <IMU>: initial |a|=%.2f roll %.1f pitch %.1f deg\n", an, roll * 180 / M_PI, pitch * 180 / M_PI);
  return 0;
}

void IMU::to_robot(const int32_t raw[3], float scale, float out[3]) {
  float m[3] = {-raw[2] * scale, raw[0] * scale, -raw[1] * scale};  // fwd, left, up
  for (int i = 0; i < 3; i++) out[i] = R_[i][0]*m[0] + R_[i][1]*m[1] + R_[i][2]*m[2];
}

// Biquad notches (RBJ cookbook) at D435I_GYRO_NOTCH_HZ (head resonance) and D435I_GYRO_NOTCH2_HZ (6 Hz limit cycle),
// coefficients from the actual sample interval dt.
void IMU::notch_stage(int s, float f0, float q, float g[3], float dt) {
  if (f0 <= 0) return;
  if (!notch_init_[s]) {  // start at steady state (no startup transient)
    for (int k = 0; k < 3; k++) { nx1_[s][k] = nx2_[s][k] = ny1_[s][k] = ny2_[s][k] = g[k]; }
    notch_init_[s] = true;
  }
  float w0 = 2.0f * 3.14159265f * f0 * dt;
  float al = sinf(w0) / (2.0f * q), c = cosf(w0), a0 = 1.0f + al;
  float b0 = 1.0f / a0, b1 = -2.0f * c / a0, b2 = 1.0f / a0, a1 = -2.0f * c / a0, a2 = (1.0f - al) / a0;
  for (int k = 0; k < 3; k++) {
    float y = b0 * g[k] + b1 * nx1_[s][k] + b2 * nx2_[s][k] - a1 * ny1_[s][k] - a2 * ny2_[s][k];
    nx2_[s][k] = nx1_[s][k]; nx1_[s][k] = g[k]; ny2_[s][k] = ny1_[s][k]; ny1_[s][k] = y;
    g[k] = y;
  }
}

void IMU::notch(float g[3], float dt) {
  if (dt < 0.001f) dt = 0.001f;
  if (dt > 0.005f) dt = 0.005f;
  notch_stage(0, D435I_GYRO_NOTCH_HZ, D435I_GYRO_NOTCH_Q, g, dt);
  notch_stage(1, D435I_GYRO_NOTCH2_HZ, D435I_GYRO_NOTCH2_Q, g, dt);
}

// Mahony complementary filter (no integral term), q = body -> world
void IMU::mahony(const float g[3], float dt) {
  float gx = g[0], gy = g[1], gz = g[2];
  float *q = quaternion;
  float an = sqrtf(acc_[0]*acc_[0] + acc_[1]*acc_[1] + acc_[2]*acc_[2]);
  if (have_acc_ && an > 1e-3f) {
    float ax = acc_[0] / an, ay = acc_[1] / an, az = acc_[2] / an;
    // estimated world-up in body frame
    float vx = 2 * (q[1]*q[3] - q[0]*q[2]);
    float vy = 2 * (q[0]*q[1] + q[2]*q[3]);
    float vz = q[0]*q[0] - q[1]*q[1] - q[2]*q[2] + q[3]*q[3];
    gx += D435I_MAHONY_KP * (ay * vz - az * vy);
    gy += D435I_MAHONY_KP * (az * vx - ax * vz);
    gz += D435I_MAHONY_KP * (ax * vy - ay * vx);
  }
  float h = 0.5f * dt;
  float q0 = q[0], q1 = q[1], q2 = q[2], q3 = q[3];
  q[0] += (-q1*gx - q2*gy - q3*gz) * h;
  q[1] += ( q0*gx + q2*gz - q3*gy) * h;
  q[2] += ( q0*gy - q1*gz + q3*gx) * h;
  q[3] += ( q0*gz + q1*gy - q2*gx) * h;
  float n = sqrtf(q[0]*q[0] + q[1]*q[1] + q[2]*q[2] + q[3]*q[3]);
  for (int i = 0; i < 4; i++) q[i] /= n;
}

void IMU::update_reading() {
  poll_trim(false);
  Scan buf[64];
  ssize_t r;
  while ((r = read(fd_accel_, buf, sizeof(buf))) > 0) {
    for (size_t i = 0; i < (size_t)r / sizeof(Scan); i++) {
      int32_t v[3] = {buf[i].v[0], buf[i].v[1], buf[i].v[2]};
      to_robot(v, scale_accel_, acc_);
      have_acc_ = true;
      n_accel++;
    }
    for (int i = 0; i < 3; i++) gravity_vector[i] = acc_[i];
  }
  while ((r = read(fd_gyro_, buf, sizeof(buf))) > 0) {
    for (size_t i = 0; i < (size_t)r / sizeof(Scan); i++) {
      float g[3];
      int32_t v[3] = {buf[i].v[0], buf[i].v[1], buf[i].v[2]};
      to_robot(v, scale_gyro_, g);
      float dt = last_gyro_ts_ ? (buf[i].ts - last_gyro_ts_) * 1e-9f : 0.0f;
      if (dt < 0 || dt > 0.05f) dt = 0;
      last_gyro_ts_ = buf[i].ts;
      if (dt > 0) notch(g, dt);
      if (dt > 0) mahony(g, dt);
      for (int k = 0; k < 3; k++) angular_velocity[k] = g[k];
      n_gyro++;
    }
  }
}
