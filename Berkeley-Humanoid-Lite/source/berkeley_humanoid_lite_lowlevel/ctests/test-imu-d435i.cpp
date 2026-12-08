// D435i IMU test: prints projected gravity (body frame, unit) and angular velocity at ~10 Hz.
#include <math.h>
#include <time.h>
#include "imu_d435i.h"

int main(int argc, char **argv) {
  double T = argc > 1 ? atof(argv[1]) : 1e9;
  IMU imu(nullptr, 0);
  if (imu.init() < 0) return 1;
  timespec t0, t; clock_gettime(CLOCK_MONOTONIC, &t0);
  double next = 0;
  while (1) {
    imu.update_reading();
    clock_gettime(CLOCK_MONOTONIC, &t);
    double el = (t.tv_sec - t0.tv_sec) + (t.tv_nsec - t0.tv_nsec) * 1e-9;
    if (el > T) break;
    if (el >= next) {
      next += 0.1;
      const float *q = imu.quaternion;
      // projected gravity = R^T * (0,0,-1)
      float g[3] = {-2*(q[1]*q[3]-q[0]*q[2]), -2*(q[0]*q[1]+q[2]*q[3]), -(q[0]*q[0]-q[1]*q[1]-q[2]*q[2]+q[3]*q[3])};
      float roll = atan2f(-g[1], -g[2]) * 180 / M_PI, pitch = asinf(fmaxf(-1, fminf(1, g[0]))) * 180 / M_PI;
      printf("t=%5.1f proj_g %+.3f %+.3f %+.3f | roll %+6.1f pitch %+6.1f deg | w %+.2f %+.2f %+.2f | n_acc %lu n_gyr %lu\n",
             el, g[0], g[1], g[2], roll, pitch, imu.angular_velocity[0], imu.angular_velocity[1], imu.angular_velocity[2],
             (unsigned long)imu.n_accel, (unsigned long)imu.n_gyro);
      fflush(stdout);
    }
    usleep(2000);
  }
  printf("rates: accel %.0f Hz gyro %.0f Hz\n", imu.n_accel / T, imu.n_gyro / T);
  return 0;
}
