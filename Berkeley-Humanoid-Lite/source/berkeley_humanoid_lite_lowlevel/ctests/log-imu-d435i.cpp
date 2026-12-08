// D435i IMU logger for latency/consistency analysis: every 2 ms prints
// host_time quat(w,x,y,z) gyro(x,y,z) n_gyro n_accel   (CSV, stdout)
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>
#include "imu_d435i.h"

int main(int argc, char **argv) {
  double T = argc > 1 ? atof(argv[1]) : 20.0;
  IMU imu(nullptr, 0);
  if (imu.init() < 0) return 1;
  timespec t0, t; clock_gettime(CLOCK_MONOTONIC, &t0);
  printf("t,qw,qx,qy,qz,gx,gy,gz,n_gyro,n_acc\n");
  while (1) {
    imu.update_reading();
    clock_gettime(CLOCK_MONOTONIC, &t);
    double el = (t.tv_sec - t0.tv_sec) + (t.tv_nsec - t0.tv_nsec) * 1e-9;
    if (el > T) break;
    const float *q = imu.quaternion; const float *w = imu.angular_velocity;
    printf("%.5f,%.6f,%.6f,%.6f,%.6f,%.5f,%.5f,%.5f,%lu,%lu\n", el, q[0], q[1], q[2], q[3], w[0], w[1], w[2],
           (unsigned long)imu.n_gyro, (unsigned long)imu.n_accel);
    usleep(2000);
  }
  return 0;
}
