#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>

namespace glim {

/// Linear and angular velocity of the IMU, both expressed in the IMU frame.
struct ImuTwist {
  Eigen::Vector3d linear = Eigen::Vector3d::Zero();
  Eigen::Vector3d angular = Eigen::Vector3d::Zero();
};

namespace odometry_twist_detail {

inline Eigen::Quaterniond orientation(const Eigen::Matrix<double, 8, -1>& traj, int i) {
  return Eigen::Quaterniond(traj(7, i), traj(4, i), traj(5, i), traj(6, i)).normalized();
}

// Body-frame rotation rate between two IMU-rate samples. The rotation-vector
// increment is the same whether expressed in sample a's or sample b's frame.
inline Eigen::Vector3d angular_velocity(const Eigen::Matrix<double, 8, -1>& traj, int a, int b) {
  const double dt = traj(0, b) - traj(0, a);
  if (dt <= 0.0) {
    return Eigen::Vector3d::Zero();
  }
  const Eigen::AngleAxisd delta(orientation(traj, a).conjugate() * orientation(traj, b));
  return delta.axis() * delta.angle() / dt;
}

}  // namespace odometry_twist_detail

/// IMU twist at the frame stamp. `v_odom_imu` and `T_odom_imu` are both sampled
/// at the stamp; column 0 of `imu_rate_trajectory` ([t, x, y, z, qx, qy, qz, qw])
/// is also at the stamp, so the rotation rate comes from columns 0 and 1.
inline ImuTwist imu_twist_at_frame_stamp(
  const Eigen::Isometry3d& T_odom_imu,
  const Eigen::Vector3d& v_odom_imu,
  const Eigen::Matrix<double, 8, -1>& imu_rate_trajectory) {
  ImuTwist twist;
  twist.linear = T_odom_imu.linear().transpose() * v_odom_imu;
  if (imu_rate_trajectory.cols() >= 2) {
    twist.angular = odometry_twist_detail::angular_velocity(imu_rate_trajectory, 0, 1);
  }
  return twist;
}

/// IMU twist at the last `imu_rate_trajectory` sample (scan end). The frame's
/// velocity is only known at the stamp, so both components come from the
/// trajectory itself. The final sample interval can be arbitrarily short (it
/// ends exactly at scan end), so differencing reaches back at least `min_dt`.
/// Requires at least two samples.
inline ImuTwist imu_twist_at_scan_end(const Eigen::Matrix<double, 8, -1>& imu_rate_trajectory, double min_dt = 0.005) {
  const int last = static_cast<int>(imu_rate_trajectory.cols()) - 1;
  int k = last - 1;
  while (k > 0 && imu_rate_trajectory(0, last) - imu_rate_trajectory(0, k) < min_dt) {
    --k;
  }
  ImuTwist twist;
  const double dt = imu_rate_trajectory(0, last) - imu_rate_trajectory(0, k);
  if (dt <= 0.0) {
    return twist;
  }
  const Eigen::Vector3d v_odom = (imu_rate_trajectory.block<3, 1>(1, last) - imu_rate_trajectory.block<3, 1>(1, k)) / dt;
  twist.linear = odometry_twist_detail::orientation(imu_rate_trajectory, last).conjugate() * v_odom;
  twist.angular = odometry_twist_detail::angular_velocity(imu_rate_trajectory, k, last);
  return twist;
}

}  // namespace glim
