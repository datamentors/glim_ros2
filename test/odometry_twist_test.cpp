#include <cmath>

#include <gtest/gtest.h>
#include <glim_ros/odometry_twist.hpp>

namespace {

using Trajectory = Eigen::Matrix<double, 8, -1>;

void set_sample(Trajectory& traj, int i, double t, const Eigen::Vector3d& p, const Eigen::Quaterniond& q) {
  traj.col(i) << t, p.x(), p.y(), p.z(), q.x(), q.y(), q.z(), q.w();
}

Eigen::Isometry3d yaw_pose(double yaw) {
  Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
  T.linear() = Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix();
  return T;
}

// Facing +90 deg yaw and moving forward at 1 m/s: [0, 1, 0] in odom is
// [1, 0, 0] in the IMU frame. Upstream GLIM publishes the former.
TEST(OdometryTwist, FrameStampLinearIsInImuFrame) {
  const Eigen::Isometry3d T_odom_imu = yaw_pose(M_PI_2);
  const glim::ImuTwist twist = glim::imu_twist_at_frame_stamp(T_odom_imu, Eigen::Vector3d(0.0, 1.0, 0.0), Trajectory(8, 0));
  EXPECT_NEAR(twist.linear.x(), 1.0, 1e-9);
  EXPECT_NEAR(twist.linear.y(), 0.0, 1e-9);
  EXPECT_NEAR(twist.linear.z(), 0.0, 1e-9);
  EXPECT_TRUE(twist.angular.isZero()) << "No IMU-rate samples, so no rotation rate";
}

// Rolling about the IMU's own x axis while yawed +90 deg: in the IMU frame
// that is [w, 0, 0]; in odom it would be [0, w, 0].
TEST(OdometryTwist, FrameStampAngularIsInImuFrame) {
  const double w = 0.8;
  const double dt = 0.01;
  const Eigen::Quaterniond q0(Eigen::AngleAxisd(M_PI_2, Eigen::Vector3d::UnitZ()));
  const Eigen::Quaterniond q1 = q0 * Eigen::Quaterniond(Eigen::AngleAxisd(w * dt, Eigen::Vector3d::UnitX()));
  Trajectory traj(8, 3);
  set_sample(traj, 0, 100.0, Eigen::Vector3d::Zero(), q0);
  set_sample(traj, 1, 100.0 + dt, Eigen::Vector3d::Zero(), q1);
  set_sample(traj, 2, 100.0 + 2 * dt, Eigen::Vector3d::Zero(), q1);

  Eigen::Isometry3d T_odom_imu = Eigen::Isometry3d::Identity();
  T_odom_imu.linear() = q0.toRotationMatrix();
  const glim::ImuTwist twist = glim::imu_twist_at_frame_stamp(T_odom_imu, Eigen::Vector3d::Zero(), traj);
  EXPECT_NEAR(twist.angular.x(), w, 1e-9);
  EXPECT_NEAR(twist.angular.y(), 0.0, 1e-9);
  EXPECT_NEAR(twist.angular.z(), 0.0, 1e-9);
}

// Driving a circle (1 m/s forward, 0.5 rad/s yaw) starting at +90 deg yaw.
// The final sample sits 1 us after the previous one with 0.1 mm of position
// noise, the way the real trajectory ends exactly at scan_end_time; naive
// last-pair differencing would report ~100 m/s.
TEST(OdometryTwist, ScanEndUsesTrajectoryAndSkipsTinyFinalInterval) {
  const double v = 1.0;
  const double w = 0.5;
  const double yaw0 = M_PI_2;
  auto state = [&](double s) {
    const double yaw = yaw0 + w * s;
    const Eigen::Vector3d p((v / w) * (std::sin(yaw) - std::sin(yaw0)), -(v / w) * (std::cos(yaw) - std::cos(yaw0)), 0.0);
    return std::make_pair(p, Eigen::Quaterniond(Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ())));
  };

  const int n = 11;
  Trajectory traj(8, n + 1);
  for (int i = 0; i < n; ++i) {
    const auto [p, q] = state(0.01 * i);
    set_sample(traj, i, 100.0 + 0.01 * i, p, q);
  }
  const double s_last = 0.01 * (n - 1) + 1e-6;
  auto [p_last, q_last] = state(s_last);
  p_last.x() += 1e-4;
  set_sample(traj, n, 100.0 + s_last, p_last, q_last);

  const glim::ImuTwist twist = glim::imu_twist_at_scan_end(traj);
  EXPECT_NEAR(twist.linear.x(), v, 2e-2);
  EXPECT_NEAR(twist.linear.y(), 0.0, 2e-2);
  EXPECT_NEAR(twist.linear.z(), 0.0, 1e-9);
  EXPECT_NEAR(twist.angular.z(), w, 1e-6);
  EXPECT_NEAR(twist.angular.x(), 0.0, 1e-9);
  EXPECT_NEAR(twist.angular.y(), 0.0, 1e-9);
}

}  // namespace
