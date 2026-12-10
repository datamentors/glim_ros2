// Copyright 2026 Ardia Robotics
// SPDX-License-Identifier: MIT
#include <gtest/gtest.h>
#include <glim_ros/parameter_config.hpp>

class ParameterConfigTest : public testing::Test {
protected:
  void SetUp() override {
    if (!rclcpp::ok()) rclcpp::init(0, nullptr);
  }
};

TEST_F(ParameterConfigTest, RobotProfileOverridesReachPluginJson) {
  rclcpp::NodeOptions options;
  options.parameter_overrides({
    rclcpp::Parameter("global_mapping_reloc.enable_reference_tracking", true),
    rclcpp::Parameter("global_mapping_reloc.reference_tracking_reviewed", false),
    rclcpp::Parameter("global_mapping_reloc.tracking_min_overlap", 0.72),
    rclcpp::Parameter("global_mapping_reloc.tracking_max_rms_m", 0.08),
    rclcpp::Parameter("global_mapping_reloc.tracking_min_spread_m2", 0.04)});
  rclcpp_lifecycle::LifecycleNode node("profile_parameters", options);
  nlohmann::json config = {{"reference_map_path", "/maps/example"}};
  glim::detail::configure_reference_tracking(node, config);
  EXPECT_EQ(config["enable_reference_tracking"], true);
  EXPECT_EQ(config["reference_tracking_reviewed"], false);
  EXPECT_EQ(config["tracking_min_overlap"], 0.72);
  EXPECT_EQ(config["tracking_max_rms_m"], 0.08);
  EXPECT_EQ(config["tracking_min_spread_m2"], 0.04);
  EXPECT_EQ(config["reference_map_path"], "/maps/example");
}

TEST_F(ParameterConfigTest, MissingApprovalRemainsFalse) {
  rclcpp_lifecycle::LifecycleNode node("missing_approval");
  nlohmann::json config = {{"enable_reference_tracking", true}};
  glim::detail::configure_reference_tracking(node, config);
  EXPECT_EQ(config["enable_reference_tracking"], true);
  EXPECT_EQ(config["reference_tracking_reviewed"], false);
}

TEST_F(ParameterConfigTest, ExplicitRevocationOverridesTemplateApproval) {
  rclcpp::NodeOptions options;
  options.parameter_overrides({rclcpp::Parameter("global_mapping_reloc.reference_tracking_reviewed", false)});
  rclcpp_lifecycle::LifecycleNode node("revoked_approval", options);
  nlohmann::json config = {{"reference_tracking_reviewed", true}};
  glim::detail::configure_reference_tracking(node, config);
  EXPECT_EQ(config["reference_tracking_reviewed"], false);
}

TEST_F(ParameterConfigTest, WrongApprovalTypeIsRejected) {
  rclcpp::NodeOptions options;
  options.parameter_overrides({rclcpp::Parameter("global_mapping_reloc.reference_tracking_reviewed", "true")});
  rclcpp_lifecycle::LifecycleNode node("invalid_approval", options);
  nlohmann::json config = nlohmann::json::object();
  EXPECT_THROW(glim::detail::configure_reference_tracking(node, config),
    rclcpp::exceptions::InvalidParameterTypeException);
}
