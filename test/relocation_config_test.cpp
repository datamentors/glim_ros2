// Copyright 2026 Ardia Robotics
// SPDX-License-Identifier: MIT
#include <gtest/gtest.h>

#include <rclcpp/rclcpp.hpp>
#include <rclcpp_lifecycle/lifecycle_node.hpp>

#include <glim_ros/relocation_config.hpp>

namespace {

class RelocationConfigTest : public ::testing::Test {
protected:
  static void SetUpTestSuite() { rclcpp::init(0, nullptr); }
  static void TearDownTestSuite() { rclcpp::shutdown(); }
};

TEST_F(RelocationConfigTest, ProfileOverridesReachPluginJson) {
  rclcpp::NodeOptions options;
  options.parameter_overrides({
    {"global_mapping_reloc.reference_map_path", "/maps/commissioning_reference"},
    {"global_mapping_reloc.enable_reference_tracking", true},
    {"global_mapping_reloc.reference_tracking_reviewed", false},
    {"global_mapping_reloc.tracking_min_overlap", 0.75},
    {"global_mapping_reloc.tracking_max_rms_m", 0.08},
    {"global_mapping_reloc.tracking_min_spread_m2", 0.02},
  });
  rclcpp_lifecycle::LifecycleNode node("relocation_profile_test", options);
  auto config = nlohmann::json::parse(R"({"global_mapping_reloc":{"reference_map_path":"/maps/default"}})");

  glim::apply_relocation_parameters(node, config);

  const auto& policy = config.at("global_mapping_reloc");
  EXPECT_EQ(policy.at("reference_map_path"), "/maps/commissioning_reference");
  EXPECT_EQ(policy.at("enable_reference_tracking"), true);
  EXPECT_EQ(policy.at("reference_tracking_reviewed"), false);
  EXPECT_EQ(policy.at("tracking_min_overlap"), 0.75);
  EXPECT_EQ(policy.at("tracking_max_rms_m"), 0.08);
  EXPECT_EQ(policy.at("tracking_min_spread_m2"), 0.02);
  EXPECT_TRUE(node.get_parameter("global_mapping_reloc.enable_reference_tracking").as_bool());
}

TEST_F(RelocationConfigTest, UnspecifiedOverridesPreserveJsonPolicy) {
  rclcpp_lifecycle::LifecycleNode node("relocation_json_test");
  auto config = nlohmann::json::parse(R"({"global_mapping_reloc":{
    "reference_map_path":"/maps/saved", "enable_reference_tracking":true,
    "reference_tracking_reviewed":true, "tracking_min_overlap":0.85,
    "tracking_max_rms_m":0.05, "tracking_min_spread_m2":0.04,
    "registration_error_factor_type":"VGICP_GPU"}})");
  const auto original = config;

  glim::apply_relocation_parameters(node, config);

  EXPECT_EQ(config, original);
}

TEST_F(RelocationConfigTest, ExplicitFalseOverridesJsonTrueAndReconfigureUsesCurrentParameters) {
  rclcpp::NodeOptions options;
  options.parameter_overrides({
    {"global_mapping_reloc.enable_reference_tracking", false},
    {"global_mapping_reloc.reference_tracking_reviewed", false},
  });
  rclcpp_lifecycle::LifecycleNode node("relocation_false_test", options);
  auto config = nlohmann::json::parse(R"({"global_mapping_reloc":{
    "enable_reference_tracking":true,"reference_tracking_reviewed":true}})");
  glim::apply_relocation_parameters(node, config);
  EXPECT_EQ(config["global_mapping_reloc"]["enable_reference_tracking"], false);
  EXPECT_EQ(config["global_mapping_reloc"]["reference_tracking_reviewed"], false);

  ASSERT_TRUE(node.set_parameter({"global_mapping_reloc.enable_reference_tracking", true}).successful);
  ASSERT_TRUE(node.set_parameter({"global_mapping_reloc.tracking_min_overlap", 0.9}).successful);
  glim::apply_relocation_parameters(node, config);
  EXPECT_EQ(config["global_mapping_reloc"]["enable_reference_tracking"], true);
  EXPECT_EQ(config["global_mapping_reloc"]["tracking_min_overlap"], 0.9);
  EXPECT_EQ(config["global_mapping_reloc"]["reference_tracking_reviewed"], false);
}

TEST_F(RelocationConfigTest, LegacyTemplateDefaultsDoNotApproveTracking) {
  rclcpp_lifecycle::LifecycleNode node("relocation_defaults_test");
  auto config = nlohmann::json::parse(R"({"global_mapping_reloc":{"reference_map_path":"/maps/default"}})");
  glim::apply_relocation_parameters(node, config);

  const auto& policy = config.at("global_mapping_reloc");
  EXPECT_EQ(policy.at("enable_reference_tracking"), false);
  EXPECT_EQ(policy.at("reference_tracking_reviewed"), false);
  EXPECT_EQ(policy.at("tracking_min_overlap"), 0.60);
  EXPECT_EQ(policy.at("tracking_max_rms_m"), 0.12);
  EXPECT_EQ(policy.at("tracking_min_spread_m2"), 0.01);
}

}  // namespace
