// Copyright 2026 Ardia Robotics
// SPDX-License-Identifier: MIT
#pragma once

#include <string>
#include <nlohmann/json.hpp>
#include <rclcpp_lifecycle/lifecycle_node.hpp>

namespace glim {
namespace detail {

template <typename T>
T declare_and_get(rclcpp_lifecycle::LifecycleNode& node, const std::string& name, const T& default_value) {
  if (!node.has_parameter(name)) {
    node.declare_parameter<T>(name, default_value);
  }
  T value = default_value;
  node.get_parameter(name, value);
  return value;
}

// Plugins consume the effective JSON, not the ROS parameter overrides directly.
// Preserve the distinction between enabling measurement and approving its use.
inline void configure_reference_tracking(rclcpp_lifecycle::LifecycleNode& node, nlohmann::json& config) {
  for (const auto* key : {"enable_reference_tracking", "reference_tracking_reviewed"}) {
    config[key] = declare_and_get<bool>(node, std::string("global_mapping_reloc.") + key, config.value(key, false));
  }
  config["tracking_min_overlap"] = declare_and_get<double>(node,
    "global_mapping_reloc.tracking_min_overlap", config.value("tracking_min_overlap", 0.60));
  config["tracking_max_rms_m"] = declare_and_get<double>(node,
    "global_mapping_reloc.tracking_max_rms_m", config.value("tracking_max_rms_m", 0.12));
  config["tracking_min_spread_m2"] = declare_and_get<double>(node,
    "global_mapping_reloc.tracking_min_spread_m2", config.value("tracking_min_spread_m2", 0.01));
}

}  // namespace detail
}  // namespace glim
