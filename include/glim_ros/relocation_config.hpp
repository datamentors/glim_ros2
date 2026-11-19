// Copyright 2026 Ardia Robotics
// SPDX-License-Identifier: MIT
#pragma once

#include <string>
#include <type_traits>

#include <nlohmann/json.hpp>

namespace glim {

// Relocalization plugins read JSON during construction, before they receive a
// ROS node. Resolve profile overrides here so their backend and monitor see
// the same effective policy, including explicit false values.
template <typename Node>
void apply_relocation_parameters(Node& node, nlohmann::json& config) {
  auto& relocation = config["global_mapping_reloc"];
  const auto apply = [&](const std::string& key, const auto& fallback) {
    using Value = std::decay_t<decltype(fallback)>;
    const std::string name = "global_mapping_reloc." + key;
    Value value = relocation.value(key, fallback);
    if (!node.has_parameter(name)) {
      node.template declare_parameter<Value>(name, value);
    }
    node.get_parameter(name, value);
    relocation[key] = value;
  };

  apply("reference_map_path", std::string{});
  apply("enable_reference_tracking", false);
  apply("reference_tracking_reviewed", false);
  apply("tracking_min_overlap", 0.60);
  apply("tracking_max_rms_m", 0.12);
  apply("tracking_min_spread_m2", 0.01);
}

}  // namespace glim
