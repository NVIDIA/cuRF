// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Per-carrier device arithmetic shared by the carrier writers (equivalent_points.cu and
 *        table_rows.cu), so every mesh carrier is stored with the same operations.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <curf/core/status.hpp>
#include <curf/core/types.hpp>
#include <limits>

#include "carriers/mesh_rows.hpp"

namespace curf::complex_scene::carrier_detail {
  template <class T>
  inline __device__ T* device_data(const TensorView& view) {
    return static_cast<T*>(view.data);
  }

  constexpr unsigned kMeshThreads = 256;

  // Carrier class labels of a mesh: PO tiles and SBR paths, and diffuse points.
  constexpr std::uint16_t kPoClass = 0;
  constexpr std::uint16_t kDiffuseClass = 1;

  inline Status launch_grid(std::size_t entry_count, unsigned& blocks) noexcept {
    const std::size_t needed = (entry_count + kMeshThreads - 1) / kMeshThreads;
    if (needed > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()))
      return failure(StatusCode::work_limit, "complex scene mesh carrier launch is too large");
    blocks = static_cast<unsigned>(needed);
    return success();
  }

  // One carrier at output row-major index `output` of the [T, N] arrays: the anchor
  // subtraction in binary64 and one conversion to f64, as for point targets; the velocity
  // and the amplitude rounded once to f32 and c64.
  inline __device__ void write_carrier(const CarrierArrays& arrays,
                                       std::size_t output,
                                       const ScenePoint& position_m,
                                       const curf::Vec3& velocity_m_s,
                                       const ScenePoint& reference_anchor_m,
                                       const c128& amplitude) {
    const double relative_m[] = {position_m.x_m - reference_anchor_m.x_m,
                                 position_m.y_m - reference_anchor_m.y_m,
                                 position_m.z_m - reference_anchor_m.z_m};
    const double velocity[] = {velocity_m_s.x, velocity_m_s.y, velocity_m_s.z};
    for (int j = 0; j < 3; ++j) {
      device_data<double>(arrays.entry_pos)[3 * output + j] = relative_m[j];
      device_data<float>(arrays.velocity)[3 * output + j] = static_cast<float>(velocity[j]);
    }
    device_data<c64>(arrays.amplitude)[output] = {static_cast<float>(amplitude.real()),
                                                  static_cast<float>(amplitude.imag())};
  }

  // One mesh carrier for the mesh point `local_m` of the row's pose, with the rigid-body
  // velocity at the point.
  inline __device__ void write_mesh_carrier(const CarrierArrays& arrays,
                                            std::size_t output,
                                            const MeshRowPose& pose,
                                            const curf::Vec3& local_m,
                                            const ScenePoint& reference_anchor_m,
                                            const c128& amplitude) {
    const ScenePoint position_m = mesh_point_in_scene(pose, local_m);
    write_carrier(arrays,
                  output,
                  position_m,
                  mesh_point_velocity(pose, position_m),
                  reference_anchor_m,
                  amplitude);
  }

  inline __device__ void write_mesh_labels(const CarrierArrays& arrays,
                                           std::size_t column,
                                           std::int64_t instance_id,
                                           std::uint16_t class_id,
                                           std::uint8_t bounce_order) {
    device_data<std::int64_t>(arrays.instance_id)[column] = instance_id;
    device_data<std::uint16_t>(arrays.class_id)[column] = class_id;
    device_data<std::uint8_t>(arrays.bounce_order)[column] = bounce_order;
  }

}  // namespace curf::complex_scene::carrier_detail
