// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief CUDA writers of equivalent-point carrier rows.
 *
 * Each thread stores one [TX, carrier] row with the same operations, in the
 * same order, as the point-target scatter path, so a point given here and the
 * same point given to curf.simulation.stage.scatter produce bit-identical carriers.
 * The PO tile kernels pose each mesh tile for its TX row and prepare its PO
 * case and shadow ray.
 */
#include <cstddef>
#include <curf/core/types.hpp>
#include <limits>

#include "carriers/equivalent_points.hpp"

namespace curf::complex_scene {
  namespace {
    template <class T>
    __device__ T* device_data(const TensorView& view) {
      return static_cast<T*>(view.data);
    }

    // Kernel argument size with CUDA alignment, for the check below.
    template <class... Args>
    constexpr std::size_t launch_argument_bytes() noexcept {
      std::size_t bytes = 0;
      ((bytes = (bytes + alignof(Args) - 1) / alignof(Args) * alignof(Args) + sizeof(Args)), ...);
      return bytes;
    }
    static_assert(launch_argument_bytes<CarrierArrays,
                                        EquivalentPointBatch,
                                        ScenePoint,
                                        std::int32_t,
                                        std::size_t>() <= 32764);

    // One thread per batch row. The position is binary64 scene meters; the
    // anchor subtraction is done in binary64 and converted to f64 directly,
    // with no f32 rounding. Amplitude = coefficient * sqrt(rcs), rounded
    // once to f32 per component.
    __global__ void equivalent_point_rows_kernel(CarrierArrays arrays,
                                                 const __grid_constant__ EquivalentPointBatch batch,
                                                 ScenePoint reference_anchor_m,
                                                 std::int32_t tx_row,
                                                 std::size_t carrier_count) {
      const std::size_t batch_index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (batch_index >= batch.size) return;

      const EquivalentPointRow& row = batch.rows[batch_index];
      const std::size_t carrier = batch.first + batch_index;
      const std::size_t output = static_cast<std::size_t>(tx_row) * carrier_count + carrier;
      const double anchor_m[] = {reference_anchor_m.x_m,
                                 reference_anchor_m.y_m,
                                 reference_anchor_m.z_m};
      for (int j = 0; j < 3; ++j) {
        device_data<double>(arrays.entry_pos)[3 * output + j] = row.position_m[j] - anchor_m[j];
        device_data<float>(arrays.velocity)[3 * output + j] =
            static_cast<float>(row.velocity_m_s[j]);
      }

      const double amplitude = sqrt(row.rcs_sqm);
      device_data<c64>(arrays.amplitude)[output] = {
          static_cast<float>(row.coefficient_re * amplitude),
          static_cast<float>(row.coefficient_im * amplitude)};

      if (tx_row == 0) {
        device_data<std::int64_t>(arrays.instance_id)[carrier] = row.instance_id;
        device_data<std::uint16_t>(arrays.class_id)[carrier] = 0;
        device_data<std::uint8_t>(arrays.bounce_order)[carrier] = row.bounce_order;
      }
    }

    constexpr unsigned kMeshThreads = 256;

    // Carrier class labels of a mesh: PO tiles and SBR paths, and diffuse points.
    constexpr std::uint16_t kPoClass = 0;
    constexpr std::uint16_t kDiffuseClass = 1;

    // Ray in the byte layout of trace/tracer.hpp, written in device code without the
    // std::array accessors.
    struct ShadowRay {
      double origin_m[3];
      double direction[3];
      double max_distance_m;
    };
    static_assert(sizeof(ShadowRay) == sizeof(Ray) && alignof(ShadowRay) == alignof(Ray));
    static_assert(offsetof(Ray, origin_m) == offsetof(ShadowRay, origin_m) &&
                  offsetof(Ray, direction) == offsetof(ShadowRay, direction) &&
                  offsetof(Ray, max_distance_m) == offsetof(ShadowRay, max_distance_m));

    Status launch_grid(std::size_t entry_count, unsigned& blocks) noexcept {
      const std::size_t needed = (entry_count + kMeshThreads - 1) / kMeshThreads;
      if (needed > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()))
        return failure(StatusCode::work_limit, "complex scene mesh carrier launch is too large");
      blocks = static_cast<unsigned>(needed);
      return success();
    }

    // One thread per entry. The shadow ray runs from the centroid lifted along the
    // normal to the radar, with the operations of the host reference
    // reference::mesh_po_amplitudes_host.
    __global__ void po_tile_requests_kernel(PoTileChunk chunk) {
      const std::size_t index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (index >= chunk.entry_count) return;
      const std::size_t entry = chunk.first_entry + index;
      const std::size_t row = entry / chunk.tile_count;
      const std::size_t tile = entry % chunk.tile_count;
      const MeshRowPose& pose = chunk.poses[row];

      TrianglePoCase request = chunk.templates[tile];
      request.radar_m = pose.radar_local_m;
      request.frequency_hz = pose.carrier_hz;
      request.up_direction = pose.up_local;

      if (chunk.shadow_rays != nullptr) {
        const PoTileGeometry& geometry = chunk.tiles[tile];
        const curf::Vec3 origin_m =
            po_detail::sum(geometry.centroid_m,
                           po_detail::scaled(geometry.normal, chunk.shadow_offset_m));
        const curf::Vec3 to_radar_m = curf::subtract(pose.radar_local_m, origin_m);
        const double distance_m = po_detail::norm(to_radar_m);
        ShadowRay ray{{origin_m.x, origin_m.y, origin_m.z}, {0.0, 0.0, 1.0}, 1.0};
        if (distance_m > 0.0 && finite_value(distance_m)) {
          const curf::Vec3 direction = po_detail::scaled(to_radar_m, 1.0 / distance_m);
          ray.direction[0] = direction.x;
          ray.direction[1] = direction.y;
          ray.direction[2] = direction.z;
          ray.max_distance_m = distance_m;
        } else {
          // The radar sits on the lifted centroid: the tile cannot be seen.
          for (curf::Vec3& vertex_m : request.vertices_m) vertex_m = geometry.centroid_m;
        }
        reinterpret_cast<ShadowRay*>(chunk.shadow_rays)[index] = ray;
      }
      chunk.cases[index] = request;
    }

    // One carrier at output row-major index `output` of the [T, N] arrays: the anchor
    // subtraction in binary64 and one conversion to f64, as for point targets; the velocity
    // and the amplitude rounded once to f32 and c64.
    __device__ void write_carrier(const CarrierArrays& arrays,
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
    __device__ void write_mesh_carrier(const CarrierArrays& arrays,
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

    __device__ void write_mesh_labels(const CarrierArrays& arrays,
                                      std::size_t column,
                                      std::int64_t instance_id,
                                      std::uint16_t class_id,
                                      std::uint8_t bounce_order) {
      device_data<std::int64_t>(arrays.instance_id)[column] = instance_id;
      device_data<std::uint16_t>(arrays.class_id)[column] = class_id;
      device_data<std::uint8_t>(arrays.bounce_order)[column] = bounce_order;
    }

    // One thread per entry; the position arithmetic is mesh_point_in_scene.
    __global__ void po_tile_rows_kernel(CarrierArrays arrays,
                                        PoTileChunk chunk,
                                        ScenePoint reference_anchor_m,
                                        std::int64_t instance_id) {
      const std::size_t index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (index >= chunk.entry_count) return;
      const std::size_t entry = chunk.first_entry + index;
      const std::size_t row = entry / chunk.tile_count;
      const std::size_t tile = entry % chunk.tile_count;

      const bool visible = chunk.blocked == nullptr || chunk.blocked[index] == 0;
      const c128 amplitude = visible ? chunk.amplitudes[index] : c128{0.0, 0.0};
      const std::size_t column = chunk.first_column + tile;
      write_mesh_carrier(arrays,
                         row * chunk.carrier_count + column,
                         chunk.poses[row],
                         chunk.tiles[tile].centroid_m,
                         reference_anchor_m,
                         amplitude);
      if (row == 0) write_mesh_labels(arrays, column, instance_id, kPoClass, 1);
    }

    // One thread per entry: the entry's sigma0 once, then each of the tile's points.
    __global__ void diffuse_rows_kernel(CarrierArrays arrays,
                                        PoTileChunk chunk,
                                        DiffuseRows diffuse,
                                        ScenePoint reference_anchor_m,
                                        std::int64_t instance_id) {
      const std::size_t index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (index >= chunk.entry_count) return;
      const std::size_t entry = chunk.first_entry + index;
      const std::size_t row = entry / chunk.tile_count;
      const std::size_t tile = entry % chunk.tile_count;
      const DiffuseTile points = diffuse.tiles[tile];
      if (points.count == 0) return;

      // The tile's own geometry: the case may hold collapsed vertices (no shadow ray).
      const TrianglePoCase& geometry = chunk.templates[tile];
      const TrianglePoCase& request = chunk.cases[index];
      const curf::Vec3 doubled_area_normal =
          curf::cross(curf::subtract(geometry.vertices_m[1], geometry.vertices_m[0]),
                      curf::subtract(geometry.vertices_m[2], geometry.vertices_m[0]));
      const double doubled_area_m2 = po_detail::norm(doubled_area_normal);
      const curf::Vec3 centroid_m = po_detail::centroid(geometry.vertices_m);
      const curf::Vec3 to_radar_m = curf::subtract(request.radar_m, centroid_m);
      const double range_m = po_detail::norm(to_radar_m);
      // A case whose vertices were collapsed (the radar on the lifted centroid) is unseen.
      const double request_doubled_area_m2 = po_detail::norm(
          curf::cross(curf::subtract(request.vertices_m[1], request.vertices_m[0]),
                      curf::subtract(request.vertices_m[2], request.vertices_m[0])));
      const bool visible = (chunk.blocked == nullptr || chunk.blocked[index] == 0) &&
                           request_doubled_area_m2 > po_detail::kMinimumDoubledAreaM2;
      double sigma0 = 0.0;
      if (visible && doubled_area_m2 > po_detail::kMinimumDoubledAreaM2 && range_m > 0.0) {
        const double cosine =
            fmin(curf::dot(to_radar_m, doubled_area_normal) / (range_m * doubled_area_m2), 1.0);
        if (cosine > 0.0) {
          // The specular factor of the face in the radar H/V basis, as in PO.
          const double reflectivity = cuda::std::norm(po_detail::radar_basis_reflection(
              request.surface,
              request.polarization,
              cosine,
              po_detail::scaled(doubled_area_normal, 1.0 / doubled_area_m2),
              po_detail::scaled(to_radar_m, 1.0 / range_m),
              request.up_direction));
          sigma0 = diffuse_sigma0(diffuse.surfaces[points.material], reflectivity, cosine);
        }
      }
      const double scale = sqrt(sigma0 * points.weight_m2);

      const std::size_t first_column = chunk.first_column + chunk.tile_count + points.first;
      for (std::uint32_t j = 0; j < points.count; ++j) {
        const curf::Vec3 point_m =
            diffuse_point(geometry.vertices_m,
                          points.levels,
                          j,
                          diffuse_uniform(diffuse.seed, tile, j, DiffuseDraw::u),
                          diffuse_uniform(diffuse.seed, tile, j, DiffuseDraw::v));
        const double phase_rad =
            2.0 * curf::kPi * diffuse_uniform(diffuse.seed, tile, j, DiffuseDraw::phase);
        const std::size_t column = first_column + j;
        write_mesh_carrier(arrays,
                           row * chunk.carrier_count + column,
                           chunk.poses[row],
                           point_m,
                           reference_anchor_m,
                           c128{scale * cos(phase_rad), scale * sin(phase_rad)});
        if (row == 0) write_mesh_labels(arrays, column, instance_id, kDiffuseClass, 1);
      }
    }

    // One thread per [row, slot] of the group.
    __global__ void sbr_path_rows_kernel(CarrierArrays arrays,
                                         SbrPathRows rows,
                                         ScenePoint reference_anchor_m,
                                         std::int64_t instance_id) {
      const std::size_t index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (index >= rows.row_count * rows.slot_count) return;
      const std::size_t row = rows.first_row + index / rows.slot_count;
      const std::size_t slot = index % rows.slot_count;
      const std::size_t column = rows.first_column + slot;

      const SbrPathCarrier& path = rows.paths[index];
      write_mesh_carrier(arrays,
                         row * rows.carrier_count + column,
                         rows.poses[row],
                         path.equivalent_m,
                         reference_anchor_m,
                         path.amplitude);
      if (row == 0)
        write_mesh_labels(arrays, column, instance_id, kPoClass, rows.bounce_orders[slot]);
    }

    // One thread per entry: R * x + origin, each component summing x, y, z in order, then
    // the origin (as PosedFaces::triangle).
    __global__ void pose_shadow_rays_kernel(PoTileChunk chunk,
                                            const ScenePose* poses,
                                            std::uint32_t mesh,
                                            std::uint32_t mesh_count,
                                            std::uint32_t* frames) {
      const std::size_t index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (index >= chunk.entry_count) return;
      const std::size_t row = (chunk.first_entry + index) / chunk.tile_count;
      const ScenePose& pose = poses[row * mesh_count + mesh];
      ShadowRay& ray = reinterpret_cast<ShadowRay*>(chunk.shadow_rays)[index];
      const double origin[3] = {pose.origin_m.x, pose.origin_m.y, pose.origin_m.z};
      double origin_m[3];
      double direction[3];
      for (int j = 0; j < 3; ++j) {
        origin_m[j] = pose.rotation[j][0] * ray.origin_m[0] +
                      pose.rotation[j][1] * ray.origin_m[1] + pose.rotation[j][2] * ray.origin_m[2];
        origin_m[j] += origin[j];
        direction[j] = pose.rotation[j][0] * ray.direction[0] +
                       pose.rotation[j][1] * ray.direction[1] +
                       pose.rotation[j][2] * ray.direction[2];
      }
      for (int j = 0; j < 3; ++j) {
        ray.origin_m[j] = origin_m[j];
        ray.direction[j] = direction[j];
      }
      frames[index] = static_cast<std::uint32_t>(row);
    }

    // One thread per [row, slot].
    __global__ void scene_path_rows_kernel(CarrierArrays arrays,
                                           ScenePathRows rows,
                                           ScenePoint reference_anchor_m) {
      const std::size_t index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (index >= rows.row_count * rows.slot_count) return;
      const std::size_t row = index / rows.slot_count;
      const std::size_t slot = index % rows.slot_count;
      const std::size_t column = rows.first_column + slot;
      const SceneRowExtent& extent = rows.extents[row];

      curf::Vec3 point_m = extent.unused_point_m;
      curf::Vec3 velocity_m_s{0.0, 0.0, 0.0};
      c128 amplitude{0.0, 0.0};
      if (slot < rows.candidate_count) {
        const std::size_t path = row * rows.candidate_count + slot;
        point_m = rows.paths[path].equivalent_m;
        amplitude = rows.paths[path].amplitude;
        velocity_m_s = rows.velocities[path];
      }
      const ScenePoint position_m{extent.origin_m.x + point_m.x,
                                  extent.origin_m.y + point_m.y,
                                  extent.origin_m.z + point_m.z};
      write_carrier(arrays,
                    row * rows.carrier_count + column,
                    position_m,
                    velocity_m_s,
                    reference_anchor_m,
                    amplitude);
      if (row == 0)
        write_mesh_labels(arrays,
                          column,
                          rows.instance_ids[slot],
                          kPoClass,
                          rows.bounce_orders[slot]);
    }
  }  // namespace

  Status pose_shadow_rays(const PoTileChunk& chunk,
                          const ScenePose* poses,
                          std::uint32_t mesh,
                          std::uint32_t mesh_count,
                          std::uint32_t* frames,
                          cudaStream_t stream) noexcept {
    if (chunk.entry_count == 0) return success();
    unsigned blocks = 0;
    const Status status = launch_grid(chunk.entry_count, blocks);
    if (!is_ok(status)) return status;
    pose_shadow_rays_kernel<<<blocks, kMeshThreads, 0, stream>>>(chunk,
                                                                 poses,
                                                                 mesh,
                                                                 mesh_count,
                                                                 frames);
    return launch_status();
  }

  Status write_scene_path_rows(const CarrierArrays& arrays,
                               const ScenePathRows& rows,
                               const ScenePoint& reference_anchor_m,
                               cudaStream_t stream) noexcept {
    const std::size_t entry_count = rows.row_count * rows.slot_count;
    if (entry_count == 0) return success();
    unsigned blocks = 0;
    const Status status = launch_grid(entry_count, blocks);
    if (!is_ok(status)) return status;
    scene_path_rows_kernel<<<blocks, kMeshThreads, 0, stream>>>(arrays, rows, reference_anchor_m);
    return launch_status();
  }

  Status launch_po_tile_requests(const PoTileChunk& chunk, cudaStream_t stream) noexcept {
    if (chunk.entry_count == 0) return success();
    unsigned blocks = 0;
    const Status status = launch_grid(chunk.entry_count, blocks);
    if (!is_ok(status)) return status;
    po_tile_requests_kernel<<<blocks, kMeshThreads, 0, stream>>>(chunk);
    return launch_status();
  }

  Status write_po_tile_rows(const CarrierArrays& arrays,
                            const PoTileChunk& chunk,
                            const ScenePoint& reference_anchor_m,
                            std::int64_t instance_id,
                            cudaStream_t stream) noexcept {
    if (chunk.entry_count == 0) return success();
    unsigned blocks = 0;
    const Status status = launch_grid(chunk.entry_count, blocks);
    if (!is_ok(status)) return status;
    po_tile_rows_kernel<<<blocks, kMeshThreads, 0, stream>>>(arrays,
                                                             chunk,
                                                             reference_anchor_m,
                                                             instance_id);
    return launch_status();
  }

  Status write_diffuse_rows(const CarrierArrays& arrays,
                            const PoTileChunk& chunk,
                            const DiffuseRows& diffuse,
                            const ScenePoint& reference_anchor_m,
                            std::int64_t instance_id,
                            cudaStream_t stream) noexcept {
    if (chunk.entry_count == 0) return success();
    unsigned blocks = 0;
    const Status status = launch_grid(chunk.entry_count, blocks);
    if (!is_ok(status)) return status;
    diffuse_rows_kernel<<<blocks, kMeshThreads, 0, stream>>>(arrays,
                                                             chunk,
                                                             diffuse,
                                                             reference_anchor_m,
                                                             instance_id);
    return launch_status();
  }

  Status write_sbr_path_rows(const CarrierArrays& arrays,
                             const SbrPathRows& rows,
                             const ScenePoint& reference_anchor_m,
                             std::int64_t instance_id,
                             cudaStream_t stream) noexcept {
    const std::size_t entry_count = rows.row_count * rows.slot_count;
    if (entry_count == 0) return success();
    unsigned blocks = 0;
    const Status status = launch_grid(entry_count, blocks);
    if (!is_ok(status)) return status;
    sbr_path_rows_kernel<<<blocks, kMeshThreads, 0, stream>>>(arrays,
                                                              rows,
                                                              reference_anchor_m,
                                                              instance_id);
    return launch_status();
  }

  Status write_equivalent_point_rows(const CarrierArrays& arrays,
                                     const EquivalentPointBatch& batch,
                                     const ScenePoint& reference_anchor_m,
                                     std::int32_t tx_row,
                                     std::size_t carrier_count,
                                     cudaStream_t stream) noexcept {
    if (!batch.size) return success();
    equivalent_point_rows_kernel<<<1, kEquivalentPointBatchSize, 0, stream>>>(arrays,
                                                                              batch,
                                                                              reference_anchor_m,
                                                                              tx_row,
                                                                              carrier_count);
    return launch_status();
  }
}  // namespace curf::complex_scene
