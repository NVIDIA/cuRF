// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief SBR candidate discovery on the device: launch samples (grid nodes, refined grid
 *        cells, facet seeds), traced face sequences, and their prefixes merged into one
 *        sorted unique set. Only counts return to the host.
 */
#include <thrust/count.h>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/functional.h>
#include <thrust/reduce.h>
#include <thrust/sort.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <curf/core/constants.hpp>
#include <limits>

#include "sbr/discovery.hpp"

namespace curf::complex_scene::sbr_detail {
  namespace {

    using sbr_math::FaceSequence;
    using sbr_math::SequenceEqual;
    using sbr_math::SequenceLess;

    constexpr unsigned kThreadsPerBlock = 256;
    // New launch points per refined cell: four edge midpoints and the center.
    constexpr std::size_t kSamplesPerRefinedCell = 5;

    unsigned block_count(std::size_t count) {
      return static_cast<unsigned>((count + kThreadsPerBlock - 1) / kThreadsPerBlock);
    }

    // Forward and reversed prefixes of one pass of rays.
    std::size_t staged_capacity(int max_bounces) {
      return SbrTraceSession::kPassRays * std::size_t(2 * (max_bounces - 1));
    }

    // A square launch cell of side size_m with its corner face sequences, in the order
    // (u, w), (u + size, w), (u, w + size), (u + size, w + size).
    struct LaunchCell {
      double u_m;
      double w_m;
      double size_m;
      FaceSequence corners[4];
    };

    __device__ bool corners_agree(const FaceSequence (&corners)[4]) {
      const SequenceEqual equal;
      return equal(corners[0], corners[1]) && equal(corners[0], corners[2]) &&
             equal(corners[0], corners[3]);
    }

    // The launch frame's numbers a sample kernel needs, in the SDK vector type.
    struct SampleFrame {
      curf::Vec3 radar_m;
      curf::Vec3 plane_origin_m;
      curf::Vec3 u_axis;
      curf::Vec3 w_axis;
      curf::Vec3 toward_radar;
      double u_start_m;
      double w_start_m;
      double spacing_m;
      std::size_t u_count;
    };

    SampleFrame sample_frame(const LaunchGrid& grid) {
      const auto sdk = [](const Vec3& value) { return curf::Vec3{value[0], value[1], value[2]}; };
      return {sdk(grid.radar_m),
              sdk(grid.plane_origin_m),
              sdk(grid.u_axis),
              sdk(grid.w_axis),
              sdk(grid.toward_radar),
              grid.u_start_m,
              grid.w_start_m,
              grid.spacing_m,
              grid.u_count};
    }

    __global__ void grid_samples_kernel(SampleFrame frame,
                                        std::size_t first_node,
                                        std::size_t count,
                                        LaunchSample* samples) {
      const std::size_t index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (index >= count) return;
      const std::size_t node = first_node + index;
      samples[index] = {frame.u_start_m + frame.spacing_m * double(node % frame.u_count),
                        frame.w_start_m + frame.spacing_m * double(node / frame.u_count)};
    }

    // Facet seeds: sample (triangle, ray) aims at the triangle's centroid (ray 0) or at
    // barycentric point (0.5, 0.25, 0.25) rotated by ray - 1, through the launch plane.
    // A degenerate triangle, or one seen edge-on from the radar, gets no ray (NaN).
    __global__ void seed_samples_kernel(SampleFrame frame,
                                        const double* vertices_m,
                                        const std::uint32_t* indices,
                                        std::size_t first_sample,
                                        std::size_t count,
                                        int rays_per_triangle,
                                        LaunchSample* samples) {
      const std::size_t index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (index >= count) return;
      const std::size_t sample = first_sample + index;
      const std::size_t triangle = sample / std::size_t(rays_per_triangle);
      const int ray = static_cast<int>(sample % std::size_t(rays_per_triangle));
      const std::uint32_t* corners = indices + 3 * triangle;
      curf::Vec3 vertex_m[3];
      for (int corner = 0; corner < 3; ++corner)
        vertex_m[corner] = sbr_math::load(vertices_m + 3 * std::size_t(corners[corner]));
      double weight[3] = {1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0};
      if (ray > 0) {
        for (int corner = 0; corner < 3; ++corner) weight[corner] = 0.25;
        weight[ray - 1] = 0.5;
      }
      const curf::Vec3 target_m =
          sbr_math::add(sbr_math::add(sbr_math::scale(vertex_m[0], weight[0]),
                                      sbr_math::scale(vertex_m[1], weight[1])),
                        sbr_math::scale(vertex_m[2], weight[2]));
      const curf::Vec3 normal = curf::cross(curf::subtract(vertex_m[1], vertex_m[0]),
                                            curf::subtract(vertex_m[2], vertex_m[0]));
      const curf::Vec3 to_target_m = curf::subtract(target_m, frame.radar_m);
      const double facing = curf::dot(normal, to_target_m);
      const double along = curf::dot(to_target_m, frame.toward_radar);
      if (!(facing != 0.0) || !(along < 0.0)) {
        samples[index] = {NAN, NAN};
        return;
      }
      // The point where the line from the radar through the target crosses the plane.
      const double fraction =
          curf::dot(curf::subtract(frame.plane_origin_m, frame.radar_m), frame.toward_radar) /
          along;
      const curf::Vec3 in_plane_m =
          curf::subtract(sbr_math::add(frame.radar_m, sbr_math::scale(to_target_m, fraction)),
                         frame.plane_origin_m);
      samples[index] = {curf::dot(in_plane_m, frame.u_axis), curf::dot(in_plane_m, frame.w_axis)};
    }

    // Every prefix of order 2..max_bounces of each traced sequence that holds a face below
    // owned_face_limit: forward with forward_source when forward_source != 0, and reversed
    // with kReceiverSource when reversed is set. Appends to keys/sources at an atomic counter.
    __global__ void emit_prefixes_kernel(const FaceSequence* sequences,
                                         std::size_t count,
                                         int max_bounces,
                                         std::int32_t owned_face_limit,
                                         std::uint8_t forward_source,
                                         bool reversed,
                                         FaceSequence* keys,
                                         std::uint8_t* sources,
                                         unsigned long long* key_count) {
      const std::size_t index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (index >= count) return;
      const FaceSequence sequence = sequences[index];
      const int order = min(sbr_math::sequence_order(sequence), max_bounces);
      bool owned = false;
      for (int prefix_order = 1; prefix_order <= order; ++prefix_order) {
        owned = owned || sequence.faces[prefix_order - 1] < owned_face_limit;
        if (prefix_order < 2 || !owned) continue;
        if (forward_source != 0) {
          FaceSequence key;
          for (int face = 0; face < kMaxBounces; ++face)
            key.faces[face] = face < prefix_order ? sequence.faces[face] : -1;
          const unsigned long long slot = atomicAdd(key_count, 1ull);
          keys[slot] = key;
          sources[slot] = forward_source;
        }
        if (reversed) {
          FaceSequence key;
          for (int face = 0; face < kMaxBounces; ++face)
            key.faces[face] = face < prefix_order ? sequence.faces[prefix_order - 1 - face] : -1;
          const unsigned long long slot = atomicAdd(key_count, 1ull);
          keys[slot] = key;
          sources[slot] = kReceiverSource;
        }
      }
    }

    // The grid cells between nodes whose four corner rays disagree; counts only when
    // cells is null.
    __global__ void boundary_cells_kernel(SampleFrame frame,
                                          std::size_t w_count,
                                          const FaceSequence* node_sequences,
                                          LaunchCell* cells,
                                          unsigned long long* cell_count) {
      const std::size_t index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      const std::size_t u_cells = frame.u_count - 1;
      if (index >= u_cells * (w_count - 1)) return;
      const std::size_t u_index = index % u_cells;
      const std::size_t w_index = index / u_cells;
      const std::size_t lower = w_index * frame.u_count + u_index;
      const std::size_t upper = lower + frame.u_count;
      LaunchCell cell;
      cell.corners[0] = node_sequences[lower];
      cell.corners[1] = node_sequences[lower + 1];
      cell.corners[2] = node_sequences[upper];
      cell.corners[3] = node_sequences[upper + 1];
      if (corners_agree(cell.corners)) return;
      const unsigned long long slot = atomicAdd(cell_count, 1ull);
      if (cells == nullptr) return;
      cell.u_m = frame.u_start_m + frame.spacing_m * double(u_index);
      cell.w_m = frame.w_start_m + frame.spacing_m * double(w_index);
      cell.size_m = frame.spacing_m;
      cells[slot] = cell;
    }

    __global__ void refinement_samples_kernel(const LaunchCell* cells,
                                              std::size_t count,
                                              LaunchSample* samples) {
      const std::size_t index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (index >= count) return;
      const LaunchCell& cell = cells[index];
      const double half_m = 0.5 * cell.size_m;
      LaunchSample* out = samples + kSamplesPerRefinedCell * index;
      out[0] = {cell.u_m + half_m, cell.w_m};
      out[1] = {cell.u_m, cell.w_m + half_m};
      out[2] = {cell.u_m + half_m, cell.w_m + half_m};
      out[3] = {cell.u_m + cell.size_m, cell.w_m + half_m};
      out[4] = {cell.u_m + half_m, cell.w_m + cell.size_m};
    }

    // The four children of each refined cell whose corners still disagree.
    __global__ void split_cells_kernel(const LaunchCell* cells,
                                       std::size_t count,
                                       const FaceSequence* added,
                                       LaunchCell* children,
                                       unsigned long long* child_count) {
      const std::size_t index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (index >= count) return;
      const LaunchCell& cell = cells[index];
      const FaceSequence* sample = added + kSamplesPerRefinedCell * index;
      // Sequences of the 3 x 3 nodes, indexed [u][w].
      const FaceSequence* nodes[3][3] = {{&cell.corners[0], &sample[1], &cell.corners[2]},
                                         {&sample[0], &sample[2], &sample[4]},
                                         {&cell.corners[1], &sample[3], &cell.corners[3]}};
      const double half_m = 0.5 * cell.size_m;
      for (int u_half = 0; u_half < 2; ++u_half) {
        for (int w_half = 0; w_half < 2; ++w_half) {
          LaunchCell child;
          child.corners[0] = *nodes[u_half][w_half];
          child.corners[1] = *nodes[u_half + 1][w_half];
          child.corners[2] = *nodes[u_half][w_half + 1];
          child.corners[3] = *nodes[u_half + 1][w_half + 1];
          if (corners_agree(child.corners)) continue;
          child.u_m = cell.u_m + half_m * u_half;
          child.w_m = cell.w_m + half_m * w_half;
          child.size_m = half_m;
          children[atomicAdd(child_count, 1ull)] = child;
        }
      }
    }

    // The union of every key seen so far, sorted and unique, with OR-ed source masks;
    // new keys are staged at the end and merged in by merge().
    class CandidateUnion {
     public:
      CandidateUnion(int max_bounces,
                     std::int32_t owned_face_limit,
                     std::size_t max_candidates,
                     cudaStream_t stream)
          : max_bounces_(max_bounces),
            owned_face_limit_(owned_face_limit),
            max_candidates_(max_candidates),
            stream_(stream),
            key_count_(1) {
        const std::size_t capacity = staged_capacity(max_bounces);
        staged_keys_.resize(capacity);
        staged_sources_.resize(capacity);
      }

      // Emits the prefixes of a traced pass and merges them in.
      Status add(const FaceSequence* sequences,
                 std::size_t count,
                 std::uint8_t forward_source,
                 bool reversed) {
        if (count == 0) return success();
        Status status = cuda_status(cudaMemsetAsync(thrust::raw_pointer_cast(key_count_.data()),
                                                    0,
                                                    sizeof(unsigned long long),
                                                    stream_));
        if (!is_ok(status)) return status;
        emit_prefixes_kernel<<<block_count(count), kThreadsPerBlock, 0, stream_>>>(
            sequences,
            count,
            max_bounces_,
            owned_face_limit_,
            forward_source,
            reversed,
            thrust::raw_pointer_cast(staged_keys_.data()),
            thrust::raw_pointer_cast(staged_sources_.data()),
            thrust::raw_pointer_cast(key_count_.data()));
        status = launch_status();
        if (!is_ok(status)) return status;
        unsigned long long staged = 0;
        status = cuda_status(cudaMemcpyAsync(&staged,
                                             thrust::raw_pointer_cast(key_count_.data()),
                                             sizeof(staged),
                                             cudaMemcpyDeviceToHost,
                                             stream_));
        if (is_ok(status)) status = cuda_status(cudaStreamSynchronize(stream_));
        if (!is_ok(status) || staged == 0) return status;
        return merge(static_cast<std::size_t>(staged));
      }

      std::size_t size() const { return keys_.size(); }
      const thrust::device_vector<FaceSequence>& keys() const { return keys_; }
      const thrust::device_vector<std::uint8_t>& sources() const { return sources_; }

     private:
      Status merge(std::size_t staged) {
        try {
          const std::size_t total = keys_.size() + staged;
          thrust::device_vector<FaceSequence> keys(total);
          thrust::device_vector<std::uint8_t> sources(total);
          const auto policy = thrust::cuda::par.on(stream_);
          thrust::copy(policy, keys_.begin(), keys_.end(), keys.begin());
          thrust::copy(policy, sources_.begin(), sources_.end(), sources.begin());
          thrust::copy(policy,
                       staged_keys_.begin(),
                       staged_keys_.begin() + std::ptrdiff_t(staged),
                       keys.begin() + std::ptrdiff_t(keys_.size()));
          thrust::copy(policy,
                       staged_sources_.begin(),
                       staged_sources_.begin() + std::ptrdiff_t(staged),
                       sources.begin() + std::ptrdiff_t(keys_.size()));
          thrust::sort_by_key(policy, keys.begin(), keys.end(), sources.begin(), SequenceLess{});
          keys_.resize(total);
          sources_.resize(total);
          const auto ends = thrust::reduce_by_key(policy,
                                                  keys.begin(),
                                                  keys.end(),
                                                  sources.begin(),
                                                  keys_.begin(),
                                                  sources_.begin(),
                                                  SequenceEqual{},
                                                  thrust::bit_or<std::uint8_t>{});
          const std::size_t unique = std::size_t(ends.first - keys_.begin());
          keys_.resize(unique);
          sources_.resize(unique);
          keys.clear();
          keys.shrink_to_fit();
          sources.clear();
          sources.shrink_to_fit();
          const Status status = cuda_status(cudaStreamSynchronize(stream_));
          if (is_ok(status) && max_candidates_ != 0 && unique > max_candidates_)
            return failure(StatusCode::work_limit,
                           "SBR: discovery found more candidates than max_candidates (the "
                           "mechanism's max_paths_per_row)");
          return status;
        } catch (const std::bad_alloc&) {
          return failure(StatusCode::out_of_memory,
                         "SBR: discovery candidate merge allocation failed");
        } catch (const thrust::system_error&) {
          return failure(StatusCode::internal, "SBR: discovery candidate merge failed");
        }
      }

      int max_bounces_;
      std::int32_t owned_face_limit_;
      std::size_t max_candidates_;
      cudaStream_t stream_;
      thrust::device_vector<FaceSequence> keys_;
      thrust::device_vector<std::uint8_t> sources_;
      thrust::device_vector<FaceSequence> staged_keys_;
      thrust::device_vector<std::uint8_t> staged_sources_;
      thrust::device_vector<unsigned long long> key_count_;
    };

    // One launch end (the transmitter, or the receiver of a separate receiver) at one
    // anchor: its grid with refinement, then its facet seeds.
    class LaunchEnd {
     public:
      LaunchEnd(SbrTraceSession& session,
                const SbrDiscoveryControls& controls,
                cudaStream_t stream,
                CandidateUnion& candidates)
          : session_(session),
            controls_(controls),
            stream_(stream),
            candidates_(candidates),
            samples_(SbrTraceSession::kPassRays),
            sequences_(SbrTraceSession::kPassRays),
            counter_(1) {}

      // forward: propose sequences in launch order (the transmitter); reversed: propose
      // them reversed (the receiver, or the colocated transmitter as receiver).
      // The grid spans target's extent; the facet seeds aim at its seed triangles.
      Status run(const LaunchTarget& target,
                 const Vec3& radar_m,
                 double frequency_hz,
                 bool forward,
                 bool reversed) {
        const double minimum_spacing_m = 0.1 * curf::kSpeedOfLight / frequency_hz;
        LaunchGrid grid;
        Status status =
            make_launch_grid(*target.extent,
                             radar_m,
                             minimum_spacing_m,
                             controls_.launch_nodes > 0 ? controls_.launch_nodes : kMinLaunchNodes,
                             grid);
        if (!is_ok(status)) return status;
        grid.trace_distance_m = std::max(grid.trace_distance_m, target.minimum_trace_distance_m);
        if (controls_.launch_nodes > 0 && target.grid) status = trace_grid(grid, forward, reversed);
        if (is_ok(status) && controls_.facet_seed_rays > 0)
          status = trace_seeds(target, grid, forward, reversed);
        return status;
      }

     private:
      Status trace_grid(const LaunchGrid& grid, bool forward, bool reversed) {
        const std::size_t node_count = grid.u_count * grid.w_count;
        const SampleFrame frame = sample_frame(grid);
        const bool refine = controls_.refinement_levels > 0 && grid.u_count > 1 && grid.w_count > 1;
        try {
          if (refine) node_sequences_.resize(node_count);
        } catch (const std::bad_alloc&) {
          return failure(StatusCode::out_of_memory, "SBR: discovery grid allocation failed");
        }
        for (std::size_t first = 0; first < node_count; first += SbrTraceSession::kPassRays) {
          const std::size_t count = std::min(SbrTraceSession::kPassRays, node_count - first);
          grid_samples_kernel<<<block_count(count), kThreadsPerBlock, 0, stream_>>>(frame,
                                                                                    first,
                                                                                    count,
                                                                                    samples());
          Status status = launch_status();
          FaceSequence* traced =
              refine ? thrust::raw_pointer_cast(node_sequences_.data()) + first : sequences();
          if (is_ok(status))
            status = session_.trace(grid, samples(), count, controls_.max_bounces, traced, stream_);
          if (is_ok(status))
            status = candidates_.add(traced, count, forward ? kGridSource : 0, reversed);
          if (!is_ok(status)) return status;
        }
        return refine ? refine_grid(grid, forward, reversed) : success();
      }

      Status refine_grid(const LaunchGrid& grid, bool forward, bool reversed) {
        const SampleFrame frame = sample_frame(grid);
        const std::size_t cell_total = (grid.u_count - 1) * (grid.w_count - 1);
        const FaceSequence* nodes = thrust::raw_pointer_cast(node_sequences_.data());
        // Count, then collect, the grid cells whose corners disagree.
        std::size_t cell_count = 0;
        Status status = boundary_cells(frame, grid.w_count, nodes, cell_total, nullptr, cell_count);
        thrust::device_vector<LaunchCell> cells;
        try {
          cells.resize(cell_count);
        } catch (const std::bad_alloc&) {
          return failure(StatusCode::out_of_memory, "SBR: discovery refinement allocation failed");
        }
        if (is_ok(status) && cell_count > 0)
          status = boundary_cells(frame,
                                  grid.w_count,
                                  nodes,
                                  cell_total,
                                  thrust::raw_pointer_cast(cells.data()),
                                  cell_count);
        node_sequences_ = {};
        std::size_t refinement_rays = 0;
        const std::size_t cells_per_pass = SbrTraceSession::kPassRays / kSamplesPerRefinedCell;
        for (int level = 1; is_ok(status) && level <= controls_.refinement_levels && cell_count > 0;
             ++level) {
          refinement_rays += kSamplesPerRefinedCell * cell_count;
          if (refinement_rays > kMaximumRefinementRays)
            return failure(StatusCode::work_limit,
                           "SBR: adaptive launch refinement exceeds 2^26 rays; lower "
                           "refinement_levels or launch_nodes");
          const bool keep_splitting = level < controls_.refinement_levels;
          thrust::device_vector<LaunchCell> children;
          try {
            if (keep_splitting) children.resize(4 * cell_count);
          } catch (const std::bad_alloc&) {
            return failure(StatusCode::out_of_memory,
                           "SBR: discovery refinement allocation failed");
          }
          status = cuda_status(cudaMemsetAsync(counter(), 0, sizeof(unsigned long long), stream_));
          for (std::size_t first = 0; is_ok(status) && first < cell_count;
               first += cells_per_pass) {
            const std::size_t count = std::min(cells_per_pass, cell_count - first);
            const LaunchCell* pass = thrust::raw_pointer_cast(cells.data()) + first;
            refinement_samples_kernel<<<block_count(count), kThreadsPerBlock, 0, stream_>>>(
                pass,
                count,
                samples());
            status = launch_status();
            const std::size_t ray_count = kSamplesPerRefinedCell * count;
            if (is_ok(status))
              status = session_.trace(grid,
                                      samples(),
                                      ray_count,
                                      controls_.max_bounces,
                                      sequences(),
                                      stream_);
            if (is_ok(status))
              status = candidates_.add(sequences(), ray_count, forward ? kGridSource : 0, reversed);
            if (is_ok(status) && keep_splitting) {
              split_cells_kernel<<<block_count(count), kThreadsPerBlock, 0, stream_>>>(
                  pass,
                  count,
                  sequences(),
                  thrust::raw_pointer_cast(children.data()),
                  counter());
              status = launch_status();
            }
          }
          if (!is_ok(status) || !keep_splitting) break;
          unsigned long long next = 0;
          status = read_counter(next);
          cell_count = static_cast<std::size_t>(next);
          children.resize(cell_count);
          cells.swap(children);
        }
        return status;
      }

      Status boundary_cells(const SampleFrame& frame,
                            std::size_t w_count,
                            const FaceSequence* nodes,
                            std::size_t cell_total,
                            LaunchCell* cells,
                            std::size_t& cell_count) {
        Status status =
            cuda_status(cudaMemsetAsync(counter(), 0, sizeof(unsigned long long), stream_));
        if (!is_ok(status)) return status;
        boundary_cells_kernel<<<block_count(cell_total), kThreadsPerBlock, 0, stream_>>>(frame,
                                                                                         w_count,
                                                                                         nodes,
                                                                                         cells,
                                                                                         counter());
        status = launch_status();
        unsigned long long count = 0;
        if (is_ok(status)) status = read_counter(count);
        cell_count = static_cast<std::size_t>(count);
        return status;
      }

      Status trace_seeds(const LaunchTarget& target,
                         const LaunchGrid& grid,
                         bool forward,
                         bool reversed) {
        const SampleFrame frame = sample_frame(grid);
        const std::size_t sample_count =
            target.seed_triangle_count * std::size_t(controls_.facet_seed_rays);
        for (std::size_t first = 0; first < sample_count; first += SbrTraceSession::kPassRays) {
          const std::size_t count = std::min(SbrTraceSession::kPassRays, sample_count - first);
          seed_samples_kernel<<<block_count(count), kThreadsPerBlock, 0, stream_>>>(
              frame,
              session_.vertices_m(),
              target.seed_indices,
              first,
              count,
              controls_.facet_seed_rays,
              samples());
          Status status = launch_status();
          if (is_ok(status))
            status =
                session_.trace(grid, samples(), count, controls_.max_bounces, sequences(), stream_);
          if (is_ok(status))
            status = candidates_.add(sequences(), count, forward ? kSeedSource : 0, reversed);
          if (!is_ok(status)) return status;
        }
        return success();
      }

      Status read_counter(unsigned long long& value) {
        Status status = cuda_status(
            cudaMemcpyAsync(&value, counter(), sizeof(value), cudaMemcpyDeviceToHost, stream_));
        return is_ok(status) ? cuda_status(cudaStreamSynchronize(stream_)) : status;
      }

      LaunchSample* samples() { return thrust::raw_pointer_cast(samples_.data()); }
      FaceSequence* sequences() { return thrust::raw_pointer_cast(sequences_.data()); }
      unsigned long long* counter() { return thrust::raw_pointer_cast(counter_.data()); }

      SbrTraceSession& session_;
      const SbrDiscoveryControls& controls_;
      cudaStream_t stream_;
      CandidateUnion& candidates_;
      thrust::device_vector<LaunchSample> samples_;
      thrust::device_vector<FaceSequence> sequences_;
      thrust::device_vector<FaceSequence> node_sequences_;
      thrust::device_vector<unsigned long long> counter_;
    };

    struct SourceIs {
      std::uint8_t mask;
      std::uint8_t value;
      __device__ bool operator()(std::uint8_t source) const { return (source & mask) == value; }
    };

  }  // namespace

  std::size_t discovery_transient_bytes(const SbrDiscoveryControls& controls,
                                        std::size_t max_candidates) noexcept {
    const std::size_t key_bytes = sizeof(FaceSequence) + 1;
    const std::size_t staged = staged_capacity(controls.max_bounces);
    // The union (at most max_candidates before the check), and during a merge the
    // concatenation, the sort's scratch and the resized union, each of union + staged.
    std::size_t bytes = SbrTraceSession::kPassRays * (sizeof(LaunchSample) + sizeof(FaceSequence)) +
                        staged * key_bytes + max_candidates * key_bytes +
                        3 * (max_candidates + staged) * key_bytes + (std::size_t{1} << 20);
    if (controls.refinement_levels > 0) {
      // The grid's node sequences, and at most kMaximumRefinementRays / 5 cells with their
      // children (four per cell) at once.
      const std::size_t cells =
          std::min(controls.launch_nodes, kMaximumRefinementRays / kSamplesPerRefinedCell);
      bytes += controls.launch_nodes * sizeof(FaceSequence) + 5 * cells * sizeof(LaunchCell);
    }
    return bytes;
  }

  Status discover_candidates(const TriangleMesh& mesh,
                             SbrTraceSession& session,
                             const std::vector<SbrGeometry>& anchors,
                             const SbrDiscoveryControls& controls,
                             std::size_t max_candidates,
                             cudaStream_t stream,
                             DeviceCandidates& candidates,
                             SbrDiscoveryReport& report) {
    const LaunchTarget whole_mesh{&mesh, session.indices(), mesh.triangles.size(), 0.0, true};
    return discover_candidates(session,
                               {whole_mesh},
                               std::numeric_limits<std::int32_t>::max(),
                               anchors,
                               controls,
                               max_candidates,
                               stream,
                               candidates,
                               report);
  }

  Status discover_candidates(SbrTraceSession& session,
                             const std::vector<LaunchTarget>& targets,
                             std::int32_t owned_face_limit,
                             const std::vector<SbrGeometry>& anchors,
                             const SbrDiscoveryControls& controls,
                             std::size_t max_candidates,
                             cudaStream_t stream,
                             DeviceCandidates& candidates,
                             SbrDiscoveryReport& report) {
    report = SbrDiscoveryReport{};
    candidates.count = 0;
    try {
      CandidateUnion found(controls.max_bounces, owned_face_limit, max_candidates, stream);
      LaunchEnd launch(session, controls, stream, found);
      for (const SbrGeometry& anchor : anchors) {
        const auto start = std::chrono::steady_clock::now();
        // A colocated receiver sees what the transmitter sees, so its launches are the
        // transmitter's own, reversed.
        const bool colocated = anchor.tx_m == anchor.rx_m;
        Status status = success();
        for (std::size_t index = 0; index < targets.size() && is_ok(status); ++index) {
          const LaunchTarget& target = targets[index];
          status = launch.run(target,
                              anchor.tx_m,
                              anchor.frequency_hz,
                              true,
                              controls.from_receiver && colocated);
          if (is_ok(status) && controls.from_receiver && !colocated)
            status = launch.run(target, anchor.rx_m, anchor.frequency_hz, false, true);
        }
        if (!is_ok(status)) return status;
        report.anchor_seconds.push_back(
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
      }

      const std::size_t count = found.size();
      Status status = candidates.sequences.reserve(count * sizeof(FaceSequence));
      if (is_ok(status)) status = candidates.sources.reserve(count);
      if (!is_ok(status)) return status;
      if (count > 0) {
        status = cuda_status(cudaMemcpyAsync(candidates.sequences.data(),
                                             thrust::raw_pointer_cast(found.keys().data()),
                                             count * sizeof(FaceSequence),
                                             cudaMemcpyDeviceToDevice,
                                             stream));
        if (is_ok(status))
          status = cuda_status(cudaMemcpyAsync(candidates.sources.data(),
                                               thrust::raw_pointer_cast(found.sources().data()),
                                               count,
                                               cudaMemcpyDeviceToDevice,
                                               stream));
        if (!is_ok(status)) return status;
      }
      const auto policy = thrust::cuda::par.on(stream);
      const auto& sources = found.sources();
      report.candidates = count;
      report.transmitter_grid_only =
          thrust::count_if(policy, sources.begin(), sources.end(), SourceIs{3, kGridSource});
      report.transmitter_seeds_only =
          thrust::count_if(policy, sources.begin(), sources.end(), SourceIs{3, kSeedSource});
      report.transmitter_grid_and_seeds = thrust::count_if(policy,
                                                           sources.begin(),
                                                           sources.end(),
                                                           SourceIs{3, kGridSource | kSeedSource});
      report.receiver_only =
          thrust::count_if(policy, sources.begin(), sources.end(), SourceIs{7, kReceiverSource});
      status = cuda_status(cudaStreamSynchronize(stream));
      if (!is_ok(status)) return status;
      candidates.count = count;
      return success();
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "SBR: discovery allocation failed");
    } catch (const thrust::system_error&) {
      return failure(StatusCode::internal, "SBR: discovery device call failed");
    }
  }

}  // namespace curf::complex_scene::sbr_detail
