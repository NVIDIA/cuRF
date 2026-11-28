// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief SceneSbrSolver: the scene's device faces and surfaces, discovery at each anchor
 *        over the scene tracer (discovery.cu) merged on the host, and evaluation with every
 *        mesh posed per row (evaluate.cu).
 */
#include "sbr/scene_sbr.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <new>
#include <numeric>
#include <queue>
#include <tuple>
#include <utility>
#include <vector>

#include "po/triangle_po.hpp"
#include "sbr/discovery.hpp"
#include "sbr/evaluate.hpp"
#include "sbr/launch.hpp"
#include "trace/surface_grid.hpp"

namespace curf::complex_scene {
  namespace {

    // A candidate, the launch kinds that found it at any anchor, and the first and last anchor
    // that found it.
    struct FoundSequence {
      FaceSequence sequence;
      std::uint8_t sources;
      std::int32_t first_anchor = 0;
      std::int32_t last_anchor = 0;
    };

    // Every mesh posed by an anchor, in the anchor's working frame, then the anchor's surface
    // patches, as one mesh of global vertex and triangle indices: the geometry discovery
    // launches against (a surface triangle is the mesh triangle count plus its patch's
    // offset). The posing arithmetic is PosedFaces::triangle's.
    TriangleMesh posed_scene(const std::vector<SceneMesh>& meshes,
                             const std::vector<InstancePose>& poses,
                             const std::vector<AnchorSurfacePatch>& surface) {
      TriangleMesh scene;
      for (std::size_t mesh = 0; mesh < meshes.size(); ++mesh) {
        const TriangleMesh& source = *meshes[mesh].mesh;
        const InstancePose& pose = poses[mesh];
        const auto first_vertex = static_cast<std::uint32_t>(scene.vertices_m.size());
        for (const Vec3& local_m : source.vertices_m) {
          Vec3 posed_m{};
          for (int j = 0; j < 3; ++j) {
            const double turned_m = pose.rotation[j][0] * local_m[0] +
                                    pose.rotation[j][1] * local_m[1] +
                                    pose.rotation[j][2] * local_m[2];
            posed_m[j] = turned_m + pose.origin_m[j];
          }
          scene.vertices_m.push_back(posed_m);
        }
        for (const std::array<std::uint32_t, 3>& triangle : source.triangles)
          scene.triangles.push_back(
              {triangle[0] + first_vertex, triangle[1] + first_vertex, triangle[2] + first_vertex});
      }
      for (const AnchorSurfacePatch& patch : surface) {
        const auto first_vertex = static_cast<std::uint32_t>(scene.vertices_m.size());
        for (const Vec3& local_m : patch.vertices_m)
          scene.vertices_m.push_back({local_m[0] + patch.grid.origin_m[0],
                                      local_m[1] + patch.grid.origin_m[1],
                                      local_m[2] + patch.grid.origin_m[2]});
        for (std::uint64_t triangle = 0; triangle < 2ull * patch.grid.nx * patch.grid.ny;
             ++triangle) {
          unsigned long long corners[3];
          grid_triangle_vertices(triangle, patch.grid.nx, corners);
          scene.triangles.push_back({static_cast<std::uint32_t>(corners[0] + first_vertex),
                                     static_cast<std::uint32_t>(corners[1] + first_vertex),
                                     static_cast<std::uint32_t>(corners[2] + first_vertex)});
        }
      }
      return scene;
    }

    // A discovered sequence with its surface faces (discovery ids from mesh_triangles on,
    // patch after patch) turned into global lattice ids.
    FaceSequence lattice_sequence(FaceSequence sequence,
                                  std::int32_t mesh_triangles,
                                  const std::vector<AnchorSurfacePatch>& surface,
                                  const SurfaceLattice& lattice) {
      for (std::int32_t& face : sequence.faces) {
        if (face < mesh_triangles) continue;
        auto local = std::uint64_t(face - mesh_triangles);
        for (const AnchorSurfacePatch& patch : surface) {
          const std::uint64_t patch_triangles = 2ull * patch.grid.nx * patch.grid.ny;
          if (local >= patch_triangles) {
            local -= patch_triangles;
            continue;
          }
          const std::uint64_t cell = local / 2;
          const std::int64_t i = patch.i0 + std::int64_t(cell % patch.grid.nx) - lattice.i0;
          const std::int64_t j = patch.j0 + std::int64_t(cell / patch.grid.nx) - lattice.j0;
          face = lattice.first_face +
                 static_cast<std::int32_t>(2 * (j * std::int64_t(lattice.nx) + i) +
                                           std::int64_t(local % 2));
          break;
        }
      }
      return sequence;
    }

    // A discovery cluster of an anchor: meshes whose grown bounding spheres overlap,
    // directly or through others. extent holds their posed vertices (the grid's extent)
    // and seed_indices their triangles' global index triples (the facet seeds' targets).
    struct LaunchCluster {
      TriangleMesh extent;
      std::vector<std::array<std::uint32_t, 3>> seed_indices;
    };

    // The clusters of the meshes with triangles in the posed scene, in order of their first
    // mesh. Union by the lowest mesh index, so the result follows the mesh order alone.
  }  // namespace

  std::vector<std::size_t> sphere_clusters(const std::vector<Vec3>& centers_m,
                                           const std::vector<double>& radii_m) {
    const std::size_t count = centers_m.size();
    std::vector<std::size_t> root(count);
    for (std::size_t item = 0; item < count; ++item) root[item] = item;
    const auto find_root = [&root](std::size_t item) {
      while (root[item] != item) item = root[item];
      return item;
    };
    for (std::size_t first = 0; first < count; ++first)
      for (std::size_t second = first + 1; second < count; ++second) {
        if (radii_m[first] < 0.0 || radii_m[second] < 0.0) continue;
        if (!(norm(difference(centers_m[first], centers_m[second])) <=
              radii_m[first] + radii_m[second]))
          continue;
        const std::size_t first_root = find_root(first);
        const std::size_t second_root = find_root(second);
        root[std::max(first_root, second_root)] = std::min(first_root, second_root);
      }
    std::vector<std::size_t> cluster(count, count);
    std::vector<std::size_t> cluster_of_root(count, count);
    std::size_t clusters = 0;
    for (std::size_t item = 0; item < count; ++item) {
      if (radii_m[item] < 0.0) continue;
      const std::size_t item_root = find_root(item);
      if (cluster_of_root[item_root] == count) cluster_of_root[item_root] = clusters++;
      cluster[item] = cluster_of_root[item_root];
    }
    return cluster;
  }

  namespace {

    std::vector<LaunchCluster> launch_clusters(const std::vector<SceneMesh>& meshes,
                                               const TriangleMesh& scene) {
      const std::size_t mesh_count = meshes.size();
      std::vector<Vec3> centers_m(mesh_count);
      std::vector<double> radii_m(mesh_count, -1.0);  // negative: no triangles
      std::vector<std::ptrdiff_t> first_vertex(mesh_count + 1, 0);
      std::vector<std::ptrdiff_t> first_face(mesh_count + 1, 0);
      for (std::size_t mesh = 0; mesh < mesh_count; ++mesh) {
        first_vertex[mesh + 1] = first_vertex[mesh] + std::ssize(meshes[mesh].mesh->vertices_m);
        first_face[mesh + 1] = first_face[mesh] + std::ssize(meshes[mesh].mesh->triangles);
        if (meshes[mesh].mesh->triangles.empty()) continue;
        TriangleMesh posed;
        posed.vertices_m.assign(scene.vertices_m.begin() + first_vertex[mesh],
                                scene.vertices_m.begin() + first_vertex[mesh + 1]);
        const MeshBounds bounds = mesh_bounds(posed);
        centers_m[mesh] = bounds.center_m();
        radii_m[mesh] = 0.5 * bounds.diagonal_m() * (1.0 + kClusterMarginFraction);
      }

      const std::vector<std::size_t> cluster_of_mesh = sphere_clusters(centers_m, radii_m);
      std::vector<LaunchCluster> clusters;
      for (std::size_t mesh = 0; mesh < mesh_count; ++mesh) {
        if (radii_m[mesh] < 0.0) continue;
        if (cluster_of_mesh[mesh] >= clusters.size()) clusters.resize(cluster_of_mesh[mesh] + 1);
        LaunchCluster& cluster = clusters[cluster_of_mesh[mesh]];
        cluster.extent.vertices_m.insert(cluster.extent.vertices_m.end(),
                                         scene.vertices_m.begin() + first_vertex[mesh],
                                         scene.vertices_m.begin() + first_vertex[mesh + 1]);
        cluster.seed_indices.insert(cluster.seed_indices.end(),
                                    scene.triangles.begin() + first_face[mesh],
                                    scene.triangles.begin() + first_face[mesh + 1]);
      }
      return clusters;
    }

    // The sorted union of `found` and one anchor's sorted unique candidates, with their
    // launch kinds combined.
    void merge_candidates(const std::vector<FaceSequence>& sequences,
                          const std::vector<std::uint8_t>& sources,
                          std::int32_t anchor,
                          std::vector<FoundSequence>& found) {
      std::vector<FoundSequence> merged;
      merged.reserve(found.size() + sequences.size());
      const sbr_math::SequenceLess less;
      std::size_t old_index = 0;
      std::size_t new_index = 0;
      while (old_index < found.size() || new_index < sequences.size()) {
        if (new_index == sequences.size() ||
            (old_index < found.size() && less(found[old_index].sequence, sequences[new_index]))) {
          merged.push_back(found[old_index++]);
        } else if (old_index == found.size() ||
                   less(sequences[new_index], found[old_index].sequence)) {
          merged.push_back({sequences[new_index], sources[new_index], anchor, anchor});
          ++new_index;
        } else {
          merged.push_back(
              {found[old_index].sequence,
               static_cast<std::uint8_t>(found[old_index].sources | sources[new_index]),
               found[old_index].first_anchor,
               anchor});
          ++old_index;
          ++new_index;
        }
      }
      found = std::move(merged);
    }

    // The launch-kind counts of SbrDiscoveryReport, from the merged sources.
    void count_sources(const std::vector<FoundSequence>& found, SbrDiscoveryReport& report) {
      using sbr_detail::kGridSource;
      using sbr_detail::kReceiverSource;
      using sbr_detail::kSeedSource;
      report.candidates = found.size();
      for (const FoundSequence& candidate : found) {
        const std::uint8_t transmitter = candidate.sources & (kGridSource | kSeedSource);
        if (transmitter == kGridSource) ++report.transmitter_grid_only;
        if (transmitter == kSeedSource) ++report.transmitter_seeds_only;
        if (transmitter == (kGridSource | kSeedSource)) ++report.transmitter_grid_and_seeds;
        if (candidate.sources == kReceiverSource) ++report.receiver_only;
      }
    }

  }  // namespace

  struct SceneSbrSolver::State {
    std::vector<SceneMesh> meshes;
    SceneTracer* tracer = nullptr;
    cudaStream_t stream = nullptr;
    sbr_detail::SbrTraceSession session;
    std::vector<std::uint32_t> face_meshes;  // host copy, for the slot labels
    internal::DeviceBuffer device_face_meshes;
    internal::DeviceBuffer surfaces;            // PoSurface per global triangle
    std::vector<FaceSequence> host_candidates;  // the union over the anchors
    // On the device: the union, or with windows the current window's candidates.
    sbr_detail::DeviceCandidates candidates;
    // Per-row windows: candidate k of the union occupies slot slot_of[k] in windows
    // window_first[k] .. window_last[k]; slot s holds occupants[slot_begin[s] ..
    // slot_begin[s + 1]), by window. Without windows, candidate k is slot k.
    bool windowed = false;
    std::size_t slot_count = 0;
    std::vector<std::uint32_t> slot_of;
    std::vector<std::int32_t> window_first, window_last;
    std::vector<std::size_t> slot_begin;
    std::vector<std::uint32_t> occupants;
    std::int64_t current_window = -1;
    internal::DeviceBuffer window_slots;  // u32 per current window candidate: its slot

    // The mesh of a sequence's last face that is not the surface (every candidate has one).
    [[nodiscard]] std::uint32_t exit_mesh(const FaceSequence& sequence) const {
      for (int face = sbr_math::sequence_order(sequence) - 1; face >= 0; --face) {
        const auto triangle = static_cast<std::size_t>(sequence.faces[face]);
        if (triangle < face_meshes.size()) return face_meshes[triangle];
      }
      return 0;
    }

    // Window w holds the rows from anchor w to the next (the last anchor's window, its rows to
    // the end). A candidate found at anchors first .. last is in windows max(first - 1, 0) ..
    // last. Per label class (bounce order, exit mesh), candidates take slots by interval
    // coloring in window order, so a slot's labels hold for the whole run and two candidates
    // of one window never share a slot. May throw std::bad_alloc.
    Status assign_window_slots(const std::vector<FoundSequence>& found, std::int32_t anchors) {
      const std::size_t count = found.size();
      slot_of.assign(count, 0);
      window_first.resize(count);
      window_last.resize(count);
      std::vector<std::uint64_t> classes(count);
      for (std::size_t k = 0; k < count; ++k) {
        window_first[k] = std::max(found[k].first_anchor - 1, 0);
        window_last[k] = std::min(found[k].last_anchor, anchors - 1);
        classes[k] = (std::uint64_t(sbr_math::sequence_order(found[k].sequence)) << 32) |
                     exit_mesh(found[k].sequence);
      }
      std::vector<std::uint32_t> order(count);
      std::iota(order.begin(), order.end(), std::uint32_t{0});
      std::sort(order.begin(), order.end(), [&](std::uint32_t a, std::uint32_t b) {
        return std::tie(classes[a], window_first[a], a) < std::tie(classes[b], window_first[b], b);
      });
      using Busy = std::pair<std::int32_t, std::uint32_t>;  // (last window, slot)
      std::size_t next_slot = 0;
      for (std::size_t begin = 0; begin < count;) {
        std::size_t end = begin;
        while (end < count && classes[order[end]] == classes[order[begin]]) ++end;
        std::priority_queue<Busy, std::vector<Busy>, std::greater<>> busy;
        std::priority_queue<std::uint32_t, std::vector<std::uint32_t>, std::greater<>> free;
        for (std::size_t index = begin; index < end; ++index) {
          const std::uint32_t k = order[index];
          while (!busy.empty() && busy.top().first < window_first[k]) {
            free.push(busy.top().second);
            busy.pop();
          }
          std::uint32_t slot = 0;
          if (free.empty()) {
            slot = static_cast<std::uint32_t>(next_slot++);
          } else {
            slot = free.top();
            free.pop();
          }
          slot_of[k] = slot;
          busy.emplace(window_last[k], slot);
        }
        begin = end;
      }
      slot_count = next_slot;
      // Each slot's occupants by window.
      occupants.resize(count);
      std::iota(occupants.begin(), occupants.end(), std::uint32_t{0});
      std::sort(occupants.begin(), occupants.end(), [&](std::uint32_t a, std::uint32_t b) {
        return std::tie(slot_of[a], window_first[a]) < std::tie(slot_of[b], window_first[b]);
      });
      slot_begin.assign(slot_count + 1, 0);
      for (const std::uint32_t k : occupants) ++slot_begin[slot_of[k] + 1];
      for (std::size_t slot = 0; slot < slot_count; ++slot)
        slot_begin[slot + 1] += slot_begin[slot];
      return success();
    }

    // Window w's candidates and their slots on the device (slot order).
    Status use_window(std::int64_t window) {
      if (!windowed || window == current_window) return success();
      std::vector<FaceSequence> sequences;
      std::vector<std::uint32_t> slots;
      for (std::size_t slot = 0; slot < slot_count; ++slot) {
        const auto first = occupants.begin() + std::ptrdiff_t(slot_begin[slot]);
        const auto last = occupants.begin() + std::ptrdiff_t(slot_begin[slot + 1]);
        // The last occupant starting at or before the window.
        const auto after =
            std::upper_bound(first, last, window, [&](std::int64_t w, std::uint32_t k) {
              return w < window_first[k];
            });
        if (after == first) continue;
        const std::uint32_t k = *(after - 1);
        if (window_last[k] < window) continue;
        sequences.push_back(host_candidates[k]);
        slots.push_back(static_cast<std::uint32_t>(slot));
      }
      Status status = success();
      if (!sequences.empty())
        status = cuda_status(cudaMemcpyAsync(candidates.sequences.data(),
                                             sequences.data(),
                                             sequences.size() * sizeof(FaceSequence),
                                             cudaMemcpyHostToDevice,
                                             stream));
      if (is_ok(status) && !slots.empty())
        status = cuda_status(cudaMemcpyAsync(window_slots.data(),
                                             slots.data(),
                                             slots.size() * sizeof(std::uint32_t),
                                             cudaMemcpyHostToDevice,
                                             stream));
      if (is_ok(status)) status = cuda_status(cudaStreamSynchronize(stream));
      if (!is_ok(status)) return status;
      candidates.count = sequences.size();
      current_window = window;
      return success();
    }
    std::vector<internal::DeviceBuffer> cluster_seeds;  // discovery: each cluster's seed triangles
    SceneSurface surface{};
    int legs_per_cell = 3;
    double offset_m = 0.0;    // the largest mesh's shadow_ray_offset_m
    double diagonal_m = 0.0;  // the largest mesh's bounding-box diagonal
    sbr_detail::EvaluationScratch scratch;

    ~State() {
      if (stream != nullptr) {
        cudaStreamSynchronize(stream);
        cudaStreamDestroy(stream);
      }
    }
  };

  SceneSbrSolver::SceneSbrSolver() : state_(std::make_unique<State>()) {}

  SceneSbrSolver::~SceneSbrSolver() = default;

  Status SceneSbrSolver::start(const std::vector<SceneMesh>& meshes,
                               bool diffuse,
                               const SceneSurface& surface,
                               SceneTracer& tracer) {
    try {
      state_ = std::make_unique<State>();
      State& state = *state_;
      if (tracer.mesh_count() != meshes.size())
        return failure(StatusCode::invalid_argument,
                       "SBR: the scene tracer must be built from the same meshes");
      std::vector<PoSurface> surfaces;
      for (std::size_t mesh = 0; mesh < meshes.size(); ++mesh) {
        const TriangleMesh& source = *meshes[mesh].mesh;
        Status status = validate_sbr_mesh(source, *meshes[mesh].materials);
        if (is_ok(status) && (tracer.face_offset(mesh) != state.face_meshes.size()))
          status = failure(StatusCode::invalid_argument,
                           "SBR: the scene tracer must be built from the same meshes");
        if (!is_ok(status)) return status;
        if (!source.triangles.empty()) {
          state.offset_m = std::max(state.offset_m, shadow_ray_offset_m(source));
          state.diagonal_m = std::max(state.diagonal_m, mesh_bounds(source).diagonal_m());
        }
        sbr_detail::append_face_surfaces(source, *meshes[mesh].materials, diffuse, surfaces);
        state.face_meshes.insert(state.face_meshes.end(),
                                 source.triangles.size(),
                                 static_cast<std::uint32_t>(mesh));
      }
      if (state.face_meshes.size() != tracer.triangle_count() ||
          state.face_meshes.size() > std::size_t(std::numeric_limits<std::int32_t>::max()))
        return failure(StatusCode::invalid_argument,
                       "SBR: the scene tracer must be built from the same meshes, with fewer "
                       "than 2^31 triangles");
      if (surface.lattice.nx != 0 &&
          (surface.lattice.first_face != std::int32_t(state.face_meshes.size()) ||
           std::uint64_t(surface.lattice.first_face) +
                   2ull * surface.lattice.nx * surface.lattice.ny >
               std::uint64_t(std::numeric_limits<std::int32_t>::max())))
        return failure(StatusCode::invalid_argument,
                       "SBR: the surface's faces need ids after the meshes', below 2^31");
      state.surface = surface;
      state.offset_m = std::max(state.offset_m, surface.patch_offset_m);
      Status status = cuda_status(cudaStreamCreateWithFlags(&state.stream, cudaStreamNonBlocking));
      if (is_ok(status)) status = state.surfaces.reserve(surfaces.size() * sizeof(PoSurface));
      if (is_ok(status))
        status = state.device_face_meshes.reserve(state.face_meshes.size() * sizeof(std::uint32_t));
      if (is_ok(status) && !surfaces.empty())
        status = cuda_status(cudaMemcpyAsync(state.surfaces.data(),
                                             surfaces.data(),
                                             surfaces.size() * sizeof(PoSurface),
                                             cudaMemcpyHostToDevice,
                                             state.stream));
      if (is_ok(status) && !state.face_meshes.empty())
        status = cuda_status(cudaMemcpyAsync(state.device_face_meshes.data(),
                                             state.face_meshes.data(),
                                             state.face_meshes.size() * sizeof(std::uint32_t),
                                             cudaMemcpyHostToDevice,
                                             state.stream));
      // evaluate reads the uploads on the caller's stream.
      if (is_ok(status)) status = cuda_status(cudaStreamSynchronize(state.stream));
      if (!is_ok(status)) return status;
      // Set last: discover and evaluate treat a solver without meshes as not started.
      state.meshes = meshes;
      state.tracer = &tracer;
      return success();
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "SBR: scene allocation failed");
    }
  }

  std::size_t SceneSbrSolver::device_bytes(std::size_t vertex_count,
                                           std::size_t triangle_count,
                                           std::size_t max_candidates) noexcept {
    // The session holds the posed scene and one pass of rays and hits; the clusters' seed
    // triangles hold every triangle once more.
    return triangle_count * (sizeof(PoSurface) + sizeof(std::uint32_t)) +
           max_candidates * (sizeof(FaceSequence) + 1) +
           discovery_geometry_bytes(vertex_count, triangle_count) +
           sbr_detail::SbrTraceSession::kPassRays * (sizeof(Ray) + sizeof(Hit));
  }

  std::size_t SceneSbrSolver::discovery_geometry_bytes(std::size_t vertex_count,
                                                       std::size_t triangle_count) noexcept {
    return vertex_count * sizeof(Vec3) + 2 * triangle_count * sizeof(std::array<std::uint32_t, 3>);
  }

  std::size_t SceneSbrSolver::surface_discovery_host_bytes(std::size_t vertex_count,
                                                           std::size_t triangle_count) noexcept {
    // The patches' vertex copies, their share of the posed scene and the surface's extent; the
    // posed scene's index triples and the seeds.
    return 3 * vertex_count * sizeof(Vec3) +
           2 * triangle_count * sizeof(std::array<std::uint32_t, 3>);
  }

  Status SceneSbrSolver::discover(const std::vector<SceneAnchor>& anchors,
                                  const AnchorSurfaceSource& surface,
                                  const SbrDiscoveryControls& controls,
                                  SbrDiscoveryReport& report,
                                  std::size_t max_candidates,
                                  bool windowed) {
    State& state = *state_;
    report = SbrDiscoveryReport{};
    state.candidates.count = 0;
    state.host_candidates.clear();
    state.windowed = windowed;
    state.slot_count = 0;
    state.slot_of.clear();
    state.window_first.clear();
    state.window_last.clear();
    state.slot_begin.clear();
    state.occupants.clear();
    state.current_window = -1;
    if (state.tracer == nullptr)
      return failure(StatusCode::invalid_argument, "SBR: the solver was not started");
    try {
      std::vector<SbrGeometry> geometries;
      for (const SceneAnchor& anchor : anchors) {
        if (anchor.poses.size() != state.meshes.size())
          return failure(StatusCode::invalid_argument,
                         "SBR: a scene anchor needs one pose per mesh");
        geometries.push_back(anchor.geometry);
      }
      Status status = validate_sbr_discovery(geometries, controls);
      if (!is_ok(status) || state.face_meshes.empty()) return status;

      std::vector<FoundSequence> found;
      std::vector<AnchorSurfacePatch> anchor_surface;
      for (std::size_t anchor_index = 0; anchor_index < anchors.size(); ++anchor_index) {
        const SceneAnchor& anchor = anchors[anchor_index];
        status = surface(anchor_index, anchor_surface);
        if (!is_ok(status)) return status;
        // Every cluster gets its own grid and node budget, so a mesh's grid does not thin
        // with the distance to other meshes; every ray is traced through the whole scene.
        const TriangleMesh scene = posed_scene(state.meshes, anchor.poses, anchor_surface);
        const auto mesh_triangles = std::int32_t(state.face_meshes.size());
        const std::vector<LaunchCluster> clusters = launch_clusters(state.meshes, scene);
        std::vector<FrameSurface> surfaces;
        auto face_base = static_cast<std::uint32_t>(mesh_triangles);
        for (const AnchorSurfacePatch& patch : anchor_surface) {
          surfaces.push_back({0, patch.grid});
          surfaces.back().grid.face_base = face_base;
          face_base += 2 * patch.grid.nx * patch.grid.ny;
        }
        status = state.tracer->set_frames(anchor.poses.data(), 1, surfaces, state.stream);
        if (is_ok(status))
          status = state.session.start(scene, *state.tracer, state.offset_m, state.stream);
        // A ray from any cluster may cross the whole scene on each bounce.
        const double scene_trace_m = 2.0 * mesh_bounds(scene).diagonal_m();
        state.cluster_seeds.resize(clusters.size() + 1);
        std::vector<sbr_detail::LaunchTarget> targets;
        for (std::size_t cluster = 0; cluster < clusters.size() && is_ok(status); ++cluster) {
          status = queue_upload(clusters[cluster].seed_indices,
                                state.cluster_seeds[cluster],
                                state.stream);
          targets.push_back({&clusters[cluster].extent,
                             static_cast<const std::uint32_t*>(state.cluster_seeds[cluster].data()),
                             clusters[cluster].seed_indices.size(),
                             scene_trace_m,
                             true});
        }
        // The surface patches get facet seeds only: a grid over them would spend the budget
        // on surface-only paths.
        TriangleMesh surface_extent;
        std::vector<std::array<std::uint32_t, 3>> surface_seeds;
        if (!anchor_surface.empty() && is_ok(status)) {
          std::size_t mesh_vertices = 0;
          for (const SceneMesh& mesh : state.meshes) mesh_vertices += mesh.mesh->vertices_m.size();
          surface_extent.vertices_m.assign(scene.vertices_m.begin() + std::ptrdiff_t(mesh_vertices),
                                           scene.vertices_m.end());
          surface_seeds.assign(scene.triangles.begin() + mesh_triangles, scene.triangles.end());
          status = queue_upload(surface_seeds, state.cluster_seeds.back(), state.stream);
          targets.push_back({&surface_extent,
                             static_cast<const std::uint32_t*>(state.cluster_seeds.back().data()),
                             surface_seeds.size(),
                             scene_trace_m,
                             false});
        }
        sbr_detail::DeviceCandidates anchor_candidates;
        SbrDiscoveryReport anchor_report;
        if (is_ok(status))
          status = sbr_detail::discover_candidates(state.session,
                                                   targets,
                                                   mesh_triangles,
                                                   {anchor.geometry},
                                                   controls,
                                                   max_candidates,
                                                   state.stream,
                                                   anchor_candidates,
                                                   anchor_report);
        if (!is_ok(status)) return status;

        std::vector<FaceSequence> sequences(anchor_candidates.count);
        std::vector<std::uint8_t> sources(anchor_candidates.count);
        if (!sequences.empty()) {
          status = cuda_status(cudaMemcpy(sequences.data(),
                                          anchor_candidates.sequences.data(),
                                          sequences.size() * sizeof(FaceSequence),
                                          cudaMemcpyDeviceToHost));
          if (is_ok(status))
            status = cuda_status(cudaMemcpy(sources.data(),
                                            anchor_candidates.sources.data(),
                                            sources.size(),
                                            cudaMemcpyDeviceToHost));
          if (!is_ok(status)) return status;
        }
        if (!anchor_surface.empty()) {
          // Lattice ids reorder the sequences; sort them (with their sources) again.
          std::vector<FoundSequence> converted;
          for (std::size_t index = 0; index < sequences.size(); ++index)
            converted.push_back({lattice_sequence(sequences[index],
                                                  mesh_triangles,
                                                  anchor_surface,
                                                  state.surface.lattice),
                                 sources[index]});
          const sbr_math::SequenceLess less;
          std::sort(converted.begin(),
                    converted.end(),
                    [&less](const FoundSequence& a, const FoundSequence& b) {
                      return less(a.sequence, b.sequence);
                    });
          for (std::size_t index = 0; index < converted.size(); ++index) {
            sequences[index] = converted[index].sequence;
            sources[index] = converted[index].sources;
          }
        }
        merge_candidates(sequences, sources, std::int32_t(anchor_index), found);
        report.anchor_seconds.insert(report.anchor_seconds.end(),
                                     anchor_report.anchor_seconds.begin(),
                                     anchor_report.anchor_seconds.end());
        if (!windowed && max_candidates > 0 && found.size() > max_candidates)
          return failure(StatusCode::work_limit, "SBR: the candidate set exceeds max_candidates");
      }
      count_sources(found, report);

      for (const FoundSequence& candidate : found)
        state.host_candidates.push_back(candidate.sequence);
      if (state.host_candidates.empty()) return success();
      // The set is sorted by order, so the last candidate has the largest.
      state.legs_per_cell = sbr_math::sequence_order(state.host_candidates.back()) + 1;
      if (windowed) {
        status = state.assign_window_slots(found, std::int32_t(anchors.size()));
        if (is_ok(status) && max_candidates > 0 && state.slot_count > max_candidates)
          status = failure(StatusCode::work_limit, "SBR: the candidate set exceeds max_candidates");
        if (is_ok(status))
          status = state.candidates.sequences.reserve(state.slot_count * sizeof(FaceSequence));
        if (is_ok(status))
          status = state.window_slots.reserve(state.slot_count * sizeof(std::uint32_t));
        return status;
      }
      state.slot_count = found.size();
      status = state.candidates.sequences.reserve(found.size() * sizeof(FaceSequence));
      if (is_ok(status))
        status = cuda_status(cudaMemcpyAsync(state.candidates.sequences.data(),
                                             state.host_candidates.data(),
                                             found.size() * sizeof(FaceSequence),
                                             cudaMemcpyHostToDevice,
                                             state.stream));
      // evaluate reads the candidates on the caller's stream.
      if (is_ok(status)) status = cuda_status(cudaStreamSynchronize(state.stream));
      if (!is_ok(status)) return status;
      state.candidates.count = found.size();
      return success();
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "SBR: scene discovery allocation failed");
    }
  }

  std::size_t SceneSbrSolver::evaluation_bytes(std::size_t row_capacity,
                                               std::size_t candidate_capacity,
                                               int max_bounces,
                                               const SbrEvaluationControls& controls) noexcept {
    return sbr_detail::evaluation_scratch_bytes(row_capacity * candidate_capacity,
                                                controls.cells_per_pass,
                                                max_bounces + 1,
                                                controls.blockage_levels,
                                                true);
  }

  double SceneSbrSolver::leg_offset_m() const noexcept { return state_->offset_m; }

  std::size_t SceneSbrSolver::candidate_count() const noexcept {
    return state_->host_candidates.size();
  }

  std::size_t SceneSbrSolver::slot_count() const noexcept { return state_->slot_count; }

  Status SceneSbrSolver::slot_representatives(std::vector<FaceSequence>& sequences) const {
    const State& state = *state_;
    if (!state.windowed) return candidates(sequences);
    try {
      sequences.clear();
      for (std::size_t slot = 0; slot < state.slot_count; ++slot)
        sequences.push_back(state.host_candidates[state.occupants[state.slot_begin[slot]]]);
      return success();
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "SBR: candidate copy failed");
    }
  }

  Status SceneSbrSolver::use_window(std::size_t window) {
    try {
      return state_->use_window(static_cast<std::int64_t>(window));
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "SBR: window allocation failed");
    }
  }

  Status SceneSbrSolver::candidates(std::vector<FaceSequence>& sequences) const {
    try {
      sequences = state_->host_candidates;
      return success();
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "SBR: candidate copy failed");
    }
  }

  std::uint32_t SceneSbrSolver::face_mesh(std::int32_t triangle) const noexcept {
    const auto face = static_cast<std::size_t>(triangle);
    return face < state_->face_meshes.size() ? state_->face_meshes[face] : kSurfaceMesh;
  }

  Status SceneSbrSolver::evaluate(const SbrRow* rows,
                                  const ScenePose* poses,
                                  const SceneRowExtent* extents,
                                  const SurfacePatchRow* surface_patches,
                                  std::uint32_t surface_patches_per_row,
                                  int row_count,
                                  const SbrEvaluationControls& controls,
                                  SbrPathCarrier* slots,
                                  curf::Vec3* velocities,
                                  std::size_t slot_stride,
                                  SbrRowSummary* summaries,
                                  std::uint32_t frame_offset,
                                  cudaStream_t stream) {
    State& state = *state_;
    if (state.tracer == nullptr)
      return failure(StatusCode::invalid_argument, "SBR: the solver was not started");
    if (row_count < 0) return failure(StatusCode::invalid_argument, "SBR: row_count must be >= 0");
    if (controls.polarization != Polarization::hh && controls.polarization != Polarization::vv)
      return failure(StatusCode::invalid_argument, "SBR: polarization must be hh or vv");
    if (controls.cells_per_pass == 0)
      return failure(StatusCode::invalid_argument, "SBR: cells_per_pass must be positive");
    if (controls.blockage_levels < 0 || controls.blockage_levels > sbr_math::kMaximumPhaseLevel)
      return failure(StatusCode::invalid_argument, "SBR: blockage_levels must be in [0, 8]");
    if (slot_stride < state.slot_count)
      return failure(StatusCode::invalid_argument, "SBR: slot_stride is below the slot count");
    if (row_count > 0 &&
        std::uint64_t(frame_offset) + std::uint32_t(row_count) > state.tracer->frame_capacity())
      return failure(StatusCode::invalid_argument, "SBR: more rows than the tracer's frames");
    for (int row = 0; row < row_count; ++row) summaries[row] = {0, 0.0, 0.0};
    // With windows the rows' slots are written even when the window is empty.
    if (row_count == 0 || (!state.windowed && state.candidates.count == 0)) return success();

    sbr_detail::EvaluationInputs inputs{};
    inputs.surfaces = static_cast<const PoSurface*>(state.surfaces.data());
    inputs.candidates = static_cast<const FaceSequence*>(state.candidates.sequences.data());
    inputs.candidate_count = state.candidates.count;
    inputs.legs_per_cell = state.legs_per_cell;
    inputs.rows = rows;
    inputs.row_count = row_count;
    inputs.polarization = controls.polarization;
    inputs.tolerances = sbr_detail::sbr_tolerances(state.diagonal_m);
    inputs.leg_offset_m = state.offset_m;
    inputs.cells_per_pass = controls.cells_per_pass;
    inputs.blockage_levels = controls.blockage_levels;
    inputs.slots = slots;
    inputs.slot_stride = slot_stride;
    inputs.summaries = summaries;
    inputs.records = nullptr;
    inputs.velocities = velocities;
    inputs.candidate_slots =
        state.windowed ? static_cast<const std::uint32_t*>(state.window_slots.data()) : nullptr;
    inputs.frame_offset = frame_offset;
    const sbr_detail::PosedRowFrame frame{
        state.tracer->vertices_m(),
        state.tracer->indices(),
        static_cast<const std::uint32_t*>(state.device_face_meshes.data()),
        poses,
        static_cast<std::uint32_t>(state.meshes.size()),
        extents,
        surface_patches,
        surface_patches_per_row,
        state.surface.lattice,
        state.surface.surface,
        state.surface.materials,
        state.surface.cell_materials,
        state.surface.film};
    return sbr_detail::evaluate_candidates(inputs, frame, *state.tracer, state.scratch, stream);
  }

}  // namespace curf::complex_scene
