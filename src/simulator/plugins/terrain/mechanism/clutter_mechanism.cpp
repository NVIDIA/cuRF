// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief curf.terrain.clutter on the host: binding and the auto rules, capacity, the
 * prepare-time setup on a private stream, each block's checks and the per-tile reservations
 * (clutter_kernels.hpp), and the registration. Host work per block is O(rows + tiles).
 */
#include "mechanism/clutter_mechanism.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <curf/contracts/validation.hpp>
#include <curf/core/diagnostics.hpp>
#include <curf/core/rng.hpp>
#include <curf/simulator/config/params.hpp>
#include <curf/simulator/runtime/factory.hpp>
#include <curf/simulator/runtime/stage_io.hpp>
#include <curf_internal/device_scope.hpp>
#include <iterator>
#include <limits>
#include <string_view>
#include <vector>

#include "mechanism/clutter_registration.hpp"

namespace curf::terrain {
  namespace {
    // IScatteringMechanism 1.1, no truth. The row scratch is reused by the next block.
    constexpr ModelInfo kClutterInfo{"curf.terrain.clutter",
                                     "IScatteringMechanism",
                                     1,
                                     1,
                                     0,
                                     ReusePolicy::block_retired};

    // meshes: complex-scene meshes, read as IRigidMesh.
    constexpr ModelSlotInfo kClutterSlots[] = {
        {"terrain", "IEnvironmentModel", 1, 0, 0},
        {"timeline", "ITimeline", 1, 0, 0},
        {"waveform", "IWaveform", 1, 0, 0},
        {"platform", "IKinematics", 1, 0, 0, true, false},
        {"objects", "IKinematics", 1, 0, 0, true, true},
        {"meshes", complex_scene::kRigidMeshInterface, 1, 0, 0, true, true}};

    constexpr std::uint32_t kMechanismId = 4;
    // Grid alignment and whole-number tests, relative.
    constexpr double kAlignment = 1e-9;
    // The opaque test's epsilon, the bound on the self-shadow guard.
    constexpr double kSelfShadow_m = 0.01;
    // Planned windows per transmit_history query, and the largest slice tried.
    constexpr std::int32_t kHistoryWindows = 4096;
    constexpr std::int32_t kHistoryRowsLimit = std::int32_t{1} << 20;
    constexpr std::int64_t kInt32Max = std::numeric_limits<std::int32_t>::max();

    constexpr std::uint64_t kSpeckleNamespace = 0xa61cf79fa0d64f7aULL;
    constexpr std::uint64_t kDitherNamespace = 0x8032a180afd21de7ULL;
    constexpr std::uint64_t kMotionNamespace = 0x896a208e81e7f269ULL;

    // `value` as a whole number to kAlignment relative.
    bool whole(double value, std::int64_t& out) noexcept {
      const double rounded = std::nearbyint(value);
      if (!std::isfinite(value) ||
          std::fabs(value - rounded) > kAlignment * std::max(1.0, std::fabs(value)))
        return false;
      out = static_cast<std::int64_t>(rounded);
      return true;
    }

    // The coarsest divisor of the layer spacing within the limit: Delta = L / ceil(L / limit).
    double spacing_for(double layer_spacing_m, double limit_m) noexcept {
      const double divisions = std::max(1.0, std::ceil(layer_spacing_m / limit_m * (1.0 - 1e-12)));
      return layer_spacing_m / divisions;
    }

    // The largest divisor of 1 s in whole ns (2^a 5^b, a, b <= 9) not above the bound;
    // 0 below 1 ns.
    std::int64_t interval_within(double bound_s) noexcept {
      std::int64_t best = 0;
      std::int64_t two = 1;
      for (int a = 0; a <= 9; ++a, two *= 2) {
        std::int64_t value = two;
        for (int b = 0; b <= 9; ++b, value *= 5)
          if (static_cast<double>(value) <= bound_s * 1e9 * (1.0 + 1e-12))
            best = std::max(best, value);
      }
      return best;
    }

    TensorView host_view(void* data, DType dtype, std::int64_t rows, std::int64_t columns = 0) {
      TensorView view{};
      view.data = data;
      view.dtype = dtype;
      view.device = Device::host;
      view.device_id = -1;
      view.rank = columns > 0 ? 2 : 1;
      view.shape[0] = rows;
      if (columns > 0) view.shape[1] = columns;
      return view;
    }

    // Host storage of a TransmitSlice without poses.
    struct HistorySlice {
      std::vector<std::int64_t> ids;
      std::vector<double> times_s;
      std::vector<double> carriers_hz;
      std::vector<float> powers_w;
      std::vector<std::uint32_t> words[6];
      std::vector<std::uint8_t> kinds;

      TransmitSlice view(std::int32_t capacity) {
        ids.resize(capacity);
        times_s.resize(capacity);
        carriers_hz.resize(capacity);
        powers_w.resize(capacity);
        kinds.resize(capacity);
        for (std::vector<std::uint32_t>& column : words) column.resize(capacity);
        TransmitSlice slice{};
        slice.count = capacity;
        slice.transmission_id = host_view(ids.data(), DType::i64, capacity);
        slice.TxTime = host_view(times_s.data(), DType::f64, capacity);
        slice.carrier_hz = host_view(carriers_hz.data(), DType::f64, capacity);
        slice.peak_power_w = host_view(powers_w.data(), DType::f32, capacity);
        slice.kind = host_view(kinds.data(), DType::u8, capacity);
        slice.transmitter_id = host_view(words[0].data(), DType::u32, capacity);
        slice.tx_config_id = host_view(words[1].data(), DType::u32, capacity);
        slice.waveform_id = host_view(words[2].data(), DType::u32, capacity);
        slice.beam_cmd_id = host_view(words[3].data(), DType::u32, capacity);
        slice.tx_pattern_id = host_view(words[4].data(), DType::u32, capacity);
        slice.tx_phase_ref_id = host_view(words[5].data(), DType::u32, capacity);
        return slice;
      }
    };

    RngKey clutter_key(std::uint64_t seed, std::uint64_t namespace_id, int component) noexcept {
      return rng::make_key(seed, namespace_id, static_cast<std::uint64_t>(component));
    }

    template <class T>
    Status allocate_device(T*& pointer, std::size_t count) noexcept {
      void* storage = nullptr;
      const Status status = cuda_status(cudaMalloc(&storage, sizeof(T) * count));
      if (is_ok(status)) pointer = static_cast<T*>(storage);
      return status;
    }

    template <class T>
    void free_device(T*& pointer) noexcept {
      if (pointer != nullptr) cudaFree(pointer);
      pointer = nullptr;
    }
  }  // namespace

  TerrainClutterMechanism::TerrainClutterMechanism(const Params& params)
      : settings_(read_clutter_settings(params)) {}

  TerrainClutterMechanism::~TerrainClutterMechanism() { release(); }

  void TerrainClutterMechanism::release() noexcept {
    free_device(lists_.ground_patches);
    free_device(lists_.canopy_patches);
    free_device(lists_.trunk_instances);
    lists_ = {};
    free_device(shapes_);
    free_device(object_top_m_);
    free_device(meshed_);
    free_device(rows_);
    free_device(knot_state_);
    free_device(row_knots_);
    free_device(knot_entries_);
    object_count_ = 0;
    if (meshes_) meshes_->release();
  }

  Status TerrainClutterMechanism::refusal(const char* format, ...) noexcept {
    va_list arguments;
    va_start(arguments, format);
    // va_start above initializes the list; the analyzer does not model it here.
    // NOLINTNEXTLINE(clang-analyzer-valist.Uninitialized)
    std::vsnprintf(message_, sizeof(message_), format, arguments);
    va_end(arguments);
    return failure(StatusCode::invalid_argument, message_);
  }

  ModelInfo TerrainClutterMechanism::info() const noexcept { return kClutterInfo; }

  Status TerrainClutterMechanism::bind(const ModelBindings& bindings) noexcept {
    if (bound_ || prepared_)
      return invalid("terrain clutter binding must happen once, before prepare");
    const Status status = guarded_setup([&] { return bind_models(bindings); });
    bound_ = is_ok(status);
    return status;
  }

  Status TerrainClutterMechanism::bind_models(const ModelBindings& bindings) {
    // The slots; the surface's grid is known from its construction.
    layers_ = terrain_layers_of(bindings.at(kClutterTerrainSlot));
    if (layers_ == nullptr)
      return invalid("terrain clutter needs curf.terrain.surface in its terrain slot");
    grid_ = layers_->layer_grid();
    timeline_ = dynamic_cast<const ITimeline*>(bindings.at(kClutterTimelineSlot));
    waveform_ = dynamic_cast<const IWaveform*>(bindings.at(kClutterWaveformSlot));
    if (timeline_ == nullptr || waveform_ == nullptr)
      return invalid("terrain clutter needs a timeline and a waveform");
    platform_ = nullptr;
    if (const IModel* platform = bindings.at(kClutterPlatformSlot)) {
      platform_ = dynamic_cast<const IKinematics*>(platform);
      if (platform_ == nullptr) return invalid("terrain clutter platform must be an IKinematics");
    }
    objects_.clear();
    for (std::size_t i = 0; i < bindings.size(kClutterObjectsSlot); ++i) {
      const ITerrainObject* object = terrain_object_of(bindings.at(kClutterObjectsSlot, i));
      if (object == nullptr || object->object_terrain() != layers_)
        return invalid(
            "terrain clutter objects must be curf.terrain.placement models on the clutter's "
            "terrain surface");
      objects_.push_back(object);
    }
    // The meshes, each placed by one of the objects.
    meshes_.reset();
    if (bindings.size(kClutterMeshesSlot) > 0) {
      meshes_ = std::make_unique<MeshShadows>();
      Status bound = meshes_->bind(bindings, kClutterMeshesSlot, layers_, objects_);
      if (!is_ok(bound)) {
        meshes_.reset();
        return bound;
      }
    }

    // The band of the timeline carrier, and the Billingsley motion there.
    Status status = timeline_->describe(timing_);
    if (!is_ok(status)) return status;
    status = band_of(timing_.carrier_hz, band_);
    if (!is_ok(status)) return status;
    status =
        land_clutter::billingsley_internal_motion(settings_.wind_mps, timing_.carrier_hz, motion_);
    if (!is_ok(status)) return status;

    // The receive-window delays from the waveform support (the land-clutter window).
    const std::int32_t forms = waveform_->count();
    if (forms < 1) return invalid("terrain clutter waveform exposes no waveform ID");
    double origin_s = std::numeric_limits<double>::infinity();
    double support_end_s = -origin_s;
    bandwidth_hz_ = 0.0;
    for (std::int32_t id = 0; id < forms; ++id) {
      WaveformForm form{};
      status = waveform_->form(static_cast<std::uint32_t>(id), form);
      if (!is_ok(status)) return status;
      if (!std::isfinite(form.sample_origin_s) || !std::isfinite(form.support_end_s))
        return invalid("terrain clutter waveform support is not finite");
      origin_s = std::min(origin_s, form.sample_origin_s);
      support_end_s = std::max(support_end_s, form.support_end_s);
      if (std::isfinite(form.bandwidth_hz))
        bandwidth_hz_ = std::max(bandwidth_hz_, form.bandwidth_hz);
    }
    span_ = {};
    if (timing_.domain != Domain::fd_stepped) {
      if (!(timing_.axis_step > 0.0) || timing_.sample_count < 1 || !(timing_.lookback_s >= 0.0) ||
          !std::isfinite(timing_.axis0))
        return invalid("terrain clutter timeline description is invalid");
      const double gate_end_s =
          timing_.axis0 + static_cast<double>(timing_.sample_count - 1) * timing_.axis_step;
      span_.enabled = 1;
      span_.lower_s = timing_.axis0 - support_end_s;
      span_.upper_s = timing_.lookback_s + gate_end_s - origin_s;
      // Half the culling margin M = 2 step + 4 m / c.
      span_.slack_s = timing_.axis_step + 2.0 / kSpeedOfLight;
    }

    // The region on the layer grid, inside the closed terrain rectangle.
    const double layer_m = grid_.spacing_m;
    std::int64_t first_x = 0;
    std::int64_t first_y = 0;
    std::int64_t cells_x = 0;
    std::int64_t cells_y = 0;
    if (!whole((settings_.origin_m[0] - grid_.origin_m[0]) / layer_m, first_x) ||
        !whole((settings_.origin_m[1] - grid_.origin_m[1]) / layer_m, first_y) ||
        !whole(settings_.extent_m[0] / layer_m, cells_x) ||
        !whole(settings_.extent_m[1] / layer_m, cells_y) || cells_x < 1 || cells_y < 1)
      return refusal(
          "terrain clutter region must lie on the layer grid: its offset from the "
          "terrain origin and its extent whole numbers of %.9g m cells",
          layer_m);
    if (first_x < 0 || first_y < 0 || first_x + cells_x > grid_.nx || first_y + cells_y > grid_.ny)
      return invalid("terrain clutter region must lie inside the terrain rectangle");

    // The auto rules need the platform's poses at the planned transmissions.
    const bool posed = platform_ != nullptr && timing_.bounded && timing_.planned_windows > 0;
    if (settings_.visibility_interval_ns < 0 && !posed)
      return invalid(
          "terrain clutter visibility_interval_ns auto needs the platform slot and a bounded "
          "timeline; give visibility_interval_ns");
    status = bind_spacing();
    if (!is_ok(status)) return status;

    // An upper bound on the carriers of any block, in tiles of max_tile_carriers.
    const double patch_estimate = static_cast<double>(lattice_.nx) * lattice_.ny;
    const std::int64_t patches = static_cast<std::int64_t>(lattice_.nx) * lattice_.ny;
    max_trunks_ = settings_.max_trunks >= 0
                      ? settings_.max_trunks
                      : static_cast<std::int64_t>(
                            std::ceil(settings_.extent_m[0] * settings_.extent_m[1] / 4.0));
    const double upper_estimate =
        (settings_.ground ? patch_estimate : 0.0) +
        (settings_.canopy ? patch_estimate * settings_.canopy_layers : 0.0) +
        (settings_.trunk ? static_cast<double>(max_trunks_) : 0.0);
    if (upper_estimate > static_cast<double>(kInt32Max))
      return invalid(
          "terrain clutter region holds more carriers than one int32 header; coarsen "
          "patch_spacing_m or shrink the region");
    const std::int64_t upper =
        std::max<std::int64_t>(1,
                               (settings_.ground ? patches : 0) +
                                   (settings_.canopy ? patches * settings_.canopy_layers : 0) +
                                   (settings_.trunk ? max_trunks_ : 0));
    const std::int64_t tile = std::min(settings_.max_tile_carriers, upper);
    const std::int64_t tiles = (upper + tile - 1) / tile;
    if (tile * tiles > kInt32Max)
      return invalid(
          "terrain clutter tiles exceed one int32 carrier capacity; raise "
          "max_tile_carriers");
    capacity_ = MechanismCapacity{};
    capacity_.carriers = tile;
    capacity_.sub_batches = static_cast<std::int32_t>(tiles);
    capacity_.amp_forms = 1u << static_cast<std::uint32_t>(AmpForm::diagonal);
    return success();
  }

  // An explicit spacing must divide the layer spacing. Auto is sized here from the range
  // limit c / 2 B_r alone; prepare checks the aperture limit.
  Status TerrainClutterMechanism::bind_spacing() {
    const double layer_m = grid_.spacing_m;
    double spacing_m = 0.0;
    if (settings_.patch_spacing_m > 0.0) {
      std::int64_t divisions = 0;
      if (!whole(layer_m / settings_.patch_spacing_m, divisions) || divisions < 1)
        return refusal(
            "terrain clutter patch_spacing_m %.9g m must be the layer spacing %.9g m "
            "divided by a whole number",
            settings_.patch_spacing_m,
            layer_m);
      spacing_m = layer_m / static_cast<double>(divisions);
    } else {
      if (platform_ == nullptr || !timing_.bounded || timing_.planned_windows < 1)
        return invalid(
            "terrain clutter patch_spacing_m auto needs the platform slot and a bounded "
            "timeline; give patch_spacing_m");
      if (!(bandwidth_hz_ > 0.0))
        return invalid("terrain clutter patch_spacing_m auto needs a waveform bandwidth above 0");
      spacing_m = spacing_for(layer_m, kSpeedOfLight / (2.0 * bandwidth_hz_));
    }

    std::int64_t nx = 0;
    std::int64_t ny = 0;
    if (!whole(settings_.extent_m[0] / spacing_m, nx) ||
        !whole(settings_.extent_m[1] / spacing_m, ny) || nx > kInt32Max || ny > kInt32Max)
      return invalid("terrain clutter region extent must be a whole number of patches");
    lattice_ = {{settings_.origin_m[0], settings_.origin_m[1]},
                spacing_m,
                static_cast<std::int32_t>(nx),
                static_cast<std::int32_t>(ny)};
    return success();
  }

  // The TX times (s since the collection epoch) of every transmission that echoes into the
  // planned windows [first_window, first_window + window_count), in query order.
  Status TerrainClutterMechanism::planned_transmissions(std::int64_t first_window,
                                                        std::int64_t window_count,
                                                        std::vector<double>& times_s) const {
    times_s.clear();
    HistorySlice storage;
    std::int32_t capacity = kHistoryWindows;
    for (std::int64_t done = 0; done < window_count;) {
      const auto windows =
          static_cast<std::int32_t>(std::min<std::int64_t>(kHistoryWindows, window_count - done));
      TransmitSlice slice = storage.view(capacity);
      const Status status = timeline_->transmit_history(first_window + done,
                                                        windows,
                                                        timing_.collection_epoch,
                                                        slice);
      if (status.code == StatusCode::work_limit && capacity < kHistoryRowsLimit) {
        capacity *= 4;
        continue;
      }
      if (!is_ok(status)) return status;
      times_s.insert(times_s.end(), storage.times_s.begin(), storage.times_s.begin() + slice.count);
      done += windows;
    }
    if (times_s.empty()) return invalid("terrain clutter timeline plans no transmission");
    return success();
  }

  Status TerrainClutterMechanism::planned_poses(const std::vector<double>& times_s,
                                                std::vector<double>& positions_m,
                                                std::vector<double>& velocities_mps) const {
    const auto count = static_cast<std::int64_t>(times_s.size());
    std::vector<double> times(times_s);
    std::vector<double> attitudes(4 * times_s.size());
    positions_m.assign(3 * times_s.size(), 0.0);
    velocities_mps.assign(3 * times_s.size(), 0.0);
    return platform_->pose(timing_.collection_epoch,
                           host_view(times.data(), DType::f64, count),
                           host_view(positions_m.data(), DType::f64, count, 3),
                           host_view(velocities_mps.data(), DType::f64, count, 3),
                           host_view(attitudes.data(), DType::f64, count, 4),
                           TensorView{});
  }

  // wavelength / (2 aperture angle): the angle between the lines of sight from the region
  // center to the first and to the last planned TX positions.
  Status TerrainClutterMechanism::aperture_spacing_limit(double& limit_m) const {
    const std::int64_t last_window = timing_.first_window + timing_.planned_windows - 1;
    std::vector<double> first_times;
    std::vector<double> last_times;
    Status status = planned_transmissions(timing_.first_window, 1, first_times);
    if (is_ok(status)) status = planned_transmissions(last_window, 1, last_times);
    std::vector<double> positions_m;
    std::vector<double> velocities_mps;
    if (is_ok(status))
      status = planned_poses({first_times.front(), last_times.back()}, positions_m, velocities_mps);
    if (!is_ok(status)) return status;

    const double center_m[3] = {settings_.origin_m[0] + 0.5 * settings_.extent_m[0],
                                settings_.origin_m[1] + 0.5 * settings_.extent_m[1],
                                0.0};
    double first[3];
    double last[3];
    for (int k = 0; k < 3; ++k) {
      first[k] = positions_m[k] - center_m[k];
      last[k] = positions_m[3 + k] - center_m[k];
    }
    const double cosine =
        (first[0] * last[0] + first[1] * last[1] + first[2] * last[2]) /
        (std::hypot(first[0], first[1], first[2]) * std::hypot(last[0], last[1], last[2]));
    if (!std::isfinite(cosine)) return invalid("terrain clutter planned TX poses are not finite");
    const double angle_rad = std::acos(std::clamp(cosine, -1.0, 1.0));
    const double wavelength_m = kSpeedOfLight / timing_.carrier_hz;
    limit_m = angle_rad > 0.0 ? wavelength_m / (2.0 * angle_rad)
                              : std::numeric_limits<double>::infinity();
    return success();
  }

  Status TerrainClutterMechanism::capacity(MechanismCapacity& out) const noexcept {
    if (!bound_) return invalid("terrain clutter is not bound");
    out = capacity_;
    return success();
  }

  Status TerrainClutterMechanism::prepare(const RunContext& run) noexcept {
    if (!bound_ || prepared_)
      return invalid("terrain clutter prepare needs one bind and runs once");
    if (run.device < 0) return invalid("terrain clutter needs a CUDA device");
    internal::DeviceScope scope;
    Status status = scope.enter(run.device);
    if (!is_ok(status)) return status;

    // RunContext carries no stream: the setup runs on a private one and waits for it.
    cudaStream_t stream = nullptr;
    status = cuda_status(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    if (!is_ok(status)) return status;
    status = guarded_setup([&] { return prepare_on(stream, run); });
    const Status synchronized = cuda_status(cudaStreamSynchronize(stream));
    if (is_ok(status)) status = synchronized;
    const Status destroyed = cuda_status(cudaStreamDestroy(stream));
    if (is_ok(status)) status = destroyed;
    if (!is_ok(status)) {
      release();
      return status;
    }
    prepared_ = true;
    return success();
  }

  Status TerrainClutterMechanism::prepare_on(cudaStream_t stream, const RunContext& run) {
    Status status = layers_->layer_views(views_);
    if (!is_ok(status)) return status;
    if (views_.device != run.device)
      return invalid("terrain clutter must run on the terrain surface's device");
    if (views_.grid.nx != grid_.nx || views_.grid.ny != grid_.ny ||
        views_.grid.spacing_m != grid_.spacing_m || views_.grid.origin_m[0] != grid_.origin_m[0] ||
        views_.grid.origin_m[1] != grid_.origin_m[1])
      return invalid("terrain clutter surface grid differs from the one bound");

    TableSpec spec{};
    spec.water_wind_mps = settings_.wind_mps;
    status = tables_.create(spec, stream);
    if (!is_ok(status)) return status;

    // The object-top raster and the footprint shapes.
    object_count_ = static_cast<std::int32_t>(objects_.size());
    if (object_count_ > 0) {
      std::vector<TerrainObjectShape> shapes(objects_.size());
      for (std::size_t k = 0; k < objects_.size(); ++k) {
        status = objects_[k]->object_shape(shapes[k]);
        if (!is_ok(status)) return status;
      }
      const std::size_t cells = views_.grid.cell_count();
      std::vector<unsigned long long> covered(objects_.size(), 0);
      unsigned long long* device_covered = nullptr;
      // The mesh objects, and their highest footprint top (for the visibility interval).
      const std::vector<std::uint8_t>* meshed = meshes_ ? &meshes_->meshed_objects() : nullptr;
      mesh_top_max_m_ = -std::numeric_limits<double>::infinity();
      if (meshed != nullptr)
        for (std::size_t k = 0; k < shapes.size(); ++k) {
          if (!(*meshed)[k]) continue;
          const TerrainObjectShape& shape = shapes[k];
          const double corner_m = 0.5 * (std::fabs(shape.slope_along) * shape.length_m +
                                         std::fabs(shape.slope_across) * shape.width_m);
          mesh_top_max_m_ = std::max(mesh_top_max_m_, shape.base_z_m + shape.height_m + corner_m);
        }
      status = allocate_device(shapes_, shapes.size());
      if (is_ok(status)) status = allocate_device(object_top_m_, cells);
      if (is_ok(status)) status = allocate_device(device_covered, covered.size());
      if (is_ok(status))
        status = cuda_status(cudaMemcpyAsync(shapes_,
                                             shapes.data(),
                                             sizeof(TerrainObjectShape) * shapes.size(),
                                             cudaMemcpyHostToDevice,
                                             stream));
      if (is_ok(status) && meshed != nullptr) {
        status = allocate_device(meshed_, meshed->size());
        if (is_ok(status))
          status = cuda_status(cudaMemcpyAsync(meshed_,
                                               meshed->data(),
                                               meshed->size(),
                                               cudaMemcpyHostToDevice,
                                               stream));
      }
      if (is_ok(status))
        status = clutter::launch_object_raster(views_.grid,
                                               shapes_,
                                               object_count_,
                                               meshed_,
                                               object_top_m_,
                                               device_covered,
                                               stream);
      if (is_ok(status))
        status = cuda_status(cudaMemcpyAsync(covered.data(),
                                             device_covered,
                                             sizeof(unsigned long long) * covered.size(),
                                             cudaMemcpyDeviceToHost,
                                             stream));
      // The host shapes and counts must outlive the copies.
      if (is_ok(status)) status = cuda_status(cudaStreamSynchronize(stream));
      free_device(device_covered);
      if (!is_ok(status)) return status;

      // A footprint covering no cell center neither clears nor shadows.
      for (std::size_t k = 0; k < objects_.size(); ++k) {
        if (covered[k] != 0) continue;
        // A mesh object's mesh still shadows; only the footprint's clearing is lost.
        const bool mesh_object = meshed != nullptr && (*meshed)[k] != 0;
        char message[320];
        std::snprintf(message,
                      sizeof(message),
                      "curf.terrain.clutter: object entity %llu covers no layer cell center "
                      "(footprint %.6g x %.6g m, cells %.6g m); %s",
                      static_cast<unsigned long long>(shapes[k].entity_id),
                      shapes[k].length_m,
                      shapes[k].width_m,
                      views_.grid.spacing_m,
                      mesh_object ? "it clears no canopy or trunk (its mesh still shadows the "
                                    "terrain)"
                                  : "it neither clears nor shadows the terrain");
        curf::log(LogLevel::warning, message);
      }
    }

    clutter::SceneExtremes extremes{};
    status = clutter::scene_extremes(views_, object_top_m_, extremes, stream);
    if (!is_ok(status)) return status;
    stop_height_m_ =
        std::max(extremes.elevation_max_m + extremes.canopy_top_max_m, extremes.object_top_max_m);

    // The carrier lists.
    clutter::ListRequest request{};
    request.layers = views_;
    request.lattice = lattice_;
    request.objects = {shapes_, object_count_, object_top_m_, meshed_};
    request.region_origin_m[0] = settings_.origin_m[0];
    request.region_origin_m[1] = settings_.origin_m[1];
    request.region_extent_m[0] = settings_.extent_m[0];
    request.region_extent_m[1] = settings_.extent_m[1];
    request.ground = settings_.ground;
    request.canopy = settings_.canopy;
    request.trunk = settings_.trunk;
    status = clutter::build_lists(request, lists_, stream);
    if (!is_ok(status)) return status;
    if (lists_.trunk_id_overflow)
      return invalid("terrain clutter trunk instance ids must be below 2^63");
    if (lists_.trunk_count > max_trunks_)
      return refusal("terrain clutter region holds %lld trunks, above max_trunks %lld",
                     static_cast<long long>(lists_.trunk_count),
                     static_cast<long long>(max_trunks_));
    carrier_count_ = lists_.ground_count + lists_.canopy_patch_count * settings_.canopy_layers +
                     lists_.trunk_count;
    if (carrier_count_ > capacity_.carriers * capacity_.sub_batches)
      return failure(StatusCode::internal, "terrain clutter carriers exceed the bound capacity");

    // The aperture limit may not ask for a finer spacing than the range limit sized.
    if (!(settings_.patch_spacing_m > 0.0)) {
      double aperture_m = 0.0;
      status = aperture_spacing_limit(aperture_m);
      if (!is_ok(status)) return status;
      const double full_m =
          spacing_for(grid_.spacing_m, std::min(kSpeedOfLight / (2.0 * bandwidth_hz_), aperture_m));
      if (full_m < lattice_.spacing_m * (1.0 - 1e-12))
        return refusal(
            "terrain clutter patch_spacing_m auto: the aperture needs %.9g m, finer "
            "than the %.9g m sized at bind from the range limit; give "
            "patch_spacing_m",
            full_m,
            lattice_.spacing_m);
    }

    interval_ns_ = settings_.visibility_interval_ns;
    if (interval_ns_ < 0) {
      status = derive_interval(extremes);
      if (!is_ok(status)) return status;
    }

    status = allocate_device(rows_, static_cast<std::size_t>(settings_.max_block_rows));
    if (!is_ok(status)) return status;
    // The knot cache: with tau = 0 every pulse is its own knot and nothing repeats.
    if (settings_.shadow && interval_ns_ > 0 && carrier_count_ > 0) {
      const auto entries = static_cast<std::size_t>(clutter::kKnotSlots * carrier_count_);
      status = allocate_device(knot_state_, 1);
      if (is_ok(status))
        status = allocate_device(row_knots_, static_cast<std::size_t>(settings_.max_block_rows));
      if (is_ok(status)) status = allocate_device(knot_entries_, entries);
      if (is_ok(status))
        status =
            cuda_status(cudaMemsetAsync(knot_state_, 0, sizeof(clutter::KnotSlotState), stream));
      if (is_ok(status))
        status = cuda_status(
            cudaMemsetAsync(knot_entries_, 0, sizeof(clutter::KnotEntry) * entries, stream));
      if (!is_ok(status)) return status;
    }
    if (meshes_) {
      status = prepare_meshes(stream);
      if (!is_ok(status)) return status;
    }

    char message[256];
    std::snprintf(message,
                  sizeof(message),
                  "curf.terrain.clutter: patch spacing %.9g m, %lld carriers per row, "
                  "visibility interval %lld ns (%s)",
                  lattice_.spacing_m,
                  static_cast<long long>(carrier_count_),
                  static_cast<long long>(interval_ns_),
                  settings_.visibility_interval_ns < 0 ? "auto" : "given");
    curf::log(LogLevel::info, message);
    return success();
  }

  /**
   * The automatic visibility interval: tau_bound = Delta H' / (2 h_max
   * (v_h + (rho_max / H') |v_z|)), with H' the lowest planned TX altitude minus the highest
   * surface z_max, h_max = z_max - e_min and rho_max the largest horizontal distance from a
   * planned TX to a region corner; tau is the largest divisor of 1 s within it (1 s without
   * relief).
   */
  Status TerrainClutterMechanism::derive_interval(const clutter::SceneExtremes& extremes) {
    std::vector<double> times_s;
    std::vector<double> positions_m;
    std::vector<double> velocities_mps;
    Status status = planned_transmissions(timing_.first_window, timing_.planned_windows, times_s);
    if (is_ok(status)) status = planned_poses(times_s, positions_m, velocities_mps);
    if (!is_ok(status)) return status;

    const double corners[4][2] = {
        {settings_.origin_m[0], settings_.origin_m[1]},
        {settings_.origin_m[0] + settings_.extent_m[0], settings_.origin_m[1]},
        {settings_.origin_m[0], settings_.origin_m[1] + settings_.extent_m[1]},
        {settings_.origin_m[0] + settings_.extent_m[0],
         settings_.origin_m[1] + settings_.extent_m[1]}};
    double altitude_min_m = std::numeric_limits<double>::infinity();
    double horizontal_speed_mps = 0.0;
    double vertical_speed_mps = 0.0;
    double range_max_m = 0.0;
    for (std::size_t n = 0; n < times_s.size(); ++n) {
      const double* position = &positions_m[3 * n];
      const double* velocity = &velocities_mps[3 * n];
      altitude_min_m = std::min(altitude_min_m, position[2]);
      horizontal_speed_mps = std::max(horizontal_speed_mps, std::hypot(velocity[0], velocity[1]));
      vertical_speed_mps = std::max(vertical_speed_mps, std::fabs(velocity[2]));
      for (const auto& corner : corners)
        range_max_m =
            std::max(range_max_m, std::hypot(position[0] - corner[0], position[1] - corner[1]));
    }
    // Mesh objects hold no raster top, but their shadows move like a box's.
    const double surface_max_m =
        std::max({extremes.surface_max_m, extremes.object_top_max_m, mesh_top_max_m_});
    const double relief_m = surface_max_m - extremes.elevation_min_m;
    const double clearance_m = altitude_min_m - surface_max_m;
    if (!std::isfinite(altitude_min_m) || !std::isfinite(horizontal_speed_mps) ||
        !std::isfinite(vertical_speed_mps))
      return invalid("terrain clutter planned TX poses are not finite");
    if (!(relief_m > 0.0)) {
      interval_ns_ = interval_within(std::numeric_limits<double>::infinity());
      return success();
    }
    if (!(clearance_m > 0.0))
      return invalid(
          "terrain clutter visibility_interval_ns auto needs every planned TX above the "
          "scene's highest surface; give visibility_interval_ns");
    const double bound_s =
        lattice_.spacing_m * clearance_m /
        (2.0 * relief_m * (horizontal_speed_mps + range_max_m / clearance_m * vertical_speed_mps));
    interval_ns_ = interval_within(bound_s);
    return success();
  }

  /**
   * The visibility TX of every planned pulse ([n][3], scene frame, consecutive equal
   * rows once), by the row-state knot formula in FP64: the knot k = floor((t + tau / 2) / tau)
   * of the pulse's time t in whole ns, R + V (k tau - t) rounded to the knot grid. The knots
   * of t +- 2 ns join too, so a row whose time rounds across a knot boundary on the device
   * still has its TX in the list. Empty without a platform or a bounded timeline.
   */
  Status TerrainClutterMechanism::planned_visibility(std::vector<double>& tx_m) const {
    tx_m.clear();
    if (platform_ == nullptr || !timing_.bounded || timing_.planned_windows < 1) return success();
    std::vector<double> times_s;
    std::vector<double> positions_m;
    std::vector<double> velocities_mps;
    Status status = planned_transmissions(timing_.first_window, timing_.planned_windows, times_s);
    if (is_ok(status)) status = planned_poses(times_s, positions_m, velocities_mps);
    if (!is_ok(status)) return status;
    constexpr double kKnotGrid_per_m = 1048576.0;  // as clutter_kernels.cu
    constexpr std::int64_t kTimeSlack_ns = 2;
    const auto floor_divide = [](std::int64_t value, std::int64_t divisor) {
      std::int64_t quotient = value / divisor;
      if (value % divisor != 0 && value < 0) --quotient;
      return quotient;
    };
    const auto append = [&](const double(&point)[3]) {
      const std::size_t n = tx_m.size();
      if (n >= 3 && tx_m[n - 3] == point[0] && tx_m[n - 2] == point[1] && tx_m[n - 1] == point[2])
        return;
      tx_m.insert(tx_m.end(), point, point + 3);
    };
    for (std::size_t n = 0; n < times_s.size(); ++n) {
      const double* position = &positions_m[3 * n];
      const double* velocity = &velocities_mps[3 * n];
      if (interval_ns_ <= 0) {
        const double point[3] = {position[0], position[1], position[2]};
        append(point);
        continue;
      }
      const std::int64_t time_ns = timing_.collection_epoch.gps_ns + std::llround(times_s[n] * 1e9);
      const std::int64_t first =
          floor_divide(time_ns - kTimeSlack_ns + interval_ns_ / 2, interval_ns_);
      const std::int64_t last =
          floor_divide(time_ns + kTimeSlack_ns + interval_ns_ / 2, interval_ns_);
      for (std::int64_t knot = first; knot <= last; ++knot) {
        const double offset_s = static_cast<double>(knot * interval_ns_ - time_ns) * 1e-9;
        double point[3];
        for (int k = 0; k < 3; ++k)
          point[k] =
              std::rint((position[k] + velocity[k] * offset_s) * kKnotGrid_per_m) / kKnotGrid_per_m;
        append(point);
      }
    }
    for (const double value : tx_m)
      if (!std::isfinite(value)) return invalid("terrain clutter planned TX poses are not finite");
    return success();
  }

  // The meshes' candidates and occlusion, after the carrier lists and the interval.
  Status TerrainClutterMechanism::prepare_meshes(cudaStream_t stream) {
    std::vector<double> tx_m;
    Status status = planned_visibility(tx_m);
    if (!is_ok(status)) return status;
    MeshShadowSetup setup{};
    setup.constants = constants();
    setup.carrier_count = carrier_count_;
    setup.tile = capacity_.carriers;
    setup.tiles = std::max<std::int64_t>(1, (carrier_count_ + setup.tile - 1) / setup.tile);
    setup.max_rows = settings_.max_block_rows;
    setup.shadow = settings_.shadow;
    setup.epoch = timing_.collection_epoch;
    setup.visibility_tx = tx_m.empty() ? nullptr : &tx_m;
    const double x0 = settings_.origin_m[0], y0 = settings_.origin_m[1];
    const double x1 = x0 + settings_.extent_m[0], y1 = y0 + settings_.extent_m[1];
    const double corners[4][2] = {{x0, y0}, {x1, y0}, {x0, y1}, {x1, y1}};
    for (int c = 0; c < 4; ++c)
      for (int k = 0; k < 2; ++k) setup.region_corners_m[c][k] = corners[c][k];
    return meshes_->prepare(setup, stream);
  }

  // The carrier kernels on `stream` read the sigma0 tables built on the prepare stream.
  // prepare waited for that stream, so the build is complete; the event wait keeps the order
  // explicit. A stream under capture skips it: the build event lies outside the capture graph.
  Status TerrainClutterMechanism::wait_for_tables(cudaStream_t stream) const noexcept {
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    const Status status = cuda_status(cudaStreamIsCapturing(stream, &capture));
    if (!is_ok(status) || capture != cudaStreamCaptureStatusNone) return status;
    return tables_.wait(stream);
  }

  Status TerrainClutterMechanism::prepare_collection(const SceneSnapshot& /*scene*/,
                                                     const CollectionLookahead& /*lookahead*/,
                                                     const ExecCtx& /*ctx*/) noexcept {
    return prepared_ ? success() : invalid("terrain clutter is not prepared");
  }

  clutter::CarrierConstants TerrainClutterMechanism::constants() const noexcept {
    clutter::CarrierConstants constants{};
    constants.layers = views_;
    constants.tables = tables_.device_view();
    constants.band = static_cast<std::int32_t>(band_);
    constants.lattice = lattice_;
    constants.lists = {lists_.ground_count,
                       lists_.canopy_patch_count,
                       lists_.trunk_count,
                       settings_.canopy_layers,
                       lists_.ground_patches,
                       lists_.canopy_patches,
                       lists_.trunk_instances};
    constants.objects = {shapes_, object_count_, object_top_m_, meshed_};
    constants.shadow = settings_.shadow ? 1 : 0;
    constants.motion = settings_.motion ? 1 : 0;
    constants.march_step_m = 0.5 * grid_.spacing_m;
    constants.self_shadow_m = kSelfShadow_m;
    constants.stop_height_m = stop_height_m_;
    for (const int component : {clutter::kGroundComponent, clutter::kCanopyComponent}) {
      constants.speckle_key[component] = clutter_key(settings_.seed, kSpeckleNamespace, component);
      constants.motion_key[component] = clutter_key(settings_.seed, kMotionNamespace, component);
    }
    constants.dither_key = clutter_key(settings_.seed, kDitherNamespace, clutter::kCanopyComponent);
    constants.beta_s_per_m = motion_.beta_s_per_m;
    constants.span = span_;
    constants.footprint_radius_m = settings_.footprint_radius_m;
    return constants;
  }

  Status TerrainClutterMechanism::evaluate(const PulseBlock& pulse,
                                           const SceneSnapshot& /*scene*/,
                                           ICarrierSink& sink,
                                           const ExecCtx& ctx) const noexcept {
    if (!prepared_) return invalid("terrain clutter is not prepared");
    // The mesh occlusion queues structure work that a graph cannot hold.
    if (meshes_ && meshes_->present()) {
      cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
      const Status queried = cuda_status(cudaStreamIsCapturing(ctx.stream, &capture));
      if (!is_ok(queried)) return queried;
      if (capture != cudaStreamCaptureStatusNone)
        return failure(StatusCode::not_supported,
                       "terrain clutter with meshes is not graph-capturable");
    }
    const std::int32_t rows = pulse.header.tx_count;
    const std::int32_t windows = pulse.header.window_count;
    if (rows < 0 || windows < 0) return invalid("terrain clutter block counts are negative");
    if (rows > settings_.max_block_rows)
      return failure(StatusCode::work_limit,
                     "terrain clutter block has more TX rows than max_block_rows");
    const PulseBlockDevice& device = pulse.device;
    if (device.anchor.data == nullptr ||
        (rows > 0 && (device.tx_time.data == nullptr || device.tx_pos.data == nullptr ||
                      device.tx_vel.data == nullptr || device.carrier_hz.data == nullptr ||
                      pulse.tx.carrier_hz.data == nullptr)))
      return invalid("terrain clutter block lacks its anchor, TX rows or carriers");

    // Every row in the bound band (host rows; no device read).
    const auto* carriers_hz = static_cast<const double*>(pulse.tx.carrier_hz.data);
    for (std::int32_t row = 0; row < rows; ++row) {
      Band band = Band::x;
      if (!is_ok(band_of(carriers_hz[row], band)) || band != band_)
        return invalid("terrain clutter row carrier is outside the bound band");
    }

    // Footprint culling around each window's scene reference point.
    const bool footprint = settings_.footprint_radius_m > 0.0;
    if (footprint && windows > 0 &&
        ((pulse.header.presence & kHasSarGroup) == 0 || device.srp.data == nullptr ||
         device.nominal_tx.data == nullptr ||
         (device.srp.dtype != DType::f64 && device.srp.dtype != DType::f32)))
      return invalid(
          "terrain clutter footprint_radius_m needs blocks with the SAR group (scene reference "
          "points)");

    const std::int64_t tile = capacity_.carriers;
    const std::int64_t tiles = std::max<std::int64_t>(1, (carrier_count_ + tile - 1) / tile);
    if (ctx.limits != nullptr) {
      const std::int64_t paths = carrier_count_ * rows;
      const std::int64_t bytes_per_path = 3 * sizeof(double) + 3 * sizeof(float) + 2 * sizeof(c64);
      const Status limited =
          check_work_limits(*ctx.limits, carrier_count_, paths, paths * bytes_per_path);
      if (!is_ok(limited)) return limited;
    }

    clutter::RowInputs inputs{};
    inputs.epoch_ns = pulse.header.epoch.gps_ns;
    inputs.anchor = static_cast<const double*>(device.anchor.data);
    inputs.tx_time = static_cast<const double*>(device.tx_time.data);
    inputs.tx_pos = static_cast<const double*>(device.tx_pos.data);
    inputs.tx_vel = static_cast<const float*>(device.tx_vel.data);
    inputs.carrier_hz = static_cast<const double*>(device.carrier_hz.data);
    inputs.rows = rows;
    if (footprint && windows > 0) {
      inputs.nominal_tx = static_cast<const std::int32_t*>(device.nominal_tx.data);
      inputs.srp = device.srp.data;
      inputs.srp_is_f64 = device.srp.dtype == DType::f64 ? 1 : 0;
      inputs.windows = windows;
    }
    // The vegetation motion clock: the authored reference, or the collection epoch.
    const clutter::RowSettings row_settings{interval_ns_,
                                            settings_.has_motion_reference
                                                ? settings_.motion_reference_epoch_gps_ns
                                                : timing_.collection_epoch.gps_ns,
                                            motion_.dc_to_ac_ratio,
                                            timing_.carrier_hz};
    Status status = clutter::launch_row_states(inputs, row_settings, rows_, ctx.stream);
    if (is_ok(status) && row_knots_ != nullptr)
      status = clutter::launch_knot_slots(rows_, rows, knot_state_, row_knots_, ctx.stream);
    if (is_ok(status)) status = wait_for_tables(ctx.stream);
    if (!is_ok(status)) return status;

    // One per_tx diagonal sub-batch per tile.
    const clutter::CarrierConstants constants = this->constants();
    for (std::int64_t index = 0; index < tiles; ++index) {
      const std::int64_t first = index * tile;
      const auto count = static_cast<std::int32_t>(
          std::max<std::int64_t>(0, std::min(tile, carrier_count_ - first)));
      CarrierBatchHeader header{};
      header.contract = kCarrierBatchId;
      header.block_index = static_cast<std::uint64_t>(pulse.header.block_index);
      header.mechanism_id = kMechanismId;
      header.presence = kHasVelocity | kHasLabels;
      header.layout = CarrierLayout::per_tx;
      header.freq_dep = FreqDep::none;
      header.end_of_block = index + 1 == tiles ? 1 : 0;
      header.amp_form = AmpForm::diagonal;
      header.n_tx = rows;
      header.n_ch = 1;
      header.n_carriers = count;
      header.sub_batch = static_cast<std::int32_t>(index);
      header.n_pol = 1;
      header.n_terms = 1;
      // The tile's mesh occlusion, read by its carrier kernel below.
      clutter::MeshTile mesh{};
      if (meshes_) {
        status = meshes_->occlude_tile(index, constants, rows_, rows, mesh, ctx.stream);
        if (!is_ok(status)) return status;
      }
      CarrierReservation reservation{};
      status = sink.reserve(header, {}, &reservation, ctx);
      if (!is_ok(status)) return status;

      const CarrierArrays& arrays = reservation.arrays;
      if (arrays.anchor.data == nullptr || arrays.anchor.dtype != DType::f64 ||
          (count > 0 && (arrays.instance_id.data == nullptr || arrays.class_id.data == nullptr ||
                         arrays.bounce_order.data == nullptr)) ||
          (count > 0 && rows > 0 &&
           (arrays.entry_pos.data == nullptr || arrays.entry_pos.dtype != DType::f64 ||
            arrays.velocity.data == nullptr || arrays.velocity.dtype != DType::f32 ||
            arrays.amplitude.data == nullptr || arrays.amplitude.rank != 3 ||
            arrays.amplitude.shape[2] != 2)))
        status = invalid("terrain clutter sink reservation lacks the diagonal carrier arrays");
      if (is_ok(status)) {
        const clutter::CarrierTile carrier_tile{
            first,
            count,
            rows,
            rows_,
            static_cast<const double*>(device.anchor.data),
            static_cast<double*>(arrays.anchor.data),
            static_cast<double*>(arrays.entry_pos.data),
            static_cast<float*>(arrays.velocity.data),
            static_cast<c64*>(arrays.amplitude.data),
            static_cast<std::int64_t*>(arrays.instance_id.data),
            static_cast<std::uint16_t*>(arrays.class_id.data),
            static_cast<std::uint8_t*>(arrays.bounce_order.data),
            mesh,
            {row_knots_, knot_entries_, carrier_count_}};
        status = clutter::launch_carriers(constants, carrier_tile, ctx.stream);
      }
      if (!is_ok(status)) {
        const Status cancel = sink.cancel(reservation.token, ctx);
        return is_ok(cancel) ? status : cancel;
      }
      status = sink.submit(header, reservation.token, ctx);
      if (!is_ok(status)) return status;
    }
    return success();
  }

  Status register_clutter_model(Registry& registry) noexcept {
    return registry.add_model({kClutterInfo,
                               &clutter_schema(),
                               {nullptr,
                                [](void*, const Params& params, IModel*& out) noexcept {
                                  return create_model<TerrainClutterMechanism>(out, params);
                                },
                                delete_model},
                               {},
                               kClutterSlots,
                               static_cast<std::int32_t>(std::size(kClutterSlots))});
  }
}  // namespace curf::terrain
