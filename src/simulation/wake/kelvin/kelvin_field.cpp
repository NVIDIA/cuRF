// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The Kelvin producer (kelvin_field.hpp): per-vessel sources and Kochin tables at
 * prepare, the reach T_K and the measured horizon T_H at reservation, the device grids of the
 * history in use, and the device-only evaluation of sample().
 */
#include "kelvin/kelvin_field.hpp"

#include <cufft.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <curf/core/constants.hpp>
#include <curf/core/diagnostics.hpp>
#include <curf_internal/cufft_status.hpp>
#include <curf_internal/device_buffer.hpp>
#include <limits>
#include <new>
#include <string>
#include <utility>

#include "kelvin/hull_source.hpp"
#include "kelvin/kochin.hpp"
#include "kelvin/levels.hpp"
#include "kelvin/spectral.hpp"
#include "model/json_text.hpp"

namespace curf::wake::kelvin {
  using internal::DeviceBuffer;
  using internal::queue_upload;

  namespace {
    constexpr double kInfinity = std::numeric_limits<double>::infinity();
    constexpr double kWaterDensity = 1025.0;                  // kg/m^3
    constexpr double kBreakingWavenumber = 2.0 * kPi / 0.15;  // K_u, the f_drop upper cut
    // Sample times up to this long after the last receive time still find the track (the
    // widening of the span check).
    constexpr double kTrackExtension_s = 0.5;
    // Steps that end this long before the run are accumulated once at reservation.
    constexpr double kAccumulateMargin_s = 0.5;
    constexpr double kSpeedProbe_s = 0.25;
    constexpr double kReachProbe_s = 0.25;
    constexpr std::int64_t kReachChunk = 1024;
    // The reach scan covers every track time up to this age (or the cap, or the track's start).
    constexpr double kReachLimit_s = 65536.0;
    // Without any source in reach, the doubling starts at the time half-speed waves take to
    // cross the region, or at this floor for a vessel that never moves.
    constexpr double kHorizonFloor_s = 60.0;
    // The grids may use this share of the device memory free at reservation.
    constexpr double kDeviceMemoryShare = 0.9;
    // The horizon's doubling stops at a tail increment of 0.5 % of the energy or 1 mm rms.
    constexpr double kTailFractionStop = 0.005;
    constexpr double kTailRmsStop_m = 1e-3;
    constexpr int kMaxDoublings = 24;
    // A hull at least this full (C_B) at Fn < 0.2 gets the full-hull warning.
    constexpr double kFullHullBlockCoefficient = 0.75;
    constexpr std::int32_t kAccumulateChunk = 2048;
    // Gauss-Legendre panels of the resistance integrals: one radian of the source's phase.
    constexpr int kQuadratureOrder = 16;
    constexpr double kPhasePerPanel = 1.0;
    constexpr int kFdropLadder = 7;
    constexpr std::uint32_t kKelvinFields = kEnvElevation | kEnvSlope | kEnvOrbitalVelocity |
                                            kEnvDisplacement | kEnvJacobian |
                                            kEnvVelocityDivergence;

    // The field pairs a sample of `fields` needs, as bits 1 << FieldPair.
    std::uint32_t pairs_of(std::uint32_t fields) noexcept {
      std::uint32_t pairs = 0;
      if (fields & (kEnvElevation | kEnvOrbitalVelocity)) pairs |= 1u << kPairElevationW;
      if (fields & kEnvSlope) pairs |= 1u << kPairSlope;
      if (fields & kEnvOrbitalVelocity) pairs |= 1u << kPairVelocity;
      if (fields & kEnvDisplacement) pairs |= 1u << kPairDisplacement;
      if (fields & kEnvJacobian)
        pairs |= (1u << kPairStrainDiagonal) | (1u << kPairStrainDivergence);
      if (fields & kEnvVelocityDivergence) pairs |= 1u << kPairStrainDivergence;
      return pairs;
    }

    double closure_length(double speed_mps) {
      return speed_mps > 0.0 ? 0.5 * kPi * speed_mps * speed_mps / kStandardGravity : 0.0;
    }

    // The largest speed through water of a track over [first_s, last_s] after the time
    // origin, sampled every kSpeedProbe_s and at both ends.
    Status largest_speed(const IKinematics& track,
                         const RunSpan& span,
                         double origin_s,
                         double first_s,
                         double last_s,
                         const double (&current)[2],
                         double& speed_mps) {
      speed_mps = 0.0;
      if (!(last_s >= first_s)) return success();
      const std::int64_t count =
          static_cast<std::int64_t>(std::ceil((last_s - first_s) / kSpeedProbe_s)) + 1;
      const double spacing = count > 1 ? (last_s - first_s) / static_cast<double>(count - 1) : 0.0;
      std::vector<PoseNode> nodes;
      const Status status =
          sample_track(track, span.epoch, origin_s, first_s, spacing, count, current, nodes);
      if (!is_ok(status)) return status;
      for (const PoseNode& node : nodes) speed_mps = std::max(speed_mps, node.speed_mps);
      return success();
    }

    // Gauss-Legendre nodes over [v_low, v_high] in panels uniform in cosh v.
    void add_panels(double v_low,
                    double v_high,
                    double phase_rad,
                    std::vector<double>& v,
                    std::vector<double>& weight) {
      static const auto rule = [] {
        std::pair<std::vector<double>, std::vector<double>> out;
        gauss_legendre(kQuadratureOrder, out.first, out.second);
        return out;
      }();
      if (!(v_high > v_low)) return;
      const int panels = std::max(2, static_cast<int>(std::ceil(phase_rad / kPhasePerPanel)));
      const double low = std::cosh(v_low), high = std::cosh(v_high);
      double edge = v_low;
      for (int panel = 1; panel <= panels; ++panel) {
        const double next =
            panel == panels ? v_high : std::acosh(low + (high - low) * panel / panels);
        for (int node = 0; node < kQuadratureOrder; ++node) {
          v.push_back(0.5 * (next - edge) * (rule.first[static_cast<std::size_t>(node)] + 1.0) +
                      edge);
          weight.push_back(0.5 * (next - edge) * rule.second[static_cast<std::size_t>(node)]);
        }
        edge = next;
      }
    }
  }  // namespace

  // ---- Vessels ----

  struct KelvinField::Vessel {
    const IRigidMesh* mesh = nullptr;
    const IKinematics* track = nullptr;
    std::int64_t label = 0;
    // The amplitude scale s of the thin-ship source: the override, else kKelvinAmplitudeScale.
    double amplitude_scale = kKelvinAmplitudeScale;
    std::unique_ptr<HullSlicer> slicer;
    HullGeometry geometry{};
    RuleCounts counts{};  // of the source built below
    HullSource source{};  // scaled by amplitude_scale
    std::unique_ptr<DeviceSource> device_source;
    // Shared with the grids built on it, so a rebuilt table never frees one in use.
    std::shared_ptr<KochinTable> table;

    // The source and tables at these counts, rebuilt only when they change. Each rebuild
    // scales the freshly sliced thin-ship source (strengths, first moments and sheet jumps)
    // by amplitude_scale before upload. A failure leaves the previous source, device source,
    // table and counts in place.
    Status ensure_source(const RuleCounts& wanted,
                         double k_cap_rad_m,
                         cudaStream_t stream) noexcept {
      if (wanted.nx == counts.nx && wanted.nz == counts.nz && table) return success();
      if (wanted.nx <= 0 || wanted.nz <= 0) return success();
      HullSource built;
      Status status =
          guarded_slicing([&] { built = slicer->source(geometry, wanted.nx, wanted.nz); });
      if (!is_ok(status)) return status;
      for (double& strength : built.strength) strength *= amplitude_scale;
      for (double& moment : built.moment) moment *= amplitude_scale;
      for (SourceSheet& sheet : built.sheets)
        for (double& jump : sheet.jump_m) jump *= amplitude_scale;
      // The table build is the slow part of the wake setup and grows with the band; it runs
      // before the grids are admitted, so a band too large for the device is refused only
      // after it. Say what is being built.
      log(LogLevel::info,
          "curf.wake.vessels: building the Kochin table of band " + json_number(k_cap_rad_m) +
              " rad/m (" + std::to_string(wanted.nx) + " x " + std::to_string(wanted.nz) +
              " source panels); the time grows with kelvin_k_max_rad_m");
      std::unique_ptr<DeviceSource> uploaded;
      std::shared_ptr<KochinTable> rebuilt;
      try {
        uploaded = std::make_unique<DeviceSource>();
        rebuilt = std::make_shared<KochinTable>();
      } catch (...) {
        return failure(StatusCode::out_of_memory,
                       "curf.wake.vessels: Kochin table allocation failed");
      }
      status = uploaded->upload(built, stream);
      if (is_ok(status)) status = rebuilt->build(*uploaded, built, k_cap_rad_m, stream);
      if (!is_ok(status)) return status;
      source = std::move(built);
      device_source = std::move(uploaded);
      table = std::move(rebuilt);
      counts = wanted;
      return success();
    }

    template <typename Work>
    static Status guarded_slicing(Work&& work) noexcept {
      try {
        work();
        return success();
      } catch (const std::bad_alloc&) {
        return failure(StatusCode::out_of_memory,
                       "curf.wake.vessels: hull slicing allocation failed");
      } catch (...) {
        return failure(StatusCode::invalid_argument,
                       "curf.wake.vessels: a vessel hull mesh cannot be sliced");
      }
    }

    // The body x range of every source, the closures at speed_mps included.
    void body_range(double speed_mps, double& low, double& high) const {
      low = geometry.x_min_m;
      high = geometry.x_max_m;
      for (const SourceSheet& sheet : source.sheets) {
        low = std::min(low, sheet.x_m - (sheet.aft_facing ? closure_length(speed_mps) : 0.0));
        high = std::max(high, sheet.x_m);
      }
    }
  };

  // ---- Device grids of one history and band ----

  namespace {
    struct LevelState {
      LevelPlan plan{};
      LevelView view{};
      DeviceBuffer steps;                       // HistoryStep
      DeviceBuffer deconvolve_x, deconvolve_y;  // float
      DeviceBuffer plus, total;                 // double2
      DeviceBuffer frozen;                      // TimeSpectrum
      std::size_t fft = 0;
    };

    struct VesselGrids {
      std::vector<LevelState> levels;
      DeviceBuffer poses;  // PoseNode
      PoseTableView pose_view{};
      FrozenPose epoch_pose{};
      std::shared_ptr<const KochinTable> table_owner;
      KochinTableView table{};
      RuleCounts counts{};  // panel counts in use (0 for a vessel without a field)
      double step_s = 0.0;  // the cap's history step in use
    };

    struct FftPlan {
      std::int32_t fine_x = 0, fine_y = 0;
      cufftHandle handle = 0;
    };

    Status fft_status(cufftResult result) noexcept {
      return internal::cufft_status(result, "curf.wake.vessels: cuFFT call failed");
    }
  }  // namespace

  struct KelvinField::Grids {
    WakeClock clock{};
    bool frozen = false;
    WakeRegion region{};
    std::vector<VesselGrids> vessels;
    DeviceBuffer spectrum;  // TimeSpectrum
    DeviceBuffer fine;      // float2
    std::vector<FftPlan> plans;
    DeviceBuffer work;
    double history_s = 0.0;
    std::size_t device_bytes = 0;  // the estimate the grids were admitted with

    Grids() = default;
    Grids(const Grids&) = delete;
    Grids& operator=(const Grids&) = delete;
    ~Grids() {
      for (const FftPlan& plan : plans) cufftDestroy(plan.handle);
    }

    // Scratch and FFT plans for every level (shared work area).
    Status make_scratch() noexcept {
      std::int64_t largest_modes = 1, largest_fine = 1;
      std::size_t largest_work = 0;
      for (VesselGrids& vessel : vessels) {
        for (LevelState& level : vessel.levels) {
          largest_modes =
              std::max(largest_modes, level_modes(level.view.modes_x, level.view.modes_y));
          largest_fine = std::max(largest_fine,
                                  static_cast<std::int64_t>(level.view.fine_x) * level.view.fine_y);
          std::size_t found = plans.size();
          for (std::size_t index = 0; index < plans.size(); ++index)
            if (plans[index].fine_x == level.view.fine_x &&
                plans[index].fine_y == level.view.fine_y)
              found = index;
          if (found == plans.size()) {
            FftPlan plan{level.view.fine_x, level.view.fine_y, 0};
            Status status = fft_status(cufftCreate(&plan.handle));
            if (!is_ok(status)) return status;
            plans.push_back(plan);
            std::size_t bytes = 0;
            status = fft_status(cufftSetAutoAllocation(plan.handle, 0));
            if (is_ok(status))
              status = fft_status(
                  cufftMakePlan2d(plan.handle, plan.fine_y, plan.fine_x, CUFFT_C2C, &bytes));
            if (!is_ok(status)) return status;
            largest_work = std::max(largest_work, bytes);
          }
          level.fft = found;
        }
      }
      Status status =
          spectrum.allocate(static_cast<std::size_t>(largest_modes) * sizeof(TimeSpectrum));
      if (is_ok(status))
        status = fine.allocate(static_cast<std::size_t>(largest_fine) * sizeof(float2));
      if (is_ok(status)) status = work.allocate(std::max<std::size_t>(largest_work, 1));
      for (const FftPlan& plan : plans)
        if (is_ok(status)) status = fft_status(cufftSetWorkArea(plan.handle, work.data()));
      return status;
    }

    // Adds the pairs of the Kelvin field to values at the query's points (device-only).
    Status evaluate(const PointQuery& query,
                    std::uint32_t pairs,
                    double k_limit_rad_m,
                    float* values,
                    std::int32_t slots,
                    cudaStream_t stream) const noexcept {
      Status status = success();
      for (const VesselGrids& vessel : vessels) {
        for (const LevelState& level : vessel.levels) {
          const cufftHandle plan = plans[level.fft].handle;
          status = fft_status(cufftSetStream(plan, stream));
          if (!is_ok(status)) return status;
          const std::size_t fine_bytes = static_cast<std::size_t>(level.view.fine_x) *
                                         static_cast<std::size_t>(level.view.fine_y) *
                                         sizeof(float2);
          const std::int32_t times = frozen ? 1 : query.time_count;
          for (std::int32_t time = 0; time < times; ++time) {
            const TimeSpectrum* source = level.frozen.as<TimeSpectrum>();
            if (!frozen) {
              status = time_spectrum(level.view,
                                     vessel.table,
                                     vessel.pose_view,
                                     clock,
                                     level.plus.as<double2>(),
                                     level.total.as<double2>(),
                                     query,
                                     time,
                                     0.0,
                                     spectrum.as<TimeSpectrum>(),
                                     stream);
              if (!is_ok(status)) return status;
              source = spectrum.as<TimeSpectrum>();
            }
            for (std::int32_t pair = 0; pair < kFieldPairs; ++pair) {
              if ((pairs & (1u << pair)) == 0) continue;
              status = cuda_status(cudaMemsetAsync(fine.as<float2>(), 0, fine_bytes, stream));
              if (is_ok(status))
                status = scatter_pair(level.view,
                                      source,
                                      static_cast<FieldPair>(pair),
                                      k_limit_rad_m,
                                      fine.as<float2>(),
                                      stream);
              if (is_ok(status))
                status = fft_status(
                    cufftExecC2C(plan, fine.as<float2>(), fine.as<float2>(), CUFFT_INVERSE));
              if (is_ok(status)) {
                status = frozen ? interpolate_frozen_pair(level.view,
                                                          clock,
                                                          vessel.pose_view,
                                                          vessel.epoch_pose,
                                                          fine.as<float2>(),
                                                          static_cast<FieldPair>(pair),
                                                          query,
                                                          values,
                                                          slots,
                                                          stream)
                                : interpolate_pair(level.view,
                                                   clock,
                                                   fine.as<float2>(),
                                                   static_cast<FieldPair>(pair),
                                                   query,
                                                   time,
                                                   values,
                                                   slots,
                                                   stream);
              }
              if (!is_ok(status)) return status;
            }
          }
        }
      }
      return status;
    }
  };

  namespace {
    // One configuration of the grids: band, history and evaluation.
    struct GridConfig {
      double k_cap_rad_m = 0.0;
      double history_s = 0.0;
      bool frozen = false;
      double frozen_time_s = 0.0;  // after the time origin
      WakeRegion region{};
    };

    // The region over every run time in the water frame.
    Box water_region(const WakeRegion& region,
                     const WakeClock& clock,
                     double first_s,
                     double last_s) {
      Box box;
      for (int axis = 0; axis < 2; ++axis) {
        const double a = -clock.current_mps[axis] * first_s, b = -clock.current_mps[axis] * last_s;
        box.min_m[axis] = region.min_m[axis] + std::min(a, b);
        box.max_m[axis] = region.max_m[axis] + std::max(a, b);
      }
      return box;
    }

    // A point list on the device for host-side evaluations (the horizon measurement).
    struct ProbePoints {
      DeviceBuffer points;  // float
      DeviceBuffer anchor;  // double
      DeviceBuffer time;    // double
      DeviceBuffer index;   // std::uint32_t
      DeviceBuffer values;  // float
      std::int64_t count = 0;
      static constexpr std::int32_t kSlots = kValueVelocityW + 1;
      // Device bytes per point: the offsets, the time index and the value slots.
      static constexpr std::size_t kBytesPerPoint =
          3 * sizeof(float) + sizeof(std::uint32_t) + kSlots * sizeof(float);

      Status upload(const std::vector<float>& offsets,
                    const double (&anchor_m)[2],
                    cudaStream_t stream) {
        count = static_cast<std::int64_t>(offsets.size() / 3);
        const std::vector<double> anchor_values{anchor_m[0], anchor_m[1], 0.0};
        Status status = queue_upload(offsets, points, stream);
        if (is_ok(status)) status = queue_upload(anchor_values, anchor, stream);
        if (is_ok(status))
          status = queue_upload(std::vector<std::uint32_t>(static_cast<std::size_t>(count), 0u),
                                index,
                                stream);
        if (is_ok(status)) status = cuda_status(cudaStreamSynchronize(stream));
        if (is_ok(status))
          status = values.allocate(static_cast<std::size_t>(count) * kSlots * sizeof(float));
        if (is_ok(status)) status = time.allocate(sizeof(double));
        return status;
      }

      // Elevation at every point at time t (after the time origin), into host eta.
      Status elevation(const KelvinField::Grids& grids,
                       double t,
                       std::vector<double>& eta,
                       cudaStream_t stream) const {
        const double stamp = t;
        PointQuery query;
        query.points_m = points.as<float>();
        query.anchor_m = anchor.as<double>();
        query.times_s = time.as<double>();
        query.time_index = index.as<std::uint32_t>();
        query.point_count = count;
        query.time_count = 1;
        query.epoch_offset_s = 0.0;
        for (int axis = 0; axis < 2; ++axis) {
          query.region_min_m[axis] = grids.region.min_m[axis];
          query.region_max_m[axis] = grids.region.max_m[axis];
        }
        Status status = cuda_status(cudaMemcpyAsync(time.as<double>(),
                                                    &stamp,
                                                    sizeof(double),
                                                    cudaMemcpyHostToDevice,
                                                    stream));
        if (is_ok(status))
          status =
              cuda_status(cudaMemsetAsync(values.as<float>(),
                                          0,
                                          static_cast<std::size_t>(count) * kSlots * sizeof(float),
                                          stream));
        if (is_ok(status))
          status = grids.evaluate(query,
                                  1u << kPairElevationW,
                                  kInfinity,
                                  values.as<float>(),
                                  kSlots,
                                  stream);
        std::vector<float> host(static_cast<std::size_t>(count) * kSlots);
        if (is_ok(status))
          status = cuda_status(cudaMemcpyAsync(host.data(),
                                               values.as<float>(),
                                               host.size() * sizeof(float),
                                               cudaMemcpyDeviceToHost,
                                               stream));
        if (is_ok(status)) status = cuda_status(cudaStreamSynchronize(stream));
        eta.resize(static_cast<std::size_t>(count));
        for (std::int64_t point = 0; point < count; ++point)
          eta[static_cast<std::size_t>(point)] =
              host[static_cast<std::size_t>(point) * kSlots + kValueElevation];
        return status;
      }
    };
  }  // namespace

  // ---- KelvinField ----

  KelvinField::KelvinField(KelvinSettings settings) : settings_(std::move(settings)) {}

  KelvinField::~KelvinField() {
    grids_.reset();
    vessels_.clear();
    if (setup_stream_ != nullptr) cudaStreamDestroy(setup_stream_);
  }

  std::uint32_t KelvinField::fields() const noexcept { return kKelvinFields; }

  namespace {
    std::string regime_of(double froude) {
      return froude < 1.0 ? "wet" : (froude < 2.5 ? "transitional" : "dry");
    }

    std::string json_strings(const std::vector<std::string>& texts) {
      std::string out = "[";
      for (std::size_t index = 0; index < texts.size(); ++index)
        out += (index > 0 ? ",\"" : "\"") + texts[index] + "\"";
      return out + "]";
    }

    // The f_drop ladder pi 2^(2-n), n = 0..6, up to the cap, with the cap first when it is
    // not on the ladder.
    std::vector<double> drop_ladder(double k_cap_rad_m) {
      std::vector<double> ladder;
      for (int n = 0; n < kFdropLadder; ++n) {
        const double k = kPi * std::exp2(2 - n);
        if (k <= k_cap_rad_m * (1.0 + 1e-12)) ladder.push_back(k);
      }
      if (ladder.empty() || std::abs(ladder.front() - k_cap_rad_m) > 1e-12 * k_cap_rad_m)
        ladder.insert(ladder.begin(), k_cap_rad_m);
      return ladder;
    }

    // Michell's R over K < cap (16 pi rho k0^2 int cosh^2 v |H|^2 dv) and f_drop at each
    // ladder k (the share of int lambda^6 |H|^2 dv over K < K_u at K >= k) of the vessel's
    // evaluated source at speed U.
    Status resistance_and_drop(const KelvinField::Vessel& vessel,
                               double k_cap_rad_m,
                               double speed_mps,
                               cudaStream_t stream,
                               double& resistance_n,
                               std::vector<std::pair<double, double>>& f_drop);
  }  // namespace

  double KelvinField::frozen_time_s() const noexcept {
    if (!settings_.frozen_epoch_gps_ns) return 0.0;
    return static_cast<double>(*settings_.frozen_epoch_gps_ns - setup_.span->epoch.gps_ns) * 1e-9 -
           time_origin_s_;
  }

  Status KelvinField::prepare(const ProducerSetup& setup) noexcept {
    setup_ = setup;
    time_origin_s_ = 0.5 * (setup.span->first_s + setup.span->last_s);
    const double first_s = setup.span->first_s - time_origin_s_;
    const double last_s = setup.span->last_s - time_origin_s_;
    const std::optional<double> known_history_s =
        settings_.history_s ? settings_.history_s : setup.max_age_s;
    if (settings_.frozen && settings_.frozen_epoch_gps_ns) {
      const double epoch_s = frozen_time_s();
      if (epoch_s > last_s + kTrackExtension_s ||
          (known_history_s && epoch_s < first_s - *known_history_s))
        return invalid(
            "curf.wake.vessels frozen_epoch_gps_ns must lie in the emission window [t_s, "
            "t_last + 0.5 s]");
    }
    if (setup_stream_ == nullptr) {
      const Status status =
          cuda_status(cudaStreamCreateWithFlags(&setup_stream_, cudaStreamNonBlocking));
      if (!is_ok(status)) return status;
    }
    try {
      vessels_.clear();
      for (const VesselTrack& track : *setup.vessels) {
        const Status status = prepare_vessel(track, known_history_s.value_or(0.0));
        if (!is_ok(status)) return status;
      }
      return success();
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory,
                     "curf.wake.vessels: Kelvin prepare allocation failed");
    } catch (...) {
      return failure(StatusCode::internal, "curf.wake.vessels: Kelvin prepare failed");
    }
  }

  Status KelvinField::prepare_vessel(const VesselTrack& track, double known_history_s) {
    const RunSpan& span = *setup_.span;
    const double first_s = span.first_s - time_origin_s_, last_s = span.last_s - time_origin_s_;
    auto vessel = std::make_unique<Vessel>();
    vessel->mesh = track.mesh;
    vessel->track = track.track;
    vessel->label = track.mesh->mesh_label();
    for (const AmplitudeScale& entry : settings_.amplitude_scales)
      if (entry.mesh_id == vessel->label) vessel->amplitude_scale = entry.scale;
    Status status = Vessel::guarded_slicing([&] {
      vessel->slicer = std::make_unique<HullSlicer>(*track.mesh);
      vessel->geometry = vessel->slicer->geometry();
    });
    if (!is_ok(status)) return status;

    // The speed at the run center, and the rule for the history known now.
    std::vector<PoseNode> center;
    status = sample_track(*track.track,
                          span.epoch,
                          time_origin_s_,
                          0.0,
                          0.0,
                          1,
                          setup_.current_mps,
                          center);
    if (!is_ok(status)) return status;
    const double speed = std::max(0.0, center[0].speed_mps);
    double reference_speed = 0.0;
    status = largest_speed(*track.track,
                           span,
                           time_origin_s_,
                           first_s - known_history_s,
                           last_s,
                           setup_.current_mps,
                           reference_speed);
    if (!is_ok(status)) return status;
    const HullGeometry& geometry = vessel->geometry;
    const RuleCounts counts = rule_counts(geometry.length_m,
                                          geometry.draft_m,
                                          reference_speed,
                                          settings_.k_cap_rad_m,
                                          settings_.refinement);
    status = vessel->ensure_source(counts, settings_.k_cap_rad_m, setup_stream_);
    if (!is_ok(status)) return status;
    double resistance = 0.0;
    std::vector<std::pair<double, double>> f_drop;
    status = resistance_and_drop(*vessel,
                                 settings_.k_cap_rad_m,
                                 speed,
                                 setup_stream_,
                                 resistance,
                                 f_drop);
    if (!is_ok(status)) return status;

    // Validity warnings: thin-ship theory's Froude range, a full hull at low Fn, where the
    // calibration overestimates most, and the transom.
    const double froude =
        geometry.length_m > 0.0 ? speed / std::sqrt(kStandardGravity * geometry.length_m) : 0.0;
    std::vector<std::string> warnings;
    if (froude < 0.2) warnings.emplace_back("Fn < 0.2");
    if (geometry.volume_from_sections)
      warnings.emplace_back(
          "hull mesh not closed or not consistently oriented: C_B from section areas");
    if (geometry.block_coefficient >= kFullHullBlockCoefficient && froude < 0.2)
      warnings.emplace_back(
          "full hull at low Fn (C_B >= 0.75): calibrated Kelvin amplitude may be about 9x "
          "measured, as on JBC");
    std::string transom = "null";
    if (geometry.has_transom) {
      const double transom_froude =
          geometry.transom_draft_m > 0.0
              ? speed / std::sqrt(kStandardGravity * geometry.transom_draft_m)
              : 0.0;
      const std::string regime = regime_of(transom_froude);
      warnings.push_back("transom: closure from 2D linear theory (" + regime + ")");
      if (regime == "wet")
        warnings.emplace_back(
            "dead-water closure longer than modeled; stern wave may be overestimated");
      transom = "{\"x_m\":" + json_number(geometry.transom_x_m) +
                ",\"beam_m\":" + json_number(geometry.transom_beam_m) +
                ",\"draft_m\":" + json_number(geometry.transom_draft_m) +
                ",\"area_m2\":" + json_number(geometry.transom_area_m2) +
                ",\"area_ratio\":" + json_number(geometry.transom_area_ratio) +
                ",\"froude\":" + json_number(transom_froude) + R"(,"regime":")" + regime + "\"}";
    }
    for (const std::string& warning : warnings)
      log(LogLevel::warning,
          "curf.wake.vessels: mesh id " + std::to_string(vessel->label) + ": " + warning);

    if (setup_.diagnostics) {
      std::vector<double> sheet_x;
      for (const SourceSheet& sheet : vessel->source.sheets) sheet_x.push_back(sheet.x_m);
      std::string drop = "[";
      for (std::size_t index = 0; index < f_drop.size(); ++index)
        drop += (index > 0 ? ",[" : "[") + json_number(f_drop[index].first) + "," +
                json_number(f_drop[index].second) + "]";
      drop += "]";
      const RuleCounts& used = vessel->counts;
      std::string record =
          std::string(kDiagnosticsPrefix) + R"({"event":"kelvin_vessel","mesh_id":)" +
          std::to_string(vessel->label) + ",\"epoch_s\":" + json_number(time_origin_s_) +
          ",\"speed_mps\":" + json_number(speed) +
          ",\"current_mps\":" + json_pair(setup_.current_mps) +
          ",\"length_m\":" + json_number(geometry.length_m) +
          ",\"beam_m\":" + json_number(geometry.beam_m) +
          ",\"draft_m\":" + json_number(geometry.draft_m) +
          ",\"block_coefficient\":" + json_number(geometry.block_coefficient) +
          ",\"froude\":" + json_number(froude) + ",\"length_beam\":" +
          json_number(geometry.beam_m > 0.0 ? geometry.length_m / geometry.beam_m : 0.0) +
          ",\"beam_draft\":" +
          json_number(geometry.draft_m > 0.0 ? geometry.beam_m / geometry.draft_m : 0.0) +
          ",\"rms_slope\":" + json_number(geometry.rms_slope) +
          ",\"max_slope\":" + json_number(geometry.max_slope) +
          ",\"bluff_share\":" + json_number(geometry.bluff_share) + ",\"transom\":" + transom +
          ",\"panels\":[" + std::to_string(used.nx) + "," + std::to_string(used.nz) +
          "],\"time_step_s\":" + json_number(reference_speed > 0.0 ? counts.time_step_s : 0.0) +
          ",\"sources\":" + std::to_string(used.nx * used.nz + vessel->source.jump_rows) +
          ",\"sheets\":" + std::to_string(vessel->source.sheets.size()) +
          ",\"sheet_x_m\":" + json_list(sheet_x) +
          ",\"closure_m\":" + json_number(closure_length(speed)) +
          ",\"k_max_rad_m\":" + json_number(settings_.k_cap_rad_m) +
          ",\"kelvin_amplitude_scale\":" + json_number(vessel->amplitude_scale) +
          ",\"wave_resistance_n\":" + json_number(resistance) + ",\"f_drop\":" + drop +
          ",\"warnings\":" + json_strings(warnings);
      if (settings_.frozen) {
        // The drift over the run: total and net turn, and the largest relative speed change
        // from the epoch's.
        constexpr std::int64_t kDriftSamples = 2001;
        std::vector<PoseNode> run, at_epoch;
        status = sample_track(*track.track,
                              span.epoch,
                              time_origin_s_,
                              first_s,
                              (last_s - first_s) / static_cast<double>(kDriftSamples - 1),
                              kDriftSamples,
                              setup_.current_mps,
                              run);
        if (is_ok(status))
          status = sample_track(*track.track,
                                span.epoch,
                                time_origin_s_,
                                frozen_time_s(),
                                0.0,
                                1,
                                setup_.current_mps,
                                at_epoch);
        if (!is_ok(status)) return status;
        double total_turn = 0.0, change = 0.0;
        const double epoch_speed = at_epoch[0].speed_mps;
        for (std::size_t index = 0; index < run.size(); ++index) {
          if (index > 0)
            total_turn += std::abs(run[index].heading_rad - run[index - 1].heading_rad);
          change = std::max(change, std::abs(run[index].speed_mps - epoch_speed));
        }
        const double net = run.back().heading_rad - run.front().heading_rad;
        const double wrapped = std::abs(net - 2.0 * kPi * std::round(net / (2.0 * kPi)));
        record += ",\"turn_total_deg\":" + json_number(total_turn * 180.0 / kPi) +
                  ",\"turn_net_deg\":" + json_number(wrapped * 180.0 / kPi) + ",\"speed_change\":" +
                  json_number(epoch_speed > 0.0 ? change / epoch_speed : 0.0);
      }
      log(LogLevel::info, record + "}");
    }
    vessels_.push_back(std::move(vessel));
    return success();
  }

  namespace {
    // The device grids of one configuration for every vessel. extra_bytes (a probe grid)
    // counts toward the device-memory estimate that admits them.
    Status build_grids(const GridConfig& config,
                       const KelvinSettings& settings,
                       const ProducerSetup& setup,
                       double time_origin_s,
                       const std::vector<std::unique_ptr<KelvinField::Vessel>>& vessels,
                       std::size_t extra_bytes,
                       KelvinField::Grids& grids,
                       cudaStream_t stream);
  }  // namespace

  Status KelvinField::reach(const Box& region, double cap_s, double& reach_s) {
    const RunSpan& span = *setup_.span;
    const double first_s = span.first_s - time_origin_s_, last_s = span.last_s - time_origin_s_;
    const double limit_s = std::min(cap_s, kReachLimit_s);
    const double chunk_s = static_cast<double>(kReachChunk) * kReachProbe_s;
    reach_s = 0.0;
    for (const std::unique_ptr<Vessel>& vessel : vessels_) {
      double low = 0.0, high = 0.0;
      vessel->body_range(0.0, low, high);
      // A source is in reach when its distance to the region is at most half its speed times
      // its age at the run's end (the group velocity of the steady wedge).
      const auto in_reach = [&](const PoseNode& node) {
        if (!(node.speed_mps > 0.0)) return false;
        const double cosine = std::cos(node.heading_rad), sine = std::sin(node.heading_rad);
        const double x = node.x_m - setup_.current_mps[0] * node.time_s;
        const double y = node.y_m - setup_.current_mps[1] * node.time_s;
        double distance = kInfinity;
        for (int sample = 0; sample <= 4; ++sample) {
          const double body = low + (high - low) * sample / 4.0;
          distance =
              std::min(distance, distance_to_box(region, x + body * cosine, y + body * sine));
        }
        return distance <= 0.5 * node.speed_mps * (last_s - node.time_s);
      };
      const auto covered = [&](double time_s) {
        std::vector<PoseNode> node;
        return is_ok(sample_track(*vessel->track,
                                  span.epoch,
                                  time_origin_s_,
                                  time_s,
                                  0.0,
                                  1,
                                  setup_.current_mps,
                                  node));
      };

      // Every track time back to the scan limit, in chunks of decreasing time; a chunk the
      // track does not fully cover is cut at the coverage edge by bisection, and the scan ends.
      double latest = 0.0;
      bool track_ended = false;
      std::optional<PoseNode> oldest_seen;
      for (std::int64_t chunk = 0; static_cast<double>(chunk) * chunk_s < limit_s; ++chunk) {
        const double newest_age = static_cast<double>(chunk) * chunk_s;
        const std::int64_t count = std::min<std::int64_t>(
            kReachChunk,
            static_cast<std::int64_t>(std::ceil((limit_s - newest_age) / kReachProbe_s)));
        const double oldest_s = first_s - newest_age - static_cast<double>(count) * kReachProbe_s;
        std::vector<PoseNode> nodes;
        bool ended = false;
        if (!is_ok(sample_track(*vessel->track,
                                span.epoch,
                                time_origin_s_,
                                oldest_s,
                                kReachProbe_s,
                                count,
                                setup_.current_mps,
                                nodes))) {
          ended = true;
          nodes.clear();
          if (covered(oldest_s + static_cast<double>(count - 1) * kReachProbe_s)) {
            std::int64_t uncovered = 0;  // node `uncovered` is not covered
            std::int64_t first_covered = count - 1;
            while (first_covered - uncovered > 1) {
              const std::int64_t middle = (uncovered + first_covered) / 2;
              if (covered(oldest_s + static_cast<double>(middle) * kReachProbe_s))
                first_covered = middle;
              else
                uncovered = middle;
            }
            const Status status =
                sample_track(*vessel->track,
                             span.epoch,
                             time_origin_s_,
                             oldest_s + static_cast<double>(first_covered) * kReachProbe_s,
                             kReachProbe_s,
                             count - first_covered,
                             setup_.current_mps,
                             nodes);
            if (!is_ok(status)) nodes.clear();
          }
        }
        for (const PoseNode& node : nodes)
          if (node.time_s < first_s && in_reach(node))
            latest = std::max(latest, first_s - node.time_s);
        if (!nodes.empty()) oldest_seen = nodes.front();
        if (!ended) continue;
        track_ended = true;
        // The track ends while its oldest source can still reach the region: the history the
        // region needs is not covered.
        if (oldest_seen && in_reach(*oldest_seen)) {
          const double missing_s = time_origin_s_ + oldest_seen->time_s - kReachProbe_s;
          const Status status =
              check_tracks({{vessel->mesh, vessel->track}}, span, missing_s, span.last_s);
          if (!is_ok(status)) return status;
          return invalid(
              "curf.wake.vessels: a vessel track does not cover the Kelvin history its "
              "sources need");
        }
        break;
      }
      // Without a cap, a source still in reach at the scan limit (a ship circling in its
      // region) leaves the reach unbounded.
      if (!(cap_s < kReachLimit_s) && !track_ended && oldest_seen && in_reach(*oldest_seen)) {
        log(LogLevel::error,
            "curf.wake.vessels: the Kelvin sources of mesh id " + std::to_string(vessel->label) +
                " stay within reach of the region for the whole scanned track; set "
                "kelvin_history_s "
                "or max_age_s");
        return invalid(
            "curf.wake.vessels reserve_samples: a vessel's Kelvin reach is unbounded (its "
            "sources stay within reach of the region); set kelvin_history_s or max_age_s (see the "
            "log for the mesh id)");
      }
      reach_s = std::max(reach_s, std::min(latest, cap_s));
    }
    return success();
  }

  Status KelvinField::measure_horizon(const WakeRegion& region,
                                      double cap_s,
                                      double start_s,
                                      Horizon& out) {
    // T_H: double from the start until the elevation added by the next doubling is <= 0.5 % of
    // the region's energy (or <= 1 mm rms) at t_first, the center and t_last.
    const RunSpan& span = *setup_.span;
    const double first_s = span.first_s - time_origin_s_, last_s = span.last_s - time_origin_s_;
    std::vector<VesselTrack> tracks;
    tracks.reserve(vessels_.size());
    for (const std::unique_ptr<Vessel>& vessel : vessels_)
      tracks.push_back({vessel->mesh, vessel->track});
    const double times[3] = {first_s, 0.5 * (first_s + last_s), last_s};
    double history = start_s;
    std::vector<std::vector<double>> shorter;
    double shorter_band = -1.0;
    for (int doubling = 0;; ++doubling) {
      if (2.0 * history > cap_s) {  // the cap stops the doubling: the horizon is the cap
        out.horizon_s = cap_s;
        out.capped = true;
        return success();
      }
      if (doubling >= kMaxDoublings) {
        out.horizon_s = history;
        out.capped = true;
        return success();
      }
      Status status = check_tracks(tracks, span, span.first_s - 2.0 * history, span.last_s);
      if (!is_ok(status)) return status;
      double fastest = 0.0;
      for (const std::unique_ptr<Vessel>& vessel : vessels_) {
        double speed = 0.0;
        status = largest_speed(*vessel->track,
                               span,
                               time_origin_s_,
                               first_s - history,
                               last_s,
                               setup_.current_mps,
                               speed);
        if (!is_ok(status)) return status;
        fastest = std::max(fastest, speed);
      }
      const double band = fastest > 0.0 ? std::min(settings_.k_cap_rad_m,
                                                   4.0 * kStandardGravity / (fastest * fastest))
                                        : settings_.k_cap_rad_m;
      // The measurement grid of the region at spacing pi / k_H.
      const double spacing = kPi / band;
      const std::int64_t columns =
          static_cast<std::int64_t>(std::floor((region.max_m[0] - region.min_m[0]) / spacing)) + 1;
      const std::int64_t rows =
          static_cast<std::int64_t>(std::floor((region.max_m[1] - region.min_m[1]) / spacing)) + 1;
      std::vector<float> offsets;
      offsets.reserve(static_cast<std::size_t>(3 * columns * rows));
      for (std::int64_t row = 0; row < rows; ++row)
        for (std::int64_t column = 0; column < columns; ++column)
          offsets.insert(offsets.end(),
                         {static_cast<float>(static_cast<double>(column) * spacing),
                          static_cast<float>(static_cast<double>(row) * spacing),
                          0.0f});
      const std::size_t probe_bytes =
          static_cast<std::size_t>(columns * rows) * ProbePoints::kBytesPerPoint;
      ProbePoints probe;
      const auto measure = [&](double length_s, std::vector<std::vector<double>>& eta) -> Status {
        GridConfig config;
        config.k_cap_rad_m = band;
        config.history_s = length_s;
        config.region = region;
        Grids grids;
        Status built = build_grids(config,
                                   settings_,
                                   setup_,
                                   time_origin_s_,
                                   vessels_,
                                   probe_bytes,
                                   grids,
                                   setup_stream_);
        if (is_ok(built) && probe.count == 0)
          built = probe.upload(offsets, region.min_m, setup_stream_);
        eta.assign(3, {});
        for (int time = 0; time < 3 && is_ok(built); ++time)
          built = probe.elevation(grids,
                                  times[time],
                                  eta[static_cast<std::size_t>(time)],
                                  setup_stream_);
        return built;
      };
      if (shorter_band != band || shorter.empty()) {
        status = measure(history, shorter);
        if (!is_ok(status)) return status;
      }
      std::vector<std::vector<double>> longer;
      status = measure(2.0 * history, longer);
      if (!is_ok(status)) return status;
      double fraction = 0.0, rms = 0.0;
      for (int time = 0; time < 3; ++time) {
        double tail = 0.0, energy = 0.0;
        const std::vector<double>& a = shorter[static_cast<std::size_t>(time)];
        const std::vector<double>& b = longer[static_cast<std::size_t>(time)];
        for (std::size_t point = 0; point < b.size(); ++point) {
          const double increment = b[point] - a[point];
          tail += increment * increment;
          energy += b[point] * b[point];
        }
        fraction = std::max(fraction, energy > 0.0 ? tail / energy : 0.0);
        rms = std::max(rms, b.empty() ? 0.0 : std::sqrt(tail / static_cast<double>(b.size())));
      }
      out.tail_fraction = fraction;
      out.tail_rms_m = rms;
      if (fraction <= kTailFractionStop || rms <= kTailRmsStop_m) {
        out.horizon_s = history;
        return success();
      }
      shorter = std::move(longer);
      shorter_band = band;
      history *= 2.0;
    }
  }

  Status KelvinField::horizon(const ProducerReservation& reservation, double& history_s) noexcept {
    if (!reservation.region.bounded)
      return invalid(
          "curf.wake.vessels reserve_samples: the Kelvin field needs a bounded region (an "
          "unknown or unbounded region is refused even with max_age_s)");
    try {
      const RunSpan& span = *setup_.span;
      const double first_s = span.first_s - time_origin_s_, last_s = span.last_s - time_origin_s_;
      const WakeRegion& region = reservation.region;
      const bool same_region = measured_.region.known && measured_.region.bounded &&
                               measured_.region.min_m[0] == region.min_m[0] &&
                               measured_.region.min_m[1] == region.min_m[1] &&
                               measured_.region.max_m[0] == region.max_m[0] &&
                               measured_.region.max_m[1] == region.max_m[1];
      const double cap = reservation.max_age_s.value_or(kInfinity);
      if (!same_region) {
        Horizon measured;
        measured.region = region;
        WakeClock clock;
        clock.current_mps[0] = setup_.current_mps[0];
        clock.current_mps[1] = setup_.current_mps[1];
        // An explicit history bounds the scan, the coverage refusal and T_K, as the cap does.
        const double scan_s = settings_.history_s ? std::min(cap, *settings_.history_s) : cap;
        Status status =
            reach(water_region(region, clock, first_s, last_s), scan_s, measured.reach_s);
        if (!is_ok(status)) return status;
        if (settings_.history_s) {
          measured.horizon_s = *settings_.history_s;
          measured.capped = cap < measured.horizon_s;
        } else {
          // With no source in reach the doubling starts where half-speed waves cross the region.
          double start = measured.reach_s;
          if (!(start > 0.0)) {
            double fastest = 0.0;
            for (const std::unique_ptr<Vessel>& vessel : vessels_) {
              double speed = 0.0;
              status = largest_speed(*vessel->track,
                                     span,
                                     time_origin_s_,
                                     first_s,
                                     last_s,
                                     setup_.current_mps,
                                     speed);
              if (!is_ok(status)) return status;
              fastest = std::max(fastest, speed);
            }
            const double diagonal =
                std::hypot(region.max_m[0] - region.min_m[0], region.max_m[1] - region.min_m[1]);
            start = fastest > 0.0 ? std::max(2.0 * diagonal / fastest, kAccumulateMargin_s)
                                  : kHorizonFloor_s;
          }
          status = measure_horizon(region, cap, start, measured);
          if (!is_ok(status)) return status;
        }
        measured_ = measured;
      }
      history_s = std::min(cap, measured_.horizon_s);
      if (measured_.capped)
        for (const std::unique_ptr<Vessel>& vessel : vessels_)
          log(LogLevel::warning,
              "curf.wake.vessels: mesh id " + std::to_string(vessel->label) +
                  ": kelvin history capped (" +
                  (std::isfinite(cap)
                       ? "max_age_s " + json_number(cap) + " s is below the measured horizon"
                       : std::string("the doubling limit was reached")) +
                  ")");
      return success();
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory,
                     "curf.wake.vessels: Kelvin horizon allocation failed");
    } catch (...) {
      return failure(StatusCode::internal, "curf.wake.vessels: Kelvin horizon failed");
    }
  }

  Status KelvinField::reserve(const ProducerReservation& reservation) noexcept {
    pending_ = false;
    pending_grids_.reset();
    const double first_s = setup_.span->first_s - time_origin_s_;
    if (settings_.frozen && frozen_time_s() < first_s - reservation.history_s)
      return invalid(
          "curf.wake.vessels frozen_epoch_gps_ns must lie in the emission window [t_s, "
          "t_last + 0.5 s]");
    const WakeRegion& region = reservation.region;
    if (grids_ && grids_->history_s == reservation.history_s &&
        grids_->region.min_m[0] == region.min_m[0] && grids_->region.min_m[1] == region.min_m[1] &&
        grids_->region.max_m[0] == region.max_m[0] && grids_->region.max_m[1] == region.max_m[1]) {
      pending_horizon_ = measured_;
      pending_ = true;  // the committed grids stay
      return success();
    }
    try {
      GridConfig config;
      config.k_cap_rad_m = settings_.k_cap_rad_m;
      config.history_s = reservation.history_s;
      config.frozen = settings_.frozen;
      config.frozen_time_s = frozen_time_s();
      config.region = region;
      auto grids = std::make_unique<Grids>();
      const Status status = build_grids(config,
                                        settings_,
                                        setup_,
                                        time_origin_s_,
                                        vessels_,
                                        0,
                                        *grids,
                                        setup_stream_);
      if (!is_ok(status)) return status;
      pending_grids_ = std::move(grids);
      pending_horizon_ = measured_;
      pending_ = true;
      return success();
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "curf.wake.vessels: Kelvin grid allocation failed");
    } catch (...) {
      return failure(StatusCode::internal, "curf.wake.vessels: Kelvin reservation failed");
    }
  }

  void KelvinField::commit() noexcept {
    if (!pending_) return;
    if (pending_grids_) grids_ = std::move(pending_grids_);
    horizon_ = pending_horizon_;
    pending_ = false;
  }

  Status KelvinField::sample(const ProducerSample& call) const noexcept {
    if (!grids_) return invalid("curf.wake.vessels sample needs reserve_samples first");
    const std::uint32_t pairs = pairs_of(call.fields);
    if (pairs == 0 || call.point_count == 0) return success();
    PointQuery query;
    query.points_m = call.points_m;
    query.anchor_m = call.anchor_m;
    query.times_s = call.times_s;
    query.time_index = call.time_index;
    query.point_count = call.point_count;
    query.time_count = call.time_count;
    query.epoch_offset_s = call.epoch_offset_s - time_origin_s_;
    for (int axis = 0; axis < 2; ++axis) {
      query.region_min_m[axis] = grids_->region.min_m[axis];
      query.region_max_m[axis] = grids_->region.max_m[axis];
    }
    return grids_->evaluate(query, pairs, call.k_max_rad_m, call.values, kValueSlots, call.stream);
  }

  std::string KelvinField::reservation_record() const {
    const double history = grids_ ? grids_->history_s : 0.0;
    const double span_s[2] = {setup_.span->first_s - history, setup_.span->last_s};
    std::string panels = "[", steps = "[";
    if (grids_)
      for (std::size_t index = 0; index < grids_->vessels.size(); ++index) {
        const VesselGrids& vessel = grids_->vessels[index];
        panels += (index > 0 ? ",[" : "[") + std::to_string(vessel.counts.nx) + "," +
                  std::to_string(vessel.counts.nz) + "]";
        steps += (index > 0 ? "," : "") + json_number(vessel.step_s);
      }
    return ",\"kelvin_reach_s\":" + json_number(horizon_.reach_s) +
           ",\"kelvin_horizon_s\":" + json_number(horizon_.horizon_s) +
           ",\"kelvin_tail_fraction\":" +
           (horizon_.tail_fraction ? json_number(*horizon_.tail_fraction) : std::string("null")) +
           ",\"kelvin_tail_rms_m\":" +
           (horizon_.tail_rms_m ? json_number(*horizon_.tail_rms_m) : std::string("null")) +
           ",\"kelvin_horizon_capped\":" + (horizon_.capped ? "true" : "false") +
           ",\"history_span_s\":" + json_pair(span_s) + ",\"kelvin_panels\":" + panels +
           "],\"kelvin_time_step_s\":" + steps +
           "],\"kelvin_device_bytes\":" + std::to_string(grids_ ? grids_->device_bytes : 0);
  }

  namespace {
    Status resistance_and_drop(const KelvinField::Vessel& vessel,
                               double k_cap_rad_m,
                               double speed_mps,
                               cudaStream_t stream,
                               double& resistance_n,
                               std::vector<std::pair<double, double>>& f_drop) {
      const std::vector<double> ladder = drop_ladder(k_cap_rad_m);
      resistance_n = 0.0;
      f_drop.clear();
      for (const double k : ladder) f_drop.emplace_back(k, 0.0);
      if (!(speed_mps > 0.0) || !vessel.table) return success();
      const double k0 = kStandardGravity / (speed_mps * speed_mps);
      double low = 0.0, high = 0.0;
      vessel.body_range(speed_mps, low, high);
      const double extent = high - low;
      const auto v_of = [&](double k) { return k > k0 ? std::acosh(std::sqrt(k / k0)) : 0.0; };
      std::vector<double> v, weight;
      add_panels(0.0,
                 v_of(k_cap_rad_m),
                 k0 * extent * (std::cosh(v_of(k_cap_rad_m)) - 1.0),
                 v,
                 weight);
      const std::size_t resistance_nodes = v.size();
      // f_drop's nodes run to K_u with a panel break at every ladder k.
      std::vector<double> breaks{0.0, v_of(kBreakingWavenumber)};
      for (const double k : ladder)
        if (k < kBreakingWavenumber) breaks.push_back(v_of(k));
      std::sort(breaks.begin(), breaks.end());
      for (std::size_t index = 0; index + 1 < breaks.size(); ++index)
        add_panels(breaks[index],
                   breaks[index + 1],
                   k0 * extent * (std::cosh(breaks[index + 1]) - std::cosh(breaks[index])),
                   v,
                   weight);
      std::vector<double> kappa(v.size()), q(v.size()), values;
      for (std::size_t index = 0; index < v.size(); ++index) {
        const double lambda = std::cosh(v[index]);
        kappa[index] = lambda * lambda * k0;
        q[index] = lambda * k0;
      }
      const Status status = vessel.device_source->evaluate(kappa,
                                                           q,
                                                           speed_mps,
                                                           closure_length(speed_mps),
                                                           values,
                                                           stream);
      if (!is_ok(status)) return status;
      double total_slope = 0.0;
      std::vector<double> slope_weight(v.size(), 0.0);
      for (std::size_t index = 0; index < v.size(); ++index) {
        const double lambda = std::cosh(v[index]);
        const double squared =
            values[2 * index] * values[2 * index] + values[2 * index + 1] * values[2 * index + 1];
        if (index < resistance_nodes) {
          resistance_n += weight[index] * lambda * lambda * squared;
        } else {
          slope_weight[index] = weight[index] * std::pow(lambda, 6) * squared;
          total_slope += slope_weight[index];
        }
      }
      resistance_n *= 16.0 * kPi * kWaterDensity * k0 * k0;
      for (auto& [k, fraction] : f_drop) {
        double dropped = 0.0;
        const double v_k = v_of(k);
        for (std::size_t index = resistance_nodes; index < v.size(); ++index)
          if (v[index] >= v_k) dropped += slope_weight[index];
        fraction = total_slope > 0.0 ? dropped / total_slope : 0.0;
      }
      return success();
    }

    // One vessel's host plan of one configuration.
    struct VesselPlan {
      bool active = false;
      double step_s = 0.0;
      double unrefined_step_s = 0.0;
      double reference_speed_mps = 0.0;
      std::vector<PoseNode> lattice;
      PlanInputs inputs{};
      std::vector<LevelPlan> levels;
    };

    // The track lattice at half the step, from t_s to just past the run when the track allows
    // (frozen sample times), else up to its end.
    Status sample_lattice(const KelvinField::Vessel& vessel,
                          const ProducerSetup& setup,
                          double time_origin_s,
                          const WakeClock& clock,
                          double spacing_s,
                          std::vector<PoseNode>& lattice) {
      const auto run_nodes = static_cast<std::int64_t>(
          std::floor((clock.emission_end_s - clock.emission_start_s) / spacing_s));
      const auto extended_nodes = static_cast<std::int64_t>(std::floor(
          (clock.emission_end_s + kTrackExtension_s - clock.emission_start_s) / spacing_s));
      Status status = success();
      for (const std::int64_t count : {extended_nodes + 2, run_nodes + 2, run_nodes + 1}) {
        status = sample_track(*vessel.track,
                              setup.span->epoch,
                              time_origin_s,
                              clock.emission_start_s,
                              spacing_s,
                              count,
                              setup.current_mps,
                              lattice);
        if (is_ok(status)) break;
      }
      return status;
    }

    // Device bytes of the planned grids: per level P+ and Q (FP64), the frozen spectrum, the
    // steps and the deconvolution factors; per vessel the pose table; shared, the time
    // spectrum, the fine grid and an FFT work area of the same size.
    std::size_t estimate_bytes(const std::vector<VesselPlan>& plans, bool frozen) {
      std::size_t bytes = 0, largest_modes = 0, largest_fine = 0;
      for (const VesselPlan& plan : plans) {
        if (!plan.active) continue;
        bytes += plan.lattice.size() * sizeof(PoseNode);
        for (const LevelPlan& level : plan.levels) {
          const auto modes = static_cast<std::size_t>(level_modes(level.modes[0], level.modes[1]));
          const std::size_t fine =
              static_cast<std::size_t>(level.fine[0]) * static_cast<std::size_t>(level.fine[1]);
          bytes += modes * 2 * sizeof(double2) + (frozen ? modes * sizeof(TimeSpectrum) : 0);
          bytes += static_cast<std::size_t>(level.step_count) * sizeof(HistoryStep);
          bytes +=
              static_cast<std::size_t>(2 * (level.modes[0] + level.modes[1]) + 2) * sizeof(float);
          largest_modes = std::max(largest_modes, modes);
          largest_fine = std::max(largest_fine, fine);
        }
      }
      return bytes + largest_modes * sizeof(TimeSpectrum) + 2 * largest_fine * sizeof(float2);
    }

    // One planned level's device buffers, with P+ and Q of the steps before the run.
    Status build_level(const PlanInputs& inputs,
                       const LevelPlan& plan,
                       const KochinTableView& table,
                       cudaStream_t stream,
                       LevelState& level) {
      level.plan = plan;
      LevelView& view = level.view;
      view.modes_x = plan.modes[0];
      view.modes_y = plan.modes[1];
      view.dk_x = 2.0 * kPi / plan.period_m[0];
      view.dk_y = 2.0 * kPi / plan.period_m[1];
      view.support_low = static_cast<float>(plan.support_low);
      view.support_high = static_cast<float>(plan.support_high);
      view.lower_split = static_cast<float>(plan.lower_split);
      view.upper_split = static_cast<float>(plan.upper_split);
      view.fine_x = plan.fine[0];
      view.fine_y = plan.fine[1];
      view.spacing_x = plan.period_m[0] / plan.fine[0];
      view.spacing_y = plan.period_m[1] / plan.fine[1];
      view.origin_x = plan.origin_m[0];
      view.origin_y = plan.origin_m[1];
      view.step_count = plan.step_count;
      view.accumulated_steps = plan.accumulated_steps;
      view.first_edge_s = inputs.clock.emission_start_s + plan.first_step * plan.step_s;
      view.step_s = plan.step_s;
      std::vector<float> deconvolve_x(2 * static_cast<std::size_t>(plan.modes[0]) + 1),
          deconvolve_y(2 * static_cast<std::size_t>(plan.modes[1]) + 1);
      for (std::int32_t index = -plan.modes[0], slot = 0; index <= plan.modes[0]; ++index, ++slot)
        deconvolve_x[static_cast<std::size_t>(slot)] =
            static_cast<float>(deconvolution_factor(index * view.dk_x, view.spacing_x));
      for (std::int32_t index = -plan.modes[1], slot = 0; index <= plan.modes[1]; ++index, ++slot)
        deconvolve_y[static_cast<std::size_t>(slot)] =
            static_cast<float>(deconvolution_factor(index * view.dk_y, view.spacing_y));
      Status status = queue_upload(level_steps(inputs, plan), level.steps, stream);
      if (is_ok(status)) status = queue_upload(deconvolve_x, level.deconvolve_x, stream);
      if (is_ok(status)) status = queue_upload(deconvolve_y, level.deconvolve_y, stream);
      if (is_ok(status)) status = cuda_status(cudaStreamSynchronize(stream));
      const auto modes = static_cast<std::size_t>(level_modes(view.modes_x, view.modes_y));
      if (is_ok(status)) status = level.plus.allocate_zeroed(modes * sizeof(double2), stream);
      if (is_ok(status)) status = level.total.allocate_zeroed(modes * sizeof(double2), stream);
      if (!is_ok(status)) return status;
      view.steps = level.steps.as<HistoryStep>();
      view.deconvolve_x = level.deconvolve_x.as<float>();
      view.deconvolve_y = level.deconvolve_y.as<float>();
      for (std::int32_t first = 0; first < view.accumulated_steps && is_ok(status);
           first += kAccumulateChunk) {
        status = accumulate_history(view,
                                    table,
                                    first,
                                    std::min(view.accumulated_steps, first + kAccumulateChunk),
                                    level.plus.as<double2>(),
                                    level.total.as<double2>(),
                                    stream);
        if (is_ok(status)) status = cuda_status(cudaStreamSynchronize(stream));
      }
      return status;
    }

    Status build_grids(const GridConfig& config,
                       const KelvinSettings& settings,
                       const ProducerSetup& setup,
                       double time_origin_s,
                       const std::vector<std::unique_ptr<KelvinField::Vessel>>& vessels,
                       std::size_t extra_bytes,
                       KelvinField::Grids& grids,
                       cudaStream_t stream) {
      const RunSpan& span = *setup.span;
      const double first_s = span.first_s - time_origin_s, last_s = span.last_s - time_origin_s;
      grids.frozen = config.frozen;
      grids.region = config.region;
      grids.history_s = config.history_s;
      grids.clock.emission_start_s = first_s - config.history_s;
      grids.clock.emission_end_s = last_s;
      grids.clock.current_mps[0] = setup.current_mps[0];
      grids.clock.current_mps[1] = setup.current_mps[1];
      const WakeClock& clock = grids.clock;
      const Box region = water_region(config.region, clock, first_s, last_s);

      // Plan every vessel on the host first, so the device memory is known before allocating.
      std::vector<VesselPlan> plans(vessels.size());
      for (std::size_t index = 0; index < vessels.size(); ++index) {
        KelvinField::Vessel& vessel = *vessels[index];
        VesselPlan& plan = plans[index];
        Status status = largest_speed(*vessel.track,
                                      span,
                                      time_origin_s,
                                      clock.emission_start_s,
                                      last_s,
                                      setup.current_mps,
                                      plan.reference_speed_mps);
        if (!is_ok(status)) return status;
        if (!(plan.reference_speed_mps > 0.0)) continue;
        const HullGeometry& geometry = vessel.geometry;
        status = vessel.ensure_source(rule_counts(geometry.length_m,
                                                  geometry.draft_m,
                                                  plan.reference_speed_mps,
                                                  settings.k_cap_rad_m,
                                                  settings.refinement),
                                      settings.k_cap_rad_m,
                                      stream);
        if (!is_ok(status)) return status;
        if (!vessel.table) continue;
        plan.active = true;
        plan.unrefined_step_s = rule_time_step(config.k_cap_rad_m, plan.reference_speed_mps);
        plan.step_s = plan.unrefined_step_s / std::exp2(settings.refinement.t);
        status =
            sample_lattice(vessel, setup, time_origin_s, clock, 0.5 * plan.step_s, plan.lattice);
        if (!is_ok(status)) return status;
        PlanInputs& inputs = plan.inputs;
        inputs.k_cap_rad_m = config.k_cap_rad_m;
        inputs.step_s = plan.step_s;
        inputs.unrefined_step_s = plan.unrefined_step_s;
        inputs.reference_speed_mps = plan.reference_speed_mps;
        inputs.max_speed_mps = plan.reference_speed_mps;
        inputs.clock = clock;
        inputs.accumulate_until_s = first_s - kAccumulateMargin_s;
        inputs.region = region;
        vessel.body_range(plan.reference_speed_mps, inputs.body_x_min_m, inputs.body_x_max_m);
        inputs.lattice = &plan.lattice;
        plan.levels = plan_levels(inputs);
      }

      // Admission: the planned grids must fit in the device memory free now.
      grids.device_bytes = estimate_bytes(plans, config.frozen) + extra_bytes;
      std::size_t free_bytes = 0, total_bytes = 0;
      Status status = cuda_status(cudaMemGetInfo(&free_bytes, &total_bytes));
      if (!is_ok(status)) return status;
      if (static_cast<double>(grids.device_bytes) >
          kDeviceMemoryShare * static_cast<double>(free_bytes)) {
        log(LogLevel::error,
            "curf.wake.vessels: the Kelvin grids of region [" +
                json_number(config.region.min_m[0]) + ", " + json_number(config.region.max_m[0]) +
                "] x [" + json_number(config.region.min_m[1]) + ", " +
                json_number(config.region.max_m[1]) + "] m, band " +
                json_number(config.k_cap_rad_m) + " rad/m and history " +
                json_number(config.history_s) + " s need " + std::to_string(grids.device_bytes) +
                " device bytes; " + std::to_string(free_bytes) + " are free");
        return invalid(
            "curf.wake.vessels reserve_samples: the Kelvin grids for this region and "
            "kelvin_k_max_rad_m need more device memory than is free; shrink the region or lower "
            "kelvin_k_max_rad_m (the log gives the bytes)");
      }

      for (std::size_t index = 0; index < vessels.size(); ++index) {
        const KelvinField::Vessel& vessel = *vessels[index];
        const VesselPlan& plan = plans[index];
        VesselGrids out;
        if (!plan.active) {
          grids.vessels.push_back(std::move(out));
          continue;
        }
        out.table_owner = vessel.table;
        out.table = vessel.table->view();
        out.counts = vessel.counts;
        out.step_s = plan.step_s;
        for (const LevelPlan& level_plan : plan.levels) {
          LevelState level;
          status = build_level(plan.inputs, level_plan, out.table, stream, level);
          if (!is_ok(status)) return status;
          out.levels.push_back(std::move(level));
        }
        status = queue_upload(plan.lattice, out.poses, stream);
        if (is_ok(status)) status = cuda_status(cudaStreamSynchronize(stream));
        if (!is_ok(status)) return status;
        out.pose_view = PoseTableView{out.poses.as<PoseNode>(),
                                      static_cast<std::int32_t>(plan.lattice.size()),
                                      clock.emission_start_s,
                                      0.5 * plan.step_s};
        if (config.frozen) {
          std::vector<PoseNode> epoch;
          status = sample_track(*vessel.track,
                                span.epoch,
                                time_origin_s,
                                config.frozen_time_s,
                                0.0,
                                1,
                                setup.current_mps,
                                epoch);
          if (!is_ok(status)) return status;
          out.epoch_pose =
              FrozenPose{config.frozen_time_s, epoch[0].x_m, epoch[0].y_m, epoch[0].heading_rad};
          for (LevelState& level : out.levels) {
            status = level.frozen.allocate(
                static_cast<std::size_t>(level_modes(level.view.modes_x, level.view.modes_y)) *
                sizeof(TimeSpectrum));
            if (is_ok(status))
              status = time_spectrum(level.view,
                                     out.table,
                                     out.pose_view,
                                     clock,
                                     level.plus.as<double2>(),
                                     level.total.as<double2>(),
                                     PointQuery{},
                                     0,
                                     config.frozen_time_s,
                                     level.frozen.as<TimeSpectrum>(),
                                     stream);
            if (is_ok(status)) status = cuda_status(cudaStreamSynchronize(stream));
            if (!is_ok(status)) return status;
          }
        }
        grids.vessels.push_back(std::move(out));
      }
      status = grids.make_scratch();
      if (is_ok(status)) status = cuda_status(cudaStreamSynchronize(stream));
      return status;
    }
  }  // namespace

}  // namespace curf::wake::kelvin
