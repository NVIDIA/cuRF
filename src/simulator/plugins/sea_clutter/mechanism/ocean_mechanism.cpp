// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief curf.sea_clutter.ocean on the host: settings and layout, binding the sea, the
 * prepare-time setup on a private stream, the host map of the knot cache, and each
 * block's launches (patch_kernels.hpp) between one sink reservation and its submit. The look is
 * monostatic from each row's TX position; the receive position of a block row is assumed to be
 * the same (small bistatic angle).
 */
#include "mechanism/ocean_mechanism.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <curf/contracts/validation.hpp>
#include <curf/core/constants.hpp>
#include <curf/core/diagnostics.hpp>
#include <curf/core/rng.hpp>
#include <curf/simulator/runtime/stage_io.hpp>
#include <limits>
#include <new>
#include <string_view>
#include <vector>

#include "mechanism/ocean_schema.hpp"
#include "mechanism/patch_kernels.hpp"

namespace curf::sea_clutter {
  namespace {
    constexpr std::uint32_t kMechanismId = 1;

    // The default pool holds the 1e-9 binomial tail at this breaking fraction (above
    // q = K q_T of every validated sea state, at most 0.27), so it does not depend on the sea's
    // wind, which capacity() cannot read; overflow is counted.
    constexpr double kPoolDesignFraction = 0.3;
    constexpr double kPoolOverflowProbability = 1e-9;
    constexpr double kCarrierTolerance = 0.01;  // TX carrier against frequency_hz
    constexpr double kJoinK_rad_m = kTwoPi;     // the sea's bands end here; B_K's begin

    // The columns of one band's spectral_moments (interfaces.hpp), f64 [kMomentCount].
    constexpr int kMomentSlopeAlong = 0;
    constexpr int kMomentSlopeAcross = 1;
    constexpr int kMomentVelocity = 2;  // along, across and vertical orbital velocity
    constexpr int kMomentVerticalVelocity = 4;
    constexpr int kMomentCount = 6;

    constexpr std::uint64_t kSpeckleNamespace = 0xca2fb4baa48c59c5ULL;
    constexpr std::uint64_t kBreakerNamespace = 0x20d5d65117dba972ULL;

    // The smallest c with P(Bin(n, q) > c) <= tail_probability.
    std::int64_t binomial_capacity(std::int64_t n, double q, double tail_probability) noexcept {
      if (n <= 0 || !(q > 0.0)) return 0;
      if (q >= 1.0) return n;
      const double log_q = std::log(q);
      const double log_r = std::log1p(-q);
      const double total = std::lgamma(static_cast<double>(n) + 1.0);
      const auto log_pmf = [&](std::int64_t k) {
        return total - std::lgamma(static_cast<double>(k) + 1.0) -
               std::lgamma(static_cast<double>(n - k) + 1.0) + static_cast<double>(k) * log_q +
               static_cast<double>(n - k) * log_r;
      };
      auto top = static_cast<std::int64_t>(std::floor(static_cast<double>(n + 1) * q));
      while (top < n && log_pmf(top) > std::log(tail_probability) - 60.0) ++top;
      double tail = 0.0;  // P(K > c), accumulated from the top
      for (std::int64_t c = top; c >= 0; --c) {
        if (c < top) tail += std::exp(log_pmf(c + 1));
        if (tail > tail_probability) return c + 1;
      }
      return 0;
    }

    bool finite(double value) noexcept { return std::isfinite(value); }

    // n_x = ceil(E_x / spacing), patch p = i_y n_x + i_x; carriers 3 N_p + pool.
    Status plan_layout(const OceanSettings& settings, OceanLayout& out) noexcept {
      const double frequency_hz = settings.frequency_hz;
      if (!finite(frequency_hz) || frequency_hz < 4e9 || frequency_hz >= 12e9)
        return invalid("sea clutter frequency_hz must be in C band [4, 8) or X band [8, 12) GHz");
      if (!finite(settings.origin_m[0]) || !finite(settings.origin_m[1]))
        return invalid("sea clutter region origin_m must be finite");
      if (!(settings.extent_m[0] > 0.0) || !(settings.extent_m[1] > 0.0) ||
          !finite(settings.extent_m[0]) || !finite(settings.extent_m[1]))
        return invalid("sea clutter region extent_m must be positive and finite");
      if (!(settings.spacing_m > 0.0) || !finite(settings.spacing_m))
        return invalid("sea clutter patch_spacing_m must be positive and finite");
      if (curf::kPi / settings.spacing_m > kJoinK_rad_m)
        return invalid("sea clutter patch_spacing_m must be at least 0.5 m (pi / spacing <= 2 pi)");

      const double nx = std::ceil(settings.extent_m[0] / settings.spacing_m);
      const double ny = std::ceil(settings.extent_m[1] / settings.spacing_m);
      const auto limit = static_cast<double>(std::numeric_limits<std::int32_t>::max());
      if (nx * ny * kCarriersPerPatch > limit)
        return invalid("sea clutter region holds too many patches for one carrier header");
      OceanLayout layout{};
      layout.nx = static_cast<std::int32_t>(nx);
      layout.ny = static_cast<std::int32_t>(ny);
      layout.patches = static_cast<std::int64_t>(layout.nx) * layout.ny;
      std::int64_t pool = settings.pool_capacity;
      if (pool < 0)
        pool =
            settings.breaking
                ? binomial_capacity(layout.patches, kPoolDesignFraction, kPoolOverflowProbability)
                : 0;
      if (pool > layout.patches)
        return invalid("sea clutter breaker_pool_capacity must not exceed the patch count");
      layout.pool = static_cast<std::int32_t>(pool);
      layout.carriers = kCarriersPerPatch * layout.patches + layout.pool;
      if (layout.carriers > std::numeric_limits<std::int32_t>::max())
        return invalid("sea clutter carriers per TX row exceed one carrier header");
      out = layout;
      return success();
    }

    TensorView device_view(void* data,
                           DType dtype,
                           std::int32_t device,
                           std::int64_t first,
                           std::int64_t second = -1) noexcept {
      TensorView view{};
      view.data = data;
      view.dtype = dtype;
      view.device = Device::cuda;
      view.device_id = device;
      view.rank = second < 0 ? 1 : 2;
      view.shape[0] = first;
      if (second >= 0) view.shape[1] = second;
      return view;
    }

    bool has_rows(const TensorView& view, DType dtype, std::int32_t rows) noexcept {
      return view.data != nullptr && view.dtype == dtype && view.rank >= 1 && view.shape[0] >= rows;
    }

    // The number of distinct breaker slots among the block's rows, from the host TxTime rows
    // with the device's arithmetic (patch_kernels.hpp).
    std::int32_t distinct_slots(const PulseBlock& pulse, std::int32_t rows) noexcept {
      const auto* times_s = static_cast<const double*>(pulse.tx.TxTime.data);
      const std::int64_t epoch_ns = pulse.header.epoch.gps_ns;
      const auto slot_of = [&](std::int32_t row) {
        return breaker_slot(gps_time_ns(epoch_ns, times_s[row]));
      };
      std::int32_t count = 0;
      bool ascending = true;
      std::int64_t previous = 0;
      for (std::int32_t row = 0; row < rows; ++row) {
        const std::int64_t slot = slot_of(row);
        if (row > 0 && slot < previous) ascending = false;
        if (row == 0 || slot != previous) ++count;
        previous = slot;
      }
      if (ascending) return count;
      count = 0;
      for (std::int32_t row = 0; row < rows; ++row) {
        bool first = true;
        for (std::int32_t earlier = 0; earlier < row && first; ++earlier)
          first = slot_of(earlier) != slot_of(row);
        count += first ? 1 : 0;
      }
      return count;
    }

    // Whether a TX row is a look-back row, one that is not the nominal transmission of any
    // of the block's windows (data.hpp: tx_count includes look-back transmissions from earlier
    // blocks). The per-patch recursions advance in pulse order and would see such rows twice.
    // Host rows only; the cursor makes the usual in-order T = W block linear.
    bool has_lookback(const PulseBlock& pulse, std::int32_t rows) noexcept {
      const std::int32_t windows = pulse.header.window_count;
      const auto* ids = static_cast<const std::int64_t*>(pulse.tx.transmission_id.data);
      const auto* nominal = static_cast<const std::int64_t*>(pulse.windows.NominalTx.data);
      std::int32_t cursor = 0;
      for (std::int32_t row = 0; row < rows; ++row) {
        bool found = false;
        for (std::int32_t step = 0; step < windows && !found; ++step) {
          const std::int32_t window = (cursor + step) % windows;
          if (nominal[window] == ids[row]) {
            found = true;
            cursor = window + 1 == windows ? 0 : window + 1;
          }
        }
        if (!found) return true;
      }
      return false;
    }

    // The knot cache holds a block of max_block_rows pulses at most dt apart, within two
    // breaker slots, in one group: its stencils' knots (rows + 3) and two slot starts.
    std::int32_t knot_cache_slots(std::int64_t max_block_rows) noexcept {
      return static_cast<std::int32_t>(
          std::clamp<std::int64_t>(max_block_rows + 5, 8, kMaxKnotSlots));
    }

    // The 2^a 5^b ns (a, b <= 9) that divide 1 s.
    std::int64_t largest_second_divisor_ns(double limit_ns) noexcept {
      std::int64_t best = 1;
      std::int64_t two = 1;
      for (int a = 0; a <= 9; ++a, two *= 2) {
        std::int64_t value = two;
        for (int b = 0; b <= 9; ++b, value *= 5)
          if (static_cast<double>(value) <= limit_ns && value > best) best = value;
      }
      return best;
    }

    std::int64_t floor_divide(std::int64_t value, std::int64_t divisor) noexcept {
      std::int64_t quotient = value / divisor;
      if (value % divisor < 0) --quotient;
      return quotient;
    }

    constexpr std::int64_t kNoKnot = std::numeric_limits<std::int64_t>::min();

    // Byte offsets of the persistent device storage, each 256-byte aligned; the knot cache of
    // knot_slots slots (none with exact sampling) after the per-patch state.
    struct StorageLayout {
      std::size_t anchor, moments, statistics, wind_point, wind_time, wind_index, wind, speckle,
          bragg_phase, modulation, divergence, previous_ns, has_previous, diagnostics, knot_points,
          knot_index, knot_times, knots, bytes{0};

      StorageLayout(std::int64_t patches, std::int32_t knot_slots, std::int32_t columns) noexcept {
        const auto count = static_cast<std::size_t>(patches);
        const auto slots = static_cast<std::size_t>(knot_slots);
        const std::size_t knot_patches = slots > 0 ? count : 0;
        const auto reserve = [this](std::size_t size) {
          const std::size_t offset = bytes;
          bytes += (size + 255) / 256 * 256;
          return offset;
        };
        anchor = reserve(3 * sizeof(double));
        moments = reserve(std::size_t{2} * kMomentCount * sizeof(double));
        statistics = reserve(sizeof(ShortWaveStatistics));
        wind_point = reserve(3 * sizeof(float));
        wind_time = reserve(sizeof(double));
        wind_index = reserve(sizeof(std::uint32_t));
        wind = reserve(2 * sizeof(float));
        speckle = reserve(std::size_t{2} * kSpeckleComponents * count * sizeof(float));
        bragg_phase = reserve(2 * count * sizeof(double));
        modulation = reserve(2 * count * sizeof(double));
        divergence = reserve(count * sizeof(float));
        previous_ns = reserve(sizeof(std::int64_t));
        has_previous = reserve(sizeof(std::int32_t));
        diagnostics = reserve(kDiagnosticsCount * sizeof(unsigned long long));
        knot_points = reserve(3 * knot_patches * sizeof(float));
        knot_index = reserve(knot_patches * sizeof(std::uint32_t));
        knot_times = reserve(slots * sizeof(double));
        knots = reserve(slots * count * static_cast<std::size_t>(columns) * sizeof(float));
      }
    };

    // One row or breaker slot start of a block: the fields row it fills, its knot k
    // (t in [t_k, t_k+1)) and s = (t - t_k) / dt.
    struct KnotEntry {
      std::int32_t destination;
      std::int64_t knot;
      double fraction;
    };

    // The knots an entry needs: k at s = 0 (bitwise the knot), else k-1..k+2.
    int stencil(const KnotEntry& entry, std::int64_t (&out)[kStencilKnots]) noexcept {
      if (entry.fraction == 0.0) {
        out[0] = entry.knot;
        return 1;
      }
      for (int index = 0; index < kStencilKnots; ++index) out[index] = entry.knot - 1 + index;
      return kStencilKnots;
    }

    bool holds(const std::vector<std::int64_t>& knots, std::int64_t knot) noexcept {
      return std::find(knots.begin(), knots.end(), knot) != knots.end();
    }

    template <typename T>
    T* at(void* storage, std::size_t offset) noexcept {
      return reinterpret_cast<T*>(static_cast<char*>(storage) + offset);
    }
  }  // namespace

  struct OceanMechanism::DeviceState {
    double* anchor;
    double* resolved_moments;      // [0, pi / spacing)
    double* intermediate_moments;  // [pi / spacing, join)
    ShortWaveStatistics* statistics;
    float* wind_point;
    double* wind_time;
    std::uint32_t* wind_index;
    float* wind;
    PatchState patches;
  };

  // The device knot cache and its host map. The host decides which knots each block needs
  // (from the host TxTime rows) and where they sit, so evaluate never reads the device. The
  // vectors are sized at prepare; evaluate only fills them within their capacity.
  struct OceanMechanism::KnotCache {
    std::int32_t slots = 0;
    float* knots = nullptr;                  // [slots][patches][columns]
    float* points = nullptr;                 // [patches][3]: the grid, relative to the anchor
    std::uint32_t* time_index = nullptr;     // [patches]: 0
    double* times = nullptr;                 // [slots]: each slot's knot time, s since epoch_ns
    std::vector<std::int64_t> knot;          // [slots]: the knot each holds, or kNoKnot
    std::vector<std::uint64_t> used;         // [slots]: the use clock at its last use
    std::vector<unsigned char> keep;         // [slots]: needed by the group being sampled
    std::vector<std::int64_t> needed;        // the group's knots, at most slots
    std::vector<KnotEntry> entries;          // the block's rows, then its slot starts
    std::vector<std::int64_t> slot_numbers;  // the block's distinct breaker slots, ascending
    std::uint64_t clock = 0;
    std::int64_t epoch_ns = 0;  // the epoch the knot times are relative to
    bool has_epoch = false;

    // The device holds nothing usable: after an error or for a new epoch.
    void forget() noexcept {
      std::fill(knot.begin(), knot.end(), kNoKnot);
      std::fill(used.begin(), used.end(), std::uint64_t{0});
      has_epoch = false;
    }

    [[nodiscard]] std::int32_t slot_of(std::int64_t wanted) const noexcept {
      for (std::int32_t slot = 0; slot < slots; ++slot)
        if (knot[slot] == wanted) return slot;
      return -1;
    }
  };

  OceanMechanism::OceanMechanism(const OceanSettings& settings, const OceanLayout& layout) noexcept
      : settings_(settings), layout_(layout) {
    // The sea sampling anchor is the region's center at z = 0.
    // The carriers are relative to the block anchor instead.
    for (int axis = 0; axis < 2; ++axis)
      anchor_m_[axis] = settings.origin_m[axis] + 0.5 * settings.extent_m[axis];
    anchor_m_[2] = 0.0;
  }

  OceanMechanism::~OceanMechanism() { release(); }

  void OceanMechanism::release() noexcept {
    if (storage_ != nullptr) cudaFree(storage_);
    storage_ = nullptr;
    scratch_ = nullptr;
    delete device_;
    device_ = nullptr;
    delete knots_;
    knots_ = nullptr;
    hulls_.reset();
  }

  PatchGrid OceanMechanism::patch_grid() const noexcept {
    return {layout_.nx,
            layout_.ny,
            layout_.patches,
            settings_.spacing_m,
            settings_.origin_m[0] + 0.5 * settings_.spacing_m - anchor_m_[0],
            settings_.origin_m[1] + 0.5 * settings_.spacing_m - anchor_m_[1]};
  }

  ModelInfo OceanMechanism::info() const noexcept { return kOceanMechanismInfo; }

  Status OceanMechanism::bind(const ModelBindings& bindings) noexcept {
    if (sea_ != nullptr || prepared_) return invalid("sea clutter mechanism is already bound");
    auto* sea = dynamic_cast<IEnvironmentModel*>(bindings.at(kSeaSlot));
    if (sea == nullptr) return invalid("sea clutter mechanism needs an IEnvironmentModel as sea");
    if ((sea->fields() & kRequiredSeaFields) != kRequiredSeaFields)
      return invalid(
          "sea clutter sea must provide elevation, slope, orbital velocity, wind, displacement, "
          "Jacobian and velocity divergence");
    const Status status = hulls_.bind(bindings, kHullsSlot);
    if (!is_ok(status)) return status;
    sea_ = sea;
    return success();
  }

  Status OceanMechanism::capacity(MechanismCapacity& out) const noexcept {
    if (sea_ == nullptr) return invalid("sea clutter mechanism is not bound");
    out = MechanismCapacity{};
    out.carriers = layout_.carriers;
    out.sub_batches = 1;
    out.amp_forms = 1u << static_cast<std::uint32_t>(AmpForm::diagonal);
    return success();
  }

  Status OceanMechanism::prepare(const RunContext& run) noexcept {
    if (sea_ == nullptr || prepared_) return invalid("sea clutter mechanism setup differs");
    if (run.device < 0) return invalid("sea clutter mechanism needs a CUDA device");

    // One allocation holds the persistent state (with the knot cache) and, after it,
    // the scratch of one block of max_block_rows rows (as many breaker slots as rows when
    // breaking); evaluate carves a block's scratch from it, which fits because slots <= rows and
    // the layout grows with both.
    const bool exact = settings_.time_step_ns == 0;
    const std::int64_t block_rows = settings_.max_block_rows;
    const std::int32_t knot_slots = exact ? 0 : knot_cache_slots(block_rows);
    // The optional fields the sea provides (the wake's and the ambient slope) are sampled with
    // the base columns; a film builds the tables' elasticity axis.
    sample_fields_ = kSampleFields | (sea_->fields() & kOptionalSampleFields);
    columns_ = sample_columns(sample_fields_);
    const StorageLayout storage(layout_.patches, knot_slots, columns_.count);
    const ScratchLayout block_scratch = scratch_layout(block_rows,
                                                       settings_.breaking ? block_rows : 0,
                                                       layout_.patches,
                                                       columns_.count,
                                                       exact);
    device_ = new (std::nothrow) DeviceState{};
    if (device_ == nullptr)
      return failure(StatusCode::out_of_memory, "sea clutter state allocation failed");
    if (!exact) {
      knots_ = new (std::nothrow) KnotCache{};
      if (knots_ == nullptr) {
        release();
        return failure(StatusCode::out_of_memory, "sea clutter state allocation failed");
      }
      try {
        const auto slots = static_cast<std::size_t>(knot_slots);
        knots_->knot.assign(slots, kNoKnot);
        knots_->used.assign(slots, 0);
        knots_->keep.assign(slots, 0);
        knots_->needed.reserve(slots);
        knots_->entries.reserve(static_cast<std::size_t>(2 * block_rows));
        knots_->slot_numbers.reserve(static_cast<std::size_t>(block_rows));
      } catch (...) {
        release();
        return failure(StatusCode::out_of_memory, "sea clutter state allocation failed");
      }
      knots_->slots = knot_slots;
    }
    Status status = cuda_status(cudaMalloc(&storage_, storage.bytes + block_scratch.bytes));
    if (!is_ok(status)) {
      release();
      return status;
    }
    scratch_ = static_cast<char*>(storage_) + storage.bytes;  // storage.bytes is 256-aligned
    DeviceState& state = *device_;
    state.anchor = at<double>(storage_, storage.anchor);
    state.resolved_moments = at<double>(storage_, storage.moments);
    state.intermediate_moments = state.resolved_moments + kMomentCount;
    state.statistics = at<ShortWaveStatistics>(storage_, storage.statistics);
    state.wind_point = at<float>(storage_, storage.wind_point);
    state.wind_time = at<double>(storage_, storage.wind_time);
    state.wind_index = at<std::uint32_t>(storage_, storage.wind_index);
    state.wind = at<float>(storage_, storage.wind);
    state.patches = {at<float>(storage_, storage.speckle),
                     at<double>(storage_, storage.bragg_phase),
                     at<double>(storage_, storage.modulation),
                     at<float>(storage_, storage.divergence),
                     at<std::int64_t>(storage_, storage.previous_ns),
                     at<std::int32_t>(storage_, storage.has_previous),
                     at<unsigned long long>(storage_, storage.diagnostics)};
    if (knots_ != nullptr) {
      knots_->points = at<float>(storage_, storage.knot_points);
      knots_->time_index = at<std::uint32_t>(storage_, storage.knot_index);
      knots_->times = at<double>(storage_, storage.knot_times);
      knots_->knots = at<float>(storage_, storage.knots);
    }

    // RunContext carries no stream: the setup runs on a private one and waits for it.
    cudaStream_t stream = nullptr;
    status = cuda_status(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    if (!is_ok(status)) {
      release();
      return status;
    }
    const ExecCtx context{stream, run.device, run.alloc, TensorView{}, RngKey{}, nullptr};
    const double cut_k = curf::kPi / settings_.spacing_m;
    const double k_radar = kTwoPi * settings_.frequency_hz / curf::kSpeedOfLight;
    const double anchor[3] = {anchor_m_[0], anchor_m_[1], anchor_m_[2]};
    const float wind_point[3] = {0.0f, 0.0f, 0.0f};
    const double wind_time = 0.0;
    const std::uint32_t wind_index = 0;
    float wind[2] = {0.0f, 0.0f};
    double moments[2 * kMomentCount] = {};  // resolved, then intermediate
    ShortWaveStatistics statistics{};
    SurfaceParameters surface{};

    status = cuda_status(cudaMemsetAsync(storage_, 0, storage.bytes, stream));
    if (is_ok(status))
      status = cuda_status(
          cudaMemcpyAsync(state.anchor, anchor, sizeof(anchor), cudaMemcpyHostToDevice, stream));
    if (is_ok(status))
      status = cuda_status(cudaMemcpyAsync(state.wind_point,
                                           wind_point,
                                           sizeof(wind_point),
                                           cudaMemcpyHostToDevice,
                                           stream));
    if (is_ok(status))
      status = cuda_status(cudaMemcpyAsync(state.wind_time,
                                           &wind_time,
                                           sizeof(wind_time),
                                           cudaMemcpyHostToDevice,
                                           stream));
    if (is_ok(status))
      status = cuda_status(cudaMemcpyAsync(state.wind_index,
                                           &wind_index,
                                           sizeof(wind_index),
                                           cudaMemcpyHostToDevice,
                                           stream));

    // The sea's sampling, which also covers the wind point below, so evaluate never reserves:
    // one knot of every patch per call, or with exact sampling one block of
    // max_block_rows rows plus, when breaking, a slot start per row.
    if (is_ok(status)) {
      const std::int64_t times = exact ? (settings_.breaking ? 2 * block_rows : block_rows) : 1;
      EnvSampleCapacity capacity{};
      capacity.max_points = times * layout_.patches;
      capacity.max_times = static_cast<std::int32_t>(times);
      capacity.fields = kRequiredSeaFields | sample_fields_;
      // Every sample point is a patch center or the wind point at the region's center: the
      // sea's displacement is a sampled column, never a query offset. The box is the patch
      // grid's outer edges (nx, ny patches from origin_m, which may reach past extent_m), half a
      // spacing outside the outermost centers; that margin also covers their f32 offsets from
      // the anchor. Only a wake reads the box (its Kelvin and film extents).
      const std::int32_t patch_counts[2] = {layout_.nx, layout_.ny};
      for (int axis = 0; axis < 2; ++axis) {
        capacity.region_min_m[axis] = settings_.origin_m[axis];
        capacity.region_max_m[axis] =
            settings_.origin_m[axis] + patch_counts[axis] * settings_.spacing_m;
      }
      // The times read past the rows' own: a row's cubic stencil reads the knots k-1..k+2 around
      // it, from up to 2 dt before to 2 dt after, with dt the given knot step or at most the
      // derived default's cap (the derived step is not known until the moments below); and with
      // breaking each breaker slot's start, up to one slot before a row, which lies on a knot
      // (dt divides 1 s) and so is read alone.
      const double knot_reach_s =
          exact ? 0.0
                : 2e-9 * static_cast<double>(settings_.time_step_ns == kDerivedTimeStep
                                                 ? kDefaultTimeStepCap_ns
                                                 : settings_.time_step_ns);
      const double slot_reach_s =
          settings_.breaking ? 1e-9 * static_cast<double>(kBreakerSlot_ns) : 0.0;
      capacity.time_before_s = std::max(knot_reach_s, slot_reach_s);
      capacity.time_after_s = knot_reach_s;
      status = sea_->reserve_samples(capacity, context);
    }
    if (is_ok(status) && knots_ != nullptr)
      status = launch_knot_points(patch_grid(), knots_->points, knots_->time_index, stream);

    // The sea's wind (one point; it is uniform) and its band moments.
    if (is_ok(status))
      status = sea_->spectral_moments(
          {0.0, cut_k},
          device_view(state.resolved_moments, DType::f64, run.device, kMomentCount),
          context);
    if (is_ok(status))
      status = sea_->spectral_moments(
          {cut_k, kJoinK_rad_m},
          device_view(state.intermediate_moments, DType::f64, run.device, kMomentCount),
          context);
    // Every sample of the sea is band limited at pi / spacing, the wind one included.
    EnvSampleOptions wind_options{};
    wind_options.k_max_rad_m = cut_k;
    if (is_ok(status))
      status = sea_->sample(kEnvWindVelocity,
                            Epoch{0},
                            device_view(state.wind_point, DType::f32, run.device, 1, 3),
                            device_view(state.anchor, DType::f64, run.device, 3),
                            device_view(state.wind_time, DType::f64, run.device, 1),
                            device_view(state.wind_index, DType::u32, run.device, 1),
                            wind_options,
                            device_view(state.wind, DType::f32, run.device, 1, 2),
                            context);
    if (is_ok(status))
      status = cuda_status(
          cudaMemcpyAsync(wind, state.wind, sizeof(wind), cudaMemcpyDeviceToHost, stream));
    if (is_ok(status))
      status = cuda_status(cudaMemcpyAsync(moments,
                                           state.resolved_moments,
                                           sizeof(moments),
                                           cudaMemcpyDeviceToHost,
                                           stream));
    if (is_ok(status)) status = cuda_status(cudaStreamSynchronize(stream));

    const double wind_speed_mps =
        std::hypot(static_cast<double>(wind[0]), static_cast<double>(wind[1]));
    if (is_ok(status) && (!finite(wind_speed_mps) || wind_speed_mps <= 0.0))
      status = invalid("sea clutter needs a sea with a positive, finite wind");

    // The sigma0 tables (resolved [0, pi / spacing), intermediate [pi / spacing, 2 pi)) and
    // the unresolved bands' B_K statistics.
    if (is_ok(status)) {
      Sigma0Inputs inputs{};
      inputs.frequency_hz = settings_.frequency_hz;
      inputs.wind_speed_mps = wind_speed_mps;
      inputs.join_k_rad_m = kJoinK_rad_m;
      inputs.cut_k_rad_m = cut_k;
      inputs.intermediate_moments_device = state.intermediate_moments;
      inputs.resolved_moments_device = state.resolved_moments;
      inputs.elasticity_axis = (sample_fields_ & kEnvFilmElasticity) != 0 ? ElasticityAxis::adaptive
                                                                          : ElasticityAxis::none;
      status = tables_.create(inputs, stream);
    }
    if (is_ok(status))
      status =
          launch_short_wave_statistics(tables_, k_radar, kJoinK_rad_m, state.statistics, stream);
    if (is_ok(status))
      status = cuda_status(cudaMemcpyAsync(&statistics,
                                           state.statistics,
                                           sizeof(statistics),
                                           cudaMemcpyDeviceToHost,
                                           stream));
    if (is_ok(status))
      status = cuda_status(cudaMemcpyAsync(&surface,
                                           tables_.device_view().parameters,
                                           sizeof(surface),
                                           cudaMemcpyDeviceToHost,
                                           stream));
    const Status synchronized = cuda_status(cudaStreamSynchronize(stream));
    if (is_ok(status)) status = synchronized;
    if (is_ok(status)) status = tables_.elasticity_axis(elasticity_axis_);
    const Status destroyed = cuda_status(cudaStreamDestroy(stream));
    if (is_ok(status)) status = destroyed;
    if (!is_ok(status)) {
      release();
      return status;
    }

    wind_direction_rad_ = std::atan2(static_cast<double>(wind[1]), static_cast<double>(wind[0]));
    breaking_fraction_ = surface.breaking_fraction;
    breaker_speed_mps_ = statistics.breaker_speed_mps;
    const double* resolved = moments;
    const double* intermediate = moments + kMomentCount;
    resolved_slope_variance_ = resolved[kMomentSlopeAlong];
    // The resolved band's mean square frequency weighted by the vertical velocity
    // spectrum, Omega^2 = g^2 (m_0 + m_1) / m_4 (Omega^4 = g^2 k^2 in deep water); 0 when calm.
    long_wave_frequency_sq_ =
        resolved[kMomentVerticalVelocity] > 0.0
            ? curf::kStandardGravity * curf::kStandardGravity *
                  (resolved[kMomentSlopeAlong] + resolved[kMomentSlopeAcross]) /
                  resolved[kMomentVerticalVelocity]
            : 0.0;
    // The unresolved bands: the sea over [pi / spacing, 2 pi) plus B_K over [2 pi, k_r / 4).
    for (int component = 0; component < 3; ++component)
      unresolved_velocity_variance_[component] =
          intermediate[kMomentVelocity + component] + statistics.velocity_variance[component];

    // The knot step, given or from the a-priori bound on the resolved band.
    const double wavelength_m = curf::kSpeedOfLight / settings_.frequency_hz;
    const double slope_variance = resolved[kMomentSlopeAlong] + resolved[kMomentSlopeAcross];
    time_step_ns_ = settings_.time_step_ns == kDerivedTimeStep
                        ? default_sea_time_step_ns(wavelength_m, cut_k, slope_variance)
                        : settings_.time_step_ns;
    char message[256];
    std::snprintf(message,
                  sizeof(message),
                  "curf.sea_clutter.ocean: sea_time_step_s %.9g (%s; bound %.6g s at "
                  "wavelength %.6g m, k_cut %.6g rad/m, resolved slope variance %.6g)",
                  static_cast<double>(time_step_ns_) * 1e-9,
                  settings_.time_step_ns == kDerivedTimeStep ? "derived"
                  : time_step_ns_ == 0                       ? "exact sampling"
                                                             : "given",
                  sea_time_step_bound_s(wavelength_m, cut_k, slope_variance),
                  wavelength_m,
                  cut_k,
                  slope_variance);
    curf::log(LogLevel::info, message);
    status = hulls_.prepare(sea_, block_rows, layout_.patches, anchor_m_, settings_.diagnostics);
    if (!is_ok(status)) {
      release();
      return status;
    }
    prepared_ = true;
    return success();
  }

  // prepare reserved the sea's sampling for max_block_rows rows.
  Status OceanMechanism::prepare_collection(const SceneSnapshot& /*scene*/,
                                            const CollectionLookahead& lookahead,
                                            const ExecCtx& /*ctx*/) noexcept {
    if (!prepared_) return invalid("sea clutter mechanism is not prepared");
    collection_start_ns_ = lookahead.collection_start.gps_ns;
    return success();
  }

  Status OceanMechanism::evaluate(const PulseBlock& pulse,
                                  const SceneSnapshot& /*scene*/,
                                  ICarrierSink& sink,
                                  const ExecCtx& ctx) const noexcept {
    if (!prepared_) return invalid("sea clutter mechanism is not prepared");
    const std::int32_t rows = pulse.header.tx_count;
    if (rows < 0) return invalid("sea clutter block has a negative TX count");
    const PulseBlockDevice& device = pulse.device;
    const std::int32_t windows = pulse.header.window_count;
    if (device.anchor.data == nullptr || windows < 0 ||
        (rows > 0 && (!has_rows(pulse.tx.TxTime, DType::f64, rows) ||
                      !has_rows(pulse.tx.carrier_hz, DType::f64, rows) ||
                      !has_rows(pulse.tx.transmission_id, DType::i64, rows) ||
                      (windows > 0 && !has_rows(pulse.windows.NominalTx, DType::i64, windows)) ||
                      device.tx_time.data == nullptr || device.tx_pos.data == nullptr ||
                      device.transmission_id.data == nullptr)))
      return invalid("sea clutter block lacks its anchor, TX times, carriers, positions or IDs");
    if (has_lookback(pulse, rows))
      return failure(StatusCode::not_supported,
                     "sea clutter does not support look-back transmissions");

    // Every TX carrier within 1% of frequency_hz (host rows; no device read).
    const auto* carrier_hz = static_cast<const double*>(pulse.tx.carrier_hz.data);
    for (std::int32_t row = 0; row < rows; ++row)
      if (!(std::fabs(carrier_hz[row] - settings_.frequency_hz) <=
            kCarrierTolerance * settings_.frequency_hz))
        return invalid("sea clutter radar carrier differs from frequency_hz by more than 1%");
    if (rows > settings_.max_block_rows)
      return failure(StatusCode::work_limit,
                     "sea clutter block has more TX rows than max_block_rows");
    const std::int32_t slots = settings_.breaking && rows > 0 ? distinct_slots(pulse, rows) : 0;
    // The block's scratch inside the one prepare sized for max_block_rows rows.
    const bool exact = time_step_ns_ == 0;
    BlockScratch scratch =
        carve_scratch(scratch_,
                      scratch_layout(rows, slots, layout_.patches, columns_.count, exact),
                      rows,
                      slots,
                      columns_.count);

    PatchConstants constants{};
    constants.grid = patch_grid();
    constants.tables = tables_.device_view();
    constants.columns = columns_;
    constants.radar_wavenumber_rad_m = kTwoPi * settings_.frequency_hz / curf::kSpeedOfLight;
    constants.wavelength_m = curf::kSpeedOfLight / settings_.frequency_hz;
    constants.wind_direction_rad = wind_direction_rad_;
    constants.wind_unit[0] = std::cos(wind_direction_rad_);
    constants.wind_unit[1] = std::sin(wind_direction_rad_);
    constants.current_epoch_ns = pulse.header.epoch.gps_ns;
    const IEnvironmentModel* root_sea = root_environment(sea_);
    if (const auto* current = dynamic_cast<const ISeaCurrent*>(root_sea)) {
      current->surface_current_mps(constants.current_mps);
      if (const auto* waves = dynamic_cast<const IWaveComponents*>(root_sea)) {
        const Epoch sea_epoch = waves->wave_epoch();
        if (sea_epoch.gps_ns != 0) constants.current_epoch_ns = sea_epoch.gps_ns;
      }
    }
    const bool has_current = constants.current_mps[0] != 0 || constants.current_mps[1] != 0;
    const bool path_correction = has_current && (pulse.header.presence & kHasSarGroup);
    // The td phase keeps the sea epoch, so a rebuilt dwell continues its phase. The fd path
    // correction is a delay: from the sea epoch its constant part U (t0 - t_sea) would move the
    // clutter off its footprint, so it starts at the collection's first window instead.
    constants.delay_epoch_ns =
        collection_start_ns_ != 0 ? collection_start_ns_ : constants.current_epoch_ns;
    if (ctx.limits != nullptr) {
      const std::int64_t paths = layout_.carriers * rows;
      const std::int64_t bytes_per_path =
          3 * sizeof(double) + (3 + path_correction) * sizeof(float) + 2 * sizeof(c64);
      const Status limited =
          check_work_limits(*ctx.limits, layout_.carriers, paths, paths * bytes_per_path);
      if (!is_ok(limited)) return limited;
    }
    if (rows > 0 && has_current && !path_correction &&
        (!has_rows(device.carrier_hz, DType::f64, rows) ||
         device.carrier_hz.device != Device::cuda))
      return invalid("sea clutter current needs device TX carriers");
    for (int axis = 0; axis < 3; ++axis) constants.anchor_m[axis] = anchor_m_[axis];
    constants.bragg = settings_.bragg;
    constants.specular = settings_.specular;
    constants.breaking = settings_.breaking;
    constants.modulation = settings_.modulation;
    constants.speckle = settings_.speckle;
    for (int component = 0; component < 3; ++component)
      constants.unresolved_velocity_variance[component] = unresolved_velocity_variance_[component];
    constants.breaking_fraction = breaking_fraction_;
    constants.breaker_speed_mps = breaker_speed_mps_;
    constants.resolved_slope_variance = resolved_slope_variance_;
    constants.long_wave_frequency_sq = long_wave_frequency_sq_;
    constants.pool = layout_.pool;
    constants.carriers = layout_.carriers;
    constants.seed = settings_.seed;
    constants.speckle_namespace = kSpeckleNamespace;
    constants.breaker_namespace = kBreakerNamespace;

    const BlockInputs block{pulse.header.epoch.gps_ns,
                            static_cast<const double*>(device.anchor.data),
                            static_cast<const double*>(device.tx_time.data),
                            static_cast<const double*>(device.tx_pos.data),
                            static_cast<const std::int64_t*>(device.transmission_id.data),
                            static_cast<const double*>(device.carrier_hz.data)};

    // Times and slots, then the band-limited sea at every row and slot start: from the
    // knots or, with exact sampling, one sample of them all.
    Status status = launch_block_times(block, scratch, ctx.stream);
    if (is_ok(status) && !exact && rows > 0)
      status = interpolate_block(pulse, rows, slots, scratch, ctx);
    if (is_ok(status) && exact) status = launch_sample_points(constants.grid, scratch, ctx.stream);
    const std::int64_t points = static_cast<std::int64_t>(rows + slots) * layout_.patches;
    if (is_ok(status) && exact && points > 0) {
      EnvSampleOptions options{};
      options.k_max_rad_m = curf::kPi / settings_.spacing_m;
      status =
          sea_->sample(sample_fields_,
                       pulse.header.epoch,
                       device_view(scratch.points, DType::f32, ctx.device, points, 3),
                       device_view(device_->anchor, DType::f64, ctx.device, 3),
                       device_view(scratch.times, DType::f64, ctx.device, rows + slots),
                       device_view(scratch.time_index, DType::u32, ctx.device, points),
                       options,
                       device_view(scratch.fields, DType::f32, ctx.device, points, columns_.count),
                       ctx);
    }
    if (is_ok(status) && settings_.breaking)
      status = launch_breaker_slots(constants, scratch, ctx.stream);
    // The patch-rows the hulls hide, from the rows' sea samples (a block without rows
    // only clears the counts its diagnostics record reads).
    if (is_ok(status) && hulls_.present()) {
      status = hulls_.classify({pulse.header.epoch,
                                static_cast<const double*>(pulse.tx.TxTime.data),
                                rows,
                                constants.grid,
                                scratch.fields,
                                block.block_anchor,
                                block.tx_position,
                                columns_.count},
                               ctx.stream);
      scratch.hull_hidden = hulls_.hidden();
    }
    if (!is_ok(status)) return status;

    // One per_tx diagonal sub-batch.
    CarrierBatchHeader header{};
    header.contract = kCarrierBatchId;
    header.block_index = static_cast<std::uint64_t>(pulse.header.block_index);
    header.mechanism_id = kMechanismId;
    header.presence = kHasVelocity | kHasLabels;
    if (path_correction) header.presence |= kHasPathCorrection;
    header.layout = CarrierLayout::per_tx;
    header.freq_dep = FreqDep::none;
    header.end_of_block = 1;
    header.amp_form = AmpForm::diagonal;
    header.n_tx = rows;
    header.n_ch = 1;
    header.n_carriers = static_cast<std::int32_t>(layout_.carriers);
    header.sub_batch = 0;
    header.n_pol = 1;
    header.n_terms = 1;
    CarrierReservation reservation{};
    status = sink.reserve(header, {}, &reservation, ctx);
    if (!is_ok(status)) return status;

    const CarrierArrays& arrays = reservation.arrays;
    if (arrays.anchor.data == nullptr || arrays.instance_id.data == nullptr ||
        arrays.class_id.data == nullptr || arrays.bounce_order.data == nullptr ||
        (rows > 0 && ((path_correction && (arrays.internal_path.data == nullptr ||
                                           arrays.internal_path.dtype != DType::f32)) ||
                      arrays.entry_pos.data == nullptr || arrays.velocity.data == nullptr ||
                      arrays.amplitude.data == nullptr || arrays.amplitude.rank != 3 ||
                      arrays.amplitude.shape[2] != 2 || arrays.entry_pos.dtype != DType::f64)))
      status = invalid("sea clutter sink reservation lacks the diagonal carrier arrays");
    if (is_ok(status))
      status =
          launch_patch_carriers(constants, block, scratch, device_->patches, arrays, ctx.stream);
    if (is_ok(status))
      status = launch_pool_padding(constants,
                                   block.block_anchor,
                                   scratch,
                                   device_->patches,
                                   arrays,
                                   ctx.stream);
    if (!is_ok(status)) {
      const Status cancel = sink.cancel(reservation.token, ctx);
      return is_ok(cancel) ? status : cancel;
    }
    status = sink.submit(header, reservation.token, ctx);
    if (is_ok(status) && settings_.diagnostics) status = log_diagnostics(rows, ctx.stream);
    return status;
  }

  // One record per block: its TX rows, the patch-rows its hulls mask and shadow, and
  // the sigma0 tables' elasticity axis (its node count, 1 without a film, and convergence).
  // With hulls it waits for the block's classification.
  Status OceanMechanism::log_diagnostics(std::int32_t rows, cudaStream_t stream) const noexcept {
    std::uint64_t masked = 0, shadowed = 0, undetermined = 0;
    const Status status = hulls_.class_counts(stream, masked, shadowed, undetermined);
    if (!is_ok(status)) return status;
    char message[384];
    std::snprintf(message,
                  sizeof(message),
                  "sea_clutter ocean diagnostics {\"rows\":%d,\"hulls\":%zu,\"hull_masked\":%llu,"
                  "\"hull_shadowed\":%llu,\"hull_undetermined\":%llu,"
                  "\"elasticity_axis_nodes\":%d,\"elasticity_axis_converged\":%s}",
                  static_cast<int>(rows),
                  hulls_.count(),
                  static_cast<unsigned long long>(masked),
                  static_cast<unsigned long long>(shadowed),
                  static_cast<unsigned long long>(undetermined),
                  elasticity_axis_.node_count,
                  elasticity_axis_.converged ? "true" : "false");
    curf::log(LogLevel::info, message);
    return success();
  }

  // The block's entries are its rows, then its distinct breaker slot starts in ascending
  // order (the ordinals block_times_kernel gives them). Entries are taken in that order into
  // groups whose knots fit the cache; per group the missing knots get the least recently used
  // slots the group does not need, one sample() each, then the group is interpolated. A row's
  // fields depend only on its time and on its knots' values, so neither the grouping nor the
  // block split changes them.
  Status OceanMechanism::interpolate_block(const PulseBlock& pulse,
                                           std::int32_t rows,
                                           std::int32_t slots,
                                           const BlockScratch& scratch,
                                           const ExecCtx& ctx) const noexcept {
    KnotCache& cache = *knots_;
    const std::int64_t step_ns = time_step_ns_;
    const std::int64_t epoch_ns = pulse.header.epoch.gps_ns;
    if (!cache.has_epoch || cache.epoch_ns != epoch_ns) {
      cache.forget();
      cache.epoch_ns = epoch_ns;
      cache.has_epoch = true;
    }

    const auto entry_at = [step_ns](std::int32_t destination, std::int64_t time_ns) {
      const std::int64_t knot = floor_divide(time_ns, step_ns);
      return KnotEntry{
          destination,
          knot,
          static_cast<double>(time_ns - knot * step_ns) / static_cast<double>(step_ns)};
    };
    const auto* times_s = static_cast<const double*>(pulse.tx.TxTime.data);
    cache.entries.clear();
    cache.slot_numbers.clear();
    for (std::int32_t row = 0; row < rows; ++row) {
      const std::int64_t time_ns = gps_time_ns(epoch_ns, times_s[row]);
      cache.entries.push_back(entry_at(row, time_ns));
      if (slots > 0) cache.slot_numbers.push_back(breaker_slot(time_ns));
    }
    std::sort(cache.slot_numbers.begin(), cache.slot_numbers.end());
    cache.slot_numbers.erase(std::unique(cache.slot_numbers.begin(), cache.slot_numbers.end()),
                             cache.slot_numbers.end());
    const std::int32_t slot_count =
        std::min(slots, static_cast<std::int32_t>(cache.slot_numbers.size()));
    for (std::int32_t ordinal = 0; ordinal < slot_count; ++ordinal)
      cache.entries.push_back(
          entry_at(rows + ordinal, breaker_slot_start_ns(cache.slot_numbers[ordinal])));

    EnvSampleOptions options{};
    options.k_max_rad_m = curf::kPi / settings_.spacing_m;
    const std::int64_t patches = layout_.patches;
    const std::size_t knot_floats = static_cast<std::size_t>(patches) * columns_.count;

    // Sample the group's missing knots, then interpolate entries [begin, end).
    const auto flush = [&](std::size_t begin, std::size_t end) -> Status {
      for (std::int32_t slot = 0; slot < cache.slots; ++slot)
        cache.keep[slot] = holds(cache.needed, cache.knot[slot]) ? 1 : 0;
      KnotTimes times{};
      std::int32_t missing[kMaxKnotSlots];
      for (const std::int64_t knot : cache.needed) {
        if (cache.slot_of(knot) >= 0) continue;
        std::int32_t victim = -1;
        std::uint64_t victim_rank = 0;
        for (std::int32_t slot = 0; slot < cache.slots; ++slot) {
          if (cache.keep[slot]) continue;
          const std::uint64_t rank = cache.knot[slot] == kNoKnot ? 0 : cache.used[slot] + 1;
          if (victim < 0 || rank < victim_rank) {
            victim = slot;
            victim_rank = rank;
          }
        }
        if (victim < 0 || times.count >= kMaxKnotSlots)
          return failure(StatusCode::internal, "sea clutter knot cache has no free slot");
        cache.knot[victim] = knot;
        cache.keep[victim] = 1;
        times.slot[times.count] = victim;
        times.time[times.count] = static_cast<double>(knot * step_ns - epoch_ns) * 1e-9;
        missing[times.count++] = victim;
      }
      for (const std::int64_t knot : cache.needed) cache.used[cache.slot_of(knot)] = ++cache.clock;

      Status status = launch_knot_times(times, cache.times, ctx.stream);
      for (std::int32_t index = 0; index < times.count && is_ok(status); ++index) {
        const std::int32_t slot = missing[index];
        status = sea_->sample(sample_fields_,
                              Epoch{epoch_ns},
                              device_view(cache.points, DType::f32, ctx.device, patches, 3),
                              device_view(device_->anchor, DType::f64, ctx.device, 3),
                              device_view(cache.times + slot, DType::f64, ctx.device, 1),
                              device_view(cache.time_index, DType::u32, ctx.device, patches),
                              options,
                              device_view(cache.knots + slot * knot_floats,
                                          DType::f32,
                                          ctx.device,
                                          patches,
                                          columns_.count),
                              ctx);
      }

      KnotEntries launch{};
      launch.columns = columns_.count;
      for (std::size_t index = begin; index < end && is_ok(status); ++index) {
        const KnotEntry& entry = cache.entries[index];
        const std::int32_t at = launch.count++;
        launch.destination[at] = entry.destination;
        launch.fraction[at] = entry.fraction;
        for (int knot = 0; knot < kStencilKnots; ++knot)
          launch.slot[at][knot] =
              cache.slot_of(entry.fraction == 0.0 ? entry.knot : entry.knot - 1 + knot);
        if (launch.count == kKnotLaunchEntries || index + 1 == end) {
          status =
              launch_interpolate_knots(cache.knots, patches, launch, scratch.fields, ctx.stream);
          launch.count = 0;
        }
      }
      return status;
    };

    Status status = success();
    std::size_t begin = 0;
    cache.needed.clear();
    const auto capacity = static_cast<std::size_t>(cache.slots);
    for (std::size_t index = 0; index < cache.entries.size() && is_ok(status); ++index) {
      std::int64_t knots[kStencilKnots];
      const int count = stencil(cache.entries[index], knots);
      std::size_t added = 0;
      for (int knot = 0; knot < count; ++knot) added += holds(cache.needed, knots[knot]) ? 0 : 1;
      if (cache.needed.size() + added > capacity) {
        status = flush(begin, index);
        cache.needed.clear();
        begin = index;
      }
      for (int knot = 0; knot < count; ++knot)
        if (!holds(cache.needed, knots[knot])) cache.needed.push_back(knots[knot]);
    }
    if (is_ok(status)) status = flush(begin, cache.entries.size());
    // A failed group may have claimed slots it never filled.
    if (!is_ok(status)) cache.forget();
    return status;
  }

  const unsigned long long* OceanMechanism::diagnostics_device() const noexcept {
    return device_ != nullptr ? device_->patches.diagnostics : nullptr;
  }

  double sea_time_step_bound_s(double wavelength_m,
                               double cut_k_rad_m,
                               double slope_variance) noexcept {
    if (!(slope_variance > 0.0) || !(cut_k_rad_m > 0.0) || !(wavelength_m > 0.0))
      return std::numeric_limits<double>::infinity();
    const double sigma_4 =
        curf::kStandardGravity * curf::kStandardGravity * cut_k_rad_m * std::sqrt(slope_variance);
    return std::pow(4.0 * wavelength_m / (225.0 * sigma_4), 0.25);
  }

  std::int64_t default_sea_time_step_ns(double wavelength_m,
                                        double cut_k_rad_m,
                                        double slope_variance) noexcept {
    const double bound_ns = sea_time_step_bound_s(wavelength_m, cut_k_rad_m, slope_variance) * 1e9;
    return largest_second_divisor_ns(
        std::min(bound_ns, static_cast<double>(kDefaultTimeStepCap_ns)));
  }

  Status create_ocean_mechanism(const Params& params, IModel*& out) noexcept {
    out = nullptr;
    OceanSettings settings{};
    Status status = read_ocean_settings(params, settings);
    if (!is_ok(status)) return status;
    OceanLayout layout{};
    status = plan_layout(settings, layout);
    if (!is_ok(status)) return status;
    auto* mechanism = new (std::nothrow) OceanMechanism(settings, layout);
    if (mechanism == nullptr)
      return failure(StatusCode::out_of_memory, "sea clutter mechanism allocation failed");
    out = mechanism;
    return success();
  }
}  // namespace curf::sea_clutter
