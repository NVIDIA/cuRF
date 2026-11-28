// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Matched SAR image stage: refocuses an RF history onto a scene grid.
 *
 * Direct FD signals are copied into the [P, N] RF history; TD signals are
 * mapped to it through the sampled-ZOH adapter. Each block adds its own pulses
 * to a persistent per-pixel sum and publishes the image of the collection so
 * far with the full-aperture scale, so partial images are marked incomplete.
 * Method exact sums every frequency per pixel; method backprojection
 * range-compresses each pulse with one FFT and interpolates it per pixel. Pixels are sqrt(W)
 * coherent amplitudes, not calibrated RCS. TD also copies each block's history and phase centers to
 * pinned memory for the raw writer.
 */
#include <curf/signal/sar.h>

#include <curf/core/diagnostics.hpp>
#include <curf/core/status.hpp>
#include <curf_internal/processing_status.hpp>
#include <sar/two_leg/image.hpp>

#include "common/models.hpp"
#include "common/stage_planning.hpp"
#include "radio/device_math.cuh"
#include "sar/collection.hpp"
#include "sar/td_transform.cuh"
#include "sar/two_leg/plan.hpp"

namespace curf::scene::detail {
  namespace {
    using namespace processing;

    constexpr ParamSchema kWindowSchema = radio::taper_schema(
        param_string("Frequency or pulse window used when the corresponding explicit weights are "
                     "absent, by family: rectangular (default), hann, hamming, blackman, "
                     "blackman_harris, taylor (nbar, sidelobe_db), chebyshev (sidelobe_db), kaiser "
                     "(beta) or custom (coefficients: one nonnegative weight per frequency or "
                     "pulse). The named families use SciPy symmetric definitions; the image scale "
                     "divides by the window sums."),
        false);
    constexpr Params kMethods[] = {string_value("exact"), string_value("backprojection")};
    constexpr ParamSchema kMethodSchema = enum_schema(
        kMethods,
        2,
        "Image formation: exact sums every frequency per pixel and pulse; backprojection "
        "range-compresses each pulse with one FFT and interpolates it per pixel. "
        "Exact can take substantially longer. Use backprojection when it admits the geometry "
        "and meets the image-error budget.");
    constexpr ParamSchema kOversampleSchema =
        integer_schema(4,
                       64,
                       "Range FFT oversampling, a power of two: the FFT length is this times the "
                       "next power of two at or above the frequency count.");
    constexpr ParamField kBackprojectionFields[] = {
        required("range_oversample", &kOversampleSchema)};
    constexpr ParamSchema kBackprojectionSchema =
        object_schema(kBackprojectionFields,
                      "Back-projection settings; required with method backprojection.");
    constexpr ParamSchema kGridCountSchema =
        integer_schema(1,
                       INT32_MAX,
                       "Configured image pixels; checked storage/index limits apply.");
    constexpr ParamSchema kScalarSchema{
        .type = ParamType::real,
        .description =
            param_string("Dimensionless scene-frame component of an image-axis unit direction.")};
    constexpr ParamSchema kNonnegativeSchema{
        .type = ParamType::real,
        .description = param_string("Nonnegative dimensionless frequency or pulse weight."),
        .has_minimum = true,
        .minimum = real_value(0)};
    constexpr ParamSchema kLengthSchema{
        .type = ParamType::real,
        .dimension = ParamDimension::length,
        .description = param_string("Scene-frame coordinate of image pixel (0,0), in meters.")};
    constexpr ParamSchema kSpacingSchema{
        .type = ParamType::real,
        .dimension = ParamDimension::length,
        .description = param_string("Image pixel spacing in meters; greater than 0."),
        .has_minimum = true,
        .minimum = real_value(0.0),
        .exclusive_minimum = true};
    constexpr ParamSchema kOriginSchema =
        list_schema(&kLengthSchema,
                    3,
                    3,
                    "Image pixel (0,0) position in the authoritative scene frame, in meters.");
    constexpr ParamSchema kDirectionSchema = list_schema(
        &kScalarSchema,
        3,
        3,
        "Three scene-frame direction components; setup requires orthonormal image axes.");
    constexpr ParamSchema kPulseWeightsSchema =
        list_schema(&kNonnegativeSchema,
                    1,
                    INT32_MAX,
                    "Explicit pulse weights in planned timeline order.");
    constexpr ParamSchema kFrequencyWeightsSchema =
        list_schema(&kNonnegativeSchema,
                    1,
                    INT32_MAX,
                    "Explicit weights in stepped-frequency sample order.");
    constexpr ParamSchema kStringSchema{
        .type = ParamType::string,
        .description =
            param_string("Caller-chosen image normalization label recorded in product provenance: "
                         "1 to 63 bytes of letters, digits, '.', '_', '-' and '+'.")};
    constexpr ParamField kFields[] = {required("nx", &kGridCountSchema),
                                      required("ny", &kGridCountSchema),
                                      required("dx", &kSpacingSchema),
                                      required("dy", &kSpacingSchema),
                                      required("grid_origin_m", &kOriginSchema),
                                      required("grid_x_direction", &kDirectionSchema),
                                      required("grid_y_direction", &kDirectionSchema),
                                      optional("frequency_window", &kWindowSchema),
                                      optional("pulse_window", &kWindowSchema),
                                      optional("frequency_weights", &kFrequencyWeightsSchema),
                                      optional("pulse_weights", &kPulseWeightsSchema),
                                      required("normalization_id", &kStringSchema),
                                      required("method", &kMethodSchema),
                                      optional("backprojection", &kBackprojectionSchema)};
    constexpr ParamSchema kSchema =
        object_schema(kFields,
                      "Physical stepped-frequency point-image grid and windows, with collection "
                      "geometry supplied by the timeline.");
    constexpr PortInfo kInputs[] = {{"pulse", kPulseBlockId, false, {}},
                                    {"signal", kSignalBlockId, false, {}}};
    constexpr PortInfo kOutputs[] = {{"product", kComplexRasterBlockId, false, {}}};
    constexpr ModelSlotInfo kPhysicalSlots[] = {{"timeline", "ITimeline", 1, 0, 0},
                                                {"waveform", "IWaveform", 1, 0, 0},
                                                {"reference", "ISarImageReference", 1, 0, 0}};
    constexpr StageInfo kPhysicalMetadata{"curf.simulation.sar.image",
                                          kInputs,
                                          2,
                                          kOutputs,
                                          1,
                                          kPhysicalSlots,
                                          3,
                                          kStatefulAcrossBlocks,
                                          {},
                                          ReusePolicy::gpu_complete};
    // block_retired: the pinned TD snapshot must not be overwritten until the
    // host writer has finished with the block.
    constexpr StageInfo kTdMetadata{"curf.simulation.sar.image_td",
                                    kInputs,
                                    2,
                                    kOutputs,
                                    1,
                                    kPhysicalSlots,
                                    3,
                                    kStatefulAcrossBlocks,
                                    {},
                                    ReusePolicy::block_retired};

    // Product extents: the image grid from the params, the collection axes
    // (planned pulses P, native samples Ns) from the bound timeline.
    struct ProductShape {
      std::int32_t nx = 0, ny = 0, pulse_count = 0, sample_count = 0;
    };

    // Throws ParamError when a grid count does not fit the contract.
    ProductShape product_shape(const Params& params, const TimelineDescription& timing) {
      const std::int64_t nx = integer(get(params, "nx"));
      const std::int64_t ny = integer(get(params, "ny"));
      require(nx >= 1 && nx <= INT32_MAX && ny >= 1 && ny <= INT32_MAX,
              "SAR grid count exceeds its contract representation");
      return {static_cast<std::int32_t>(nx),
              static_cast<std::int32_t>(ny),
              static_cast<std::int32_t>(timing.planned_windows),
              timing.sample_count};
    }

    FieldCapacity field_capacity(std::size_t field_offset,
                                 DType dtype,
                                 Device device,
                                 std::initializer_list<std::int64_t> shape) noexcept {
      FieldCapacity result{field_offset, {dtype, device, static_cast<std::uint8_t>(shape.size())}};
      std::copy(shape.begin(), shape.end(), result.tensor.shape);
      return result;
    }

    // The nine product fields in contract order: the image c64[1, ny, nx] on
    // CUDA, the axes, per-pulse provenance and windows on pinned host. TD
    // still sizes window_x as f64[Ns] but leaves it unset.
    std::array<FieldCapacity, 9> product_fields(const ProductShape& shape) noexcept {
      const Device host = Device::host_pinned;
      return {field_capacity(offsetof(ComplexRasterBlock, data),
                             DType::c64,
                             Device::cuda,
                             {1, shape.ny, shape.nx}),
              field_capacity(offsetof(ComplexRasterBlock, axis_x) + offsetof(RasterAxis, values),
                             DType::f64,
                             host,
                             {shape.nx}),
              field_capacity(offsetof(ComplexRasterBlock, axis_y) + offsetof(RasterAxis, values),
                             DType::f64,
                             host,
                             {shape.ny}),
              field_capacity(offsetof(ComplexRasterBlock, source_window_index),
                             DType::i64,
                             host,
                             {shape.pulse_count}),
              field_capacity(offsetof(ComplexRasterBlock, source_transmission_id),
                             DType::i64,
                             host,
                             {shape.pulse_count}),
              field_capacity(offsetof(ComplexRasterBlock, source_time_s),
                             DType::f64,
                             host,
                             {shape.pulse_count}),
              field_capacity(offsetof(ComplexRasterBlock, source_srp),
                             DType::f64,
                             host,
                             {shape.pulse_count, 3}),
              field_capacity(offsetof(ComplexRasterBlock, window_x),
                             DType::f64,
                             host,
                             {shape.sample_count}),
              field_capacity(offsetof(ComplexRasterBlock, window_y),
                             DType::f64,
                             host,
                             {shape.pulse_count})};
    }

    // One collection's image stage. Storage keeps the full RF history, rebased
    // geometry and windows across blocks; product_ only borrows runtime
    // output capacity. The bound models are owned by the Pipeline.
    class SAR final : public IStage, public StagePlanning, public IStageCapacity {
      Collection collection_{};
      Storage* storage_ = nullptr;
      ComplexRasterBlock product_{};
      ProductShape shape_{};
      std::array<FieldCapacity, 9> product_capacity_{};
      // Borrowed until discovery has filled the window roles.
      const Params* params_ = nullptr;
      const ITimeline* timeline_ = nullptr;
      IModel* reference_ = nullptr;
      // The input signal's description, read at composition.
      SignalDescription signal_{};
      bool described_ = false;
      SarImageReferenceProfile reference_profile_{};
      PhaseClock clock_{};
      bool td_ = false;
      SarTdTransformProfile td_config_{};
      SarTdAdapter td_fft_;
      std::array<double, 3> origin_m_{}, x_direction_{}, y_direction_{};
      double dx_m_ = 0, dy_m_ = 0, scale_ = 0;
      double frequency_energy_ = 0;
      char normalization_id_[64]{};
      bool backprojection_ = false;
      std::int32_t range_oversample_ = 0, fft_length_ = 0;
      backprojection::Plan fft_plan_;
      curf_sar_range_profile_sampling sampling_{};
      bool configured_ = false, prepared_ = false, discovered_ = false;
      Status fault_ = success();

      const double* frequency_weights() const noexcept {
        return static_cast<const double*>(storage_->data(7));
      }

      const double* pulse_weights() const noexcept {
        return static_cast<const double*>(storage_->data(8));
      }

      // RF history length: the native N for FD, the selected K bins for TD.
      int frequencies() const noexcept {
        return td_ ? static_cast<int>(td_config_.frequency_count)
                   : collection_.profile.sample_count;
      }

      double first_rf_hz() const noexcept {
        return td_ ? td_config_.frequency0_hz : collection_.profile.axis0;
      }

      double rf_step_hz() const noexcept {
        return td_ ? td_config_.frequency_step_hz : collection_.profile.axis_step;
      }

      // TD uses the reference model's processing SRPs; FD uses the timeline's.
      const double* srps() const noexcept {
        return td_ ? static_cast<const double*>(reference_profile_.td.processing_srp_scene_m.data)
                   : collection_.profile.srp_scene_m.data();
      }

      // Rows per range-compression batch. Storage is sized before the planner
      // selects the block shape, so a block's pulses are compressed and
      // back-projected in batches of at most this many rows.
      std::int32_t compression_batch() const noexcept {
        return std::min<std::int32_t>(collection_.profile.planned_windows, 16);
      }

      // Back-projection expands each pixel's range about its block's anchor to
      // third order; the remainder per leg is below |delta|^4/R^3, delta at
      // most kBlockSide/2 diagonal pixels. Reject a block whose bound at the
      // nearest sensor-to-grid distance exceeds 1e-5 cycles at the top RF.
      Status expansion_admission(int count) const noexcept {
        const double delta_m = backprojection::kBlockSide / 2 * std::hypot(dx_m_, dy_m_);
        const double half_x = 0.5 * (shape_.nx - 1) * dx_m_, half_y = 0.5 * (shape_.ny - 1) * dy_m_;
        const double radius_m = std::hypot(half_x, half_y);
        const std::array<double, 3> center{x_direction_[0] * half_x + y_direction_[0] * half_y,
                                           x_direction_[1] * half_x + y_direction_[1] * half_y,
                                           x_direction_[2] * half_x + y_direction_[2] * half_y};
        const double* staging = static_cast<const double*>(storage_->data(6));
        const std::size_t pulse_count =
            static_cast<std::size_t>(collection_.profile.planned_windows);
        double nearest_m = std::numeric_limits<double>::infinity();
        for (int i = 0; i < count; ++i)
          for (std::size_t leg = 0; leg < 2; ++leg) {
            const double* sensor = staging + leg * pulse_count * 3 +
                                   (static_cast<std::size_t>(collection_.contributed) + i) * 3;
            nearest_m =
                std::min(nearest_m,
                         std::hypot(sensor[0] - center[0],
                                    std::hypot(sensor[1] - center[1], sensor[2] - center[2])) -
                             radius_m);
          }
        const double last_rf_hz = first_rf_hz() + (frequencies() - 1) * rf_step_hz();
        const double bound_cycles =
            2 * std::pow(delta_m, 4) / std::pow(nearest_m, 3) * last_rf_hz / kSpeedOfLight;
        if (!(nearest_m > delta_m) || !(bound_cycles <= 1e-5))
          return invalid(
              "SAR backprojection range expansion is too coarse for this geometry; "
              "use method exact");
        return success();
      }

      // Bound every quantity the kernel forms (rebased positions, squared
      // norms, dot products and RF-times-delay phases) in long double, so the
      // image math cannot overflow. Runs before any state changes.
      Status geometry_admission(const PulseBlock& pulse) const noexcept {
        const radio::TimelineRows& timing = collection_.profile;
        const long double last_rf_hz = static_cast<long double>(first_rf_hz()) +
                                       static_cast<long double>(frequencies() - 1) * rf_step_hz();
        const long double maximum = static_cast<long double>(std::numeric_limits<double>::max());
        if (!std::isfinite(last_rf_hz) || last_rf_hz <= 0 || last_rf_hz > maximum ||
            !std::isfinite(first_rf_hz()) || first_rf_hz() <= 0 || !std::isfinite(rf_step_hz()) ||
            rf_step_hz() <= 0)
          return invalid("SAR RF grid arithmetic is not representable");

        const long double extent_x_m = static_cast<long double>(shape_.nx - 1) * dx_m_;
        const long double extent_y_m = static_cast<long double>(shape_.ny - 1) * dy_m_;
        long double grid_bound = 0;
        for (int axis = 0; axis < 3; ++axis) {
          // Sum absolute terms so cancellation cannot hide an overflowing
          // product; the factor two covers rounding.
          const long double bound =
              2 * (std::abs(static_cast<long double>(x_direction_[axis])) * extent_x_m +
                   std::abs(static_cast<long double>(y_direction_[axis])) * extent_y_m);
          if (!std::isfinite(bound)) return invalid("SAR offset grid overflows");
          grid_bound = std::max(grid_bound, bound);
        }

        for (int i = 0; i < pulse.header.window_count; ++i) {
          const std::size_t row = static_cast<std::size_t>(collection_.contributed + i);
          const int source = td_ ? nominal_row(pulse, i) : i;
          if (source < 0) return invalid("SAR nominal TX source is absent");
          const std::array<double, 3> rx_position = receive_position(pulse, i);
          if (td_) {
            const double t0_s = host_double(pulse.windows.RcvTime, i) -
                                host_double(pulse.tx.TxTime, source) + timing.axis0;
            const long double offset_hz =
                std::max(std::abs(static_cast<long double>(first_rf_hz()) - timing.carrier_hz),
                         std::abs(last_rf_hz - timing.carrier_hz));
            if (!std::isfinite(t0_s) ||
                offset_hz * std::abs(static_cast<long double>(t0_s)) > maximum / 4)
              return invalid("SAR TD origin phase is not representable");
          }

          long double bound = grid_bound;
          for (int axis = 0; axis < 3; ++axis) {
            const std::size_t index = static_cast<std::size_t>(i) * 3 + axis;
            const double srp = td_ ? srps()[row * 3 + axis] : host_double(pulse.sar.SRPPos, index);
            if (!td_ && srp != timing.srp_scene_m[row * 3 + axis])
              return invalid("SAR original SRP differs from collection");
            const double originals[] = {
                host_double(pulse.tx.TxPos, 3 * static_cast<std::size_t>(source) + axis),
                td_ ? rx_position[axis] : host_double(pulse.windows.RcvPos, index),
                srp};
            for (const double original : originals) {
              const long double rebased = static_cast<long double>(original) - origin_m_[axis];
              if (!std::isfinite(original) || !std::isfinite(rebased) ||
                  std::abs(rebased) > maximum)
                return invalid("SAR rebased geometry is not representable");
              // Check the exact f64 value that execute() stages.
              const double staged = static_cast<double>(rebased);
              if (!std::isfinite(staged)) return invalid("SAR rebased geometry overflows");
              bound = std::max(bound, std::abs(static_cast<long double>(staged)));
            }
          }

          // With every component <= B, |a|^2 and |b|^2 <= 12 B^2 and the
          // length_difference dot product <= 24 B^2; 128 leaves rounding room.
          if (!std::isfinite(bound) || bound * bound > maximum / 128)
            return invalid("SAR squared geometry/dot arithmetic overflows");
          // Each leg's range difference is at most the point-SRP distance, so
          // 16 B bounds both legs with rounding; 2x covers the RF endpoint.
          const long double cycles = (2 * last_rf_hz) * (16 * bound / kSpeedOfLight);
          if (!std::isfinite(cycles) || cycles > maximum / 4)
            return invalid("SAR RF-delay phase product overflows");
        }
        return success();
      }

      // Keep the first failure. Storage is not reset here: queued work may
      // still use it.
      Status fail(Status status) noexcept {
        if (td_ && reference_) invalidate_sar_td_snapshot(*reference_);
        if (is_ok(fault_)) fault_ = status;
        return fault_;
      }

      // Borrow the nine output fields with their exact shapes. TD checks
      // window_x but leaves it unset; its K-bin window belongs to the reference.
      Status output_views(BlockContext& ctx) noexcept {
        const std::array<FieldCapacity, 9> fields = product_fields(shape_);
        TensorView unused_time_window{};
        TensorView* const views[] = {&product_.data,
                                     &product_.axis_x.values,
                                     &product_.axis_y.values,
                                     &product_.source_window_index,
                                     &product_.source_transmission_id,
                                     &product_.source_time_s,
                                     &product_.source_srp,
                                     td_ ? &unused_time_window : &product_.window_x,
                                     &product_.window_y};
        for (std::size_t i = 0; i < fields.size(); ++i) {
          const Status status = exact_output(ctx, i, fields[i].tensor, *views[i]);
          if (!is_ok(status)) return status;
        }
        return no_extra_output(ctx, fields.size());
      }

      // Charge this block's work (paths = pixel x block pulse x frequency terms,
      // bytes = history and geometry copies plus the image), reject aliasing
      // between outputs, inputs and reference tensors, and bound the image
      // noise variance. Runs before any payload is written.
      Status admit(const BlockContext& ctx,
                   const PulseBlock& pulse,
                   const SignalBlock& signal) noexcept {
        const std::uint64_t count = static_cast<std::uint64_t>(pulse.header.window_count);
        const std::uint64_t frequency_count = static_cast<std::uint64_t>(frequencies());
        const std::uint64_t pixels = static_cast<std::uint64_t>(shape_.nx) * shape_.ny;
        Status status = success();
        if (count > INT64_MAX / frequency_count || count * frequency_count > INT64_MAX / pixels)
          return invalid("SAR focus work exceeds int64");
        std::uint64_t paths = count * frequency_count * pixels;
        if (backprojection_) paths = count * (pixels + static_cast<std::uint64_t>(fft_length_));
        const std::uint64_t copied = count * frequency_count;
        if (copied > INT64_MAX / sizeof(c64) || pixels > INT64_MAX / sizeof(c64) ||
            copied + pixels > INT64_MAX / sizeof(c64))
          return invalid("SAR focus byte count exceeds int64");
        std::uint64_t sample_bytes = (copied + pixels) * sizeof(c64);
        if (td_) {
          // One padded pack, in-place FFT input and output, then the ZOH map
          // and history readback. The FFT workspace is billed at its planned size.
          const std::uint64_t batch = static_cast<std::uint64_t>(
              std::min<std::int32_t>(collection_.profile.planned_windows, kMaximumWindows));
          const std::uint64_t fft_length = static_cast<std::uint64_t>(td_config_.fft_length);
          const std::uint64_t fft_passes = 3 * fft_length;
          if (batch > INT64_MAX / fft_passes || copied > INT64_MAX / 2 ||
              batch * fft_passes > INT64_MAX - 2 * copied ||
              paths > INT64_MAX - batch * fft_passes - 2 * copied)
            return invalid("SAR TD execute pass count exceeds int64");
          const std::uint64_t extra = batch * fft_passes + copied;
          paths += extra + copied;
          if (extra > INT64_MAX / sizeof(c64) || sample_bytes > INT64_MAX - extra * sizeof(c64))
            return invalid("SAR TD execute byte count exceeds int64");
          sample_bytes += extra * sizeof(c64);
          const std::size_t workspace = td_fft_.workspace_bytes();
          if (workspace > INT64_MAX - sample_bytes)
            return invalid("SAR TD execute workspace byte sum exceeds int64");
          sample_bytes += workspace;
        }
        const std::uint64_t geometry_bytes = count * (td_ ? 15 : 9) * sizeof(double);
        if (sample_bytes > static_cast<std::uint64_t>(INT64_MAX) - geometry_bytes)
          return invalid("SAR focus byte sum exceeds int64");
        if (ctx.exec.limits)
          status = check_work_limits(*ctx.exec.limits,
                                     0,
                                     static_cast<std::int64_t>(paths),
                                     static_cast<std::int64_t>(sample_bytes + geometry_bytes));

        const TensorView* outputs[] = {&product_.data,
                                       &product_.axis_x.values,
                                       &product_.axis_y.values,
                                       &product_.source_window_index,
                                       &product_.source_transmission_id,
                                       &product_.source_time_s,
                                       &product_.source_srp,
                                       &product_.window_x,
                                       &product_.window_y};
        for (std::size_t i = 0; i < std::size(outputs) && is_ok(status); ++i) {
          status = disjoint_views(*outputs[i], signal.data);
          if (is_ok(status)) status = disjoint_views(*outputs[i], pulse);
          for (const TensorView* input : {&pulse.tx.TxPos,
                                          &pulse.tx.TxTime,
                                          &pulse.tx.transmission_id,
                                          &pulse.windows.RcvPos,
                                          &pulse.windows.RcvTime,
                                          &pulse.windows.NominalTx,
                                          &pulse.sar.SRPPos})
            if (is_ok(status)) status = disjoint_views(*outputs[i], *input);
          for (std::size_t j = 0; j < i && is_ok(status); ++j)
            status = disjoint_views(*outputs[i], *outputs[j]);
          for (const TensorView* reference : {&reference_profile_.waveform_weights,
                                              &reference_profile_.frequency_weights,
                                              &reference_profile_.pulse_weights})
            if (is_ok(status)) status = disjoint_views(*outputs[i], *reference);
          if (td_) {
            for (const TensorView* reference : {&reference_profile_.td.rf_frequencies_hz,
                                                &reference_profile_.td.frequency_noise_power_w,
                                                &reference_profile_.td.processing_srp_scene_m,
                                                &reference_profile_.td.sampled_reference})
              if (is_ok(status)) status = disjoint_views(*outputs[i], *reference);
            for (const TensorView* input :
                 {&pulse.windows.RcvAtt, &pulse.channels, &pulse.tx.carrier_hz})
              if (is_ok(status)) status = disjoint_views(*outputs[i], *input);
          }
        }

        double pulse_energy = 0;
        const std::size_t prefix = static_cast<std::size_t>(collection_.contributed) + count;
        for (std::size_t i = 0; i < prefix; ++i)
          pulse_energy += pulse_weights()[i] * pulse_weights()[i];
        const double noise = (td_ ? 1 : signal.header.noise_power) * frequency_energy_ *
                             pulse_energy * scale_ * scale_;
        if (is_ok(status) && (!std::isfinite(noise) || noise < 0))
          status = invalid("SAR image variance overflows");
        return status;
      }

      // Fill the host output fields. Axis values are offsets in meters along
      // the grid directions, not absolute scene coordinates. The source IDs
      // and SRPs cover every planned pulse; contributing_windows says how
      // many were summed.
      void fill_metadata(const SignalBlock& signal) noexcept {
        double* axis_x_m = static_cast<double*>(product_.axis_x.values.data);
        double* axis_y_m = static_cast<double*>(product_.axis_y.values.data);
        for (int i = 0; i < shape_.nx; ++i) axis_x_m[i] = static_cast<double>(i) * dx_m_;
        for (int i = 0; i < shape_.ny; ++i) axis_y_m[i] = static_cast<double>(i) * dy_m_;
        product_.axis_x.kind = RasterAxisKind::scene_x;
        product_.axis_y.kind = RasterAxisKind::scene_y;
        product_.axis_x.unit = product_.axis_y.unit = RasterAxisUnit::meters;
        std::copy(origin_m_.begin(), origin_m_.end(), product_.grid_origin_scene);
        std::copy(x_direction_.begin(), x_direction_.end(), product_.grid_x_direction);
        std::copy(y_direction_.begin(), y_direction_.end(), product_.grid_y_direction);
        product_.phase_reference = RasterPhaseReference::pixel_refocused;
        collection_.source_metadata(product_);
        put(product_.source_srp,
            srps(),
            static_cast<std::size_t>(collection_.profile.planned_windows) * 3 * sizeof(double));
        if (!td_)
          put(product_.window_x,
              frequency_weights(),
              static_cast<std::size_t>(collection_.profile.sample_count) * sizeof(double));
        put(product_.window_y,
            pulse_weights(),
            static_cast<std::size_t>(collection_.profile.planned_windows) * sizeof(double));

        RasterProcessing& process = product_.processing;
        process.window_length_x = collection_.profile.sample_count;
        process.window_length_y = collection_.profile.planned_windows;
        process.window_x = process.window_y = RasterWindow::explicit_weights;
        // Direct FD uses no FFT. TD records its FFT length and a rectangular
        // native time window. Its in-place forward FFT has unit scale.
        process.fft_length_x = process.fft_length_y = 0;
        if (td_) {
          process.window_x = RasterWindow::rectangular;
          process.fft_length_x = static_cast<std::int32_t>(td_config_.fft_length);
        }
        process.fft_scale_x = process.fft_scale_y = 1;
        process.sum_scale = scale_;
        std::memcpy(process.normalization_id, normalization_id_, sizeof(normalization_id_));

        // FD variance: sigma2 * sum_prefix(a^2) * sum_k(b^2*|w|^2) / D^2. For TD
        // frequency_energy_ already includes each bin's variance v[k]. Every
        // prefix uses the full-aperture D.
        double pulse_energy = 0;
        for (int i = 0; i < product_.contributing_windows; ++i)
          pulse_energy += pulse_weights()[i] * pulse_weights()[i];
        product_.noise_power = (td_ ? 1 : signal.header.noise_power) * frequency_energy_ *
                               pulse_energy * scale_ * scale_;
      }

      // Range-compress this block's rows (c[p, k], inverse FFT, centered c64
      // profiles) in batches, adding each batch to the back-projected image.
      Status backproject(BlockContext& ctx, int count, const c64* matched) noexcept {
        int active = -1;
        Status status = cuda_status(cudaGetDevice(&active));
        if (!is_ok(status)) return status;
        if (active != storage_->stream.device_id())
          return invalid("SAR backprojection active CUDA device differs");
        status = expansion_admission(count);
        if (!is_ok(status)) return status;
        const int frequency_count = frequencies();
        const int batch = compression_batch();
        c128* spectra = static_cast<c128*>(storage_->data(13));
        c64* profiles = static_cast<c64*>(storage_->data(14));
        for (int first = 0; first < count && is_ok(status); first += batch) {
          const backprojection::Grid grid{{x_direction_[0], x_direction_[1], x_direction_[2]},
                                          {y_direction_[0], y_direction_[1], y_direction_[2]},
                                          dx_m_,
                                          dy_m_,
                                          shape_.nx,
                                          shape_.ny,
                                          frequency_count,
                                          fft_length_,
                                          sampling_.phase_reference_frequency_hz,
                                          kSpeedOfLight / (2 * sampling_.range_spacing_m),
                                          scale_,
                                          collection_.contributed + first,
                                          std::min(batch, count - first)};
          status =
              backprojection::compress_range_profiles(ctx.stream(),
                                                      static_cast<const c64*>(storage_->data(0)),
                                                      static_cast<const double*>(storage_->data(5)),
                                                      static_cast<const double*>(storage_->data(4)),
                                                      matched,
                                                      clock_,
                                                      first_rf_hz(),
                                                      rf_step_hz(),
                                                      grid,
                                                      batch,
                                                      spectra,
                                                      profiles,
                                                      &fft_plan_,
                                                      backprojection::Plan::inverse_callback);
          if (!is_ok(status)) return status;
          status =
              backprojection::backproject_anchored(ctx.stream(),
                                                   profiles,
                                                   static_cast<const double*>(storage_->data(1)),
                                                   static_cast<const double*>(storage_->data(2)),
                                                   static_cast<const double*>(storage_->data(3)),
                                                   grid,
                                                   static_cast<c128*>(storage_->data(12)),
                                                   static_cast<c64*>(product_.data.data));
        }
        return status;
      }

     public:
      explicit SAR(bool td = false) : td_(td) {}

      ~SAR() override {
        if (!storage_) return;
        if (fft_plan_.created()) {
          int current = -1;
          if (cudaGetDevice(&current) != cudaSuccess || current != storage_->stream.device_id() ||
              !is_ok(storage_->synchronize()) || !is_ok(fft_plan_.close()))
            return;  // Keep the plan and workspace when retirement cannot be proved.
          storage_->queued = false;
        }
        release(storage_);
      }

      StageInfo info() const noexcept override { return td_ ? kTdMetadata : kPhysicalMetadata; }

      // The reference model's weights are used on the device, so the stage
      // needs model contexts.
      Status planning_info(PlanningStageInfo& out) const noexcept override {
        Status status = StagePlanning::planning_info(out);
        out.model_contexts = true;
        return status;
      }

      // Size the product from the image grid and the bound timeline's
      // collection, the same shapes output_views requires.
      Status output_capacities(const CapacityQuery& query,
                               PortCapacity* outputs,
                               std::size_t output_count) noexcept override {
        const ITimeline* timeline = dynamic_cast<const ITimeline*>(query.models.at(0));
        if (output_count != 1 || !timeline)
          return invalid("SAR requires an explicit timeline binding");
        const PortCapacity* input_signal = query.input(1);
        if (!input_signal || !input_signal->signal)
          return invalid("SAR needs a described input signal, e.g. from receive");
        signal_ = *input_signal->signal;
        described_ = true;
        TimelineDescription timing{};
        const Status status = radio::checked_description(*timeline, timing);
        if (!is_ok(status)) return status;
        // The image integrates one complete, finite collection of pulses on
        // one carrier; it needs neither uniform PRI nor a uniform pulse grid.
        if (!timing.bounded) return unsupported("SAR imaging needs a bounded timeline (bounded)");
        if (!timing.constant_carrier)
          return unsupported("SAR imaging needs one carrier for every pulse (constant_carrier)");

        try {
          product_capacity_ = product_fields(product_shape(*query.params, timing));
        } catch (const ParamError& error) {
          return invalid(error.message);
        } catch (...) {
          return failure(StatusCode::internal, "SAR capacity derivation failed");
        }
        outputs[0] = {true, product_capacity_.data(), product_capacity_.size()};
        return success();
      }

      // Read and check the image grid (finite, orthonormal axes), check that
      // the history and image layouts are representable, and bind the
      // reference model to the timeline, waveform and the described input
      // signal (which carries the synthesized FD normalization).
      Status configure(const Params& params, const ModelBindings& bindings) noexcept override {
        if (configured_) return invalid("SAR stage is already configured");
        try {
          const ITimeline* timeline = dynamic_cast<const ITimeline*>(bindings.at(0));
          require(timeline, "SAR requires an explicit timeline binding");
          timeline_ = timeline;
          params_ = &params;
          Status status = radio::timeline_rows(*timeline, collection_.profile);
          if (!is_ok(status)) return status;
          require(collection_.profile.planned_windows >= 1 &&
                      collection_.profile.planned_windows <= INT32_MAX &&
                      collection_.profile.constant_carrier,
                  "SAR collection count or carrier differs");
          require(collection_.profile.domain == (td_ ? Domain::fast_time : Domain::fd_stepped) &&
                      collection_.profile.sample_count >= 1 &&
                      (td_ || !collection_.profile.srp_scene_m.empty()),
                  "SAR requires its declared physical sampling and processing reference");

          shape_ = product_shape(params, collection_.profile);
          dx_m_ = number(get(params, "dx"));
          dy_m_ = number(get(params, "dy"));
          require(dx_m_ > 0 && dy_m_ > 0, "SAR pixel spacing must be positive");
          origin_m_ = vector3(get(params, "grid_origin_m"));
          x_direction_ = vector3(get(params, "grid_x_direction"));
          y_direction_ = vector3(get(params, "grid_y_direction"));
          const double extent_x_m = static_cast<double>(shape_.nx - 1) * dx_m_;
          const double extent_y_m = static_cast<double>(shape_.ny - 1) * dy_m_;
          require(std::isfinite(extent_x_m) && std::isfinite(extent_y_m),
                  "SAR axis extent overflows");
          for (int axis = 0; axis < 3; ++axis) {
            const long double bound =
                static_cast<long double>(std::abs(origin_m_[axis])) +
                static_cast<long double>(std::abs(x_direction_[axis])) * extent_x_m +
                static_cast<long double>(std::abs(y_direction_[axis])) * extent_y_m;
            require(bound <= std::numeric_limits<double>::max(), "SAR physical grid overflows");
          }
          double xx = 0, yy = 0, xy = 0;
          for (int i = 0; i < 3; ++i) {
            xx += x_direction_[i] * x_direction_[i];
            yy += y_direction_[i] * y_direction_[i];
            xy += x_direction_[i] * y_direction_[i];
          }
          require(std::abs(xx - 1) <= 1e-12 && std::abs(yy - 1) <= 1e-12 && std::abs(xy) <= 1e-12,
                  "SAR grid basis must be orthonormal");
          identifier(text(get(params, "normalization_id")), normalization_id_);
          const ParamString method = text(get(params, "method"));
          backprojection_ = std::string_view(method.data, method.size) == "backprojection";
          const Params* backprojection = find(params, "backprojection");
          require(backprojection_ == (backprojection != nullptr),
                  "SAR backprojection settings are required with, and only with, method "
                  "backprojection");
          if (backprojection_) {
            const std::int64_t oversample = integer(get(*backprojection, "range_oversample"));
            require(oversample >= 4 && oversample <= 64 && (oversample & (oversample - 1)) == 0,
                    "SAR range_oversample must be a power of two in 4..64");
            range_oversample_ = static_cast<std::int32_t>(oversample);
          }

          // Checked layouts reject unrepresentable sizes; the memory pools
          // decide what actually fits.
          TensorLayout layout{};
          const std::int64_t history[] = {1,
                                          collection_.profile.planned_windows,
                                          collection_.profile.sample_count};
          const std::int64_t image[] = {1, shape_.ny, shape_.nx};
          status = dense_layout(DType::c64, history, layout);
          if (is_ok(status)) status = dense_layout(DType::c64, image, layout);
          if (!is_ok(status)) return status;

          const IWaveform* waveform = dynamic_cast<const IWaveform*>(bindings.at(1));
          reference_ = bindings.at(2);
          if (!waveform || !reference_) return invalid("physical SAR model bindings differ");
          if (!described_) return invalid("SAR input signal was not described at composition");
          status = bind_sar_reference(*reference_, *timeline, *waveform, signal_, params);
          if (!is_ok(status)) return status;
          if (td_) {
            status = configured_sar_td_transform(*reference_, td_config_);
            if (!is_ok(status)) return status;
            const std::int64_t td_history[] = {1,
                                               collection_.profile.planned_windows,
                                               frequencies()};
            status = dense_layout(DType::c64, td_history, layout);
            if (!is_ok(status)) return status;
          }
          configured_ = true;
          return success();
        } catch (const ParamError& error) {
          return invalid(error.message);
        } catch (...) {
          return failure(StatusCode::internal, "SAR configure failed");
        }
      }

      // Discover if needed, then seal the reference once all bound models are
      // prepared. The clock offset is split into whole seconds and nanoseconds
      // so the kernel never subtracts two large doubles.
      Status prepare(const RunContext& run) noexcept override {
        if (prepared_) return invalid("SAR prepare state differs");
        Status status = discovered_ ? success() : discover(run);
        if (is_ok(status)) {
          status = seal_sar_reference(*reference_, run);
          if (is_ok(status))
            status = scene::sar_image_reference_profile(*reference_, reference_profile_);
          if (is_ok(status)) {
            scale_ = reference_profile_.sum_scale;
            frequency_energy_ = reference_profile_.frequency_noise_energy;
            if (td_) td_config_ = reference_profile_.td;
            const PhaseReference& tx = reference_profile_.signal.transmitter_clock;
            const PhaseReference& rx = reference_profile_.signal.receiver_clock;
            clock_ = {rx.origin.gps_ns / 1000000000LL - tx.origin.gps_ns / 1000000000LL,
                      static_cast<std::int32_t>(rx.origin.gps_ns % 1000000000LL -
                                                tx.origin.gps_ns % 1000000000LL),
                      tx.phase_cycles - rx.phase_cycles};
          }
        }
        if (is_ok(status)) {
          prepared_ = true;
          if (!backprojection_)
            log(LogLevel::info,
                "SAR image formation is using method: exact. Direct frequency summation can "
                "take substantially longer. Consider method: backprojection if it admits "
                "your geometry and meets your image-error budget.");
        }
        return status;
      }

      // Storage roles: 0 CUDA c64[1, P, N] history; 1-3 CUDA f64[P, 3] TX, RX
      // and SRP positions; 4/5 CUDA frequency and pulse windows; 6 pinned
      // f64[3, P, 3] geometry staging; 7/8 pinned frequency and pulse windows.
      // TD uses N = K and adds 9 pinned c64[batch, K] history and 10 pinned
      // f64[2, batch, 3] TX/RX phase centers for the raw writer. Method exact
      // adds 11 CUDA f64[4, ny, nx] per-pixel compensated sums; method
      // backprojection adds 12 CUDA c128[ny, nx] sums, 13 CUDA c128[batch, F]
      // range spectra, 14 CUDA c64[batch, F] range profiles and 15 the FFT work
      // area. Zeroes the history and sums, uploads the windows and waits
      // (setup only).
      Status discover(const RunContext& run) noexcept override {
        if (!configured_ || discovered_ || storage_) return invalid("SAR discovery state differs");
        Status status = pool_limits(run);
        if (is_ok(status)) status = collection_.prepare(run);
        if (!is_ok(status)) return status;
        status = make_storage(run, storage_);
        if (!is_ok(status)) return status;

        const std::int32_t pulse_count = collection_.profile.planned_windows;
        const int frequency_count = frequencies();
        status =
            storage_->allocate(run, 0, DType::c64, Device::cuda, {1, pulse_count, frequency_count});
        for (std::size_t index = 1; index <= 3 && is_ok(status); ++index)
          status = storage_->allocate(run, index, DType::f64, Device::cuda, {pulse_count, 3});
        if (is_ok(status))
          status = storage_->allocate(run, 4, DType::f64, Device::cuda, {frequency_count});
        if (is_ok(status))
          status = storage_->allocate(run, 5, DType::f64, Device::cuda, {pulse_count});
        if (is_ok(status))
          status = storage_->allocate(run, 6, DType::f64, Device::host_pinned, {3, pulse_count, 3});
        if (is_ok(status))
          status = storage_->allocate(run, 7, DType::f64, Device::host_pinned, {frequency_count});
        if (is_ok(status))
          status = storage_->allocate(run, 8, DType::f64, Device::host_pinned, {pulse_count});
        if (td_ && is_ok(status))
          status = storage_->allocate(
              run,
              9,
              DType::c64,
              Device::host_pinned,
              {std::min<std::int32_t>(pulse_count, kMaximumWindows), frequency_count});
        if (td_ && is_ok(status))
          status = storage_->allocate(run,
                                      10,
                                      DType::f64,
                                      Device::host_pinned,
                                      {2, std::min<std::int32_t>(pulse_count, kMaximumWindows), 3});
        const std::size_t pixels = static_cast<std::size_t>(shape_.nx) * shape_.ny;
        if (!backprojection_ && is_ok(status))
          status = storage_->allocate(run, 11, DType::f64, Device::cuda, {4, shape_.ny, shape_.nx});
        if (backprojection_ && is_ok(status)) {
          std::int32_t padded = 1;
          while (padded < frequency_count) padded *= 2;
          if (padded > INT32_MAX / range_oversample_)
            return fail(invalid("SAR backprojection FFT length overflows"));
          fft_length_ = padded * range_oversample_;
          status = internal::processing_status(curf_derive_sar_range_sampling(&sampling_,
                                                                              first_rf_hz(),
                                                                              rf_step_hz(),
                                                                              frequency_count,
                                                                              fft_length_,
                                                                              nullptr),
                                               "SAR range sampling derivation failed");
          if (!is_ok(status)) return fail(status);
          const std::int32_t batch = compression_batch();
          status = storage_->allocate(run, 12, DType::c128, Device::cuda, {shape_.ny, shape_.nx});
          if (is_ok(status))
            status = storage_->allocate(run, 13, DType::c128, Device::cuda, {batch, fft_length_});
          if (is_ok(status))
            status = storage_->allocate(run, 14, DType::c64, Device::cuda, {batch, fft_length_});
          if (is_ok(status)) {
            int active = -1;
            status = cuda_status(cudaGetDevice(&active));
            if (is_ok(status) && active != storage_->stream.device_id())
              status = invalid("SAR backprojection active CUDA device differs");
          }
          if (is_ok(status)) status = fft_plan_.make(fft_length_, batch);
          if (is_ok(status) && fft_plan_.workspace_bytes > static_cast<std::size_t>(INT64_MAX))
            status = invalid("SAR backprojection FFT workspace exceeds int64");
          if (is_ok(status) && fft_plan_.workspace_bytes)
            status = storage_->allocate(run,
                                        15,
                                        DType::u8,
                                        Device::cuda,
                                        {static_cast<std::int64_t>(fft_plan_.workspace_bytes)});
          if (is_ok(status))
            status = fft_plan_.attach(fft_plan_.workspace_bytes ? storage_->data(15) : nullptr,
                                      storage_->stream.handle());
        }
        if (td_ && is_ok(status))
          status = td_fft_.prepare(run,
                                   storage_->stream,
                                   td_config_.input_samples,
                                   td_config_.fft_length,
                                   std::min<std::int32_t>(pulse_count, kMaximumWindows));
        if (!is_ok(status)) return fail(status);

        // The stage's own windows and scale; prepare() replaces scale and
        // energy with the sealed reference's values.
        try {
          double* pulse_window = static_cast<double*>(storage_->data(8));
          double* frequency_window = static_cast<double*>(storage_->data(7));
          weights(*params_, "pulse_window", "pulse_weights", pulse_count, pulse_window);
          weights(*params_,
                  "frequency_window",
                  "frequency_weights",
                  frequency_count,
                  frequency_window);
          double pulse_sum = 0, frequency_sum = 0;
          for (int i = 0; i < pulse_count; ++i) pulse_sum += pulse_window[i];
          for (int i = 0; i < frequency_count; ++i) {
            frequency_sum += frequency_window[i];
            frequency_energy_ += frequency_window[i] * frequency_window[i];
          }
          const double denominator = pulse_sum * frequency_sum;
          require(std::isfinite(denominator) && denominator > 0 && std::isfinite(frequency_energy_),
                  "SAR window normalization overflows");
          scale_ = 1 / denominator;
          require(std::isfinite(scale_) && scale_ > 0, "SAR normalization underflows");
        } catch (const ParamError& error) {
          return fail(invalid(error.message));
        } catch (...) {
          return fail(failure(StatusCode::internal, "SAR window setup failed"));
        }

        status = storage_->use(storage_->stream.handle());
        if (!is_ok(status)) return fail(status);
        status = cuda_status(
            cudaMemsetAsync(storage_->data(0),
                            0,
                            static_cast<std::size_t>(pulse_count) * frequency_count * sizeof(c64),
                            storage_->stream.handle()));
        if (!backprojection_ && is_ok(status))
          status = cuda_status(cudaMemsetAsync(storage_->data(11),
                                               0,
                                               4 * pixels * sizeof(double),
                                               storage_->stream.handle()));
        if (backprojection_ && is_ok(status))
          status = cuda_status(cudaMemsetAsync(storage_->data(12),
                                               0,
                                               pixels * sizeof(c128),
                                               storage_->stream.handle()));
        if (is_ok(status))
          status = cuda_status(
              cudaMemcpyAsync(storage_->data(4),
                              frequency_weights(),
                              static_cast<std::size_t>(frequency_count) * sizeof(double),
                              cudaMemcpyHostToDevice,
                              storage_->stream.handle()));
        if (is_ok(status))
          status =
              cuda_status(cudaMemcpyAsync(storage_->data(5),
                                          pulse_weights(),
                                          static_cast<std::size_t>(pulse_count) * sizeof(double),
                                          cudaMemcpyHostToDevice,
                                          storage_->stream.handle()));
        if (is_ok(status)) status = storage_->synchronize();
        if (!is_ok(status)) return fail(status);
        discovered_ = true;
        return success();
      }

      // Validate the next collection slice and admit its work, append its
      // history and geometry, and enqueue the image of the collection so far.
      // No allocation or host wait. The block is committed only after a
      // successful launch and publish. The previous TD snapshot is invalidated
      // first; only this block's successful readback enqueue publishes a new one.
      Status execute(BlockContext& ctx, const Inputs& values, Outputs& result) noexcept override {
        if (td_ && reference_) invalidate_sar_td_snapshot(*reference_);
        if (!is_ok(fault_)) return fault_;
        const PulseBlock* pulse = input<PulseBlock>(values, 0, kPulseBlockId);
        const SignalBlock* signal = input<SignalBlock>(values, 1, kSignalBlockId);
        if (!prepared_ || !pulse || !signal) return fail(invalid("SAR input is absent"));
        Status status = collection_.validate_inputs(ctx,
                                                    *pulse,
                                                    *signal,
                                                    td_ ? Domain::fast_time : Domain::fd_stepped,
                                                    td_);
        if (!is_ok(status)) return fail(status);
        if (!td_ && !(pulse->header.presence & kHasSarGroup))
          return fail(invalid("SAR input has no declared SRP group"));
        status = validate_sar_reference(*reference_, *pulse, *signal);
        if (!is_ok(status)) return fail(status);
        status = geometry_admission(*pulse);
        if (!is_ok(status)) return fail(status);

        const std::int32_t pulse_count = collection_.profile.planned_windows;
        const int frequency_count = frequencies();
        double* staging = static_cast<double*>(storage_->data(6));
        const std::int32_t count = pulse->header.window_count;
        if (td_ && count > std::min<std::int32_t>(pulse_count, kMaximumWindows))
          return fail(invalid("SAR TD block exceeds its prepared FFT batch"));
        collection_.header(product_, *pulse, *signal, RasterKind::sar_image, shape_.ny, shape_.nx);
        status = output_views(ctx);
        if (is_ok(status)) status = admit(ctx, *pulse, *signal);
        if (!is_ok(status)) return fail(status);
        TensorView matched{};
        status = use_sar_reference(*reference_, ctx.stream(), matched);
        if (!is_ok(status)) return fail(status);

        // Stage the TX, RX and SRP positions rebased to pixel (0, 0); TD also
        // exports the absolute TX and RX phase centers.
        for (int i = 0; i < count; ++i) {
          const int row = collection_.contributed + i;
          const int source = td_ ? nominal_row(*pulse, i) : i;
          const std::array<double, 3> receive = receive_position(*pulse, i);
          for (int axis = 0; axis < 3; ++axis) {
            const std::size_t index = static_cast<std::size_t>(i) * 3 + axis;
            const double tx =
                host_double(pulse->tx.TxPos, static_cast<std::size_t>(source) * 3 + axis);
            const double rx = td_ ? receive[axis] : host_double(pulse->windows.RcvPos, index);
            const double srp = td_ ? srps()[static_cast<std::size_t>(row) * 3 + axis]
                                   : host_double(pulse->sar.SRPPos, index);
            if (td_) {
              double* exported = static_cast<double*>(storage_->data(10));
              exported[static_cast<std::size_t>(i) * 3 + axis] = tx;
              exported[static_cast<std::size_t>(
                           std::min<std::int32_t>(pulse_count, kMaximumWindows)) *
                           3 +
                       static_cast<std::size_t>(i) * 3 + axis] = rx;
            }
            staging[static_cast<std::size_t>(row) * 3 + axis] =
                static_cast<double>(static_cast<long double>(tx) - origin_m_[axis]);
            staging[static_cast<std::size_t>(pulse_count) * 3 + static_cast<std::size_t>(row) * 3 +
                    axis] = static_cast<double>(static_cast<long double>(rx) - origin_m_[axis]);
            staging[static_cast<std::size_t>(pulse_count) * 6 + static_cast<std::size_t>(row) * 3 +
                    axis] = static_cast<double>(static_cast<long double>(srp) - origin_m_[axis]);
          }
        }
        fill_metadata(*signal);
        status = validate(product_);
        if (!is_ok(status)) return fail(status);

        // Append this block's history rows and geometry, then add them to the
        // image.
        status = storage_->use(ctx.stream());
        if (!is_ok(status)) return fail(status);
        if (td_) {
          TensorView history{};
          status = storage_->view(0, history);
          if (is_ok(status))
            status = td_fft_.apply(*pulse,
                                   *signal,
                                   td_config_,
                                   collection_.contributed,
                                   clock_,
                                   history,
                                   ctx.exec);
        } else
          status = cuda_status(cudaMemcpyAsync(
              static_cast<c64*>(storage_->data(0)) +
                  static_cast<std::size_t>(collection_.contributed) * frequency_count,
              signal->data.data,
              static_cast<std::size_t>(count) * frequency_count * sizeof(c64),
              cudaMemcpyDeviceToDevice,
              ctx.stream()));
        for (std::size_t index = 1; index <= 3 && is_ok(status); ++index) {
          const std::size_t offset = static_cast<std::size_t>(collection_.contributed) * 3;
          status = cuda_status(cudaMemcpyAsync(
              static_cast<double*>(storage_->data(index)) + offset,
              staging + (index - 1) * static_cast<std::size_t>(pulse_count) * 3 + offset,
              static_cast<std::size_t>(count) * 3 * sizeof(double),
              cudaMemcpyHostToDevice,
              ctx.stream()));
        }
        if (!is_ok(status)) return fail(status);
        const ImageGrid grid{{x_direction_[0], x_direction_[1], x_direction_[2]},
                             {y_direction_[0], y_direction_[1], y_direction_[2]},
                             dx_m_,
                             dy_m_,
                             first_rf_hz(),
                             rf_step_hz(),
                             scale_,
                             shape_.nx,
                             shape_.ny,
                             frequency_count,
                             collection_.contributed,
                             product_.contributing_windows,
                             clock_};
        if (backprojection_) {
          status = backproject(ctx, count, static_cast<const c64*>(matched.data));
          if (!is_ok(status)) return fail(status);
        } else {
          const std::size_t elements = static_cast<std::size_t>(shape_.nx) * shape_.ny;
          const unsigned blocks = static_cast<unsigned>(
              std::min<std::size_t>(elements / 128 + (elements % 128 != 0), INT32_MAX));
          status = refocus(blocks,
                           ctx.stream(),
                           static_cast<const c64*>(storage_->data(0)),
                           static_cast<const double*>(storage_->data(1)),
                           static_cast<const double*>(storage_->data(2)),
                           static_cast<const double*>(storage_->data(3)),
                           static_cast<const double*>(storage_->data(4)),
                           static_cast<const double*>(storage_->data(5)),
                           static_cast<const c64*>(matched.data),
                           grid,
                           static_cast<c64*>(product_.data.data),
                           static_cast<double*>(storage_->data(11)));
          if (!is_ok(status)) return fail(status);
        }

        SarTdSnapshot snapshot{};
        if (td_) {
          // Copy only this block's history rows to pinned memory. The image
          // event orders the copy before host readers; block_retired keeps it
          // from being overwritten while they read.
          status = storage_->view(9, snapshot.history);
          if (is_ok(status)) {
            snapshot.history.shape[0] = count;
            TensorView phase_centers{};
            status = storage_->view(10, phase_centers);
            snapshot.tx_phase_centers = phase_centers;
            snapshot.tx_phase_centers.rank = 2;
            snapshot.tx_phase_centers.shape[0] = count;
            snapshot.tx_phase_centers.shape[1] = 3;
            snapshot.tx_phase_centers.shape[2] = 0;
            snapshot.rx_phase_centers = snapshot.tx_phase_centers;
            snapshot.rx_phase_centers.data =
                static_cast<double*>(phase_centers.data) +
                static_cast<std::size_t>(std::min<std::int32_t>(pulse_count, kMaximumWindows)) * 3;
            if (is_ok(status))
              status = cuda_status(cudaMemcpyAsync(
                  snapshot.history.data,
                  static_cast<const c64*>(storage_->data(0)) +
                      static_cast<std::size_t>(collection_.contributed) * frequency_count,
                  static_cast<std::size_t>(count) * frequency_count * sizeof(c64),
                  cudaMemcpyDeviceToHost,
                  ctx.stream()));
          }
          if (!is_ok(status)) return fail(status);
        }

        status = publish(result, 0, kComplexRasterBlockId, &product_, sizeof(product_));
        if (!is_ok(status)) return fail(status);
        if (td_) {
          status = publish_sar_td_snapshot(*reference_, pulse->header, snapshot);
          if (!is_ok(status)) return fail(status);
        }
        collection_.commit(*pulse, *signal);
        return success();
      }

      // Wait for queued work, then report an incomplete collection. An
      // earlier failure takes priority.
      Status finish(const RunContext&) noexcept override {
        const Status fft_completion = td_fft_.synchronize();
        if (!is_ok(fft_completion)) return fail(fft_completion);
        const Status completion = storage_ ? storage_->synchronize() : success();
        if (!is_ok(completion)) return fail(completion);
        if (!is_ok(fault_)) return fault_;
        return prepared_ ? collection_.finish() : success();
      }
    };
  }  // namespace

  // Register the FD and TD image stages; both share the SAR class and kernel.
  Status register_sar_processing_stage(Registry& registry) noexcept {
    Status status = registry.add_stage(
        {kPhysicalMetadata,
         &kSchema,
         {nullptr,
          [](void*, const Params&, IStage*& out) noexcept { return create_stage<SAR>(out); },
          delete_stage},
         {},
         true});
    if (!is_ok(status)) return status;
    return registry.add_stage(
        {kTdMetadata,
         &kSchema,
         {nullptr,
          [](void*, const Params&, IStage*& out) noexcept { return create_stage<SAR>(out, true); },
          delete_stage},
         {},
         true});
  }
}  // namespace curf::scene::detail
