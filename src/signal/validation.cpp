// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <curf/signal/validation.hpp>

#include "src/common/contract_validation.hpp"

namespace curf {
  namespace {
    // A taper record names a known family with only that family's parameters
    // and finite gains; ENBW is NaN only when the weights sum to zero. An
    // unreported record is all zero.
    bool taper_record(const TaperRecord& record) noexcept {
      for (std::uint8_t value : record.reserved)
        if (value) return false;
      const TaperFamily family = record.family;
      if (family == TaperFamily::unreported)
        return (record.nbar == 0) && record.sidelobe_db == 0 && record.beta == 0 &&
               record.coherent_gain == 0 && record.enbw_bins == 0 &&
               !std::signbit(record.sidelobe_db) && !std::signbit(record.beta) &&
               !std::signbit(record.coherent_gain) && !std::signbit(record.enbw_bins);
      if (family > TaperFamily::custom) return false;
      const bool taylor = family == TaperFamily::taylor;
      if ((taylor ? record.nbar < 1 : record.nbar != 0) ||
          (taylor || family == TaperFamily::chebyshev
               ? record.sidelobe_db <= 0 || !std::isfinite(record.sidelobe_db)
               : record.sidelobe_db != 0) ||
          (family == TaperFamily::kaiser ? record.beta < 0 || !std::isfinite(record.beta)
                                         : record.beta != 0))
        return false;
      return std::isfinite(record.coherent_gain) &&
             (std::isfinite(record.enbw_bins) ||
              (std::isnan(record.enbw_bins) && record.coherent_gain == 0));
    }

  }  // namespace

  Status validate(const PulseArrayBlock& block) noexcept {
    return validate(block, ContractLocation::internal_device);
  }

  // [channel, pulse, range] layout, window count and address arithmetic. An
  // empty payload has null data.
  Status validate(const PulseArrayBlock& block, ContractLocation location) noexcept {
    Status status = validate(block.header, kPulseArrayBlockId);
    if (!is_ok(status)) return status;

    if (block.header.presence != 0 || block.data.rank != 3 ||
        block.data.shape[1] != block.header.window_count)
      return failure(StatusCode::invalid_argument, "invalid pulse-array header or shape");
    for (std::uint8_t value : block.reserved)
      if (value != 0)
        return failure(StatusCode::invalid_argument, "nonzero pulse-array reserved byte");
    if (!taper_record(block.range_taper))
      return failure(StatusCode::invalid_argument, "invalid pulse-array range taper");

    status = dense_metadata(block.data);
    if (!is_ok(status)) return status;

    const Device device = block.data.device;
    if ((location == ContractLocation::internal_device && device != Device::cuda &&
         device != Device::cuda_managed) ||
        (location == ContractLocation::host_export && device != Device::host &&
         device != Device::host_pinned) ||
        (location != ContractLocation::internal_device &&
         location != ContractLocation::host_export))
      return failure(StatusCode::invalid_argument, "pulse-array memory category differs");

    TensorLayout layout;
    status = dense_layout(block.data.dtype, {block.data.shape, block.data.rank}, layout);
    if (!is_ok(status)) return status;

    const auto address = reinterpret_cast<std::uintptr_t>(block.data.data);
    if ((!layout.bytes && block.data.data != nullptr) ||
        layout.bytes > std::numeric_limits<std::uintptr_t>::max() - address)
      return failure(StatusCode::invalid_argument, "invalid pulse-array payload span");
    if (block.data.dtype != DType::f32 && block.data.dtype != DType::f64 &&
        block.data.dtype != DType::c64 && block.data.dtype != DType::c128)
      return failure(StatusCode::not_supported, "unsupported pulse-array dtype");
    return success();
  }

  // Host row descriptors and bin-spacing metadata. The radial-velocity step may
  // be negative; range and Doppler steps are positive. Labels and clustering
  // results are not checked.
  Status validate(const DetectionClustersBlock& block) noexcept {
    Status status = validate(block.header, kDetectionClustersBlockId);
    if (!is_ok(status)) return status;

    if (block.header.presence || block.cluster_count < 0 ||
        (block.policy != DetectionMapPolicy::inclusive &&
         block.policy != DetectionMapPolicy::strict))
      return failure(StatusCode::invalid_argument, "invalid detection-cluster header");
    for (const std::uint8_t byte : block.reserved)
      if (byte) return failure(StatusCode::invalid_argument, "nonzero cluster reserved byte");
    for (const std::int64_t extent : block.source_shape)
      if (extent <= 0 || extent > INT32_MAX)
        return failure(StatusCode::invalid_argument, "invalid cluster source shape");

    TensorLayout source;
    status = dense_layout(DType::c64, block.source_shape, source);
    if (!is_ok(status)) return status;

    const std::int64_t row_count = block.samples.shape[0];
    const std::int64_t core_count = block.core_indices.shape[0];
    if (row_count < 0 || static_cast<std::uint64_t>(row_count) > source.elements ||
        block.cluster_count > row_count || core_count < 0 || core_count > row_count)
      return failure(StatusCode::invalid_argument, "invalid cluster row counts");

    const MapAxes& axes = block.axes;
    if (axes.geometry != LinkGeometry::monostatic && axes.geometry != LinkGeometry::bistatic)
      return failure(StatusCode::invalid_argument, "invalid cluster axes geometry");
    for (const std::uint8_t byte : axes.reserved)
      if (byte) return failure(StatusCode::invalid_argument, "nonzero cluster axes reserved byte");
    if (!std::isfinite(axes.range_origin_m))
      return failure(StatusCode::invalid_argument, "invalid cluster range origin");
    for (double step : {axes.range_bin_spacing_m, axes.doppler_bin_spacing_hz})
      if (!std::isfinite(step) || step <= 0)
        return failure(StatusCode::invalid_argument, "invalid cluster physical spacing");
    if (!std::isfinite(axes.velocity_bin_spacing_mps) || axes.velocity_bin_spacing_mps == 0)
      return failure(StatusCode::invalid_argument, "invalid cluster radial velocity spacing");
    if (axes.doppler_zero_bin < 0 || axes.doppler_zero_bin >= block.source_shape[1])
      return failure(StatusCode::invalid_argument, "invalid cluster Doppler origin");

    status = host_expected(block.samples, DType::i64, {row_count, 3}, "invalid cluster samples");
    if (is_ok(status))
      status = host_expected(block.labels, DType::i64, {row_count}, "invalid cluster labels");
    if (is_ok(status))
      status = host_expected(block.core_indices, DType::i64, {core_count}, "invalid cluster cores");
    for (const TensorView* view : {&block.weights, &block.noise_estimate, &block.phase})
      if (is_ok(status))
        status = host_expected(*view, DType::f32, {row_count}, "invalid cluster row values");
    if (is_ok(status))
      status = host_expected(block.physical_coordinates,
                             DType::f64,
                             {row_count, 3},
                             "invalid cluster coordinates");
    if (!is_ok(status)) return status;

    for (const TensorView* view : {&block.samples,
                                   &block.labels,
                                   &block.weights,
                                   &block.noise_estimate,
                                   &block.phase,
                                   &block.core_indices,
                                   &block.physical_coordinates}) {
      TensorLayout layout;
      status = dense_layout(view->dtype, {view->shape, view->rank}, layout);
      if (!is_ok(status)) return status;

      const auto address = reinterpret_cast<std::uintptr_t>(view->data);
      if ((layout.bytes && address % dtype_size(view->dtype)) ||
          layout.bytes > std::numeric_limits<std::uintptr_t>::max() - address)
        return failure(StatusCode::invalid_argument, "invalid cluster field address span");
    }
    return status;
  }

  Status validate(const DetectionMapBlock& block) noexcept {
    return validate(block, ContractLocation::internal_device);
  }

  // Input envelopes omit the three result maps; result envelopes share shape,
  // device and the matching real precision. No map values are read.
  Status validate(const DetectionMapBlock& block, ContractLocation location) noexcept {
    Status status = validate(block.header, kDetectionMapBlockId);
    if (!is_ok(status)) return status;

    if ((block.header.presence != 0 && block.header.presence != kDetectionMapsPresent) ||
        (block.policy != DetectionMapPolicy::inclusive &&
         block.policy != DetectionMapPolicy::strict) ||
        (!block.header.presence && block.policy != DetectionMapPolicy::inclusive))
      return failure(StatusCode::invalid_argument, "invalid detection-map presence or policy");
    for (std::uint8_t value : block.reserved)
      if (value)
        return failure(StatusCode::invalid_argument, "nonzero detection-map reserved byte");
    if (!taper_record(block.doppler_window) || !taper_record(block.range_taper))
      return failure(StatusCode::invalid_argument, "invalid detection-map window record");
    if (location != ContractLocation::internal_device && location != ContractLocation::host_export)
      return failure(StatusCode::invalid_argument, "unknown detection-map location");

    const TensorView* views[] = {&block.rdmap,
                                 &block.power,
                                 &block.noise_estimate,
                                 &block.rdmap_detects};
    // Every structural check precedes the supported-dtype check.
    for (std::size_t i = 0; i < std::size(views); ++i) {
      const TensorView& view = *views[i];
      if (i && !block.header.presence) {
        status = absent_field(view, "input detection-map result must be absent");
        if (!is_ok(status)) return status;
        continue;
      }

      if (view.rank != 3)
        return failure(StatusCode::invalid_argument, "detection-map rank must be three");
      status = dense_metadata(view);
      if (!is_ok(status)) return status;
      if ((location == ContractLocation::internal_device && view.device != Device::cuda &&
           view.device != Device::cuda_managed) ||
          (location == ContractLocation::host_export && view.device != Device::host &&
           view.device != Device::host_pinned))
        return failure(StatusCode::invalid_argument, "detection-map memory category differs");

      TensorLayout layout;
      status = dense_layout(view.dtype, {view.shape, view.rank}, layout);
      if (!is_ok(status)) return status;
      const auto address = reinterpret_cast<std::uintptr_t>(view.data);
      if ((!layout.bytes && view.data) ||
          layout.bytes > std::numeric_limits<std::uintptr_t>::max() - address)
        return failure(StatusCode::invalid_argument, "invalid detection-map payload span");

      if (i) {
        if (view.device_id != block.rdmap.device_id)
          return failure(StatusCode::invalid_argument, "detection-map device IDs differ");
        for (std::size_t axis = 0; axis < 3; ++axis)
          if (view.shape[axis] != block.rdmap.shape[axis])
            return failure(StatusCode::invalid_argument, "detection-map shapes differ");
      }
    }

    const DType dtype = block.rdmap.dtype;
    if (dtype != DType::f32 && dtype != DType::f64 && dtype != DType::c64 && dtype != DType::c128)
      return failure(StatusCode::not_supported, "unsupported detection-map dtype");
    if (block.header.presence) {
      const DType real = dtype == DType::f32 || dtype == DType::c64 ? DType::f32 : DType::f64;
      for (std::size_t i = 1; i < std::size(views); ++i)
        if (views[i]->dtype != real)
          return failure(StatusCode::invalid_argument, "detection-map component dtype differs");
    }

    // Doppler bins need not match the receive-window count, and tnow is opaque
    // binary64 caller data (nonfinite values and -0 included).
    return success();
  }

  namespace {
    // Units, phase sign, sampling and loop-order metadata, independent of the
    // payload location. internal tightens the unit/dtype conventions only.
    Status signal_header(const SignalBlockHeader& header, bool internal) noexcept {
      const Status status = contract(header.contract, kSignalBlockId);
      if (!is_ok(status)) return status;

      // Dechirped FMCW keeps normalized, dimensionless amplitudes through
      // native processing; other internal domains use sqrt(W) or ADC counts.
      const bool normalized_fmcw = header.domain == Domain::dechirped &&
                                   header.unit == SampleUnit::normalized &&
                                   (header.dtype == DType::c64 || header.dtype == DType::c128);
      if (header.domain > Domain::one_way || header.unit > SampleUnit::normalized ||
          header.window_order > WindowOrder::fmcw_loop_major || header.n_ch < 0 ||
          header.n_win < 0 || header.n_samp < 0 || header.phase_sgn != -1 ||
          !std::isfinite(header.axis0) || !std::isfinite(header.axis_step) ||
          header.axis_step <= 0.0 || !std::isfinite(header.noise_power) ||
          header.noise_power < 0.0 || !std::isfinite(header.cal_constant) ||
          header.cal_constant < 0.0 ||
          (!std::isnan(header.nesz_m2) &&
           (!std::isfinite(header.nesz_m2) || header.nesz_m2 < 0.0)) ||
          header.reserved1 != 0 ||
          (header.domain != Domain::fd_stepped && !std::isnan(header.nesz_m2)) ||
          (internal && header.unit != SampleUnit::sqrt_w && header.unit != SampleUnit::counts &&
           !normalized_fmcw))
        return failure(StatusCode::invalid_argument, "invalid signal metadata");
      if (header.dtype != DType::c64 && header.dtype != DType::c128 && header.dtype != DType::ci16)
        return failure(StatusCode::invalid_argument, "unsupported signal dtype");
      if (internal && (header.dtype == DType::ci16) != (header.unit == SampleUnit::counts))
        return failure(StatusCode::invalid_argument, "ADC counts require ci16 and conversely");

      if (header.window_order == WindowOrder::fmcw_loop_major) {
        if (header.domain != Domain::dechirped || header.chirps_per_loop == 0 ||
            header.loops == 0 ||
            static_cast<std::uint64_t>(header.chirps_per_loop) * header.loops !=
                static_cast<std::uint64_t>(header.n_win))
          return failure(StatusCode::invalid_argument, "invalid FMCW window order");
      } else if (header.chirps_per_loop != 0 || header.loops != 0) {
        return failure(StatusCode::invalid_argument,
                       "physical window order has no loop dimensions");
      }

      for (std::uint8_t value : header.reserved0)
        if (value != 0)
          return failure(StatusCode::invalid_argument, "nonzero signal reserved byte");
      for (std::uint8_t value : header.reserved)
        if (value != 0)
          return failure(StatusCode::invalid_argument, "nonzero signal reserved byte");
      return success();
    }
  }  // namespace

  // Match the dense [channel, window, sample] payload to its header. Host and
  // device payloads are both accepted; pending CUDA work is not waited on.
  Status validate(const SignalBlock& block, bool internal) noexcept {
    const SignalBlockHeader& header = block.header;
    const Status status = signal_header(header, internal);
    if (!is_ok(status)) return status;

    if (block.data.device != Device::cuda && block.data.device != Device::cuda_managed &&
        block.data.device != Device::host && block.data.device != Device::host_pinned)
      return failure(StatusCode::invalid_argument, "invalid signal memory category");
    CURF_EXPECT(block.data,
                header.dtype,
                block.data.device,
                header.n_ch,
                header.n_win,
                header.n_samp);
    return success();
  }

  // Host curve descriptors and device table layouts. Curve references and
  // bank rows are checked; table sample values are not read.
  // host rows; the scheduling producer and its consumers enforce that.
  // The short names tx, win, sar, dev and v appear in error messages.
  Status validate(const SignalDescription& signal) noexcept {
    for (const double value : {signal.noise_power,
                               signal.noise_bandwidth_hz,
                               signal.fd_fourier_scale_s,
                               signal.fd_noise_interval_s,
                               signal.sample_rate_hz,
                               signal.quantization_step})
      if (!std::isfinite(value) || value < 0)
        return failure(StatusCode::invalid_argument,
                       "signal description values must be finite and nonnegative");
    if (signal.gate_enabled &&
        (!std::isfinite(signal.gate_s.begin_s) || !std::isfinite(signal.gate_s.end_s) ||
         signal.gate_s.begin_s >= signal.gate_s.end_s))
      return failure(StatusCode::invalid_argument, "signal description gate is invalid");
    if (signal.blank_count && !signal.blanks_s)
      return failure(StatusCode::invalid_argument, "signal description blanks are absent");
    return success();
  }

  namespace {
    // Reserved ABI padding must be zero; it is not extension storage.
    template <std::size_t N>
    bool zero_bytes(const std::uint8_t (&bytes)[N]) noexcept {
      return std::ranges::all_of(bytes, [](std::uint8_t value) { return value == 0; });
    }

    // A bounded, zero-padded identifier of [A-Za-z0-9._+-] characters; a
    // stable metadata token, not free text.
    bool raster_identifier(const char (&value)[64]) noexcept {
      const auto* terminal = static_cast<const char*>(std::memchr(value, '\0', sizeof(value)));
      if (!terminal || terminal == value) return false;

      for (const char* cursor = value; cursor != terminal; ++cursor) {
        const auto character = static_cast<unsigned char>(*cursor);
        if ((character < 'a' || character > 'z') && (character < 'A' || character > 'Z') &&
            (character < '0' || character > '9') && character != '.' && character != '_' &&
            character != '-' && character != '+')
          return false;
      }
      for (const char* cursor = terminal; cursor != value + sizeof(value); ++cursor)
        if (*cursor) return false;
      return true;
    }

    // A pinned f64 axis must be finite and strictly increasing, in meters.
    // This reads host data, not a CUDA buffer.
    Status raster_axis(const RasterAxis& axis, std::int32_t count) noexcept {
      if (axis.kind > RasterAxisKind::scene_y || axis.unit != RasterAxisUnit::meters ||
          !zero_bytes(axis.reserved))
        return failure(StatusCode::invalid_argument, "invalid raster axis metadata");
      const Status status = expected(axis.values,
                                     DType::f64,
                                     Device::host_pinned,
                                     {count},
                                     "invalid pinned raster axis");
      if (!is_ok(status)) return status;

      for (std::int32_t i = 0; i < count; ++i)
        if (!std::isfinite(raster_scalar<double>(axis.values, i)) ||
            (i &&
             raster_scalar<double>(axis.values, i) <= raster_scalar<double>(axis.values, i - 1)))
          return failure(StatusCode::invalid_argument, "raster axis must be finite and increasing");
      return success();
    }

    // Scene frame and image-plane basis; the basis must be orthonormal.
    Status raster_frame_and_basis(const ComplexRasterBlock& block) noexcept {
      if (std::memchr(block.frame.crs, '\0', sizeof(block.frame.crs)) == nullptr)
        return failure(StatusCode::invalid_argument, "unterminated raster scene CRS");
      double x_dot_x = 0, y_dot_y = 0, x_dot_y = 0;
      for (std::size_t i = 0; i < 3; ++i) {
        if (!std::isfinite(block.frame.reference_anchor[i]) ||
            !std::isfinite(block.frame.recenter_origin[i]) ||
            !std::isfinite(block.grid_origin_scene[i]) ||
            !std::isfinite(block.grid_x_direction[i]) || !std::isfinite(block.grid_y_direction[i]))
          return failure(StatusCode::invalid_argument, "nonfinite raster scene or grid geometry");
        x_dot_x += block.grid_x_direction[i] * block.grid_x_direction[i];
        y_dot_y += block.grid_y_direction[i] * block.grid_y_direction[i];
        x_dot_y += block.grid_x_direction[i] * block.grid_y_direction[i];
      }
      if (std::abs(x_dot_x - 1) > 1e-12 || std::abs(y_dot_y - 1) > 1e-12 ||
          std::abs(x_dot_y) > 1e-12)
        return failure(StatusCode::invalid_argument, "raster image basis is not orthonormal");
      return success();
    }

    // The full collection membership stays explicit even when the header covers
    // a sub-block: consecutive window indices, unique transmission IDs, and
    // nondecreasing times with ties ordered by ID.
    Status raster_source_identities(const ComplexRasterBlock& block) noexcept {
      CURF_EXPECT(block.source_window_index,
                  DType::i64,
                  Device::host_pinned,
                  block.collection_windows);
      CURF_EXPECT(block.source_transmission_id,
                  DType::i64,
                  Device::host_pinned,
                  block.collection_windows);
      CURF_EXPECT(block.source_time_s, DType::f64, Device::host_pinned, block.collection_windows);
      for (std::int32_t i = 0; i < block.collection_windows; ++i) {
        const auto window_index = raster_scalar<std::int64_t>(block.source_window_index, i);
        const auto transmission_id = raster_scalar<std::int64_t>(block.source_transmission_id, i);
        const auto time_s = raster_scalar<double>(block.source_time_s, i);
        const double prior_time_s = i ? raster_scalar<double>(block.source_time_s, i - 1) : time_s;
        if (window_index != block.collection_first_window + i || transmission_id < 0 ||
            !std::isfinite(time_s) ||
            (i && (time_s < prior_time_s ||
                   (time_s == prior_time_s &&
                    transmission_id <=
                        raster_scalar<std::int64_t>(block.source_transmission_id, i - 1)))))
          return failure(StatusCode::invalid_argument, "invalid raster source identities or times");
        for (std::int32_t j = 0; j < i; ++j)
          if (raster_scalar<std::int64_t>(block.source_transmission_id, j) == transmission_id)
            return failure(StatusCode::invalid_argument, "duplicate raster transmission identity");
      }
      CURF_EXPECT(block.source_srp, DType::f64, Device::host_pinned, block.collection_windows, 3);
      for (std::int64_t i = 0; i < static_cast<std::int64_t>(block.collection_windows) * 3; ++i)
        if (!std::isfinite(raster_scalar<double>(block.source_srp, i)))
          return failure(StatusCode::invalid_argument, "nonfinite raster source SRP");
      return success();
    }

    // Window and FFT metadata span the complete planned collection; padding may
    // lengthen an FFT but cannot stand in for missing windows.
    Status raster_processing_dimensions(const ComplexRasterBlock& block) noexcept {
      const RasterProcessing& processing = block.processing;
      if (processing.fft_length_x < 0 || processing.fft_length_y < 0 ||
          processing.window_length_x < 0 || processing.window_length_y < 0 ||
          processing.window_x > RasterWindow::explicit_weights ||
          processing.window_y > RasterWindow::explicit_weights ||
          !zero_bytes(processing.reserved) || !raster_identifier(processing.normalization_id) ||
          !std::isfinite(processing.fft_scale_x) || processing.fft_scale_x <= 0 ||
          !std::isfinite(processing.fft_scale_y) || processing.fft_scale_y <= 0 ||
          !std::isfinite(processing.sum_scale) || processing.sum_scale <= 0 ||
          (!processing.fft_length_x && processing.fft_scale_x != 1) ||
          (!processing.fft_length_y && processing.fft_scale_y != 1))
        return failure(StatusCode::invalid_argument, "invalid raster processing metadata");
      if (processing.window_length_x != block.source_signal.n_samp ||
          processing.window_length_y != block.collection_windows)
        return failure(StatusCode::invalid_argument,
                       "raster windows differ from source dimensions");
      if ((processing.fft_length_x && processing.fft_length_x < block.source_signal.n_samp) ||
          (processing.fft_length_y && processing.fft_length_y < block.collection_windows))
        return failure(StatusCode::invalid_argument, "invalid image transform dimensions");
      // Physical TD SAR keeps its real time-domain source header, internal or
      // exported. Its RF/matched weights are not an Ns-sample time taper, so
      // the X window must be rectangular with an unscaled FFT.
      if (block.source_signal.domain == Domain::fast_time &&
          (processing.fft_length_x < block.source_signal.n_samp || processing.fft_length_x <= 0 ||
           processing.fft_scale_x != 1 || processing.window_x != RasterWindow::rectangular ||
           block.window_x.rank || block.window_x.data))
        return failure(StatusCode::invalid_argument, "invalid TD SAR time-window/FFT metadata");
      return success();
    }
  }  // namespace

  Status validate(const ComplexRasterBlock& block) noexcept {
    return validate(block, ContractLocation::internal_device);
  }

  // The raster contract for device and host exports. Readable host axes, source
  // identities and windows are checked after their layouts; the complex
  // samples themselves are not read.
  Status validate(const ComplexRasterBlock& block, ContractLocation location) noexcept {
    Status status = validate(block.header, kComplexRasterBlockId);
    if (!is_ok(status)) return status;
    if (location != ContractLocation::internal_device && location != ContractLocation::host_export)
      return failure(StatusCode::invalid_argument, "unknown raster contract location");

    // Source signal, collection identity and header agreement.
    status = signal_header(block.source_signal, true);
    if (!is_ok(status)) return status;
    if (block.header.presence != 0 || block.kind != RasterKind::sar_image ||
        block.unit > RasterValueUnit::sqrt_m2 ||
        block.phase_reference != RasterPhaseReference::pixel_refocused ||
        block.dtype != DType::c64 || block.n_ch <= 0 || block.n_x <= 0 || block.n_y <= 0 ||
        block.collection_id == 0 || block.collection_first_window < 0 ||
        block.collection_windows <= 0 ||
        block.collection_first_window >
            std::numeric_limits<std::int64_t>::max() - block.collection_windows ||
        block.contributing_windows < 0 || block.contributing_windows > block.collection_windows ||
        block.complete > 1 ||
        (block.complete && block.contributing_windows != block.collection_windows) ||
        !zero_bytes(block.reserved0) || !zero_bytes(block.reserved1) ||
        block.source_signal.receiver_id != block.header.receiver_id ||
        block.source_signal.block_index != static_cast<std::uint64_t>(block.header.block_index) ||
        block.source_signal.n_ch != block.n_ch || block.source_signal.n_samp <= 0 ||
        block.source_signal.n_win != block.header.window_count ||
        block.header.window_begin < block.collection_first_window ||
        block.header.window_begin + block.header.window_count >
            block.collection_first_window + block.collection_windows)
      return failure(StatusCode::invalid_argument,
                     "invalid raster metadata or collection identity");

    // Payload layout and axis roles.
    const Device device =
        location == ContractLocation::internal_device ? Device::cuda : Device::host_pinned;
    CURF_EXPECT(block.data, DType::c64, device, block.n_ch, block.n_y, block.n_x);
    status = raster_axis(block.axis_x, block.n_x);
    if (!is_ok(status)) return status;
    status = raster_axis(block.axis_y, block.n_y);
    if (!is_ok(status)) return status;

    if (block.axis_x.kind != RasterAxisKind::scene_x ||
        block.axis_y.kind != RasterAxisKind::scene_y)
      return failure(StatusCode::invalid_argument, "raster axes are not scene X and scene Y");
    if (block.source_signal.domain != Domain::fd_stepped &&
        block.source_signal.domain != Domain::fast_time)
      return failure(StatusCode::invalid_argument,
                     "raster source domain is not FD stepped or fast time");

    status = raster_frame_and_basis(block);
    if (!is_ok(status)) return status;

    status = raster_source_identities(block);
    if (!is_ok(status)) return status;

    const RasterProcessing& processing = block.processing;
    status = raster_processing_dimensions(block);
    if (!is_ok(status)) return status;

    // Explicit window arrays.
    if (processing.window_x == RasterWindow::explicit_weights) {
      if (!processing.window_length_x)
        return failure(StatusCode::invalid_argument, "empty explicit raster X window");
      CURF_EXPECT(block.window_x, DType::f64, Device::host_pinned, processing.window_length_x);
    } else {
      CURF_ABSENT(block.window_x);
    }

    if (processing.window_y == RasterWindow::explicit_weights) {
      if (!processing.window_length_y)
        return failure(StatusCode::invalid_argument, "empty explicit raster Y window");
      CURF_EXPECT(block.window_y, DType::f64, Device::host_pinned, processing.window_length_y);
    } else {
      CURF_ABSENT(block.window_y);
    }

    for (const TensorView* view : {&block.window_x, &block.window_y})
      if (!absent(*view)) {
        for (std::int64_t i = 0; i < view->shape[0]; ++i)
          if (!std::isfinite(raster_scalar<double>(*view, i)))
            return failure(StatusCode::invalid_argument, "nonfinite raster window weight");
      }

    if (!std::isfinite(block.noise_power) || block.noise_power < 0)
      return failure(StatusCode::invalid_argument, "invalid raster noise power");
    return success();
  }

}  // namespace curf
