// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief FMCW range FFT, Doppler FFT and receive-combining stages.
 *
 * The FFT stages wrap the dsp::FmcwFft core and own its window and private
 * tensors; the runtime owns their outputs, whose shapes all three stages derive
 * from their input tensor at composition. Range keeps every chirp; with the
 * source's timeline and waveform bound it puts each down-ramp chirp's bins in
 * range order (a down ramp's beat is negative) and publishes the range axis of
 * its output, so the output and its axis agree for up, down and triangle
 * ramps. Doppler may first gather a regular subset of chirps (and reverse
 * range bins of an input the range FFT left unordered) and, with its timeline
 * and waveform bound, checks that subset through ITimeline and IWaveform and
 * adds the Doppler axis (MapAxes). The combine stage forms the noncoherent
 * sqrt(sum |RX|^2) map.
 *
 * Blocks of at most 512 windows may split a collection. Range transforms each
 * block's chirps, a shorter last block included. With the source models bound
 * and a bounded timeline longer than one block, Doppler's coherent interval
 * (CPI) is the timeline's planned windows: it places each block's rows at
 * their offset in a CPI buffer, in order, and on the block that completes the
 * CPI selects its chirps, transforms them and publishes one map. Without the
 * models, or with one block per collection, every block is one acquisition.
 */
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <curf/contracts/validation.hpp>
#include <curf/core/constants.hpp>
#include <curf/simulation/radio/fmcw_phase.cuh>
#include <curf/simulator/config/params.hpp>
#include <curf/simulator/config/taper_schema.hpp>
#include <curf/simulator/runtime/capacity.hpp>
#include <curf/simulator/runtime/executor.hpp>
#include <curf/simulator/runtime/factory.hpp>
#include <curf/simulator/runtime/planning.hpp>
#include <curf_internal/epoch.hpp>
#include <curf_internal/native_stream.hpp>
#include <curf_internal/native_tensor.hpp>
#include <fmcw/fmcw_fft.hpp>
#include <fmcw/kernels.hpp>
#include <initializer_list>
#include <limits>
#include <new>
#include <string_view>
#include <utility>
#include <vector>

namespace curf::fmcw_processing {
  namespace {
    constexpr ParamSchema kCount{.type = ParamType::integer,
                                 .has_minimum = true,
                                 .has_maximum = true,
                                 .minimum = integer_value(1),
                                 .maximum = integer_value(INT32_MAX)};
    constexpr ParamSchema kRealSchema{.type = ParamType::real};
    constexpr ParamSchema kEpoch{.type = ParamType::integer};
    constexpr ParamSchema kNonnegative{.type = ParamType::integer,
                                       .has_minimum = true,
                                       .minimum = integer_value(0)};
    constexpr ParamSchema kCapacity{.type = ParamType::integer,
                                    .has_minimum = true,
                                    .minimum = integer_value(1)};
    constexpr ParamSchema kBooleanSchema{.type = ParamType::boolean};
    constexpr ParamSchema kRangeWindow = radio::taper_schema(
        param_string("Window over each chirp's ADC samples before the range FFT, by family: "
                     "rectangular, hann, hamming (default), blackman, blackman_harris, taylor "
                     "(nbar, sidelobe_db), chebyshev (sidelobe_db), kaiser (beta) or custom "
                     "(coefficients, one per ADC sample). SciPy symmetric definitions; the gain "
                     "is not normalized."),
        false);
    constexpr ParamSchema kDopplerWindow = radio::taper_schema(
        param_string("Window over the selected chirps before the Doppler FFT, by family: "
                     "rectangular, hann, hamming (default), blackman, blackman_harris, taylor "
                     "(nbar, sidelobe_db), chebyshev (sidelobe_db), kaiser (beta) or custom "
                     "(coefficients, one per selected chirp). SciPy symmetric definitions; the "
                     "gain is not normalized."),
        false);
    // Receive channels, chirps and samples come from the input tensor.
    constexpr ParamField kRangeFields[] = {
        {.name = param_string("fft_size"), .schema = &kCount, .required = true},
        {.name = param_string("window"), .schema = &kRangeWindow},
        {.name = param_string("max_workspace_bytes"), .schema = &kCount}};
    constexpr ParamField kDopplerFields[] = {
        {.name = param_string("chirps"), .schema = &kCount},
        {.name = param_string("fft_size"), .schema = &kCount, .required = true},
        {.name = param_string("window"), .schema = &kDopplerWindow},
        {.name = param_string("max_workspace_bytes"), .schema = &kCount},
        {.name = param_string("reference_epoch_gps_ns"), .schema = &kEpoch},
        {.name = param_string("time_origin_s"), .schema = &kRealSchema},
        {.name = param_string("first_chirp"), .schema = &kNonnegative},
        {.name = param_string("chirp_stride"), .schema = &kCapacity},
        {.name = param_string("reverse_range_bins"), .schema = &kBooleanSchema}};
    constexpr ParamSchema kRangeSchema{.type = ParamType::object,
                                       .fields = kRangeFields,
                                       .field_count = std::size(kRangeFields)};
    constexpr ParamSchema kDopplerSchema{.type = ParamType::object,
                                         .fields = kDopplerFields,
                                         .field_count = std::size(kDopplerFields)};
    // The combined map's shape comes from the input map.
    constexpr ParamSchema kCombineSchema{.type = ParamType::object};
    constexpr PortInfo kRangeIn[] = {{"signal", kSignalBlockId, false, {}}};
    constexpr PortInfo kRangeOut[] = {{"array", kPulseArrayBlockId, false, {}}};
    constexpr PortInfo kDopplerIn[] = {{"array", kPulseArrayBlockId, false, {}}};
    constexpr PortInfo kMapPort[] = {{"rdmap", kDetectionMapBlockId, false, {}}};
    // Bound together, the source's timeline and FMCW waveform give both FFT
    // stages their axes and let Doppler check its chirp selection.
    constexpr ModelSlotInfo kSourceModels[] = {{"timeline", "ITimeline", 1, 0, 0, true},
                                               {"waveform", "IWaveform", 1, 0, 0, true}};
    constexpr StageInfo kRangeInfo{"curf.dsp_fmcw_fft.range_fft",
                                   kRangeIn,
                                   1,
                                   kRangeOut,
                                   1,
                                   kSourceModels,
                                   2,
                                   0,
                                   {},
                                   ReusePolicy::block_retired};
    // Doppler may gather a CPI's blocks before its FFT.
    constexpr StageInfo kDopplerInfo{"curf.dsp_fmcw_fft.doppler_fft",
                                     kDopplerIn,
                                     1,
                                     kMapPort,
                                     1,
                                     kSourceModels,
                                     2,
                                     kStatefulAcrossBlocks,
                                     {},
                                     ReusePolicy::block_retired};
    constexpr StageInfo kCombineInfo{"curf.dsp_fmcw_fft.rx_combine",
                                     kMapPort,
                                     1,
                                     kMapPort,
                                     1,
                                     nullptr,
                                     0,
                                     0,
                                     {},
                                     ReusePolicy::block_retired};

    // The view must be a dense CUDA c64 tensor of exactly this shape.
    Status tensor(const TensorView& view, const TensorLayout& layout, int device) {
      if (view.dtype != DType::c64 || view.device != Device::cuda || view.device_id != device ||
          view.rank != layout.rank)
        return invalid("FMCW tensor dtype, device or rank differs");
      for (unsigned i = 0; i < layout.rank; ++i)
        if (view.shape[i] != layout.shape[i]) return invalid("FMCW tensor shape differs");
      return validate_dense_view(view);
    }

    // Allocate a private tensor from the runtime pool; an empty layout (Range
    // has no fft role) stays unallocated.
    Status allocate(const RunContext& run,
                    DType dtype,
                    const TensorLayout& layout,
                    Tensor& output) {
      return layout.elements ? prepare_tensor(run,
                                              dtype,
                                              Device::cuda,
                                              {layout.shape.data(), layout.rank},
                                              output)
                             : success();
    }

    // One input, a publish callback, the prepared stream and device, and a
    // valid context header with no optional fields.
    Status check_context(const BlockContext& ctx,
                         const Inputs& inputs,
                         const Outputs& outputs,
                         const Stream& stream) {
      if (!ctx.header || reinterpret_cast<std::uintptr_t>(ctx.header) % alignof(BlockHeader) ||
          !outputs.publish_fn || inputs.count != 1 || ctx.exec.device != stream.device_id() ||
          ctx.stream() != stream.handle())
        return invalid("FMCW stage execution context differs");
      Status status = validate(*ctx.header, kPulseBlockId);
      if (is_ok(status) && ctx.header->presence)
        return invalid("FMCW stage context presence must be zero");
      return status;
    }

    struct Region {
      const void* data;
      std::size_t bytes;
    };

    // Reject any overlap among up to twelve nonempty byte regions.
    Status disjoint(std::initializer_list<Region> regions) {
      std::array<internal::ByteSpan, 12> spans{};
      std::size_t count = 0;
      for (const Region& region : regions) {
        if (!region.bytes) continue;
        const auto begin = reinterpret_cast<std::uintptr_t>(region.data);
        if (!begin || region.bytes > std::numeric_limits<std::uintptr_t>::max() - begin)
          return invalid("FMCW payload address span overflows");
        const internal::ByteSpan span{begin, region.bytes};
        if (count == spans.size()) return invalid("FMCW span count differs");
        for (std::size_t i = 0; i < count; ++i)
          if (internal::overlap(span, spans[i]))
            return invalid("FMCW input, output and private storage overlap");
        spans[count++] = span;
      }
      return success();
    }

    // Copy a dense c64 [channels, rows, width] block into rows
    // [offset, offset + rows) of a dense c64 [channels, capacity, width]
    // tensor, or (gather) those rows back out into a dense block. One copy per
    // channel, so a long CPI is not bound by the device's 2D copy pitch.
    cudaError_t copy_rows(void* destination,
                          const void* source,
                          std::int64_t channels,
                          std::int64_t rows,
                          std::int64_t capacity,
                          std::int64_t offset,
                          std::int64_t width,
                          bool gather,
                          cudaStream_t stream) noexcept {
      const std::size_t row_bytes = static_cast<std::size_t>(width) * 8;
      const std::size_t block_pitch = static_cast<std::size_t>(rows) * row_bytes;
      const std::size_t full_pitch = static_cast<std::size_t>(capacity) * row_bytes;
      const std::size_t shift = static_cast<std::size_t>(offset) * row_bytes;
      auto* to = static_cast<unsigned char*>(destination);
      const auto* from = static_cast<const unsigned char*>(source);
      for (std::int64_t channel = 0; channel < channels; ++channel) {
        const auto c = static_cast<std::size_t>(channel);
        const cudaError_t error = gather ? cudaMemcpyAsync(to + c * block_pitch,
                                                           from + c * full_pitch + shift,
                                                           block_pitch,
                                                           cudaMemcpyDeviceToDevice,
                                                           stream)
                                         : cudaMemcpyAsync(to + c * full_pitch + shift,
                                                           from + c * block_pitch,
                                                           block_pitch,
                                                           cudaMemcpyDeviceToDevice,
                                                           stream);
        if (error != cudaSuccess) return error;
      }
      return cudaSuccess;
    }

    // result_s = origin_s + (time - reference) * 1e-9, with the integer
    // nanosecond difference overflow-checked. Used as DetectionMap tnow.
    bool epoch_time(std::int64_t time_gps_ns,
                    std::int64_t reference_gps_ns,
                    double origin_s,
                    double& result_s) {
      std::int64_t difference_ns = 0;
      if (!internal::subtract_epoch_ns(time_gps_ns, reference_gps_ns, difference_ns)) return false;
      result_s = origin_s + double(difference_ns) * 1e-9;
      return std::isfinite(result_s);
    }

    // The CUDA c64 [RX, chirp or Doppler, sample or range] input tensor a
    // stage reads at `field_offset` of its only input port.
    Status input_shape(const CapacityQuery& query,
                       std::size_t field_offset,
                       std::array<std::int64_t, 3>& shape) {
      const PortCapacity* port = query.input(0);
      const TensorSpec* source = port ? port->field(field_offset) : nullptr;
      if (!source || source->dtype != DType::c64 || source->device != Device::cuda ||
          source->rank != 3)
        return invalid("FMCW input capacity must be a CUDA c64 rank-3 tensor");
      for (std::size_t axis = 0; axis < shape.size(); ++axis) {
        if (source->shape[axis] < 1) return invalid("FMCW input capacity axis is empty");
        shape[axis] = source->shape[axis];
      }
      return success();
    }

    // Publish one c64 CUDA output field of the given shape and its axes, if
    // known. `field` and `axes` are storage that outlives the composer's read
    // of `output`.
    void publish_capacity(std::size_t field_offset,
                          const std::array<std::int64_t, 3>& shape,
                          const MapAxes* axes,
                          FieldCapacity& field,
                          PortCapacity& output) {
      field = {};
      field.field_offset = field_offset;
      field.tensor.dtype = DType::c64;
      field.tensor.device = Device::cuda;
      field.tensor.rank = 3;
      for (std::size_t axis = 0; axis < shape.size(); ++axis)
        field.tensor.shape[axis] = shape[axis];
      output = {true, &field, 1, nullptr, axes};
    }

    // Read the source's dechirped timeline and FMCW ramp laws, bound
    // together or not at all (then `timeline` stays null). Each ramp's ADC
    // samples must lie inside its support [0, L).
    Status read_source(const ModelBindings& models,
                       const ITimeline*& timeline,
                       TimelineDescription& timing,
                       std::vector<WaveformForm::Fmcw>& laws) noexcept {
      const IModel* timeline_model = models.at(0);
      const IModel* waveform_model = models.at(1);
      if (!timeline_model && !waveform_model) return success();
      const auto* bound_timeline = dynamic_cast<const ITimeline*>(timeline_model);
      const auto* waveform = dynamic_cast<const IWaveform*>(waveform_model);
      if (!bound_timeline || !waveform)
        return invalid("FMCW FFT binds its source timeline and waveform together");
      Status status = bound_timeline->describe(timing);
      if (!is_ok(status)) return status;
      if (timing.domain != Domain::dechirped || timing.sample_count < 1 ||
          !std::isfinite(timing.axis0) || timing.axis0 < 0 || !(timing.axis_step > 0))
        return invalid("FMCW FFT needs a dechirped timeline with a valid ADC axis");
      const std::int32_t count = waveform->count();
      if (count < 1) return invalid("FMCW FFT waveform has no ramp law");
      try {
        laws.resize(static_cast<std::size_t>(count));
      } catch (...) {
        return failure(StatusCode::out_of_memory, "FMCW FFT law allocation failed");
      }
      const double last_adc_s = timing.axis0 + double(timing.sample_count - 1) * timing.axis_step;
      for (std::int32_t id = 0; id < count; ++id) {
        WaveformForm form{};
        status = waveform->form(static_cast<std::uint32_t>(id), form);
        if (!is_ok(status)) return status;
        if (form.family != WaveformFamily::fmcw)
          return failure(StatusCode::not_supported,
                         "FMCW FFT needs an FMCW waveform form (WaveformForm::fmcw)");
        if (!(last_adc_s < form.support_end_s))
          return invalid("FMCW ADC sampling exceeds the actual ramp support");
        laws[static_cast<std::size_t>(id)] = form.fmcw;
      }
      timeline = bound_timeline;
      return success();
    }

    // Range axis of an fft_size-point range FFT: the bins span the sampled
    // bandwidth |S| * fft_size / sample_rate, and a beat of B Hz is range
    // c / (2 * B). Up and down ramps share |S|; bin 0 is range zero, which
    // holds once the stage has put down-ramp rows in range order.
    Status range_axis(const TimelineDescription& timing,
                      const std::vector<WaveformForm::Fmcw>& laws,
                      std::int64_t fft_size,
                      MapAxes& axes) noexcept {
      const double slope_hz_per_s = std::abs(laws[0].slope_hz_per_s);
      for (const WaveformForm::Fmcw& law : laws)
        if (std::abs(law.slope_hz_per_s) != slope_hz_per_s)
          return invalid("FMCW range axis needs one ramp slope magnitude");
      const double sample_rate_hz = 1.0 / timing.axis_step;
      const double sampled_bandwidth_hz =
          slope_hz_per_s * (static_cast<double>(fft_size) / sample_rate_hz);
      const double spacing_m = kSpeedOfLight / (2 * sampled_bandwidth_hz);
      if (!std::isfinite(spacing_m) || !(spacing_m > 0))
        return invalid("FMCW range bin spacing is not finite and positive");
      axes = MapAxes::range_only(0, spacing_m);
      return success();
    }

    // Add the Doppler axis of an fft_size-point FFT over every chirp_stride-th
    // chirp: slow time steps chirp_stride / PRF (first_chirp and the chirp
    // count do not change it), zero Doppler is bin fft_size / 2, and Doppler
    // maps to radial velocity at the RF frequency the ADC sees at the center
    // of the capture window on the selected rows' ramp law: the ramp's RF
    // start frequency (carrier_hz) plus the law's modulation frequency there,
    // initial frequency and bridge included. An opening range has positive
    // Doppler and velocity.
    Status add_doppler_axis(const TimelineDescription& timing,
                            const WaveformForm::Fmcw& ramp,
                            std::int64_t fft_size,
                            double slow_time_step_s,
                            MapAxes& axes) noexcept {
      const double doppler_spacing_hz = 1 / (static_cast<double>(fft_size) * slow_time_step_s);
      const double capture_center_s =
          timing.axis0 + 0.5 * static_cast<double>(timing.sample_count - 1) * timing.axis_step;
      const double effective_carrier_hz =
          timing.carrier_hz + radio::fmcw_modulation_frequency_hz(ramp, capture_center_s);
      const double velocity_spacing_mps =
          0.5 * (kSpeedOfLight / effective_carrier_hz) * doppler_spacing_hz;
      if (!std::isfinite(doppler_spacing_hz) || !(doppler_spacing_hz > 0) ||
          !std::isfinite(velocity_spacing_mps) || velocity_spacing_mps == 0)
        return invalid("FMCW Doppler bin spacing is not finite and nonzero");
      axes.doppler_bin_spacing_hz = doppler_spacing_hz;
      axes.velocity_bin_spacing_mps = velocity_spacing_mps;
      axes.doppler_zero_bin = fft_size / 2;
      return success();
    }

    // Sizes of one FFT stage. The input is [RX, input chirp, sample]: ADC
    // samples for Range, range bins for Doppler. Range transforms every chirp
    // to [RX, input chirp, fft_size]; Doppler transforms the selected chirps
    // (by default every row from first_chirp at chirp_stride) to
    // [RX, fft_size, range bin].
    struct FftShape {
      std::int64_t channels = 0;
      std::int64_t input_chirps = 0;
      std::int64_t samples = 0;
      std::int64_t chirps = 0;
      std::int64_t fft_size = 0;
      std::array<std::int64_t, 3> output{};
    };

    Status fft_shape(bool doppler,
                     const Params& params,
                     const std::array<std::int64_t, 3>& input,
                     FftShape& shape) noexcept {
      return guarded_setup([&] {
        shape.channels = input[0];
        shape.input_chirps = input[1];
        shape.samples = input[2];
        shape.fft_size = integer(params, "fft_size", 0);
        shape.chirps = shape.input_chirps;

        if (doppler) {
          const std::int64_t first_chirp = integer(params, "first_chirp", 0);
          const std::int64_t chirp_stride = integer(params, "chirp_stride", 1);
          if (first_chirp >= shape.input_chirps)
            return invalid("FMCW first selected chirp exceeds the complete acquisition");
          const std::int64_t selectable = (shape.input_chirps - 1 - first_chirp) / chirp_stride + 1;
          shape.chirps = integer(params, "chirps", selectable);
          if (shape.chirps > selectable)
            return invalid("FMCW selected chirps exceed the complete acquisition");
        }

        shape.output = {shape.channels,
                        doppler ? shape.fft_size : shape.input_chirps,
                        doppler ? shape.samples : shape.fft_size};
        return success();
      });
    }

    // Host rows for checking a Doppler chirp selection through ITimeline:
    // one acquisition's windows and the transmissions they hear. A query
    // also resolves each window's ramp law through a sorted ID index, so the
    // lookup costs O((windows + transmissions) log transmissions), not
    // windows x transmissions.
    struct ChirpRows {
      std::vector<std::int64_t> nominal, ids;
      std::vector<double> times, sc0, scss, tx_times, carriers;
      std::vector<std::uint32_t> beams, phases, transmitters, configs, waveforms, tx_beams,
          patterns, tx_phases;
      std::vector<std::uint8_t> kinds;
      std::vector<float> powers;
      // (transmission ID, row), sorted, and each window's nominal waveform ID
      // (-1 when absent) from the last query.
      std::vector<std::pair<std::int64_t, std::int32_t>> order;
      std::vector<std::int64_t> laws;

      template <class T>
      static TensorView host(std::vector<T>& values, DType dtype) noexcept {
        return {values.data(),
                dtype,
                Device::host,
                1,
                0,
                -1,
                {static_cast<std::int64_t>(values.size()), 0, 0, 0, 0}};
      }

      // Size the window rows and `transmissions` transmit rows.
      Status resize(std::int64_t windows, std::int64_t transmissions) noexcept {
        try {
          for (std::vector<double>* field : {&times, &sc0, &scss}) field->resize(windows);
          nominal.resize(windows);
          beams.resize(windows);
          phases.resize(windows);
          laws.resize(windows);
          ids.resize(transmissions);
          order.resize(transmissions);
          tx_times.resize(transmissions);
          carriers.resize(transmissions);
          for (std::vector<std::uint32_t>* field :
               {&transmitters, &configs, &waveforms, &tx_beams, &patterns, &tx_phases})
            field->resize(transmissions);
          kinds.resize(transmissions);
          powers.resize(transmissions);
        } catch (...) {
          return failure(StatusCode::out_of_memory, "FMCW chirp check allocation failed");
        }
        return success();
      }

      // Query the windows [first, first + rows) (every sized window when rows
      // is negative) and their transmit history, growing the transmit rows
      // when the history is longer.
      Status query(const ITimeline& timeline,
                   std::int64_t first,
                   Epoch epoch,
                   std::int64_t rows = -1) noexcept {
        Windows window{};
        window.NominalTx = host(nominal, DType::i64);
        window.RcvTime = host(times, DType::f64);
        window.SC0 = host(sc0, DType::f64);
        window.SCSS = host(scss, DType::f64);
        window.RxBeamId = host(beams, DType::u32);
        window.RxPhaseRefId = host(phases, DType::u32);
        WindowSar sar{};
        const auto count =
            static_cast<std::int32_t>(rows >= 0 && rows < static_cast<std::int64_t>(nominal.size())
                                          ? rows
                                          : static_cast<std::int64_t>(nominal.size()));
        Status status = timeline.windows(first, count, epoch, window, sar);
        if (!is_ok(status)) return status;
        for (int attempt = 0; attempt < 12; ++attempt) {
          TransmitSlice slice{};
          slice.count = static_cast<std::int32_t>(ids.size());
          slice.transmission_id = host(ids, DType::i64);
          slice.TxTime = host(tx_times, DType::f64);
          slice.carrier_hz = host(carriers, DType::f64);
          slice.peak_power_w = host(powers, DType::f32);
          slice.transmitter_id = host(transmitters, DType::u32);
          slice.kind = host(kinds, DType::u8);
          slice.tx_config_id = host(configs, DType::u32);
          slice.waveform_id = host(waveforms, DType::u32);
          slice.beam_cmd_id = host(tx_beams, DType::u32);
          slice.tx_pattern_id = host(patterns, DType::u32);
          slice.tx_phase_ref_id = host(tx_phases, DType::u32);
          status = timeline.transmit_history(first, count, epoch, slice);
          if (is_ok(status)) {
            transmissions = slice.count;
            index_laws(count);
            return success();
          }
          if (status.code != StatusCode::work_limit) return status;
          // Grow only the transmit rows: the windows stay sized for a whole
          // acquisition even when this query reads fewer.
          status = resize(static_cast<std::int64_t>(nominal.size()),
                          2 * static_cast<std::int64_t>(ids.size()));
          if (!is_ok(status)) return status;
        }
        return status;
      }

      // Resolve the first `count` windows' nominal waveform IDs: sort the
      // transmit rows by (ID, row) and binary-search each window's nominal ID,
      // so a repeated ID resolves to its first row as a linear scan would.
      // Windows past `count` are absent.
      void index_laws(std::int32_t count) noexcept {
        const auto rows = static_cast<std::size_t>(transmissions);
        for (std::size_t row = 0; row < rows; ++row)
          order[row] = {ids[row], static_cast<std::int32_t>(row)};
        std::sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(rows));
        std::fill(laws.begin(), laws.end(), std::int64_t{-1});
        for (std::size_t window = 0; window < static_cast<std::size_t>(count); ++window) {
          const auto found = std::lower_bound(
              order.begin(),
              order.begin() + static_cast<std::ptrdiff_t>(rows),
              std::pair<std::int64_t, std::int32_t>{nominal[window],
                                                    std::numeric_limits<std::int32_t>::min()});
          if (found != order.begin() + static_cast<std::ptrdiff_t>(rows) &&
              found->first == nominal[window])
            laws[window] = waveforms[static_cast<std::size_t>(found->second)];
        }
      }

      // Waveform ID of window i's nominal transmission, or -1 if absent.
      [[nodiscard]] std::int64_t waveform_of(std::size_t window) const noexcept {
        return window < laws.size() ? laws[window] : -1;
      }

      std::int32_t transmissions = 0;
    };

    // The ramp law of the first block's first selected chirp (row
    // first_chirp), from its nominal transmission. The Doppler axis is
    // published from this law; check_selection holds every block to it.
    Status first_selected_law(const ITimeline& timeline,
                              const TimelineDescription& timing,
                              std::int64_t input_chirps,
                              std::int64_t first_chirp,
                              std::size_t law_count,
                              std::int64_t& law) noexcept {
      ChirpRows rows;
      Status status = rows.resize(input_chirps, 2 * input_chirps);
      if (is_ok(status))
        status = rows.query(timeline, timing.first_window, timing.collection_epoch);
      if (!is_ok(status)) return status;
      law = rows.waveform_of(static_cast<std::size_t>(first_chirp));
      if (law < 0 || law >= static_cast<std::int64_t>(law_count))
        return invalid("FMCW selected chirp has no bound ramp law");
      return success();
    }

    // The start-to-start interval of the selected chirps (rows first_chirp, first_chirp +
    // chirp_stride, ... of the first block): chirp_stride / prf with uniform_pri, otherwise the
    // selected rows' own spacing when it is uniform to 64 ulp (a triangle with idle time
    // between pairs: its ramps alternate L and P - L, but every second ramp is P apart).
    // step_s is 0 when the selected rows are not uniformly spaced.
    Status selected_step(const ITimeline& timeline,
                         const TimelineDescription& timing,
                         std::int64_t input_chirps,
                         std::int64_t first_chirp,
                         std::int64_t chirp_stride,
                         double& step_s) noexcept {
      step_s = 0;
      if (timing.uniform_pri) {
        step_s = static_cast<double>(chirp_stride) * timing.pri_s;
        return success();
      }
      if (chirp_stride < 1 || first_chirp < 0 || first_chirp + chirp_stride >= input_chirps)
        return success();
      ChirpRows rows;
      Status status = rows.resize(input_chirps, 2 * input_chirps);
      if (is_ok(status))
        status = rows.query(timeline, timing.first_window, timing.collection_epoch);
      if (!is_ok(status)) return status;
      const auto time = [&](std::int64_t row) { return rows.times[static_cast<std::size_t>(row)]; };
      const double interval_s = time(first_chirp + chirp_stride) - time(first_chirp);
      if (!std::isfinite(interval_s) || !(interval_s > 0)) return success();
      for (std::int64_t row = first_chirp + 2 * chirp_stride; row < input_chirps;
           row += chirp_stride) {
        const double step = time(row) - time(row - chirp_stride);
        const double scale =
            std::max({std::abs(time(row)), std::abs(time(row - chirp_stride)), interval_s});
        if (!std::isfinite(step) ||
            std::abs(step - interval_s) > 64 * std::numeric_limits<double>::epsilon() * scale)
          return success();
      }
      step_s = interval_s;
      return success();
    }

    // Range or Doppler FFT stage. Owns the stream, the f32 window and the
    // private input, output and FFT tensors. configure runs once, even after
    // a failure; the first fault stops all later execution.
    class FftStage final : public IStage, public IStagePlanning, public IStageCapacity {
      bool doppler_, configure_attempted_ = false, configured_ = false, prepared_ = false,
                     finished_ = false;
      dsp::FmcwFftConfig config_{};
      dsp::FmcwFftRequirements requirements_{};
      TensorLayout output_layout_{}, source_layout_{};
      std::size_t workspace_limit_ = std::size_t{64} * 1024 * 1024;
      std::int64_t reference_epoch_gps_ns_ = 0;
      double time_origin_s_ = 0;
      std::int64_t input_chirps_ = 0, first_chirp_ = 0, chirp_stride_ = 1;
      // Doppler's acquisition: the input's window axis, or in CPI mode the
      // timeline's planned windows (set at composition).
      std::int64_t cpi_windows_ = 0;
      // CPI mode (the bound timeline gives the acquisition, which blocks may
      // split): the CPI's first window and the window the next block of a
      // split CPI must start at. With an identity chirp selection
      // (cpi_direct_) a split CPI fills the core's input directly; otherwise
      // cpi_ holds it and the selection gathers from it. selected_windows_ is
      // the planned block, 0 when the plan chose none.
      bool cpi_mode_ = false, cpi_direct_ = false;
      std::int64_t cpi_first_ = 0, next_window_ = 0, selected_windows_ = 0;
      TensorLayout cpi_layout_{};
      Tensor cpi_;
      // CPI mode: the planner's message when the CPI exceeds the device
      // budget, and finish's message when the run stopped part way through.
      char budget_message_[192] = {}, incomplete_message_[96] = {};
      // The ramp law the published Doppler axis was computed from; -1 when
      // no Doppler axis was published.
      std::int64_t axis_law_ = -1;
      bool reverse_range_ = false;
      // Doppler: the input carries a range axis, so the range FFT already put
      // its bins in range order and down ramps need no reversal here.
      bool input_range_ordered_ = false;
      // Range: per-chirp down-ramp flags of the current block, the flags last
      // uploaded to directions_ and whether any flag is set.
      std::vector<std::uint8_t> down_rows_, uploaded_rows_;
      bool any_down_ = false;
      Tensor directions_;
      // The source's models, when bound: the chirp selection is checked
      // against them every block.
      const ITimeline* timeline_ = nullptr;
      TimelineDescription timing_{};
      std::vector<WaveformForm::Fmcw> laws_;
      ChirpRows rows_;
      std::vector<float> coefficients_;
      // The applied window's record, published as the range taper (Range) or
      // the Doppler window (Doppler), and the refusal of a custom window of
      // the wrong length.
      TaperRecord window_record_{};
      char window_message_[192] = {};
      Stream stream_;
      Tensor input_, window_, physical_;
      dsp::FmcwFftStorage storage_;
      Status fault_ = success();
      // Declared last so it is destroyed first; after a CUDA fault it keeps
      // its owners alive.
      dsp::FmcwFft core_;
      bool discovered_ = false, shape_selected_ = false;
      int planned_device_ = -1;
      // Private allocations reported to the runtime planner.
      std::array<AllocationScale, 9> plan_allocations_{};
      std::size_t plan_count_ = 0;
      // The input tensor shape learned at composition; configure sizes from it.
      std::array<std::int64_t, 3> input_shape_{};
      bool input_known_ = false;
      FieldCapacity output_field_{};
      MapAxes axes_{};

      // One pool allocation per nonempty role, plus the cuFFT workspace.
      void update_private_plan() noexcept {
        plan_count_ = 0;
        for (const TensorLayout* role : {&requirements_.shape.input,
                                         &requirements_.shape.window,
                                         &requirements_.shape.physical_output,
                                         &requirements_.shape.mean,
                                         &requirements_.shape.packed,
                                         &requirements_.shape.fft})
          if (role->bytes) plan_allocations_[plan_count_++] = {Device::cuda, role->bytes, 0, 0};
        if (requirements_.workspace_bytes)
          plan_allocations_[plan_count_++] = {Device::cuda, requirements_.workspace_bytes, 0, 0};
        if (orders_range())
          plan_allocations_[plan_count_++] = {Device::cuda,
                                              static_cast<std::size_t>(input_chirps_),
                                              0,
                                              0};
        if (cpi_layout_.bytes)
          plan_allocations_[plan_count_++] = {Device::cuda, cpi_layout_.bytes, 0, 0};
        if (cpi_mode_) {
          std::size_t bytes = output_layout_.bytes;
          for (std::size_t i = 0; i < plan_count_; ++i)
            bytes = plan_allocations_[i].fixed_bytes > SIZE_MAX - bytes
                        ? SIZE_MAX
                        : bytes + plan_allocations_[i].fixed_bytes;
          std::snprintf(budget_message_,
                        sizeof(budget_message_),
                        "FMCW Doppler: a CPI of %lld ramps needs %zu device bytes for its "
                        "buffer, Doppler FFT and map, more than the device budget",
                        static_cast<long long>(cpi_windows_),
                        bytes);
        }
      }

      // Doppler's acquisition length: the timeline's planned windows when the
      // source models are bound and the timeline is bounded and longer than
      // one block (the CPI then spans blocks), else the input's window axis.
      Status acquisition_windows(const ModelBindings& models,
                                 std::int64_t block_windows,
                                 std::int64_t& windows) const noexcept {
        windows = block_windows;
        if (!doppler_) return success();
        const ITimeline* timeline = nullptr;
        TimelineDescription timing{};
        std::vector<WaveformForm::Fmcw> laws;
        Status status = read_source(models, timeline, timing, laws);
        if (!is_ok(status)) return status;
        if (timeline && timing.planned_windows > block_windows) windows = timing.planned_windows;
        return success();
      }

      // Range with the source's models bound puts down-ramp rows in range order.
      [[nodiscard]] bool orders_range() const noexcept { return !doppler_ && timeline_ != nullptr; }

      // Keep the first fault.
      Status fail(Status status) {
        if (is_ok(fault_) && !is_ok(status)) fault_ = status;
        return fault_;
      }

      // CUDA failures in this stage's own copies and kernels are also
      // recorded in the core, so it keeps its owners alive too.
      Status cuda_failure(cudaError_t error) {
        Status status = cuda_status(error);
        if (!is_ok(status)) {
          // Best effort; the stage returns its own failure either way.
          static_cast<void>(core_.record_external_failure(status));
          return fail(status);
        }
        return status;
      }

      // Bind the source's timeline and FMCW waveform (both or neither) for
      // the per-block chirp check.
      Status bind_source(const ModelBindings& models) noexcept {
        const ITimeline* timeline = nullptr;
        Status status = read_source(models, timeline, timing_, laws_);
        if (!is_ok(status) || !timeline) return status;
        status = rows_.resize(input_chirps_, 2 * input_chirps_);
        if (!is_ok(status)) return status;
        if (!doppler_) {
          try {
            down_rows_.assign(static_cast<std::size_t>(input_chirps_), 0);
            uploaded_rows_.clear();
          } catch (const std::bad_alloc&) {
            return failure(StatusCode::out_of_memory, "FMCW range direction allocation failed");
          }
        }
        timeline_ = timeline;
        return success();
      }

      // The output axes, or null when they are unknown. Range publishes its
      // range axis when the source models are bound. Doppler keeps its
      // input's range axis and adds the Doppler axis when the source models
      // are bound and the selected chirps are uniformly spaced (all chirps under
      // uniform_pri, or every chirp_stride-th one, as a paced triangle's ramps
      // of one direction); otherwise its map keeps only the range axis.
      Status describe_axes(const CapacityQuery& query,
                           const FftShape& shape,
                           const MapAxes*& axes) noexcept {
        axes = nullptr;
        const ITimeline* timeline = nullptr;
        TimelineDescription timing{};
        std::vector<WaveformForm::Fmcw> laws;
        Status status = read_source(query.models, timeline, timing, laws);
        if (!is_ok(status)) return status;
        if (!doppler_) {
          if (!timeline) return success();
          status = range_axis(timing, laws, shape.fft_size, axes_);
          if (is_ok(status)) axes = &axes_;
          return status;
        }

        const PortCapacity* input = query.input(0);
        input_range_ordered_ = input != nullptr && input->axes != nullptr;
        if (!input || !input->axes) return success();
        axes_ = *input->axes;
        axes = &axes_;
        if (!timeline) return success();
        std::int64_t chirp_stride = 1, first_chirp = 0;
        status = guarded_setup([&] {
          chirp_stride = integer(*query.params, "chirp_stride", 1);
          first_chirp = integer(*query.params, "first_chirp", 0);
        });
        if (!is_ok(status)) return status;
        std::int64_t law = -1;
        status = first_selected_law(*timeline,
                                    timing,
                                    shape.input_chirps,
                                    first_chirp,
                                    laws.size(),
                                    law);
        if (!is_ok(status)) return status;
        double step_s = 0;
        status =
            selected_step(*timeline, timing, shape.input_chirps, first_chirp, chirp_stride, step_s);
        if (!is_ok(status) || step_s == 0) return status;
        axis_law_ = law;
        return add_doppler_axis(timing,
                                laws[static_cast<std::size_t>(law)],
                                shape.fft_size,
                                step_s,
                                axes_);
      }

      // The selected rows must share one ramp law with no ADC sample in a
      // changed-slope triangle bridge, start uniformly spaced (to 64 ulp), and
      // reverse_range must be set exactly for a down ramp whose input the
      // range FFT left unordered (an input without a range axis). The axes
      // were published at composition from the same selection.
      Status check_selection(std::int64_t window_begin) noexcept {
        Status status = rows_.query(*timeline_, window_begin, timing_.collection_epoch);
        if (!is_ok(status)) return status;
        const auto row = [&](std::int64_t k) noexcept {
          return static_cast<std::size_t>(first_chirp_ + k * chirp_stride_);
        };
        const std::int64_t law = rows_.waveform_of(row(0));
        if (law < 0 || law >= static_cast<std::int64_t>(laws_.size()))
          return invalid("FMCW selected chirp has no bound ramp law");
        if (axis_law_ >= 0 && law != axis_law_)
          return invalid("FMCW Doppler rows select a ramp law other than the published axis's");
        const double interval_s =
            config_.total_chirps > 1 ? rows_.times[row(1)] - rows_.times[row(0)] : 1.0;
        if (!std::isfinite(interval_s) || interval_s <= 0)
          return invalid("FMCW selected chirp interval is invalid");
        for (std::int64_t k = 0; k < config_.total_chirps; ++k) {
          if (rows_.waveform_of(row(k)) != law)
            return invalid("FMCW Doppler rows must select one ramp law (direction)");
          if (k == 0) continue;
          const double step = rows_.times[row(k)] - rows_.times[row(k - 1)];
          const double scale = std::max(
              {std::abs(rows_.times[row(k)]), std::abs(rows_.times[row(k - 1)]), interval_s});
          if (!std::isfinite(step) ||
              std::abs(step - interval_s) > 64 * std::numeric_limits<double>::epsilon() * scale)
            return invalid("FMCW selected chirps are not uniformly spaced");
        }
        const WaveformForm::Fmcw& selected = laws_[static_cast<std::size_t>(law)];
        const double last_adc_s =
            timing_.axis0 + double(timing_.sample_count - 1) * timing_.axis_step;
        if (selected.final_up_bridge && selected.bridge_slope_hz_per_s != selected.slope_hz_per_s &&
            last_adc_s > selected.bridge_start_s)
          return invalid("nominal-slope FMCW map includes a nonnominal triangle bridge sample");
        if (input_range_ordered_ && reverse_range_)
          return invalid(
              "FMCW range bins are already in range order (the input has a range axis); "
              "reverse_range_bins must be false");
        if (!input_range_ordered_ && reverse_range_ != (selected.slope_hz_per_s < 0))
          return invalid("FMCW range-bin direction differs from selected ramp slope");
        return success();
      }

      // Range: flag each of the block's `windows` chirps whose nominal
      // transmission is a down ramp (negative slope); rows past a short block
      // stay clear. Every chirp needs a bound ramp law.
      Status range_directions(std::int64_t window_begin, std::int64_t windows) noexcept {
        Status status = rows_.query(*timeline_, window_begin, timing_.collection_epoch, windows);
        if (!is_ok(status)) return status;
        any_down_ = false;
        std::fill(down_rows_.begin(), down_rows_.end(), std::uint8_t{0});
        for (std::size_t row = 0; row < static_cast<std::size_t>(windows); ++row) {
          const std::int64_t law = rows_.waveform_of(row);
          if (law < 0 || law >= static_cast<std::int64_t>(laws_.size()))
            return invalid("FMCW range chirp has no bound ramp law");
          down_rows_[row] = laws_[static_cast<std::size_t>(law)].slope_hz_per_s < 0 ? 1 : 0;
          any_down_ = any_down_ || down_rows_[row] != 0;
        }
        return success();
      }

      // Range: copy the FFT output to `target` with the flagged down-ramp rows
      // reversed. The flags are uploaded only when they differ from the last
      // upload; a pageable host-to-device copy has read the host vector when
      // cudaMemcpyAsync returns, so down_rows_ may change afterwards.
      // A block of `windows` rows (shorter than `capacity`) is written dense,
      // one channel at a time.
      Status order_range_rows(void* target, std::int64_t windows, std::int64_t capacity) noexcept {
        Status status = directions_.record_use(stream_);
        if (!is_ok(status)) return fail(status);
        if (down_rows_ != uploaded_rows_) {
          status = cuda_failure(cudaMemcpyAsync(directions_.data(),
                                                down_rows_.data(),
                                                down_rows_.size(),
                                                cudaMemcpyHostToDevice,
                                                stream_.handle()));
          if (!is_ok(status)) return status;
          try {
            uploaded_rows_ = down_rows_;
          } catch (const std::bad_alloc&) {
            return fail(failure(StatusCode::out_of_memory, "FMCW range direction copy failed"));
          }
        }
        const auto* reverse = static_cast<const std::uint8_t*>(directions_.data());
        const auto bins = std::size_t(output_layout_.shape[2]);
        if (windows == capacity)
          return cuda_failure(order_range_bins(physical_.data(),
                                               target,
                                               std::size_t(output_layout_.shape[0]),
                                               std::size_t(output_layout_.shape[1]),
                                               bins,
                                               reverse,
                                               stream_.handle()));
        const std::size_t rows = static_cast<std::size_t>(windows) * bins;
        const std::size_t full = static_cast<std::size_t>(capacity) * bins;
        for (std::int64_t channel = 0; channel < output_layout_.shape[0]; ++channel) {
          const auto c = static_cast<std::size_t>(channel);
          status = cuda_failure(
              order_range_bins(static_cast<const unsigned char*>(physical_.data()) + c * full * 8,
                               static_cast<unsigned char*>(target) + c * rows * 8,
                               1,
                               std::size_t(windows),
                               bins,
                               reverse,
                               stream_.handle()));
          if (!is_ok(status)) return status;
        }
        return success();
      }

      // The window param (Hamming when absent), checked; a custom window must
      // have one coefficient per sample it covers.
      Status read_window(const Params& params, std::int64_t length, radio::Taper& taper) noexcept {
        Status status = guarded_setup(
            [&] { taper = radio::read_taper(params, "window", TaperFamily::hamming); });
        if (is_ok(status)) status = radio::check_taper(taper);
        if (!is_ok(status)) return status;
        return radio::check_taper_length(
            taper,
            static_cast<std::size_t>(length),
            doppler_ ? "FMCW Doppler FFT window (one coefficient per selected chirp)"
                     : "FMCW range FFT window (one coefficient per ADC sample)",
            window_message_);
      }

     public:
      explicit FftStage(bool doppler) : doppler_(doppler) {}

      [[nodiscard]] StageInfo info() const noexcept override {
        return doppler_ ? kDopplerInfo : kRangeInfo;
      }

      // Remember the input shape and publish the output map or array and its axes.
      Status output_capacities(const CapacityQuery& query,
                               PortCapacity* outputs,
                               std::size_t output_count) noexcept override {
        if (configure_attempted_ || output_count != 1 || !query.params)
          return invalid("FMCW FFT capacity query differs");
        const std::size_t input_offset =
            doppler_ ? offsetof(PulseArrayBlock, data) : offsetof(SignalBlock, data);
        std::array<std::int64_t, 3> input{};
        Status status = input_shape(query, input_offset, input);
        if (!is_ok(status)) return status;
        std::array<std::int64_t, 3> acquisition = input;
        status = acquisition_windows(query.models, input[1], acquisition[1]);
        if (!is_ok(status)) return status;

        FftShape shape{};
        status = fft_shape(doppler_, *query.params, acquisition, shape);
        if (!is_ok(status)) return status;
        // Refuse a custom window of the wrong length at composition.
        radio::Taper taper{};
        status = read_window(*query.params, doppler_ ? shape.chirps : shape.samples, taper);
        if (!is_ok(status)) return status;

        const MapAxes* axes = nullptr;
        status = describe_axes(query, shape, axes);
        if (!is_ok(status)) return status;

        input_shape_ = input;
        cpi_windows_ = acquisition[1];
        input_known_ = true;
        const std::size_t output_offset =
            doppler_ ? offsetof(DetectionMapBlock, rdmap) : offsetof(PulseArrayBlock, data);
        publish_capacity(output_offset, shape.output, axes, output_field_, outputs[0]);
        return success();
      }

      // Read sizes, the window and (Doppler) row selection. For Doppler,
      // chirps counts the selected rows and input_chirps_ the full acquisition.
      Status configure(const Params& params, const ModelBindings& models) noexcept override {
        if (configure_attempted_ || finished_)
          return invalid("FMCW FFT configuration state differs");
        configure_attempted_ = true;
        if (!input_known_) return invalid("FMCW FFT input shape is derived at composition");
        config::Error error{};
        Status status =
            config::validate_params(doppler_ ? kDopplerSchema : kRangeSchema, params, error);
        if (!is_ok(status)) return status;

        FftShape shape{};
        status =
            fft_shape(doppler_, params, {input_shape_[0], cpi_windows_, input_shape_[2]}, shape);
        if (!is_ok(status)) return status;
        const std::int64_t channels = shape.channels;
        const std::int64_t chirps = shape.chirps;
        const std::int64_t samples = shape.samples;
        const std::int64_t fft_size = shape.fft_size;
        config_.mode = doppler_ ? dsp::FmcwFftMode::doppler : dsp::FmcwFftMode::range;
        config_.input_dtype = DType::c64;
        config_.input_rank = 3;
        config_.input_shape = {channels, chirps, samples};
        config_.num_rx_channels = channels;
        config_.total_chirps = chirps;
        config_.adc_samples_per_chirp = doppler_ ? 0 : samples;
        config_.nfft_range = doppler_ ? samples : fft_size;
        config_.nfft_doppler = doppler_ ? fft_size : 0;
        config_.window_length = doppler_ ? chirps : samples;

        // The window's FP64 weights (radio::taper_weights, Hamming by default)
        // become an f32 vector uploaded once in prepare and applied as given.
        radio::Taper taper{};
        status = read_window(params, config_.window_length, taper);
        if (!is_ok(status)) return status;
        try {
          std::vector<double> weights(static_cast<std::size_t>(config_.window_length));
          status = radio::taper_weights(taper, weights, &window_record_);
          if (!is_ok(status)) return status;
          coefficients_.assign(weights.begin(), weights.end());
        } catch (const std::bad_alloc&) {
          return failure(StatusCode::out_of_memory, "FMCW window allocation failed");
        }
        config_.window_mode = dsp::FmcwWindowMode::supplied_as_given;

        // Caps the cuFFT workspace only; the other private tensors count
        // against the pool limits.
        status = guarded_setup([&] {
          workspace_limit_ =
              integer(params, "max_workspace_bytes", static_cast<std::int64_t>(workspace_limit_));
          reference_epoch_gps_ns_ = integer(params, "reference_epoch_gps_ns", 0);
          time_origin_s_ = real(params, "time_origin_s", time_origin_s_);
          if (doppler_) {
            first_chirp_ = integer(params, "first_chirp", 0);
            chirp_stride_ = integer(params, "chirp_stride", 1);
            reverse_range_ = boolean(params, "reverse_range_bins", reverse_range_);
          }
        });
        if (!is_ok(status)) return status;
        input_chirps_ = shape.input_chirps;
        status = bind_source(models);
        if (!is_ok(status)) return status;
        if (doppler_) {
          // The composer's timeline: CPI mode needs the one it was sized from.
          cpi_mode_ = timeline_ != nullptr && timing_.planned_windows == cpi_windows_;
          if (cpi_windows_ > input_shape_[1] && !cpi_mode_)
            return invalid("FMCW Doppler CPI differs from its timeline's planned windows");
          cpi_first_ = next_window_ = timing_.first_window;
          cpi_direct_ = cpi_mode_ && config_.total_chirps == cpi_windows_ && first_chirp_ == 0 &&
                        chirp_stride_ == 1 && !reverse_range_;
          if (cpi_mode_ && !cpi_direct_) {
            const std::array<std::int64_t, 3> cpi{input_shape_[0], cpi_windows_, input_shape_[2]};
            status = dense_layout(DType::c64, cpi, cpi_layout_);
            if (!is_ok(status)) return status;
          }
        }

        status = dsp::describe_fmcw_fft(config_, requirements_.shape);
        if (!is_ok(status)) return status;
        status = dense_layout(DType::c64, shape.output, output_layout_);
        if (!is_ok(status)) return status;
        status = dense_layout(DType::c64, input_shape_, source_layout_);
        if (!is_ok(status)) return status;
        update_private_plan();
        configured_ = true;
        return success();
      }

      // Create the stream and cuFFT plan to learn the workspace size before
      // the runtime picks budgets. Repeating on the same device reuses them;
      // prepare also calls this.
      Status discover(const RunContext& run) noexcept override {
        if (!is_ok(fault_)) return fault_;
        if (!configured_ || prepared_ || finished_)
          return invalid("FMCW FFT discovery state differs");
        if (discovered_)
          return run.device == planned_device_ ? success()
                                               : invalid("FMCW discovery device differs");
        Status status = prepare_stream(run, stream_);
        if (is_ok(status)) status = core_.plan(config_, stream_, requirements_);
        if (!is_ok(status)) return fail(status);
        planned_device_ = run.device;
        if (requirements_.workspace_bytes > workspace_limit_)
          return fail(failure(StatusCode::work_limit, "FMCW FFT workspace limit exceeded"));
        update_private_plan();
        discovered_ = true;
        return success();
      }

      // Blocks hold up to the input's window axis. Range and CPI-mode
      // Doppler take any block up to it (partitions); otherwise a Doppler
      // block is the whole acquisition, even when it selects fewer rows.
      Status planning_info(PlanningStageInfo& output) const noexcept override {
        if (!configured_) return invalid("FMCW FFT planning requires configuration");
        output = {};
        output.maximum_windows = static_cast<std::int32_t>(
            std::min(input_shape_[1], std::int64_t{kMaximumBlockWindows}));
        output.partitions = !doppler_ || cpi_mode_;
        output.private_allocations = plan_allocations_.data();
        output.private_count = plan_count_;
        if (cpi_mode_) output.budget_message = budget_message_;
        return success();
      }

      Status select_shape(PlanShape shape) noexcept override {
        const bool whole = doppler_ && !cpi_mode_;
        if (!configured_ || shape_selected_ || prepared_ || finished_ || shape.windows < 1 ||
            shape.windows > std::min(input_shape_[1], std::int64_t{kMaximumBlockWindows}) ||
            (whole && shape.windows != input_chirps_) || shape.transmissions < shape.windows)
          return invalid("FMCW FFT planned acquisition differs");
        shape_selected_ = true;
        selected_windows_ = shape.windows;
        return success();
      }

      // Plan if needed, allocate private tensors, upload the window and
      // prepare the core. coefficients_ stays alive for the async upload.
      Status prepare(const RunContext& run) noexcept override {
        if (!is_ok(fault_)) return fault_;
        if (!configured_ || prepared_ || finished_)
          return invalid("FMCW FFT preparation state differs");
        Status status = discover(run);
        if (!is_ok(status)) return status;

        // Time may have passed since discovery; recheck device and capture.
        status = internal::require_current_device(planned_device_);
        if (is_ok(status)) status = internal::refuse_capture(stream_);
        if (!is_ok(status)) {
          // Best effort; the stage returns its own failure either way.
          if (status.code == StatusCode::cuda_error)
            static_cast<void>(core_.record_external_failure(status));
          return fail(status);
        }

        const dsp::FmcwFftShape& shape = requirements_.shape;
        status = allocate(run, DType::c64, shape.input, input_);
        if (is_ok(status)) status = allocate(run, DType::f32, shape.window, window_);
        if (is_ok(status)) status = allocate(run, DType::c64, shape.physical_output, physical_);
        if (is_ok(status)) status = allocate(run, DType::f32, shape.mean, storage_.mean);
        if (is_ok(status)) status = allocate(run, DType::c64, shape.packed, storage_.packed);
        if (is_ok(status)) status = allocate(run, DType::c64, shape.fft, storage_.fft);
        // A planned one-block CPI needs no CPI buffer.
        if (is_ok(status) && selected_windows_ != cpi_windows_)
          status = allocate(run, DType::c64, cpi_layout_, cpi_);
        if (is_ok(status) && requirements_.workspace_bytes) {
          const std::int64_t bytes[] = {static_cast<std::int64_t>(requirements_.workspace_bytes)};
          status = prepare_tensor(run, DType::u8, Device::cuda, bytes, storage_.workspace);
        }
        if (is_ok(status) && orders_range()) {
          const std::int64_t rows[] = {input_chirps_};
          status = prepare_tensor(run, DType::u8, Device::cuda, rows, directions_);
        }
        if (!is_ok(status)) return fail(status);

        status = window_.record_use(stream_);
        if (!is_ok(status)) return fail(status);
        status = cuda_failure(cudaMemcpyAsync(window_.data(),
                                              coefficients_.data(),
                                              shape.window.bytes,
                                              cudaMemcpyHostToDevice,
                                              stream_.handle()));
        if (!is_ok(status)) return status;
        dsp::FmcwFftView window_view;
        status = dsp::FmcwFftView::from_tensor(window_, window_view);
        if (is_ok(status)) status = core_.prepare(window_view, storage_);
        if (!is_ok(status)) return fail(status);
        prepared_ = true;
        return success();
      }

      // Validate the whole block before touching samples. Range emits
      // [RX, block chirp, range]. Doppler gathers the selected rows, runs the
      // FFT and emits [RX, Doppler, range]; in CPI mode it first places the
      // block's rows in the CPI and transforms only on the CPI's last block.
      // Work is asynchronous.
      Status execute(BlockContext& ctx, const Inputs& inputs, Outputs& outputs) noexcept override {
        if (!is_ok(fault_)) return fault_;
        if (!prepared_ || finished_) return invalid("FMCW FFT is not prepared");
        Status status = check_context(ctx, inputs, outputs, stream_);
        if (!is_ok(status)) return fail(status);
        // Range takes any block up to its input capacity; Doppler one whole
        // acquisition, or in CPI mode a shorter block that continues the
        // CPI in order (gather). A block that starts the CPI again after a
        // complete one starts anew; a whole one may not interrupt a split CPI.
        const std::int64_t windows = ctx.header->window_count;
        const std::int64_t capacity = input_shape_[1];
        const std::int64_t begin = ctx.header->window_begin;
        const bool gather = cpi_mode_ && windows >= 1 && windows < cpi_windows_;
        const bool split = next_window_ != cpi_first_ && next_window_ != cpi_first_ + cpi_windows_;
        std::int64_t offset = 0;
        if (gather) {
          if (begin == cpi_first_ && !split) next_window_ = cpi_first_;
          if (begin != next_window_)
            return fail(invalid("FMCW Doppler block does not continue its CPI in order"));
          offset = begin - cpi_first_;
          if (windows > capacity || offset > cpi_windows_ - windows)
            return fail(invalid("FMCW Doppler block lies outside its CPI"));
          if (!cpi_direct_ && !cpi_.data())
            return fail(invalid("FMCW Doppler CPI buffer was not planned for split blocks"));
        } else if (doppler_ ? windows != input_chirps_ : windows < 1 || windows > capacity) {
          return fail(invalid("FMCW FFT frame length differs"));
        } else if (cpi_mode_ && split) {
          return fail(invalid("FMCW Doppler block does not continue its CPI in order"));
        }
        const bool publish = !gather || offset + windows == cpi_windows_;

        const MessageView* message = inputs.at(0);
        TensorView source{};
        TaperRecord range_taper{};
        if (doppler_) {
          if (!message || !message->data || message->contract != kPulseArrayBlockId ||
              message->bytes != sizeof(PulseArrayBlock))
            return fail(invalid("FMCW Doppler input contract differs"));
          PulseArrayBlock block;
          std::memcpy(&block, message->data, sizeof(block));
          status = validate(block);
          if (!is_ok(status)) return fail(status);
          if (!same_acquisition(block.header, *ctx.header))
            return fail(invalid("FMCW Doppler block identity differs"));
          source = block.data;
          range_taper = block.range_taper;
        } else {
          if (!message || !message->data || message->contract != kSignalBlockId ||
              message->bytes != sizeof(SignalBlock))
            return fail(invalid("FMCW range input contract differs"));
          SignalBlock block;
          std::memcpy(&block, message->data, sizeof(block));
          status = validate(block);
          if (!is_ok(status)) return fail(status);
          if (block.header.domain != Domain::dechirped ||
              std::cmp_not_equal(block.header.block_index, ctx.header->block_index) ||
              block.header.receiver_id != ctx.header->receiver_id)
            return fail(invalid("FMCW range input identity or domain differs"));
          source = block.data;
        }
        TensorLayout block_layout{};
        const std::array<std::int64_t, 3> block_shape{input_shape_[0], windows, input_shape_[2]};
        status = dense_layout(DType::c64, block_shape, block_layout);
        if (is_ok(status)) status = tensor(source, block_layout, ctx.exec.device);
        if (!is_ok(status)) return fail(status);

        // Doppler checks its selection once per acquisition: every block, or
        // the CPI's first. Range flags the block's down-ramp chirps.
        if (timeline_) {
          status = !doppler_                ? range_directions(begin, windows)
                   : !gather || offset == 0 ? check_selection(gather ? cpi_first_ : begin)
                                            : success();
          if (!is_ok(status)) return fail(status);
        }

        // The CPI's rows: the core's input itself, or cpi_ for a selection.
        Tensor& gathered = cpi_direct_ ? input_ : cpi_;
        if (gather) {
          status = disjoint(
              {{source.data, block_layout.bytes}, {gathered.data(), gathered.layout().bytes}});
          if (is_ok(status)) status = internal::refuse_capture(stream_);
          if (is_ok(status)) status = gathered.record_use(stream_);
          if (!is_ok(status)) {
            // Best effort; the stage returns its own failure either way.
            if (status.code == StatusCode::cuda_error)
              static_cast<void>(core_.record_external_failure(status));
            return fail(status);
          }
          status = cuda_failure(copy_rows(gathered.data(),
                                          source.data,
                                          input_shape_[0],
                                          windows,
                                          cpi_windows_,
                                          offset,
                                          input_shape_[2],
                                          false,
                                          stream_.handle()));
          if (!is_ok(status)) return status;
          next_window_ += windows;
          if (!publish) return success();
        }

        TensorView target{};
        status = ctx.output_tensor(0, 0, target);
        if (is_ok(status)) status = tensor(target, output_layout_, ctx.exec.device);
        if (!is_ok(status)) return fail(status);
        TensorView extra{};
        if (is_ok(ctx.output_tensor(0, 1, extra)))
          return fail(invalid("FMCW FFT output has extra tensors"));
        double time_s = 0;
        if (doppler_ &&
            !epoch_time(ctx.header->epoch.gps_ns, reference_epoch_gps_ns_, time_origin_s_, time_s))
          return fail(invalid("FMCW caller time overflows"));
        status = disjoint({{source.data, block_layout.bytes},
                           {target.data, output_layout_.bytes},
                           {input_.data(), input_.layout().bytes},
                           {window_.data(), window_.layout().bytes},
                           {physical_.data(), physical_.layout().bytes},
                           {storage_.mean.data(), storage_.mean.layout().bytes},
                           {storage_.packed.data(), storage_.packed.layout().bytes},
                           {storage_.fft.data(), storage_.fft.layout().bytes},
                           {storage_.workspace.data(), storage_.workspace.layout().bytes},
                           {directions_.data(), directions_.layout().bytes},
                           {cpi_.data(), cpi_.layout().bytes}});
        if (!is_ok(status)) return fail(status);
        status = internal::refuse_capture(stream_);
        if (!is_ok(status)) {
          // Best effort; the stage returns its own failure either way.
          if (status.code == StatusCode::cuda_error)
            static_cast<void>(core_.record_external_failure(status));
          return fail(status);
        }

        // Copy into private input so the upstream block keeps its full
        // window_count. Down ramps read bin (-k mod N) without conjugating. A
        // short Range block fills its rows of a zeroed input. A direct CPI is
        // already in place.
        status = input_.record_use(stream_);
        if (!is_ok(status)) return fail(status);
        const bool select = doppler_ && (input_chirps_ != config_.total_chirps ||
                                         first_chirp_ != 0 || chirp_stride_ != 1 || reverse_range_);
        if (gather && cpi_direct_) {
          status = success();
        } else if (select) {
          status = cuda_failure(select_doppler(gather ? cpi_.data() : source.data,
                                               input_.data(),
                                               std::size_t(config_.num_rx_channels),
                                               std::size_t(input_chirps_),
                                               std::size_t(config_.total_chirps),
                                               std::size_t(config_.nfft_range),
                                               std::size_t(first_chirp_),
                                               std::size_t(chirp_stride_),
                                               reverse_range_,
                                               stream_.handle()));
        } else if (doppler_ || windows == capacity) {
          status = cuda_failure(cudaMemcpyAsync(input_.data(),
                                                source.data,
                                                input_.layout().bytes,
                                                cudaMemcpyDeviceToDevice,
                                                stream_.handle()));
        } else {
          status = cuda_failure(
              cudaMemsetAsync(input_.data(), 0, input_.layout().bytes, stream_.handle()));
          if (is_ok(status))
            status = cuda_failure(copy_rows(input_.data(),
                                            source.data,
                                            input_shape_[0],
                                            windows,
                                            capacity,
                                            0,
                                            input_shape_[2],
                                            false,
                                            stream_.handle()));
        }
        if (!is_ok(status)) return status;

        dsp::FmcwFftView input;
        status = dsp::FmcwFftView::from_tensor(input_, input);
        Tensor result;
        if (is_ok(status)) status = core_.apply(input, physical_, result, stream_);
        if (!is_ok(status)) return fail(status);

        status = physical_.record_use(stream_);
        if (!is_ok(status)) return fail(status);
        if (doppler_)
          status = cuda_failure(pack_doppler(physical_.data(),
                                             target.data,
                                             output_layout_.shape[0],
                                             output_layout_.shape[1],
                                             output_layout_.shape[2],
                                             stream_.handle()));
        else if (any_down_)
          status = order_range_rows(target.data, windows, capacity);
        else if (windows == capacity)
          status = cuda_failure(cudaMemcpyAsync(target.data,
                                                physical_.data(),
                                                output_layout_.bytes,
                                                cudaMemcpyDeviceToDevice,
                                                stream_.handle()));
        else
          status = cuda_failure(copy_rows(target.data,
                                          physical_.data(),
                                          output_layout_.shape[0],
                                          windows,
                                          capacity,
                                          0,
                                          output_layout_.shape[2],
                                          true,
                                          stream_.handle()));
        if (!is_ok(status)) return status;

        // The output keeps the acquisition header (windows, TX count, epoch,
        // provenance); the FFT sizes describe the map, not a new acquisition.
        // A CPI's map carries its last block's header and range taper.
        if (doppler_) {
          DetectionMapBlock block{};
          block.header = *ctx.header;
          block.header.contract = kDetectionMapBlockId;
          block.rdmap = target;
          block.tnow = time_s;
          block.doppler_window = window_record_;
          block.range_taper = range_taper;
          status = validate(block);
          if (is_ok(status))
            status = outputs.publish(0, kDetectionMapBlockId, &block, sizeof(block));
        } else {
          PulseArrayBlock block{};
          block.header = *ctx.header;
          block.header.contract = kPulseArrayBlockId;
          block.data = target;
          block.data.shape[1] = windows;
          block.range_taper = window_record_;
          status = validate(block);
          if (is_ok(status)) status = outputs.publish(0, kPulseArrayBlockId, &block, sizeof(block));
        }
        return is_ok(status) ? status : fail(status);
      }

      // Finish the core; an earlier fault is returned instead. In CPI mode a
      // CPI that some blocks began but the run never completed published no
      // map, which must not pass for a clean run.
      Status finish(const RunContext& /*run*/) noexcept override {
        if (!is_ok(fault_)) return fault_;
        if (finished_) return success();
        Status status = core_.finish();
        if (!is_ok(status)) return fail(status);
        finished_ = true;
        if (cpi_mode_ && prepared_ && next_window_ != cpi_first_ &&
            next_window_ != cpi_first_ + cpi_windows_) {
          std::snprintf(incomplete_message_,
                        sizeof(incomplete_message_),
                        "FMCW Doppler CPI ended after %lld of %lld ramps",
                        static_cast<long long>(next_window_ - cpi_first_),
                        static_cast<long long>(cpi_windows_));
          return fail(invalid(incomplete_message_));
        }
        return success();
      }
    };

    // Noncoherent receive combining: [RX, Doppler, range] -> [1, Doppler,
    // range] as sqrt(sum |RX|^2). The runtime owns the stream and maps.
    class CombineStage final : public IStage, public IStagePlanning, public IStageCapacity {
      TensorLayout input_layout_{}, output_layout_{};
      bool shape_selected_ = false;
      // The input map shape learned at composition; configure sizes from it.
      std::array<std::int64_t, 3> input_shape_{};
      bool input_known_ = false;
      FieldCapacity output_field_{};
      Stream stream_;
      bool configured_ = false, prepared_ = false, finished_ = false;
      Status fault_ = success();

      // Keep the first fault.
      Status fail(Status status) {
        if (is_ok(fault_) && !is_ok(status)) fault_ = status;
        return fault_;
      }

     public:
      [[nodiscard]] StageInfo info() const noexcept override { return kCombineInfo; }

      // [RX, Doppler, range] in, [1, Doppler, range] out.
      static std::array<std::int64_t, 3> combined_shape(const std::array<std::int64_t, 3>& input) {
        return {1, input[1], input[2]};
      }

      Status output_capacities(const CapacityQuery& query,
                               PortCapacity* outputs,
                               std::size_t output_count) noexcept override {
        if (configured_ || output_count != 1) return invalid("FMCW combine capacity query differs");
        std::array<std::int64_t, 3> input{};
        const Status status = input_shape(query, offsetof(DetectionMapBlock, rdmap), input);
        if (!is_ok(status)) return status;

        // Combining receivers keeps the Doppler and range bins and their axes.
        input_shape_ = input;
        input_known_ = true;
        publish_capacity(offsetof(DetectionMapBlock, rdmap),
                         combined_shape(input),
                         query.input(0)->axes,
                         output_field_,
                         outputs[0]);
        return success();
      }

      Status configure(const Params& params, const ModelBindings& models) noexcept override {
        if (configured_ || finished_ || models.count || !input_known_)
          return invalid("FMCW combine configuration state differs");
        config::Error error{};
        Status status = config::validate_params(kCombineSchema, params, error);
        if (!is_ok(status)) return status;
        status = dense_layout(DType::c64, input_shape_, input_layout_);
        if (is_ok(status))
          status = dense_layout(DType::c64, combined_shape(input_shape_), output_layout_);
        if (!is_ok(status)) return status;
        configured_ = true;
        return status;
      }

      // The receive reduction needs no setup storage.
      Status discover(const RunContext& /*run*/) noexcept override {
        return configured_ && !prepared_ && !finished_
                   ? success()
                   : invalid("FMCW combine discovery state differs");
      }

      Status planning_info(PlanningStageInfo& output) const noexcept override {
        if (!configured_) return invalid("FMCW combine planning requires configuration");
        output = {};
        return success();
      }

      // Blocks of 1..512 windows, each with at least one transmit row; the map
      // covers the acquisition the FFT stages select.
      Status select_shape(PlanShape shape) noexcept override {
        if (!configured_ || shape_selected_ || prepared_ || finished_ || shape.windows < 1 ||
            shape.windows > kMaximumBlockWindows || shape.transmissions < shape.windows)
          return invalid("FMCW combine planned frame differs");
        shape_selected_ = true;
        return success();
      }

      Status prepare(const RunContext& run) noexcept override {
        if (!is_ok(fault_)) return fault_;
        if (!configured_ || prepared_ || finished_)
          return invalid("FMCW combine preparation state differs");
        Status status = prepare_stream(run, stream_);
        if (!is_ok(status)) return fail(status);
        prepared_ = true;
        return success();
      }

      // Check the map's identity, shapes and aliases, then combine. tnow and
      // the acquisition header pass through unchanged.
      Status execute(BlockContext& ctx, const Inputs& inputs, Outputs& outputs) noexcept override {
        if (!is_ok(fault_)) return fault_;
        if (!prepared_ || finished_) return invalid("FMCW combine is not prepared");
        Status status = check_context(ctx, inputs, outputs, stream_);
        if (!is_ok(status)) return fail(status);

        const MessageView* message = inputs.at(0);
        if (!message || !message->data || message->contract != kDetectionMapBlockId ||
            message->bytes != sizeof(DetectionMapBlock))
          return fail(invalid("FMCW combine input contract differs"));
        DetectionMapBlock source;
        std::memcpy(&source, message->data, sizeof(source));
        status = validate(source);
        if (!is_ok(status)) return fail(status);
        if (source.header.presence || !same_acquisition(source.header, *ctx.header))
          return fail(invalid("FMCW combine input identity or presence differs"));
        status = tensor(source.rdmap, input_layout_, ctx.exec.device);
        if (!is_ok(status)) return fail(status);

        DetectionMapBlock result{};
        result.header = *ctx.header;
        result.header.contract = kDetectionMapBlockId;
        result.tnow = source.tnow;
        // Combining receivers keeps the map's bins, and so its window records.
        result.doppler_window = source.doppler_window;
        result.range_taper = source.range_taper;
        status = ctx.output_tensor(0, 0, result.rdmap);
        if (is_ok(status)) status = tensor(result.rdmap, output_layout_, ctx.exec.device);
        if (!is_ok(status)) return fail(status);
        TensorView extra{};
        if (is_ok(ctx.output_tensor(0, 1, extra)))
          return fail(invalid("FMCW combine output has extra tensors"));
        status = disjoint(
            {{source.rdmap.data, input_layout_.bytes}, {result.rdmap.data, output_layout_.bytes}});
        if (!is_ok(status)) return fail(status);
        status = internal::refuse_capture(stream_);
        if (!is_ok(status)) return fail(status);

        status = cuda_status(combine_rx(source.rdmap.data,
                                        result.rdmap.data,
                                        input_layout_.shape[0],
                                        output_layout_.elements,
                                        stream_.handle()));
        if (!is_ok(status)) return fail(status);
        status = validate(result);
        if (is_ok(status))
          status = outputs.publish(0, kDetectionMapBlockId, &result, sizeof(result));
        return is_ok(status) ? status : fail(status);
      }

      // Synchronize the stream; an earlier fault is returned instead.
      Status finish(const RunContext& /*run*/) noexcept override {
        if (!is_ok(fault_)) return fault_;
        if (finished_) return success();
        Status status = stream_.valid() ? stream_.synchronize() : success();
        if (!is_ok(status)) return fail(status);
        finished_ = true;
        return success();
      }
    };

  }  // namespace

  // Register the range FFT, Doppler FFT and receive-combine stages.
  Status register_types(Registry& registry) noexcept {
    static bool range = false, doppler = true;
    auto factory = [](void* cookie, const Params&, IStage*& output) noexcept -> Status {
      return create_stage<FftStage>(output, *static_cast<const bool*>(cookie));
    };
    Status status =
        registry.add_stage({kRangeInfo, &kRangeSchema, {&range, factory, delete_stage}, {}, true});
    if (is_ok(status))
      status = registry.add_stage(
          {kDopplerInfo, &kDopplerSchema, {&doppler, factory, delete_stage}, {}, true});
    if (is_ok(status))
      status = registry.add_stage({kCombineInfo,
                                   &kCombineSchema,
                                   {nullptr,
                                    [](void*, const Params&, IStage*& output) noexcept -> Status {
                                      return create_stage<CombineStage>(output);
                                    },
                                    delete_stage},
                                   {},
                                   true});
    return status;
  }
}  // namespace curf::fmcw_processing
