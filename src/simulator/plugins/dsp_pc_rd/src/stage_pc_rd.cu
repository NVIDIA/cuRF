// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief PD pulse-compression and range-Doppler stages around the PC/RD cores.
 *
 * Both stages bind the waveform and timeline models, which define the sample
 * axes. PC filters a fast-time [channel,pulse,sample] signal with the sampled
 * waveform (reverse-conjugate filter, 1/F and a fixed 0.8739 scale); its
 * channel count is the input signal capacity's channel axis. The CPI is the
 * timeline's planned windows, cut into blocks of at most 512 from its first
 * window. PC compresses each block. RD copies each block of one beam
 * [1,pulse,range] into a CPI buffer and, on the CPI's last block, transforms
 * the whole CPI and publishes a complex DetectionMapBlock. PC publishes the
 * range axis on its output port and RD adds the Doppler axis, both from
 * radio::pd_processing_axes. PC's optional range_taper weighs the matched
 * filter's reference samples and RD's optional doppler_window (Hamming by
 * default) the CPI's pulses; each record carries its taper's family,
 * parameters and gains. All FFT, window and filter arithmetic stays in
 * the cores; this file copies data in and out and fills the records. Optional
 * memory planning creates the real FFT plan during discovery to report its
 * workspace.
 */
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <curf/contracts/validation.hpp>
#include <curf/simulation/radio/processing.hpp>
#include <curf/simulator/config/params.hpp>
#include <curf/simulator/config/taper_schema.hpp>
#include <curf/simulator/runtime/capacity.hpp>
#include <curf/simulator/runtime/executor.hpp>
#include <curf/simulator/runtime/factory.hpp>
#include <curf/simulator/runtime/planning.hpp>
#include <curf_internal/dsp_pc_rd_copy.cuh>
#include <curf_internal/native_stream.hpp>
#include <curf_internal/native_tensor.hpp>

#include "pc_rd_stage.hpp"
#include "pulse_doppler/pc_rd_internal.hpp"
#include "pulse_doppler/pc_rd_taper.hpp"

namespace curf::dsp {
  namespace pc_rd_stage_detail {
    using pc_rd_detail::Span;

    constexpr ParamSchema kIntegerSchema{.type = ParamType::integer};
    constexpr ParamSchema kRealSchema{.type = ParamType::real};

    constexpr ParamSchema kRangeTaperSchema = radio::taper_schema(
        param_string("Amplitude taper on the matched filter's reference samples, by family: none "
                     "(default), rectangular, hann, hamming, blackman, blackman_harris, taylor "
                     "(nbar, sidelobe_db), chebyshev (sidelobe_db), kaiser (beta) or custom "
                     "(coefficients, one per waveform sample). SciPy symmetric definitions; "
                     "the gain is not normalized."),
        true);
    constexpr ParamSchema kDopplerWindowSchema = radio::taper_schema(
        param_string("Window over the CPI's pulses before the Doppler FFT, by family: rectangular, "
                     "hann, hamming (default), blackman, blackman_harris, taylor (nbar, "
                     "sidelobe_db), chebyshev (sidelobe_db), kaiser (beta) or custom "
                     "(coefficients, one per CPI pulse). SciPy symmetric definitions; the gain "
                     "is not normalized."),
        false);

    // Read an optional taper the schema has admitted (radio::read_taper).
    Status read_taper(const Params& params,
                      std::string_view key,
                      TaperFamily fallback,
                      radio::Taper& out) noexcept {
      return guarded_setup([&] { out = radio::read_taper(params, key, fallback); });
    }
    constexpr PortInfo kRdInputs[] = {{"array_in", kPulseArrayBlockId, false, {}}};
    constexpr PortInfo kPcOutputs[] = {{"array_out", kPulseArrayBlockId, false, {}}};
    constexpr PortInfo kRdOutputs[] = {{"frame_out", kDetectionMapBlockId, false, {}}};
    constexpr ModelSlotInfo kPdModels[] = {{"waveform", "IWaveform", 1, 0, 0},
                                           {"timeline", "ITimeline", 1, 0, 0}};
    constexpr PortInfo kPdPcInputs[] = {{"signal", kSignalBlockId, false, {}}};
    // PC's channel count comes from the input capacity, not a param.
    constexpr ParamField kPdPcFields[] = {
        {.name = param_string("range_taper"), .schema = &kRangeTaperSchema}};
    constexpr ParamSchema kPdPcSchema{.type = ParamType::object,
                                      .fields = kPdPcFields,
                                      .field_count = std::size(kPdPcFields)};
    constexpr ParamField kPdRdFields[] = {
        {.name = param_string("reference_epoch_gps_ns"), .schema = &kIntegerSchema},
        {.name = param_string("time_origin_s"), .schema = &kRealSchema},
        {.name = param_string("doppler_window"), .schema = &kDopplerWindowSchema}};
    constexpr ParamSchema kPdRdSchema{.type = ParamType::object,
                                      .fields = kPdRdFields,
                                      .field_count = std::size(kPdRdFields)};
    constexpr StageInfo kPdPcInfo{"curf.dsp_pc_rd.pulse_compression",
                                  kPdPcInputs,
                                  1,
                                  kPcOutputs,
                                  1,
                                  kPdModels,
                                  2,
                                  0,
                                  {},
                                  ReusePolicy::gpu_complete};
    // RD gathers the CPI's compressed pulses across blocks before its FFT.
    constexpr StageInfo kPdRdInfo{"curf.dsp_pc_rd.range_doppler",
                                  kRdInputs,
                                  1,
                                  kRdOutputs,
                                  1,
                                  kPdModels,
                                  2,
                                  kStatefulAcrossBlocks,
                                  {},
                                  ReusePolicy::gpu_complete};

    // Check a runtime payload's exact dense shape, device and byte span. Reads
    // metadata only; it neither keeps the storage nor waits for it.
    Status view_span(const TensorView& view,
                     const TensorLayout& wanted,
                     DType type,
                     int device,
                     Span& result) noexcept {
      if (view.dtype != type || view.rank != wanted.rank || view.device_id != device ||
          (view.device != Device::cuda && view.device != Device::cuda_managed))
        return invalid("PC/RD Stage payload type, rank or device differs");
      for (std::size_t i = 0; i < wanted.rank; ++i)
        if (view.shape[i] != wanted.shape[i]) return invalid("PC/RD Stage payload shape differs");
      const std::uintptr_t pointer = reinterpret_cast<std::uintptr_t>(view.data);
      if ((wanted.bytes && !pointer) || (!wanted.bytes && pointer) ||
          wanted.bytes > std::numeric_limits<std::uintptr_t>::max() - pointer)
        return invalid("PC/RD Stage payload span overflows");
      result = {pointer, wanted.bytes};
      return success();
    }

    // Allocate a described CUDA role through the runtime budget; rank zero means absent.
    Status allocate(const RunContext& run,
                    DType type,
                    const TensorLayout& layout,
                    Tensor& out) noexcept {
      if (!layout.rank) return success();
      return prepare_tensor(run, type, Device::cuda, {layout.shape.data(), layout.rank}, out);
    }

    // Copy a described source to dense destination on the stream: one memcpy
    // for dense data, word or byte row copies for pitched crops, otherwise a
    // general byte gather. Callers have checked capacities and aliasing.
    Status copy(const void* source,
                const TensorLayout& source_layout,
                void* destination,
                DType type,
                const Stream& stream) noexcept {
      if (!source_layout.bytes) return success();
      const std::size_t width = dtype_size(type);
      const std::uint8_t rank = source_layout.rank;
      TensorLayout canonical;
      bool dense = (rank == 1 || rank == 3) &&
                   is_ok(dense_layout(type, {source_layout.shape.data(), rank}, canonical)) &&
                   canonical.elements == source_layout.elements &&
                   canonical.bytes == source_layout.bytes;
      for (std::size_t i = 0; dense && i < rank; ++i)
        dense = source_layout.strides[i] == canonical.strides[i];
      if (dense) {
        const Status status = cuda_status(cudaMemcpyAsync(destination,
                                                          source,
                                                          source_layout.bytes,
                                                          cudaMemcpyDeviceToDevice,
                                                          stream.handle()));
        return is_ok(status) ? cuda_status(cudaPeekAtLastError()) : status;
      }

      // Pitched: complex rank three with unit inner stride and padded rows.
      std::size_t rows = 0, outer_stride = 0, row_bytes = 0, pitch_bytes = 0, last_row = 0;
      const bool pitched =
          rank == 3 && (type == DType::c64 || type == DType::c128) && source_layout.shape[0] > 0 &&
          source_layout.shape[1] > 0 && source_layout.shape[2] > 0 &&
          source_layout.strides[0] >= 0 && source_layout.strides[1] >= source_layout.shape[2] &&
          source_layout.strides[2] == 1 &&
          is_ok(dense_layout(type, {source_layout.shape.data(), rank}, canonical)) &&
          canonical.elements == source_layout.elements && canonical.bytes == source_layout.bytes &&
          internal::checked_size_product(source_layout.shape[0], source_layout.shape[1], rows) &&
          internal::checked_size_product(source_layout.shape[1],
                                         source_layout.strides[1],
                                         outer_stride) &&
          outer_stride == static_cast<std::size_t>(source_layout.strides[0]) &&
          internal::checked_size_product(source_layout.shape[2], width, row_bytes) &&
          internal::checked_size_product(source_layout.strides[1], width, pitch_bytes) &&
          internal::checked_size_product(rows - 1, pitch_bytes, last_row) &&
          row_bytes <= internal::kMaxSignedSize - last_row;
      if (pitched) {
        const std::uintptr_t source_address = reinterpret_cast<std::uintptr_t>(source);
        const std::uintptr_t destination_address = reinterpret_cast<std::uintptr_t>(destination);
        const std::size_t source_bytes = last_row + row_bytes;
        if (source_bytes <= std::numeric_limits<std::uintptr_t>::max() - source_address &&
            canonical.bytes <= std::numeric_limits<std::uintptr_t>::max() - destination_address) {
          const unsigned row_blocks = static_cast<unsigned>(rows > 65535 ? 65535 : rows);
          const std::uintptr_t alignment =
              source_address | destination_address | row_bytes | pitch_bytes;
          if (!(alignment & 15))
            copy_pitched_words<16>
                <<<row_blocks, pc_rd_detail::kThreadsPerBlock, 0, stream.handle()>>>(
                    static_cast<const unsigned char*>(source),
                    static_cast<unsigned char*>(destination),
                    rows,
                    row_bytes,
                    pitch_bytes);
          else if (!(alignment & 7))
            copy_pitched_words<8>
                <<<row_blocks, pc_rd_detail::kThreadsPerBlock, 0, stream.handle()>>>(
                    static_cast<const unsigned char*>(source),
                    static_cast<unsigned char*>(destination),
                    rows,
                    row_bytes,
                    pitch_bytes);
          else
            copy_pitched_rows<<<row_blocks, pc_rd_detail::kThreadsPerBlock, 0, stream.handle()>>>(
                static_cast<const unsigned char*>(source),
                static_cast<unsigned char*>(destination),
                rows,
                row_bytes,
                pitch_bytes);
          return cuda_status(cudaPeekAtLastError());
        }
      }

      const std::size_t extent1 =
          rank == 3 ? static_cast<std::size_t>(source_layout.shape[1]) : std::size_t{1};
      const std::size_t extent2 = rank == 3 ? static_cast<std::size_t>(source_layout.shape[2])
                                            : static_cast<std::size_t>(source_layout.shape[0]);
      const std::int64_t stride0 = rank == 3 ? source_layout.strides[0] : 0;
      const std::int64_t stride1 = rank == 3 ? source_layout.strides[1] : 0;
      const std::int64_t stride2 = rank == 3 ? source_layout.strides[2] : source_layout.strides[0];
      copy_bytes<<<pc_rd_detail::blocks(source_layout.bytes),
                   pc_rd_detail::kThreadsPerBlock,
                   0,
                   stream.handle()>>>(static_cast<const unsigned char*>(source),
                                      static_cast<unsigned char*>(destination),
                                      source_layout.bytes,
                                      width,
                                      extent1,
                                      extent2,
                                      stride0,
                                      stride1,
                                      stride2);
      return cuda_status(cudaPeekAtLastError());
    }

    // Put a dense [outer, rows, inner] block at the start of each outer slice
    // of dense [outer, capacity, inner] storage and zero the rows after it, so
    // a short block runs through the transform planned for the longest one.
    // Callers have checked the layouts, so the byte counts cannot overflow.
    Status place_rows(const void* source,
                      void* destination,
                      DType type,
                      std::int64_t outer,
                      std::int64_t rows,
                      std::int64_t capacity,
                      std::int64_t inner,
                      const Stream& stream) noexcept {
      const std::size_t width = dtype_size(type) * static_cast<std::size_t>(inner);
      const std::size_t row_bytes = width * static_cast<std::size_t>(rows);
      const std::size_t pitch = width * static_cast<std::size_t>(capacity);
      if (!outer || !pitch) return success();
      unsigned char* const tail = static_cast<unsigned char*>(destination) + row_bytes;
      Status status = success();
      // One slice (one channel) is plain 1-D work, free of the 2-D pitch limit.
      if (outer == 1) {
        if (row_bytes)
          status = cuda_status(cudaMemcpyAsync(destination,
                                               source,
                                               row_bytes,
                                               cudaMemcpyDeviceToDevice,
                                               stream.handle()));
        if (is_ok(status) && row_bytes < pitch)
          status = cuda_status(cudaMemsetAsync(tail, 0, pitch - row_bytes, stream.handle()));
        return is_ok(status) ? cuda_status(cudaPeekAtLastError()) : status;
      }
      if (row_bytes)
        status = cuda_status(cudaMemcpy2DAsync(destination,
                                               pitch,
                                               source,
                                               row_bytes,
                                               row_bytes,
                                               static_cast<std::size_t>(outer),
                                               cudaMemcpyDeviceToDevice,
                                               stream.handle()));
      if (is_ok(status) && row_bytes < pitch)
        status = cuda_status(cudaMemset2DAsync(tail,
                                               pitch,
                                               0,
                                               pitch - row_bytes,
                                               static_cast<std::size_t>(outer),
                                               stream.handle()));
      return is_ok(status) ? cuda_status(cudaPeekAtLastError()) : status;
    }

    // Copy the leading `rows` entries of axis 1 of a rank-3 source with unit
    // inner stride into dense [shape0, rows, shape2]: one 2-D copy per outer
    // index. Raw byte copies keep the FFT results exact.
    Status copy_rows(const void* source,
                     const TensorLayout& layout,
                     std::int64_t rows,
                     void* destination,
                     DType type,
                     const Stream& stream) noexcept {
      if (layout.rank != 3 || layout.strides[2] != 1 || rows < 0 || rows > layout.shape[1] ||
          layout.strides[1] < layout.shape[2])
        return invalid("PC/RD row copy layout differs");
      const std::size_t width = dtype_size(type);
      const std::size_t row_bytes = static_cast<std::size_t>(layout.shape[2]) * width;
      const std::size_t pitch = static_cast<std::size_t>(layout.strides[1]) * width;
      const std::size_t outer = static_cast<std::size_t>(layout.strides[0]) * width;
      const std::size_t block = row_bytes * static_cast<std::size_t>(rows);
      if (!block) return success();
      for (std::int64_t i = 0; i < layout.shape[0]; ++i) {
        const Status status =
            cuda_status(cudaMemcpy2DAsync(static_cast<unsigned char*>(destination) + block * i,
                                          row_bytes,
                                          static_cast<const unsigned char*>(source) + outer * i,
                                          pitch,
                                          row_bytes,
                                          static_cast<std::size_t>(rows),
                                          cudaMemcpyDeviceToDevice,
                                          stream.handle()));
        if (!is_ok(status)) return status;
      }
      return cuda_status(cudaPeekAtLastError());
    }

    // Owns the FFT core, its private storage and one runtime stream. IsPc
    // selects compression or Doppler. result_view_ shares full_output_'s lease;
    // the runtime output is a separate dense copy. keep_ and uncertain_ keep
    // the whole stage alive after failures that make teardown unsafe.
    template <bool IsPc>
    class Stage final : public IStage,
                        public IStagePlanning,
                        public IStageCapacity,
                        public ICollectionStart {
      Stream stream_;
      PcStorage pc_storage_;
      RdStorage rd_storage_;
      Tensor ingress_, full_output_, tx_copy_, result_view_;
      PcConfig pc_config_;
      RdConfig rd_config_;
      PcRequirements pc_requirements_;
      RdRequirements rd_requirements_;
      TensorLayout input_layout_, output_layout_;
      DType input_dtype_ = DType::c64, output_dtype_ = DType::c64;
      Status fault_ = success();
      int device_ = -1;
      bool configured_ = false, prepared_ = false, planned_ = false;
      bool closed_ = false, keep_ = false, uncertain_ = false;
      // Private allocation sizes reported to the planner; owns no storage.
      std::array<AllocationScale, 10> plan_allocations_{};
      std::size_t plan_count_ = 0;
      bool shape_selected_ = false;
      IWaveform* waveform_ = nullptr;
      radio::PdProcessingAxes pd_profile_{};
      std::int64_t reference_epoch_gps_ns_ = 0;
      // RD: an authored reference_epoch_gps_ns stays fixed across re-arms;
      // the default follows each collection's epoch.
      bool reference_authored_ = false;
      double time_origin_s_ = 0;
      // PC: channel and window axes of the input signal capacity; 0 until the
      // composer passes it to output_capacities. The window axis is the
      // longest block, which sizes PC's transform and output.
      std::int64_t input_channels_ = 0, input_windows_ = 0;
      // RD: the window the next block must start at; the CPI is complete when
      // it reaches first_window + planned_windows.
      std::int64_t next_window_ = 0;
      // RD: the planner's message when the CPI alone exceeds the device budget,
      // and finish's message when the run stopped part way through the CPI;
      // both: the refusal of a custom window of the wrong length; the refusal
      // of an input array that is not one beam of the compressed samples.
      char budget_message_[192] = {}, incomplete_message_[96] = {}, taper_message_[192] = {},
           shape_message_[224] = {};
      // The derived output field and axes; the composer copies them.
      FieldCapacity output_field_{};
      MapAxes axes_{};
      // Declared last so it is destroyed first, while storage and stream live.
      using Core = std::conditional_t<IsPc, PulseCompression, RangeDoppler>;
      Core core_;

      // One entry per distinct private allocation, including the full output
      // backing and the TX copy; result views are not allocations. After
      // discovery the actual FFT workspace is added. The runtime applies pool
      // rounding and counts public outputs separately.
      void update_private_plan() noexcept {
        plan_count_ = 0;
        const auto add = [&](std::size_t bytes) {
          if (bytes) plan_allocations_[plan_count_++] = {Device::cuda, bytes, 0, 0};
        };
        add(input_layout_.bytes);
        if constexpr (IsPc) {
          const PcShape& shape = pc_requirements_.shape;
          for (const TensorLayout* role : {&shape.filter_time,
                                           &shape.matched_spectrum,
                                           &shape.rx_pad,
                                           &shape.rx_fft,
                                           &shape.full_output})
            add(role->bytes);
          add(static_cast<std::size_t>(shape.config.waveform_length) * sizeof(c64));
          add(pc_requirements_.workspace_bytes);
        } else {
          const RdShape& shape = rd_requirements_.shape;
          for (const TensorLayout* role :
               {&shape.window, &shape.windowed_permuted, &shape.fft_permuted, &shape.full_output})
            add(role->bytes);
          add(rd_requirements_.workspace_bytes);
          // The CPI buffer (input_layout_), the FFT roles and the published map.
          std::size_t bytes = output_layout_.bytes;
          for (std::size_t i = 0; i < plan_count_; ++i)
            bytes = plan_allocations_[i].fixed_bytes > internal::kMaxSignedSize - bytes
                        ? internal::kMaxSignedSize
                        : bytes + plan_allocations_[i].fixed_bytes;
          std::snprintf(budget_message_,
                        sizeof(budget_message_),
                        "PD range-Doppler: a CPI of %lld pulses needs %zu device bytes for its "
                        "buffer, Doppler FFT and map, more than the device budget",
                        static_cast<long long>(pd_profile_.timeline.planned_windows),
                        bytes);
        }
      }

      // Keep the first fault and whether GPU work may still be live. A CUDA
      // error is always returned, even after an earlier validation fault, so
      // the runtime quarantines the affected resources.
      Status fail(Status value, bool retain = false) noexcept {
        if (is_ok(fault_) && !is_ok(value)) fault_ = value;
        keep_ |= retain || value.code == StatusCode::cuda_error;
        uncertain_ |= value.code == StatusCode::cuda_error;
        return value.code == StatusCode::cuda_error ? value : fault_;
      }

      // No two active read or write roles may overlap.
      Status check_spans(Span input_span, Span output_span) noexcept {
        std::array<Span, 16> bounds{};
        std::size_t count = 0;
        bounds[count++] = input_span;
        bounds[count++] = output_span;
        const Tensor* tensors[] = {&ingress_,
                                   &full_output_,
                                   &tx_copy_,
                                   &pc_storage_.filter_time,
                                   &pc_storage_.matched_spectrum,
                                   &pc_storage_.rx_pad,
                                   &pc_storage_.rx_fft,
                                   &pc_storage_.workspace,
                                   &rd_storage_.window,
                                   &rd_storage_.windowed_permuted,
                                   &rd_storage_.fft_permuted,
                                   &rd_storage_.workspace};
        for (const Tensor* tensor : tensors) {
          if (!tensor->valid()) continue;
          if (count == bounds.size()) return invalid("PC/RD Stage private role count differs");
          const Status status = pc_rd_detail::tensor_span(*tensor, device_, bounds[count]);
          if (!is_ok(status)) return status;
          ++count;
        }
        for (std::size_t i = 0; i < count; ++i)
          for (std::size_t j = 0; j < i; ++j)
            if (internal::overlap(bounds[i], bounds[j]))
              return invalid("PC/RD Stage active read/write roles overlap");
        return success();
      }

      // Refuse capture or a current-device mismatch before copies or FFTs.
      Status check_stream() noexcept {
        bool active = false;
        Status status = internal::refuse_capture(stream_, active);
        if (is_ok(status)) status = internal::require_current_stream_device(stream_);
        return status;
      }

      // Derive the profile, core config and input and result layouts from the
      // params and the bound waveform and timeline. configure and
      // output_capacities share it, so the published shape has one source.
      // No FFT is planned and no signal is read.
      Status describe(const Params& params, const ModelBindings& models) noexcept {
        config::Error error{};
        Status status = config::validate_params(IsPc ? kPdPcSchema : kPdRdSchema, params, error);
        if (!is_ok(status)) return status;
        waveform_ = dynamic_cast<IWaveform*>(models.at(0));
        const ITimeline* timeline = dynamic_cast<const ITimeline*>(models.at(1));
        if (!waveform_ || !timeline) return invalid("PD waveform or timeline binding differs");
        status = radio::pd_processing_axes(*timeline, *waveform_, pd_profile_);
        if (!is_ok(status)) return status;
        // Pulse compression works on any pulse spacing; the Doppler FFT needs
        // one pulse interval and one carrier.
        if (!IsPc && !pd_profile_.timeline.uniform_pri)
          return unsupported(
              "PD range-Doppler needs a timeline with uniform_pri (one pulse repetition interval)");
        if (!IsPc && !pd_profile_.timeline.constant_carrier)
          return unsupported("PD range-Doppler needs a timeline with constant_carrier");

        input_dtype_ = output_dtype_ = DType::c64;
        if constexpr (IsPc) {
          const std::int64_t channel_count = input_channels_;
          if (!channel_count)
            return invalid("PD compression needs its input signal capacity before configure");
          // Compression works per block, so its transform, scratch and output
          // are sized by the longest block (at most the CPI and 512 windows).
          if (input_windows_ < 1)
            return invalid("PD compression needs a positive input window capacity");
          const std::int64_t pulses = std::min<std::int64_t>({input_windows_,
                                                              pd_profile_.timeline.planned_windows,
                                                              std::int64_t{kMaximumBlockWindows}});
          // Same bound as the physical-array setup; the core still checks FFT
          // row products, cuFFT axis limits and storage bytes.
          if (channel_count < 1 || channel_count > 64)
            return invalid("PD compression supports one through 64 channels");
          // Reverse-conjugate filter, 1/F and a fixed 0.8739 scale, no
          // filter-energy or channel normalization. For N receive samples and
          // L waveform samples the valid crop has N - L + 1 entries.
          pc_config_ = {channel_count,
                        pulses,
                        pd_profile_.timeline.sample_count,
                        pd_profile_.waveform_samples};
          status = read_taper(params, "range_taper", TaperFamily::none, pc_config_.taper);
          if (is_ok(status))
            status = radio::check_taper_length(
                pc_config_.taper,
                static_cast<std::size_t>(pd_profile_.waveform_samples),
                "PD compression range_taper (one coefficient per waveform sample)",
                taper_message_);
          PcShape shape;
          if (is_ok(status)) status = describe_pc(pc_config_, shape);
          if (is_ok(status)) pc_requirements_.shape = shape;
          const std::int64_t dims[] = {channel_count, pulses, pd_profile_.timeline.sample_count};
          if (is_ok(status)) status = dense_layout(DType::c64, dims, input_layout_);
          if (is_ok(status))
            status = dense_layout(DType::c64, {shape.result.shape.data(), 3}, output_layout_);
        } else {
          // One beam [1,P,R] over the whole CPI. input_layout_ is the CPI
          // buffer the blocks fill. The windowed FFT pads to a power of two
          // and crops the shifted output back to P bins.
          const std::int64_t pulses = pd_profile_.timeline.planned_windows;
          rd_config_ = {1, pulses, pd_profile_.compressed_samples};
          status = read_taper(params, "doppler_window", TaperFamily::hamming, rd_config_.window);
          if (is_ok(status))
            status = radio::check_taper_length(
                rd_config_.window,
                static_cast<std::size_t>(pulses),
                "PD range-Doppler doppler_window (one coefficient per CPI pulse)",
                taper_message_);
          RdShape shape;
          if (is_ok(status)) status = describe_rd(rd_config_, shape);
          if (is_ok(status)) rd_requirements_.shape = shape;
          const std::int64_t dims[] = {1, pulses, pd_profile_.compressed_samples};
          if (is_ok(status)) status = dense_layout(DType::c64, dims, input_layout_);
          if (is_ok(status))
            status = dense_layout(DType::c64, {shape.result.shape.data(), 3}, output_layout_);
          if (is_ok(status))
            status = guarded_setup([&] {
              reference_authored_ = find(params, "reference_epoch_gps_ns") != nullptr;
              reference_epoch_gps_ns_ = integer(params,
                                                "reference_epoch_gps_ns",
                                                pd_profile_.timeline.collection_epoch.gps_ns);
              time_origin_s_ = real(params, "time_origin_s", time_origin_s_);
            });
        }
        return status;
      }

     public:
      // Member order destroys the core and storage before the stream.
      ~Stage() noexcept override = default;

      StageInfo info() const noexcept override { return IsPc ? kPdPcInfo : kPdRdInfo; }

      Status configure(const Params& params, const ModelBindings& models) noexcept override {
        if (!is_ok(fault_)) return fault_;
        if (configured_ || closed_ || models.count != 2)
          return invalid("PC/RD Stage configure lifecycle differs");
        const Status status = describe(params, models);
        if (!is_ok(status)) return status;

        update_private_plan();
        configured_ = true;
        return success();
      }

      // The one c64 output tensor (PulseArrayBlock.data or
      // DetectionMapBlock.rdmap) has the dense result layout. PC takes its
      // channel count from the input SignalBlock.data capacity [Ch, W, S].
      // PC publishes the range axis; RD adds the Doppler axis to its input's
      // and publishes none when its input has none.
      Status output_capacities(const CapacityQuery& query,
                               PortCapacity* outputs,
                               std::size_t output_count) noexcept override {
        if (output_count != 1 || !query.params)
          return invalid("PC/RD Stage capacity query differs");
        if constexpr (IsPc) {
          const PortCapacity* input = query.input(0);
          const TensorSpec* signal = input ? input->field(offsetof(SignalBlock, data)) : nullptr;
          if (!signal || signal->rank != 3)
            return invalid("PD compression needs a rank-3 input signal capacity");
          input_channels_ = signal->shape[0];
          input_windows_ = signal->shape[1];
        }
        const Status status = describe(*query.params, query.models);
        if (!is_ok(status)) return status;
        // RD forms one beam: its input must be one channel of the compressed
        // samples. Refuse any other input here, at composition, rather than at
        // the first block.
        if constexpr (!IsPc) {
          const PortCapacity* input = query.input(0);
          const TensorSpec* array = input ? input->field(offsetof(PulseArrayBlock, data)) : nullptr;
          if (array && array->rank == 3 && array->shape[0] != 1) {
            std::snprintf(shape_message_,
                          sizeof(shape_message_),
                          "PD range-Doppler forms one beam, but its input array_in has %lld "
                          "channels: combine them first (curf.dsp_beamforming.beamforming "
                          "between pulse compression and range-Doppler)",
                          static_cast<long long>(array->shape[0]));
            return invalid(shape_message_);
          }
          if (array && array->rank == 3 && array->shape[2] != input_layout_.shape[2]) {
            std::snprintf(shape_message_,
                          sizeof(shape_message_),
                          "PD range-Doppler input array_in has %lld range samples; the bound "
                          "waveform and timeline give %lld compressed samples",
                          static_cast<long long>(array->shape[2]),
                          static_cast<long long>(input_layout_.shape[2]));
            return invalid(shape_message_);
          }
        }

        output_field_.field_offset =
            IsPc ? offsetof(PulseArrayBlock, data) : offsetof(DetectionMapBlock, rdmap);
        output_field_.tensor = {output_dtype_, Device::cuda, output_layout_.rank, {}};
        for (std::size_t axis = 0; axis < output_layout_.rank; ++axis)
          output_field_.tensor.shape[axis] = output_layout_.shape[axis];
        outputs[0] = {true, &output_field_, 1};

        if constexpr (IsPc) {
          axes_ = MapAxes::range_only(pd_profile_.range_origin_m,
                                      pd_profile_.range_bin_spacing_m,
                                      pd_profile_.timeline.geometry);
          outputs[0].axes = &axes_;
        } else if (const PortCapacity* input = query.input(0); input && input->axes) {
          axes_ = *input->axes;
          axes_.doppler_bin_spacing_hz = pd_profile_.doppler_bin_spacing_hz;
          axes_.velocity_bin_spacing_mps = pd_profile_.velocity_bin_spacing_mps;
          axes_.doppler_zero_bin = pd_profile_.doppler_zero_bin;
          outputs[0].axes = &axes_;
        }
        return success();
      }

      // Create the stream and the real FFT plan before budget selection, so
      // the reported workspace is exact. No waveform call or tensor allocation
      // happens here. A repeat on the same device reuses the plan; finish
      // closes it even if selection later fails.
      Status discover(const RunContext& run) noexcept override {
        if (!is_ok(fault_)) return fault_;
        if (!configured_ || prepared_ || closed_)
          return invalid("PC/RD discovery lifecycle differs");
        if (planned_)
          return run.device == device_ ? success() : invalid("PC/RD discovery device differs");
        Status status = prepare_stream(run, stream_);
        if (!is_ok(status)) return fail(status);
        device_ = run.device;
        if constexpr (IsPc) {
          status = core_.plan(pc_config_, stream_, pc_requirements_);
        } else {
          status = core_.plan(rd_config_, stream_, rd_requirements_);
        }
        if (!is_ok(status)) return fail(status, true);
        planned_ = true;
        update_private_plan();
        return success();
      }

      // The longest block a stage accepts: PC's planned transform, and for RD
      // any block of the CPI up to the 512-window limit.
      std::int64_t maximum_block() const noexcept {
        if constexpr (IsPc)
          return pc_config_.pulses;
        else
          return std::min<std::int64_t>(pd_profile_.timeline.planned_windows, kMaximumBlockWindows);
      }

      // Payload roles are fixed: PC's by its longest block, RD's by the CPI.
      // Both accept any block that tiles the CPI, so they declare partitions.
      Status planning_info(PlanningStageInfo& out) const noexcept override {
        if (!configured_) return invalid("PC/RD planning requires configuration");
        out = {};
        out.private_allocations = plan_allocations_.data();
        out.private_count = plan_count_;
        out.maximum_windows = static_cast<std::int32_t>(maximum_block());
        out.partitions = true;
        if constexpr (!IsPc) out.budget_message = budget_message_;
        return success();
      }

      // Accept blocks up to the longest one. Processing reads only the
      // windows, so a look-back halo of earlier transmissions is allowed.
      Status select_shape(PlanShape shape) noexcept override {
        if (!configured_ || shape_selected_ || prepared_ || closed_ || shape.windows < 1 ||
            shape.windows > maximum_block() || shape.transmissions < shape.windows)
          return invalid("PC/RD planned frame differs");
        shape_selected_ = true;
        return success();
      }

      // Discover if needed, allocate every described role, then prepare the
      // core once. PC first samples the waveform into its TX copy on the stream.
      Status prepare(const RunContext& run) noexcept override {
        if (!is_ok(fault_)) return fault_;
        if (!configured_ || prepared_ || closed_)
          return invalid("PC/RD Stage prepare lifecycle differs");
        Status status = discover(run);
        if (!is_ok(status)) return fail(status);
        // Discovery may have run before budget selection; recheck the current
        // device and capture state without replacing the plan or stream.
        status = internal::require_current_stream_device(stream_);
        bool capturing = false;
        if (is_ok(status)) status = internal::refuse_capture(stream_, capturing);
        if (!is_ok(status)) return fail(status, true);

        if constexpr (IsPc) {
          const PcShape& shape = pc_requirements_.shape;
          status = allocate(run, DType::c64, shape.filter_time, pc_storage_.filter_time);
          if (is_ok(status))
            status =
                allocate(run, DType::c64, shape.matched_spectrum, pc_storage_.matched_spectrum);
          if (is_ok(status)) status = allocate(run, DType::c64, shape.rx_pad, pc_storage_.rx_pad);
          if (is_ok(status)) status = allocate(run, DType::c64, shape.rx_fft, pc_storage_.rx_fft);
          if (is_ok(status) && pc_requirements_.workspace_bytes) {
            if (pc_requirements_.workspace_bytes >
                static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max()))
              return fail(unsupported("PC workspace exceeds the Tensor shape representation"));
            const std::int64_t workspace_shape[] = {
                static_cast<std::int64_t>(pc_requirements_.workspace_bytes)};
            status = prepare_tensor(run,
                                    DType::u8,
                                    Device::cuda,
                                    workspace_shape,
                                    pc_storage_.workspace);
          }
          if (is_ok(status)) {
            const std::int64_t tx_shape[] = {shape.config.waveform_length};
            status = prepare_tensor(run, DType::c64, Device::cuda, tx_shape, tx_copy_);
          }
        } else {
          const RdShape& shape = rd_requirements_.shape;
          status = allocate(run, DType::f32, shape.window, rd_storage_.window);
          if (is_ok(status))
            status =
                allocate(run, DType::c64, shape.windowed_permuted, rd_storage_.windowed_permuted);
          if (is_ok(status))
            status = allocate(run, DType::c64, shape.fft_permuted, rd_storage_.fft_permuted);
          if (is_ok(status) && rd_requirements_.workspace_bytes) {
            if (rd_requirements_.workspace_bytes >
                static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max()))
              return fail(unsupported("RD workspace exceeds the Tensor shape representation"));
            const std::int64_t workspace_shape[] = {
                static_cast<std::int64_t>(rd_requirements_.workspace_bytes)};
            status = prepare_tensor(run,
                                    DType::u8,
                                    Device::cuda,
                                    workspace_shape,
                                    rd_storage_.workspace);
          }
        }
        if (is_ok(status)) status = allocate(run, input_dtype_, input_layout_, ingress_);
        const TensorLayout& full = [&]() -> const TensorLayout& {
          if constexpr (IsPc)
            return pc_requirements_.shape.full_output;
          else
            return rd_requirements_.shape.full_output;
        }();
        if (is_ok(status)) status = allocate(run, output_dtype_, full, full_output_);
        if (!is_ok(status)) return fail(status);

        if constexpr (IsPc) {
          {
            TensorView view{};
            AllocationLease lease;
            status = tx_copy_.dense_view(view, lease);
            ExecCtx setup{};
            setup.stream = stream_.handle();
            setup.device = run.device;
            setup.alloc = run.alloc;
            if (is_ok(status))
              status = waveform_->samples(0, pd_profile_.sample_rate_hz, view, setup);
            if (is_ok(status)) status = tx_copy_.record_use(stream_);
            if (!is_ok(status)) return fail(status, true);
          }
          status = core_.prepare(tx_copy_, pc_storage_);
        } else
          status = core_.prepare(rd_storage_);
        if (!is_ok(status)) return fail(status, true);
        next_window_ = pd_profile_.timeline.first_window;
        prepared_ = true;
        return success();
      }

      // Check one block of the configured CPI and the output, copy the input
      // in, run the core and copy its (possibly pitched) result to the runtime
      // output. PC compresses each block. RD writes each block's rows into its
      // CPI buffer and, on the block that ends the CPI, runs the Doppler FFT
      // and publishes the map; it publishes nothing on earlier blocks.
      // Publishing orders consumers through the runtime's output leases; it
      // does not wait for the GPU. A retained failure keeps the stage and all
      // owners rather than tearing down possibly live work.
      Status execute(BlockContext& context,
                     const Inputs& inputs,
                     Outputs& outputs) noexcept override {
        if (uncertain_)
          return failure(StatusCode::cuda_error, "PC/RD Stage retains uncertain work");
        if (!is_ok(fault_)) return fault_;
        if (!prepared_ || closed_ || !context.header || !outputs.publish_fn || inputs.count != 1 ||
            reinterpret_cast<std::uintptr_t>(context.header) % alignof(BlockHeader) ||
            context.exec.device != device_ || context.stream() != stream_.handle())
          return fail(invalid("PC/RD Stage execution context differs"));
        Status status = validate(*context.header, kPulseBlockId);
        if (!is_ok(status)) return fail(status);

        // Adapt the input record to a PulseArrayBlock.
        const MessageView* message = inputs.at(0);
        PulseArrayBlock source{};
        if constexpr (IsPc) {
          // Fast-time IQ is used as is: each channel stays a compression row batch.
          if (!message || !message->data || message->contract != kSignalBlockId ||
              message->bytes != sizeof(SignalBlock))
            return fail(invalid("PD pulse compression requires a SignalBlock"));
          const SignalBlock& signal = *static_cast<const SignalBlock*>(message->data);
          status = validate(signal);
          if (!is_ok(status)) return fail(status);
          if (signal.header.domain != Domain::fast_time ||
              signal.header.n_ch != pc_config_.channels ||
              signal.header.n_win != context.header->window_count ||
              signal.header.n_samp != pd_profile_.timeline.sample_count ||
              signal.header.axis0 != pd_profile_.timeline.axis0 ||
              signal.header.axis_step != pd_profile_.timeline.axis_step)
            return fail(invalid("PD signal sampling differs from the waveform timeline"));
          source.header = *context.header;
          source.header.contract = kPulseArrayBlockId;
          source.data = signal.data;
          if (signal.header.block_index != context.header->block_index ||
              signal.header.receiver_id != context.header->receiver_id)
            return fail(invalid("PD signal identity differs"));
        } else {
          if (!message || !message->data || message->contract != kPulseArrayBlockId ||
              message->bytes != sizeof(PulseArrayBlock))
            return fail(invalid("PC/RD Stage input record differs"));
          std::memcpy(&source, message->data, sizeof(source));
        }
        status = validate(source);
        if (!is_ok(status)) return fail(status);
        if (!same_acquisition(source.header, *context.header))
          return fail(invalid("PC/RD Stage input identity differs"));

        // The block must lie inside the CPI and fit the longest planned block.
        // RD also needs the blocks in order, each starting where the last ended.
        const std::int64_t planned = pd_profile_.timeline.planned_windows;
        const std::int64_t windows = source.header.window_count;
        const std::int64_t offset = source.header.window_begin - pd_profile_.timeline.first_window;
        if constexpr (!IsPc)
          if (source.header.window_begin != next_window_)
            return fail(invalid("PD range-Doppler block does not continue its CPI in order"));
        if (windows < 1 || windows > maximum_block() || offset < 0 || offset > planned - windows)
          return fail(invalid("PD processing block lies outside its configured CPI"));
        const bool publish = IsPc || offset + windows == planned;
        TensorLayout block_input;
        const std::int64_t input_dims[] = {input_layout_.shape[0], windows, input_layout_.shape[2]};
        Span input_span{}, output_span{};
        status = dense_layout(input_dtype_, input_dims, block_input);
        if (is_ok(status))
          status = view_span(source.data, block_input, input_dtype_, device_, input_span);
        if (!is_ok(status)) return fail(status);

        // Prepare the output record and check its tensor. PC publishes the
        // block's windows; RD publishes the whole CPI once.
        PulseArrayBlock pc_output{};
        DetectionMapBlock rd_output{};
        TensorView* target = nullptr;
        TensorLayout block_output = output_layout_;
        if (publish) {
          if constexpr (IsPc) {
            std::memcpy(&pc_output.header, &source.header, sizeof(BlockHeader));
            pc_output.range_taper = pc_requirements_.taper;
            target = &pc_output.data;
          } else {
            std::memcpy(&rd_output.header, &source.header, sizeof(BlockHeader));
            rd_output.header.contract = kDetectionMapBlockId;
            rd_output.header.presence = 0;
            rd_output.policy = DetectionMapPolicy::inclusive;
            // The range taper comes with the compressed pulses of the CPI's last block.
            rd_output.doppler_window = rd_requirements_.window;
            rd_output.range_taper = source.range_taper;
            target = &rd_output.rdmap;
          }
          status = context.output_tensor(0, 0, *target);
          if (!is_ok(status)) return fail(status);
          if constexpr (IsPc) {
            if (target->rank != 3 || target->shape[1] < windows)
              return fail(invalid("PC/RD Stage output capacity is short"));
            target->shape[1] = windows;
            const std::int64_t output_dims[] = {output_layout_.shape[0],
                                                windows,
                                                output_layout_.shape[2]};
            status = dense_layout(output_dtype_, output_dims, block_output);
            if (!is_ok(status)) return fail(status);
            status = validate(pc_output);
          } else
            status = validate(rd_output);
          if (is_ok(status))
            status = view_span(*target, block_output, output_dtype_, device_, output_span);
          if (is_ok(status) && target->device != Device::cuda)
            status = invalid("PC/RD Stage output must be runtime CUDA storage");
          if (!is_ok(status)) return fail(status);
        }
        status = check_spans(input_span, output_span);
        if (is_ok(status)) status = internal::require_owning_stream(stream_, device_);
        if (!is_ok(status)) return fail(status);
        if constexpr (!IsPc) {
          // tnow = time_origin_s + (block epoch - reference epoch) in seconds.
          const std::int64_t epoch_gps_ns = context.header->epoch.gps_ns;
          if ((reference_epoch_gps_ns_ > 0 && epoch_gps_ns < INT64_MIN + reference_epoch_gps_ns_) ||
              (reference_epoch_gps_ns_ < 0 && epoch_gps_ns > INT64_MAX + reference_epoch_gps_ns_))
            return fail(invalid("PD clock offset overflows"));
          rd_output.tnow = time_origin_s_ + double(epoch_gps_ns - reference_epoch_gps_ns_) * 1e-9;
          if (!std::isfinite(rd_output.tnow)) return fail(invalid("PD caller time is nonfinite"));
        }

        // Copy in. PC pads a short block to its planned transform; RD puts the
        // rows at their place in the CPI buffer (row 0 for a one-block CPI).
        status = check_stream();
        if (!is_ok(status)) return fail(status);
        unsigned char* ingress = static_cast<unsigned char*>(ingress_.data());
        // RD always publishes the whole map; PC only a short block takes rows.
        const bool whole = !IsPc || windows == input_layout_.shape[1];
        if constexpr (IsPc)
          status = whole ? copy(source.data.data, input_layout_, ingress, input_dtype_, stream_)
                         : place_rows(source.data.data,
                                      ingress,
                                      input_dtype_,
                                      input_layout_.shape[0],
                                      windows,
                                      input_layout_.shape[1],
                                      input_layout_.shape[2],
                                      stream_);
        else
          status = copy(source.data.data,
                        block_input,
                        ingress + static_cast<std::size_t>(offset) * block_input.strides[1] *
                                      dtype_size(input_dtype_),
                        input_dtype_,
                        stream_);
        if (!is_ok(status)) return fail(status, true);
        if (!publish) {
          next_window_ += windows;
          return success();
        }

        // Run the core, copy out and publish.
        status = core_.apply(ingress_, full_output_, result_view_, stream_);
        if (!is_ok(status)) return fail(status, true);
        status = whole ? copy(result_view_.data(),
                              result_view_.layout(),
                              target->data,
                              output_dtype_,
                              stream_)
                       : copy_rows(result_view_.data(),
                                   result_view_.layout(),
                                   windows,
                                   target->data,
                                   output_dtype_,
                                   stream_);
        if (!is_ok(status)) return fail(status, true);
        // full_output_ still holds the backing, so this drops only the view.
        result_view_.reset();
        if constexpr (IsPc)
          status = outputs.publish(0, kPulseArrayBlockId, &pc_output, sizeof(pc_output));
        else {
          next_window_ += windows;
          status = outputs.publish(0, kDetectionMapBlockId, &rd_output, sizeof(rd_output));
        }
        return is_ok(status) ? status : fail(status);
      }

      // A re-arm replaces the cached timeline. PC rebuilds its matched filter
      // as prepare does (TX samples, taper, filter FFT), since the waveform may
      // have new chips (B2); the waveform has written them before any stage
      // applies. RD starts the next CPI from its first window (every row of the
      // CPI buffer is rewritten) and moves a default time reference to the new
      // collection epoch. The CPI must be complete or not begun, which a
      // quiescent Session guarantees.
      Status check_collection_start(const CollectionStart&) const noexcept override {
        if (!prepared_ || closed_) return invalid("PC/RD Stage is not prepared for re-arm");
        if constexpr (IsPc) {
          // The rebuild runs on this stage's stream from the caller's thread.
          bool capturing = false;
          Status status = internal::require_current_stream_device(stream_);
          if (is_ok(status)) status = internal::refuse_capture(stream_, capturing);
          if (!is_ok(status)) return status;
        } else {
          const std::int64_t first = pd_profile_.timeline.first_window;
          if (next_window_ != first && next_window_ != first + pd_profile_.timeline.planned_windows)
            return invalid("PD range-Doppler re-arm needs a complete CPI");
        }
        return success();
      }
      Status apply_collection_start(const CollectionStart& start) noexcept override {
        Status status = check_collection_start(start);
        if (!is_ok(status)) return status;
        pd_profile_.timeline = start.timeline;
        if constexpr (IsPc) {
          // The PC object rebuilds from tx_copy_, which it shares.
          TensorView view{};
          AllocationLease lease;
          status = tx_copy_.dense_view(view, lease);
          ExecCtx setup{};
          setup.stream = stream_.handle();
          setup.device = device_;
          if (is_ok(status))
            status = waveform_->samples(0, pd_profile_.sample_rate_hz, view, setup);
          if (is_ok(status)) status = tx_copy_.record_use(stream_);
          if (is_ok(status)) status = core_.rebuild_filter();
          if (!is_ok(status)) return fail(status, true);
        } else {
          next_window_ = start.timeline.first_window;
          if (!reference_authored_)
            reference_epoch_gps_ns_ = start.timeline.collection_epoch.gps_ns;
        }
        return success();
      }

      // Close a healthy planned core once. Retained or uncertain work forbids
      // teardown; an earlier validation fault alone does not. RD also reports
      // a CPI that some blocks began but the run never completed: it published
      // no map, which must not pass for a clean run.
      Status finish(const RunContext&) noexcept override {
        if (uncertain_)
          return failure(StatusCode::cuda_error, "PC/RD Stage retains uncertain work");
        if (closed_) return fault_;
        if (keep_) return fault_;
        if (planned_) {
          const Status status = core_.finish();
          if (!is_ok(status)) return fail(status, true);
        }
        closed_ = true;
        if constexpr (!IsPc) {
          const std::int64_t first = pd_profile_.timeline.first_window;
          const std::int64_t planned = pd_profile_.timeline.planned_windows;
          if (is_ok(fault_) && prepared_ && next_window_ != first &&
              next_window_ != first + planned) {
            std::snprintf(incomplete_message_,
                          sizeof(incomplete_message_),
                          "PD range-Doppler CPI ended after %lld of %lld windows",
                          static_cast<long long>(next_window_ - first),
                          static_cast<long long>(planned));
            return fail(invalid(incomplete_message_));
          }
        }
        return fault_;
      }

      // True when the core is closed and nothing must be kept alive.
      bool destroyable() noexcept {
        if (keep_ || uncertain_) return false;
        // Teardown has no caller to report to; closed_ and keep_ carry the outcome.
        static_cast<void>(finish(RunContext{}));
        return closed_ && !keep_;
      }
    };

    // Allocate a stage; CUDA setup happens in prepare.
    template <bool IsPc>
    Status create(void*, const Params&, IStage*& out) noexcept {
      return create_stage<Stage<IsPc>>(out);
    }

    // Delete a safely closed stage; leak one that may still have live work.
    template <bool IsPc>
    void destroy(void*, IStage* raw) noexcept {
      Stage<IsPc>* stage = static_cast<Stage<IsPc>*>(raw);
      if (stage && stage->destroyable()) delete stage;
    }
  }  // namespace pc_rd_stage_detail

  // Register both stages; return the first failure, keeping earlier entries.
  Status register_pd_stages(Registry& registry) noexcept {
    using namespace pc_rd_stage_detail;
    Status status = registry.add_stage(
        {kPdPcInfo, &kPdPcSchema, {nullptr, create<true>, destroy<true>}, {}, true});
    if (is_ok(status))
      status = registry.add_stage(
          {kPdRdInfo, &kPdRdSchema, {nullptr, create<false>, destroy<false>}, {}, true});
    return status;
  }
}  // namespace curf::dsp
