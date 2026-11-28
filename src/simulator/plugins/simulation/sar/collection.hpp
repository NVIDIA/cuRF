// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Shared SAR processing helpers and the matched-reference model API.
 *
 * processing:: holds parameter-schema builders, tensor checks, the prepared
 * Storage and the Collection that orders one acquisition across blocks for the
 * SAR imager. The declarations below bind, seal and query the matched-reference
 * model implemented in matched_reference.cpp.
 */
#pragma once

#include <curf/io/record_validation.hpp>
#include <curf/simulator/config/taper_schema.hpp>
#include <curf/simulator/runtime/capacity.hpp>
#include <curf/simulator/runtime/stage_io.hpp>

#include "common/models.hpp"
#include "sar/sar_reference.hpp"

namespace curf::scene::detail {
  namespace processing {
    // Copy a nonempty, filename-safe identifier with a terminating NUL. Throws
    // ParamError rather than truncating or repairing characters.
    inline void identifier(ParamString value, char (&out)[64]) {
      require(value.data && value.size && value.size < sizeof(out),
              "processing identifier must contain 1..63 bytes");
      for (std::size_t i = 0; i < value.size; ++i) {
        const auto character = static_cast<unsigned char>(value.data[i]);
        require((character >= 'a' && character <= 'z') || (character >= 'A' && character <= 'Z') ||
                    (character >= '0' && character <= '9') || character == '.' ||
                    character == '_' || character == '-' || character == '+',
                "processing identifier must use letters, digits, dot, underscore, minus or plus");
      }
      std::fill(std::begin(out), std::end(out), '\0');
      std::memcpy(out, value.data, value.size);
      out[value.size] = '\0';
    }

    // Borrow output field index and require exactly the expected dtype,
    // device and dense shape.
    inline Status exact_output(BlockContext& ctx,
                               std::size_t index,
                               const TensorSpec& expected,
                               TensorView& result) noexcept {
      Status status = ctx.output_tensor(0, index, result);
      if (!is_ok(status)) return status;
      if (result.rank != expected.rank || result.dtype != expected.dtype ||
          result.device != expected.device)
        return invalid("processing output capacity type/rank differs");
      for (std::size_t axis = 0; axis < expected.rank; ++axis)
        if (result.shape[axis] != expected.shape[axis])
          return invalid("processing output capacity shape differs");
      return validate_dense_view(result);
    }

    // Reject an output that has more than count fields.
    inline Status no_extra_output(BlockContext& ctx, std::size_t count) noexcept {
      TensorView extra{};
      return is_ok(ctx.output_tensor(0, count, extra))
                 ? invalid("processing output capacity contains an extra field")
                 : success();
    }

    // Have the preparation budget layer check all three memory pools.
    inline Status pool_limits(const RunContext& run) noexcept {
      for (const Device device : {Device::cuda, Device::host_pinned, Device::host}) {
        PoolStats actual{};
        const Status status = prepare_pool_stats(run, device, actual);
        if (!is_ok(status)) return status;
      }
      return success();
    }

    // Heap-allocated owner of a stage's prepared tensors and its stream. After
    // a failed completion the whole group stays alive, because queued work may
    // still use its leases.
    struct Storage {
      Stream stream;
      std::array<Tensor, 16> tensors{};
      bool queued = false;
      bool completion_failed = false;

      // A failed completion is terminal: later calls fail without waiting.
      Status synchronize() noexcept {
        if (completion_failed)
          return failure(StatusCode::cuda_error, "processing storage is quarantined");
        const Status status = queued ? stream.synchronize() : success();
        if (!is_ok(status)) completion_failed = true;
        return status;
      }

      // Prepare one owning tensor from the budgeted pool at setup time.
      Status allocate(const RunContext& run,
                      std::size_t index,
                      DType dtype,
                      Device device,
                      std::initializer_list<std::int64_t> dims) noexcept {
        if (index >= tensors.size()) return invalid("processing setup tensor index differs");
        TensorLayout layout{};
        Status status = dense_layout(dtype, {dims.begin(), dims.size()}, layout);
        if (!is_ok(status)) return status;
        return prepare_tensor(run, dtype, device, {dims.begin(), dims.size()}, tensors[index]);
      }

      void* data(std::size_t index) noexcept { return tensors[index].data(); }

      Status view(std::size_t index, TensorView& value) noexcept {
        AllocationLease lease;
        return tensors[index].dense_view(value, lease);
      }

      // Record use of every tensor on the prepared stream before queuing work.
      // A partial failure quarantines the whole Storage.
      Status use(cudaStream_t actual) noexcept {
        if (!actual || actual != stream.handle())
          return invalid("processing requires its prepared stream");
        for (Tensor& tensor : tensors) {
          if (!tensor.lease().valid()) continue;
          const Status status = tensor.record_use(stream);
          if (!is_ok(status)) {
            completion_failed = true;
            return status;
          }
        }
        queued = true;
        return success();
      }
    };

    // Clear the pointer and delete the Storage only after a healthy
    // completion; otherwise leave it alive for the queued work.
    inline void release(Storage*& storage) noexcept {
      Storage* value = std::exchange(storage, nullptr);
      if (!value) return;
      if (!is_ok(value->synchronize())) return;
      delete value;
    }

    // Create a Storage with its own prepared stream; sets out only on success.
    inline Status make_storage(const RunContext& run, Storage*& out) noexcept {
      try {
        auto* value = new Storage;
        const Status status = prepare_stream(run, value->stream);
        if (!is_ok(status)) {
          delete value;
          return status;
        }
        out = value;
        return success();
      } catch (const std::bad_alloc&) {
        return failure(StatusCode::out_of_memory, "processing storage setup failed");
      }
    }

    // Fill count finite weights from an explicit list of exactly
    // count values or a window (radio::Taper, rectangular when absent). The
    // sum must be positive; the authored scaling is kept. Named families all
    // use the imported generator through radio::taper_weights.
    inline void weights(const Params& params,
                        const char* window_name,
                        const char* explicit_name,
                        std::size_t count,
                        double* out) {
      const Params* explicit_values = find(params, explicit_name);
      const radio::Taper taper = radio::read_taper(params, window_name, TaperFamily::rectangular);
      if (explicit_values) {
        const ParamList values = list(*explicit_values, count, count);
        for (std::size_t i = 0; i < count; ++i) out[i] = number(values.data[i]);
      } else {
        const Status status = radio::taper_weights(taper, std::span<double>(out, count));
        if (!is_ok(status)) throw ParamError{status.message};
      }
      double sum = 0;
      for (std::size_t i = 0; i < count; ++i) {
        require(std::isfinite(out[i]), "processing weight is nonfinite");
        if (explicit_values || taper.family == TaperFamily::custom)
          require(out[i] >= 0, "authored processing weight is negative");
        sum += out[i];
      }
      require(std::isfinite(sum) && sum > 0, "processing weights have no positive finite sum");
    }

    // Copy host bytes into an output view; zero bytes touches nothing.
    inline void put(const TensorView& out, const void* data, std::size_t bytes) noexcept {
      if (bytes) std::memcpy(out.data, data, bytes);
    }

    // One ordered, single-channel collection of nominal pulses. profile is
    // a copy of the timeline's description and nominal rows. Callers validate
    // a block, publish their output and then commit it, so counters only
    // advance on success.
    struct Collection {
      radio::TimelineRows profile{};
      SceneFrameInfo frame{};
      std::uint64_t run = 0, scenario = 0, version = 0;
      std::int32_t contributed = 0;
      std::int64_t last_block = -1;
      SignalBlockHeader first_signal{};
      bool first = true;

      // Record the run, scenario and frame identity of the configured collection.
      Status prepare(const RunContext& ctx) noexcept {
        Status status = check_run_context(ctx);
        if (!is_ok(status)) return status;
        if (profile.planned_windows < 1 ||
            profile.pulse_times_s.size() != static_cast<std::size_t>(profile.planned_windows) ||
            profile.transmission_ids.size() != profile.pulse_times_s.size())
          return invalid("processing timeline profile differs");
        run = ctx.run_id;
        scenario = ctx.scene->scenario_id;
        version = ctx.scene->version;
        frame = ctx.scene->frame;
        return success();
      }

      // Require consecutive windows, increasing block indices, matching
      // nominal TX and phase IDs and the original pulse times. By default each
      // receive window has its own TX row. With history=true each nominal ID is
      // looked up in the whole TX slice, which also holds earlier transmissions.
      // Never changes the collection.
      Status validate_inputs(const BlockContext& ctx,
                             const PulseBlock& pulse,
                             const SignalBlock& signal,
                             Domain domain,
                             bool history = false) const noexcept {
        if (!ctx.header || !same_acquisition(*ctx.header, pulse.header) ||
            pulse.header.run_id != run || pulse.header.scenario_id != scenario ||
            pulse.header.scene_version != version ||
            pulse.header.receiver_id != profile.receiver_id ||
            pulse.header.block_index <= last_block ||
            pulse.header.window_begin != profile.first_window + contributed ||
            pulse.header.window_count <= 0 ||
            pulse.header.window_count > profile.planned_windows - contributed ||
            (!history && pulse.header.tx_count != pulse.header.window_count))
          return invalid("processing current block or collection order differs");

        Status status = validate(pulse);
        if (!is_ok(status)) return status;
        status = validate(signal);
        if (!is_ok(status)) return status;
        if (profile.domain != domain || signal.header.domain != domain ||
            signal.header.dtype != DType::c64 || signal.header.unit != SampleUnit::sqrt_w ||
            signal.header.phase_sgn != -1 || signal.header.n_ch != 1 ||
            signal.header.n_win != pulse.header.window_count ||
            signal.header.n_samp != profile.sample_count ||
            signal.header.block_index != static_cast<std::uint64_t>(pulse.header.block_index) ||
            signal.header.receiver_id != pulse.header.receiver_id ||
            signal.header.axis0 != profile.axis0 || signal.header.axis_step != profile.axis_step ||
            !std::isfinite(signal.header.noise_power) || signal.header.noise_power < 0)
          return invalid("processing source signal identity/sampling differs");
        if (!first && (signal.header.unit != first_signal.unit ||
                       signal.header.noise_power != first_signal.noise_power ||
                       signal.header.cal_constant != first_signal.cal_constant))
          return invalid("processing source quantity changes within collection");

        for (std::int32_t i = 0; i < pulse.header.window_count; ++i) {
          const auto row = static_cast<std::size_t>(contributed + i);
          const int source = history ? nominal_row(pulse, i) : i;
          if (source < 0) return invalid("processing nominal TX source is absent");
          if (host_id(pulse.tx.transmission_id, source) != profile.transmission_ids[row] ||
              host_id(pulse.windows.NominalTx, i) != profile.transmission_ids[row] ||
              host_u32(pulse.tx.tx_phase_ref_id, source) != profile.tx_phase_ref_id ||
              host_u32(pulse.windows.RxPhaseRefId, i) != profile.rx_phase_ref_id ||
              host_u32(pulse.tx.transmitter_id, source) != profile.transmitter_id)
            return invalid("processing original transmission/phase identity differs");
          // Rebase the collection time to this block's epoch and compare
          // exactly; subtracting a large block-local offset would round.
          const double expected_s =
              seconds(profile.collection_epoch, pulse.header.epoch, profile.pulse_times_s[row]);
          const double tx_time_s = host_double(pulse.tx.TxTime, source);
          const double rx_time_s = host_double(pulse.windows.RcvTime, i);
          if (!std::isfinite(tx_time_s) || !std::isfinite(rx_time_s) || tx_time_s != expected_s ||
              rx_time_s != expected_s)
            return invalid("processing pulse physical time differs from collection");
          if (host_double(pulse.windows.SC0, i) != profile.axis0 ||
              host_double(pulse.windows.SCSS, i) != profile.axis_step ||
              host_double(pulse.tx.carrier_hz, source) != profile.carrier_hz)
            return invalid("processing per-window source axis/carrier differs");
        }
        return success();
      }

      // Advance the counters after a successful publish. The first signal's
      // quantity and noise metadata become the reference for later blocks.
      void commit(const PulseBlock& pulse, const SignalBlock& signal) noexcept {
        if (first) {
          first_signal = signal.header;
          first = false;
        }
        contributed += pulse.header.window_count;
        last_block = pulse.header.block_index;
      }

      // Fill a raster descriptor for the collection including this block.
      // The caller fills the axes and data roles.
      void header(ComplexRasterBlock& out,
                  const PulseBlock& pulse,
                  const SignalBlock& signal,
                  RasterKind kind,
                  int ny,
                  int nx) const noexcept {
        out = {};
        out.header = pulse.header;
        out.header.contract = kComplexRasterBlockId;
        out.header.presence = 0;
        out.source_signal = signal.header;
        out.collection_id = profile.collection_id;
        out.collection_epoch = profile.collection_epoch;
        out.collection_first_window = profile.first_window;
        out.collection_windows = profile.planned_windows;
        out.contributing_windows = contributed + pulse.header.window_count;
        out.complete = out.contributing_windows == out.collection_windows ? 1 : 0;
        out.n_ch = 1;
        out.n_y = ny;
        out.n_x = nx;
        out.kind = kind;
        out.unit = RasterValueUnit::sqrt_w;
        out.dtype = DType::c64;
        out.frame = frame;
        out.tx_phase_ref_id = profile.tx_phase_ref_id;
        out.rx_phase_ref_id = profile.rx_phase_ref_id;
      }

      // Copy every planned window index, TX ID and time, including rows not
      // yet received in a partial product.
      void source_metadata(ComplexRasterBlock& out) const noexcept {
        auto* windows = static_cast<std::int64_t*>(out.source_window_index.data);
        for (std::int32_t i = 0; i < profile.planned_windows; ++i)
          windows[i] = profile.first_window + i;
        put(out.source_transmission_id,
            profile.transmission_ids.data(),
            static_cast<std::size_t>(profile.planned_windows) * sizeof(std::int64_t));
        put(out.source_time_s,
            profile.pulse_times_s.data(),
            static_cast<std::size_t>(profile.planned_windows) * sizeof(double));
      }

      // Finishing before every planned window arrived is an error.
      Status finish() const noexcept {
        return contributed == profile.planned_windows
                   ? success()
                   : invalid("processing collection is incomplete at finish");
      }
    };
  }  // namespace processing

  // Plugin-private SAR reference hooks; the installed header exposes only the
  // completed host profile.

  // Bind one image's Pipeline models, the description of its input signal
  // (which carries the synthesized FD normalization) and the image params
  // without evaluating the waveform. params is borrowed until seal succeeds.
  Status bind_sar_reference(IModel&,
                            const ITimeline&,
                            const IWaveform&,
                            const SignalDescription&,
                            const Params&) noexcept;

  // After all providers prepare: admit the setup work, fill the reference
  // tensors, wait for readback and publish the normalization. Setup only.
  Status seal_sar_reference(IModel&, const RunContext&) noexcept;

  // Configured TD counts only; coefficient views stay empty.
  Status configured_sar_td_transform(const IModel&, SarTdTransformProfile&) noexcept;

  // Forget the previous block's views at each new attempt or fault.
  void invalidate_sar_td_snapshot(IModel&) noexcept;

  // Publish the views once the copy and image work are enqueued. This does not
  // make the host data ready; the caller waits on the image event.
  Status publish_sar_td_snapshot(IModel&, const BlockHeader&, const SarTdSnapshot&) noexcept;

  // Borrow the snapshot for exactly this block; a foreign, stale or faulted
  // snapshot fails and leaves out unchanged.
  Status sar_td_snapshot(const IModel&, const BlockHeader&, SarTdSnapshot&) noexcept;

  // Record use on the stream and return the prepared CUDA c64[N] weights. No
  // allocation or host synchronization.
  Status use_sar_reference(const IModel&, cudaStream_t, TensorView&) noexcept;

  // Reject a block whose source law, grid, clocks, IDs, quantity or FD noise
  // support differs from the sealed reference.
  Status validate_sar_reference(const IModel&, const PulseBlock&, const SignalBlock&) noexcept;

  // Require the very timeline the reference was bound to and a signal
  // description with the same domain, FD normalization and noise.
  Status match_sar_reference(const IModel&, const ITimeline&, const SignalDescription&) noexcept;

  Status register_sar_reference_model(Registry&) noexcept;

  // Register the matched SAR image stage.
  Status register_sar_processing_stage(Registry&) noexcept;
}  // namespace curf::scene::detail
