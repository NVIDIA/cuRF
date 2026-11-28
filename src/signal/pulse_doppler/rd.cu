// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Window-weighted pulse-axis Doppler FFTs into caller storage.
 *
 * c64 input [batch,pulse,range] is weighted by an f32 window (Hamming by
 * default) and packed to [batch,range,F], zero padded on the pulse axis and
 * transformed forward without normalization. The spectrum is then fftshifted and
 * transposed into [batch,F,range]; the result is a strided center crop of that
 * backing. Physical axes belong to the stages.
 */
#include <curf/coordinates/math.hpp>
#include <curf_internal/spectrum_output.cuh>
#include <curf_internal/spectrum_pack.cuh>

#include "pulse_doppler/pc_rd_internal.hpp"
#include "pulse_doppler/pc_rd_taper.hpp"

namespace curf::dsp {
  namespace {
    using namespace pc_rd_detail;

    // Host-only shape check: F = next_pow2(pulses) and the crop starts at
    // floor((F - pulses) / 2). output is written only when every bound passes.
    Status rd_shape(const RdConfig& config, RdShape& output) noexcept {
      if (config.batches < 0 || config.pulses < 0 || config.ranges < 0)
        return invalid("RD configured axis is negative");
      if (!config.pulses) return invalid("RD zero configured pulse count has no FFT length");
      Status status = check_taper(config.window);
      if (!is_ok(status)) return status;

      RdShape value;
      value.config = config;
      std::size_t batch = 0;
      if (!internal::checked_size_product(config.batches, config.ranges, batch))
        return invalid("RD configured FFT batch overflows");
      value.fft_batch = static_cast<std::int64_t>(batch);
      status = next_power(config.pulses, value.fft_length);
      if (is_ok(status)) status = fft_axes(value.fft_length, value.fft_batch);
      if (!is_ok(status)) return status;
      value.crop_begin = (value.fft_length - config.pulses) / 2;

      TensorLayout input;
      status = layout(DType::c64, {config.batches, config.pulses, config.ranges}, input);
      if (is_ok(status)) status = layout(DType::f32, {config.pulses}, value.window);
      if (is_ok(status))
        status = layout(DType::c64,
                        {config.batches, config.ranges, value.fft_length},
                        value.windowed_permuted);
      if (is_ok(status))
        status = layout(DType::c64,
                        {config.batches, config.ranges, value.fft_length},
                        value.fft_permuted);
      if (is_ok(status))
        status = layout(DType::c64,
                        {config.batches, value.fft_length, config.ranges},
                        value.full_output);
      if (is_ok(status))
        status = layout(DType::c64, {config.batches, config.pulses, config.ranges}, value.result);
      if (!is_ok(status)) return status;
      value.result.strides = value.full_output.strides;
      std::size_t offset = 0;
      if (!internal::checked_size_product(static_cast<std::size_t>(value.crop_begin),
                                          static_cast<std::size_t>(config.ranges),
                                          offset) ||
          !internal::checked_size_product(offset, sizeof(c64), value.result_byte_offset))
        return invalid("RD result offset overflows");
      if (!value.result.elements && value.result_byte_offset > value.full_output.bytes)
        value.result_byte_offset = 0;

      output = value;
      return success();
    }

    void rd_owners(StreamOwners& owners, const RdStorage& storage) noexcept {
      owners.add(storage.window);
      owners.add(storage.windowed_permuted);
      owners.add(storage.fft_permuted);
      owners.add(storage.workspace);
    }

    // Check the exact dense roles and work capacity, and that no two byte
    // spans overlap.
    Status storage_bounds(const RdShape& shape,
                          const RdStorage& storage,
                          std::size_t workspace_bytes,
                          int device,
                          std::array<Span, 4>& bounds) noexcept {
      Status status = dense_role(storage.window, DType::f32, shape.window, device, bounds[0]);
      if (is_ok(status))
        status = dense_role(storage.windowed_permuted,
                            DType::c64,
                            shape.windowed_permuted,
                            device,
                            bounds[1]);
      if (is_ok(status))
        status =
            dense_role(storage.fft_permuted, DType::c64, shape.fft_permuted, device, bounds[2]);
      if (is_ok(status)) status = workspace(storage.workspace, workspace_bytes, device, bounds[3]);
      return is_ok(status) ? disjoint(bounds) : status;
    }

    struct DopplerInput {
      Input3<c64> input;
      const float* window;
      std::int64_t ranges;

      __device__ c64 operator()(std::int64_t row, std::int64_t pulse) const {
        return input.get(row / ranges, pulse, row % ranges) * c64(window[pulse], 0);
      }
    };
  }  // namespace

  // Storage, stream, cuFFT plan and host f32 window are kept together on a fault.
  struct RangeDoppler::State : pc_rd_detail::Control {
    RdRequirements requirements;
    RdStorage storage;
    pc_rd_detail::Plan doppler;
    std::vector<float> window;

    // After consumers finish: destroy the plan, then release each tensor,
    // stopping at the first pool or runtime fault with the owners intact.
    Status clean(PcRdRetirement::State& owner) noexcept {
      using namespace pc_rd_detail;
      Status status = enter();
      if (!is_ok(status)) return status;
      FaultLatchGate lock{latch};
      status = owner.scan_pools();
      if (!is_ok(status)) return status;
      status = admit(stream);
      if (!is_ok(status)) return status;

      status = destroy_plan(doppler);
      if (!is_ok(status)) return fail(status);
      const auto release = [&](Tensor& value) noexcept {
        Status result = owner.scan_pools();
        if (!is_ok(result)) return result;
        value.reset();
        return owner.scan_pools();
      };
      Tensor* fields[] = {&storage.window,
                          &storage.windowed_permuted,
                          &storage.fft_permuted,
                          &storage.workspace};
      for (Tensor* field : fields) {
        status = release(*field);
        if (!is_ok(status)) return status;
      }
      stream.reset();
      return owner.scan_pools();
    }
  };

  Status PcRdRetirement::bind(RangeDoppler& model) noexcept {
    using namespace pc_rd_detail;
    if (state_) {
      const Status previous = state_->status();
      return is_ok(previous) ? invalid("PC/RD retirement owner is already bound") : previous;
    }
    if (model.retirement_) {
      const Status previous = model.retirement_->status();
      return is_ok(previous) ? invalid("RD model already has a retirement owner") : previous;
    }
    if (model.state_)
      if (const Status* previous = model.state_->latch.fault()) return *previous;
    if (model.state_ || model.finished_)
      return invalid("RD retirement binding requires a virgin model");

    State* record = new (std::nothrow) State;
    if (!record)
      return failure(StatusCode::out_of_memory, "PC/RD retirement record allocation failed");
    state_ = record;
    model.retirement_ = record;
    return success();
  }

  RangeDoppler::RangeDoppler() noexcept = default;

  // Any refusal or fault from finish, including a capture or device refusal,
  // leaks State rather than destroying resources that may still be in use.
  RangeDoppler::~RangeDoppler() noexcept {
    const Status status = finish();
    if (retirement_) {
      retirement_->release();
      return;
    }
    if (is_ok(status)) delete state_;
  }

  Status describe_rd(const RdConfig& config, RdShape& output) noexcept {
    return rd_shape(config, output);
  }

  // Create the pulse plan with auto-allocation disabled on this exact stream.
  // output is written only after complete success.
  Status RangeDoppler::plan(const RdConfig& config,
                            const Stream& stream,
                            RdRequirements& output) noexcept {
    using namespace pc_rd_detail;
    RetirementGate retirement_lock{retirement_};
    const Status binding_status = retirement_lock.enter();
    if (!is_ok(binding_status)) return binding_status;
    if (retirement_ && retirement_->closed) return invalid("RD object is closed");
    if (state_)
      if (const Status* fault = state_->latch.fault()) return *fault;
    if (finished_) return invalid("RD object is finished");

    RdShape shape;
    Status status = describe_rd(config, shape);
    if (is_ok(status)) status = internal::require_owning_stream(stream, stream.device_id());
    if (!is_ok(status)) return status;
    // Window weights are host setup: FP64, kept as f32 for upload at prepare.
    TaperRecord window{};
    std::vector<float> table;
    status = taper_table(config.window, config.pulses, true, window, table);
    if (!is_ok(status)) return status;
    if (!state_) {
      state_ = new (std::nothrow) State;
      if (!state_) return failure(StatusCode::out_of_memory, "RD State allocation failed");
      state_->stream = stream;
      if (retirement_) attach_retirement(retirement_, state_);
    }

    status = state_->enter();
    if (!is_ok(status)) return status;
    FaultLatchGate gate{state_->latch};
    if (state_->planned || state_->doppler.fft.created())
      return invalid("RD object is already planned");
    if (state_->stream.handle() != stream.handle()) return invalid("RD retry Stream differs");
    status = state_->admit(stream);
    if (!is_ok(status)) return status;

    state_->requirements.shape = shape;
    status = make_plan(state_->doppler, shape.fft_length, shape.fft_batch);
    if (!is_ok(status)) return state_->fail(status);
    state_->requirements.doppler_plan = state_->doppler.info;
    state_->requirements.workspace_bytes = state_->doppler.info.workspace_bytes;
    state_->requirements.window = window;
    state_->window = std::move(table);
    state_->planned = true;
    output = state_->requirements;
    return success();
  }

  Status RangeDoppler::prepare(const RdStorage& storage) noexcept {
    using namespace pc_rd_detail;
    RetirementGate retirement_lock{retirement_};
    const Status binding_status = retirement_lock.enter();
    if (!is_ok(binding_status)) return binding_status;
    if (retirement_ && (retirement_->closed || !retirement_->pools_bound))
      return invalid("RD retirement must bind actual pools before prepare");
    if (!state_) return invalid("RD object is unplanned");
    Status status = state_->enter();
    if (!is_ok(status)) return status;
    FaultLatchGate gate{state_->latch};
    if (finished_ || !state_->planned || state_->prepared)
      return invalid("RD prepare lifecycle differs");

    const RdShape& shape = state_->requirements.shape;
    std::array<Span, 4> bounds{};
    status = storage_bounds(shape,
                            storage,
                            state_->requirements.workspace_bytes,
                            state_->stream.device_id(),
                            bounds);
    if (!is_ok(status)) return status;
    StreamOwners owners;
    owners.stream = state_->stream;
    rd_owners(owners, storage);
    status = state_->admit(state_->stream, &owners);
    if (!is_ok(status)) return status;

    state_->storage = storage;
    status = register_and_wait(owners);
    if (is_ok(status)) status = attach_plan(state_->doppler, storage.workspace, state_->stream);
    if (!is_ok(status)) return state_->fail(status, std::move(owners));

    // All window families use the imported host generator during plan().
    // State retains the table until the ordered setup copy completes below.
    status = cuda_status(cudaMemcpyAsync(storage.window.data(),
                                         state_->window.data(),
                                         shape.window.bytes,
                                         cudaMemcpyHostToDevice,
                                         state_->stream.handle()));
    if (is_ok(status) && shape.windowed_permuted.elements)
      status = cuda_status(cudaMemsetAsync(storage.windowed_permuted.data(),
                                           0,
                                           shape.windowed_permuted.bytes,
                                           state_->stream.handle()));
    // An empty batch has no planned transform; the window still needs filling.
    if (is_ok(status) && shape.fft_batch)
      status = execute_plan(state_->doppler,
                            storage.windowed_permuted.data(),
                            storage.fft_permuted.data(),
                            CUFFT_FORWARD);
    if (is_ok(status)) status = state_->stream.synchronize();
    if (!is_ok(status)) return state_->fail(status, std::move(owners));
    state_->prepared = true;
    return success();
  }

  // Shapes, spans, stream and the result view are checked before any work,
  // and every owner is registered before the pack, FFT and permutation.
  // result_view is set only on success.
  Status RangeDoppler::apply(const Tensor& input,
                             Tensor& full_output,
                             Tensor& result_view,
                             const Stream& stream) noexcept {
    using namespace pc_rd_detail;
    RetirementGate retirement_lock{retirement_};
    const Status binding_status = retirement_lock.enter();
    if (!is_ok(binding_status)) return binding_status;
    if (retirement_ && retirement_->closed) return invalid("RD object is closed");
    if (!state_) return invalid("RD object is unplanned");
    Status status = state_->enter();
    if (!is_ok(status)) return status;
    FaultLatchGate gate{state_->latch};
    if (finished_ || !state_->prepared) return invalid("RD object is not prepared");
    status = empty_result(input, full_output, result_view);
    if (!is_ok(status)) return status;

    // Validate input, output and private roles against the plan.
    const RdShape& shape = state_->requirements.shape;
    const RdConfig& config = shape.config;
    const TensorLayout& input_layout = input.layout();
    if (input.dtype() != DType::c64 || input_layout.rank != 3 ||
        input_layout.shape[0] != config.batches || input_layout.shape[1] != config.pulses ||
        input_layout.shape[2] != config.ranges)
      return invalid("RD input dtype or axes differ");
    std::array<Span, 6> bounds{};
    status = tensor_span(input, state_->stream.device_id(), bounds[0]);
    if (is_ok(status))
      status = output_role(full_output,
                           DType::c64,
                           shape.full_output,
                           state_->stream.device_id(),
                           bounds[1]);
    if (!is_ok(status)) return status;
    std::array<Span, 4> setup{};
    status = storage_bounds(shape,
                            state_->storage,
                            state_->requirements.workspace_bytes,
                            state_->stream.device_id(),
                            setup);
    for (std::size_t i = 0; i < 4; ++i) bounds[i + 2] = setup[i];
    if (is_ok(status)) status = disjoint(bounds);
    if (is_ok(status)) status = internal::require_owning_stream(stream, state_->stream.device_id());
    if (is_ok(status) && stream.handle() != state_->stream.handle())
      status = invalid("RD apply Stream differs from plan");
    if (!is_ok(status)) return status;

    // Build the result crop before any work.
    Tensor prospective;
    status = full_output.view({shape.result.shape.data(), 3},
                              {shape.result.strides.data(), 3},
                              shape.result_byte_offset,
                              prospective);
    if (!is_ok(status)) return status;

    StreamOwners owners;
    owners.stream = stream;
    rd_owners(owners, state_->storage);
    owners.add(input);
    owners.add(full_output);
    status = state_->admit(stream, &owners);
    if (!is_ok(status)) return status;
    status = register_and_wait(owners);
    if (!is_ok(status)) return state_->fail(status, std::move(owners));

    const std::size_t element_count = shape.full_output.elements;
    if (element_count) {
      const std::int64_t fft_length = shape.fft_length;
      const DopplerInput reader{input3<c64>(input),
                                static_cast<const float*>(state_->storage.window.data()),
                                config.ranges};
      curf::detail::
          pack_spectrum_rows<<<blocks(element_count), kThreadsPerBlock, 0, stream.handle()>>>(
              static_cast<c64*>(state_->storage.windowed_permuted.data()),
              reader,
              config.pulses,
              fft_length,
              element_count);
      status = cuda_status(cudaPeekAtLastError());
      if (is_ok(status))
        status = execute_plan(state_->doppler,
                              state_->storage.windowed_permuted.data(),
                              state_->storage.fft_permuted.data(),
                              CUFFT_FORWARD);
      if (is_ok(status)) {
        curf::detail::launch_spectrum_output<float, false, true>(
            static_cast<const c64*>(state_->storage.fft_permuted.data()),
            curf::detail::MappedSpectrumOutput<curf::detail::CompactSpectrumOutput>{
                {full_output.data()},
                fft_length,
                config.ranges},
            fft_length,
            element_count,
            true,
            1.0F,
            stream.handle());
        status = cuda_status(cudaPeekAtLastError());
      }
    }
    if (!is_ok(status)) return state_->fail(status, std::move(owners));
    result_view = std::move(prospective);
    return success();
  }

  // With a retirement record, only close the producer. Otherwise synchronize,
  // destroy the plan and release the tensors. A capture or device refusal can
  // be retried before teardown begins.
  Status RangeDoppler::finish() noexcept {
    using namespace pc_rd_detail;
    RetirementGate retirement_lock{retirement_};
    const Status binding_status = retirement_lock.enter();
    if (!is_ok(binding_status)) return binding_status;
    if (retirement_) {
      if (retirement_->closed) return success();
      const Status status = state_ ? state_->close_producer() : success();
      if (is_ok(status)) {
        retirement_->closed = true;
        finished_ = true;
      }
      return status;
    }
    if (!state_) {
      finished_ = true;
      return success();
    }

    Status status = state_->enter();
    if (!is_ok(status)) return status;
    FaultLatchGate gate{state_->latch};
    if (finished_) return success();
    status = state_->admit(state_->stream);
    if (!is_ok(status)) return status;
    status = state_->stream.synchronize();
    if (is_ok(status)) status = destroy_plan(state_->doppler);
    if (!is_ok(status)) return state_->fail(status);
    state_->storage = RdStorage{};
    state_->stream.reset();
    finished_ = true;
    return success();
  }
}  // namespace curf::dsp
