// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief FFT pulse compression into caller storage, and PcRdRetirement.
 *
 * Input is c64 [channel,pulse,fast sample]. The zero-padded RX spectrum is
 * multiplied by the spectrum of the conjugate-reversed, optionally tapered TX
 * reference, inverse transformed, scaled and cropped. The padding and crop give circular FFT
 * filtering, not a full linear convolution or a physical range.
 */
#include <algorithm>

#include "pulse_doppler/correlation.cuh"
#include "pulse_doppler/pc_rd_internal.hpp"
#include "pulse_doppler/pc_rd_taper.hpp"

namespace curf::dsp {
  namespace {
    using namespace pc_rd_detail;

    // A fixed scale applied after the 1/F inverse normalization. It is
    // not derived from the waveform or filter energy.
    constexpr float kCompressionScale = static_cast<float>(0.8739);

    // Host-only shape check. Builds into a temporary so output is unchanged on
    // failure; backend limits are reported as unsupported, bad axes as invalid.
    Status pc_shape(const PcConfig& config, PcShape& output) noexcept {
      if (config.channels < 0 || config.pulses < 0 || config.samples < 0 ||
          config.waveform_length < 0)
        return invalid("PC configured axis is negative");
      Status status = check_taper(config.taper);
      if (!is_ok(status)) return status;

      PcShape value;
      value.config = config;
      std::size_t batch = 0;
      if (!internal::checked_size_product(static_cast<std::size_t>(config.channels),
                                          static_cast<std::size_t>(config.pulses),
                                          batch))
        return invalid("PC configured row product overflows");
      value.fft_batch = static_cast<std::int64_t>(batch);
      if (!batch) return unsupported("PC configured batch is empty");
      status = next_power(std::max(config.waveform_length, config.samples), value.fft_length);
      if (is_ok(status)) status = fft_axes(value.fft_length, value.fft_batch);
      if (!is_ok(status)) return status;

      // Slice [L-1 : samples] normalized over the F-point axis.
      const std::int64_t fft_length = value.fft_length;
      std::int64_t start = config.waveform_length - 1;
      if (start < 0) start += fft_length;
      value.crop_begin = std::clamp(start, std::int64_t{0}, fft_length);
      const std::int64_t stop = std::clamp(config.samples, std::int64_t{0}, fft_length);
      value.crop_count = std::max(std::int64_t{0}, stop - value.crop_begin);

      TensorLayout input;
      status = layout(DType::c64, {config.channels, config.pulses, config.samples}, input);
      if (is_ok(status)) status = layout(DType::c64, {fft_length}, value.filter_time);
      if (is_ok(status)) status = layout(DType::c64, {fft_length}, value.matched_spectrum);
      if (is_ok(status))
        status = layout(DType::c64, {config.channels, config.pulses, fft_length}, value.rx_pad);
      if (is_ok(status))
        status = layout(DType::c64, {config.channels, config.pulses, fft_length}, value.rx_fft);
      if (is_ok(status))
        status =
            layout(DType::c64, {config.channels, config.pulses, fft_length}, value.full_output);
      if (is_ok(status))
        status =
            layout(DType::c64, {config.channels, config.pulses, value.crop_count}, value.result);
      if (!is_ok(status)) return status;
      value.result.strides = value.full_output.strides;
      value.result_byte_offset = static_cast<std::size_t>(value.crop_begin) * sizeof(c64);
      if (!value.result.elements && value.result_byte_offset > value.full_output.bytes)
        value.result_byte_offset = 0;

      output = value;
      return success();
    }

    void pc_owners(StreamOwners& owners, const PcStorage& storage) noexcept {
      owners.add(storage.filter_time);
      owners.add(storage.matched_spectrum);
      owners.add(storage.rx_pad);
      owners.add(storage.rx_fft);
      owners.add(storage.workspace);
    }

    // Check the TX, the provided roles and that no two byte spans overlap,
    // before any wait or filter write. bounds[0, count) are set.
    Status storage_bounds(const PcShape& shape,
                          const PcStorage& storage,
                          const Tensor& tx,
                          std::size_t workspace_bytes,
                          int device,
                          std::array<Span, 6>& bounds,
                          std::size_t& count) noexcept {
      count = 0;
      if (tx.dtype() != DType::c64 || tx.layout().rank != 1 ||
          tx.layout().shape[0] != shape.config.waveform_length)
        return invalid("PC TX dtype, rank or length differs from plan");
      Status status = tensor_span(tx, device, bounds[count++]);
      if (!is_ok(status)) return status;

      const Tensor* roles[] = {&storage.filter_time,
                               &storage.matched_spectrum,
                               &storage.rx_pad,
                               &storage.rx_fft};
      const TensorLayout* layouts[] = {&shape.filter_time,
                                       &shape.matched_spectrum,
                                       &shape.rx_pad,
                                       &shape.rx_fft};
      for (std::size_t i = 0; i < 4; ++i) {
        status = dense_role(*roles[i], DType::c64, *layouts[i], device, bounds[count++]);
        if (!is_ok(status)) return status;
      }
      status = workspace(storage.workspace, workspace_bytes, device, bounds[count++]);
      return is_ok(status) ? disjoint({bounds.data(), count}) : status;
    }

    __global__ void pack_filter(const c64* source,
                                std::int64_t stride,
                                const float* taper,
                                c64* output,
                                std::int64_t length,
                                std::int64_t fft_length) {
      curf::detail::pack_reversed_reference(
          output,
          fft_length,
          length,
          static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x,
          static_cast<std::int64_t>(gridDim.x) * blockDim.x,
          [&](std::int64_t tap) {
            const c64 value = cuda::std::conj(source[tap * stride]);
            return taper ? c64(value.real() * taper[tap], value.imag() * taper[tap]) : value;
          });
    }

    struct FastTimeInput {
      Input3<c64> input;

      __device__ c64 operator()(std::int64_t row, std::int64_t sample) const {
        return input.get(row / input.pulses, row % input.pulses, sample);
      }
    };

    // The intermediate complex division rounds before the compression gain.
    __global__ void normalize(c64* output, std::int64_t count, float fft_length) {
      const std::int64_t step = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
      for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
           i < count;
           i += step) {
        const c64 scaled = output[i] / c64{fft_length, 0};
        output[i] = scaled * c64{kCompressionScale, 0};
      }
    }
  }  // namespace

  // Plans, provided tensors, TX copy, owning stream and the host f32 taper
  // (empty for none); kept together on a fault.
  struct PulseCompression::State : pc_rd_detail::Control {
    PcRequirements requirements;
    PcStorage storage;
    Tensor tx;
    pc_rd_detail::Plan filter, rows;
    std::vector<float> taper;

    // The filter from the current TX content: the conjugate-reversed
    // reference, zero-padded to F, then its FFT. A taper is staged in the
    // matched spectrum (F c64 >= L f32), which the filter FFT then overwrites;
    // with none the filter is built as before. Stream-ordered; no wait.
    Status build_filter() noexcept {
      using namespace pc_rd_detail;
      const PcShape& shape = requirements.shape;
      const std::int64_t fft_length = shape.fft_length;
      const std::int64_t length = shape.config.waveform_length;
      const float* coefficients = nullptr;
      if (!taper.empty()) {
        const Status status = cuda_status(cudaMemcpyAsync(storage.matched_spectrum.data(),
                                                          taper.data(),
                                                          taper.size() * sizeof(float),
                                                          cudaMemcpyHostToDevice,
                                                          stream.handle()));
        if (!is_ok(status)) return status;
        coefficients = static_cast<const float*>(storage.matched_spectrum.data());
      }
      pack_filter<<<blocks(fft_length), kThreadsPerBlock, 0, stream.handle()>>>(
          static_cast<const c64*>(tx.data()),
          tx.layout().strides[0],
          coefficients,
          static_cast<c64*>(storage.filter_time.data()),
          length,
          fft_length);
      Status status = cuda_status(cudaPeekAtLastError());
      if (is_ok(status))
        status = execute_plan(filter,
                              storage.filter_time.data(),
                              storage.matched_spectrum.data(),
                              CUFFT_FORWARD);
      return status;
    }

    // After consumers finish: destroy the plans, then release each tensor,
    // checking pool status around every release. Stop at the first fault.
    Status clean(PcRdRetirement::State& owner) noexcept {
      using namespace pc_rd_detail;
      Status status = enter();
      if (!is_ok(status)) return status;
      FaultLatchGate lock{latch};
      status = owner.scan_pools();
      if (!is_ok(status)) return status;
      status = admit(stream);
      if (!is_ok(status)) return status;

      status = destroy_plan(rows);
      if (!is_ok(status)) return fail(status);
      status = owner.scan_pools();
      if (!is_ok(status)) return status;
      status = destroy_plan(filter);
      if (!is_ok(status)) return fail(status);

      const auto release = [&](Tensor& value) noexcept {
        Status result = owner.scan_pools();
        if (!is_ok(result)) return result;
        value.reset();
        return owner.scan_pools();
      };
      // Release one at a time so a pool fault is seen at the tensor that caused it.
      Tensor* fields[] = {&storage.filter_time,
                          &storage.matched_spectrum,
                          &storage.rx_pad,
                          &storage.rx_fft,
                          &storage.workspace,
                          &tx};
      for (Tensor* field : fields) {
        status = release(*field);
        if (!is_ok(status)) return status;
      }
      stream.reset();
      return owner.scan_pools();
    }
  };

  PcRdRetirement::PcRdRetirement() noexcept = default;

  // CPU-only; drain does all GPU progress and cleanup.
  PcRdRetirement::~PcRdRetirement() noexcept {
    if (!state_) return;
    (void)state_->scan_pools();  // Picks up faults from caller cleanup.
    if (!state_->drained || !is_ok(state_->status())) State::report_retained();
    state_->release();
  }

  Status PcRdRetirement::bind(PulseCompression& model) noexcept {
    using namespace pc_rd_detail;
    if (state_) {
      const Status previous = state_->status();
      return is_ok(previous) ? invalid("PC/RD retirement owner is already bound") : previous;
    }
    if (model.retirement_) {
      const Status previous = model.retirement_->status();
      return is_ok(previous) ? invalid("PC model already has a retirement owner") : previous;
    }
    if (model.state_)
      if (const Status* previous = model.state_->latch.fault()) return *previous;
    if (model.state_ || model.finished_)
      return invalid("PC retirement binding requires a virgin model");

    State* record = new (std::nothrow) State;
    if (!record)
      return failure(StatusCode::out_of_memory, "PC/RD retirement record allocation failed");
    state_ = record;
    model.retirement_ = record;
    return success();
  }

  // The SDK can read the pools' status but cannot verify that they back the
  // model's tensors; that mapping is the caller's responsibility.
  Status PcRdRetirement::bind_pools(std::span<const MemoryPool> pools) noexcept {
    using namespace pc_rd_detail;
    if (!state_) return invalid("PC/RD retirement owner is unbound");
    RetirementGate lock{state_};
    Status status = lock.enter();
    if (!is_ok(status)) return status;
    if (state_->closed || state_->pools_bound || (state_->control && state_->control->prepared))
      return invalid("PC/RD retirement pool binding is already closed");
    if (pools.empty() || pools.size() > state_->pools.size())
      return invalid("PC/RD retirement needs one to ten actual fixed-role pools");

    Status observed = success();
    bool uncertain = false;
    for (const MemoryPool& pool : pools) {
      const Status value = pool.last_status();
      uncertain |= value.code == StatusCode::cuda_error;
      if (is_ok(observed) && !is_ok(value)) observed = value;
    }
    if (!is_ok(observed)) {
      state_->uncertain |= uncertain;
      return uncertain ? state_->fail(observed) : observed;
    }

    for (std::size_t i = 0; i < pools.size(); ++i) state_->pools[i] = pools[i];
    state_->pool_count = pools.size();
    state_->pools_bound = true;
    return success();
  }

  Status PcRdRetirement::last_status() const noexcept {
    return state_ ? state_->status() : success();
  }

  // Mark drained only after cleanup and deletion are checked; a failure keeps
  // the remaining payload.
  Status PcRdRetirement::drain() noexcept {
    using namespace pc_rd_detail;
    if (!state_) return success();
    RetirementGate lock{state_};
    Status status = lock.enter();
    if (!is_ok(status)) return status;
    if (state_->drained) return success();
    if (!state_->payload) {
      state_->closed = state_->drained = true;
      return success();
    }

    if (!state_->closed) {
      status = state_->close_payload(state_->payload);
      if (!is_ok(status)) return status;
      state_->closed = true;
    }
    status = state_->clean_payload(state_->payload, *state_);
    if (!is_ok(status)) return status;

    void* payload = state_->payload;
    state_->payload = nullptr;
    state_->control = nullptr;
    state_->delete_payload(payload);  // The payload is empty and fully checked here.
    state_->drained = true;
    return success();
  }

  PulseCompression::PulseCompression() noexcept = default;

  // Any refusal or fault from finish leaks State rather than destroying
  // resources that may still be in use.
  PulseCompression::~PulseCompression() noexcept {
    const Status status = finish();
    if (retirement_) {
      retirement_->release();
      return;
    }
    if (is_ok(status)) delete state_;
  }

  Status describe_pc(const PcConfig& config, PcShape& output) noexcept {
    return pc_shape(config, output);
  }

  // A capture or device refusal comes before any setup. A vendor failure keeps
  // whatever was created. output is written only after both plans succeed.
  Status PulseCompression::plan(const PcConfig& config,
                                const Stream& stream,
                                PcRequirements& output) noexcept {
    using namespace pc_rd_detail;
    RetirementGate retirement_lock{retirement_};
    const Status binding_status = retirement_lock.enter();
    if (!is_ok(binding_status)) return binding_status;
    if (retirement_ && retirement_->closed) return invalid("PC object is closed");
    if (state_) {
      if (const Status* fault = state_->latch.fault()) return *fault;
    }
    if (finished_) return invalid("PC object is finished");

    PcShape shape;
    Status status = describe_pc(config, shape);
    if (is_ok(status)) status = internal::require_owning_stream(stream, stream.device_id());
    if (!is_ok(status)) return status;
    // Taper weights are host setup: FP64, kept as f32 for upload at prepare.
    TaperRecord taper{};
    std::vector<float> table;
    status = taper_table(config.taper,
                         config.waveform_length,
                         config.taper.family != TaperFamily::none,
                         taper,
                         table);
    if (!is_ok(status)) return status;
    if (!state_) {
      state_ = new (std::nothrow) State;
      if (!state_) return failure(StatusCode::out_of_memory, "PC State allocation failed");
      state_->stream = stream;
      if (retirement_) attach_retirement(retirement_, state_);
    }

    status = state_->enter();
    if (!is_ok(status)) return status;
    FaultLatchGate gate{state_->latch};
    if (state_->planned || state_->filter.fft.created() || state_->rows.fft.created())
      return invalid("PC object is already planned");
    if (state_->stream.handle() != stream.handle()) return invalid("PC retry Stream differs");
    status = state_->admit(stream);
    if (!is_ok(status)) return status;

    state_->requirements.shape = shape;
    status = make_plan(state_->filter, shape.fft_length, 1);
    if (is_ok(status)) status = make_plan(state_->rows, shape.fft_length, shape.fft_batch);
    if (!is_ok(status)) return state_->fail(status);
    state_->requirements.filter_plan = state_->filter.info;
    state_->requirements.row_plan = state_->rows.info;
    state_->requirements.workspace_bytes =
        std::max(state_->filter.info.workspace_bytes, state_->rows.info.workspace_bytes);
    state_->requirements.taper = taper;
    state_->taper = std::move(table);
    state_->planned = true;
    output = state_->requirements;
    return success();
  }

  // The filter is built from the TX content seen here; a later change to TX
  // reaches apply only through rebuild_filter.
  Status PulseCompression::prepare(const Tensor& tx, const PcStorage& storage) noexcept {
    using namespace pc_rd_detail;
    RetirementGate retirement_lock{retirement_};
    const Status binding_status = retirement_lock.enter();
    if (!is_ok(binding_status)) return binding_status;
    if (retirement_ && (retirement_->closed || !retirement_->pools_bound))
      return invalid("PC retirement must bind actual pools before prepare");
    if (!state_) return invalid("PC object is unplanned");
    Status status = state_->enter();
    if (!is_ok(status)) return status;
    FaultLatchGate gate{state_->latch};
    if (finished_ || !state_->planned || state_->prepared)
      return invalid("PC prepare lifecycle differs");

    const PcShape& shape = state_->requirements.shape;
    std::array<Span, 6> bounds{};
    std::size_t count = 0;
    status = storage_bounds(shape,
                            storage,
                            tx,
                            state_->requirements.workspace_bytes,
                            state_->stream.device_id(),
                            bounds,
                            count);
    if (!is_ok(status)) return status;
    StreamOwners owners;
    owners.stream = state_->stream;
    pc_owners(owners, storage);
    owners.add(tx);
    status = state_->admit(state_->stream, &owners);
    if (!is_ok(status)) return status;

    state_->storage = storage;
    state_->tx = tx;
    status = register_and_wait(owners);
    if (is_ok(status)) status = attach_plan(state_->filter, storage.workspace, state_->stream);
    if (is_ok(status)) status = attach_plan(state_->rows, storage.workspace, state_->stream);
    if (!is_ok(status)) return state_->fail(status, std::move(owners));

    try {
      status = state_->build_filter();

      // Warm up the row transforms on zeroed data.
      if (is_ok(status))
        status = cuda_status(
            cudaMemsetAsync(storage.rx_pad.data(), 0, shape.rx_pad.bytes, state_->stream.handle()));
      if (is_ok(status))
        status =
            execute_plan(state_->rows, storage.rx_pad.data(), storage.rx_fft.data(), CUFFT_FORWARD);
      if (is_ok(status))
        status =
            execute_plan(state_->rows, storage.rx_fft.data(), storage.rx_pad.data(), CUFFT_INVERSE);
      if (is_ok(status)) status = state_->stream.synchronize();
    } catch (const std::bad_alloc&) {
      status = failure(StatusCode::out_of_memory, "PC prepare allocation failed");
    } catch (...) {
      status = failure(StatusCode::internal, "PC prepare failed");
    }
    if (!is_ok(status)) return state_->fail(status, std::move(owners));
    state_->prepared = true;
    return success();
  }

  // The same filter build as prepare, from the TX tensor's current content.
  Status PulseCompression::rebuild_filter() noexcept {
    using namespace pc_rd_detail;
    RetirementGate retirement_lock{retirement_};
    const Status binding_status = retirement_lock.enter();
    if (!is_ok(binding_status)) return binding_status;
    if (retirement_ && retirement_->closed) return invalid("PC object is closed");
    if (!state_) return invalid("PC object is unplanned");
    Status status = state_->enter();
    if (!is_ok(status)) return status;
    FaultLatchGate gate{state_->latch};
    if (finished_ || !state_->prepared) return invalid("PC object is not prepared");

    StreamOwners owners;
    owners.stream = state_->stream;
    pc_owners(owners, state_->storage);
    owners.add(state_->tx);
    status = state_->admit(state_->stream, &owners);
    if (!is_ok(status)) return status;
    status = register_and_wait(owners);
    if (is_ok(status)) status = state_->build_filter();
    if (!is_ok(status)) return state_->fail(status, std::move(owners));
    return success();
  }

  // All axes, spans and views are checked before any write, and every owner
  // is registered before work. result_view is set only on success.
  Status PulseCompression::apply(const Tensor& input,
                                 Tensor& full_output,
                                 Tensor& result_view,
                                 const Stream& stream) noexcept {
    using namespace pc_rd_detail;
    RetirementGate retirement_lock{retirement_};
    const Status binding_status = retirement_lock.enter();
    if (!is_ok(binding_status)) return binding_status;
    if (retirement_ && retirement_->closed) return invalid("PC object is closed");
    if (!state_) return invalid("PC object is unplanned");
    Status status = state_->enter();
    if (!is_ok(status)) return status;
    FaultLatchGate gate{state_->latch};
    if (finished_ || !state_->prepared) return invalid("PC object is not prepared");
    status = empty_result(input, full_output, result_view);
    if (!is_ok(status)) return status;

    // Validate input, output and private roles against the plan.
    const PcShape& shape = state_->requirements.shape;
    const TensorLayout& input_layout = input.layout();
    if (input.dtype() != DType::c64 || input_layout.rank != 3 ||
        input_layout.shape[0] != shape.config.channels ||
        input_layout.shape[1] != shape.config.pulses ||
        input_layout.shape[2] != shape.config.samples)
      return invalid("PC input dtype or axes differ");
    const TensorLayout& full_layout = shape.full_output;
    std::array<Span, 8> bounds{};
    status = tensor_span(input, state_->stream.device_id(), bounds[0]);
    if (is_ok(status))
      status =
          output_role(full_output, DType::c64, full_layout, state_->stream.device_id(), bounds[1]);
    if (!is_ok(status)) return status;
    std::array<Span, 6> setup{};
    std::size_t count = 0;
    status = storage_bounds(shape,
                            state_->storage,
                            state_->tx,
                            state_->requirements.workspace_bytes,
                            state_->stream.device_id(),
                            setup,
                            count);
    for (std::size_t i = 0; i < count; ++i) bounds[i + 2] = setup[i];
    if (is_ok(status)) status = disjoint({bounds.data(), count + 2});
    if (is_ok(status)) status = internal::require_owning_stream(stream, state_->stream.device_id());
    if (is_ok(status) && stream.handle() != state_->stream.handle())
      status = invalid("PC apply Stream differs from plan");
    if (!is_ok(status)) return status;

    Tensor prospective;
    status = full_output.view({shape.result.shape.data(), 3},
                              {shape.result.strides.data(), 3},
                              shape.result_byte_offset,
                              prospective);
    if (!is_ok(status)) return status;

    StreamOwners owners;
    owners.stream = stream;
    pc_owners(owners, state_->storage);
    owners.add(state_->tx);
    owners.add(input);
    owners.add(full_output);
    status = state_->admit(stream, &owners);
    if (!is_ok(status)) return status;
    status = register_and_wait(owners);
    if (!is_ok(status)) return state_->fail(status, std::move(owners));

    try {
      if (curf::detail::submit_pulse_correlation(
              FastTimeInput{input3<c64>(input)},
              curf::detail::SharedReferenceRow{},
              static_cast<c64*>(state_->storage.rx_pad.data()),
              static_cast<c64*>(state_->storage.rx_fft.data()),
              static_cast<c64*>(full_output.data()),
              static_cast<const c64*>(state_->storage.matched_spectrum.data()),
              shape.config.samples,
              shape.fft_length,
              full_layout.elements,
              stream.handle(),
              [&](c64* source, c64* destination, int direction) {
                status = execute_plan(state_->rows, source, destination, direction);
                return is_ok(status);
              },
              [&] {
                status = cuda_status(cudaPeekAtLastError());
                return is_ok(status);
              })) {
        normalize<<<blocks(full_layout.elements), kThreadsPerBlock, 0, stream.handle()>>>(
            static_cast<c64*>(full_output.data()),
            static_cast<std::int64_t>(full_layout.elements),
            static_cast<float>(shape.fft_length));
        status = cuda_status(cudaPeekAtLastError());
      }
    } catch (const std::bad_alloc&) {
      status = failure(StatusCode::out_of_memory, "PC apply allocation failed");
    } catch (...) {
      status = failure(StatusCode::internal, "PC apply failed");
    }
    if (!is_ok(status)) return state_->fail(status, std::move(owners));
    result_view = std::move(prospective);
    return success();
  }

  // With a retirement record, only close the producer. Otherwise synchronize,
  // destroy the plans and release the tensors; the first failure stops teardown.
  Status PulseCompression::finish() noexcept {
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
    if (is_ok(status)) status = destroy_plan(state_->rows);
    if (is_ok(status)) status = destroy_plan(state_->filter);
    if (!is_ok(status)) return state_->fail(status);
    state_->storage = PcStorage{};
    state_->tx.reset();
    state_->stream.reset();
    finished_ = true;
    return success();
  }
}  // namespace curf::dsp
