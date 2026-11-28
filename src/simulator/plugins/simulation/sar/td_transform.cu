// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/** @file
 * @brief Left zero-order-hold transform of finite native TD IQ for SAR imaging.
 *
 * R(nu) = dt*sinc(pi*nu*dt)*exp(-i*pi*nu*dt)*exp(-i*2pi*nu*t0)*FFT(y).
 * The map divides by Tref, moves the delay to the SRP and replaces Phi(fc) by
 * Phi(fRF); the shared SAR kernel then removes Phi(fRF) once.
 */
#include <curf_internal/cufft_status.hpp>
#include <curf_internal/prepared_fft.hpp>
#include <curf_internal/spectrum_pack.cuh>

#include "common/models.hpp"
#include "radio/device_math.cuh"
#include "sar/acquisition/td_transform_kernels.cuh"
#include "sar/td_transform.cuh"

namespace curf::scene::detail {

  struct SarTdAdapter::State {
    enum Role { packed, workspace, host_rows, device_rows, host_reference };

    processing::Storage* storage = nullptr;
    curf::detail::PreparedFftPlan fft;
    std::size_t workspace_bytes = 0;
    std::int64_t sample_count = 0, fft_length = 0, batch = 0;
    Status fault = success();

    // The adapter destructor proves completion before deleting this state.
    ~State() { processing::release(storage); }

    // Keep the first failure so a later call cannot hide it.
    Status fail(Status value) noexcept {
      if (is_ok(fault)) fault = value;
      return fault;
    }

    Status active_device() const noexcept {
      if (!storage) return invalid("SAR TD storage has not been prepared");
      int current = -1;
      const Status status = cuda_status(cudaGetDevice(&current));
      if (!is_ok(status)) return status;
      return current == storage->stream.device_id() ? success()
                                                    : invalid("SAR TD active CUDA device differs");
    }

    Status use(cudaStream_t stream) noexcept {
      const Status status = active_device();
      return is_ok(status) ? storage->use(stream) : status;
    }

    Status transform() noexcept {
      void* rows = storage->data(packed);
      const curf::detail::FftPlanResult result = fft.submit(rows, rows, CUFFT_FORWARD);
      return internal::cufft_status(result.code, result.operation);
    }
  };

  // If completion of the FFT or the storage cannot be proved, keep the whole
  // state alive rather than recycle leases that queued work may still use.
  // Destroy the context-bound plan only with its owning device active.
  SarTdAdapter::~SarTdAdapter() noexcept {
    State* value = std::exchange(state_, nullptr);
    if (!value) return;
    if (value->storage && !is_ok(value->storage->synchronize())) return;
    if (value->storage) value->storage->queued = false;
    if (value->fft.created() &&
        (!is_ok(value->active_device()) || value->fft.close().code != CUFFT_SUCCESS))
      return;
    delete value;
  }

  std::size_t SarTdAdapter::workspace_bytes() const noexcept {
    return state_ ? state_->workspace_bytes : 0;
  }

  // The compact FFT consumes a padded time row and transforms it in place.
  Status SarTdAdapter::prepare(const RunContext& run,
                               const Stream& stream,
                               std::int64_t sample_count,
                               std::int64_t fft_length,
                               std::int64_t batch,
                               const WorkLimits* setup_limits,
                               std::int64_t additional_paths,
                               std::int64_t additional_bytes) noexcept {
    if (state_ || sample_count < 1 || fft_length < sample_count || batch < 1 ||
        additional_paths < 0 || additional_bytes < 0)
      return invalid("SAR TD FFT prepare counts differ");
    try {
      state_ = new State;
    } catch (...) {
      return failure(StatusCode::out_of_memory, "SAR TD FFT owner allocation failed");
    }
    State& state = *state_;
    Status status = processing::make_storage(run, state.storage);
    if (!is_ok(status)) return state.fail(status);
    // The storage stream must be the caller's stage stream; no hidden waits.
    if (state.storage->stream.handle() != stream.handle())
      return state.fail(invalid("SAR TD FFT requires its actual prepared stream"));
    state.sample_count = sample_count;
    state.fft_length = fft_length;
    state.batch = batch;

    status = state.active_device();
    if (!is_ok(status)) return state.fail(status);
    const curf::detail::FftPlanResult prepared =
        state.fft.prepare(fft_length, batch, CUFFT_C2C, state.workspace_bytes);
    const std::size_t workspace_bytes = state.workspace_bytes;
    status = internal::cufft_status(prepared.code, prepared.operation);
    if (is_ok(status))
      status = state.storage->allocate(run,
                                       State::packed,
                                       DType::c64,
                                       Device::cuda,
                                       {batch, fft_length});
    if (is_ok(status) && workspace_bytes) {
      if (workspace_bytes > static_cast<std::size_t>(INT64_MAX))
        status = invalid("SAR TD vendor workspace exceeds int64");
      else
        status = state.storage->allocate(run,
                                         State::workspace,
                                         DType::u8,
                                         Device::cuda,
                                         {static_cast<std::int64_t>(workspace_bytes)});
    }
    if (is_ok(status))
      status = state.storage->allocate(run,
                                       State::host_rows,
                                       DType::f64,
                                       Device::host_pinned,
                                       {batch, 2});
    if (is_ok(status))
      status =
          state.storage->allocate(run, State::device_rows, DType::f64, Device::cuda, {batch, 2});
    if (is_ok(status) && batch == 1)
      status = state.storage->allocate(run,
                                       State::host_reference,
                                       DType::c64,
                                       Device::host_pinned,
                                       {sample_count});

    if (is_ok(status) && setup_limits) {
      // Charge the logical bytes of every prepared tensor, including the
      // vendor workspace; pool rounding is accounted separately.
      std::int64_t bytes = additional_bytes;
      for (const Tensor& tensor : state.storage->tensors) {
        if (!tensor.valid()) continue;
        TensorView view{};
        AllocationLease lease;
        status = tensor.dense_view(view, lease);
        TensorLayout layout{};
        if (is_ok(status)) status = dense_layout(view.dtype, {view.shape, view.rank}, layout);
        if (!is_ok(status)) break;
        if (layout.bytes > static_cast<std::size_t>(INT64_MAX - bytes)) {
          status = invalid("SAR TD setup byte sum exceeds int64");
          break;
        }
        bytes += static_cast<std::int64_t>(layout.bytes);
      }

      // Account for reference authoring and the in-place FFT input and output.
      const std::int64_t remaining = INT64_MAX - additional_paths - sample_count;
      if (is_ok(status) && (remaining < 0 || fft_length > remaining / 2))
        status = invalid("SAR TD setup pass count exceeds int64");
      if (is_ok(status))
        status = check_work_limits(*setup_limits,
                                   0,
                                   sample_count + 2 * fft_length + additional_paths,
                                   bytes);
    }

    if (is_ok(status)) {
      const curf::detail::FftPlanResult bound =
          state.fft.bind(stream.handle(), state.storage->data(State::workspace));
      status = internal::cufft_status(bound.code, bound.operation);
    }
    return is_ok(status) ? status : state.fail(status);
  }

  // Sample the waveform at its support origin and derive
  // E_zoh = dt*sum|s_ref|^2 and Tref = sqrt(E_zoh/(K*df)). Then apply the same
  // ZOH transform to get the reference coefficients. Setup only: waits twice.
  Status SarTdAdapter::reference(const IWaveform& waveform,
                                 SarTdTransformProfile& profile,
                                 TensorView device_weights,
                                 TensorView pinned_weights,
                                 const ExecCtx& exec) noexcept {
    if (!state_ || state_->batch != 1 || state_->sample_count != profile.reference_samples ||
        state_->fft_length != profile.fft_length)
      return invalid("SAR TD sampled reference shape differs");
    State& state = *state_;

    if (!is_ok(state.fault)) return state.fault;
    Status status = state.use(exec.stream);
    TensorView samples;
    if (is_ok(status)) status = state.storage->view(State::packed, samples);
    samples.rank = 1;
    samples.shape[0] = state.sample_count;
    for (std::size_t axis = 1; axis < kMaxTensorRank; ++axis) samples.shape[axis] = 0;
    if (is_ok(status))
      status = waveform.samples(0, profile.reference_sample_rate_hz, samples, exec);
    if (is_ok(status) && state.fft_length > state.sample_count)
      status = cuda_status(cudaMemsetAsync(static_cast<c64*>(samples.data) + state.sample_count,
                                           0,
                                           (state.fft_length - state.sample_count) * sizeof(c64),
                                           exec.stream));
    if (is_ok(status))
      status =
          cuda_status(cudaMemcpyAsync(state.storage->data(State::host_reference),
                                      samples.data,
                                      static_cast<std::size_t>(state.sample_count) * sizeof(c64),
                                      cudaMemcpyDeviceToHost,
                                      exec.stream));
    if (is_ok(status)) status = state.storage->synchronize();
    if (!is_ok(status)) return state.fail(status);

    long double energy = 0;
    const c64* sample_words = static_cast<const c64*>(state.storage->data(State::host_reference));
    for (std::int64_t i = 0; i < state.sample_count; ++i) {
      const long double real_part = sample_words[i].real(), imag_part = sample_words[i].imag();
      energy += real_part * real_part + imag_part * imag_part;
    }
    profile.sampled_energy_s = static_cast<double>(energy * profile.sample_interval_s);
    profile.fourier_scale_s = std::sqrt(profile.sampled_energy_s) /
                              std::sqrt(static_cast<double>(profile.frequency_count)) /
                              std::sqrt(profile.frequency_step_hz);
    if (!std::isfinite(profile.sampled_energy_s) || profile.sampled_energy_s <= 0 ||
        !std::isfinite(profile.fourier_scale_s) || profile.fourier_scale_s <= 0)
      return state.fail(invalid("SAR TD sampled energy/normalization is zero or nonfinite"));

    auto* row_params = static_cast<double*>(state.storage->data(State::host_rows));
    row_params[0] = profile.reference_origin_s;
    row_params[1] = 0;
    status = state.use(exec.stream);
    if (is_ok(status))
      status = cuda_status(cudaMemcpyAsync(state.storage->data(State::device_rows),
                                           row_params,
                                           2 * sizeof(double),
                                           cudaMemcpyHostToDevice,
                                           exec.stream));
    if (is_ok(status)) status = state.transform();
    if (!is_ok(status)) return state.fail(status);
    map_zoh<<<blocks(profile.frequency_count), 128, 0, exec.stream>>>(
        static_cast<const c64*>(state.storage->data(State::packed)),
        static_cast<const double*>(state.storage->data(State::device_rows)),
        static_cast<c64*>(device_weights.data),
        profile.fft_length,
        profile.first_bin,
        profile.frequency_count,
        1,
        profile.sample_interval_s,
        profile.fourier_scale_s,
        0,
        0,
        {},
        false);
    status = launch_status();
    if (is_ok(status))
      status = cuda_status(
          cudaMemcpyAsync(pinned_weights.data,
                          device_weights.data,
                          static_cast<std::size_t>(profile.frequency_count) * sizeof(c64),
                          cudaMemcpyDeviceToHost,
                          exec.stream));
    if (is_ok(status)) status = state.storage->synchronize();
    return is_ok(status) ? status : state.fail(status);
  }

  // Each window's row is found from its nominal TX ID, and its start time is
  // t0 = RcvTime - TxTime(nominal) + axis0. Inactive batch rows are packed as
  // zero; only live rows are mapped. No allocation, readback or host wait.
  Status SarTdAdapter::apply(const PulseBlock& pulse,
                             const SignalBlock& signal,
                             const SarTdTransformProfile& profile,
                             std::int64_t collection_offset,
                             PhaseClock clock,
                             TensorView history,
                             const ExecCtx& exec) noexcept {
    if (!state_) return invalid("SAR TD FFT is not prepared");
    State& state = *state_;
    if (!is_ok(state.fault)) return state.fault;
    const std::int32_t live = pulse.header.window_count;
    if (live < 1 || live > state.batch || signal.header.n_samp != state.sample_count ||
        profile.fft_length != state.fft_length)
      return invalid("SAR TD live FFT shape differs");
    Status status = state.use(exec.stream);
    if (!is_ok(status)) return state.fail(status);

    // Row params: first-sample time after transmit, and the two-way
    // TX-to-SRP-to-RX path delay.
    auto* row_params = static_cast<double*>(state.storage->data(State::host_rows));
    for (int i = 0; i < live; ++i) {
      const int nominal = nominal_row(pulse, i);
      if (nominal < 0) return invalid("SAR TD nominal TX source is absent");
      row_params[2 * i] = processing::host_double(pulse.windows.RcvTime, i) -
                          processing::host_double(pulse.tx.TxTime, nominal) + signal.header.axis0;
      const std::array<double, 3> rx_position_m = receive_position(pulse, i);
      const double* srp_m = static_cast<const double*>(profile.processing_srp_scene_m.data) +
                            3 * (collection_offset + i);
      double tx_range_squared = 0, rx_range_squared = 0;
      for (int axis = 0; axis < 3; ++axis) {
        const double tx_offset_m =
            processing::host_double(pulse.tx.TxPos, 3 * nominal + axis) - srp_m[axis];
        const double rx_offset_m = rx_position_m[axis] - srp_m[axis];
        tx_range_squared += tx_offset_m * tx_offset_m;
        rx_range_squared += rx_offset_m * rx_offset_m;
      }
      row_params[2 * i + 1] =
          (std::sqrt(tx_range_squared) + std::sqrt(rx_range_squared)) / kSpeedOfLight;
    }

    const std::int64_t cells = state.fft_length * state.batch;
    curf::detail::pack_spectrum_rows<<<blocks(cells), 128, 0, exec.stream>>>(
        static_cast<c64*>(state.storage->data(State::packed)),
        TdInput{static_cast<const c64*>(signal.data.data), state.sample_count, live},
        state.sample_count,
        state.fft_length,
        cells);
    status = launch_status();
    if (is_ok(status))
      status = cuda_status(cudaMemcpyAsync(state.storage->data(State::device_rows),
                                           row_params,
                                           static_cast<std::size_t>(live) * 2 * sizeof(double),
                                           cudaMemcpyHostToDevice,
                                           exec.stream));
    if (is_ok(status)) status = state.transform();
    if (!is_ok(status)) return state.fail(status);
    map_zoh<<<blocks(static_cast<std::size_t>(live) * profile.frequency_count),
              128,
              0,
              exec.stream>>>(
        static_cast<const c64*>(state.storage->data(State::packed)),
        static_cast<const double*>(state.storage->data(State::device_rows)),
        static_cast<c64*>(history.data) +
            static_cast<std::size_t>(collection_offset) * profile.frequency_count,
        profile.fft_length,
        profile.first_bin,
        profile.frequency_count,
        live,
        profile.sample_interval_s,
        profile.fourier_scale_s,
        processing::host_double(pulse.tx.carrier_hz, nominal_row(pulse, 0)),
        profile.frequency0_hz,
        clock,
        true);
    status = launch_status();
    return is_ok(status) ? status : state.fail(status);
  }

  Status SarTdAdapter::synchronize() noexcept {
    return state_ && state_->storage ? state_->storage->synchronize() : success();
  }

  Status SarTdAdapter::sampled_reference(TensorView& out) const noexcept {
    return state_ && state_->storage && state_->batch == 1
               ? state_->storage->view(State::host_reference, out)
               : invalid("SAR TD reference readback is absent");
  }
}  // namespace curf::scene::detail
