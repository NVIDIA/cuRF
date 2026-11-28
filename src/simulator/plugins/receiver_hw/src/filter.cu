// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Receiver filter: parameters, description, prepared cuFFT plan and the segment kernels.
 */
#include <algorithm>
#include <cmath>
#include <complex>
#include <curf_internal/cufft_status.hpp>
#include <new>
#include <vector>

#include "src/filter.hpp"
#include "src/filter_kernels.cuh"

namespace curf::receiver_hw {
  namespace {
    // Transforms per cuFFT call: about 2^18 complex samples (2 MiB).
    constexpr std::size_t kSamplesPerBatch = std::size_t{1} << 18;
    // Largest segment scratch of one chunk of rows.
    constexpr std::size_t kMaximumScratch_bytes = std::size_t{256} << 20;

  }  // namespace

  Filter::Filter(const Params& params) {
    const Params* family = find(params, "family");
    if (!family || equal(text(*family), "butterworth"))
      spec_.family = FilterFamily::butterworth;
    else if (equal(text(*family), "chebyshev1"))
      spec_.family = FilterFamily::chebyshev1;
    else if (equal(text(*family), "bessel"))
      spec_.family = FilterFamily::bessel;
    else
      throw ParamError{"filter: unknown family (butterworth, chebyshev1 or bessel)"};
    const std::int64_t order = integer(params, "order", 5);
    require(order >= 1 && order <= 10, "filter: order must be 1 to 10");
    spec_.order = static_cast<int>(order);
    if (const Params* cutoff = find(params, "cutoff_hz")) {
      spec_.cutoff_hz = number(*cutoff);
      require(std::isfinite(spec_.cutoff_hz) && spec_.cutoff_hz > 0,
              "filter: cutoff_hz must be positive");
      cutoff_given_ = true;
    }
    const Params* ripple = find(params, "ripple_db");
    require(!ripple || spec_.family == FilterFamily::chebyshev1,
            "filter: ripple_db applies to the chebyshev1 family only");
    if (spec_.family == FilterFamily::chebyshev1) {
      spec_.ripple_db = ripple ? number(*ripple) : 0.5;
      require(std::isfinite(spec_.ripple_db) && spec_.ripple_db > 0,
              "filter: ripple_db must be positive");
    }
    spec_.compensate_delay = boolean(params, "compensate_delay", true);
  }

  Filter::~Filter() {
    // Keep the workspace lease if its context-bound plan could not be closed.
    if (!is_ok(release_storage())) (void)fft_workspace_.release();
  }

  Status Filter::release_storage() noexcept {
    ready_ = false;
    if (device_ < 0) return success();
    int current = -1;
    const Status active = cuda_status(cudaGetDevice(&current));
    if (!is_ok(active)) return active;
    if (current != device_) return invalid("filter cleanup CUDA device differs");

    // The executor retires submitted work before destroying a prepared effect.
    // During a failed prepare, table uploads have already completed.
    Status status = success();
    for (Transform& transform : transforms_) {
      const curf::detail::FftPlanResult closed = transform.plan.close();
      if (is_ok(status)) status = internal::cufft_status(closed.code, closed.operation);
      if (transform.table) {
        const Status freed = cuda_status(cudaFree(transform.table));
        if (is_ok(freed)) transform.table = nullptr;
        if (is_ok(status)) status = freed;
      }
    }
    if (segments_) {
      const Status freed = cuda_status(cudaFree(segments_));
      if (is_ok(freed)) {
        segments_ = nullptr;
        segment_bytes_ = 0;
      }
      if (is_ok(status)) status = freed;
    }
    if (is_ok(status)) {
      fft_workspace_.reset();
      device_ = -1;
    }
    return status;
  }

  Status Filter::describe(const SignalDescription& in, SignalDescription& out) const noexcept {
    Status status = check_input(
        in,
        {"filter: stepped FD has no sample axis to filter; filter needs the time domains",
         "filter: the input is already quantized; place the filter before the ADC"});
    if (!is_ok(status)) return status;
    if (!(in.sample_rate_hz > 0))
      return invalid("filter: needs the signal's sample rate (sample_rate_hz > 0)");
    if (in.noise_power > 0 &&
        !(std::abs(in.noise_bandwidth_hz - in.sample_rate_hz) <= 1e-9 * in.sample_rate_hz))
      return invalid(
          "filter: the filter sets the receiver bandwidth; noise before it must be "
          "white at the sample rate (noise_bandwidth_hz = sample_rate_hz)");
    // A second stream reuses the design made for the first.
    if (described_ && design_.sample_rate_hz != in.sample_rate_hz)
      return invalid("filter: applied to two streams with different sample rates");
    if (!described_) {
      FilterSpec spec = spec_;
      if (!cutoff_given_) spec.cutoff_hz = 0.45 * in.sample_rate_hz;
      FilterDesign design;
      status = design_filter(spec, in.sample_rate_hz, design);
      if (!is_ok(status)) return status;
      design_ = std::move(design);
      described_ = true;
    }
    SignalDescription result = in;
    result.noise_power = in.noise_power * design_.power_gain;
    result.noise_bandwidth_hz = in.sample_rate_hz * design_.power_gain;
    if (!std::isfinite(result.noise_power)) return invalid("filter: output noise power overflows");
    out = result;
    return success();
  }

  Status Filter::warm(cudaStream_t stream) noexcept {
    fill_kernel<<<1, 256, 0, stream>>>(nullptr, nullptr, {}, 0);
    multiply_kernel<<<1, 256, 0, stream>>>(nullptr, nullptr, 1, 0);
    gather_kernel<<<1, 256, 0, stream>>>(nullptr, nullptr, {});
    return launch_status();
  }

  // The plans and tables depend only on the design, so they are made once
  // here. A filter that was never described (bound to no stream) makes none;
  // apply refuses it.
  Status Filter::prepare_storage(const RunContext& run, cudaStream_t stream) noexcept {
    if (!described_) return success();
    int current = -1;
    Status status = cuda_status(cudaGetDevice(&current));
    if (!is_ok(status)) return status;
    if (current != run.device) return invalid("filter setup CUDA device differs");
    status = release_storage();
    if (!is_ok(status)) return status;
    device_ = current;
    std::size_t workspace_bytes = 0;
    const std::size_t lengths[2] = {design_.fft_length / 2, design_.fft_length};
    try {
      for (std::size_t i = 0; i < 2 && is_ok(status); ++i) {
        Transform& transform = transforms_[i];
        transform.length = lengths[i];
        transform.segment = lengths[i] - design_.grid + 1;
        transform.batch = std::max<std::size_t>(1, kSamplesPerBatch / lengths[i]);
        if (transform.length > static_cast<std::size_t>(INT64_MAX) ||
            transform.batch > static_cast<std::size_t>(INT64_MAX)) {
          status = invalid("filter FFT axes exceed int64");
          break;
        }
        std::size_t work = 0;
        const curf::detail::FftPlanResult result =
            transform.plan.prepare(static_cast<std::int64_t>(transform.length),
                                   static_cast<std::int64_t>(transform.batch),
                                   CUFFT_C2C,
                                   work);
        status = internal::cufft_status(result.code, result.operation);
        workspace_bytes = std::max(workspace_bytes, work);
        if (is_ok(status))
          status = cuda_status(cudaMalloc(&transform.table, transform.length * sizeof(c64)));
        if (is_ok(status)) {
          const std::vector<std::complex<double>> exact =
              convolution_table(design_, transform.length);
          std::vector<c64> table(transform.length);
          for (std::size_t k = 0; k < transform.length; ++k)
            table[k] = {static_cast<float>(exact[k].real()), static_cast<float>(exact[k].imag())};
          status = cuda_status(cudaMemcpyAsync(transform.table,
                                               table.data(),
                                               transform.length * sizeof(c64),
                                               cudaMemcpyHostToDevice,
                                               stream));
          // Keep this setup-only upload on the runtime stream and retire it before rollback.
          if (is_ok(status)) status = cuda_status(cudaStreamSynchronize(stream));
        }
      }
      if (is_ok(status) && workspace_bytes) {
        if (workspace_bytes > static_cast<std::size_t>(INT64_MAX)) {
          status = invalid("filter FFT workspace exceeds int64");
        } else {
          const std::int64_t shape[]{static_cast<std::int64_t>(workspace_bytes)};
          fft_workspace_ = std::make_unique<Tensor>();
          status = prepare_tensor(run, DType::u8, Device::cuda, shape, *fft_workspace_);
        }
      }
    } catch (const std::bad_alloc&) {
      status = failure(StatusCode::out_of_memory, "filter storage allocation failed");
    }
    ready_ = is_ok(status);
    if (!ready_) (void)release_storage();
    return status;
  }

  Status Filter::apply(const PulseBlock& pulse,
                       const SignalBlock& in,
                       SignalBlock& out,
                       const ExecCtx& ctx) const noexcept {
    if (!prepared_ || !described_ || !ready_)
      return invalid("filter is not described and prepared");
    SignalBlock checked{};
    bool alias = false;
    Status status = radio::check_effect_call(pulse,
                                             in,
                                             out,
                                             ctx,
                                             kTimeDomains,
                                             run_id_,
                                             kAnyWindowCount,
                                             checked,
                                             alias);
    if (!is_ok(status)) return status;
    int current = -1;
    status = cuda_status(cudaGetDevice(&current));
    if (!is_ok(status)) return status;
    if (ctx.device != device_ || current != device_)
      return invalid("filter execution CUDA device differs");
    if (1 / in.header.axis_step != design_.sample_rate_hz)
      return invalid("filter: the block's sample rate differs from its description");

    const std::size_t rows =
        static_cast<std::size_t>(in.header.n_ch) * static_cast<std::size_t>(in.header.n_win);
    const std::size_t samples = static_cast<std::size_t>(in.header.n_samp);
    if (!rows || !samples) {
      out = checked;
      return success();
    }
    const Transform& transform = transforms_[samples <= design_.grid - 1 ? 0 : 1];
    const std::size_t length = transform.length, batch = transform.batch;
    const std::size_t per_row = (samples + transform.segment - 1) / transform.segment;

    // Rows per chunk: as many whole rows as fit the scratch cap (256 MiB, or
    // the call's max_bytes work limit when smaller), at least one. Each
    // chunk's segments are staged before any of its rows is written, so a
    // call in place stays correct.
    std::size_t cap = kMaximumScratch_bytes;
    if (ctx.limits && ctx.limits->max_bytes >= 0)
      cap = std::min(cap, static_cast<std::size_t>(ctx.limits->max_bytes));
    const std::size_t slot_bytes = length * sizeof(c64);
    const std::size_t cap_slots = std::max<std::size_t>(cap / slot_bytes / batch, 1) * batch;
    const std::size_t chunk_rows = std::clamp<std::size_t>(cap_slots / per_row, 1, rows);
    const std::size_t chunk_calls = (chunk_rows * per_row + batch - 1) / batch;
    const std::size_t bytes = chunk_calls * batch * slot_bytes;
    if (ctx.limits) {
      status = check_work_limits(*ctx.limits, 0, 0, static_cast<std::int64_t>(bytes));
      if (!is_ok(status)) return status;
    }

    // The scratch size depends on the block's channel, window and sample
    // counts, which no call before apply states, so the buffer grows here,
    // stream-ordered on the caller's stream; earlier calls have completed
    // (gpu_complete reuse). A per-call lease from ctx.alloc is not used: the
    // runtime pool refuses acquisition on a capturing stream, so apply could
    // not be captured into a CUDA graph. Later blocks reuse the buffer.
    if (bytes > segment_bytes_) {
      if (segments_) {
        status = cuda_status(cudaFreeAsync(segments_, ctx.stream));
        segments_ = nullptr;
        segment_bytes_ = 0;
        if (!is_ok(status)) return status;
      }
      status = cuda_status(cudaMallocAsync(&segments_, bytes, ctx.stream));
      if (!is_ok(status)) {
        segments_ = nullptr;
        return status;
      }
      segment_bytes_ = bytes;
    }
    auto* buffer = static_cast<c64*>(segments_);
    const curf::detail::FftPlanResult bound =
        transform.plan.bind(ctx.stream, fft_workspace_ ? fft_workspace_->data() : nullptr);
    status = internal::cufft_status(bound.code, bound.operation);

    const auto* input = static_cast<const c64*>(in.data.data);
    auto* output = static_cast<c64*>(checked.data.data);
    for (std::size_t first = 0; first < rows && is_ok(status); first += chunk_rows) {
      Segments layout{};
      layout.rows = std::min(chunk_rows, rows - first);
      layout.samples = samples;
      layout.segment = transform.segment;
      layout.length = length;
      layout.lead = design_.lead;
      layout.per_row = per_row;
      const std::size_t calls = (layout.rows * per_row + batch - 1) / batch;
      const std::size_t total = calls * batch * length;
      const std::size_t offset = first * samples;
      unsigned blocks = 0;
      status = grid_for(total, blocks);
      if (is_ok(status)) {
        fill_kernel<<<blocks, 256, 0, ctx.stream>>>(input + offset, buffer, layout, total);
        status = launch_status();
      }
      for (std::size_t call = 0; call < calls && is_ok(status); ++call) {
        c64* data = buffer + call * batch * length;
        const curf::detail::FftPlanResult result = transform.plan.submit(data, data, CUFFT_FORWARD);
        status = internal::cufft_status(result.code, result.operation);
      }
      if (is_ok(status)) {
        multiply_kernel<<<blocks, 256, 0, ctx.stream>>>(buffer,
                                                        static_cast<const c64*>(transform.table),
                                                        length,
                                                        total);
        status = launch_status();
      }
      for (std::size_t call = 0; call < calls && is_ok(status); ++call) {
        c64* data = buffer + call * batch * length;
        const curf::detail::FftPlanResult result = transform.plan.submit(data, data, CUFFT_INVERSE);
        status = internal::cufft_status(result.code, result.operation);
      }
      if (is_ok(status)) status = grid_for(layout.rows * samples, blocks);
      if (is_ok(status)) {
        gather_kernel<<<blocks, 256, 0, ctx.stream>>>(buffer, output + offset, layout);
        status = launch_status();
      }
    }
    if (!is_ok(status)) return status;
    out = checked;
    return success();
  }
}  // namespace curf::receiver_hw
