// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The Kochin function on the device (kochin.hpp): exact FP64 node sums, one block per
 * node with a fixed reduction tree, and the (kappa, q) tables built in two passes (row
 * transforms M_j(q), then the depth sum).
 */
#include <algorithm>
#include <cmath>

#include "kelvin/device_math.cuh"
#include "kelvin/kochin.hpp"

namespace curf::wake::kelvin {
  namespace {
    using device::cadd;
    using device::closure_factor;
    using device::cmul;
    using device::sheet_depth_integral;
    using device::sinc;

    constexpr int kNodeThreads = 128;
    constexpr int kThreads = 256;
    // Table spacings: 0.1 rad of phase across the source's half extent, 0.1 of e-folding
    // across the draft, which bound the bilinear error near 1e-3.
    constexpr double kTablePhaseStep = 0.1;
    constexpr double kTableDepthStep = 0.1;

    // The slice's x-transform sum_i exp(-i q x_i) [sinc(u) m_i - i q g(u) mu_i], u = q dx / 2,
    // with x_i = x_first + i dx by recursion from i = 0 (FP64).
    __device__ double2 slice_transform(const double* strength,
                                       const double* moment,
                                       std::int32_t nx,
                                       double x_first,
                                       double dx,
                                       double q) {
      double2 phasor = device::exact_phasor(-q * x_first);
      const double2 step = device::exact_phasor(-q * dx);
      double2 sum_strength = make_double2(0.0, 0.0), sum_moment = make_double2(0.0, 0.0);
      for (std::int32_t i = 0; i < nx; ++i) {
        sum_strength =
            cadd(sum_strength, make_double2(strength[i] * phasor.x, strength[i] * phasor.y));
        sum_moment = cadd(sum_moment, make_double2(moment[i] * phasor.x, moment[i] * phasor.y));
        phasor = cmul(phasor, step);
      }
      const double u = 0.5 * q * dx;
      const double u2 = u * u;
      const double slope_factor =
          fabs(u) < 1e-2
              ? 1.0 - u2 / 10.0 + u2 * u2 / 280.0
              : 3.0 * (device::exact_phasor(u).y - u * device::exact_phasor(u).x) / (u2 * u);
      const double flat = sinc(u);
      // sinc(u) S - i q g(u) M
      return make_double2(flat * sum_strength.x + q * slope_factor * sum_moment.y,
                          flat * sum_strength.y - q * slope_factor * sum_moment.x);
    }

    // (1 / 2 pi) sum over the sheets of Z_s(kappa) exp(-i q (x_s - x_c)) C_s; aft sheets
    // only when `aft`, forward ones otherwise; the closure factor applies when closure_m > 0.
    __device__ double2 sheet_sum(const SourceView& source,
                                 double kappa,
                                 double q,
                                 double x_center,
                                 bool aft,
                                 double closure_m) {
      double2 sum = make_double2(0.0, 0.0);
      for (std::int32_t sheet = 0; sheet < source.sheet_count; ++sheet) {
        if ((source.sheet_aft[sheet] != 0) != aft) continue;
        const double depth = sheet_depth_integral(kappa,
                                                  source.node_depth_m,
                                                  source.node_jump_m,
                                                  source.node_first[sheet],
                                                  source.node_first[sheet + 1]);
        const double2 shift = device::exact_phasor(-q * (source.sheet_x_m[sheet] - x_center));
        double2 term = make_double2(depth * shift.x, depth * shift.y);
        if (aft && closure_m > 0.0) term = cmul(term, closure_factor(q * closure_m));
        sum = cadd(sum, term);
      }
      return make_double2(sum.x * device::kInverseTwoPi, sum.y * device::kInverseTwoPi);
    }

    __global__ void node_kernel(SourceView source,
                                const double* kappa,
                                const double* q,
                                std::int64_t node_count,
                                double speed_mps,
                                double closure_m,
                                double2* out) {
      __shared__ double2 partial[kNodeThreads];
      const std::int64_t node = blockIdx.x;
      if (node >= node_count) return;
      const double k = kappa[node], wavenumber_q = q[node];
      double2 sum = make_double2(0.0, 0.0);
      for (std::int32_t slice = static_cast<std::int32_t>(threadIdx.x); slice < source.slices;
           slice += kNodeThreads) {
        const std::int64_t offset = static_cast<std::int64_t>(slice) * source.nx;
        const double2 transform = slice_transform(source.strength + offset,
                                                  source.moment + offset,
                                                  source.nx,
                                                  source.x_first_m,
                                                  source.dx_m,
                                                  wavenumber_q);
        const double depth = source.slice_weight_m[slice] * exp(k * source.slice_depth_m[slice]);
        sum = cadd(sum, make_double2(depth * transform.x, depth * transform.y));
      }
      partial[threadIdx.x] = sum;
      __syncthreads();
      for (int stride = kNodeThreads / 2; stride > 0; stride /= 2) {
        if (static_cast<int>(threadIdx.x) < stride)
          partial[threadIdx.x] = cadd(partial[threadIdx.x], partial[threadIdx.x + stride]);
        __syncthreads();
      }
      if (threadIdx.x != 0) return;
      double2 total = partial[0];
      total = cadd(total, sheet_sum(source, k, wavenumber_q, 0.0, false, 0.0));
      total = cadd(total, sheet_sum(source, k, wavenumber_q, 0.0, true, closure_m));
      out[node] = make_double2(total.x * speed_mps, total.y * speed_mps);
    }

    // Each slice's x-transform at q_b about x_c, into rows [slices][q_count].
    __global__ void slice_transform_kernel(SourceView source,
                                           std::int32_t q_count,
                                           double q_low,
                                           double q_step,
                                           double x_center,
                                           double2* rows) {
      const std::int64_t index = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
      if (index >= static_cast<std::int64_t>(q_count) * source.slices) return;
      const std::int32_t slice = static_cast<std::int32_t>(index / q_count);
      const std::int32_t column = static_cast<std::int32_t>(index % q_count);
      const std::int64_t offset = static_cast<std::int64_t>(slice) * source.nx;
      rows[index] = slice_transform(source.strength + offset,
                                    source.moment + offset,
                                    source.nx,
                                    source.x_first_m - x_center,
                                    source.dx_m,
                                    q_low + q_step * column);
    }

    __global__ void table_kernel(SourceView source,
                                 const double2* rows,
                                 std::int32_t kappa_count,
                                 std::int32_t q_count,
                                 double kappa_step,
                                 double q_low,
                                 double q_step,
                                 double x_center,
                                 bool has_aft,
                                 float2* forward,
                                 float2* aft) {
      const std::int64_t index = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
      if (index >= static_cast<std::int64_t>(kappa_count) * q_count) return;
      const std::int32_t a = static_cast<std::int32_t>(index / q_count);
      const std::int32_t b = static_cast<std::int32_t>(index % q_count);
      const double kappa = kappa_step * a, q = q_low + q_step * b;
      double2 value = make_double2(0.0, 0.0);
      for (std::int32_t slice = 0; slice < source.slices; ++slice) {
        const double2 transform = rows[static_cast<std::int64_t>(slice) * q_count + b];
        const double depth =
            source.slice_weight_m[slice] * exp(kappa * source.slice_depth_m[slice]);
        value = cadd(value, make_double2(depth * transform.x, depth * transform.y));
      }
      value = cadd(value, sheet_sum(source, kappa, q, x_center, false, 0.0));
      forward[index] = make_float2(static_cast<float>(value.x), static_cast<float>(value.y));
      if (has_aft) {
        const double2 trailing = sheet_sum(source, kappa, q, x_center, true, 0.0);
        aft[index] = make_float2(static_cast<float>(trailing.x), static_cast<float>(trailing.y));
      }
    }

    template <typename T>
    Status upload_vector(const std::vector<T>& host,
                         std::vector<void*>& owned,
                         const T*& out,
                         cudaStream_t stream) noexcept {
      out = nullptr;
      if (host.empty()) return success();
      void* data = nullptr;
      Status status = cuda_status(cudaMalloc(&data, host.size() * sizeof(T)));
      if (!is_ok(status)) return status;
      owned.push_back(data);
      status = cuda_status(cudaMemcpyAsync(data,
                                           host.data(),
                                           host.size() * sizeof(T),
                                           cudaMemcpyHostToDevice,
                                           stream));
      if (is_ok(status)) status = cuda_status(cudaStreamSynchronize(stream));
      out = static_cast<const T*>(data);
      return status;
    }
  }  // namespace

  DeviceSource::~DeviceSource() { release(); }

  void DeviceSource::release() noexcept {
    for (void* buffer : buffers_) cudaFree(buffer);
    buffers_.clear();
    view_ = SourceView{};
  }

  Status DeviceSource::upload(const HullSource& source, cudaStream_t stream) noexcept {
    release();
    try {
      std::vector<double> sheet_x, depth, jump;
      std::vector<std::int32_t> aft, first{0};
      for (const SourceSheet& sheet : source.sheets) {
        sheet_x.push_back(sheet.x_m);
        aft.push_back(sheet.aft_facing ? 1 : 0);
        depth.insert(depth.end(), sheet.depth_m.begin(), sheet.depth_m.end());
        jump.insert(jump.end(), sheet.jump_m.begin(), sheet.jump_m.end());
        first.push_back(static_cast<std::int32_t>(depth.size()));
      }
      SourceView view;
      view.nx = source.nx;
      view.slices = static_cast<std::int32_t>(source.slice_depth_m.size());
      view.x_first_m = source.x_min_m + 0.5 * source.dx_m;
      view.dx_m = source.dx_m;
      view.sheet_count = static_cast<std::int32_t>(source.sheets.size());
      Status status = upload_vector(source.strength, buffers_, view.strength, stream);
      if (is_ok(status)) status = upload_vector(source.moment, buffers_, view.moment, stream);
      if (is_ok(status))
        status = upload_vector(source.slice_depth_m, buffers_, view.slice_depth_m, stream);
      if (is_ok(status))
        status = upload_vector(source.slice_weight_m, buffers_, view.slice_weight_m, stream);
      if (is_ok(status)) status = upload_vector(sheet_x, buffers_, view.sheet_x_m, stream);
      if (is_ok(status)) status = upload_vector(aft, buffers_, view.sheet_aft, stream);
      if (is_ok(status)) status = upload_vector(first, buffers_, view.node_first, stream);
      if (is_ok(status)) status = upload_vector(depth, buffers_, view.node_depth_m, stream);
      if (is_ok(status)) status = upload_vector(jump, buffers_, view.node_jump_m, stream);
      if (!is_ok(status)) {
        release();
        return status;
      }
      view_ = view;
      return success();
    } catch (...) {
      release();
      return failure(StatusCode::out_of_memory, "curf.wake.vessels: Kelvin source upload failed");
    }
  }

  Status DeviceSource::evaluate(const std::vector<double>& kappa_rad_m,
                                const std::vector<double>& q_rad_m,
                                double speed_mps,
                                double closure_m,
                                std::vector<double>& values,
                                cudaStream_t stream) const noexcept {
    try {
      const std::size_t count = kappa_rad_m.size();
      values.assign(2 * count, 0.0);
      if (count == 0) return success();
      std::vector<void*> owned;
      const double* kappa = nullptr;
      const double* q = nullptr;
      double2* out = nullptr;
      Status status = upload_vector(kappa_rad_m, owned, kappa, stream);
      if (is_ok(status)) status = upload_vector(q_rad_m, owned, q, stream);
      if (is_ok(status)) {
        status = cuda_status(cudaMalloc(reinterpret_cast<void**>(&out), count * sizeof(double2)));
        if (is_ok(status)) owned.push_back(out);
      }
      if (is_ok(status)) {
        node_kernel<<<static_cast<unsigned int>(count), kNodeThreads, 0, stream>>>(
            view_,
            kappa,
            q,
            static_cast<std::int64_t>(count),
            speed_mps,
            closure_m,
            out);
        status = launch_status();
      }
      if (is_ok(status))
        status = cuda_status(cudaMemcpyAsync(values.data(),
                                             out,
                                             count * sizeof(double2),
                                             cudaMemcpyDeviceToHost,
                                             stream));
      if (is_ok(status)) status = cuda_status(cudaStreamSynchronize(stream));
      for (void* buffer : owned) cudaFree(buffer);
      return status;
    } catch (...) {
      return failure(StatusCode::out_of_memory, "curf.wake.vessels: Kochin evaluation failed");
    }
  }

  KochinTable::~KochinTable() { release(); }

  void KochinTable::release() noexcept {
    if (forward_ != nullptr) cudaFree(forward_);
    if (aft_ != nullptr) cudaFree(aft_);
    forward_ = nullptr;
    aft_ = nullptr;
    view_ = KochinTableView{};
    bytes_ = 0;
  }

  Status KochinTable::build(const DeviceSource& source,
                            const HullSource& host_source,
                            double k_cap_rad_m,
                            cudaStream_t stream) noexcept {
    release();
    // The phase center and half extent of every source x.
    double x_low = host_source.x_min_m,
           x_high = host_source.x_min_m + host_source.dx_m * host_source.nx;
    bool has_aft = false;
    for (const SourceSheet& sheet : host_source.sheets) {
      x_low = std::min(x_low, sheet.x_m);
      x_high = std::max(x_high, sheet.x_m);
      has_aft = has_aft || sheet.aft_facing;
    }
    const double center = 0.5 * (x_low + x_high);
    const double half_extent = std::max(0.5 * (x_high - x_low), 1e-6);
    const double draft = std::max(host_source.dz_m * host_source.nz, 1e-6);
    const std::int32_t kappa_count =
        std::max(2,
                 static_cast<std::int32_t>(std::ceil(k_cap_rad_m * draft / kTableDepthStep)) + 2);
    const std::int32_t q_count = std::max(
        2,
        static_cast<std::int32_t>(std::ceil(2.0 * k_cap_rad_m * half_extent / kTablePhaseStep)) +
            2);
    const double kappa_step = k_cap_rad_m / (kappa_count - 1);
    const double q_step = 2.0 * k_cap_rad_m / (q_count - 1);
    const double q_low = -k_cap_rad_m;
    const std::size_t cells =
        static_cast<std::size_t>(kappa_count) * static_cast<std::size_t>(q_count);

    double2* rows = nullptr;
    const std::size_t row_cells = static_cast<std::size_t>(q_count) *
                                  std::max<std::size_t>(1, host_source.slice_depth_m.size());
    Status status =
        cuda_status(cudaMalloc(reinterpret_cast<void**>(&rows), row_cells * sizeof(double2)));
    if (is_ok(status))
      status = cuda_status(cudaMalloc(reinterpret_cast<void**>(&forward_), cells * sizeof(float2)));
    if (is_ok(status) && has_aft)
      status = cuda_status(cudaMalloc(reinterpret_cast<void**>(&aft_), cells * sizeof(float2)));
    if (is_ok(status) && !host_source.slice_depth_m.empty()) {
      const std::int64_t threads = static_cast<std::int64_t>(row_cells);
      slice_transform_kernel<<<static_cast<unsigned int>((threads + kThreads - 1) / kThreads),
                               kThreads,
                               0,
                               stream>>>(source.view(), q_count, q_low, q_step, center, rows);
      status = launch_status();
    }
    if (is_ok(status)) {
      const std::int64_t threads = static_cast<std::int64_t>(cells);
      table_kernel<<<static_cast<unsigned int>((threads + kThreads - 1) / kThreads),
                     kThreads,
                     0,
                     stream>>>(source.view(),
                               rows,
                               kappa_count,
                               q_count,
                               kappa_step,
                               q_low,
                               q_step,
                               center,
                               has_aft,
                               forward_,
                               aft_);
      status = launch_status();
    }
    if (is_ok(status)) status = cuda_status(cudaStreamSynchronize(stream));
    if (rows != nullptr) cudaFree(rows);
    if (!is_ok(status)) {
      release();
      return status;
    }
    view_.forward = forward_;
    view_.aft = aft_;
    view_.kappa_count = kappa_count;
    view_.q_count = q_count;
    view_.kappa_step_rad_m = static_cast<float>(kappa_step);
    view_.q_low_rad_m = static_cast<float>(q_low);
    view_.q_step_rad_m = static_cast<float>(q_step);
    view_.phase_center_m = center;
    bytes_ = cells * sizeof(float2) * (has_aft ? 2 : 1);
    return success();
  }

}  // namespace curf::wake::kelvin
