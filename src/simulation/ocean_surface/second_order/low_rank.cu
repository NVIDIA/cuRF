// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The low-rank correction (low_rank.hpp). At create, on the GPU in FP64: the weighted
 * kernel matrices, their top eigenpairs by deterministic subspace iteration (CholeskyQR2, or
 * modified Gram-Schmidt once it fails, and Jacobi Rayleigh-Ritz), the Nystrom table of psi,
 * and the mean offset. Per time: the terms go through the transforms kLowRankTermBatch at a
 * time, one batched C2C per tile, and one thread per label adds them in term order. The time,
 * the label range and the band-limited mean offset stay on the device. Every reduction has a
 * fixed order, so results never depend on the launch configuration.
 */
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <curf/core/constants.hpp>
#include <curf_internal/cufft_status.hpp>
#include <numeric>
#include <vector>

#include "cascade/initial_spectrum.hpp"
#include "evolution/bin_wavenumber.hpp"
#include "sampling/periodic_spline.hpp"
#include "second_order/bound_kernels.hpp"
#include "second_order/low_rank.hpp"
#include "spectrum/constants.hpp"
#include "spectrum/spectrum.hpp"

namespace curf::ocean_surface {
  namespace {

    constexpr int kKNodes = 128;          // log-spaced over the cascade band
    constexpr int kThetaNodes = 64;       // uniform over the circle
    constexpr double kNodeFloor = 1e-12;  // nodes below this share of the largest v are dropped
    constexpr int kMaxRank = 64;
    // Subspace iteration on a block of rank + oversample(rank) columns. It checks the Ritz
    // residuals every kCheckInterval iterations and stops at kTargetResidualRatio, or after
    // kMaxIterations; create fails above kConvergedResidualRatio.
    constexpr int kMinimumOversample = 8;
    constexpr int kMaxBlock = kMaxRank + kMaxRank / 2;
    constexpr int kCheckInterval = 20;
    constexpr int kMaxIterations = 2000;
    constexpr double kTargetResidualRatio = 1e-12;
    constexpr double kConvergedResidualRatio = 1e-10;
    // Cholesky-QR2 output above this max |Q^T Q - I| is redone by Gram-Schmidt; kept
    // eigenvectors above kConvergedOrthogonalityError fail create.
    constexpr double kOrthogonalityTolerance = 1e-12;
    constexpr double kConvergedOrthogonalityError = 1e-10;
    constexpr int kTableK = 512;
    constexpr int kTableTheta = 256;
    constexpr int kTablePoints = kTableK * kTableTheta;
    constexpr int kJacobiSweeps = 40;
    constexpr int kMaxTiles = 4;  // plan_cascade allows 1 to 4 tiles
    constexpr int kThreads = 256;
    constexpr int kGramSchmidtThreads = 1024;
    constexpr int kMultiplyThreads = 128;
    constexpr int kMultiplyRows = 32;
    constexpr int kSquareSumSteps = 64;             // entries per thread of square_sum_kernel
    constexpr int kResidentBlocksPerProcessor = 8;  // of kThreads, for range launches

    // At create the term batch of a tile holds its unfiltered FP64 h0 for the offset.
    static_assert(kLowRankTermBatch * sizeof(cufftComplex) >= sizeof(double2));

    // Device copies of signed_wavenumber_index and is_excluded_bin (cascade, evolution).
    __device__ int signed_index(int position, int n) {
      return position < n / 2 ? position : position - n;
    }

    __device__ bool excluded_bin(int ix, int jy, int n) {
      return (ix == 0 && jy == 0) || ix == n / 2 || jy == n / 2;
    }

    unsigned int blocks_for(std::int64_t count, int threads = kThreads) {
      return static_cast<unsigned int>((count + threads - 1) / threads);
    }

    Status not_converged() noexcept {
      return failure(StatusCode::internal, "low-rank correction: eigen-solver did not converge");
    }

    using internal::cufft_status;

    // Delta+ = B+ - g C+ (kind 0) or Delta- = B- + g C+ (kind 1), C+ the choppy kernel and
    // g = c + (1 - c) w(k_m, k_n), the scale-separated choppiness (w: scale_separation_weight).
    // Every use of Delta (the matrices, the psi table and expansion_at) comes through here.
    __device__ double delta_kernel(int kind, const WaveVector& m, const WaveVector& n, double c) {
      double choppy = 0.0;
      double scale = c;
      if (m.magnitude_rad_m > 0.0 && n.magnitude_rad_m > 0.0) {
        choppy = 0.25 * (m.x_rad_m * n.x_rad_m + m.y_rad_m * n.y_rad_m) *
                 (1.0 / m.magnitude_rad_m + 1.0 / n.magnitude_rad_m);
        // At c = 1, (1 - c) w is exactly 0, so scale is exactly 1 = c.
        scale = c + (1.0 - c) * scale_separation_weight(m.magnitude_rad_m, n.magnitude_rad_m);
      }
      if (kind == 0) return sum_kernel_of(m, n) - scale * choppy;
      return difference_kernel_of(m, n) + scale * choppy;
    }

    __global__ void matrix_kernel(int kind,
                                  const double* kx,
                                  const double* ky,
                                  const double* root_v,
                                  int n,
                                  double choppiness,
                                  double* matrix) {
      const std::int64_t index = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
      if (index >= static_cast<std::int64_t>(n) * n) return;
      const int row = static_cast<int>(index / n);
      const int column = static_cast<int>(index % n);
      const WaveVector m = make_wave_vector(kx[row], ky[row]);
      const WaveVector w = make_wave_vector(kx[column], ky[column]);
      matrix[index] = root_v[row] * root_v[column] * delta_kernel(kind, m, w, choppiness);
    }

    // Extra block columns beyond the rank: the block holds rank + oversample(rank) columns.
    int oversample(int rank) { return std::max(kMinimumOversample, rank / 2); }

    // Y = M X for a symmetric n x n M and n x b X (b <= Width), row-major. One thread per
    // row of Y, reading M by columns (coalesced, M symmetric) and X through shared rows.
    // Columns past b are zero and never stored, so Width does not change a stored value.
    template <int Width>
    __global__ void multiply_kernel(const double* matrix,
                                    const double* x,
                                    int n,
                                    int b,
                                    double* y) {
      __shared__ double rows[kMultiplyRows][Width];
      const int row = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
      double sums[Width];
#pragma unroll
      for (int column = 0; column < Width; ++column) sums[column] = 0.0;
      for (int first = 0; first < n; first += kMultiplyRows) {
        for (int entry = threadIdx.x; entry < kMultiplyRows * Width; entry += blockDim.x) {
          const int r = entry / Width;
          const int column = entry % Width;
          rows[r][column] = (first + r < n && column < b)
                                ? x[static_cast<std::int64_t>(first + r) * b + column]
                                : 0.0;
        }
        __syncthreads();
        if (row < n) {
          for (int r = 0; r < kMultiplyRows && first + r < n; ++r) {
            const double value = matrix[static_cast<std::int64_t>(first + r) * n + row];
#pragma unroll
            for (int column = 0; column < Width; ++column) sums[column] += value * rows[r][column];
          }
        }
        __syncthreads();
      }
      if (row >= n) return;
      for (int column = 0; column < b; ++column)
        y[static_cast<std::int64_t>(row) * b + column] = sums[column];
    }

    // multiply_kernel at the narrowest width that holds b columns (b <= kMaxBlock), so a
    // small rank pays for its own columns only.
    void multiply(const double* matrix,
                  const double* columns,
                  int node_count,
                  int column_count,
                  double* product,
                  cudaStream_t stream) {
      const unsigned int blocks = blocks_for(node_count, kMultiplyThreads);
      if (column_count <= 16)
        multiply_kernel<16><<<blocks, kMultiplyThreads, 0, stream>>>(matrix,
                                                                     columns,
                                                                     node_count,
                                                                     column_count,
                                                                     product);
      else if (column_count <= 32)
        multiply_kernel<32><<<blocks, kMultiplyThreads, 0, stream>>>(matrix,
                                                                     columns,
                                                                     node_count,
                                                                     column_count,
                                                                     product);
      else if (column_count <= 64)
        multiply_kernel<64><<<blocks, kMultiplyThreads, 0, stream>>>(matrix,
                                                                     columns,
                                                                     node_count,
                                                                     column_count,
                                                                     product);
      else
        multiply_kernel<kMaxBlock><<<blocks, kMultiplyThreads, 0, stream>>>(matrix,
                                                                            columns,
                                                                            node_count,
                                                                            column_count,
                                                                            product);
    }

    // G = A^T B for n x a and n x b row-major A, B: one block per entry, a fixed-order sum.
    __global__ void cross_kernel(const double* left,
                                 int left_columns,
                                 const double* right,
                                 int right_columns,
                                 int n,
                                 double* product) {
      __shared__ double partial[kThreads];
      const int i = static_cast<int>(blockIdx.x);
      const int j = static_cast<int>(blockIdx.y);
      double sum = 0.0;
      for (int row = threadIdx.x; row < n; row += blockDim.x)
        sum += left[static_cast<std::int64_t>(row) * left_columns + i] *
               right[static_cast<std::int64_t>(row) * right_columns + j];
      partial[threadIdx.x] = sum;
      __syncthreads();
      for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (static_cast<int>(threadIdx.x) < stride)
          partial[threadIdx.x] += partial[threadIdx.x + stride];
        __syncthreads();
      }
      if (threadIdx.x == 0) product[i * right_columns + j] = partial[0];
    }

    // In place: the lower Cholesky factor L of the b x b Gram matrix (one thread). A pivot
    // that is not positive (a numerically rank-deficient block) sets *failed. Once *failed is
    // set, this kernel, solve_kernel and orthogonality_kernel do nothing until it is cleared.
    __global__ void cholesky_kernel(double* gram, int b, int* failed) {
      if (threadIdx.x != 0 || blockIdx.x != 0 || *failed != 0) return;
      for (int j = 0; j < b; ++j) {
        double diagonal = gram[j * b + j];
        for (int k = 0; k < j; ++k) diagonal -= gram[j * b + k] * gram[j * b + k];
        if (!(diagonal > 0.0)) {
          *failed = 1;
          return;
        }
        diagonal = ::sqrt(diagonal);
        gram[j * b + j] = diagonal;
        for (int i = j + 1; i < b; ++i) {
          double value = gram[i * b + j];
          for (int k = 0; k < j; ++k) value -= gram[i * b + k] * gram[j * b + k];
          gram[i * b + j] = value / diagonal;
        }
      }
    }

    // Each row y of Y becomes L^-1 y (forward substitution), so Y L^-T has orthonormal columns.
    __global__ void solve_kernel(double* y, const double* lower, int n, int b, const int* failed) {
      const int row = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
      if (row >= n || *failed != 0) return;
      double* values = y + static_cast<std::int64_t>(row) * b;
      for (int i = 0; i < b; ++i) {
        double value = values[i];
        for (int k = 0; k < i; ++k) value -= lower[i * b + k] * values[k];
        values[i] = value / lower[i * b + i];
      }
    }

    // Sets *failed when max |G - I| of the b x b Gram matrix G = Q^T Q exceeds tolerance or
    // is not finite (one thread).
    __global__ void orthogonality_kernel(const double* gram, int b, double tolerance, int* failed) {
      if (threadIdx.x != 0 || blockIdx.x != 0 || *failed != 0) return;
      for (int i = 0; i < b; ++i)
        for (int j = 0; j < b; ++j) {
          const double error = ::fabs(gram[i * b + j] - (i == j ? 1.0 : 0.0));
          if (!(error <= tolerance)) {
            *failed = 1;
            return;
          }
        }
    }

    // Column i . column j of the n x b row-major Y over one block, in a fixed order. Each
    // thread reads only its own rows, which it alone updates in modified_gram_schmidt_kernel.
    __device__ double block_column_dot(const double* y,
                                       int n,
                                       int b,
                                       int i,
                                       int j,
                                       double* partial) {
      double sum = 0.0;
      for (int row = threadIdx.x; row < n; row += blockDim.x)
        sum +=
            y[static_cast<std::int64_t>(row) * b + i] * y[static_cast<std::int64_t>(row) * b + j];
      partial[threadIdx.x] = sum;
      __syncthreads();
      for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (static_cast<int>(threadIdx.x) < stride)
          partial[threadIdx.x] += partial[threadIdx.x + stride];
        __syncthreads();
      }
      const double value = partial[0];
      __syncthreads();
      return value;
    }

    // Orthonormalizes the columns of Y in place by modified Gram-Schmidt, each column
    // projected twice (one block). A column that vanishes stays zero; the checks then fail.
    __global__ void modified_gram_schmidt_kernel(double* y, int n, int b) {
      __shared__ double partial[kGramSchmidtThreads];
      for (int j = 0; j < b; ++j) {
        for (int pass = 0; pass < 2; ++pass) {
          for (int i = 0; i < j; ++i) {
            const double projection = block_column_dot(y, n, b, i, j, partial);
            for (int row = threadIdx.x; row < n; row += blockDim.x)
              y[static_cast<std::int64_t>(row) * b + j] -=
                  projection * y[static_cast<std::int64_t>(row) * b + i];
          }
        }
        const double norm = ::sqrt(block_column_dot(y, n, b, j, j, partial));
        if (norm > 0.0) {
          for (int row = threadIdx.x; row < n; row += blockDim.x)
            y[static_cast<std::int64_t>(row) * b + j] /= norm;
        }
      }
    }

    // Cyclic Jacobi on a b x b matrix made symmetric first (one thread): eigenvalues on the
    // diagonal of matrix, eigenvectors in the columns of vectors.
    __global__ void jacobi_kernel(double* matrix, double* vectors, int b) {
      if (threadIdx.x != 0 || blockIdx.x != 0) return;
      for (int i = 0; i < b; ++i) {
        for (int j = i + 1; j < b; ++j) {
          const double mean = 0.5 * (matrix[i * b + j] + matrix[j * b + i]);
          matrix[i * b + j] = mean;
          matrix[j * b + i] = mean;
        }
      }
      for (int i = 0; i < b; ++i)
        for (int j = 0; j < b; ++j) vectors[i * b + j] = i == j ? 1.0 : 0.0;
      for (int sweep = 0; sweep < kJacobiSweeps; ++sweep) {
        double off = 0.0;
        double total = 0.0;
        for (int i = 0; i < b; ++i)
          for (int j = 0; j < b; ++j) {
            const double value = matrix[i * b + j] * matrix[i * b + j];
            total += value;
            if (i != j) off += value;
          }
        if (off <= 1e-30 * total) break;
        for (int p = 0; p < b - 1; ++p) {
          for (int q = p + 1; q < b; ++q) {
            const double apq = matrix[p * b + q];
            if (apq == 0.0) continue;
            const double app = matrix[p * b + p];
            const double aqq = matrix[q * b + q];
            const double theta = 0.5 * (aqq - app) / apq;
            const double t =
                (theta >= 0.0 ? 1.0 : -1.0) / (::fabs(theta) + ::sqrt(theta * theta + 1.0));
            const double c = 1.0 / ::sqrt(t * t + 1.0);
            const double s = t * c;
            for (int k = 0; k < b; ++k) {
              const double akp = matrix[k * b + p];
              const double akq = matrix[k * b + q];
              matrix[k * b + p] = c * akp - s * akq;
              matrix[k * b + q] = s * akp + c * akq;
            }
            for (int k = 0; k < b; ++k) {
              const double apk = matrix[p * b + k];
              const double aqk = matrix[q * b + k];
              matrix[p * b + k] = c * apk - s * aqk;
              matrix[q * b + k] = s * apk + c * aqk;
            }
            for (int k = 0; k < b; ++k) {
              const double vkp = vectors[k * b + p];
              const double vkq = vectors[k * b + q];
              vectors[k * b + p] = c * vkp - s * vkq;
              vectors[k * b + q] = s * vkp + c * vkq;
            }
          }
        }
      }
    }

    // out (n x columns) = Q (n x b) times selection (b x columns).
    __global__ void rotate_kernel(const double* q,
                                  const double* selection,
                                  int n,
                                  int b,
                                  int columns,
                                  double* out) {
      const int row = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
      if (row >= n) return;
      for (int column = 0; column < columns; ++column) {
        double sum = 0.0;
        for (int k = 0; k < b; ++k)
          sum += q[static_cast<std::int64_t>(row) * b + k] * selection[k * columns + column];
        out[static_cast<std::int64_t>(row) * columns + column] = sum;
      }
    }

    __global__ void seed_kernel(double* q, int n, int b) {
      const std::int64_t index = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
      if (index >= static_cast<std::int64_t>(n) * b) return;
      // A fixed hash of the index, uniform in [-1, 1).
      std::uint64_t h =
          static_cast<std::uint64_t>(index) * 0x9E3779B97F4A7C15ull + 0x632BE59BD9B4E019ull;
      h ^= h >> 31;
      h *= 0xBF58476D1CE4E5B9ull;
      h ^= h >> 29;
      q[index] = static_cast<double>(h >> 11) * 0x1.0p-52 - 1.0;
    }

    // psi_r at points: sum_n Delta(k_p, k_n) sqrt(v_n) u_nr / lambda_r, out [r][point].
    __global__ void nystrom_kernel(int kind,
                                   const double* point_kx,
                                   const double* point_ky,
                                   int point_count,
                                   const double* kx,
                                   const double* ky,
                                   const double* root_v,
                                   const double* u,
                                   const double* eigenvalues,
                                   int n,
                                   int rank,
                                   double choppiness,
                                   double* out) {
      const int point = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
      if (point >= point_count) return;
      double sums[kMaxRank];
#pragma unroll
      for (int r = 0; r < kMaxRank; ++r) sums[r] = 0.0;
      const WaveVector p = make_wave_vector(point_kx[point], point_ky[point]);
      for (int node = 0; node < n; ++node) {
        const double d =
            delta_kernel(kind, p, make_wave_vector(kx[node], ky[node]), choppiness) * root_v[node];
        for (int r = 0; r < rank; ++r) sums[r] += d * u[static_cast<std::int64_t>(node) * rank + r];
      }
      for (int r = 0; r < rank; ++r)
        out[static_cast<std::int64_t>(r) * point_count + point] = sums[r] / eigenvalues[r];
    }

    // A wavevector's place in the psi table: bilinear in (log k, theta), theta periodic.
    struct TablePoint {
      std::int64_t row0;  // offset of the lower k row
      int s0;
      int s1;
      double fk;
      double fs;
    };

    __device__ TablePoint table_point(double log_k_low,
                                      double log_k_high,
                                      double k_rad_m,
                                      double theta_rad) {
      double tk = (::log(k_rad_m) - log_k_low) / (log_k_high - log_k_low) * (kTableK - 1);
      tk = ::fmin(::fmax(tk, 0.0), static_cast<double>(kTableK - 1));
      int k0 = static_cast<int>(::floor(tk));
      if (k0 > kTableK - 2) k0 = kTableK - 2;
      TablePoint point{};
      point.fk = tk - k0;
      const double ts = (theta_rad + kPi) / (2.0 * kPi) * kTableTheta;
      const double s_floor = ::floor(ts);
      point.fs = ts - s_floor;
      int s0 = static_cast<int>(s_floor) % kTableTheta;
      if (s0 < 0) s0 += kTableTheta;
      point.s0 = s0;
      point.s1 = (s0 + 1) % kTableTheta;
      point.row0 = static_cast<std::int64_t>(k0) * kTableTheta;
      return point;
    }

    // One term's psi (a kTableK x kTableTheta table) at a table point.
    __device__ double table_read(const float* values, const TablePoint& point) {
      const float* row0 = values + point.row0;
      const float* row1 = row0 + kTableTheta;
      return (1.0 - point.fk) * ((1.0 - point.fs) * row0[point.s0] + point.fs * row0[point.s1]) +
             point.fk * ((1.0 - point.fs) * row1[point.s0] + point.fs * row1[point.s1]);
    }

    // The consecutive terms first .. first + count - 1 of the table.
    struct TermTables {
      const float* first;
      int count;
      double log_k_low;
      double log_k_high;
    };

    // The spectra 2 psi_r(k) h+(k, t) of one tile for a batch of terms, term s of the batch
    // at out + s N*N.
    // The bins with |k| >= k_max are zero, as in the band-limited first order.
    __global__ void term_spectrum_kernel(const float2* h0,
                                         int n,
                                         double step_rad_m,
                                         double current_x_mps,
                                         double current_y_mps,
                                         EvaluationTime time,
                                         double k_max_rad_m,
                                         TermTables tables,
                                         cufftComplex* out) {
      const std::int64_t points = static_cast<std::int64_t>(n) * n;
      const std::int64_t bin = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
      if (bin >= points) return;
      const int ix = static_cast<int>(bin % n);
      const int jy = static_cast<int>(bin / n);
      const float2 value = h0[bin];
      const double kx = signed_index(ix, n) * step_rad_m;
      const double ky = signed_index(jy, n) * step_rad_m;
      const double k = ::hypot(kx, ky);
      if (excluded_bin(ix, jy, n) || (value.x == 0.0f && value.y == 0.0f) || !(k < k_max_rad_m)) {
        for (int slot = 0; slot < tables.count; ++slot)
          out[slot * points + bin] = make_float2(0.0f, 0.0f);
        return;
      }
      const double t_s = time.device_t_s != nullptr ? *time.device_t_s : time.t_s;
      const BinPhases phases =
          bin_phases(kx, ky, ::sqrt(curf::kStandardGravity * k), current_x_mps, current_y_mps, t_s);
      double sine = 0.0;
      double cosine = 0.0;
      ::sincos(phases.plus_rad, &sine, &cosine);
      // h+ = h0 e^(-i Omega t).
      const double plus_re = value.x * cosine + value.y * sine;
      const double plus_im = value.y * cosine - value.x * sine;
      const TablePoint point = table_point(tables.log_k_low, tables.log_k_high, k, ::atan2(ky, kx));
      for (int slot = 0; slot < tables.count; ++slot) {
        const double scale =
            2.0 * table_read(tables.first + static_cast<std::int64_t>(slot) * kTablePoints, point);
        out[slot * points + bin] =
            make_float2(static_cast<float>(scale * plus_re), static_cast<float>(scale * plus_im));
      }
    }

    struct TileTerms {
      const cufftComplex* terms;  // the batch, N*N coefficients per term
      int n;
      double nodes_per_m;
    };

    struct AccumulateArguments {
      TileTerms tiles[kMaxTiles];
      int tile_count;
      int term_count;                      // terms in this batch
      double weights[kLowRankTermBatch];   // lambda of each term
      bool difference[kLowRankTermBatch];  // Y (|Y|^2) rather than Z (Re Z^2)
      bool first_batch;                    // the corrections start from zero
      const double* labels;
      LabelRange range;
      double* corrections;
    };

    // The spline value of one term's complex coefficients and its x and y derivatives.
    __device__ void read_term(const cufftComplex* coefficients,
                              int n,
                              const AxisTaps& x,
                              const AxisTaps& x_derivative,
                              const AxisTaps& y,
                              const AxisTaps& y_derivative,
                              double2& value,
                              double2& value_x,
                              double2& value_y) {
      value = make_double2(0.0, 0.0);
      value_x = make_double2(0.0, 0.0);
      value_y = make_double2(0.0, 0.0);
      for (int row = 0; row < 4; ++row) {
        const cufftComplex* values = coefficients + static_cast<std::int64_t>(y.index[row]) * n;
        double row_re = 0.0;
        double row_im = 0.0;
        double row_x_re = 0.0;
        double row_x_im = 0.0;
        for (int column = 0; column < 4; ++column) {
          const cufftComplex v = values[x.index[column]];
          row_re += x.weight[column] * static_cast<double>(v.x);
          row_im += x.weight[column] * static_cast<double>(v.y);
          row_x_re += x_derivative.weight[column] * static_cast<double>(v.x);
          row_x_im += x_derivative.weight[column] * static_cast<double>(v.y);
        }
        value.x += y.weight[row] * row_re;
        value.y += y.weight[row] * row_im;
        value_x.x += y.weight[row] * row_x_re;
        value_x.y += y.weight[row] * row_x_im;
        value_y.x += y_derivative.weight[row] * row_re;
        value_y.y += y_derivative.weight[row] * row_im;
      }
    }

    // One label: each term of the batch summed over the tiles in plan order, then added to
    // the label's correction in term order.
    __device__ void accumulate_label(const AccumulateArguments& args, std::int64_t point) {
      double* out = args.corrections + 3 * point;
      const double ax = args.labels[2 * point];
      const double ay = args.labels[2 * point + 1];
      if (!::isfinite(ax) || !::isfinite(ay)) {
        if (args.first_batch) out[0] = out[1] = out[2] = 0.0;
        return;
      }
      double2 z[kLowRankTermBatch];
      double2 z_x[kLowRankTermBatch];
      double2 z_y[kLowRankTermBatch];
#pragma unroll
      for (int slot = 0; slot < kLowRankTermBatch; ++slot) {
        z[slot] = make_double2(0.0, 0.0);
        z_x[slot] = make_double2(0.0, 0.0);
        z_y[slot] = make_double2(0.0, 0.0);
      }
      for (int tile = 0; tile < args.tile_count; ++tile) {
        const TileTerms& read = args.tiles[tile];
        const std::int64_t points = static_cast<std::int64_t>(read.n) * read.n;
        const AxisTaps x = periodic_axis_taps(ax, read.nodes_per_m, read.n);
        const AxisTaps x_derivative = periodic_axis_derivative_taps(ax, read.nodes_per_m, read.n);
        const AxisTaps y = periodic_axis_taps(ay, read.nodes_per_m, read.n);
        const AxisTaps y_derivative = periodic_axis_derivative_taps(ay, read.nodes_per_m, read.n);
#pragma unroll
        for (int slot = 0; slot < kLowRankTermBatch; ++slot) {
          if (slot >= args.term_count) break;
          double2 value;
          double2 value_x;
          double2 value_y;
          read_term(read.terms + slot * points,
                    read.n,
                    x,
                    x_derivative,
                    y,
                    y_derivative,
                    value,
                    value_x,
                    value_y);
          z[slot].x += value.x;
          z[slot].y += value.y;
          z_x[slot].x += value_x.x;
          z_x[slot].y += value_x.y;
          z_y[slot].x += value_y.x;
          z_y[slot].y += value_y.y;
        }
      }
      double height = args.first_batch ? 0.0 : out[0];
      double gradient_x = args.first_batch ? 0.0 : out[1];
      double gradient_y = args.first_batch ? 0.0 : out[2];
#pragma unroll
      for (int slot = 0; slot < kLowRankTermBatch; ++slot) {
        if (slot >= args.term_count) break;
        const double weight = args.weights[slot];
        const double2 v = z[slot];
        const double2 v_x = z_x[slot];
        const double2 v_y = z_y[slot];
        if (args.difference[slot]) {
          // lambda |Y|^2 and its gradient 2 lambda Re(conj(Y) grad Y).
          height += weight * (v.x * v.x + v.y * v.y);
          gradient_x += 2.0 * weight * (v.x * v_x.x + v.y * v_x.y);
          gradient_y += 2.0 * weight * (v.x * v_y.x + v.y * v_y.y);
        } else {
          // Re(lambda Z^2) and its gradient 2 lambda Re(Z grad Z).
          height += weight * (v.x * v.x - v.y * v.y);
          gradient_x += 2.0 * weight * (v.x * v_x.x - v.y * v_x.y);
          gradient_y += 2.0 * weight * (v.x * v_y.x - v.y * v_y.y);
        }
      }
      out[0] = height;
      out[1] = gradient_x;
      out[2] = gradient_y;
    }

    // The labels of args.range, a grid-stride loop over a range the host may not know.
    __global__ void accumulate_kernel(AccumulateArguments args) {
      std::int64_t first = 0;
      std::int64_t count = args.range.count;
      if (args.range.device_bounds != nullptr) {
        first = static_cast<std::int64_t>(args.range.device_bounds[0]);
        count = static_cast<std::int64_t>(args.range.device_bounds[1]) - first;
      }
      const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
      for (std::int64_t slot = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
           slot < count;
           slot += stride)
        accumulate_label(args, first + slot);
    }

    // P(u): the cell average of |sum_p w_p(t) e^(i u p)|^2 with taps p = -1..2, the power of
    // the spline reading of e^(i u x) from unfiltered coefficients. It is a degree-6
    // polynomial in t, so 4-point Gauss-Legendre on [0, 1] is exact. cosine = cos(u).
    __device__ double spline_power(double u_rad, double& cosine) {
      constexpr double kNodes[4] = {0.5 - 0.5 * 0.8611363115940526,
                                    0.5 - 0.5 * 0.3399810435848563,
                                    0.5 + 0.5 * 0.3399810435848563,
                                    0.5 + 0.5 * 0.8611363115940526};
      constexpr double kWeights[4] = {0.5 * 0.3478548451374538,
                                      0.5 * 0.6521451548625461,
                                      0.5 * 0.6521451548625461,
                                      0.5 * 0.3478548451374538};
      double sine = 0.0;
      ::sincos(u_rad, &sine, &cosine);
      double sine2 = 0.0;
      double cosine2 = 0.0;
      ::sincos(2.0 * u_rad, &sine2, &cosine2);
      double power = 0.0;
      for (int q = 0; q < 4; ++q) {
        const double t = kNodes[q];
        const double s = 1.0 - t;
        const double w0 = s * s * s / 6.0;
        const double w1 = ((3.0 * t - 6.0) * t * t + 4.0) / 6.0;
        const double w2 = (((-3.0 * t + 3.0) * t + 3.0) * t + 1.0) / 6.0;
        const double w3 = t * t * t / 6.0;
        const double re = w0 * cosine + w1 + w2 * cosine + w3 * cosine2;
        const double im = -w0 * sine + w2 * sine + w3 * sine2;
        power += kWeights[q] * (re * re + im * im);
      }
      return power;
    }

    // rho(u) = P(u) / beta(u)^2: the same for prefiltered coefficients.
    __device__ double spline_power_response(double u_rad) {
      double cosine = 0.0;
      const double power = spline_power(u_rad, cosine);
      const double beta = 2.0 / 3.0 + cosine / 3.0;
      return power / (beta * beta);
    }

    // sum_r lambda-_r psi-_r(k)^2 through the table.
    __device__ double difference_diagonal(const TermTables& difference_tables,
                                          const double* difference_eigenvalues,
                                          double kx,
                                          double ky,
                                          double k) {
      const TablePoint point = table_point(difference_tables.log_k_low,
                                           difference_tables.log_k_high,
                                           k,
                                           ::atan2(ky, kx));
      double diagonal = 0.0;
      for (int r = 0; r < difference_tables.count; ++r) {
        const double psi =
            table_read(difference_tables.first + static_cast<std::int64_t>(r) * kTablePoints,
                       point);
        diagonal += difference_eigenvalues[r] * psi * psi;
      }
      return diagonal;
    }

    // partials[blockIdx.x] = the fixed-order sum of value over the block.
    __device__ void block_partial(double value, double* partials) {
      __shared__ double partial[kThreads];
      partial[threadIdx.x] = value;
      __syncthreads();
      for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (static_cast<int>(threadIdx.x) < stride)
          partial[threadIdx.x] += partial[threadIdx.x + stride];
        __syncthreads();
      }
      if (threadIdx.x == 0) partials[blockIdx.x] = partial[0];
    }

    // Per block, the fixed-order sum over its bins of
    // |A|^2 rho (c |k| / 2 - sum_r lambda-_r psi-_r(k)^2), |A|^2 = 4 |h0|^2 (unfiltered).
    __global__ void offset_kernel(const double2* h0,
                                  int n,
                                  double step_rad_m,
                                  TermTables difference_tables,
                                  const double* difference_eigenvalues,
                                  double choppiness,
                                  double* partials) {
      const std::int64_t points = static_cast<std::int64_t>(n) * n;
      const std::int64_t bin = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
      double value = 0.0;
      if (bin < points) {
        const int ix = static_cast<int>(bin % n);
        const int jy = static_cast<int>(bin / n);
        const double2 h = h0[bin];
        const double power = h.x * h.x + h.y * h.y;
        if (!excluded_bin(ix, jy, n) && power > 0.0) {
          const int i = signed_index(ix, n);
          const int j = signed_index(jy, n);
          const double kx = i * step_rad_m;
          const double ky = j * step_rad_m;
          const double k = ::hypot(kx, ky);
          const double diagonal =
              difference_diagonal(difference_tables, difference_eigenvalues, kx, ky, k);
          const double response =
              spline_power_response(2.0 * kPi * i / n) * spline_power_response(2.0 * kPi * j / n);
          value = 4.0 * power * response * (0.5 * choppiness * k - diagonal);
        }
      }
      block_partial(value, partials);
    }

    // offset_kernel over the bins with |k| < k_max only, from the spline-prefiltered FP32 h0
    // c = h0 / (beta_x beta_y): |h0|^2 rho_x rho_y = |c|^2 P_x P_y.
    __global__ void band_offset_kernel(const float2* prefiltered_h0,
                                       int n,
                                       double step_rad_m,
                                       double k_max_rad_m,
                                       TermTables difference_tables,
                                       const double* difference_eigenvalues,
                                       double choppiness,
                                       double* partials) {
      const std::int64_t points = static_cast<std::int64_t>(n) * n;
      const std::int64_t bin = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
      double value = 0.0;
      if (bin < points) {
        const int ix = static_cast<int>(bin % n);
        const int jy = static_cast<int>(bin / n);
        const float2 h = prefiltered_h0[bin];
        const double power = static_cast<double>(h.x) * h.x + static_cast<double>(h.y) * h.y;
        const int i = signed_index(ix, n);
        const int j = signed_index(jy, n);
        const double kx = i * step_rad_m;
        const double ky = j * step_rad_m;
        const double k = ::hypot(kx, ky);
        if (!excluded_bin(ix, jy, n) && power > 0.0 && k < k_max_rad_m) {
          const double diagonal =
              difference_diagonal(difference_tables, difference_eigenvalues, kx, ky, k);
          double unused_cosine = 0.0;
          const double power_x = spline_power(2.0 * kPi * i / n, unused_cosine);
          const double power_y = spline_power(2.0 * kPi * j / n, unused_cosine);
          const double response = power_x * power_y;
          value = 4.0 * power * response * (0.5 * choppiness * k - diagonal);
        }
      }
      block_partial(value, partials);
    }

    // Per block, the fixed-order sum of the squares of its entries.
    __global__ void square_sum_kernel(const double* values, std::int64_t count, double* partials) {
      __shared__ double partial[kThreads];
      double sum = 0.0;
      const std::int64_t first =
          static_cast<std::int64_t>(blockIdx.x) * blockDim.x * kSquareSumSteps;
      for (int step = 0; step < kSquareSumSteps; ++step) {
        const std::int64_t index =
            first + static_cast<std::int64_t>(step) * blockDim.x + threadIdx.x;
        if (index < count) sum += values[index] * values[index];
      }
      partial[threadIdx.x] = sum;
      __syncthreads();
      for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (static_cast<int>(threadIdx.x) < stride)
          partial[threadIdx.x] += partial[threadIdx.x + stride];
        __syncthreads();
      }
      if (threadIdx.x == 0) partials[blockIdx.x] = partial[0];
    }

    // *total = the fixed-order sum of count values (one block).
    __global__ void total_kernel(const double* values, std::int64_t count, double* total) {
      __shared__ double partial[kThreads];
      double sum = 0.0;
      for (std::int64_t index = threadIdx.x; index < count; index += blockDim.x)
        sum += values[index];
      partial[threadIdx.x] = sum;
      __syncthreads();
      for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (static_cast<int>(threadIdx.x) < stride)
          partial[threadIdx.x] += partial[threadIdx.x + stride];
        __syncthreads();
      }
      if (threadIdx.x == 0) *total = partial[0];
    }

    // out[term][point] = psi of each term at host points, through the table.
    __global__ void table_values_kernel(const double* point_kx,
                                        const double* point_ky,
                                        int point_count,
                                        TermTables tables,
                                        double* out) {
      const int point = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
      if (point >= point_count) return;
      const double kx = point_kx[point];
      const double ky = point_ky[point];
      const TablePoint place =
          table_point(tables.log_k_low, tables.log_k_high, ::hypot(kx, ky), ::atan2(ky, kx));
      for (int term = 0; term < tables.count; ++term)
        out[static_cast<std::int64_t>(term) * point_count + point] =
            table_read(tables.first + static_cast<std::int64_t>(term) * kTablePoints, place);
    }

    template <typename T>
    Status allocate(T*& pointer, std::size_t count, std::size_t& bytes) {
      const std::size_t size = std::max<std::size_t>(count, 1) * sizeof(T);
      Status status = cuda_status(cudaMalloc(reinterpret_cast<void**>(&pointer), size));
      if (is_ok(status)) bytes += size;
      return status;
    }

    template <typename T>
    Status upload(T* device, const std::vector<T>& host, cudaStream_t stream) {
      return cuda_status(cudaMemcpyAsync(device,
                                         host.data(),
                                         host.size() * sizeof(T),
                                         cudaMemcpyHostToDevice,
                                         stream));
    }

    template <typename T>
    Status download(std::vector<T>& host, const T* device, std::size_t count, cudaStream_t stream) {
      host.resize(count);
      Status status = cuda_status(
          cudaMemcpyAsync(host.data(), device, count * sizeof(T), cudaMemcpyDeviceToHost, stream));
      if (is_ok(status)) status = cuda_status(cudaStreamSynchronize(stream));
      return status;
    }

    unsigned int square_sum_blocks(std::int64_t entries) {
      return blocks_for(entries, kThreads * kSquareSumSteps);
    }

    // Device scratch of the expansion at create, or of one expansion_at call; freed with it.
    struct ExpansionScratch {
      double* node_kx = nullptr;
      double* node_ky = nullptr;
      double* node_root_variance = nullptr;
      double* matrix = nullptr;        // n x n: M of one kind
      double* block = nullptr;         // n x b: the orthonormal block Q
      double* product = nullptr;       // n x b: M Q, orthonormalized into the next Q
      double* chunk_start = nullptr;   // n x b: Q at the start of an iteration chunk
      double* factor = nullptr;        // b x b: a Gram matrix and its Cholesky factor, or T
      double* gram = nullptr;          // b x b: Q^T Q after orthonormalization
      double* rotation = nullptr;      // b x b: Jacobi eigenvectors, then the kept columns
      double* kept_vectors = nullptr;  // n x rank: u
      double* kept_values = nullptr;   // rank: lambda
      double* points_kx = nullptr;
      double* points_ky = nullptr;
      double* psi = nullptr;  // rank x points
      double* partials = nullptr;
      double* total = nullptr;
      int* failed = nullptr;
      std::size_t bytes = 0;

      ExpansionScratch() = default;
      ExpansionScratch(const ExpansionScratch&) = delete;
      ExpansionScratch& operator=(const ExpansionScratch&) = delete;
      ~ExpansionScratch() { release(); }

      void release() noexcept {
        for (double** pointer : {&node_kx,
                                 &node_ky,
                                 &node_root_variance,
                                 &matrix,
                                 &block,
                                 &product,
                                 &chunk_start,
                                 &factor,
                                 &gram,
                                 &rotation,
                                 &kept_vectors,
                                 &kept_values,
                                 &points_kx,
                                 &points_ky,
                                 &psi,
                                 &partials,
                                 &total}) {
          cudaFree(*pointer);
          *pointer = nullptr;
        }
        cudaFree(failed);
        failed = nullptr;
        bytes = 0;
      }
    };

    // Every buffer of the create scratch with its element count, so that allocating it and
    // planning its size use one list.
    template <typename Visitor>
    void visit_create_scratch(ExpansionScratch& scratch,
                              int node_count,
                              int block_columns,
                              int rank,
                              Visitor&& visit) {
      const std::size_t nodes = static_cast<std::size_t>(node_count);
      const std::size_t block = nodes * block_columns;
      const std::size_t small = static_cast<std::size_t>(block_columns) * block_columns;
      visit(scratch.node_kx, nodes);
      visit(scratch.node_ky, nodes);
      visit(scratch.node_root_variance, nodes);
      visit(scratch.matrix, nodes * nodes);
      visit(scratch.block, block);
      visit(scratch.product, block);
      visit(scratch.chunk_start, block);
      visit(scratch.factor, small);
      visit(scratch.gram, small);
      visit(scratch.rotation, small);
      visit(scratch.kept_vectors, nodes * rank);
      visit(scratch.kept_values, static_cast<std::size_t>(rank));
      visit(scratch.points_kx, static_cast<std::size_t>(kTablePoints));
      visit(scratch.points_ky, static_cast<std::size_t>(kTablePoints));
      visit(scratch.psi, static_cast<std::size_t>(rank) * kTablePoints);
      visit(scratch.partials,
            static_cast<std::size_t>(square_sum_blocks(static_cast<std::int64_t>(nodes * nodes))));
      visit(scratch.total, std::size_t{1});
      visit(scratch.failed, std::size_t{1});
    }

    std::size_t create_scratch_bytes(int node_count, int block_columns, int rank) {
      ExpansionScratch unallocated;
      std::size_t bytes = 0;
      visit_create_scratch(unallocated,
                           node_count,
                           block_columns,
                           rank,
                           [&](auto*& pointer, std::size_t count) {
                             bytes += std::max<std::size_t>(count, 1) * sizeof(*pointer);
                           });
      return bytes;
    }

    Status allocate_create_scratch(ExpansionScratch& scratch,
                                   int node_count,
                                   int block_columns,
                                   int rank) {
      Status status = success();
      visit_create_scratch(scratch,
                           node_count,
                           block_columns,
                           rank,
                           [&](auto*& pointer, std::size_t count) {
                             if (is_ok(status)) status = allocate(pointer, count, scratch.bytes);
                           });
      return status;
    }

    // Polar quadrature nodes over [k_low, k_high]: kKNodes log-spaced k by kThetaNodes angles,
    // weights v = Phi k dk dtheta; nodes below kNodeFloor of the largest v are dropped.
    struct SpectralNodes {
      std::vector<double> kx_rad_m;
      std::vector<double> ky_rad_m;
      std::vector<double> root_variance;  // sqrt(v)
    };

    SpectralNodes spectral_nodes(const SeaParameters& parameters,
                                 double log_k_low,
                                 double log_k_high) {
      std::vector<double> all_kx_rad_m, all_ky_rad_m, all_variance;
      double largest_variance = 0.0;
      const double log_step = (log_k_high - log_k_low) / kKNodes;
      const double theta_step_rad = 2.0 * kPi / kThetaNodes;
      for (int i = 0; i < kKNodes; ++i) {
        const double k_lo_rad_m = std::exp(log_k_low + i * log_step);
        const double k_hi_rad_m = std::exp(log_k_low + (i + 1) * log_step);
        const double k_rad_m = 0.5 * (k_lo_rad_m + k_hi_rad_m);
        for (int j = 0; j < kThetaNodes; ++j) {
          const double theta_rad = -kPi + (j + 0.5) * theta_step_rad;
          const double kx_rad_m = k_rad_m * std::cos(theta_rad);
          const double ky_rad_m = k_rad_m * std::sin(theta_rad);
          const double variance = wavenumber_density(parameters, kx_rad_m, ky_rad_m) * k_rad_m *
                                  (k_hi_rad_m - k_lo_rad_m) * theta_step_rad;
          all_kx_rad_m.push_back(kx_rad_m);
          all_ky_rad_m.push_back(ky_rad_m);
          all_variance.push_back(variance);
          largest_variance = std::max(largest_variance, variance);
        }
      }
      SpectralNodes nodes;
      for (std::size_t node = 0; node < all_variance.size(); ++node) {
        if (all_variance[node] <= kNodeFloor * largest_variance) continue;
        nodes.kx_rad_m.push_back(all_kx_rad_m[node]);
        nodes.ky_rad_m.push_back(all_ky_rad_m[node]);
        nodes.root_variance.push_back(std::sqrt(all_variance[node]));
      }
      return nodes;
    }

    // One Cholesky-QR2 of scratch.product on the device, with no host sync: a pivot that is
    // not positive, or max |Q^T Q - I| above kOrthogonalityTolerance afterwards, sets
    // scratch.failed.
    void cholesky_qr2(ExpansionScratch& scratch,
                      int node_count,
                      int block_columns,
                      cudaStream_t stream) {
      const dim3 gram_blocks(block_columns, block_columns);
      for (int pass = 0; pass < 2; ++pass) {
        cross_kernel<<<gram_blocks, kThreads, 0, stream>>>(scratch.product,
                                                           block_columns,
                                                           scratch.product,
                                                           block_columns,
                                                           node_count,
                                                           scratch.factor);
        cholesky_kernel<<<1, 1, 0, stream>>>(scratch.factor, block_columns, scratch.failed);
        solve_kernel<<<blocks_for(node_count), kThreads, 0, stream>>>(scratch.product,
                                                                      scratch.factor,
                                                                      node_count,
                                                                      block_columns,
                                                                      scratch.failed);
      }
      cross_kernel<<<gram_blocks, kThreads, 0, stream>>>(scratch.product,
                                                         block_columns,
                                                         scratch.product,
                                                         block_columns,
                                                         node_count,
                                                         scratch.gram);
      orthogonality_kernel<<<1, 1, 0, stream>>>(scratch.gram,
                                                block_columns,
                                                kOrthogonalityTolerance,
                                                scratch.failed);
    }

    // kCheckInterval subspace iterations Q <- orthonormalized M Q. Cholesky-QR2 checks its
    // failure flag once, at the end of the chunk; a chunk where it failed is redone from its
    // start with modified Gram-Schmidt, which then serves every later chunk too (a block that
    // was numerically rank-deficient stays so). The choice depends only on the inputs.
    Status iterate_chunk(ExpansionScratch& scratch,
                         int node_count,
                         int block_columns,
                         bool& use_gram_schmidt,
                         cudaStream_t stream) {
      const std::size_t block_bytes =
          static_cast<std::size_t>(node_count) * block_columns * sizeof(double);
      Status status = success();
      if (!use_gram_schmidt) {
        status = cuda_status(cudaMemcpyAsync(scratch.chunk_start,
                                             scratch.block,
                                             block_bytes,
                                             cudaMemcpyDeviceToDevice,
                                             stream));
        if (is_ok(status))
          status = cuda_status(cudaMemsetAsync(scratch.failed, 0, sizeof(int), stream));
        for (int step = 0; step < kCheckInterval && is_ok(status); ++step) {
          multiply(scratch.matrix,
                   scratch.block,
                   node_count,
                   block_columns,
                   scratch.product,
                   stream);
          cholesky_qr2(scratch, node_count, block_columns, stream);
          std::swap(scratch.block, scratch.product);
        }
        std::vector<int> failed;
        if (is_ok(status)) status = cuda_status(cudaGetLastError());
        if (is_ok(status)) status = download(failed, scratch.failed, 1, stream);
        if (!is_ok(status) || failed[0] == 0) return status;
        status = cuda_status(cudaMemcpyAsync(scratch.block,
                                             scratch.chunk_start,
                                             block_bytes,
                                             cudaMemcpyDeviceToDevice,
                                             stream));
        if (!is_ok(status)) return status;
        use_gram_schmidt = true;
      }
      for (int step = 0; step < kCheckInterval; ++step) {
        multiply(scratch.matrix, scratch.block, node_count, block_columns, scratch.product, stream);
        modified_gram_schmidt_kernel<<<1, kGramSchmidtThreads, 0, stream>>>(scratch.product,
                                                                            node_count,
                                                                            block_columns);
        std::swap(scratch.block, scratch.product);
      }
      return cuda_status(cudaGetLastError());
    }

    // The expansion of one kind on the host: the kept Ritz pairs and their checks.
    struct KindExpansion {
      std::vector<double> values;            // rank, by decreasing |lambda|
      std::vector<double> vectors;           // node_count x rank, also left in scratch.kept_vectors
      double max_residual_ratio = 0.0;       // max |M u - lambda u| / |M|_F
      double max_orthogonality_error = 0.0;  // max |U^T U - I|
    };

    // Rayleigh-Ritz on the orthonormal scratch.block: T = Q^T M Q (symmetrized), its
    // eigenpairs by Jacobi, the rank pairs of largest |lambda| as u = Q V, and their residual
    // ratios, on the host from node_count x rank copies.
    Status rayleigh_ritz(ExpansionScratch& scratch,
                         int node_count,
                         int block_columns,
                         int rank,
                         double frobenius_norm,
                         cudaStream_t stream,
                         KindExpansion& expansion) {
      multiply(scratch.matrix, scratch.block, node_count, block_columns, scratch.product, stream);
      cross_kernel<<<dim3(block_columns, block_columns), kThreads, 0, stream>>>(scratch.block,
                                                                                block_columns,
                                                                                scratch.product,
                                                                                block_columns,
                                                                                node_count,
                                                                                scratch.factor);
      jacobi_kernel<<<1, 1, 0, stream>>>(scratch.factor, scratch.rotation, block_columns);
      std::vector<double> ritz_matrix, ritz_vectors;
      const std::size_t small = static_cast<std::size_t>(block_columns) * block_columns;
      Status status = cuda_status(cudaGetLastError());
      if (is_ok(status)) status = download(ritz_matrix, scratch.factor, small, stream);
      if (is_ok(status)) status = download(ritz_vectors, scratch.rotation, small, stream);
      if (!is_ok(status)) return status;

      const auto ritz_value = [&](int column) {
        return ritz_matrix[static_cast<std::size_t>(column) * block_columns + column];
      };
      std::vector<int> order(block_columns);
      std::iota(order.begin(), order.end(), 0);
      std::stable_sort(order.begin(), order.end(), [&](int left, int right) {
        return std::fabs(ritz_value(left)) > std::fabs(ritz_value(right));
      });
      std::vector<double> selection(static_cast<std::size_t>(block_columns) * rank);
      expansion.values.assign(rank, 0.0);
      for (int r = 0; r < rank; ++r) {
        const int column = order[static_cast<std::size_t>(r)];
        expansion.values[static_cast<std::size_t>(r)] = ritz_value(column);
        for (int row = 0; row < block_columns; ++row)
          selection[static_cast<std::size_t>(row) * rank + r] =
              ritz_vectors[static_cast<std::size_t>(row) * block_columns + column];
      }
      status = upload(scratch.rotation, selection, stream);
      if (!is_ok(status)) return status;
      rotate_kernel<<<blocks_for(node_count), kThreads, 0, stream>>>(scratch.block,
                                                                     scratch.rotation,
                                                                     node_count,
                                                                     block_columns,
                                                                     rank,
                                                                     scratch.kept_vectors);
      multiply(scratch.matrix, scratch.kept_vectors, node_count, rank, scratch.product, stream);
      std::vector<double> product;
      const std::size_t kept = static_cast<std::size_t>(node_count) * rank;
      status = cuda_status(cudaGetLastError());
      if (is_ok(status)) status = download(product, scratch.product, kept, stream);
      if (is_ok(status)) status = download(expansion.vectors, scratch.kept_vectors, kept, stream);
      if (!is_ok(status)) return status;

      expansion.max_residual_ratio = 0.0;
      for (int r = 0; r < rank; ++r) {
        double residual = 0.0;
        for (int node = 0; node < node_count; ++node) {
          const std::size_t entry = static_cast<std::size_t>(node) * rank + r;
          const double error = product[entry] - expansion.values[static_cast<std::size_t>(r)] *
                                                    expansion.vectors[entry];
          residual += error * error;
        }
        const double ratio = std::sqrt(residual) / frobenius_norm;
        // A NaN ratio is kept, so it reads as unconverged.
        if (std::isnan(ratio) || ratio > expansion.max_residual_ratio)
          expansion.max_residual_ratio = ratio;
        if (std::isnan(ratio)) break;
      }
      return success();
    }

    // max |U^T U - I| of the kept vectors (node_count x rank, row-major), on the host.
    double orthogonality_error(const std::vector<double>& vectors, int node_count, int rank) {
      double largest = 0.0;
      for (int r = 0; r < rank; ++r)
        for (int s = 0; s < rank; ++s) {
          double dot = 0.0;
          for (int node = 0; node < node_count; ++node)
            dot += vectors[static_cast<std::size_t>(node) * rank + r] *
                   vectors[static_cast<std::size_t>(node) * rank + s];
          const double error = std::fabs(dot - (r == s ? 1.0 : 0.0));
          if (std::isnan(error)) return error;
          largest = std::max(largest, error);
        }
      return largest;
    }

    // *value = the fixed-order sum of count partials on the device, on the host.
    Status device_total(const double* partials,
                        std::int64_t count,
                        double* device_total_value,
                        double& value,
                        cudaStream_t stream) {
      total_kernel<<<1, kThreads, 0, stream>>>(partials, count, device_total_value);
      std::vector<double> host;
      Status status = cuda_status(cudaGetLastError());
      if (is_ok(status)) status = download(host, device_total_value, 1, stream);
      if (is_ok(status)) value = host[0];
      return status;
    }

    // The top-rank eigenpairs of M = W Delta W of one kind by subspace iteration from a fixed
    // seed block, checked every kCheckInterval iterations until kTargetResidualRatio or
    // kMaxIterations. scratch holds the nodes; the kept vectors stay in scratch.kept_vectors.
    Status solve_kind(ExpansionScratch& scratch,
                      int kind,
                      int node_count,
                      int block_columns,
                      int rank,
                      double choppiness,
                      cudaStream_t stream,
                      KindExpansion& expansion) {
      const std::int64_t matrix_entries = static_cast<std::int64_t>(node_count) * node_count;
      matrix_kernel<<<blocks_for(matrix_entries), kThreads, 0, stream>>>(kind,
                                                                         scratch.node_kx,
                                                                         scratch.node_ky,
                                                                         scratch.node_root_variance,
                                                                         node_count,
                                                                         choppiness,
                                                                         scratch.matrix);
      // The exact |M|_F, for the residual ratio.
      const unsigned int blocks = square_sum_blocks(matrix_entries);
      square_sum_kernel<<<blocks, kThreads, 0, stream>>>(scratch.matrix,
                                                         matrix_entries,
                                                         scratch.partials);
      double frobenius_norm = 0.0;
      Status status = device_total(scratch.partials, blocks, scratch.total, frobenius_norm, stream);
      if (!is_ok(status)) return status;
      frobenius_norm = std::sqrt(frobenius_norm);

      seed_kernel<<<blocks_for(static_cast<std::int64_t>(node_count) * block_columns),
                    kThreads,
                    0,
                    stream>>>(scratch.block, node_count, block_columns);
      bool use_gram_schmidt = false;
      for (int iteration = 0; is_ok(status);) {
        status = iterate_chunk(scratch, node_count, block_columns, use_gram_schmidt, stream);
        iteration += kCheckInterval;
        if (is_ok(status))
          status = rayleigh_ritz(scratch,
                                 node_count,
                                 block_columns,
                                 rank,
                                 frobenius_norm,
                                 stream,
                                 expansion);
        if (!is_ok(status) || expansion.max_residual_ratio <= kTargetResidualRatio ||
            std::isnan(expansion.max_residual_ratio) || iteration >= kMaxIterations)
          break;
      }
      if (!is_ok(status)) return status;
      expansion.max_orthogonality_error = orthogonality_error(expansion.vectors, node_count, rank);
      return success();
    }

    // The FP32 table of psi_r for one kind at the table points in scratch, from the kept
    // pairs in scratch, into table_of_kind (rank x kTablePoints).
    Status tabulate_kind(ExpansionScratch& scratch,
                         int kind,
                         int node_count,
                         int rank,
                         double choppiness,
                         const std::vector<double>& values,
                         float* table_of_kind,
                         cudaStream_t stream) {
      Status status = upload(scratch.kept_values, values, stream);
      if (!is_ok(status)) return status;
      nystrom_kernel<<<blocks_for(kTablePoints, 128), 128, 0, stream>>>(kind,
                                                                        scratch.points_kx,
                                                                        scratch.points_ky,
                                                                        kTablePoints,
                                                                        scratch.node_kx,
                                                                        scratch.node_ky,
                                                                        scratch.node_root_variance,
                                                                        scratch.kept_vectors,
                                                                        scratch.kept_values,
                                                                        node_count,
                                                                        rank,
                                                                        choppiness,
                                                                        scratch.psi);
      std::vector<double> psi;
      status = cuda_status(cudaGetLastError());
      if (is_ok(status))
        status = download(psi, scratch.psi, static_cast<std::size_t>(rank) * kTablePoints, stream);
      if (!is_ok(status)) return status;
      const std::vector<float> psi_float(psi.begin(), psi.end());
      status = upload(table_of_kind, psi_float, stream);
      // The pageable source must outlive the copy.
      if (is_ok(status)) status = cuda_status(cudaStreamSynchronize(stream));
      return status;
    }

    // The table's points: kTableK log-spaced k by kTableTheta angles, [k][theta].
    Status upload_table_points(ExpansionScratch& scratch,
                               double log_k_low,
                               double log_k_high,
                               cudaStream_t stream) {
      std::vector<double> table_kx(kTablePoints), table_ky(kTablePoints);
      for (int i = 0; i < kTableK; ++i) {
        const double k_rad_m = std::exp(log_k_low + (log_k_high - log_k_low) * i / (kTableK - 1));
        for (int j = 0; j < kTableTheta; ++j) {
          const double theta_rad = -kPi + 2.0 * kPi * j / kTableTheta;
          table_kx[static_cast<std::size_t>(i) * kTableTheta + j] = k_rad_m * std::cos(theta_rad);
          table_ky[static_cast<std::size_t>(i) * kTableTheta + j] = k_rad_m * std::sin(theta_rad);
        }
      }
      Status status = upload(scratch.points_kx, table_kx, stream);
      if (is_ok(status)) status = upload(scratch.points_ky, table_ky, stream);
      // The pageable sources must outlive the copies.
      if (is_ok(status)) status = cuda_status(cudaStreamSynchronize(stream));
      return status;
    }

    // Blocks of offset_kernel over every tile, one partial each.
    std::int64_t offset_partial_count(const CascadePlan& plan) {
      std::int64_t count = 0;
      for (const TileBand& band : plan.tiles)
        count += blocks_for(static_cast<std::int64_t>(band.n) * band.n);
      return count;
    }

  }  // namespace

  LowRankCorrection::LowRankCorrection() = default;

  LowRankCorrection::~LowRankCorrection() { release(); }

  double LowRankCorrection::mean_offset_m() const noexcept { return mean_offset_m_; }

  const LowRankDiagnostics& LowRankCorrection::diagnostics() const noexcept { return diagnostics_; }

  std::size_t LowRankCorrection::device_bytes() const noexcept { return device_bytes_; }

  void LowRankCorrection::release() noexcept {
    for (Tile& tile : tiles_) {
      cudaFree(tile.h0);
      cudaFree(tile.terms);
      if (tile.has_plan) cufftDestroy(tile.plan);
    }
    tiles_.clear();
    cudaFree(device_table_);
    device_table_ = nullptr;
    cudaFree(device_work_area_);
    device_work_area_ = nullptr;
    cudaFree(device_offset_eigenvalues_);
    device_offset_eigenvalues_ = nullptr;
    cudaFree(device_offset_partials_);
    device_offset_partials_ = nullptr;
    cudaFree(device_offsets_m_);
    device_offsets_m_ = nullptr;
    launch_block_cap_ = 1;
    parameters_ = SeaParameters{};
    rank_ = 0;
    log_k_low_ = 0.0;
    log_k_high_ = 0.0;
    eigenvalues_.clear();
    node_kx_.clear();
    node_ky_.clear();
    node_root_variance_.clear();
    node_vectors_.clear();
    mean_offset_m_ = 0.0;
    diagnostics_ = LowRankDiagnostics{};
    device_bytes_ = 0;
  }

  Status LowRankCorrection::create(
      const SeaParameters& parameters,
      const CascadePlan& plan,
      const std::vector<std::vector<std::complex<double>>>& h0_per_tile,
      cudaStream_t stream,
      std::size_t device_budget_bytes) {
    release();
    if (plan.tiles.empty() || plan.tiles.size() > static_cast<std::size_t>(kMaxTiles) ||
        h0_per_tile.size() != plan.tiles.size())
      return invalid("low-rank correction: the plan needs 1 to 4 tiles, one h0 each");
    for (std::size_t index = 0; index < plan.tiles.size(); ++index) {
      const TileBand& band = plan.tiles[index];
      if (band.n < 2 || band.n % 2 != 0 || !(band.size_m > 0.0) ||
          h0_per_tile[index].size() != static_cast<std::size_t>(band.n) * band.n)
        return invalid("low-rank correction: a tile or its h0 has the wrong size");
    }
    const int rank = parameters.second_order.rank;
    if (rank < 1 || rank > kMaxRank) return invalid("low-rank correction: rank must be in 1..64");
    const double k_low_rad_m = plan.tiles.front().k_lo_rad_m;
    const double k_high_rad_m = plan.tiles.back().k_hi_rad_m;
    if (!(k_low_rad_m > 0.0) || !(k_high_rad_m > k_low_rad_m))
      return invalid("low-rank correction: the plan's band must have 0 < k_lo < k_hi");

    // Range launches fill the device and loop over a range the host does not see.
    int device = 0;
    int processors = 0;
    Status status = cuda_status(cudaGetDevice(&device));
    if (is_ok(status))
      status =
          cuda_status(cudaDeviceGetAttribute(&processors, cudaDevAttrMultiProcessorCount, device));
    if (!is_ok(status)) return status;

    // Nodes over the whole cascade band (host setup).
    const double log_k_low = std::log(k_low_rad_m);
    const double log_k_high = std::log(k_high_rad_m);
    SpectralNodes nodes = spectral_nodes(parameters, log_k_low, log_k_high);
    const int node_count = static_cast<int>(nodes.kx_rad_m.size());
    const int block_columns = rank + oversample(rank);
    if (node_count < block_columns)
      return invalid("low-rank correction: too few spectral nodes for the rank");
    parameters_ = parameters;
    rank_ = rank;
    log_k_low_ = log_k_low;
    log_k_high_ = log_k_high;
    node_kx_ = std::move(nodes.kx_rad_m);
    node_ky_ = std::move(nodes.ky_rad_m);
    node_root_variance_ = std::move(nodes.root_variance);
    launch_block_cap_ = std::max(1, processors * kResidentBlocksPerProcessor);

    // The transforms are planned first (cuFFT keeps only plan metadata on the device), so
    // their work area is known exactly before the budget check.
    std::size_t work_area_bytes = 0;
    status = plan_tile_transforms(plan, work_area_bytes);
    if (!is_ok(status)) {
      release();
      return status;
    }
    const std::size_t peak_bytes =
        planned_create_peak_bytes(plan, node_count, block_columns, work_area_bytes);
    if (peak_bytes > device_budget_bytes) {
      release();
      return failure(StatusCode::work_limit,
                     "low-rank correction: the planned create peak exceeds the device budget");
    }

    status = build_expansion(block_columns, stream);
    if (is_ok(status)) status = upload_tiles(plan, h0_per_tile, work_area_bytes, stream);
    if (is_ok(status)) status = compute_mean_offset(plan, h0_per_tile, stream);
    if (!is_ok(status)) {
      release();
      return status;
    }
    diagnostics_.node_count = node_count;
    diagnostics_.rank = rank;
    diagnostics_.mean_offset_m = mean_offset_m_;
    diagnostics_.create_peak_device_bytes = peak_bytes;
    return success();
  }

  Status LowRankCorrection::plan_tile_transforms(const CascadePlan& plan,
                                                 std::size_t& work_area_bytes) {
    work_area_bytes = 0;
    for (const TileBand& band : plan.tiles) {
      tiles_.emplace_back();
      Tile& tile = tiles_.back();
      tile.n = band.n;
      tile.size_m = band.size_m;
      tile.k_lo_rad_m = band.k_lo_rad_m;
      tile.k_hi_rad_m = band.k_hi_rad_m;
      Status status =
          cufft_status(cufftCreate(&tile.plan), "low-rank correction cufftCreate failed");
      if (!is_ok(status)) return status;
      tile.has_plan = true;
      status = cufft_status(cufftSetAutoAllocation(tile.plan, 0),
                            "low-rank correction cufftSetAutoAllocation failed");
      if (!is_ok(status)) return status;
      int dims[2] = {band.n, band.n};
      const int points = band.n * band.n;
      std::size_t plan_work_bytes = 0;
      status = cufft_status(cufftMakePlanMany(tile.plan,
                                              2,
                                              dims,
                                              nullptr,
                                              1,
                                              points,
                                              nullptr,
                                              1,
                                              points,
                                              CUFFT_C2C,
                                              kLowRankTermBatch,
                                              &plan_work_bytes),
                            "low-rank correction cufftMakePlanMany failed");
      if (!is_ok(status)) return status;
      work_area_bytes = std::max(work_area_bytes, plan_work_bytes);
    }
    return success();
  }

  std::size_t LowRankCorrection::planned_create_peak_bytes(const CascadePlan& plan,
                                                           int node_count,
                                                           int block_columns,
                                                           std::size_t work_area_bytes) const {
    // The two phases of create: the expansion (its scratch and the table), then the tiles
    // with the table and the offset's buffers. The sizes follow the allocations exactly.
    const std::size_t table_bytes = table_float_count() * sizeof(float);
    const std::size_t expansion_bytes =
        create_scratch_bytes(node_count, block_columns, rank_) + table_bytes;
    std::size_t tile_bytes = 0;
    for (const TileBand& band : plan.tiles) {
      const std::size_t points = static_cast<std::size_t>(band.n) * band.n;
      tile_bytes += points * sizeof(float2) + kLowRankTermBatch * points * sizeof(cufftComplex);
    }
    const std::size_t offset_bytes = (static_cast<std::size_t>(rank_) +
                                      static_cast<std::size_t>(offset_partial_count(plan)) + 2) *
                                     sizeof(double);
    return std::max(expansion_bytes, table_bytes + tile_bytes + work_area_bytes + offset_bytes);
  }

  std::size_t LowRankCorrection::table_float_count() const noexcept {
    return static_cast<std::size_t>(2) * rank_ * kTablePoints;
  }

  Status LowRankCorrection::build_expansion(int block_columns, cudaStream_t stream) {
    const int node_count = static_cast<int>(node_kx_.size());
    const double choppiness = parameters_.choppiness;
    ExpansionScratch scratch;
    Status status = allocate_create_scratch(scratch, node_count, block_columns, rank_);
    if (is_ok(status)) status = allocate(device_table_, table_float_count(), device_bytes_);
    if (is_ok(status)) status = upload(scratch.node_kx, node_kx_, stream);
    if (is_ok(status)) status = upload(scratch.node_ky, node_ky_, stream);
    if (is_ok(status)) status = upload(scratch.node_root_variance, node_root_variance_, stream);
    if (is_ok(status)) status = upload_table_points(scratch, log_k_low_, log_k_high_, stream);
    if (!is_ok(status)) return status;

    eigenvalues_.assign(static_cast<std::size_t>(2) * rank_, 0.0);
    node_vectors_.assign(static_cast<std::size_t>(2) * node_count * rank_, 0.0);
    for (int kind = 0; kind < 2; ++kind) {
      KindExpansion expansion;
      status = solve_kind(scratch,
                          kind,
                          node_count,
                          block_columns,
                          rank_,
                          choppiness,
                          stream,
                          expansion);
      if (!is_ok(status)) return status;
      (kind == 0 ? diagnostics_.sum_eigenvalues : diagnostics_.difference_eigenvalues) =
          expansion.values;
      diagnostics_.max_residual_ratio =
          std::max(diagnostics_.max_residual_ratio, expansion.max_residual_ratio);
      diagnostics_.max_orthogonality_error =
          std::max(diagnostics_.max_orthogonality_error, expansion.max_orthogonality_error);
      for (double value : expansion.values)
        if (!std::isfinite(value) || value == 0.0) return not_converged();
      if (!(expansion.max_residual_ratio <= kConvergedResidualRatio)) return not_converged();
      if (!(expansion.max_orthogonality_error <= kConvergedOrthogonalityError))
        return failure(StatusCode::internal,
                       "low-rank correction: eigenvectors lost orthogonality");
      std::copy(expansion.values.begin(),
                expansion.values.end(),
                eigenvalues_.begin() + static_cast<std::ptrdiff_t>(kind) * rank_);
      std::copy(expansion.vectors.begin(),
                expansion.vectors.end(),
                node_vectors_.begin() + static_cast<std::ptrdiff_t>(kind) * node_count * rank_);

      status = tabulate_kind(scratch,
                             kind,
                             node_count,
                             rank_,
                             choppiness,
                             expansion.values,
                             device_table_ + static_cast<std::size_t>(kind) * rank_ * kTablePoints,
                             stream);
      if (!is_ok(status)) return status;
    }
    return success();
  }

  Status LowRankCorrection::upload_tiles(
      const CascadePlan& plan,
      const std::vector<std::vector<std::complex<double>>>& h0_per_tile,
      std::size_t work_area_bytes,
      cudaStream_t stream) {
    // One work area serves every plan, since the tiles run one after another.
    Status status =
        cuda_status(cudaMalloc(&device_work_area_, std::max<std::size_t>(work_area_bytes, 1)));
    if (!is_ok(status)) return status;
    device_bytes_ += work_area_bytes;
    for (std::size_t index = 0; index < tiles_.size(); ++index) {
      Tile& tile = tiles_[index];
      status = cufft_status(cufftSetWorkArea(tile.plan, device_work_area_),
                            "low-rank correction cufftSetWorkArea failed");
      if (!is_ok(status)) return status;
      const std::size_t points = static_cast<std::size_t>(tile.n) * tile.n;
      const std::vector<std::complex<double>> prefiltered =
          spline_prefiltered_spectrum(plan.tiles[index], h0_per_tile[index]);
      std::vector<float2> prefiltered_float(points);
      for (std::size_t bin = 0; bin < points; ++bin)
        prefiltered_float[bin] = make_float2(static_cast<float>(prefiltered[bin].real()),
                                             static_cast<float>(prefiltered[bin].imag()));
      status = allocate(tile.h0, points, device_bytes_);
      if (is_ok(status)) status = upload(tile.h0, prefiltered_float, stream);
      // The pageable source must outlive the copy.
      if (is_ok(status)) status = cuda_status(cudaStreamSynchronize(stream));
      if (is_ok(status)) status = allocate(tile.terms, kLowRankTermBatch * points, device_bytes_);
      if (!is_ok(status)) return status;
    }
    return success();
  }

  Status LowRankCorrection::compute_mean_offset(
      const CascadePlan& plan,
      const std::vector<std::vector<std::complex<double>>>& h0_per_tile,
      cudaStream_t stream) {
    // Per tile, block sums of the m = n terms over its bins, then one total. Each tile's term
    // batch holds its unfiltered h0 meanwhile, and is cleared afterwards. The buffers stay for
    // band_mean_offset.
    const std::int64_t partial_count = offset_partial_count(plan);
    Status status = allocate(device_offset_eigenvalues_, rank_, device_bytes_);
    if (is_ok(status)) status = allocate(device_offset_partials_, partial_count, device_bytes_);
    if (is_ok(status)) status = allocate(device_offsets_m_, 2, device_bytes_);
    if (is_ok(status))
      status = upload(device_offset_eigenvalues_,
                      std::vector<double>(eigenvalues_.begin() + rank_, eigenvalues_.end()),
                      stream);
    if (is_ok(status)) status = cuda_status(cudaStreamSynchronize(stream));
    const TermTables difference_tables{
        device_table_ + static_cast<std::size_t>(rank_) * kTablePoints,
        rank_,
        log_k_low_,
        log_k_high_};
    std::int64_t partial_offset = 0;
    for (std::size_t index = 0; index < tiles_.size() && is_ok(status); ++index) {
      const Tile& tile = tiles_[index];
      const std::vector<std::complex<double>>& h0 = h0_per_tile[index];
      std::vector<double2> unfiltered(h0.size());
      for (std::size_t bin = 0; bin < h0.size(); ++bin)
        unfiltered[bin] = make_double2(h0[bin].real(), h0[bin].imag());
      double2* device_unfiltered = reinterpret_cast<double2*>(tile.terms);
      status = upload(device_unfiltered, unfiltered, stream);
      const std::int64_t points = static_cast<std::int64_t>(tile.n) * tile.n;
      if (is_ok(status))
        offset_kernel<<<blocks_for(points), kThreads, 0, stream>>>(
            device_unfiltered,
            tile.n,
            2.0 * kPi / tile.size_m,
            difference_tables,
            device_offset_eigenvalues_,
            parameters_.choppiness,
            device_offset_partials_ + partial_offset);
      partial_offset += blocks_for(points);
      // The pageable source must outlive the copy.
      if (is_ok(status)) status = cuda_status(cudaStreamSynchronize(stream));
    }
    if (is_ok(status))
      status = device_total(device_offset_partials_,
                            partial_count,
                            device_offsets_m_,
                            mean_offset_m_,
                            stream);
    for (const Tile& tile : tiles_) {
      if (!is_ok(status)) break;
      status = cuda_status(cudaMemsetAsync(
          tile.terms,
          0,
          kLowRankTermBatch * static_cast<std::size_t>(tile.n) * tile.n * sizeof(cufftComplex),
          stream));
    }
    if (is_ok(status)) status = cuda_status(cudaStreamSynchronize(stream));
    return status;
  }

  Status LowRankCorrection::band_mean_offset(double k_max_rad_m,
                                             cudaStream_t stream,
                                             const double*& device_offset_m) {
    if (tiles_.empty())
      return failure(StatusCode::not_supported, "low-rank correction: not created");
    if (!(k_max_rad_m > 0.0)) return invalid("low-rank correction: k_max must be > 0");
    if (k_max_rad_m >= tiles_.back().k_hi_rad_m) {
      device_offset_m = device_offsets_m_;
      return success();
    }

    const TermTables difference_tables{
        device_table_ + static_cast<std::size_t>(rank_) * kTablePoints,
        rank_,
        log_k_low_,
        log_k_high_};
    std::int64_t partial_offset = 0;
    for (const Tile& tile : tiles_) {
      const std::int64_t points = static_cast<std::int64_t>(tile.n) * tile.n;
      band_offset_kernel<<<blocks_for(points), kThreads, 0, stream>>>(
          tile.h0,
          tile.n,
          2.0 * kPi / tile.size_m,
          k_max_rad_m,
          difference_tables,
          device_offset_eigenvalues_,
          parameters_.choppiness,
          device_offset_partials_ + partial_offset);
      partial_offset += blocks_for(points);
    }
    total_kernel<<<1, kThreads, 0, stream>>>(device_offset_partials_,
                                             partial_offset,
                                             device_offsets_m_ + 1);
    const Status status = cuda_status(cudaGetLastError());
    if (is_ok(status)) device_offset_m = device_offsets_m_ + 1;
    return status;
  }

  Status LowRankCorrection::evaluate(const EvaluationTime& time,
                                     double k_max_rad_m,
                                     const double* device_labels_xy,
                                     const LabelRange& range,
                                     double* device_corrections,
                                     cudaStream_t stream) {
    if (tiles_.empty())
      return failure(StatusCode::not_supported, "low-rank correction: not created");
    if (time.device_t_s == nullptr && !std::isfinite(time.t_s))
      return invalid("low-rank correction: t_s must be finite");
    if (range.count < 0) return invalid("low-rank correction: count must be >= 0");
    if (!(k_max_rad_m > 0.0)) return invalid("low-rank correction: k_max must be > 0");
    if (range.count == 0) return success();

    // A tile whose band starts at or above k_max holds no kept mode and is skipped.
    Tile* kept_tiles[kMaxTiles] = {};
    int kept_count = 0;
    for (Tile& tile : tiles_)
      if (tile.k_lo_rad_m < k_max_rad_m) kept_tiles[kept_count++] = &tile;
    unsigned int blocks = blocks_for(range.count);
    if (range.device_bounds != nullptr)
      blocks = std::min(blocks, static_cast<unsigned int>(launch_block_cap_));

    // A short final batch transforms all kLowRankTermBatch slots; the ones it does not write
    // hold finite values (cleared at create, or an earlier batch) and are never read. With no
    // kept tile, one pass writes zeros.
    const int term_total = kept_count == 0 ? 0 : 2 * rank_;
    const int batch_count = std::max(1, (term_total + kLowRankTermBatch - 1) / kLowRankTermBatch);
    Status status = success();
    for (int batch = 0; batch < batch_count && is_ok(status); ++batch) {
      const int first = batch * kLowRankTermBatch;
      const int term_count = std::min(kLowRankTermBatch, term_total - first);
      const TermTables tables{device_table_ + static_cast<std::size_t>(first) * kTablePoints,
                              term_count,
                              log_k_low_,
                              log_k_high_};
      AccumulateArguments args{};
      args.tile_count = kept_count;
      for (int index = 0; index < kept_count && is_ok(status); ++index) {
        Tile& tile = *kept_tiles[index];
        const std::int64_t points = static_cast<std::int64_t>(tile.n) * tile.n;
        term_spectrum_kernel<<<blocks_for(points), kThreads, 0, stream>>>(
            tile.h0,
            tile.n,
            2.0 * kPi / tile.size_m,
            parameters_.current_mps[0],
            parameters_.current_mps[1],
            time,
            k_max_rad_m,
            tables,
            tile.terms);
        status = cufft_status(cufftSetStream(tile.plan, stream),
                              "low-rank correction cufftSetStream failed");
        if (is_ok(status))
          status = cufft_status(cufftExecC2C(tile.plan, tile.terms, tile.terms, CUFFT_INVERSE),
                                "low-rank correction cufftExecC2C failed");
        args.tiles[index] = TileTerms{tile.terms, tile.n, tile.n / tile.size_m};
      }
      if (!is_ok(status)) break;
      args.term_count = term_count;
      for (int slot = 0; slot < term_count; ++slot) {
        args.weights[slot] = eigenvalues_[static_cast<std::size_t>(first + slot)];
        args.difference[slot] = first + slot >= rank_;
      }
      args.first_batch = batch == 0;
      args.labels = device_labels_xy;
      args.range = range;
      args.corrections = device_corrections;
      accumulate_kernel<<<blocks, kThreads, 0, stream>>>(args);
      status = cuda_status(cudaGetLastError());
    }
    return status;
  }

  Status LowRankCorrection::expansion_at(const std::vector<std::array<double, 2>>& k,
                                         bool table,
                                         std::vector<double>& out,
                                         cudaStream_t stream) const {
    if (tiles_.empty())
      return failure(StatusCode::not_supported, "low-rank correction: not created");
    for (const std::array<double, 2>& wavevector : k)
      if (!std::isfinite(wavevector[0]) || !std::isfinite(wavevector[1]))
        return invalid("low-rank correction: expansion_at wavevectors must be finite");
    const int point_count = static_cast<int>(k.size());
    const std::size_t term_total = static_cast<std::size_t>(2) * rank_;
    out.assign(term_total * k.size(), 0.0);
    if (point_count == 0) return success();

    std::vector<double> point_kx(k.size()), point_ky(k.size());
    for (std::size_t point = 0; point < k.size(); ++point) {
      point_kx[point] = k[point][0];
      point_ky[point] = k[point][1];
    }
    ExpansionScratch scratch;
    Status status = allocate(scratch.points_kx, k.size(), scratch.bytes);
    if (is_ok(status)) status = allocate(scratch.points_ky, k.size(), scratch.bytes);
    if (is_ok(status)) status = allocate(scratch.psi, term_total * k.size(), scratch.bytes);
    if (is_ok(status)) status = upload(scratch.points_kx, point_kx, stream);
    if (is_ok(status)) status = upload(scratch.points_ky, point_ky, stream);
    if (is_ok(status) && table) {
      const TermTables tables{device_table_, static_cast<int>(term_total), log_k_low_, log_k_high_};
      table_values_kernel<<<blocks_for(point_count), kThreads, 0, stream>>>(scratch.points_kx,
                                                                            scratch.points_ky,
                                                                            point_count,
                                                                            tables,
                                                                            scratch.psi);
    }
    if (is_ok(status) && !table) {
      const int node_count = static_cast<int>(node_kx_.size());
      const std::size_t vector_count = static_cast<std::size_t>(node_count) * rank_;
      status = allocate(scratch.node_kx, node_count, scratch.bytes);
      if (is_ok(status)) status = allocate(scratch.node_ky, node_count, scratch.bytes);
      if (is_ok(status)) status = allocate(scratch.node_root_variance, node_count, scratch.bytes);
      if (is_ok(status)) status = allocate(scratch.kept_vectors, vector_count, scratch.bytes);
      if (is_ok(status)) status = allocate(scratch.kept_values, rank_, scratch.bytes);
      if (is_ok(status)) status = upload(scratch.node_kx, node_kx_, stream);
      if (is_ok(status)) status = upload(scratch.node_ky, node_ky_, stream);
      if (is_ok(status)) status = upload(scratch.node_root_variance, node_root_variance_, stream);
      for (int kind = 0; kind < 2 && is_ok(status); ++kind) {
        const std::vector<double> vectors(
            node_vectors_.begin() + static_cast<std::ptrdiff_t>(kind * vector_count),
            node_vectors_.begin() + static_cast<std::ptrdiff_t>((kind + 1) * vector_count));
        const std::vector<double> values(eigenvalues_.begin() + kind * rank_,
                                         eigenvalues_.begin() + (kind + 1) * rank_);
        status = upload(scratch.kept_vectors, vectors, stream);
        if (is_ok(status)) status = upload(scratch.kept_values, values, stream);
        if (is_ok(status))
          nystrom_kernel<<<blocks_for(point_count, 128), 128, 0, stream>>>(
              kind,
              scratch.points_kx,
              scratch.points_ky,
              point_count,
              scratch.node_kx,
              scratch.node_ky,
              scratch.node_root_variance,
              scratch.kept_vectors,
              scratch.kept_values,
              node_count,
              rank_,
              parameters_.choppiness,
              scratch.psi + static_cast<std::size_t>(kind) * rank_ * point_count);
        // The pageable sources must outlive the copies.
        if (is_ok(status)) status = cuda_status(cudaStreamSynchronize(stream));
      }
    }
    if (is_ok(status)) status = cuda_status(cudaGetLastError());
    std::vector<double> values;
    if (is_ok(status)) status = download(values, scratch.psi, term_total * k.size(), stream);
    if (is_ok(status)) out = std::move(values);
    return status;
  }

}  // namespace curf::ocean_surface
