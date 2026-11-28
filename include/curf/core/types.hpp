// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Plain data types shared across the SDK ABI: scalars, tensor views, status and keys.
 */
#pragma once

#include <cstdint>
#include <cuda/std/complex>
#include <curf/coordinates/epoch.hpp>

namespace curf {
  /** Major version of the plain-data contract ABI declared in these headers. */
  inline constexpr std::uint16_t kContractAbiMajor = 1;
  /** Largest rank a TensorView or TensorLayout can describe. */
  inline constexpr std::uint8_t kMaxTensorRank = 5;

  /** Identifies a data contract type and its version. */
  struct ContractId {
    std::uint32_t id;  ///< Contract type number, as in kPulseBlockId and its siblings.
    std::uint16_t major;
    std::uint16_t minor;

    /** Two IDs are equal when the type and both version numbers match. */
    constexpr bool operator==(const ContractId& other) const noexcept = default;
  };

  /** Single-precision complex sample. */
  using c64 = cuda::std::complex<float>;
  /** Double-precision complex sample. */
  using c128 = cuda::std::complex<double>;

  /** Interleaved 16-bit integer complex sample. */
  struct ci16 {
    std::int16_t re;
    std::int16_t im;
  };

  /** Element type of a tensor; dtype_size gives the bytes per element. */
  enum class DType : std::uint8_t {
    f32,
    f64,
    // Value 2 is retired.
    c64 = 3,
    c128,
    ci16,
    i8,
    i16,
    i32,
    i64,
    u8,
    u16,
    u32,
    u64,
    // Values are part of the ABI. f16 is IEEE binary16; boolean is one byte per value.
    f16 = 14,
    boolean = 15
  };

  /** Memory category of tensor storage: pageable host, pinned host, CUDA device or managed. */
  enum class Device : std::uint8_t { host, host_pinned, cuda, cuda_managed };

  /**
   * Borrowed dense row-major view; it owns nothing, and the producer keeps the
   * storage live. CUDA data must have 256-byte alignment. device_id is -1 for
   * host memory and a logical CUDA ordinal otherwise; shape entries past rank
   * are zero. validate_dense_view checks these rules.
   */
  struct TensorView {
    void* data;
    DType dtype;
    Device device;
    std::uint8_t rank;
    std::uint8_t reserved;  ///< Must be 0.
    std::int32_t device_id;
    std::int64_t shape[kMaxTensorRank];

    /** True when the view has no data pointer (an absent tensor). */
    bool empty() const noexcept { return data == nullptr; }
  };

  /** Outcome category of an SDK call. */
  enum class StatusCode : std::int32_t {
    ok,
    invalid_argument,
    not_supported,
    work_limit,
    out_of_memory,
    cuda_error,
    io_error,
    internal,
    /**
     * The run was stopped before its last block (Composition::stop,
     * Session::stop); IRunFaultObserver receives it in place of a fault.
     */
    stopped
  };

  /**
   * Result of every fallible SDK call; SDK calls report errors this way
   * instead of throwing. Build values with success(), failure() and the
   * helpers in curf/core/status.hpp.
   */
  struct [[nodiscard]] Status {
    StatusCode code;
    const char* message;  ///< Static or registry-owned storage.
  };

  /** 128-bit key of a counter-based random stream (see curf/core/rng.hpp). */
  struct RngKey {
    std::uint64_t k0;  ///< Philox key of every draw.
    std::uint64_t k1;  ///< XORed into the transmission words of the Philox counter.
  };

  /** Per-call upper bounds on carriers, propagation paths and bytes; see check_work_limits. */
  struct WorkLimits {
    std::int64_t max_carriers;
    std::int64_t max_paths;
    std::int64_t max_bytes;
  };
}  // namespace curf
