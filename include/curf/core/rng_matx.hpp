// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief MatX operator that evaluates keyed RNG draws from an array of Sample records.
 *
 * Include only from CUDA translation units; the core RNG does not need MatX.
 */
#pragma once

#include <matx.h>

#include <cstddef>
#include <curf/core/rng.hpp>
#include <curf/core/status.hpp>
#include <limits>
#include <string>
#include <type_traits>

namespace curf::rng {

  /** Draw a Generator evaluates: rng::raw words, rng::uniform or rng::normal floats. */
  enum class Distribution { raw, uniform, normal };

  /**
   * Rank-1 MatX operator. Element i evaluates samples[i]; the index only
   * selects a record and never enters the key. Samples are borrowed and must
   * stay valid until execution completes. An out-of-range element yields 0
   * (raw) or NaN (float).
   */
  template <Distribution Kind>
  class Generator : public matx::BaseOp<Generator<Kind>> {
   public:
    /** Marks the class as a MatX operator. */
    using matxop = bool;
    /** Element type: std::uint32_t words for raw, float otherwise. */
    using value_type = std::conditional_t<Kind == Distribution::raw, std::uint32_t, float>;

    Generator() noexcept = default;
    /// @{
    /** MatX operator interface: name, rank 1, element count, element i and capabilities. */
    std::string str() const { return "curf_keyed_philox"; }
    static __host__ __device__ constexpr int Rank() noexcept { return 1; }
    __host__ __device__ constexpr matx::index_t Size(int dim) const noexcept;
    __host__ __device__ value_type operator()(matx::index_t element) const noexcept;
    template <typename CapType>
    __host__ __device__ value_type operator()(matx::index_t element) const noexcept;
    template <matx::detail::OperatorCapability Cap, typename InType>
    __host__ auto get_capability([[maybe_unused]] InType& input) const;
    /// @}

   private:
    const Sample* samples_ = nullptr;
    matx::index_t count_ = 0;

    template <Distribution K>
    friend Status make_generator(const Sample* samples,
                                 std::size_t count,
                                 Generator<K>& output) noexcept;
  };

  /**
   * Requires 1..INT32_MAX records at a non-null pointer, which may be CUDA
   * memory because setup reads no record. A null pointer or zero count is
   * invalid_argument; a count beyond the MatX index range is work_limit. A
   * record with an invalid DrawIndex yields 0 (raw) or NaN (float). On
   * failure, output is unchanged.
   */
  template <Distribution Kind>
  Status make_generator(const Sample* samples, std::size_t count, Generator<Kind>& output) noexcept;
}  // namespace curf::rng

namespace curf::rng {
  template <Distribution Kind>
  __host__ __device__ constexpr matx::index_t Generator<Kind>::Size(int dim) const noexcept {
    return dim == 0 ? count_ : 0;
  }

  template <Distribution Kind>
  __host__ __device__ typename Generator<Kind>::value_type Generator<Kind>::operator()(
      matx::index_t element) const noexcept {
    if constexpr (Kind == Distribution::raw) {
      std::uint32_t value = 0;
      if (samples_ && element >= 0 && element < count_)
        raw(samples_[element].key, samples_[element].index, value);
      return value;
    } else {
      float value = cuda::std::numeric_limits<float>::quiet_NaN();
      if (samples_ && element >= 0 && element < count_) {
        if constexpr (Kind == Distribution::uniform)
          uniform(samples_[element].key, samples_[element].index, value);
        else
          normal(samples_[element].key, samples_[element].index, value);
      }
      return value;
    }
  }

  template <Distribution Kind>
  template <typename CapType>
  __host__ __device__ typename Generator<Kind>::value_type Generator<Kind>::operator()(
      matx::index_t element) const noexcept {
    return operator()(element);
  }

  template <Distribution Kind>
  template <matx::detail::OperatorCapability Cap, typename InType>
  __host__ auto Generator<Kind>::get_capability([[maybe_unused]] InType& input) const {
    if constexpr (Cap == matx::detail::OperatorCapability::ELEMENTS_PER_THREAD) {
      return cuda::std::array<matx::detail::ElementsPerThread, 2>{
          matx::detail::ElementsPerThread::ONE,
          matx::detail::ElementsPerThread::ONE};
    } else if constexpr (Cap == matx::detail::OperatorCapability::SUPPORTS_JIT) {
      return false;
    } else {
      return matx::detail::capability_attributes<Cap>::default_value;
    }
  }

  template <Distribution Kind>
  Status make_generator(const Sample* samples,
                        std::size_t count,
                        Generator<Kind>& output) noexcept {
    if (!samples || count == 0)
      return failure(StatusCode::invalid_argument, "RNG MatX generator requires nonempty records");
    if (count > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()))
      return failure(StatusCode::work_limit, "RNG MatX generator exceeds the 32-bit index limit");
    Generator<Kind> value;
    value.samples_ = samples;
    value.count_ = static_cast<matx::index_t>(count);
    output = value;
    return success();
  }
}  // namespace curf::rng
