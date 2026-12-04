// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief curf.receiver_hw.filter: the analog receiver (IF / anti-alias) filter response.
 */
#pragma once

#include <curf_internal/prepared_fft.hpp>
#include <memory>

#include "src/common.hpp"
#include "src/filter_design.hpp"

namespace curf::receiver_hw {
  inline constexpr const char* kFilterType = "curf.receiver_hw.filter";

  // The tapered kernel g of filter_design.hpp, applied to every
  // [channel, window] row as the linear convolution of the zero-extended
  // window with g (the filter starts at rest at the window's first sample, so
  // the first samples carry less noise while it settles). Rows are cut into
  // segments of P samples, each transformed with a cuFFT plan of length
  // L = P + M - 1, multiplied by the kernel's table and transformed back;
  // every output sample then sums the (at most two) overlapping segments in
  // segment order, so the result does not depend on how blocks are split.
  // Rows of at most M - 1 samples use L = 2 (M - 1) and one segment, longer
  // rows L = 4 (M - 1). Both plans and tables are made at prepare. Rows are
  // processed in chunks whose segment scratch stays within 256 MiB and the
  // call's max_bytes work limit; the scratch buffer grows on the caller's
  // stream when a block needs more.
  //
  // describe() designs the filter for the input's sample rate: the output
  // noise power is the input's times sum_n g_n^2 and the noise bandwidth
  // fs sum_n g_n^2, the applied kernel's equivalent noise bandwidth. Noise
  // before the filter must be white at the sample rate, the filter setting
  // the receiver bandwidth; noise a real receiver would alias in from above
  // fs / 2 is not modeled. Time domains only, before the ADC.
  class Filter final : public radio::ReceiverEffectBase,
                       public CollectionIndependent,
                       public IParamUpdateModel {
   public:
    explicit Filter(const Params&);
    ~Filter() override;
    Filter(const Filter&) = delete;
    Filter& operator=(const Filter&) = delete;

    ModelInfo info() const noexcept override {
      return effect_info(kFilterType, ReusePolicy::gpu_complete);
    }
    std::uint32_t domains() const noexcept override { return kReceiveDomains; }
    Status describe(const SignalDescription&, SignalDescription&) const noexcept override;
    Status apply(const PulseBlock&,
                 const SignalBlock&,
                 SignalBlock&,
                 const ExecCtx&) const noexcept override;

    const FilterSpec& spec() const noexcept { return spec_; }
    // The design resolved by describe(); empty before.
    const FilterDesign& design() const noexcept { return design_; }

   private:
    Status warm(cudaStream_t) noexcept override;
    Status prepare_storage(const RunContext&, cudaStream_t) noexcept override;
    Status release_storage() noexcept;

    FilterSpec spec_{};
    bool cutoff_given_ = false;
    // Set by describe(); a second stream must have the same sample rate.
    mutable bool described_ = false;
    mutable FilterDesign design_{};
    // One convolution transform, made at prepare: its plan (batch transforms
    // of length L) and the c64 kernel table [L].
    struct Transform {
      std::size_t length = 0, segment = 0, batch = 0;
      curf::detail::PreparedFftPlan plan;
      void* table = nullptr;
    };
    // [0]: rows of at most M - 1 samples (L = 2 (M - 1)); [1]: longer rows.
    Transform transforms_[2]{};
    bool ready_ = false;
    int device_ = -1;
    // The two plans run serially and share one budgeted work area.
    std::unique_ptr<Tensor> fft_workspace_;
    // Segment scratch, grown on the caller's stream (gpu_complete reuse).
    mutable void* segments_ = nullptr;
    mutable std::size_t segment_bytes_ = 0;
  };
}  // namespace curf::receiver_hw
