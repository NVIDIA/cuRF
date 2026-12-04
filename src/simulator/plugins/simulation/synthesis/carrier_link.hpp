// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The per-carrier step of a scatter stage: antennas, projection, propagation.
 *
 * After a mechanism emits source-form carriers, CarrierLink computes each
 * carrier's TX and RX directions in the platform body frame from the pulse
 * block poses, evaluates both IAntennaPattern models on them, projects the
 * scattering coefficients through the two fields onto one polarization
 * channel (with the receive aperture lambda/sqrt(4 pi)), and then lets the
 * IPropagation model scale the projected carriers. A scalar antenna pair
 * projects as a * H_tx * H_rx; r^T S t applies only with a polarized antenna. Every antenna and
 * propagation model, built-in or from another plugin, takes this one path.
 * DirectLink evaluates the same antennas for synthesis's direct path.
 */
#pragma once
#include "common/models.hpp"
#include "synthesis/receive_rows.hpp"

namespace curf::scene::detail {
  // True if a nominal receive Jones reference is exactly H.
  inline bool nominal_hh(const std::array<c64, 2>& jones) noexcept {
    return jones[0].real() == 1 && jones[0].imag() == 0 && jones[1].real() == 0 &&
           jones[1].imag() == 0;
  }

  // The antenna and propagation models one scatter stage binds.
  struct LinkModels {
    const IAntennaPattern* tx = nullptr;
    const IAntennaPattern* rx = nullptr;
    const IPropagation* propagation = nullptr;
  };

  // Owns the step's CUDA scratch; borrows the models for each call.
  class CarrierLink {
   public:
    // Device bytes per transmission row of each of the seven scratch
    // tensors, for `carriers` carriers; plan one private allocation each.
    static std::array<std::size_t, 7> bytes_per_transmission(std::size_t carriers) noexcept;

    // Allocate scratch for up to `transmissions` rows of `carriers` carriers.
    Status prepare(const RunContext&, std::size_t transmissions, std::size_t carriers) noexcept;

    // Apply the step to a per_tx batch on ctx.stream(). Source-form
    // coefficients (scalar_identity ... full) are read from the batch and the
    // projected coefficient c64 [T, C, 1] is written to `projected`, which may
    // be the batch's own amplitude when it holds one coefficient per carrier.
    // The batch then points at `projected` with amp_form projected and
    // kAppliedTxGain | kAppliedRxGain | kAppliedAtmosphere set. A batch that
    // arrives projected keeps its amplitude and only gets propagation. Model
    // calls use their own runtime contexts.
    Status apply(BlockContext& ctx,
                 const PulseBlock& pulse,
                 const LinkModels& models,
                 CarrierBatch& batch,
                 TensorView projected) noexcept;

   private:
    // Body-frame unit directions f64 [T, C, 3], per-row carrier f64 [T], TX and
    // RX beam IDs u32 [T] and both antenna fields c64 [T, C, 2].
    Tensor tx_directions_, rx_directions_, frequency_, tx_beam_, rx_beam_, tx_field_, rx_field_;
    std::size_t transmissions_ = 0, carriers_ = 0;
    ReceiveRows rows_{};
  };

  // The direct (TX straight to RX) path's antenna factor: for each source row
  // and receive channel, the co-polar product H_tx * H_rx of the TX field
  // toward the channel's phase center and the RX field back toward the
  // transmitter, c64 [T, Ch]. The receive pose follows ReceiveRows.
  class DirectLink {
   public:
    // Device bytes per transmission row of each of the eight scratch tensors,
    // for `channels` channels; plan one private allocation each.
    static std::array<std::size_t, 8> bytes_per_transmission(std::size_t channels) noexcept;

    // Allocate scratch for up to `transmissions` rows of `channels` channels.
    Status prepare(const RunContext&, std::size_t transmissions, std::size_t channels) noexcept;

    // Evaluate both antennas on ctx.stream() and point `gain` at the table.
    // With `at_transmit` (intra-pulse velocity) the receive end is each row's
    // receiver moved back to its transmit instant, where synthesis puts it.
    Status apply(BlockContext& ctx,
                 const PulseBlock& pulse,
                 const IAntennaPattern& tx,
                 const IAntennaPattern& rx,
                 bool at_transmit,
                 TensorView& gain) noexcept;

   private:
    Tensor tx_directions_, rx_directions_, frequency_, tx_beam_, rx_beam_, tx_field_, rx_field_,
        gain_;
    std::size_t transmissions_ = 0, channels_ = 0;
    ReceiveRows rows_{};
  };
}  // namespace curf::scene::detail
