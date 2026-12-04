// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The per-carrier antenna, projection and propagation step.
 *
 * Order per block: (1) direction_kernel writes each carrier's TX and RX
 * body-frame directions plus the per-row carrier and beam IDs; (2) the TX and
 * RX IAntennaPattern::field calls fill the H/V fields; (3) projection_kernel
 * rotates both fields into the scene and forms r^T S t times the receive
 * aperture; (4) IPropagation::apply scales the projected carriers.
 */
#include "common/models.hpp"
#include "common/stage_planning.hpp"
#include "radio/device_math.cuh"
#include "synthesis/carrier_link.hpp"
#include "synthesis/carrier_link_kernels.cuh"

namespace curf::scene::detail {
  namespace {
    // Narrow prepared scratch to the block's extents and register its use.
    Status scratch(const Tensor& tensor,
                   DType dtype,
                   std::span<const std::int64_t> dims,
                   cudaStream_t stream,
                   TensorView& out) noexcept {
      AllocationLease lease;
      Status status = tensor.dense_view(out, lease);
      if (is_ok(status)) status = view(out, dtype, Device::cuda, dims);
      if (is_ok(status) && tensor.lease().valid()) status = tensor.record_use(stream);
      return status;
    }
  }  // namespace

  // In prepare order: both directions, frequency, both beams, both fields.
  std::array<std::size_t, 7> CarrierLink::bytes_per_transmission(std::size_t carriers) noexcept {
    const std::size_t directions = carriers * 3 * sizeof(double),
                      fields = carriers * 2 * sizeof(c64);
    return {directions,
            directions,
            sizeof(double),
            sizeof(std::uint32_t),
            sizeof(std::uint32_t),
            fields,
            fields};
  }

  Status CarrierLink::prepare(const RunContext& run,
                              std::size_t transmissions,
                              std::size_t carriers) noexcept {
    if (transmissions > kMaximumHistory ||
        carriers > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()))
      return unsupported("carrier link scratch exceeds its bounds");
    const std::int64_t rows = static_cast<std::int64_t>(transmissions);
    const std::int64_t columns = static_cast<std::int64_t>(carriers);
    const std::int64_t directions[] = {rows, columns, 3}, fields[] = {rows, columns, 2},
                       per_row[] = {rows};
    Status status = prepare_tensor(run, DType::f64, Device::cuda, directions, tx_directions_);
    if (is_ok(status))
      status = prepare_tensor(run, DType::f64, Device::cuda, directions, rx_directions_);
    if (is_ok(status)) status = prepare_tensor(run, DType::f64, Device::cuda, per_row, frequency_);
    if (is_ok(status)) status = prepare_tensor(run, DType::u32, Device::cuda, per_row, tx_beam_);
    if (is_ok(status)) status = prepare_tensor(run, DType::u32, Device::cuda, per_row, rx_beam_);
    if (is_ok(status)) status = prepare_tensor(run, DType::c64, Device::cuda, fields, tx_field_);
    if (is_ok(status)) status = prepare_tensor(run, DType::c64, Device::cuda, fields, rx_field_);
    if (is_ok(status)) {
      transmissions_ = transmissions;
      carriers_ = carriers;
    }
    return status;
  }

  // Host checks first; then the two kernels and three model calls in order on
  // the stage stream. Nothing here waits for the GPU.
  Status CarrierLink::apply(BlockContext& ctx,
                            const PulseBlock& pulse,
                            const LinkModels& models,
                            CarrierBatch& batch,
                            TensorView projected) noexcept {
    if (!models.tx || !models.rx || !models.propagation)
      return invalid("carrier link needs both antennas and a propagation model");
    const CarrierBatchHeader& header = batch.header;
    const std::int64_t rows = header.n_tx, carriers = header.n_carriers;
    if (header.layout != CarrierLayout::per_tx || rows != pulse.header.tx_count ||
        header.freq_dep != FreqDep::none || header.n_ch != 1 || header.n_terms != 1 ||
        batch.arrays.entry_pos.dtype != DType::f64)
      return unsupported("carrier link needs per-TX frequency-independent f64 carriers");
    if (rows < 0 || carriers < 0 || static_cast<std::size_t>(rows) > transmissions_ ||
        static_cast<std::size_t>(carriers) > carriers_)
      return failure(StatusCode::work_limit, "carrier link scratch capacity exceeded");

    // Antennas are applied together exactly once: a projected batch already
    // carries both, a source-form batch neither.
    const std::uint32_t gains = header.applied & (kAppliedTxGain | kAppliedRxGain);
    const bool apply_antennas = header.amp_form != AmpForm::projected;
    if (apply_antennas ? gains != 0 : gains != (kAppliedTxGain | kAppliedRxGain))
      return unsupported("carrier antenna gains must be applied to both legs together");

    // A scalar antenna pair forms HH, so every receive channel's nominal
    // reference must be exactly H, and a matrix form has no basis to project in.
    const bool polarized =
        ((models.tx->capabilities() | models.rx->capabilities()) & kAntennaPolarized) != 0;
    if (!polarized && apply_antennas && header.amp_form != AmpForm::scalar_identity)
      return invalid("matrix carrier forms need a polarized tx_antenna or rx_antenna");
    if (!polarized)
      for (std::int64_t row = 0; row < pulse.pol_channels.shape[0]; ++row) {
        PolChannelInfo channel{};
        std::memcpy(&channel,
                    static_cast<const std::byte*>(pulse.pol_channels.data) + row * sizeof(channel),
                    sizeof(channel));
        if (!h_reference(channel.nominal_jones))
          return unsupported("scalar antennas require an H nominal receive reference");
      }

    if (apply_antennas && rows * carriers) {
      const std::int64_t components = component_count(header.amp_form);
      const TensorView& source = batch.arrays.amplitude;
      if (source.dtype != DType::c64 || source.rank != 3 || source.shape[0] != rows ||
          source.shape[1] != carriers || source.shape[2] != components)
        return invalid("carrier link source amplitude differs from its form");
      const std::int64_t out_dims[] = {rows, carriers, 1};
      Status status = view(projected, DType::c64, Device::cuda, out_dims);
      if (!is_ok(status)) return status;
      if (projected.data != source.data || components != 1) {
        status = disjoint_views(projected, source);
        if (!is_ok(status)) return status;
      }

      const cudaStream_t stream = ctx.stream();
      const std::int64_t direction_dims[] = {rows, carriers, 3}, field_dims[] = {rows, carriers, 2},
                         row_dims[] = {rows};
      TensorView tx_directions{}, rx_directions{}, frequency{}, tx_beam{}, rx_beam{}, tx_field{},
          rx_field{};
      status = scratch(tx_directions_, DType::f64, direction_dims, stream, tx_directions);
      if (is_ok(status))
        status = scratch(rx_directions_, DType::f64, direction_dims, stream, rx_directions);
      if (is_ok(status)) status = scratch(frequency_, DType::f64, row_dims, stream, frequency);
      if (is_ok(status)) status = scratch(tx_beam_, DType::u32, row_dims, stream, tx_beam);
      if (is_ok(status)) status = scratch(rx_beam_, DType::u32, row_dims, stream, rx_beam);
      if (is_ok(status)) status = scratch(tx_field_, DType::c64, field_dims, stream, tx_field);
      if (is_ok(status)) status = scratch(rx_field_, DType::c64, field_dims, stream, rx_field);
      if (is_ok(status)) status = receive_rows(pulse, rows_);
      if (!is_ok(status)) return status;

      const std::size_t count = static_cast<std::size_t>(rows * carriers);
      unsigned blocks = 0;
      status = sample_grid(count, blocks);
      if (!is_ok(status)) return status;
      direction_kernel<<<blocks, 128, 0, stream>>>(pulse.device,
                                                   batch.arrays,
                                                   static_cast<std::size_t>(carriers),
                                                   count,
                                                   rows_,
                                                   static_cast<double*>(tx_directions.data),
                                                   static_cast<double*>(rx_directions.data),
                                                   static_cast<double*>(frequency.data),
                                                   static_cast<std::uint32_t*>(tx_beam.data),
                                                   static_cast<std::uint32_t*>(rx_beam.data));
      status = launch_status();
      if (!is_ok(status)) return status;

      ExecCtx tx_ctx{}, rx_ctx{};
      status = point_model_context(ctx, *models.tx, tx_ctx);
      if (is_ok(status))
        status = models.tx->field(tx_directions, frequency, tx_beam, tx_field, tx_ctx);
      if (is_ok(status)) status = point_model_context(ctx, *models.rx, rx_ctx);
      if (is_ok(status))
        status = models.rx->field(rx_directions, frequency, rx_beam, rx_field, rx_ctx);
      if (!is_ok(status)) return status;

      projection_kernel<<<blocks, 128, 0, stream>>>(pulse.device,
                                                    batch.arrays,
                                                    header.amp_form,
                                                    polarized,
                                                    static_cast<std::size_t>(carriers),
                                                    count,
                                                    rows_,
                                                    static_cast<const double*>(tx_directions.data),
                                                    static_cast<const double*>(rx_directions.data),
                                                    static_cast<const c64*>(tx_field.data),
                                                    static_cast<const c64*>(rx_field.data),
                                                    static_cast<const c64*>(source.data),
                                                    static_cast<c64*>(projected.data));
      status = launch_status();
      if (!is_ok(status)) return status;
      batch.arrays.amplitude = projected;
    } else if (apply_antennas) {
      const std::int64_t out_dims[] = {rows, carriers, 1};
      const Status status = view(projected, DType::c64, Device::cuda, out_dims);
      if (!is_ok(status)) return status;
      batch.arrays.amplitude = projected;
    }
    if (apply_antennas) {
      batch.header.amp_form = AmpForm::projected;
      batch.header.n_pol = 1;
      batch.header.applied |= kAppliedTxGain | kAppliedRxGain;
    }

    if (!(batch.header.applied & kAppliedAtmosphere)) {
      ExecCtx propagation_ctx{};
      Status status = point_model_context(ctx, *models.propagation, propagation_ctx);
      if (is_ok(status)) status = models.propagation->apply(pulse, batch, nullptr, propagation_ctx);
      if (!is_ok(status)) return status;
      if (!(batch.header.applied & kAppliedAtmosphere))
        return invalid("propagation model did not mark the atmosphere applied");
    }
    return success();
  }

  // In prepare order: both directions, frequency, both beams, both fields, gain.
  std::array<std::size_t, 8> DirectLink::bytes_per_transmission(std::size_t channels) noexcept {
    const std::size_t directions = channels * 3 * sizeof(double),
                      fields = channels * 2 * sizeof(c64);
    return {directions,
            directions,
            sizeof(double),
            sizeof(std::uint32_t),
            sizeof(std::uint32_t),
            fields,
            fields,
            channels * sizeof(c64)};
  }

  Status DirectLink::prepare(const RunContext& run,
                             std::size_t transmissions,
                             std::size_t channels) noexcept {
    if (transmissions > kMaximumHistory || channels < 1 || channels > 64)
      return unsupported("direct-path scratch exceeds its bounds");
    const std::int64_t rows = static_cast<std::int64_t>(transmissions);
    const std::int64_t columns = static_cast<std::int64_t>(channels);
    const std::int64_t directions[] = {rows, columns, 3}, fields[] = {rows, columns, 2},
                       gains[] = {rows, columns}, per_row[] = {rows};
    Status status = prepare_tensor(run, DType::f64, Device::cuda, directions, tx_directions_);
    if (is_ok(status))
      status = prepare_tensor(run, DType::f64, Device::cuda, directions, rx_directions_);
    if (is_ok(status)) status = prepare_tensor(run, DType::f64, Device::cuda, per_row, frequency_);
    if (is_ok(status)) status = prepare_tensor(run, DType::u32, Device::cuda, per_row, tx_beam_);
    if (is_ok(status)) status = prepare_tensor(run, DType::u32, Device::cuda, per_row, rx_beam_);
    if (is_ok(status)) status = prepare_tensor(run, DType::c64, Device::cuda, fields, tx_field_);
    if (is_ok(status)) status = prepare_tensor(run, DType::c64, Device::cuda, fields, rx_field_);
    if (is_ok(status)) status = prepare_tensor(run, DType::c64, Device::cuda, gains, gain_);
    if (is_ok(status)) {
      transmissions_ = transmissions;
      channels_ = channels;
    }
    return status;
  }

  Status DirectLink::apply(BlockContext& ctx,
                           const PulseBlock& pulse,
                           const IAntennaPattern& tx,
                           const IAntennaPattern& rx,
                           bool at_transmit,
                           TensorView& gain) noexcept {
    const std::int64_t rows = pulse.header.tx_count, channels = pulse.channels.shape[0];
    if (rows < 0 || channels < 1 || static_cast<std::size_t>(rows) > transmissions_ ||
        static_cast<std::size_t>(channels) > channels_)
      return failure(StatusCode::work_limit, "direct-path scratch capacity exceeded");
    const cudaStream_t stream = ctx.stream();
    const std::int64_t direction_dims[] = {rows, channels, 3}, field_dims[] = {rows, channels, 2},
                       gain_dims[] = {rows, channels}, row_dims[] = {rows};
    TensorView tx_directions{}, rx_directions{}, frequency{}, tx_beam{}, rx_beam{}, tx_field{},
        rx_field{}, table{};
    Status status = scratch(tx_directions_, DType::f64, direction_dims, stream, tx_directions);
    if (is_ok(status))
      status = scratch(rx_directions_, DType::f64, direction_dims, stream, rx_directions);
    if (is_ok(status)) status = scratch(frequency_, DType::f64, row_dims, stream, frequency);
    if (is_ok(status)) status = scratch(tx_beam_, DType::u32, row_dims, stream, tx_beam);
    if (is_ok(status)) status = scratch(rx_beam_, DType::u32, row_dims, stream, rx_beam);
    if (is_ok(status)) status = scratch(tx_field_, DType::c64, field_dims, stream, tx_field);
    if (is_ok(status)) status = scratch(rx_field_, DType::c64, field_dims, stream, rx_field);
    if (is_ok(status)) status = scratch(gain_, DType::c64, gain_dims, stream, table);
    if (is_ok(status)) status = receive_rows(pulse, rows_);
    if (!is_ok(status)) return status;

    const std::size_t count = static_cast<std::size_t>(rows * channels);
    if (count) {
      unsigned blocks = 0;
      status = sample_grid(count, blocks);
      if (!is_ok(status)) return status;
      direct_direction_kernel<<<blocks, 128, 0, stream>>>(
          pulse.device,
          static_cast<std::size_t>(channels),
          count,
          rows_,
          at_transmit,
          static_cast<double*>(tx_directions.data),
          static_cast<double*>(rx_directions.data),
          static_cast<double*>(frequency.data),
          static_cast<std::uint32_t*>(tx_beam.data),
          static_cast<std::uint32_t*>(rx_beam.data));
      status = launch_status();
      ExecCtx tx_ctx{}, rx_ctx{};
      if (is_ok(status)) status = point_model_context(ctx, tx, tx_ctx);
      if (is_ok(status)) status = tx.field(tx_directions, frequency, tx_beam, tx_field, tx_ctx);
      if (is_ok(status)) status = point_model_context(ctx, rx, rx_ctx);
      if (is_ok(status)) status = rx.field(rx_directions, frequency, rx_beam, rx_field, rx_ctx);
      if (!is_ok(status)) return status;
      direct_gain_kernel<<<blocks, 128, 0, stream>>>(static_cast<const c64*>(tx_field.data),
                                                     static_cast<const c64*>(rx_field.data),
                                                     static_cast<c64*>(table.data),
                                                     count);
      status = launch_status();
      if (!is_ok(status)) return status;
    }
    gain = table;
    return success();
  }

  Status warm_carrier_link_kernels(cudaStream_t stream) noexcept {
    direction_kernel<<<1, 1, 0, stream>>>(PulseBlockDevice{},
                                          CarrierArrays{},
                                          1,
                                          0,
                                          ReceiveRows{},
                                          nullptr,
                                          nullptr,
                                          nullptr,
                                          nullptr,
                                          nullptr);
    Status status = launch_status();
    if (!is_ok(status)) return status;
    projection_kernel<<<1, 1, 0, stream>>>(PulseBlockDevice{},
                                           CarrierArrays{},
                                           AmpForm::scalar_identity,
                                           false,
                                           1,
                                           0,
                                           ReceiveRows{},
                                           nullptr,
                                           nullptr,
                                           nullptr,
                                           nullptr,
                                           nullptr,
                                           nullptr);
    status = launch_status();
    if (!is_ok(status)) return status;
    direct_direction_kernel<<<1, 1, 0, stream>>>(PulseBlockDevice{},
                                                 1,
                                                 0,
                                                 ReceiveRows{},
                                                 false,
                                                 nullptr,
                                                 nullptr,
                                                 nullptr,
                                                 nullptr,
                                                 nullptr);
    status = launch_status();
    if (!is_ok(status)) return status;
    direct_gain_kernel<<<1, 1, 0, stream>>>(nullptr, nullptr, nullptr, 0);
    return launch_status();
  }
}  // namespace curf::scene::detail
