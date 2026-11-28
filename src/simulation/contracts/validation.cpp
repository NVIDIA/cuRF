// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <curf/simulation/validation.hpp>

#include "src/common/contract_validation.hpp"

namespace curf {
  namespace {
    int components(AmpForm form) noexcept {
      switch (form) {
        case AmpForm::scalar_identity:
          return 1;
        case AmpForm::diagonal:
          return 2;
        case AmpForm::symmetric:
          return 3;
        case AmpForm::full:
          return 4;
        default:
          return 0;
      }
    }
  }  // namespace
  Status validate(const SpectralCurveStore& store) noexcept {
    if (store.curve_count < 0 || store.table_bank_count < 0 ||
        (store.curve_count != 0 && store.curves == nullptr) ||
        (store.table_bank_count != 0 && store.tables == nullptr))
      return failure(StatusCode::invalid_argument, "invalid spectral store");

    for (std::int32_t i = 0; i < store.table_bank_count; ++i) {
      const FreqTable& table = store.tables[i];
      if (table.freq_hz.rank != 1 || table.gain.rank != 2 || table.freq_hz.shape[0] <= 0 ||
          table.gain.shape[0] <= 0)
        return failure(StatusCode::invalid_argument, "empty or malformed spectral table");
      CURF_EXPECT(table.freq_hz, DType::f64, Device::cuda, table.freq_hz.shape[0]);
      CURF_EXPECT(table.gain,
                  DType::c64,
                  Device::cuda,
                  table.gain.shape[0],
                  table.freq_hz.shape[0]);
      if (table.freq_hz.device_id != table.gain.device_id)
        return failure(StatusCode::invalid_argument, "spectral table devices differ");
      if (table.freq_hz.device_id != store.tables[0].freq_hz.device_id)
        return failure(StatusCode::invalid_argument,
                       "spectral store table banks use different devices");
    }

    for (std::int32_t i = 0; i < store.curve_count; ++i) {
      const SpectralCurveDesc& curve = store.curves[i];
      if (curve.kind > CurveKind::dispersive)
        return failure(StatusCode::invalid_argument, "unknown spectral curve kind");
      if (curve.kind != CurveKind::constant &&
          (!std::isfinite(curve.reference_frequency_hz) || curve.reference_frequency_hz <= 0.0))
        return failure(StatusCode::invalid_argument, "invalid spectral reference frequency");
      if (curve.kind == CurveKind::power_law && curve.alpha_den == 0)
        return failure(StatusCode::invalid_argument, "zero spectral power denominator");
      if (curve.kind == CurveKind::dispersive && (!std::isfinite(curve.tec) || curve.tec < 0.0f))
        return failure(StatusCode::invalid_argument, "invalid spectral TEC");
      if (curve.kind == CurveKind::table &&
          (curve.table_bank >= static_cast<std::uint32_t>(store.table_bank_count) ||
           curve.table_row >=
               static_cast<std::uint64_t>(store.tables[curve.table_bank].gain.shape[0])))
        return failure(StatusCode::invalid_argument, "spectral bank or row out of range");
    }
    return success();
  }

  // Shape-check the callback handle only; no callback is invoked. A null owner
  // must be entirely empty, never a partial callback set.
  Status validate(const ContractOwner& owner) noexcept {
    if (owner.state == nullptr && owner.retain == nullptr && owner.release == nullptr &&
        owner.wait_ready == nullptr && owner.record_use == nullptr)
      return success();
    if (owner.state == nullptr || owner.retain == nullptr || owner.release == nullptr ||
        owner.wait_ready == nullptr || owner.record_use == nullptr)
      return failure(StatusCode::invalid_argument, "incomplete contract owner");
    return success();
  }

  // A spectral store needs an owner for its table and cache storage. Validation
  // acquires no reference.
  Status validate(const SpectralCurveBinding& binding) noexcept {
    const Status status = validate(binding.owner);
    if (!is_ok(status)) return status;

    if ((binding.store == nullptr) != (binding.owner.state == nullptr))
      return failure(StatusCode::invalid_argument, "spectral store and owner must be paired");
    return binding.store == nullptr ? success() : validate(*binding.store);
  }

  Status validate(const CarrierBatch& block) noexcept {
    return validate(block, ContractLocation::internal_device);
  }

  // Layout-dependent geometry and coefficient tensors and presence bits.
  // Internal carriers are CUDA arrays on one device; a host export uses pinned
  // arrays and cannot carry nested spectra.
  Status validate(const CarrierBatch& block, ContractLocation location) noexcept {
    if (location != ContractLocation::internal_device && location != ContractLocation::host_export)
      return failure(StatusCode::invalid_argument, "unknown carrier contract location");
    const Device payload_device =
        location == ContractLocation::internal_device ? Device::cuda : Device::host_pinned;
    if (location == ContractLocation::host_export && block.spectra)
      return failure(StatusCode::not_supported, "host export cannot materialize nested spectra");

    const CarrierBatchHeader& header = block.header;
    const CarrierArrays& a = block.arrays;  // short: its spelling is in error messages
    const Status device_status = same_device(a.anchor,
                                             {&a.entry_pos,
                                              &a.exit_pos,
                                              &a.internal_path,
                                              &a.velocity,
                                              &a.amplitude,
                                              &a.freq_table_id,
                                              &a.spectral_curve_id,
                                              &a.tec,
                                              &a.source_emission,
                                              &a.instance_id,
                                              &a.class_id,
                                              &a.bounce_order});
    if (!is_ok(device_status)) return device_status;

    Status status = contract(header.contract, kCarrierBatchId);
    if (!is_ok(status)) return status;
    if (header.layout > CarrierLayout::per_tx_channel ||
        header.freq_dep > FreqDep::component_curves || header.amp_form > AmpForm::projected ||
        header.end_of_block > 1 || header.n_tx < 0 || header.n_ch < 0 || header.n_carriers < 0 ||
        header.sub_batch < 0 || header.n_terms < 1 || header.n_terms > 4 ||
        (header.presence & ~(255u | kHasPathCorrection)) != 0 || (header.applied & ~15u) != 0 ||
        ((header.presence & kHasInternalPath) && (header.presence & kHasPathCorrection)))
      return failure(StatusCode::invalid_argument, "invalid carrier header");
    for (std::uint8_t value : header.reserved)
      if (value != 0) return failure(StatusCode::invalid_argument, "nonzero carrier reserved byte");

    // Projected coefficients already contain the TX and RX field gains.
    // Component curves add a Q axis without duplicating the path geometry.
    const bool independent = header.freq_dep == FreqDep::component_curves;
    const bool projected = header.amp_form == AmpForm::projected;
    constexpr std::uint32_t antenna_gains = kAppliedTxGain | kAppliedRxGain;
    if (projected && (header.applied & antenna_gains) != antenna_gains)
      return failure(StatusCode::invalid_argument, "projected coefficients require antenna gains");
    const int coefficient_count = projected ? header.n_pol : components(header.amp_form);
    if (coefficient_count == 0 || (!independent && header.n_terms != 1) ||
        (independent && !projected && header.n_terms != coefficient_count) ||
        independent != ((header.presence & kHasSpectralCurves) != 0) ||
        (header.freq_dep == FreqDep::power_law && header.alpha_den == 0) ||
        (header.freq_dep == FreqDep::table && (header.presence & kHasFreqTableId) == 0) ||
        (header.freq_dep == FreqDep::dispersive && (header.presence & kHasTec) == 0))
      return failure(StatusCode::invalid_argument, "invalid carrier spectral form");

    if (a.anchor.rank == 1) {
      CURF_EXPECT(a.anchor, DType::f64, payload_device, 3);
    } else {
      CURF_EXPECT(a.anchor, DType::f64, payload_device, header.n_tx, 3);
    }

    // Every carrier field has shape [T?, Ch?, C, tail1?, tail2?], with the
    // leading axes set by the layout and zero tails omitted.
    auto carrier_shape =
        [&](const TensorView& view, DType dtype, int tail1, int tail2, const char* name) noexcept {
          std::int64_t expected_shape[5]{};
          std::size_t rank = 0;
          if (header.layout != CarrierLayout::static_c) expected_shape[rank++] = header.n_tx;
          if (header.layout == CarrierLayout::per_tx_channel) expected_shape[rank++] = header.n_ch;
          expected_shape[rank++] = header.n_carriers;
          if (tail1 != 0) expected_shape[rank++] = tail1;
          if (tail2 != 0) expected_shape[rank++] = tail2;

          if (view.rank != rank || view.dtype != dtype || view.device != payload_device ||
              view.device_id != a.anchor.device_id)
            return failure(StatusCode::invalid_argument, name);
          for (std::size_t i = 0; i < rank; ++i)
            if (view.shape[i] != expected_shape[i])
              return failure(StatusCode::invalid_argument, name);
          return dense_metadata(view);
        };
#define CURF_CARRIER(field, dtype, tail1, tail2)                                   \
  do {                                                                             \
    const Status field_status = carrier_shape(field, dtype, tail1, tail2, #field); \
    if (!is_ok(field_status)) return field_status;                                 \
  } while (false)

    if (a.entry_pos.dtype != DType::f32 && a.entry_pos.dtype != DType::f64)
      return failure(StatusCode::invalid_argument, "carrier position dtype must be f32 or f64");
    CURF_CARRIER(a.entry_pos, a.entry_pos.dtype, 3, 0);
    CURF_CARRIER(a.amplitude,
                 DType::c64,
                 independent && projected ? header.n_terms : coefficient_count,
                 independent && projected ? header.n_pol : 0);

    if ((header.presence & kHasExitPos) != 0) {
      CURF_CARRIER(a.exit_pos, a.entry_pos.dtype, 3, 0);
    } else {
      CURF_ABSENT(a.exit_pos);
    }

    if ((header.presence & (kHasInternalPath | kHasPathCorrection)) != 0) {
      CURF_CARRIER(a.internal_path, DType::f32, 0, 0);
    } else {
      CURF_ABSENT(a.internal_path);
    }

    if ((header.presence & kHasVelocity) != 0) {
      if (a.velocity.dtype != DType::f32 && a.velocity.dtype != DType::f64)
        return failure(StatusCode::invalid_argument, "carrier velocity dtype must be f32 or f64");
      CURF_CARRIER(a.velocity, a.velocity.dtype, 3, 0);
    } else {
      CURF_ABSENT(a.velocity);
    }

    if (independent) {
      CURF_CARRIER(a.spectral_curve_id, DType::u32, header.n_terms, 0);
      if (block.spectra == nullptr)
        return failure(StatusCode::invalid_argument, "missing spectral store");
      if (header.n_carriers != 0 && block.spectra->curve_count == 0)
        return failure(StatusCode::invalid_argument, "nonempty carriers need spectral curves");
    } else {
      CURF_ABSENT(a.spectral_curve_id);
    }

    if ((header.presence & kHasFreqTableId) != 0) {
      CURF_EXPECT(a.freq_table_id, DType::u16, payload_device, header.n_carriers);
    } else {
      CURF_ABSENT(a.freq_table_id);
    }

    if (independent || header.freq_dep == FreqDep::table) {
      if (block.spectra == nullptr)
        return failure(StatusCode::invalid_argument, "missing spectral store");
      status = validate(*block.spectra);
      if (!is_ok(status)) return status;
      if (header.freq_dep == FreqDep::table && block.spectra->table_bank_count != 1)
        return failure(StatusCode::invalid_argument, "common tables require exactly one bank");
      for (std::int32_t i = 0; i < block.spectra->table_bank_count; ++i)
        if (block.spectra->tables[i].gain.device_id != a.anchor.device_id)
          return failure(StatusCode::invalid_argument,
                         "spectral tables differ from carrier device");
    }

    if ((header.presence & kHasTec) != 0) {
      CURF_EXPECT(a.tec, DType::f32, payload_device, header.n_carriers);
    } else {
      CURF_ABSENT(a.tec);
    }

    if ((header.presence & kHasSourceEmission) != 0) {
      CURF_EXPECT(a.source_emission, DType::i64, payload_device, header.n_carriers);
    } else {
      CURF_ABSENT(a.source_emission);
    }

    if ((header.presence & kHasLabels) != 0) {
      CURF_EXPECT(a.instance_id, DType::i64, payload_device, header.n_carriers);
      CURF_EXPECT(a.class_id, DType::u16, payload_device, header.n_carriers);
      CURF_EXPECT(a.bounce_order, DType::u8, payload_device, header.n_carriers);
    } else {
      CURF_ABSENT(a.instance_id);
      CURF_ABSENT(a.class_id);
      CURF_ABSENT(a.bounce_order);
    }
#undef CURF_CARRIER
    return success();
  }

  Status validate(const PulseBlock& block) noexcept {
    return validate(block, ContractLocation::internal_device);
  }

  // Pinned transmission/window rows and the derived caches, checked
  // separately. Matching structure does not prove the cache values equal the
  Status validate(const PulseBlock& block, ContractLocation location) noexcept {
    if (location != ContractLocation::internal_device && location != ContractLocation::host_export)
      return failure(StatusCode::invalid_argument, "unknown pulse contract location");
    const Device payload_device =
        location == ContractLocation::internal_device ? Device::cuda : Device::host_pinned;
    const Status status = validate(block.header, kPulseBlockId);
    if (!is_ok(status)) return status;

    const std::int32_t tx_count = block.header.tx_count;
    const std::int32_t window_count = block.header.window_count;
    const std::uint32_t presence = block.header.presence;
    if ((presence & ~15u) != 0 || block.tx.count != tx_count)
      return failure(StatusCode::invalid_argument, "invalid pulse presence or transmission count");

    // Host transmission and window rows.
    const TransmitSlice& tx = block.tx;
    const Windows& win = block.windows;
    CURF_EXPECT(tx.transmission_id, DType::i64, Device::host_pinned, tx_count);
    CURF_EXPECT(tx.transmitter_id, DType::u32, Device::host_pinned, tx_count);
    CURF_EXPECT(tx.kind, DType::u8, Device::host_pinned, tx_count);
    CURF_EXPECT(tx.TxTime, DType::f64, Device::host_pinned, tx_count);
    for (const TensorView* v : {&tx.TxPos, &tx.TxVel}) {
      CURF_EXPECT(*v, DType::f64, Device::host_pinned, tx_count, 3);
    }
    CURF_EXPECT(tx.TxAtt, DType::f64, Device::host_pinned, tx_count, 4);
    for (const TensorView* v : {&tx.tx_config_id,
                                &tx.waveform_id,
                                &tx.beam_cmd_id,
                                &tx.tx_pattern_id,
                                &tx.tx_phase_ref_id}) {
      CURF_EXPECT(*v, DType::u32, Device::host_pinned, tx_count);
    }
    CURF_EXPECT(tx.carrier_hz, DType::f64, Device::host_pinned, tx_count);
    CURF_EXPECT(tx.peak_power_w, DType::f32, Device::host_pinned, tx_count);
    if (!absent(tx.code_phase_cycles)) {
      CURF_EXPECT(tx.code_phase_cycles, DType::f64, Device::host_pinned, tx_count);
      CURF_EXPECT(block.device.code_phase_cycles, DType::f64, payload_device, tx_count);
      const auto* phase = static_cast<const double*>(tx.code_phase_cycles.data);
      for (std::int32_t row = 0; row < tx_count; ++row)
        if (!std::isfinite(phase[row]) || std::abs(phase[row]) > 0.5)
          return invalid("pulse DDM phase is outside the reduced cycle interval");
    } else {
      CURF_ABSENT(tx.code_phase_cycles);
      CURF_ABSENT(block.device.code_phase_cycles);
    }
    CURF_EXPECT(win.NominalTx, DType::i64, Device::host_pinned, window_count);
    for (const TensorView* v : {&win.RcvTime, &win.SC0, &win.SCSS}) {
      CURF_EXPECT(*v, DType::f64, Device::host_pinned, window_count);
    }
    for (const TensorView* v : {&win.RcvPos, &win.RcvVel}) {
      CURF_EXPECT(*v, DType::f64, Device::host_pinned, window_count, 3);
    }
    CURF_EXPECT(win.RcvAtt, DType::f64, Device::host_pinned, window_count, 4);
    for (const TensorView* v : {&win.RxBeamId, &win.RxPhaseRefId}) {
      CURF_EXPECT(*v, DType::u32, Device::host_pinned, window_count);
    }

    if ((presence & kHasNavError) != 0) {
      for (const TensorView* v : {&tx.TxPosReported, &tx.TxVelReported}) {
        CURF_EXPECT(*v, DType::f64, Device::host_pinned, tx_count, 3);
      }
      CURF_EXPECT(tx.TxAttReported, DType::f64, Device::host_pinned, tx_count, 4);
      for (const TensorView* v : {&block.windows_reported.RcvPos, &block.windows_reported.RcvVel}) {
        CURF_EXPECT(*v, DType::f64, Device::host_pinned, window_count, 3);
      }
      CURF_EXPECT(block.windows_reported.RcvAtt, DType::f64, Device::host_pinned, window_count, 4);
    } else {
      for (const TensorView* v : {&tx.TxPosReported,
                                  &tx.TxVelReported,
                                  &tx.TxAttReported,
                                  &block.windows_reported.RcvPos,
                                  &block.windows_reported.RcvVel,
                                  &block.windows_reported.RcvAtt}) {
        CURF_ABSENT(*v);
      }
    }

    const WindowSar& sar = block.sar;
    if ((presence & kHasSarGroup) != 0) {
      CURF_EXPECT(sar.SRPPos, DType::f64, Device::host_pinned, window_count, 3);
      for (const TensorView* v :
           {&sar.aFDOP, &sar.aFRR1, &sar.aFRR2, &sar.TOA1, &sar.TOA2, &sar.TDTropoSRP}) {
        CURF_EXPECT(*v, DType::f64, Device::host_pinned, window_count);
      }
      if (!absent(sar.SIGNAL)) {
        CURF_EXPECT(sar.SIGNAL, DType::i32, Device::host_pinned, window_count);
      }
    } else {
      Status absent_status = success();
      for_each_view(sar, [&](const TensorView& view) {
        if (is_ok(absent_status)) absent_status = absent_field(view, "*v");
      });
      if (!is_ok(absent_status)) return absent_status;
    }

    if ((presence & kHasAmpSF) != 0) {
      CURF_EXPECT(win.AmpSF, DType::f64, Device::host_pinned, window_count);
    } else {
      CURF_ABSENT(win.AmpSF);
    }

    // Channel descriptors are host POD byte rows, read with memcpy so the table
    // needs no ChannelInfo alignment. Polarization references are checked
    // before any device-cache consumer uses them.
    CURF_EXPECT(block.channels,
                DType::u8,
                Device::host_pinned,
                block.channels.shape[0],
                sizeof(ChannelInfo));
    CURF_EXPECT(block.pol_channels,
                DType::u8,
                Device::host_pinned,
                block.pol_channels.shape[0],
                sizeof(PolChannelInfo));
    const auto* channel_bytes = static_cast<const unsigned char*>(block.channels.data);
    for (std::int64_t i = 0; i < block.channels.shape[0]; ++i) {
      ChannelInfo channel{};
      std::memcpy(&channel, channel_bytes + i * sizeof(ChannelInfo), sizeof(channel));
      if (channel.pol_channel >= static_cast<std::uint64_t>(block.pol_channels.shape[0]))
        return failure(StatusCode::invalid_argument, "channel polarization index out of range");
    }
    const auto* polarization_bytes = static_cast<const unsigned char*>(block.pol_channels.data);
    for (std::int64_t i = 0; i < block.pol_channels.shape[0]; ++i) {
      PolChannelInfo polarization{};
      std::memcpy(&polarization,
                  polarization_bytes + i * sizeof(PolChannelInfo),
                  sizeof(polarization));
      if (polarization.reserved != 0)
        return failure(StatusCode::invalid_argument, "nonzero polarization reserved field");
    }

    // The optional transmit antenna table: when present, every transmission's
    // tx_config_id is one of its rows.
    if (!absent(block.tx_antennas)) {
      CURF_EXPECT(block.tx_antennas,
                  DType::u8,
                  Device::host_pinned,
                  block.tx_antennas.shape[0],
                  sizeof(TxAntennaInfo));
      if (block.tx_antennas.shape[0] < 1)
        return failure(StatusCode::invalid_argument, "transmit antenna table is empty");
      const auto* antenna_ids = static_cast<const std::uint32_t*>(tx.tx_config_id.data);
      for (std::int32_t i = 0; i < tx_count; ++i)
        if (antenna_ids[i] >= static_cast<std::uint64_t>(block.tx_antennas.shape[0]))
          return failure(StatusCode::invalid_argument,
                         "transmission tx_config_id is outside the transmit antenna table");
    }

    if (tx.code_phase_cycles.rank) {
      const std::int64_t group = transmitters_per_ramp(block);
      if (tx_count % group != 0) return invalid("pulse splits a DDM emission group");
      const auto* nominal = static_cast<const std::int64_t*>(win.NominalTx.data);
      for (std::int32_t row = 0; row < window_count; ++row)
        if (nominal[row] < 0 || nominal[row] % group != 0)
          return invalid("pulse nominal DDM emission must identify TX zero");
    }

    // Device caches keep independent [T] and [W] axes. Absent optional fields
    // are skipped by the device-ID comparison and checked against presence.
    const PulseBlockDevice& dev = block.device;
    const Status device_status = same_device(dev.anchor,
                                             {&dev.transmission_id,
                                              &dev.tx_time,
                                              &dev.tx_pos,
                                              &dev.tx_vel,
                                              &dev.tx_att,
                                              &dev.carrier_hz,
                                              &dev.waveform_id,
                                              &dev.beam_cmd_id,
                                              &dev.tx_pattern_id,
                                              &dev.tx_phase_ref_id,
                                              &dev.code_phase_cycles,
                                              &dev.peak_power_w,
                                              &dev.nominal_tx,
                                              &dev.rcv_time,
                                              &dev.rcv_pos,
                                              &dev.rcv_vel,
                                              &dev.rcv_att,
                                              &dev.rx_phase_ref_id,
                                              &dev.sc0,
                                              &dev.scss,
                                              &dev.srp,
                                              &dev.blank_begin,
                                              &dev.blank_end,
                                              &dev.rx_phase_center});
    if (!is_ok(device_status)) return device_status;
    CURF_EXPECT(dev.anchor, DType::f64, payload_device, 3);
    CURF_EXPECT(dev.transmission_id, DType::i64, payload_device, tx_count);
    for (const TensorView* v : {&dev.tx_time, &dev.carrier_hz}) {
      CURF_EXPECT(*v, DType::f64, payload_device, tx_count);
    }
    CURF_EXPECT(dev.tx_pos, DType::f64, payload_device, tx_count, 3);
    CURF_EXPECT(dev.tx_vel, DType::f32, payload_device, tx_count, 3);
    CURF_EXPECT(dev.tx_att, DType::f32, payload_device, tx_count, 4);
    for (const TensorView* v :
         {&dev.waveform_id, &dev.beam_cmd_id, &dev.tx_pattern_id, &dev.tx_phase_ref_id}) {
      CURF_EXPECT(*v, DType::u32, payload_device, tx_count);
    }
    CURF_EXPECT(dev.peak_power_w, DType::f32, payload_device, tx_count);
    CURF_EXPECT(dev.nominal_tx, DType::i32, payload_device, window_count);
    for (const TensorView* v : {&dev.rcv_time, &dev.sc0, &dev.scss}) {
      CURF_EXPECT(*v, DType::f64, payload_device, window_count);
    }
    CURF_EXPECT(dev.rcv_pos, DType::f64, payload_device, window_count, 3);
    CURF_EXPECT(dev.rcv_vel, DType::f32, payload_device, window_count, 3);
    CURF_EXPECT(dev.rcv_att, DType::f32, payload_device, window_count, 4);
    CURF_EXPECT(dev.rx_phase_ref_id, DType::u32, payload_device, window_count);

    if ((presence & kHasSarGroup) != 0) {
      if (dev.srp.dtype != DType::f32 && dev.srp.dtype != DType::f64)
        return failure(StatusCode::invalid_argument,
                       "SAR reference point dtype must be f32 or f64");
      CURF_EXPECT(dev.srp, dev.srp.dtype, payload_device, window_count, 3);
    } else {
      CURF_ABSENT(dev.srp);
    }

    if ((presence & kHasBlanking) != 0) {
      if (win.BlankBegin.rank != 2)
        return failure(StatusCode::invalid_argument, "invalid blanking rank");
      const std::int64_t interval_count = win.BlankBegin.shape[1];
      for (const TensorView* v : {&win.BlankBegin, &win.BlankEnd}) {
        CURF_EXPECT(*v, DType::f64, Device::host_pinned, window_count, interval_count);
      }
      for (const TensorView* v : {&dev.blank_begin, &dev.blank_end}) {
        CURF_EXPECT(*v, DType::f64, payload_device, window_count, interval_count);
      }
    } else {
      CURF_ABSENT(win.BlankBegin);
      CURF_ABSENT(win.BlankEnd);
      CURF_ABSENT(dev.blank_begin);
      CURF_ABSENT(dev.blank_end);
    }

    if (!absent(dev.rx_phase_center)) {
      CURF_EXPECT(dev.rx_phase_center,
                  DType::f32,
                  payload_device,
                  block.channels.shape[0],
                  window_count,
                  3);
    }
    return success();
  }

  // Each truth group is either entirely absent (keyed by its first field) or
  // fully present in host memory with consistent row counts.
  Status validate(const TruthRecord& block) noexcept {
    const Status status = validate(block.header, kTruthRecordId);
    if (!is_ok(status)) return status;

    const InstanceTrack& tracks = block.tracks;
    if (absent(tracks.instance_id)) {
      for (const TensorView* v :
           {&tracks.class_id, &tracks.time, &tracks.position, &tracks.velocity}) {
        CURF_ABSENT(*v);
      }
    } else {
      if (tracks.instance_id.rank != 1 || tracks.time.rank != 2)
        return failure(StatusCode::invalid_argument, "invalid track rank");
      const std::int64_t track_count = tracks.instance_id.shape[0];
      const std::int64_t sample_count = tracks.time.shape[1];
      CURF_HOST(tracks.instance_id, DType::i64, track_count);
      CURF_HOST(tracks.class_id, DType::u16, track_count);
      CURF_HOST(tracks.time, DType::f64, track_count, sample_count);
      CURF_HOST(tracks.position, DType::f64, track_count, sample_count, 3);
      CURF_HOST(tracks.velocity, DType::f64, track_count, sample_count, 3);
    }

    const EnergyTable& energy = block.energy;
    if (absent(energy.instance_id)) {
      for (const TensorView* v :
           {&energy.mechanism_id, &energy.bounce_order, &energy.external_rf_id, &energy.energy_j}) {
        CURF_ABSENT(*v);
      }
    } else {
      if (energy.instance_id.rank != 1)
        return failure(StatusCode::invalid_argument, "invalid energy rank");
      const std::int64_t row_count = energy.instance_id.shape[0];
      CURF_HOST(energy.instance_id, DType::i64, row_count);
      CURF_HOST(energy.mechanism_id, DType::u32, row_count);
      CURF_HOST(energy.bounce_order, DType::u8, row_count);
      CURF_HOST(energy.external_rf_id, DType::i64, row_count);
      CURF_HOST(energy.energy_j, DType::f64, row_count);
    }

    const PointTargetTruth& points = block.point_targets;
    if (absent(points.instance_id)) {
      for (const TensorView* v : {&points.window_index,
                                  &points.range_m,
                                  &points.doppler_hz,
                                  &points.azimuth_rad,
                                  &points.elevation_rad,
                                  &points.signal_power_w,
                                  &points.tx_range_m,
                                  &points.rx_range_m,
                                  &points.bistatic_angle_rad,
                                  &points.rcs_sqm}) {
        CURF_ABSENT(*v);
      }
    } else {
      if (points.instance_id.rank != 1)
        return failure(StatusCode::invalid_argument, "invalid point truth rank");
      const std::int64_t row_count = points.instance_id.shape[0];
      CURF_HOST(points.instance_id, DType::i64, row_count);
      CURF_HOST(points.window_index, DType::i64, row_count);
      for (const TensorView* v : {&points.range_m,
                                  &points.doppler_hz,
                                  &points.azimuth_rad,
                                  &points.elevation_rad,
                                  &points.signal_power_w,
                                  &points.tx_range_m,
                                  &points.rx_range_m,
                                  &points.bistatic_angle_rad,
                                  &points.rcs_sqm}) {
        CURF_HOST(*v, DType::f64, row_count);
      }
    }

    const Provenance& provenance = block.provenance;
    if (absent(provenance.plugin_names)) {
      CURF_ABSENT(provenance.plugin_versions);
      CURF_ABSENT(provenance.plugin_sha256);
    } else {
      if (provenance.plugin_names.rank != 2)
        return failure(StatusCode::invalid_argument, "invalid plugin provenance rank");
      const std::int64_t plugin_count = provenance.plugin_names.shape[0];
      CURF_HOST(provenance.plugin_names, DType::u8, plugin_count, 64);
      CURF_HOST(provenance.plugin_versions, DType::u8, plugin_count, 32);
      CURF_HOST(provenance.plugin_sha256, DType::u8, plugin_count, 32);
    }
    if (!absent(provenance.rng_namespaces)) {
      if (provenance.rng_namespaces.rank != 1)
        return failure(StatusCode::invalid_argument, "invalid RNG provenance rank");
      CURF_HOST(provenance.rng_namespaces, DType::u64, provenance.rng_namespaces.shape[0]);
    }
    return success();
  }

  Status validate(const SceneSnapshot& scene) noexcept {
    const Status status = contract(scene.contract, kSceneSnapshotId);
    if (!is_ok(status)) return status;

    if (std::memchr(scene.frame.crs, '\0', sizeof(scene.frame.crs)) == nullptr)
      return failure(StatusCode::invalid_argument, "unterminated scene CRS");
    for (std::size_t i = 0; i < 3; ++i)
      if (!std::isfinite(scene.frame.reference_anchor[i]) ||
          !std::isfinite(scene.frame.recenter_origin[i]))
        return failure(StatusCode::invalid_argument, "nonfinite scene frame origin");

    const InstanceTable& instances = scene.instances;
    if (instances.instance_id.rank != 1 || scene.clouds.rank != 2)
      return failure(StatusCode::invalid_argument, "invalid scene descriptor rank");
    const std::int64_t instance_count = instances.instance_id.shape[0];
    CURF_HOST(instances.instance_id, DType::i64, instance_count);
    CURF_HOST(instances.class_id, DType::u16, instance_count);
    CURF_HOST(instances.kinematics_entity, DType::u64, instance_count);
    CURF_HOST(instances.pose, DType::f64, instance_count, 4, 4);

    // Cloud descriptors are host POD byte rows, read with memcpy.
    CURF_HOST(scene.clouds, DType::u8, scene.clouds.shape[0], sizeof(ScattererCloud));
    for (std::int64_t i = 0; i < scene.clouds.shape[0]; ++i) {
      ScattererCloud cloud{};
      std::memcpy(&cloud,
                  static_cast<const unsigned char*>(scene.clouds.data) +
                      static_cast<std::size_t>(i) * sizeof(cloud),
                  sizeof(cloud));
      const int coefficient_count = components(cloud.reflectivity_form);
      if (coefficient_count == 0 || cloud.position.rank != 2)
        return failure(StatusCode::invalid_argument, "invalid cloud reflectivity form or rank");

      const Status device_status = same_device(cloud.anchor,
                                               {&cloud.position,
                                                &cloud.normal,
                                                &cloud.area_m2,
                                                &cloud.reflectivity,
                                                &cloud.class_id,
                                                &cloud.material_id,
                                                &cloud.instance_id});
      if (!is_ok(device_status)) return device_status;

      const std::int64_t count = cloud.position.shape[0];
      CURF_EXPECT(cloud.anchor, DType::f64, Device::cuda, 3);
      CURF_EXPECT(cloud.position, DType::f32, Device::cuda, count, 3);
      CURF_EXPECT(cloud.normal, DType::f32, Device::cuda, count, 3);
      CURF_EXPECT(cloud.area_m2, DType::f32, Device::cuda, count);
      CURF_EXPECT(cloud.reflectivity, DType::c64, Device::cuda, count, coefficient_count);
      CURF_EXPECT(cloud.class_id, DType::u16, Device::cuda, count);
      CURF_EXPECT(cloud.material_id, DType::u16, Device::cuda, count);
      CURF_EXPECT(cloud.instance_id, DType::i64, Device::cuda, count);
    }

    if (!absent(scene.materials)) {
      if (scene.materials.rank != 2 || scene.materials.shape[1] <= 0)
        return failure(StatusCode::invalid_argument, "invalid material byte rows");
      CURF_HOST(scene.materials, DType::u8, scene.materials.shape[0], scene.materials.shape[1]);
    }
    return success();
  }
#undef CURF_HOST
#undef CURF_EXPECT
#undef CURF_ABSENT
}  // namespace curf
