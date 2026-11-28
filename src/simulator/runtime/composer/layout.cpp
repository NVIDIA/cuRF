// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Byte layouts of the SDK contract PODs that the composer can address by
// field name. Capacity and host-copy entries in authored YAML name a
// TensorView field ("tx_TxTime", "data", ...); these tables map each name to
// its byte offset inside the outer contract struct.
#include <array>

#include "internal.hpp"

namespace curf::composer_detail {
  namespace {
    constexpr Field kPulseFields[] = {
        {"tx_transmission_id", offsetof(PulseBlock, tx) + offsetof(TransmitSlice, transmission_id)},
        {"tx_transmitter_id", offsetof(PulseBlock, tx) + offsetof(TransmitSlice, transmitter_id)},
        {"tx_kind", offsetof(PulseBlock, tx) + offsetof(TransmitSlice, kind)},
        {"tx_TxTime", offsetof(PulseBlock, tx) + offsetof(TransmitSlice, TxTime)},
        {"tx_TxPos", offsetof(PulseBlock, tx) + offsetof(TransmitSlice, TxPos)},
        {"tx_TxVel", offsetof(PulseBlock, tx) + offsetof(TransmitSlice, TxVel)},
        {"tx_TxAtt", offsetof(PulseBlock, tx) + offsetof(TransmitSlice, TxAtt)},
        {"tx_tx_config_id", offsetof(PulseBlock, tx) + offsetof(TransmitSlice, tx_config_id)},
        {"tx_waveform_id", offsetof(PulseBlock, tx) + offsetof(TransmitSlice, waveform_id)},
        {"tx_beam_cmd_id", offsetof(PulseBlock, tx) + offsetof(TransmitSlice, beam_cmd_id)},
        {"tx_tx_pattern_id", offsetof(PulseBlock, tx) + offsetof(TransmitSlice, tx_pattern_id)},
        {"tx_tx_phase_ref_id", offsetof(PulseBlock, tx) + offsetof(TransmitSlice, tx_phase_ref_id)},
        {"tx_carrier_hz", offsetof(PulseBlock, tx) + offsetof(TransmitSlice, carrier_hz)},
        {"tx_peak_power_w", offsetof(PulseBlock, tx) + offsetof(TransmitSlice, peak_power_w)},
        {"tx_code_phase_cycles", offsetof(PulseBlock, tx.code_phase_cycles)},
        {"tx_TxPosReported", offsetof(PulseBlock, tx) + offsetof(TransmitSlice, TxPosReported)},
        {"tx_TxVelReported", offsetof(PulseBlock, tx) + offsetof(TransmitSlice, TxVelReported)},
        {"tx_TxAttReported", offsetof(PulseBlock, tx) + offsetof(TransmitSlice, TxAttReported)},
        {"windows_NominalTx", offsetof(PulseBlock, windows) + offsetof(Windows, NominalTx)},
        {"windows_RcvTime", offsetof(PulseBlock, windows) + offsetof(Windows, RcvTime)},
        {"windows_RcvPos", offsetof(PulseBlock, windows) + offsetof(Windows, RcvPos)},
        {"windows_RcvVel", offsetof(PulseBlock, windows) + offsetof(Windows, RcvVel)},
        {"windows_RcvAtt", offsetof(PulseBlock, windows) + offsetof(Windows, RcvAtt)},
        {"windows_SC0", offsetof(PulseBlock, windows) + offsetof(Windows, SC0)},
        {"windows_SCSS", offsetof(PulseBlock, windows) + offsetof(Windows, SCSS)},
        {"windows_RxBeamId", offsetof(PulseBlock, windows) + offsetof(Windows, RxBeamId)},
        {"windows_RxPhaseRefId", offsetof(PulseBlock, windows) + offsetof(Windows, RxPhaseRefId)},
        {"windows_AmpSF", offsetof(PulseBlock, windows) + offsetof(Windows, AmpSF)},
        {"windows_BlankBegin", offsetof(PulseBlock, windows) + offsetof(Windows, BlankBegin)},
        {"windows_BlankEnd", offsetof(PulseBlock, windows) + offsetof(Windows, BlankEnd)},
        {"windows_reported_RcvPos",
         offsetof(PulseBlock, windows_reported) + offsetof(WindowsReported, RcvPos)},
        {"windows_reported_RcvVel",
         offsetof(PulseBlock, windows_reported) + offsetof(WindowsReported, RcvVel)},
        {"windows_reported_RcvAtt",
         offsetof(PulseBlock, windows_reported) + offsetof(WindowsReported, RcvAtt)},
        {"sar_SRPPos", offsetof(PulseBlock, sar) + offsetof(WindowSar, SRPPos)},
        {"sar_aFDOP", offsetof(PulseBlock, sar) + offsetof(WindowSar, aFDOP)},
        {"sar_aFRR1", offsetof(PulseBlock, sar) + offsetof(WindowSar, aFRR1)},
        {"sar_aFRR2", offsetof(PulseBlock, sar) + offsetof(WindowSar, aFRR2)},
        {"sar_TOA1", offsetof(PulseBlock, sar) + offsetof(WindowSar, TOA1)},
        {"sar_TOA2", offsetof(PulseBlock, sar) + offsetof(WindowSar, TOA2)},
        {"sar_TDTropoSRP", offsetof(PulseBlock, sar) + offsetof(WindowSar, TDTropoSRP)},
        {"sar_SIGNAL", offsetof(PulseBlock, sar) + offsetof(WindowSar, SIGNAL)},
        {"device_anchor", offsetof(PulseBlock, device) + offsetof(PulseBlockDevice, anchor)},
        {"device_transmission_id",
         offsetof(PulseBlock, device) + offsetof(PulseBlockDevice, transmission_id)},
        {"device_tx_time", offsetof(PulseBlock, device) + offsetof(PulseBlockDevice, tx_time)},
        {"device_tx_pos", offsetof(PulseBlock, device) + offsetof(PulseBlockDevice, tx_pos)},
        {"device_tx_vel", offsetof(PulseBlock, device) + offsetof(PulseBlockDevice, tx_vel)},
        {"device_tx_att", offsetof(PulseBlock, device) + offsetof(PulseBlockDevice, tx_att)},
        {"device_carrier_hz",
         offsetof(PulseBlock, device) + offsetof(PulseBlockDevice, carrier_hz)},
        {"device_waveform_id",
         offsetof(PulseBlock, device) + offsetof(PulseBlockDevice, waveform_id)},
        {"device_beam_cmd_id",
         offsetof(PulseBlock, device) + offsetof(PulseBlockDevice, beam_cmd_id)},
        {"device_tx_pattern_id",
         offsetof(PulseBlock, device) + offsetof(PulseBlockDevice, tx_pattern_id)},
        {"device_tx_phase_ref_id",
         offsetof(PulseBlock, device) + offsetof(PulseBlockDevice, tx_phase_ref_id)},
        {"device_code_phase_cycles", offsetof(PulseBlock, device.code_phase_cycles)},
        {"device_peak_power_w",
         offsetof(PulseBlock, device) + offsetof(PulseBlockDevice, peak_power_w)},
        {"device_nominal_tx",
         offsetof(PulseBlock, device) + offsetof(PulseBlockDevice, nominal_tx)},
        {"device_rcv_time", offsetof(PulseBlock, device) + offsetof(PulseBlockDevice, rcv_time)},
        {"device_rcv_pos", offsetof(PulseBlock, device) + offsetof(PulseBlockDevice, rcv_pos)},
        {"device_rcv_vel", offsetof(PulseBlock, device) + offsetof(PulseBlockDevice, rcv_vel)},
        {"device_rcv_att", offsetof(PulseBlock, device) + offsetof(PulseBlockDevice, rcv_att)},
        {"device_rx_phase_ref_id",
         offsetof(PulseBlock, device) + offsetof(PulseBlockDevice, rx_phase_ref_id)},
        {"device_sc0", offsetof(PulseBlock, device) + offsetof(PulseBlockDevice, sc0)},
        {"device_scss", offsetof(PulseBlock, device) + offsetof(PulseBlockDevice, scss)},
        {"device_srp", offsetof(PulseBlock, device) + offsetof(PulseBlockDevice, srp)},
        {"device_blank_begin",
         offsetof(PulseBlock, device) + offsetof(PulseBlockDevice, blank_begin)},
        {"device_blank_end", offsetof(PulseBlock, device) + offsetof(PulseBlockDevice, blank_end)},
        {"device_rx_phase_center",
         offsetof(PulseBlock, device) + offsetof(PulseBlockDevice, rx_phase_center)},
        {"channels", offsetof(PulseBlock, channels)},
        {"pol_channels", offsetof(PulseBlock, pol_channels)},
        {"tx_antennas", offsetof(PulseBlock, tx_antennas)},
    };

    constexpr Field kCarrierFields[] = {
        {"arrays_anchor", offsetof(CarrierBatch, arrays) + offsetof(CarrierArrays, anchor)},
        {"arrays_entry_pos", offsetof(CarrierBatch, arrays) + offsetof(CarrierArrays, entry_pos)},
        {"arrays_exit_pos", offsetof(CarrierBatch, arrays) + offsetof(CarrierArrays, exit_pos)},
        {"arrays_internal_path",
         offsetof(CarrierBatch, arrays) + offsetof(CarrierArrays, internal_path)},
        {"arrays_velocity", offsetof(CarrierBatch, arrays) + offsetof(CarrierArrays, velocity)},
        {"arrays_amplitude", offsetof(CarrierBatch, arrays) + offsetof(CarrierArrays, amplitude)},
        {"arrays_freq_table_id",
         offsetof(CarrierBatch, arrays) + offsetof(CarrierArrays, freq_table_id)},
        {"arrays_spectral_curve_id",
         offsetof(CarrierBatch, arrays) + offsetof(CarrierArrays, spectral_curve_id)},
        {"arrays_tec", offsetof(CarrierBatch, arrays) + offsetof(CarrierArrays, tec)},
        {"arrays_source_emission",
         offsetof(CarrierBatch, arrays) + offsetof(CarrierArrays, source_emission)},
        {"arrays_instance_id",
         offsetof(CarrierBatch, arrays) + offsetof(CarrierArrays, instance_id)},
        {"arrays_class_id", offsetof(CarrierBatch, arrays) + offsetof(CarrierArrays, class_id)},
        {"arrays_bounce_order",
         offsetof(CarrierBatch, arrays) + offsetof(CarrierArrays, bounce_order)},
    };

    constexpr Field kSignalFields[] = {
        {"data", offsetof(SignalBlock, data)},
    };

    constexpr Field kRasterFields[] = {
        {"data", offsetof(ComplexRasterBlock, data)},
        {"axis_x", offsetof(ComplexRasterBlock, axis_x) + offsetof(RasterAxis, values)},
        {"axis_y", offsetof(ComplexRasterBlock, axis_y) + offsetof(RasterAxis, values)},
        {"source_window_index", offsetof(ComplexRasterBlock, source_window_index)},
        {"source_transmission_id", offsetof(ComplexRasterBlock, source_transmission_id)},
        {"source_time_s", offsetof(ComplexRasterBlock, source_time_s)},
        {"source_srp", offsetof(ComplexRasterBlock, source_srp)},
        {"window_x", offsetof(ComplexRasterBlock, window_x)},
        {"window_y", offsetof(ComplexRasterBlock, window_y)},
    };

    constexpr Field kTruthFields[] = {
        {"tracks_instance_id",
         offsetof(TruthRecord, tracks) + offsetof(InstanceTrack, instance_id)},
        {"tracks_class_id", offsetof(TruthRecord, tracks) + offsetof(InstanceTrack, class_id)},
        {"tracks_time", offsetof(TruthRecord, tracks) + offsetof(InstanceTrack, time)},
        {"tracks_position", offsetof(TruthRecord, tracks) + offsetof(InstanceTrack, position)},
        {"tracks_velocity", offsetof(TruthRecord, tracks) + offsetof(InstanceTrack, velocity)},
        {"energy_instance_id", offsetof(TruthRecord, energy) + offsetof(EnergyTable, instance_id)},
        {"energy_mechanism_id",
         offsetof(TruthRecord, energy) + offsetof(EnergyTable, mechanism_id)},
        {"energy_bounce_order",
         offsetof(TruthRecord, energy) + offsetof(EnergyTable, bounce_order)},
        {"energy_external_rf_id",
         offsetof(TruthRecord, energy) + offsetof(EnergyTable, external_rf_id)},
        {"energy_energy_j", offsetof(TruthRecord, energy) + offsetof(EnergyTable, energy_j)},
        {"point_targets_instance_id",
         offsetof(TruthRecord, point_targets) + offsetof(PointTargetTruth, instance_id)},
        {"point_targets_window_index",
         offsetof(TruthRecord, point_targets) + offsetof(PointTargetTruth, window_index)},
        {"point_targets_range_m",
         offsetof(TruthRecord, point_targets) + offsetof(PointTargetTruth, range_m)},
        {"point_targets_doppler_hz",
         offsetof(TruthRecord, point_targets) + offsetof(PointTargetTruth, doppler_hz)},
        {"point_targets_azimuth_rad",
         offsetof(TruthRecord, point_targets) + offsetof(PointTargetTruth, azimuth_rad)},
        {"point_targets_elevation_rad",
         offsetof(TruthRecord, point_targets) + offsetof(PointTargetTruth, elevation_rad)},
        {"point_targets_signal_power_w",
         offsetof(TruthRecord, point_targets) + offsetof(PointTargetTruth, signal_power_w)},
        {"point_targets_tx_range_m",
         offsetof(TruthRecord, point_targets) + offsetof(PointTargetTruth, tx_range_m)},
        {"point_targets_rx_range_m",
         offsetof(TruthRecord, point_targets) + offsetof(PointTargetTruth, rx_range_m)},
        {"point_targets_bistatic_angle_rad",
         offsetof(TruthRecord, point_targets) + offsetof(PointTargetTruth, bistatic_angle_rad)},
        {"point_targets_rcs_sqm",
         offsetof(TruthRecord, point_targets) + offsetof(PointTargetTruth, rcs_sqm)},
        {"provenance_plugin_names",
         offsetof(TruthRecord, provenance) + offsetof(Provenance, plugin_names)},
        {"provenance_plugin_versions",
         offsetof(TruthRecord, provenance) + offsetof(Provenance, plugin_versions)},
        {"provenance_plugin_sha256",
         offsetof(TruthRecord, provenance) + offsetof(Provenance, plugin_sha256)},
        {"provenance_rng_namespaces",
         offsetof(TruthRecord, provenance) + offsetof(Provenance, rng_namespaces)},
    };

    constexpr Field kSceneFields[] = {
        {"instances_instance_id",
         offsetof(SceneSnapshot, instances) + offsetof(InstanceTable, instance_id)},
        {"instances_class_id",
         offsetof(SceneSnapshot, instances) + offsetof(InstanceTable, class_id)},
        {"instances_kinematics_entity",
         offsetof(SceneSnapshot, instances) + offsetof(InstanceTable, kinematics_entity)},
        {"instances_pose", offsetof(SceneSnapshot, instances) + offsetof(InstanceTable, pose)},
        {"clouds", offsetof(SceneSnapshot, clouds)},
        {"materials", offsetof(SceneSnapshot, materials)},
    };

    constexpr Field kPulseArrayFields[] = {{"data", offsetof(PulseArrayBlock, data)}};

    constexpr Field kDetectionMapFields[] = {
        {"rdmap", offsetof(DetectionMapBlock, rdmap)},
        {"power", offsetof(DetectionMapBlock, power)},
        {"noise_estimate", offsetof(DetectionMapBlock, noise_estimate)},
        {"rdmap_detects", offsetof(DetectionMapBlock, rdmap_detects)}};

    constexpr Field kDetectionClustersFields[] = {
        {"samples", offsetof(DetectionClustersBlock, samples)},
        {"labels", offsetof(DetectionClustersBlock, labels)},
        {"weights", offsetof(DetectionClustersBlock, weights)},
        {"noise_estimate", offsetof(DetectionClustersBlock, noise_estimate)},
        {"phase", offsetof(DetectionClustersBlock, phase)},
        {"core_indices", offsetof(DetectionClustersBlock, core_indices)},
        {"physical_coordinates", offsetof(DetectionClustersBlock, physical_coordinates)}};

    constexpr Layout kLayouts[] = {
        {kPulseBlockId, sizeof(PulseBlock), kPulseFields, std::size(kPulseFields)},
        {kCarrierBatchId, sizeof(CarrierBatch), kCarrierFields, std::size(kCarrierFields)},
        {kSignalBlockId, sizeof(SignalBlock), kSignalFields, std::size(kSignalFields)},
        {kTruthRecordId, sizeof(TruthRecord), kTruthFields, std::size(kTruthFields)},
        {kSceneSnapshotId, sizeof(SceneSnapshot), kSceneFields, std::size(kSceneFields)},
        {kComplexRasterBlockId,
         sizeof(ComplexRasterBlock),
         kRasterFields,
         std::size(kRasterFields)},
        {kPulseArrayBlockId,
         sizeof(PulseArrayBlock),
         kPulseArrayFields,
         std::size(kPulseArrayFields)},
        {kDetectionMapBlockId,
         sizeof(DetectionMapBlock),
         kDetectionMapFields,
         std::size(kDetectionMapFields)},
        {kDetectionClustersBlockId,
         sizeof(DetectionClustersBlock),
         kDetectionClustersFields,
         std::size(kDetectionClustersFields)},
    };
  }  // namespace

  const Layout* layout(ContractId contract) noexcept {
    for (const Layout& candidate : kLayouts)
      if (contract == candidate.contract) return &candidate;
    return nullptr;
  }

  const Field& tensor_field(const Layout* description,
                            std::string_view name,
                            const std::string& path) {
    if (!description)
      reject(path, "named fields require a known exact contract layout", StatusCode::not_supported);

    for (std::size_t i = 0; i < description->count; ++i)
      if (name == description->fields[i].name) {
        const Field& field = description->fields[i];
        // The executor writes a whole aligned TensorView at this offset.
        if (field.offset > description->bytes ||
            sizeof(TensorView) > description->bytes - field.offset ||
            field.offset % alignof(TensorView))
          reject(path, "invalid SDK contract field layout", StatusCode::internal);
        return field;
      }
    reject(path, "unknown or pointer-referenced contract field", StatusCode::not_supported);
  }
}  // namespace curf::composer_detail
