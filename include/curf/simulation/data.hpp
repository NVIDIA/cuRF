// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <curf/block_header.hpp>
#include <curf/coordinates/axes.hpp>
#include <curf/core/types.hpp>
#include <iterator>
#include <limits>
#include <string_view>
#include <type_traits>

namespace curf {

  /** Source of a transmission row: a radar pulse or an External RF System emission. */
  enum class TxKind : std::uint8_t { radar_pulse, external_rf_iq, external_rf_echo };

  /**
   * The source transmissions one block needs, look-back rows included, as
   * structure-of-arrays [T] in pinned host memory. Each row keeps its stable
   * transmission ID and emission-time radio settings. Positions are physical
   * truth; the *Reported rows are optional navigation metadata and never
   * replace the propagation geometry.
   */
  struct TransmitSlice {
    std::int32_t count;  ///< T
    /** i64 [T]; stable global IDs, not necessarily contiguous. */
    TensorView transmission_id;
    TensorView transmitter_id;  ///< u32
    TensorView kind;            ///< u8, TxKind
    TensorView TxTime;          ///< f64; s since BlockHeader.epoch
    TensorView TxPos;         ///< f64 [T, 3]; m; transmit antenna phase center, scene frame, truth
    TensorView TxVel;         ///< f64 [T, 3]; m/s; truth
    TensorView TxAtt;         ///< f64 [T, 4]; quaternion, body to scene frame; truth
    TensorView tx_config_id;  ///< u32; active TX set, MIMO code, frequency-hop index
    TensorView waveform_id;   ///< u32; index into the device waveform table
    TensorView beam_cmd_id;   ///< u32
    /** u32; transmit antenna pattern, which also carries the transmit polarization. */
    TensorView tx_pattern_id;
    TensorView tx_phase_ref_id;    ///< u32; immutable run-level clock/oscillator reference
    TensorView carrier_hz;         ///< f64
    TensorView peak_power_w;       ///< f32; P_t, applied as sqrt(P_t) in synthesis
    TensorView code_phase_cycles;  ///< optional f64 [T]; FMCW DDM TX phase in cycles
    TensorView TxPosReported;      ///< f64 [T, 3]; only with kHasNavError
    TensorView TxVelReported;      ///< f64 [T, 3]; only with kHasNavError
    TensorView TxAttReported;      ///< f64 [T, 4]; only with kHasNavError
  };

  /**
   * for_each_view(record, visit) calls visit(view) for every TensorView field
   * of a contract record, in declaration order, passing the field itself (its
   * address is meaningful). The size checks fail to compile when a field is
   * added, so the visitor and its view count must be updated with the struct.
   */
  inline constexpr std::size_t kTransmitSliceViewCount = 18;
  static_assert(offsetof(TransmitSlice, transmission_id) < sizeof(TensorView) &&
                    sizeof(TransmitSlice) == offsetof(TransmitSlice, transmission_id) +
                                                 kTransmitSliceViewCount * sizeof(TensorView),
                "update for_each_view(TransmitSlice) with the struct");

  /** Visits every TensorView of a TransmitSlice in declaration order. */
  template <class Slice, class Visit>
    requires std::is_same_v<std::remove_const_t<Slice>, TransmitSlice>
  constexpr void for_each_view(Slice& tx, Visit&& visit) {
    visit(tx.transmission_id);
    visit(tx.transmitter_id);
    visit(tx.kind);
    visit(tx.TxTime);
    visit(tx.TxPos);
    visit(tx.TxVel);
    visit(tx.TxAtt);
    visit(tx.tx_config_id);
    visit(tx.waveform_id);
    visit(tx.beam_cmd_id);
    visit(tx.tx_pattern_id);
    visit(tx.tx_phase_ref_id);
    visit(tx.carrier_hz);
    visit(tx.peak_power_w);
    visit(tx.code_phase_cycles);
    visit(tx.TxPosReported);
    visit(tx.TxVelReported);
    visit(tx.TxAttReported);
  }

  /** BlockHeader::presence bits of a PulseBlock's optional groups. */
  enum PulsePresence : std::uint32_t {
    kHasSarGroup = 1u << 0,  ///< WindowSar present (SAR)
    kHasNavError = 1u << 1,  ///< reported geometry present on transmissions and windows
    kHasBlanking = 1u << 2,  ///< receiver blanking intervals present
    kHasAmpSF = 1u << 3,
  };

  /**
   * Receive-window timing and receiver geometry, indexed by window [W] and
   * independent of T. Pinned host memory. NominalTx holds a transmission ID,
   * not a row index. In time-domain sampling SC0 and SCSS are the first sample
   * offset and the sample interval in seconds. Each channel's element offset
   * and the window attitude still define its physical aperture.
   */
  struct Windows {
    /**
     * i64 [W]; ID of the transmission nominally paired with each window (CPHD
     * vector pairing); -1 for a receive-only window.
     */
    TensorView NominalTx;
    TensorView RcvTime;  ///< f64; s since BlockHeader.epoch; window reference time
    TensorView RcvPos;   ///< f64 [W, 3]; m; receiving platform reference point, scene frame, truth
    TensorView RcvVel;   ///< f64 [W, 3]; m/s; truth
    TensorView RcvAtt;   ///< f64 [W, 4]; quaternion, body to scene frame; truth
    /// @{
    /** f64; sample axis start and spacing; time or frequency depending on the domain. */
    TensorView SC0, SCSS;
    /// @}
    TensorView RxBeamId;      ///< u32
    TensorView RxPhaseRefId;  ///< u32; immutable run-level clock/oscillator reference
    TensorView AmpSF;         ///< f64; optional (kHasAmpSF); amplitude scale factor
    /// @{
    /** f64 [W, B]; optional (kHasBlanking); receiver blanking intervals, s. */
    TensorView BlankBegin, BlankEnd;
    /// @}
  };

  /** Number of TensorView fields in Windows. */
  inline constexpr std::size_t kWindowsViewCount = 12;
  static_assert(sizeof(Windows) == kWindowsViewCount * sizeof(TensorView),
                "update for_each_view(Windows) with the struct");

  /** Visits every TensorView of a Windows in declaration order. */
  template <class Group, class Visit>
    requires std::is_same_v<std::remove_const_t<Group>, Windows>
  constexpr void for_each_view(Group& windows, Visit&& visit) {
    visit(windows.NominalTx);
    visit(windows.RcvTime);
    visit(windows.RcvPos);
    visit(windows.RcvVel);
    visit(windows.RcvAtt);
    visit(windows.SC0);
    visit(windows.SCSS);
    visit(windows.RxBeamId);
    visit(windows.RxPhaseRefId);
    visit(windows.AmpSF);
    visit(windows.BlankBegin);
    visit(windows.BlankEnd);
  }

  /** Reported (navigation-error) receive geometry; only with kHasNavError, host_pinned. */
  struct WindowsReported {
    /// @{
    /** f64 [W, 3]; m and m/s. */
    TensorView RcvPos, RcvVel;
    /// @}
    TensorView RcvAtt;  ///< f64 [W, 4]
  };

  /** Number of TensorView fields in WindowsReported. */
  inline constexpr std::size_t kWindowsReportedViewCount = 3;
  static_assert(sizeof(WindowsReported) == kWindowsReportedViewCount * sizeof(TensorView),
                "update for_each_view(WindowsReported) with the struct");

  /** Visits every TensorView of a WindowsReported in declaration order. */
  template <class Group, class Visit>
    requires std::is_same_v<std::remove_const_t<Group>, WindowsReported>
  constexpr void for_each_view(Group& reported, Visit&& visit) {
    visit(reported.RcvPos);
    visit(reported.RcvVel);
    visit(reported.RcvAtt);
  }

  /** Per-window SAR parameters; only with kHasSarGroup, host_pinned, f64 [W] unless noted. */
  struct WindowSar {
    TensorView SRPPos;  ///< m [W, 3]; scene reference point, the FD_STEPPED phase reference
    TensorView aFDOP;   ///< Doppler scale factor
    /// @{
    /** FX range-rate scale factors. */
    TensorView aFRR1, aFRR2;
    /// @}
    /// @{
    /** s; time-of-arrival bounds of the scene. */
    TensorView TOA1, TOA2;
    /// @}
    TensorView TDTropoSRP;  ///< s; tropospheric delay at the SRP
    TensorView SIGNAL;      ///< optional, i32; signal indicator
  };

  /** Number of TensorView fields in WindowSar. */
  inline constexpr std::size_t kWindowSarViewCount = 8;
  static_assert(sizeof(WindowSar) == kWindowSarViewCount * sizeof(TensorView),
                "update for_each_view(WindowSar) with the struct");

  /** Visits every TensorView of a WindowSar in declaration order. */
  template <class Group, class Visit>
    requires std::is_same_v<std::remove_const_t<Group>, WindowSar>
  constexpr void for_each_view(Group& sar, Visit&& visit) {
    visit(sar.SRPPos);
    visit(sar.aFDOP);
    visit(sar.aFRR1);
    visit(sar.aFRR2);
    visit(sar.TOA1);
    visit(sar.TOA2);
    visit(sar.TDTropoSRP);
    visit(sar.SIGNAL);
  }

  /**
   * One receive channel: body-frame phase center, polarization channel and
   * complex voltage gain. Several channels may share one polarization pattern
   * while using distinct elements. Rotate phase_center_body by the receive
   * attitude before adding it to the window's RcvPos.
   */
  struct ChannelInfo {            // host POD, 40 bytes, one per channel
    double phase_center_body[3];  ///< m, platform body frame; offset from the window's RcvPos
    std::uint32_t pol_channel;    ///< index into PulseBlock.pol_channels
    float window_offset_s;        ///< nonzero only when channels are gated differently
    c64 gain;                     ///< channel gain and phase error
  };

  /**
   * One transmit antenna of a time-division array: its body-frame phase
   * center. A transmission's tx_config_id is its row of
   * PulseBlock.tx_antennas, and its TxPos already includes this offset
   * rotated by its TxAtt.
   */
  struct TxAntennaInfo {          // host POD, 24 bytes, one per transmit antenna
    double phase_center_body[3];  ///< m, platform body frame; offset from the platform position
  };

  /** Receive pattern and polarization shared by one or more channels; reserved is zero. */
  struct PolChannelInfo {  // host POD, 24 bytes, one per polarization channel
    /** Receive antenna pattern; carries the direction-dependent polarization. */
    std::uint32_t rx_pattern_id;
    std::uint32_t reserved;
    /**
     * Nominal receive polarization in BSA, used as output metadata and by
     * polarization-dependent propagation (e.g. the ITU-R P.838 tilt).
     */
    c64 nominal_jones[2];
  };

  /**
   * Dense CUDA caches built once per block from the host pulse descriptors and
   * never edited. Positions are relative to a block anchor and times are
   * offsets from the block epoch, both f64, so kernels keep small differences
   * without subtracting large absolute values. nominal_tx maps each window to a row of this
   * block's [T]. All buffers must stay live until every consuming stream ends.
   */
  struct PulseBlockDevice {
    TensorView anchor;  ///< f64 [3]; the block anchor, absolute scene frame

    // Transmissions [T]
    TensorView transmission_id;  ///< i64 [T]; stable source IDs, possibly noncontiguous
    TensorView tx_time;          ///< f64 [T]; s since BlockHeader.epoch
    TensorView tx_pos;           ///< f64 [T, 3]; relative to anchor
    TensorView tx_vel;           ///< f32 [T, 3]
    TensorView tx_att;           ///< f32 [T, 4]
    TensorView carrier_hz;       ///< f64 [T]
    /// @{
    /** u32 [T]; as the matching TransmitSlice rows. */
    TensorView waveform_id, beam_cmd_id, tx_pattern_id;
    /// @}
    TensorView tx_phase_ref_id;    ///< u32 [T]
    TensorView code_phase_cycles;  ///< optional f64 [T]; as on the host rows
    TensorView peak_power_w;       ///< f32 [T]

    // Windows [W]
    TensorView nominal_tx;       ///< i32 [W]; row index into this block's [T]; -1 for none
    TensorView rcv_time;         ///< f64 [W]
    TensorView rcv_pos;          ///< f64 [W, 3]; relative to anchor
    TensorView rcv_vel;          ///< f32 [W, 3]
    TensorView rcv_att;          ///< f32 [W, 4]
    TensorView rx_phase_ref_id;  ///< u32 [W]; from Windows.RxPhaseRefId
    /// @{
    /** f64 [W]; as Windows.SC0 and Windows.SCSS (s or Hz). */
    TensorView sc0, scss;
    /// @}
    TensorView srp;  ///< f32 or f64 [W, 3]; relative to anchor; SAR only
    /// @{
    /** f64 [W, B]; optional (kHasBlanking); as Windows.BlankBegin and Windows.BlankEnd. */
    TensorView blank_begin, blank_end;
    /// @}

    /**
     * Optional cache, built only when kernels are faster with it:
     * f32 [Ch, W, 3]; each channel's phase center relative to rcv_pos, scene frame.
     */
    TensorView rx_phase_center;
  };

  /** Number of TensorView fields in PulseBlockDevice. */
  inline constexpr std::size_t kPulseBlockDeviceViewCount = 25;
  static_assert(sizeof(PulseBlockDevice) == kPulseBlockDeviceViewCount * sizeof(TensorView),
                "update for_each_view(PulseBlockDevice) with the struct");

  /** Visits every TensorView of a PulseBlockDevice in declaration order. */
  template <class Cache, class Visit>
    requires std::is_same_v<std::remove_const_t<Cache>, PulseBlockDevice>
  constexpr void for_each_view(Cache& device, Visit&& visit) {
    visit(device.anchor);
    visit(device.transmission_id);
    visit(device.tx_time);
    visit(device.tx_pos);
    visit(device.tx_vel);
    visit(device.tx_att);
    visit(device.carrier_hz);
    visit(device.waveform_id);
    visit(device.beam_cmd_id);
    visit(device.tx_pattern_id);
    visit(device.tx_phase_ref_id);
    visit(device.code_phase_cycles);
    visit(device.peak_power_w);
    visit(device.nominal_tx);
    visit(device.rcv_time);
    visit(device.rcv_pos);
    visit(device.rcv_vel);
    visit(device.rcv_att);
    visit(device.rx_phase_ref_id);
    visit(device.sc0);
    visit(device.scss);
    visit(device.srp);
    visit(device.blank_begin);
    visit(device.blank_end);
    visit(device.rx_phase_center);
  }

  /**
   * Complete scheduling and geometry message: host transmission and window
   * rows, channel descriptors and the derived device caches. presence selects
   * the optional groups; absent TensorViews are value-initialized. It borrows
   * all nested storage and owns no scene or target model.
   */
  struct PulseBlock {
    BlockHeader header;  ///< header.presence holds PulsePresence bits
    TransmitSlice tx;    ///< the T transmissions of this block, look-back included
    Windows windows;
    WindowsReported windows_reported;  ///< empty views unless kHasNavError
    WindowSar sar;                     ///< empty views unless kHasSarGroup
    TensorView channels;               ///< ChannelInfo [Ch], host_pinned
    /** PolChannelInfo [Pol], host_pinned; channels sharing a receive pattern share one row. */
    TensorView pol_channels;
    /**
     * TxAntennaInfo [A], host_pinned; optional. The transmit antennas that
     * tx.tx_config_id indexes. Empty when the producer has no antenna table
     * (no array): every transmission then comes from the one antenna at TxPos.
     */
    TensorView tx_antennas;
    PulseBlockDevice device;
  };

  /**
   * Number of simultaneous emissions per receive ramp. The presence of
   * tx.code_phase_cycles identifies DDM; it is absent for TDM. A DDM antenna
   * table has exactly one row per active transmitter. No table means one
   * transmitter at the body origin.
   */
#if defined(__CUDACC__)
  __host__ __device__
#endif
      inline std::int64_t
      transmitters_per_ramp(const PulseBlock& pulse) noexcept {
    return pulse.tx.code_phase_cycles.rank && pulse.tx_antennas.rank &&
                   pulse.tx_antennas.shape[0] > 0
               ? pulse.tx_antennas.shape[0]
               : 1;
  }

  /**
   * Every view of a PulseBlock: the transmission, window, reported, SAR,
   * channel and device groups. Only the header holds no view. The size check
   * allows the 64-byte alignment padding, which is smaller than one view.
   */
  inline constexpr std::size_t kPulseBlockViewCount =
      kTransmitSliceViewCount + kWindowsViewCount + kWindowsReportedViewCount +
      kWindowSarViewCount + 3 + kPulseBlockDeviceViewCount;
  static_assert(sizeof(PulseBlock) ==
                    (sizeof(BlockHeader) + sizeof(TransmitSlice) + sizeof(Windows) +
                     sizeof(WindowsReported) + sizeof(WindowSar) + 3 * sizeof(TensorView) +
                     sizeof(PulseBlockDevice) + alignof(PulseBlock) - 1) /
                        alignof(PulseBlock) * alignof(PulseBlock),
                "update for_each_view(PulseBlock) with the struct");

  /** Visits every TensorView of a PulseBlock in declaration order. */
  template <class Block, class Visit>
    requires std::is_same_v<std::remove_const_t<Block>, PulseBlock>
  constexpr void for_each_view(Block& block, Visit&& visit) {
    for_each_view(block.tx, visit);
    for_each_view(block.windows, visit);
    for_each_view(block.windows_reported, visit);
    for_each_view(block.sar, visit);
    visit(block.channels);
    visit(block.pol_channels);
    visit(block.tx_antennas);
    for_each_view(block.device, visit);
  }

  /** Leading carrier axes: static_c [C], per_tx [T, C], per_tx_channel [T, Ch, C]. */
  enum class CarrierLayout : std::uint8_t { static_c, per_tx, per_tx_channel };
  /** Frequency dependence of carrier amplitudes, with its parameters in the header or arrays. */
  enum class FreqDep : std::uint8_t { none, power_law, table, dispersive, component_curves };
  /** Law of one SpectralCurveDesc. */
  enum class CurveKind : std::uint8_t { constant, power_law, table, dispersive };
  /**
   * Scattering-matrix form of an amplitude. Source forms hold K = 1, 2, 3 or 4
   * coefficients; projected amplitudes are laid out by FreqDep.
   */
  enum class AmpForm : std::uint8_t { scalar_identity, diagonal, symmetric, full, projected };

  /**
   * Factors already applied to carrier voltage, set by whoever applied them.
   * A consumer must never apply a flagged factor a second time.
   */
  enum AppliedBits : std::uint32_t {
    kAppliedTxGain = 1u << 0,
    kAppliedRxGain = 1u << 1,
    kAppliedSpreading = 1u << 2,
    kAppliedAtmosphere = 1u << 3,
  };

  /** CarrierBatchHeader::presence bits of the optional carrier arrays. */
  enum CarrierPresence : std::uint32_t {
    kHasExitPos = 1u << 0,  ///< absent: exit == entry (single bounce)
    kHasInternalPath = 1u << 1,
    kHasVelocity = 1u << 2,
    kHasFreqTableId = 1u << 3,
    kHasTec = 1u << 4,
    kHasSourceEmission = 1u << 5,  ///< External RF System echo carriers
    kHasLabels = 1u << 6,
    kHasSpectralCurves = 1u << 7,  ///< component_curves; curve IDs and shared store present
    kHasPathCorrection = 1u << 8,  ///< signed two-way path correction in internal_path
  };

  /**
   * One scattering sub-batch's layout, amplitude form and applied factors.
   * n_carriers is the tile size, not the full scene size. A projected
   * amplitude already includes both antenna gains; spreading and transmit
   * power are applied at synthesis. reserved is zero.
   */
  struct alignas(64) CarrierBatchHeader {  // host POD, 64 bytes
    ContractId contract;
    std::uint64_t block_index;
    std::uint32_t mechanism_id;
    std::uint32_t presence;  ///< CarrierPresence
    std::uint32_t applied;   ///< AppliedBits
    CarrierLayout layout;    ///< leading axes of the carrier arrays
    FreqDep freq_dep;        ///< frequency dependence of the amplitudes
    /** 1 on the last batch of the block, else 0. */
    std::uint8_t end_of_block;
    AmpForm amp_form;  ///< mechanisms emit source forms; the ScatteringStage emits `projected`
    /// @{
    /** Power-law exponent α = num / den (FreqDep::power_law, which needs alpha_den != 0). */
    std::int16_t alpha_num, alpha_den;
    /// @}
    std::int32_t n_tx;        ///< T
    std::int32_t n_ch;        ///< Ch
    std::int32_t n_carriers;  ///< C
    std::int32_t sub_batch;   ///< ordinal within the block
    std::uint8_t n_pol;       ///< polarization channels; K when amp_form == projected
    std::uint8_t n_terms;     ///< Q; 1 for a common curve, 1–4 for independent component curves
    std::uint8_t reserved[10];
  };

  /**
   * Dense CUDA carrier geometry and coefficients. The layout sets the leading
   * axes ([C], [T, C] or [T, Ch, C]); positions are relative to the anchor and
   * define the physical propagation legs. Presence bits select optional arrays.
   */
  struct CarrierArrays {
    /**
     * f64 [3] or [T, 3]; absolute scene-frame anchor of this sub-batch (the block
     * anchor or a tile origin). Positions below are relative to it. Every
     * sub-batch submitted to a scatter stage's sink, from every bound
     * mechanism, must use the pulse block's anchor: the stage publishes the
     * first sub-batch's anchor for all of the gathered carriers.
     */
    TensorView anchor;
    TensorView entry_pos;      ///< f32 or f64 [..., C, 3]; m
    TensorView exit_pos;       ///< same dtype as entry_pos; optional (kHasExitPos)
    TensorView internal_path;  ///< f32 [..., C]; m, internal path or signed path correction
    TensorView velocity;       ///< f32 or f64 [..., C, 3]; m/s, optional
    /**
     * c64; scattering amplitude in sqrt(m^2), BSA convention.
     *   Source forms [..., C, K]: scalar_identity [a]; diagonal [S_hh, S_vv];
     *     symmetric [S_hh, S_hv = S_vh, S_vv]; full [S_hh, S_hv, S_vh, S_vv].
     *     With component_curves these are fixed spectral coefficients and each
     *     curve reconstructs S(f).
     *   Projected, common curve: [..., C, n_pol].
     *   Projected, component_curves: [..., C, Q, n_pol] (A_cpq); antenna terms
     *     are applied and the geometry is not duplicated per term.
     */
    TensorView amplitude;
    TensorView freq_table_id;  ///< u16 [C]; row IDs in spectra->tables[0], only FreqDep::table
    /** u32 [..., C, Q]; IDs in the shared store, only with kHasSpectralCurves. */
    TensorView spectral_curve_id;
    TensorView tec;  ///< f32 [C]; TEC units, optional (FreqDep::dispersive)
    /** i64 [C]; transmission ID echoed by an External RF System, optional. */
    TensorView source_emission;
    TensorView instance_id;   ///< i64 [C]; labels, optional (kHasLabels)
    TensorView class_id;      ///< u16 [C]
    TensorView bounce_order;  ///< u8 [C]
  };

  /** The reservation tensors of a carrier sink are indexed in this order. */
  inline constexpr std::size_t kCarrierArrayViewCount = 13;
  static_assert(sizeof(CarrierArrays) == kCarrierArrayViewCount * sizeof(TensorView),
                "update for_each_view(CarrierArrays) with the struct");

  /** Visits every TensorView of a CarrierArrays in declaration order. */
  template <class Arrays, class Visit>
    requires std::is_same_v<std::remove_const_t<Arrays>, CarrierArrays>
  constexpr void for_each_view(Arrays& arrays, Visit&& visit) {
    visit(arrays.anchor);
    visit(arrays.entry_pos);
    visit(arrays.exit_pos);
    visit(arrays.internal_path);
    visit(arrays.velocity);
    visit(arrays.amplitude);
    visit(arrays.freq_table_id);
    visit(arrays.spectral_curve_id);
    visit(arrays.tec);
    visit(arrays.source_emission);
    visit(arrays.instance_id);
    visit(arrays.class_id);
    visit(arrays.bounce_order);
  }

  /** A complex gain table on its own frequency grid, referenced by freq_table_id. */
  struct FreqTable {
    TensorView freq_hz;  ///< f64 [K]
    TensorView gain;     ///< c64 [N_tables, K]; complex amplitude multiplier per frequency
  };

  /** One immutable scalar spectral curve; coefficients carry sqrt(m^2). */
  struct SpectralCurveDesc {
    CurveKind kind;  ///< law of the curve; selects which fields below apply
    /// @{
    /** power_law: (f/reference_frequency_hz)^(num/den); alpha_den is nonzero. */
    std::int16_t alpha_num, alpha_den;
    /// @}
    double reference_frequency_hz;  ///< finite and > 0 for every kind except constant
    float tec;                      ///< dispersive curve parameter, in TEC units
    /// @{
    /** table: bank in SpectralCurveStore::tables and row of complex dimensionless samples. */
    std::uint32_t table_bank, table_row;
    /// @}
  };

  /**
   * Shared immutable host curve descriptors and table banks, each bank with its
   * own frequency grid; derived CUDA caches belong to the ContractOwner.
   */
  struct SpectralCurveStore {
    const SpectralCurveDesc* curves;
    std::int32_t curve_count;
    const FreqTable* tables;
    std::int32_t table_bank_count;
  };

  /**
   * Plain ABI ownership handle; copying it acquires no reference. The owner
   * keeps descriptors, table buffers, caches and the callback module alive.
   * A successful retain acquires one reference and a failed one acquires none;
   * release consumes one. If registering a use fails, the owner keeps or
   * quarantines the storage until all queued uses complete.
   */
  struct ContractOwner {
    void* state = nullptr;  ///< opaque argument passed to every callback; null in an empty owner
    /** Acquire one reference without transferring the caller's existing reference. */
    Status (*retain)(void*) noexcept = nullptr;
    /** Consume one acquired reference; copying this function pointer consumes none. */
    void (*release)(void*) noexcept = nullptr;
    /** Order consuming stream work after the owner's producer/cache readiness. */
    Status (*wait_ready)(void*, cudaStream_t) noexcept = nullptr;
    /** Register a consuming stream's queued use before releasing its reference. */
    Status (*record_use)(void*, cudaStream_t) noexcept = nullptr;
  };

  /** Pair borrowed spectral descriptors with the owner that keeps them live. */
  struct SpectralCurveBinding {
    const SpectralCurveStore* store = nullptr;
    ContractOwner owner;
  };

  /** A header, carrier arrays and an optional immutable spectral store. */
  struct CarrierBatch {
    CarrierBatchHeader header;
    CarrierArrays arrays;
    const SpectralCurveStore* spectra;  ///< borrowed; retained by the runtime message owner
  };

  /** Truth tracks: host SoA over N instances x K samples. */
  struct InstanceTrack {
    TensorView instance_id;  ///< i64 [N]
    TensorView class_id;     ///< u16 [N]
    TensorView time;         ///< f64 [N, K]; s since BlockHeader.epoch
    TensorView position;     ///< f64 [N, K, 3]; scene frame, m
    TensorView velocity;     ///< f64 [N, K, 3]
  };

  /** Received energy by source, per block; host rows. */
  struct EnergyTable {
    TensorView instance_id;     ///< i64 [E]
    TensorView mechanism_id;    ///< u32 [E]
    TensorView bounce_order;    ///< u8 [E]
    TensorView external_rf_id;  ///< i64 [E]; -1 unless the source is an External RF System
    TensorView energy_j;        ///< f64 [E]; joules at the receiver input
  };

  /**
   * Two-leg geometry of a target at its source transmit time, the transmit
   * pose at that time and the window's receive pose: tx_range_m R_t and
   * rx_range_m R_r, range_m (R_t + R_r) / 2, doppler_hz -f_c (dR_t/dt +
   * dR_r/dt) / c, azimuth and elevation of the receive leg, and
   * bistatic_angle_rad between the target-to-transmitter and
   * target-to-receiver directions (0 when both coincide). signal_power_w is
   * the target's received peak signal power at the receiver input, W, before
   * any receiver effect. SNR follows from the signal's noise power. rcs_sqm
   * is the realized RCS (m^2) of the source echo, the one signal_power_w
   * carries.
   */
  struct PointTargetTruth {   // per instance and window
    TensorView instance_id;   ///< i64 [M]
    TensorView window_index;  ///< i64 [M]
    /// @{
    /** f64 [M]; the struct description defines each. */
    TensorView range_m, doppler_hz, azimuth_rad, elevation_rad, signal_power_w;
    TensorView tx_range_m, rx_range_m, bistatic_angle_rad, rcs_sqm;
    /// @}
  };

  /** Run provenance: optional plug-in and RNG namespace rows; host. */
  struct Provenance {
    TensorView plugin_names;     ///< u8 [P, 64], null-padded
    TensorView plugin_versions;  ///< u8 [P, 32]
    TensorView plugin_sha256;    ///< u8 [P, 32]
    TensorView rng_namespaces;   ///< u64 [R]; registered namespace hashes
  };

  /**
   * Truth for one block. Each group is entirely absent or fully present in
   * host memory (see validate(const TruthRecord&)).
   */
  struct TruthRecord {
    BlockHeader header;
    InstanceTrack tracks;
    EnergyTable energy;
    PointTargetTruth point_targets;
    Provenance provenance;
  };

  /** Scene instances: SoA [I], host_pinned with a CUDA copy. */
  struct InstanceTable {
    TensorView instance_id;        ///< i64
    TensorView class_id;           ///< u16
    TensorView kinematics_entity;  ///< u64; the IKinematics that drives it (0 = static)
    TensorView pose;               ///< f64 [I, 4, 4]; static pose, scene frame
  };

  /** Scene scatterers or one scene component: CUDA SoA [N] on one device. */
  struct ScattererCloud {
    AmpForm reflectivity_form;  ///< compact source form; never `projected`
    TensorView anchor;          ///< f64 [3]
    TensorView position;        ///< f32 [N, 3]; relative to anchor
    TensorView normal;          ///< f32 [N, 3]
    TensorView area_m2;         ///< f32 [N]
    TensorView reflectivity;    ///< c64 [N, K]; sqrt(m^2), BSA; K by reflectivity_form
    TensorView class_id;        ///< u16 [N]
    TensorView material_id;     ///< u16 [N]
    TensorView instance_id;     ///< i64 [N]
  };

  /**
   * Immutable run-level scene: frame, instances, scatterer clouds and
   * materials. Borrowed through RunContext::scene.
   */
  struct SceneSnapshot {
    ContractId contract;
    std::uint64_t scenario_id;
    std::uint64_t version;  ///< equals each block's BlockHeader::scene_version
    SceneFrameInfo frame;
    InstanceTable instances;
    TensorView clouds;     ///< ScattererCloud [K]; host array of descriptors
    TensorView materials;  ///< material table rows, host
  };

  /**
   * The scattering mechanisms behind a CarrierBatch or SignalBlock stream: the
   * registry type names of the bound mechanisms (ModelInfo::type_name), each
   * once, in first-seen order, plus "direct_path" when synthesis adds the
   * transmitter-to-receiver path. Stages publish it at composition
   * (PortCapacity::mechanisms) and the block writer records it. `complete` is false when a
   * contributing input had no list (a producer with an authored capacity, or a stage that does not
   * forward it) or the names overflowed; the list is then a lower bound.
   */
  struct MechanismList {
    static constexpr std::size_t kMaxCount = 16;
    static constexpr std::size_t kMaxName = 64;  ///< bytes, with the terminating NUL
    std::uint32_t count = 0;
    bool complete = true;
    char type_names[kMaxCount][kMaxName]{};
  };

  /**
   * Append `type_name` to `list` unless it is already there; a name that does
   * not fit (too long, or the list full) clears `complete` instead.
   */
  inline void add_mechanism(MechanismList& list, const char* type_name) noexcept {
    if (type_name == nullptr || type_name[0] == '\0') {
      list.complete = false;
      return;
    }
    std::size_t length = 0;
    while (length < MechanismList::kMaxName && type_name[length] != '\0') ++length;
    if (length == MechanismList::kMaxName) {  // no room for the terminating NUL
      list.complete = false;
      return;
    }
    for (std::uint32_t i = 0; i < list.count; ++i) {
      std::size_t j = 0;
      while (j < length && list.type_names[i][j] == type_name[j]) ++j;
      if (j == length && list.type_names[i][j] == '\0') return;
    }
    if (list.count == MechanismList::kMaxCount) {
      list.complete = false;
      return;
    }
    for (std::size_t j = 0; j < length; ++j) list.type_names[list.count][j] = type_name[j];
    list.type_names[list.count][length] = '\0';
    ++list.count;
  }

  /** Add every name of `from` to `into`; an incomplete `from` leaves `into` incomplete. */
  inline void merge_mechanisms(MechanismList& into, const MechanismList& from) noexcept {
    for (std::uint32_t i = 0; i < from.count && i < MechanismList::kMaxCount; ++i)
      add_mechanism(into, from.type_names[i]);
    if (!from.complete) into.complete = false;
  }
}  // namespace curf
