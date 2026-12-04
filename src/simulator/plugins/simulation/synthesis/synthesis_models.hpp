// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Declares point scattering, the built-in scattering mechanism.
 *
 * Points reads per-block target rows from its bound scene and RCS models and
 * emits them as scalar carriers.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <curf/core/tensor.hpp>

#include "radio/radio_models.hpp"
#include "synthesis/receive_rows.hpp"
#include "synthesis/receiver_sphere.hpp"

namespace curf::scene::detail {
  // Logs the first faulting point target, its TX time (s after the first
  // block, and as GPS ns) and what its device check found.
  void log_point_fault(std::uint64_t target_id,
                       double time_s,
                       std::int64_t gps_ns,
                       const char* what) noexcept;

  // curf.simulation.scattering.points: the targets of the bound IPointScene, scaled by
  // the bound IRcsModel's realized RCS, as scalar per-TX carriers at each
  // source TX time. Each RCS query carries its geometry: the looks from the
  // target (at the source TX time) toward the row's transmit position and the
  // receive position paired with that row (ReceiveRows, as for the RX antenna;
  // with receive history the later window's receiver motion is ignored), and
  // the row's carrier wavelength. evaluate snapshots the scene at the block epoch, which
  // fixes the block's target membership and order; truth reads the same
  // block. block_retired reuse serializes blocks, so that block state is
  // mutable. The bound models are borrowed from the Pipeline.
  class Points final : public IScatteringMechanism,
                       public IModelBinder,
                       public ICollectionStart,
                       public IParamUpdateModel {
   public:
    // Slots: scene (IPointScene 1.1, device evaluate) and rcs (IRcsModel 1.2,
    // device sample with per-query geometry).
    static constexpr ModelSlotInfo kSlots[] = {{"scene", "IPointScene", 1, 1, 0},
                                               {"rcs", "IRcsModel", 1, 2, 0}};

    // The registered metadata: block_retired reuse and kMechanismProvidesTruth.
    static ModelInfo metadata() noexcept;
    ModelInfo info() const noexcept override;
    // Bind once, before prepare; sizes the host rows from the scene capacity.
    Status bind(const ModelBindings&) noexcept override;
    Status prepare(const RunContext&) noexcept override;
    // One sub-batch of up to target_capacity() carriers per source TX.
    Status capacity(MechanismCapacity& out) const noexcept override;
    // Checks the scene identity and keeps the collection for slow fluctuation.
    Status prepare_collection(const SceneSnapshot&,
                              const CollectionLookahead&,
                              const ExecCtx&) noexcept override;
    // Snapshot the block, then reserve, fill and submit scalar carriers on
    // ctx.stream through the sink.
    Status evaluate(const PulseBlock&,
                    const SceneSnapshot&,
                    ICarrierSink&,
                    const ExecCtx&) const noexcept override;
    // A fault found by an earlier block's device checks, once its work completed.
    Status drained_status() const noexcept override;
    // The collection ID arrives with each block; a re-arm only drops the
    // cached scene snapshot, whose targets may have been replaced.
    Status check_collection_start(const CollectionStart&) const noexcept override {
      return success();
    }
    Status apply_collection_start(const CollectionStart&) noexcept override {
      snapshot_valid_ = false;
      return success();
    }
    // Per-window point truth for the block just evaluated.
    Status truth(const PulseBlock&,
                 const CarrierBatch& carriers,
                 double tx_loss,
                 TruthRecord& out,
                 const ExecCtx&) const noexcept override;

   private:
    // The device checks' faults so far, as the host reference's errors.
    Status device_fault() const noexcept;
    // Queue the block's carriers on the device, in chunks of TX rows.
    Status device_carriers(const PulseBlock&,
                           const SceneSnapshot&,
                           const ReceiverSphere&,
                           const CarrierArrays&,
                           const ExecCtx&) const noexcept;
    // Copy the scene's targets at epoch; fixes block membership and order.
    Status refresh_scene(Epoch epoch) const noexcept;
    // One target at epoch + offset_s; fails if membership or order changed.
    Status scene_target(std::size_t index,
                        Epoch epoch,
                        double offset_s,
                        PointTarget& out) const noexcept;
    // Position (m) and velocity (m/s) of one target at epoch + time_s.
    Status target_state(std::size_t index,
                        Epoch epoch,
                        double time_s,
                        std::array<double, 3>& position,
                        std::array<double, 3>& velocity) const noexcept;
    // Targets [begin, begin + targets.size()) at epoch + time_s and their
    // realized RCS (m^2) for source transmission `transmission`, seen from
    // `transmit` and `receive` (scene m) at `wavelength_m`.
    Status sample_targets(Epoch epoch,
                          double time_s,
                          std::size_t begin,
                          std::int64_t transmission,
                          const std::array<double, 3>& transmit,
                          const std::array<double, 3>& receive,
                          double wavelength_m,
                          std::span<PointTarget> targets,
                          std::span<double> rcs_sqm) const noexcept;
    // TX row `row`'s transmit position, paired receive position (scene m,
    // receive_rows_, filled for the block) and carrier wavelength (m).
    void rcs_geometry_row(const PulseBlock&,
                          int row,
                          std::array<double, 3>& transmit,
                          std::array<double, 3>& receive,
                          double& wavelength_m) const noexcept;

    const IPointScene* scene_ = nullptr;
    const IRcsModel* rcs_ = nullptr;
    std::size_t capacity_ = 0;
    std::uint64_t scenario_ = 0, version_ = 0, collection_ = 0;
    bool prepared_ = false;
    // Block state: target IDs in block order, the reused snapshot of one
    // source time and RCS query scratch, all sized to the scene capacity.
    mutable std::vector<std::uint64_t> target_ids_;
    mutable std::size_t target_count_ = 0;
    mutable std::vector<PointTarget> scene_rows_;
    mutable std::vector<RcsQuery> queries_;
    mutable Epoch snapshot_epoch_{};
    mutable double snapshot_offset_ = 0;
    mutable bool snapshot_valid_ = false;
    // Device storage from prepare: target coefficients f64 [capacity, 2], TX
    // positions, paired receive positions f64 [kMaximumHistory, 3] and
    // wavelengths f64 [kMaximumHistory] (one upload), one chunk of `rows` TX
    // rows of states f64 [rows, capacity, 6], RCS f64 [rows, capacity] and
    // RCS looks f64 [rows, capacity, 3] toward TX and RX, then the scene and
    // RCS models' workspace. The fault word is mapped pinned memory that the
    // carrier kernel sets (see device_fault).
    // The upload also carries the target IDs u64 [capacity] and the TX times
    // f64 [kMaximumHistory] (s after the first block's epoch) that a fault
    // record reports.
    struct StorageLayout {
      std::size_t tx_positions = 0, rx_positions = 0, wavelengths = 0, target_ids = 0, tx_times = 0,
                  states = 0, rcs = 0, tx_look = 0, rx_look = 0, models = 0, bytes = 0, rows = 0;
    };
    StorageLayout layout_{};
    Tensor storage_, fault_;
    // The mapped fault record (PointFaultRecord in scattering_kernels.cuh),
    // in u32 words.
    static constexpr std::int64_t kFaultRecordWords = 8;
    unsigned *fault_host_ = nullptr, *fault_device_ = nullptr;
    // The first block's epoch, the origin of the reported fault time, and
    // whether the fault record's detail has been logged.
    mutable std::int64_t first_epoch_gps_ns_ = 0;
    mutable bool first_epoch_known_ = false, fault_logged_ = false;
    // Host staging for the coefficient, position and wavelength upload, and
    // the receive pairing of the block's TX rows.
    mutable std::vector<std::byte> upload_;
    mutable ReceiveRows receive_rows_{};
  };
}  // namespace curf::scene::detail
