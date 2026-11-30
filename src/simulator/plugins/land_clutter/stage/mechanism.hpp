// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The land-clutter scattering mechanism curf.land_clutter.clutter.
 *
 * An IScatteringMechanism (1.1, no truth) and IModelBinder with slots `timeline` and
 * `waveform`. At bind it checks every region against the bound carrier and bandwidth and
 * counts the patches (the declared capacity); at prepare it builds the device patches in
 * storage from the executor's setup pool (so they count against the device budget and the
 * memory plan); per block it writes one scalar carrier per patch and source TX row on the
 * GPU. See docs/explanation/simulation/physics/land-clutter.md and
 * docs/reference/simulation/plugins/land_clutter.md.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <curf/core/tensor.hpp>
#include <curf/simulation/interfaces.hpp>
#include <curf/simulator/runtime/registry.hpp>
#include <curf/simulator/stage.hpp>
#include <vector>

#include "clutter/field.hpp"
#include "clutter/regions.hpp"

namespace curf::land_clutter {

  inline constexpr char kClutterTypeName[] = "curf.land_clutter.clutter";

  /** Slots: 0 timeline (ITimeline), 1 waveform (IWaveform). */
  inline constexpr std::uint32_t kTimelineSlot = 0;
  inline constexpr std::uint32_t kWaveformSlot = 1;
  inline constexpr ModelSlotInfo kClutterSlots[] = {{"timeline", "ITimeline", 1, 0, 0},
                                                    {"waveform", "IWaveform", 1, 0, 0}};

  /** The carrier header's mechanism ID for clutter carriers. */
  inline constexpr std::uint32_t kClutterMechanismId = 2;

  const ParamSchema& clutter_schema() noexcept;

  /** IScatteringMechanism 1.1 with no capability bits: clutter provides no truth. */
  ModelInfo clutter_info() noexcept;

  /** Register curf.land_clutter.clutter. */
  Status register_clutter(Registry& registry) noexcept;

  class LandClutter final : public IScatteringMechanism,
                            public IModelBinder,
                            public ICollectionStart {
   public:
    /** Throws ParamError or a Status naming the `$.params...` path. */
    explicit LandClutter(const Params& params);

    ModelInfo info() const noexcept override { return clutter_info(); }
    Status bind(const ModelBindings& bindings) noexcept override;
    /** Takes storage_bytes() from the executor's setup pool, then prepare_into(). */
    Status prepare(const RunContext& run) noexcept override;
    Status capacity(MechanismCapacity& out) const noexcept override;
    Status prepare_collection(const SceneSnapshot& scene,
                              const CollectionLookahead& lookahead,
                              const ExecCtx& ctx) noexcept override;
    Status evaluate(const PulseBlock& pulse,
                    const SceneSnapshot& scene,
                    ICarrierSink& sink,
                    const ExecCtx& ctx) const noexcept override;
    /** A re-arm replaces the cached timeline; the motion reference stays fixed. */
    Status check_collection_start(const CollectionStart&) const noexcept override {
      return success();
    }
    Status apply_collection_start(const CollectionStart& start) noexcept override {
      timing_ = start.timeline;
      return success();
    }

    // Inspection: the parsed params, the bound regions and patches, and the receive span
    // and timeline in use. Read-only; valid after bind.
    const ClutterSpec& spec() const noexcept { return spec_; }
    const std::vector<RegionSetup>& regions() const noexcept { return regions_; }
    const std::vector<std::int64_t>& region_counts() const noexcept { return counts_; }
    const std::vector<PatchSetup>& patches() const noexcept { return patches_; }
    const std::vector<PatchBounds>& bounds() const noexcept { return bounds_; }
    const ReceiveSpan& span() const noexcept { return span_; }
    std::int64_t patch_total() const noexcept { return total_; }
    const TimelineDescription& timing() const noexcept { return timing_; }

    /** Device bytes of the field after bind (ClutterField::storage_bytes). */
    std::size_t storage_bytes() const noexcept;

    /**
     * prepare() into caller-owned device storage of at least storage_bytes(), 256-byte
     * aligned, on `stream`; the storage must outlive the model's launches. prepare() calls it
     * with executor storage; call it directly when the RunContext has no executor.
     */
    Status prepare_into(const RunContext& run,
                        void* storage,
                        std::size_t storage_size,
                        cudaStream_t stream) noexcept;

    /** Queue the rows' carriers (the kernel evaluate launches), after prepare. */
    Status launch(const SourceRows& rows,
                  const CarrierOutputs& out,
                  cudaStream_t stream) const noexcept;

   private:
    Status bind_checked(const ModelBindings& bindings);
    Status check_run(const RunContext& run) const noexcept;
    Status check_block(const PulseBlock& pulse) const noexcept;

    ClutterSpec spec_;
    const ITimeline* timeline_ = nullptr;
    const IWaveform* waveform_ = nullptr;
    TimelineDescription timing_{};
    Epoch motion_reference_{};  // origin of the internal-motion clock
    std::vector<RegionSetup> regions_;
    std::vector<std::int64_t> counts_;
    std::vector<PatchSetup> patches_;
    std::vector<PatchBounds> bounds_;
    std::int64_t total_ = 0;
    ReceiveSpan span_{};
    ClutterField field_;
    Tensor storage_;  // the field's storage when prepare() took it from the executor
    std::uint64_t scenario_id_ = 0, scene_version_ = 0;
    bool bound_ = false, prepared_ = false;
  };

}  // namespace curf::land_clutter
