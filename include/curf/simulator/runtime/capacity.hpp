// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Optional stage interface that derives port capacities at composition.
 *
 * A stage that implements IStageCapacity sizes its own output tensors from its
 * params, its bound models, the largest block and the capacities of its
 * connected inputs, so a pipeline config needs no `capacity:` block for it.
 * The composer calls it in topological order, after every model and stage is
 * created and before the stage is added to the Pipeline (and before configure).
 * Descriptors below are borrowed setup values; the composer copies them.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <curf/simulation/data.hpp>
#include <curf/simulator/runtime/executor.hpp>
#include <curf/simulator/runtime/plugin.hpp>
#include <curf/simulator/runtime/stage_io.hpp>
#include <curf/simulator/stage.hpp>

namespace curf {
  /**
   * One TensorView field of a contract POD and its maximum tensor.
   * field_offset is the byte offset of the TensorView inside the outer POD,
   * for example offsetof(PulseBlock, windows.tx_time).
   */
  struct FieldCapacity {
    std::size_t field_offset = 0;
    TensorSpec tensor{};
  };

  /**
   * Capacity of one port: its tensor fields; an unconnected input has none.
   * A SignalBlock port may also carry its stream's statistics, and a
   * PulseArrayBlock or DetectionMapBlock port the physical axes of its range
   * or range-Doppler bins. A CarrierBatch or SignalBlock port may carry the
   * mechanisms behind it. The producer sets `signal`, `axes` or `mechanisms`
   * (owned like `fields`), and the composer passes a copy to each consumer.
   * Ports without a deriving producer have none of them. A stage that keeps
   * the bins forwards its input's `axes` pointer; one that changes them
   * publishes new axes or none. A stage that keeps the scene (a receiver)
   * forwards its input's `mechanisms`.
   */
  struct PortCapacity {
    bool present = false;
    const FieldCapacity* fields = nullptr;
    std::size_t field_count = 0;
    const SignalDescription* signal = nullptr;
    const MapAxes* axes = nullptr;
    const MechanismList* mechanisms = nullptr;

    /** Find a field by its offset in the contract POD, or return null. */
    const TensorSpec* field(std::size_t field_offset) const noexcept {
      for (std::size_t i = 0; i < field_count; ++i)
        if (fields[i].field_offset == field_offset) return &fields[i].tensor;
      return nullptr;
    }
  };

  /** Everything a stage may read to size its outputs. */
  struct CapacityQuery {
    const Params* params = nullptr;  ///< the stage's configured parameters
    ModelBindings models{};          ///< the stage's bound models
    /**
     * Largest receive-window count of any block this composition runs: the
     * largest authored block, or memory_plan.maximum_windows when planned.
     */
    std::int32_t maximum_windows = 0;
    /** One entry per input port, from the connected producer or the exposed input. */
    const PortCapacity* inputs = nullptr;
    std::size_t input_count = 0;

    /** Return input `port`'s capacity, or null for a bad index or an unconnected input. */
    const PortCapacity* input(std::size_t port) const noexcept {
      return port < input_count && inputs[port].present ? &inputs[port] : nullptr;
    }
  };

  /** One input field a host stage reads from a pinned host copy. */
  struct HostCopyField {
    std::size_t input_port = 0;
    std::size_t field_offset = 0;  ///< byte offset of the TensorView, as in FieldCapacity
  };

  /**
   * Optional interface a stage implements alongside IStage.
   *
   * output_capacities fills `outputs[port]` for every output port; the field
   * arrays stay owned by the stage until the next call. A port the stage never
   * publishes is left with no fields. host_copies lists the CUDA input fields a
   * kHostStage reads on the host; each copy takes its producer's dtype and shape.
   * Both are cold, pure queries; neither may allocate device memory or launch work.
   */
  class CURF_RUNTIME_EXPORT IStageCapacity {
   public:
    virtual ~IStageCapacity();
    /** Fill outputs[0, output_count); a refusal fails Composition::configure_yaml. */
    virtual Status output_capacities(const CapacityQuery& query,
                                     PortCapacity* outputs,
                                     std::size_t output_count) noexcept = 0;
    /** List the host-copied input fields; the default lists none. */
    virtual Status host_copies([[maybe_unused]] const CapacityQuery& query,
                               const HostCopyField** fields,
                               std::size_t* field_count) noexcept {
      *fields = nullptr;
      *field_count = 0;
      return success();
    }
  };

  /**
   * Optional extension of an IStageCapacity stage whose published SignalBlock descriptions
   * follow its bound models when a re-arm replaces their parameters (DwellUpdate::params,
   * IParamUpdate). The stage derives the new descriptions in its check_collection_start, which
   * runs after the models took the new parameters, and installs them in its
   * apply_collection_start. After every check_collection_start succeeded, the Session reads
   * staged_description for each described output that another stage consumes; a description
   * that differs from the one that consumer was composed with, or that is absent now, refuses the
   * re-arm with not_supported (the consumer keeps the composed one), and nothing changes. An output
   * that only the caller pulls may change.
   */
  class CURF_RUNTIME_EXPORT IStageDescriptionUpdate {
   public:
    virtual ~IStageDescriptionUpdate();
    /**
     * The description output `port` publishes after the re-arm being checked, as the last
     * check_collection_start derived it; null when the port has none. Changes no state.
     */
    virtual const SignalDescription* staged_description(std::size_t port) const noexcept = 0;
  };

  /**
   * Optional marker of a stage that follows parameter replacement: a re-arm or restage whose
   * update carries parameter entries (DwellUpdate::params, IParamUpdate) is accepted only when
   * every stage of the pipeline implements it; otherwise the Session refuses it with
   * not_supported, naming the first stage without it, before any model takes the new
   * parameters. A re-arm without parameter entries does not consult it.
   *
   * By implementing it, a stage promises that every value it derives from a bound model or
   * from the timeline description (a carrier, a pulse interval, a noise power, a filter, a
   * weight or an axis) is derived again in its collection start (ICollectionStart), from the
   * models as they are after the replacement, and that nothing it derived at composition or at
   * prepare, and nothing it published in a port's description or axes at composition,
   * survives a replacement. A stage whose consumers were composed with such a value cannot
   * make that promise. The shipped simulation stages (curf.simulation.stage.schedule,
   * .scatter, .synthesize and .receive) implement it; no processing or writer stage does.
   */
  class CURF_RUNTIME_EXPORT IParamUpdateStage {
   public:
    virtual ~IParamUpdateStage();
  };
}  // namespace curf
