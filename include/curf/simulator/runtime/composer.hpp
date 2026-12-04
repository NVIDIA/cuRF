// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Declares Composition, which builds and runs a pipeline from one
 * schema-one pipeline document, given as YAML text or as a tree of SI values.
 *
 * A Composition owns the registry, plug-in loader, created stages and models,
 * and the one-slot executor. Session (session.hpp) wraps the queued variant.
 */
#pragma once

#include <chrono>
#include <curf/simulator/runtime/executor.hpp>

namespace curf {
  /**
   * One authored override: a YAML path and the YAML value to put there. Both
   * strings are borrowed for the duration of Composition::configure_yaml.
   */
  struct CompositionOverride {
    ParamString path;
    ParamString value;
  };

  /** Limits and built-in registration for a Composition or Session. */
  struct ComposerOptions {
    config::Limits config{};
    RegistryLimits registry{};
    PipelineLimits pipeline{};
    LoaderOptions loader{};
    curf_register_function builtins = nullptr;  ///< Registered before any plug-in.
    std::size_t maximum_models = 256;           ///< most entries under `models:`
    std::size_t maximum_blocks = 65536;  ///< most blocks a composition runs, authored or planned
  };

  /** Which step caused the last failure. */
  enum class CompositionFailureOrigin : std::uint8_t {
    none,           ///< The last fallible operation succeeded.
    configuration,  ///< The pipeline document, an override or a stage configuration.
    plugin,         ///< Loading or registering a plug-in library.
    factory,        ///< A registered factory refused to create an object.
    runtime,        ///< Preparation or execution.
    internal        ///< Wrong lifecycle, allocation failure or a closed owner.
  };

  struct DwellUpdate;

  /**
   * Owned schema text; read it with composition_text and free it with
   * destroy_composition_text.
   */
  class CompositionText;

  /** Borrowed view of `text`, valid until destroy_composition_text. */
  CURF_RUNTIME_EXPORT ParamString composition_text(const CompositionText& text) noexcept;

  /** Free text from composition_json_schema; null is accepted. */
  CURF_RUNTIME_EXPORT void destroy_composition_text(CompositionText* text) noexcept;

  /**
   * JSON Schema for pipeline YAML with the registry's current model and stage
   * types. On success `output` receives new text the caller frees with
   * destroy_composition_text; it is unchanged on failure. A zero
   * limits.max_output_bytes returns invalid_argument and a longer schema
   * returns work_limit; `error` names the failing location. Converted physical
   * ranges are still checked by runtime SI validation.
   */
  CURF_RUNTIME_EXPORT Status composition_json_schema(const Registry& registry,
                                                     CompositionText*& output,
                                                     config::Error& error,
                                                     const config::Limits& limits = {}) noexcept;

  /**
   * Builds a pipeline from one pipeline document and runs it one block at a
   * time. Lifecycle: load_plugin (optional, repeatable), then exactly one of
   * configure_yaml (YAML text) or configure (a tree of SI values), then
   * either check or prepare, then step/poll/output per block and drain. Setup
   * calls require external serialization. One owner accepts one
   * configuration, from either entry; a failed configure_yaml, configure or
   * prepare closes it and releases its state, and every later setup call
   * fails. Fallible calls fill a config::Error with the authored location
   * ("$.stages.<name>...") and return a Status whose message points to it.
   * A failed construction (allocation) makes every fallible call return
   * out_of_memory or invalid_argument.
   */
  class CURF_RUNTIME_EXPORT Composition {
   public:
    /** Creates an empty composition with `options`. */
    explicit Composition(const ComposerOptions& options = {}) noexcept;
    /** Destroys created objects; retained OutputLease values keep their storage. */
    ~Composition();
    Composition(const Composition&) = delete;
    Composition& operator=(const Composition&) = delete;

    /**
     * Origin of the last failed operation, independent of its StatusCode or
     * text. Each fallible operation replaces it and success clears it;
     * automatic cleanup after a failure keeps it. Constructor failure and
     * calls on a closed owner report internal.
     */
    CompositionFailureOrigin failure_origin() const noexcept;
    /**
     * Load one plug-in library into the registry before configure_yaml or
     * configure. Loader refusals (see PluginLoader::load) keep their
     * StatusCode with the origin plugin; a configured or closed owner returns
     * invalid_argument.
     */
    Status load_plugin(const PluginRequest& request, config::Error& error) noexcept;
    /**
     * Read-only. Borrowed registry views expire at the next plug-in load,
     * failed configure or owner destruction. A failed construction or closed
     * owner returns an empty registry.
     */
    const Registry& registry() const noexcept;
    /**
     * Parse `source`, apply `count` overrides in order, load the YAML's
     * plug-ins, create every model and stage and seal the pipeline. The text
     * and overrides are read only during this call. Refusals:
     * invalid_argument for a malformed document, unknown key or reference,
     * nonzero `count` with null `overrides`, or a configured or closed owner;
     * work_limit for more than config.max_nodes overrides or any other
     * configured limit; not_supported for a schema other than 1. Factory,
     * plug-in and stage refusals keep their StatusCode. Any failure closes
     * this owner.
     */
    Status configure_yaml(ParamString source,
                          const CompositionOverride* overrides,
                          std::size_t count,
                          config::Error& error) noexcept;
    /**
     * As configure_yaml, from an in-memory pipeline tree instead of YAML text,
     * with no overrides and no YAML processing. `pipeline` has the pipeline
     * document's shape (`curf: {schema: 1}`, `plugins`, `models`, `stages`,
     * `flows`, `execution`) and holds plain values: every dimensioned real is
     * a number in SI units. The tree is copied (config::copy_params) and read
     * only during this call; it may be released afterwards. Each model's and
     * stage's params are checked against the type's schema with
     * config::normalize_params, which applies the schema's defaults. The
     * listed plug-ins are loaded as for configure_yaml. Refusals:
     * invalid_argument for a malformed tree (a nonempty string, list or
     * object without storage, invalid UTF-8, the key "<<", a duplicate key, a
     * nonfinite real), an unknown key or reference, a value of the wrong kind
     * (including a quantity string such as "77 GHz" or a `{value, unit}` map
     * where a number is expected, at that field's path), or a configured or
     * closed owner; work_limit for a tree beyond config.max_depth,
     * config.max_nodes or config.max_string_bytes, or any other configured
     * limit; not_supported for a schema other than 1. Factory, plug-in and
     * stage refusals keep their StatusCode. Failure origins and error
     * locations are those of configure_yaml. Any failure closes this owner.
     * Data files that a model reads itself are outside the no-YAML guarantee:
     * the seakeeping model's RAO table (rao_path) is a YAML file that it
     * parses when it is created.
     */
    Status configure(const Params& pipeline, config::Error& error) noexcept;
    /**
     * After configure_yaml or configure, instead of prepare: run every
     * stage's configure and the metadata checks that go with it on the host
     * only (no CUDA, no device memory, no files), then close this owner,
     * whatever the result.
     * A stage's refusal is a configuration failure at `$.stages.<name>` with
     * the stage's StatusCode; an unconfigured, closed or prepared owner
     * returns invalid_argument.
     */
    Status check(config::Error& error) noexcept;
    /**
     * After configure_yaml or configure: whether the pipeline can prepare
     * without a run context. Returns invalid_argument when a stage's
     * registration declares needs_run_context (StageRegistration), with
     * error.path at the first such stage and a message naming each of them;
     * success otherwise. Changes nothing, so prepare or check may follow. For
     * hosts that would call prepare(error); prepare still refuses the missing
     * scene and phases itself. An unconfigured or closed owner returns
     * invalid_argument.
     */
    Status check_without_run_context(config::Error& error) const noexcept;
    /**
     * Give the grid of a table antenna that was configured with node counts
     * only (IAntennaTable; curf.simulation.antenna.table with azimuth_count
     * and elevation_count) to the model named `model`. Allowed after configure
     * and before prepare, which refuses such a model without a grid. A name
     * that matches no model or a model without the interface is refused with
     * invalid_argument, as is everything IAntennaTable::load_table refuses;
     * a refusal changes nothing and its message stays valid until the next
     * call or destruction.
     */
    Status load_antenna_table(ParamString model, const AntennaTableGrid& grid) noexcept;
    /**
     * prepare(RunContext, ...) with the pipeline's run ID, logical device 0,
     * no allocator, no scene and no phase references.
     */
    Status prepare(config::Error& error) noexcept;
    /**
     * Prepare every model and stage and allocate the executor's pools. Run
     * identity and device must match the pipeline, otherwise
     * invalid_argument. A nonempty scene or phases pointer requires `owner` to
     * cover both stores until the last OutputLease is released
     * (invalid_argument without one). Allowed once, after a successful
     * configure_yaml or configure; a failure closes this owner. Under
     * execution.memory_plan the planned blocks then replace the authored ones
     * (see block_at), and plan_report still describes a planning failure
     * after the owner closes.
     */
    Status prepare(const RunContext& run,
                   const ContractOwner& owner,
                   config::Error& error) noexcept;
    /** CUDA graph counters; invalid_argument before prepare or after close. */
    Status graph_stats(GraphStats& out) const noexcept;
    /** Memory-plan summary; invalid_argument before prepare unless planning failed. */
    Status plan_report(PlanReport& out) const noexcept;
    /** Planning contributions of the prepared executor; 0 before prepare. */
    std::size_t plan_contribution_count() const noexcept;
    /** Contribution `index`; invalid_argument before prepare or for a bad index. */
    Status plan_contribution(std::size_t index, PlanContribution& out) const noexcept;
    /** Blocks that will run, after any planned repartition; 0 before configure. */
    std::size_t block_count() const noexcept;
    /** Header of run block `index`; invalid_argument before configure or out of range. */
    Status block_at(std::size_t index, BlockHeader& out) const noexcept;
    /**
     * Blocks as written in the pipeline document (with their epochs moved by each re-arm); 0
     * before configure. After a Session re-arm that changed the collection's window count,
     * the planned blocks of the new count: the document's partition no longer describes it.
     */
    std::size_t authored_block_count() const noexcept;
    /** Header of authored block `index`; invalid_argument before configure or out of range. */
    Status authored_block_at(std::size_t index, BlockHeader& out) const noexcept;
    /** Outputs named under execution.outputs; 0 before configure. */
    std::size_t output_count() const noexcept;
    /**
     * Stage and port names of output `index`; invalid_argument out of range.
     * Borrowed names stay valid until this owner is destroyed or closed.
     */
    Status output_at(std::size_t index, ParamString& stage, ParamString& port) const noexcept;
    /**
     * Run block `header` on the one-slot executor (OneSlotExecutor::step). A
     * header whose run ID differs, or a call before prepare, fails with
     * invalid_argument; after stop it fails with stopped.
     */
    StepResult step(const BlockHeader& header) noexcept;
    /** Progress the current block without blocking (OneSlotExecutor::poll). */
    StepResult poll() noexcept;
    /**
     * Whether the current block published this output; false also for an
     * unknown stage or port or while no output is available. It leaves the
     * failure origin unchanged.
     */
    bool published(ParamString stage, ParamString port) const noexcept;
    /**
     * Retain a published output of the current block. The lease keeps its
     * storage valid after drain and destruction of this owner. `out` must be
     * empty. An unknown endpoint, an unpublished output or a call before
     * prepare returns invalid_argument; a host output still being written
     * returns work_limit.
     */
    Status output(ParamString stage, ParamString port, OutputLease& out) noexcept;
    /**
     * After prepare: declare that this run stops before its last block, for
     * example on a signal. Idempotent. Later steps fail with
     * StatusCode::stopped; at drain, before any stage's finish, every stage
     * that implements IRunFaultObserver receives a stopped status (a run
     * fault takes its place), so output stages can mark their output
     * incomplete. A run that never calls it is unchanged. Before prepare it
     * returns invalid_argument.
     */
    Status stop() noexcept;
    /**
     * Wait for queued work and run every stage's finish (OneSlotExecutor::drain).
     * Retained outputs stay valid; work_limit then reports deferred destruction.
     * Before prepare it succeeds and does nothing.
     */
    Status drain() noexcept;

   private:
    // Session selects the queued executor before configuration and reaches
    // it through the session_* members.
    Composition(const ComposerOptions& options, bool queued) noexcept;
    Status session_consumer_streams(std::span<const Stream> streams) noexcept;
    StepResult session_push(const BlockHeader& header,
                            std::span<const InputBinding> inputs) noexcept;
    StepResult session_step() noexcept;
    Status session_pull(CompletedBlock& output) noexcept;
    Status session_endpoint(ParamString stage,
                            ParamString port_name,
                            bool input,
                            std::size_t& node_index,
                            std::size_t& port_index) const noexcept;
    Status session_deadline(std::chrono::steady_clock::time_point& out) const noexcept;
    Status session_rearm(const DwellUpdate& update) noexcept;
    Status session_restage(const DwellUpdate& update) noexcept;
    Status session_close() noexcept;

    struct Impl;
    Impl* impl_ = nullptr;
    friend class Session;
  };
}  // namespace curf
