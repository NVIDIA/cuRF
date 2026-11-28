// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Declares RunContextOwner, the run identity, an empty-cloud scene
 * snapshot and ideal clock/phase stores read from a run-context document
 * (YAML text or a tree of SI values), for Composition::prepare.
 */
#pragma once

#include <curf/simulation/conventions.hpp>
#include <curf/simulator/runtime/composer.hpp>

namespace curf {
  /**
   * Owns one parsed run context. Parsing and validation make no CUDA calls.
   * GPU use is registered only through the ContractOwner callbacks during
   * execution. Move-only; the storage lives until this object and every
   * retained owner() token are released. An empty (default or moved-from)
   * object fails context and drain with invalid_argument.
   */
  class CURF_RUNTIME_EXPORT RunContextOwner {
   public:
    RunContextOwner() noexcept = default;
    ~RunContextOwner();
    /// @{
    /** Moves the context storage; `other` becomes empty. Assignment releases the current one first.
     */
    RunContextOwner(RunContextOwner&& other) noexcept;
    RunContextOwner& operator=(RunContextOwner&& other) noexcept;
    /// @}
    RunContextOwner(const RunContextOwner&) = delete;
    RunContextOwner& operator=(const RunContextOwner&) = delete;

    /**
     * Parse a run-context document of at most limits.max_input_bytes and at
     * most 128 KiB against schema(), then check
     * its semantic bounds: the frame CRS, the clock and phase stores and the
     * scene. A refusal (invalid_argument, work_limit or out_of_memory) names
     * its location in `error`. `output` is unchanged on failure.
     */
    static Status from_yaml(ParamString input,
                            RunContextOwner& output,
                            config::Error& error,
                            const config::Limits& limits = {}) noexcept;
    /**
     * As from_yaml, from an in-memory tree of the same document instead of
     * YAML text, with no YAML processing. `input` holds plain values: the
     * lengths under `frame` are numbers in meters, not quantity strings or
     * `{value, unit}` maps. It is validated against schema() with
     * config::normalize_params and read only during this call. The same
     * semantic checks as from_yaml follow, and a success gives an owner that
     * behaves as one from from_yaml with the same values. limits.max_depth,
     * max_nodes and max_string_bytes bound the tree; there is no text, so
     * max_input_bytes and the 128 KiB bound of from_yaml do not apply. A
     * refusal (invalid_argument, including a value of the wrong kind at that
     * field's path, work_limit or out_of_memory) names its location in
     * `error`. `output` is unchanged on failure.
     */
    static Status from_params(const Params& input,
                              RunContextOwner& output,
                              config::Error& error,
                              const config::Limits& limits = {}) noexcept;
    /** Parameter schema of the run-context document. */
    static const ParamSchema& schema() noexcept;
    /** Whether this object holds a parsed context. */
    bool valid() const noexcept { return state_ != nullptr; }
    /**
     * The RunContext for prepare: run ID, logical device 0, no allocator, and
     * borrowed scene and phase stores that owner() covers.
     */
    Status context(RunContext& output) const noexcept;
    /**
     * Run, scenario and scene version must match every configured block of
     * `composition`; a mismatch, an empty context or a pipeline without blocks
     * returns invalid_argument with the location in `error`.
     */
    Status check_composition(const Composition& composition, config::Error& error) const noexcept;
    /**
     * Borrowed token covering the scene and phases; retain it before storing
     * it. At most 256 distinct raw CUDA streams can be registered (work_limit
     * beyond), each on logical device 0, and each must outlive its uses
     * and the first completed drain. An empty object returns an empty token.
     */
    ContractOwner owner() const noexcept;
    /**
     * Stop new uses, wait for every registered stream, and report the first
     * error; later registrations return work_limit. Repeated drains return
     * the stored result without CUDA calls. A failed registration or an
     * unproven stream tail leaves the storage allocated forever.
     */
    Status drain() noexcept;

   private:
    struct State;
    // Builds the stores from a normalized run-context document; on failure
    // `output` is unchanged.
    static void build(const Params& root, RunContextOwner& output);
    State* state_ = nullptr;
  };
}  // namespace curf
