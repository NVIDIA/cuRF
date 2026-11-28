// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Declares the registry of model and stage types by name.
 *
 * Built-ins and plug-ins register a type's metadata, parameter schema and
 * factory; the composer creates objects from it. Owner callbacks keep plug-in
 * storage alive.
 */
#pragma once

#include <cstddef>
#include <curf/simulator/config/schema.hpp>
#include <curf/simulator/runtime/plugin.hpp>
#include <curf/simulator/stage.hpp>

namespace curf {
  /**
   * Metadata and factory state are immutable borrowed storage. A nonempty
   * owner keeps that storage alive through registry entries and until every
   * created object is destroyed. An empty owner requires process-lifetime
   * metadata and factory state. retain and release are either both set or
   * both null (then state must be null too); a failing retain fails the
   * registration or creation that needed it.
   */
  struct RegistryOwner {
    void* state = nullptr;  ///< passed to retain and release
    Status (*retain)(void* state) noexcept = nullptr;
    void (*release)(void* state) noexcept = nullptr;
  };

  /** Whether `owner` is empty or has both callbacks, as RegistryOwner requires. */
  inline bool owner_valid(const RegistryOwner& owner) noexcept {
    return ((owner.retain != nullptr) && (owner.release != nullptr)) ||
           ((owner.state == nullptr) && (owner.retain == nullptr) && (owner.release == nullptr));
  }

  /**
   * Creates and destroys one model type. create receives the normalized
   * parameters, borrowed for the call, and on success returns a new object in
   * `out`; on failure it returns an error and leaves `out` null. destroy
   * frees an object that create returned.
   */
  struct ModelFactory {
    void* state;  ///< passed to create and destroy
    Status (*create)(void* state, const Params& params, IModel*& out) noexcept;
    void (*destroy)(void* state, IModel* model) noexcept;
  };

  /** Creates and destroys one stage type, with the rules of ModelFactory. */
  struct StageFactory {
    void* state;
    Status (*create)(void* state, const Params& params, IStage*& out) noexcept;
    void (*destroy)(void* state, IStage* stage) noexcept;
  };

  /**
   * One model type. `models` declares the model's own slots, like a stage's;
   * a model with slots implements IModelBinder. The slot array is borrowed
   * like `info`.
   */
  struct ModelRegistration {
    ModelInfo info;
    const ParamSchema* schema;  ///< schema of the type's parameters; required
    ModelFactory factory;
    RegistryOwner owner;
    const ModelSlotInfo* models = nullptr;
    std::int32_t model_count = 0;
  };

  /**
   * One stage type. `derives_capacity` declares that the stage implements
   * IStageCapacity, so a pipeline config authors no output capacities or host
   * copies for it. The composer refuses a created stage whose declaration
   * disagrees. `needs_run_context` declares that the stage's prepare refuses
   * a RunContext without a scene and phase references; a host can then refuse
   * such a pipeline before preparing it (Composition::check_without_run_context).
   * prepare still makes its own check.
   */
  struct StageRegistration {
    StageInfo info;
    const ParamSchema* schema;  ///< schema of the type's parameters; required
    StageFactory factory;
    RegistryOwner owner;
    bool derives_capacity = false;
    bool needs_run_context = false;
  };

  /** Registry bounds; exceeding one returns work_limit. */
  struct RegistryLimits {
    std::size_t maximum_types = 4096;
    std::size_t maximum_name_bytes = 127;
    std::size_t maximum_ports_per_direction = 256;
    std::size_t maximum_model_slots = 256;
  };

  /** Whether a registry entry is a model or a stage type. */
  enum class RegisteredKind : unsigned char { model, stage };

  /** Borrowed view of one entry; exactly one of `model` and `stage` is set. */
  struct RegisteredType {
    RegisteredKind kind;
    const char* name;
    const ParamSchema* schema;
    const ModelRegistration* model;
    const StageRegistration* stage;
  };

  /**
   * A created model with its factory and one owner reference. Create needs
   * an empty handle; success transfers one reference, failure leaves the
   * handle unchanged and holds none. Copies borrow that one reference.
   * Destroy exactly once with destroy_model, which works even after the
   * registry is gone. A failing factory must return nullptr and own no
   * object.
   */
  struct ModelObject {
    IModel* object = nullptr;
    ModelFactory factory{};
    RegistryOwner owner{};
  };

  /** A created stage with its factory and one owner reference, as ModelObject. */
  struct StageObject {
    IStage* object = nullptr;
    StageFactory factory{};
    RegistryOwner owner{};
  };

  /**
   * Destroy the model through its factory, release its owner reference and
   * empty the handle. An empty handle is left alone.
   */
  CURF_RUNTIME_EXPORT void destroy_model(ModelObject& object) noexcept;
  /** Destroy the stage as destroy_model does. */
  CURF_RUNTIME_EXPORT void destroy_stage(StageObject& object) noexcept;

  /**
   * Model and stage types by name. Names use [A-Za-z0-9_.:-] and at most
   * maximum_name_bytes bytes; an empty or invalid name returns
   * invalid_argument and a longer one work_limit. Setup calls require
   * external serialization. Destroying the registry releases its owner
   * references; created objects keep their own.
   */
  class CURF_RUNTIME_EXPORT Registry {
   public:
    /** Creates an empty registry bounded by `bounds`. */
    explicit Registry(const RegistryLimits& bounds = {}) noexcept;
    ~Registry();
    Registry(const Registry&) = delete;
    Registry& operator=(const Registry&) = delete;

    /**
     * Add one model type, retaining its owner. invalid_argument for invalid
     * metadata (name, interface, schema, factory, owner, reuse or slots) or
     * a name that already exists without an authorized override; work_limit
     * when a limit is exceeded.
     */
    Status add_model(const ModelRegistration& item) noexcept;
    /**
     * Add one stage type, with the rules of add_model. Stage metadata must
     * also have valid ports (unique names, valid contracts, zero reserved
     * bytes), known capability bits, a reuse policy other than
     * immutable_model and valid workspace requirements.
     */
    Status add_stage(const StageRegistration& item) noexcept;
    /**
     * Run a built-in or plug-in registration callback as one transaction.
     * The callback must return zero and every add must succeed; otherwise
     * all of its additions and overrides are rolled back. Repeating a name
     * within one transaction always fails. With allow_override an existing
     * name is replaced in place. A null callback or a nested call returns
     * invalid_argument; a callback that throws returns internal.
     */
    Status register_plugin(curf_register_function callback,
                           const curf_host_info& host,
                           bool allow_override = false) noexcept;
    /** Number of registered types. */
    std::size_t size() const noexcept;
    /**
     * Entry `index` in registration order (an override keeps its position);
     * invalid_argument out of range. Borrowed views expire at the next
     * successful mutation or registry destruction.
     */
    Status at(std::size_t index, RegisteredType& out) const noexcept;
    /** Entry named `name`; invalid_argument when it is not registered. */
    Status find(const char* name, RegisteredType& out) const noexcept;
    /**
     * Create a model of type `name` with its factory. Params must already be
     * normalized against the type's schema; no runtime preparation is done.
     * invalid_argument for a nonempty `out`, an unknown name, a stage type,
     * or a created object whose info() differs from the registration (its
     * reuse may only be stricter). A factory refusal keeps its status; a
     * factory that breaks its output contract yields internal.
     */
    Status create_model(const char* name, const Params& params, ModelObject& out) const noexcept;
    /**
     * Create a stage of type `name`, with the rules of create_model. The
     * created stage's info() must match the registered ports, slots,
     * capabilities and workspace.
     */
    Status create_stage(const char* name, const Params& params, StageObject& out) const noexcept;

   private:
    struct Impl;
    Impl* impl_ = nullptr;
    RegistryLimits limits_;
  };
}  // namespace curf
