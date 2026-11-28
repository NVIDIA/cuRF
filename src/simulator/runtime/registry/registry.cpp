// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Registry of model and stage types. Registrations are validated, retained
// through their RegistryOwner and looked up by type name. A plug-in's
// registration callback runs as one transaction: its additions and overrides
// are staged in `pending` and committed only if every add succeeds.
#include <algorithm>
#include <cstring>
#include <curf/simulator/runtime/registry.hpp>
#include <memory>
#include <new>
#include <vector>

namespace curf {
  namespace {
    Status allocation_failure() noexcept {
      return failure(StatusCode::out_of_memory, "registry setup allocation failed");
    }

    Status retain(RegistryOwner owner) noexcept {
      return owner.retain ? owner.retain(owner.state) : success();
    }

    void release(RegistryOwner owner) noexcept {
      if (owner.release) owner.release(owner.state);
    }

    // Names use [A-Za-z0-9_.:-] and at most `maximum` bytes.
    Status name_status(const char* name, std::size_t maximum) noexcept {
      if (!name || !name[0]) return invalid("registry name is empty");
      // A finite hard bound also protects a caller-supplied SIZE_MAX limit.
      const std::size_t bound = std::min<std::size_t>(maximum, 4096);
      for (std::size_t i = 0; i <= bound; ++i) {
        const auto byte = static_cast<unsigned char>(name[i]);
        if (!byte) return success();
        if (i == bound) return work_limit("registry name exceeds its byte limit");
        if ((byte < 'a' || byte > 'z') && (byte < 'A' || byte > 'Z') &&
            (byte < '0' || byte > '9') && byte != '_' && byte != '.' && byte != '-' && byte != ':')
          return invalid("registry name has invalid characters");
      }
      return work_limit("registry name exceeds its byte limit");
    }

    // Slot names and interfaces must be valid, and names unique.
    Status validate_slots(const ModelSlotInfo* slots,
                          std::int32_t count,
                          const RegistryLimits& bounds) noexcept {
      for (std::int32_t i = 0; i < count; ++i) {
        const ModelSlotInfo& slot = slots[i];
        Status status = name_status(slot.name, bounds.maximum_name_bytes);
        if (!is_ok(status)) return status;
        status = name_status(slot.interface_id, bounds.maximum_name_bytes);
        if (!is_ok(status)) return status;
        if (!slot.interface_major) return invalid("model slot has an invalid interface version");
        for (std::int32_t j = 0; j < i; ++j)
          if (!std::strcmp(slots[j].name, slot.name)) return invalid("model slot name is repeated");
      }
      return success();
    }

    Status validate_model(const ModelRegistration& item, const RegistryLimits& bounds) noexcept {
      Status status = name_status(item.info.type_name, bounds.maximum_name_bytes);
      if (!is_ok(status)) return status;
      status = name_status(item.info.interface_id, bounds.maximum_name_bytes);
      if (!is_ok(status)) return status;
      if (!item.info.interface_major || !item.schema || !item.factory.create ||
          !item.factory.destroy || !owner_valid(item.owner))
        return invalid("model registration has invalid interface, schema, factory or owner");
      if (item.info.reuse > ReusePolicy::immutable_model)
        return invalid("model reuse policy is invalid");
      if (item.model_count < 0 ||
          static_cast<std::size_t>(item.model_count) > bounds.maximum_model_slots)
        return work_limit("model slots exceed their limit");
      if (item.model_count && !item.models)
        return invalid("model slot metadata is null for a nonzero count");
      return validate_slots(item.models, item.model_count, bounds);
    }

    Status validate_stage(const StageRegistration& item, const RegistryLimits& bounds) noexcept {
      Status status = name_status(item.info.type_name, bounds.maximum_name_bytes);
      if (!is_ok(status)) return status;
      const StageInfo& info = item.info;
      if (!item.schema || !item.factory.create || !item.factory.destroy || !owner_valid(item.owner))
        return invalid("stage registration has invalid schema, factory or owner");
      if (info.input_count < 0 || info.output_count < 0 || info.model_count < 0)
        return invalid("stage metadata has a negative count");
      if (static_cast<std::size_t>(info.input_count) > bounds.maximum_ports_per_direction ||
          static_cast<std::size_t>(info.output_count) > bounds.maximum_ports_per_direction ||
          static_cast<std::size_t>(info.model_count) > bounds.maximum_model_slots)
        return work_limit("stage ports or model slots exceed their limit");
      if ((info.input_count && !info.inputs) || (info.output_count && !info.outputs) ||
          (info.model_count && !info.models))
        return invalid("stage metadata pointer is null for a nonzero count");
      if (info.capabilities & ~(kGraphCapturable | kHostStage | kStatefulAcrossBlocks))
        return invalid("stage capabilities have unsupported bits");
      if (info.reuse > ReusePolicy::gpu_complete) return invalid("stage reuse policy is invalid");
      if (info.workspace.minimum_bytes > info.workspace.preferred_bytes ||
          (info.workspace.policy != ScratchPolicy::per_slot &&
           info.workspace.policy != ScratchPolicy::shared_serialized))
        return invalid("stage workspace metadata is invalid");

      // Port and slot names must be valid and unique within their list.
      const auto check_ports = [&](const PortInfo* data, std::int32_t count) {
        for (std::int32_t i = 0; i < count; ++i) {
          Status result = name_status(data[i].name, bounds.maximum_name_bytes);
          if (!is_ok(result)) return result;
          if (!data[i].contract.id || !data[i].contract.major)
            return invalid("stage port has an invalid contract identity");
          for (std::uint8_t reserved : data[i].reserved)
            if (reserved) return invalid("stage port reserved bytes are nonzero");
          for (std::int32_t j = 0; j < i; ++j)
            if (!std::strcmp(data[j].name, data[i].name))
              return invalid("stage port name is repeated");
        }
        return success();
      };
      status = check_ports(info.inputs, info.input_count);
      if (!is_ok(status)) return status;
      status = check_ports(info.outputs, info.output_count);
      if (!is_ok(status)) return status;
      return validate_slots(info.models, info.model_count, bounds);
    }

    // One registered type; destroying the entry releases its owner reference.
    struct Entry {
      RegisteredKind kind;
      ModelRegistration model{};
      StageRegistration stage{};
      [[nodiscard]] RegistryOwner owner() const noexcept {
        return kind == RegisteredKind::model ? model.owner : stage.owner;
      }
      [[nodiscard]] const char* name() const noexcept {
        return kind == RegisteredKind::model ? model.info.type_name : stage.info.type_name;
      }
      [[nodiscard]] RegisteredType view() const noexcept {
        return {kind,
                name(),
                kind == RegisteredKind::model ? model.schema : stage.schema,
                kind == RegisteredKind::model ? &model : nullptr,
                kind == RegisteredKind::stage ? &stage : nullptr};
      }
      ~Entry() { release(owner()); }
    };

    using Entries = std::vector<std::unique_ptr<Entry>>;

    Entry* lookup(const Entries& entries, const char* name) noexcept {
      for (const std::unique_ptr<Entry>& entry : entries)
        if (!std::strcmp(entry->name(), name)) return entry.get();
      return nullptr;
    }
  }  // namespace

  struct Registry::Impl {
    Entries entries;
    Entries pending;  // Additions staged by the open transaction.
    bool transaction = false;
    bool overrides = false;
    Status first_failure = success();

    // Inside a transaction, remember the first failure so the whole plug-in
    // fails even if its callback ignores the returned Status.
    Status note(Status status) noexcept {
      if (transaction && is_ok(first_failure) && !is_ok(status)) first_failure = status;
      return status;
    }

    // Check that `name` can be added: no repeat within the transaction, no
    // existing name unless overrides are allowed, and room under maximum_types.
    Status preflight(const char* name, const RegistryLimits& bounds) noexcept {
      const bool exists = lookup(entries, name) != nullptr;
      if (transaction && lookup(pending, name))
        return note(invalid("registration repeats a type name"));
      if (exists && (!transaction || !overrides))
        return note(invalid("registered type name already exists; override was not authorized"));
      std::size_t additions = entries.size();
      for (const std::unique_ptr<Entry>& item : pending)
        if (!lookup(entries, item->name())) ++additions;
      if (!exists && additions >= bounds.maximum_types)
        return note(work_limit("registry type count exceeds its limit"));
      return success();
    }

    Status insert(std::unique_ptr<Entry> entry, const RegistryLimits& bounds) {
      const Status status = preflight(entry->name(), bounds);
      if (!is_ok(status)) return status;
      Entries& destination = transaction ? pending : entries;
      destination.push_back(std::move(entry));
      return success();
    }

    // Overrides replace their entry in place; new types are appended.
    void commit() {
      Entries next;
      next.reserve(entries.size() + pending.size());  // All allocation precedes mutation.
      for (std::unique_ptr<Entry>& existing : entries) {
        auto replacement = std::find_if(
            pending.begin(),
            pending.end(),
            [&](const std::unique_ptr<Entry>& candidate) {
              return candidate && (std::strcmp(candidate->name(), existing->name()) == 0);
            });
        next.push_back(replacement == pending.end() ? std::move(existing)
                                                    : std::move(*replacement));
      }
      for (std::unique_ptr<Entry>& item : pending)
        if (item) next.push_back(std::move(item));
      entries.swap(next);
      pending.clear();
    }
  };

  Registry::Registry(const RegistryLimits& bounds) noexcept : limits_(bounds) {}

  Registry::~Registry() { delete impl_; }

  Status Registry::add_model(const ModelRegistration& item) noexcept {
    Status status = validate_model(item, limits_);
    if (!is_ok(status)) return impl_ ? impl_->note(status) : status;
    if (!impl_ && !limits_.maximum_types)
      return work_limit("registry type count exceeds its limit");
    try {
      if (!impl_) impl_ = new Impl;
      status = impl_->preflight(item.info.type_name, limits_);
      if (!is_ok(status)) return status;
      status = retain(item.owner);
      if (!is_ok(status)) return impl_->note(status);
      std::unique_ptr<Entry> entry;
      try {
        entry = std::make_unique<Entry>(RegisteredKind::model, item, StageRegistration{});
      } catch (...) {
        release(item.owner);
        throw;
      }
      return impl_->insert(std::move(entry), limits_);
    } catch (const std::bad_alloc&) {
      return impl_ ? impl_->note(allocation_failure()) : allocation_failure();
    } catch (...) {
      return impl_ ? impl_->note(failure(StatusCode::internal, "registry setup failed"))
                   : failure(StatusCode::internal, "registry setup failed");
    }
  }

  Status Registry::add_stage(const StageRegistration& item) noexcept {
    Status status = validate_stage(item, limits_);
    if (!is_ok(status)) return impl_ ? impl_->note(status) : status;
    if (!impl_ && !limits_.maximum_types)
      return work_limit("registry type count exceeds its limit");
    try {
      if (!impl_) impl_ = new Impl;
      status = impl_->preflight(item.info.type_name, limits_);
      if (!is_ok(status)) return status;
      status = retain(item.owner);
      if (!is_ok(status)) return impl_->note(status);
      std::unique_ptr<Entry> entry;
      try {
        entry = std::make_unique<Entry>(RegisteredKind::stage, ModelRegistration{}, item);
      } catch (...) {
        release(item.owner);
        throw;
      }
      return impl_->insert(std::move(entry), limits_);
    } catch (const std::bad_alloc&) {
      return impl_ ? impl_->note(allocation_failure()) : allocation_failure();
    } catch (...) {
      return impl_ ? impl_->note(failure(StatusCode::internal, "registry setup failed"))
                   : failure(StatusCode::internal, "registry setup failed");
    }
  }

  Status Registry::register_plugin(curf_register_function callback,
                                   const curf_host_info& host,
                                   bool allow_override) noexcept {
    if (!callback)
      return impl_ ? impl_->note(invalid("registration callback is null"))
                   : invalid("registration callback is null");
    try {
      if (!impl_) impl_ = new Impl;
    } catch (const std::bad_alloc&) {
      return allocation_failure();
    }
    if (impl_->transaction)
      return impl_->note(invalid("nested registry transaction is not permitted"));

    impl_->transaction = true;
    impl_->overrides = allow_override;
    impl_->first_failure = success();
    Status status;
    try {
      const int result = callback(this, &host);
      status = impl_->first_failure;
      if (is_ok(status) && result)
        status = invalid("plug-in registration callback returned failure");
      if (is_ok(status)) impl_->commit();
    } catch (const std::bad_alloc&) {
      status = allocation_failure();
    } catch (...) {
      status = failure(StatusCode::internal, "plug-in registration callback threw an exception");
    }

    // Commit consumed `pending` on success; on failure this rolls it back.
    impl_->pending.clear();
    impl_->transaction = false;
    impl_->overrides = false;
    impl_->first_failure = success();
    return status;
  }

  std::size_t Registry::size() const noexcept { return impl_ ? impl_->entries.size() : 0; }

  Status Registry::at(std::size_t index, RegisteredType& out) const noexcept {
    if (!impl_ || index >= impl_->entries.size()) return invalid("registry index is out of range");
    out = impl_->entries[index]->view();
    return success();
  }

  Status Registry::find(const char* name, RegisteredType& out) const noexcept {
    const Status status = name_status(name, limits_.maximum_name_bytes);
    if (!is_ok(status)) return status;
    const Entry* entry = impl_ ? lookup(impl_->entries, name) : nullptr;
    if (!entry) return invalid("registered type was not found");
    out = entry->view();
    return success();
  }

  // The created object must report exactly the registered identity.
  Status Registry::create_model(const char* name,
                                const Params& params,
                                ModelObject& out) const noexcept {
    if (out.object) return invalid("model output handle must be empty");
    RegisteredType type{};
    Status status = find(name, type);
    if (!is_ok(status)) return status;
    if (!type.model) return invalid("requested registered type is not a model");
    const ModelRegistration& item = *type.model;
    status = retain(item.owner);
    if (!is_ok(status)) return status;
    IModel* object = nullptr;
    status = item.factory.create(item.factory.state, params, object);
    if (!is_ok(status) || !object) {
      if (object) item.factory.destroy(item.factory.state, object);
      release(item.owner);
      return !is_ok(status) && !object
                 ? status
                 : failure(StatusCode::internal, "model factory violated its output contract");
    }
    const ModelInfo info = object->info();
    if (!info.type_name || !info.interface_id ||
        std::strcmp(info.type_name, item.info.type_name) != 0 ||
        std::strcmp(info.interface_id, item.info.interface_id) != 0 ||
        info.interface_major != item.info.interface_major ||
        info.interface_minor != item.info.interface_minor ||
        info.capabilities != item.info.capabilities || info.reuse > ReusePolicy::immutable_model ||
        info.reuse > item.info.reuse) {
      item.factory.destroy(item.factory.state, object);
      release(item.owner);
      return invalid("created model identity differs from its registered metadata");
    }
    out = {object, item.factory, item.owner};
    return success();
  }

  // The created stage must pass stage validation and report the registered
  // ports, slots, capabilities and workspace; its reuse may only be stricter.
  Status Registry::create_stage(const char* name,
                                const Params& params,
                                StageObject& out) const noexcept {
    if (out.object) return invalid("stage output handle must be empty");
    RegisteredType type{};
    Status status = find(name, type);
    if (!is_ok(status)) return status;
    if (!type.stage) return invalid("requested registered type is not a stage");
    const StageRegistration& item = *type.stage;
    status = retain(item.owner);
    if (!is_ok(status)) return status;
    IStage* object = nullptr;
    status = item.factory.create(item.factory.state, params, object);
    if (!is_ok(status) || !object) {
      if (object) item.factory.destroy(item.factory.state, object);
      release(item.owner);
      return !is_ok(status) && !object
                 ? status
                 : failure(StatusCode::internal, "stage factory violated its output contract");
    }
    const StageInfo info = object->info();
    StageRegistration returned = item;
    returned.info = info;
    status = validate_stage(returned, limits_);
    bool agrees = is_ok(status) && (std::strcmp(info.type_name, item.info.type_name) == 0) &&
                  info.capabilities == item.info.capabilities && info.reuse <= item.info.reuse &&
                  info.input_count == item.info.input_count &&
                  info.output_count == item.info.output_count &&
                  info.model_count == item.info.model_count &&
                  info.workspace.minimum_bytes == item.info.workspace.minimum_bytes &&
                  info.workspace.preferred_bytes == item.info.workspace.preferred_bytes &&
                  info.workspace.persistent_bytes == item.info.workspace.persistent_bytes &&
                  info.workspace.policy == item.info.workspace.policy;
    const auto same_ports = [](const PortInfo* left, const PortInfo* right, std::int32_t count) {
      for (std::int32_t i = 0; i < count; ++i)
        if (std::strcmp(left[i].name, right[i].name) != 0 ||
            left[i].contract.id != right[i].contract.id ||
            left[i].contract.major != right[i].contract.major ||
            left[i].contract.minor != right[i].contract.minor ||
            left[i].optional != right[i].optional)
          return false;
      return true;
    };
    if (agrees)
      agrees = same_ports(info.inputs, item.info.inputs, info.input_count) &&
               same_ports(info.outputs, item.info.outputs, info.output_count);
    for (std::int32_t i = 0; agrees && i < info.model_count; ++i) {
      const ModelSlotInfo& left = info.models[i];
      const ModelSlotInfo& right = item.info.models[i];
      agrees = (std::strcmp(left.name, right.name) == 0) &&
               (std::strcmp(left.interface_id, right.interface_id) == 0) &&
               left.interface_major == right.interface_major &&
               left.interface_minor == right.interface_minor &&
               left.required_capabilities == right.required_capabilities &&
               left.optional == right.optional && left.repeated == right.repeated;
    }
    if (!agrees) {
      item.factory.destroy(item.factory.state, object);
      release(item.owner);
      return invalid("created stage metadata differs from its registered metadata");
    }
    out = {object, item.factory, item.owner};
    return success();
  }

  void destroy_model(ModelObject& object) noexcept {
    if (!object.object) return;
    object.factory.destroy(object.factory.state, object.object);
    release(object.owner);
    object = {};
  }

  void destroy_stage(StageObject& object) noexcept {
    if (!object.object) return;
    object.factory.destroy(object.factory.state, object.object);
    release(object.owner);
    object = {};
  }
}  // namespace curf
