// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Composition: turns one schema-one pipeline document, YAML text or a tree of
// SI values, into a sealed Pipeline and runs it. configure_yaml and configure
// load plug-ins, validate models, stages, flows and execution options against
// the registry, then construct and connect the stage objects. prepare() builds
// either the one-slot executor (Composition) or the queued executor (Session),
// optionally with a planned memory layout.
// A Session's rearm restarts the prepared pipeline for its next dwell; its
// restage stages the configured dwell again before any of its blocks was pushed.
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <curf/core/tensor.hpp>
#include <curf/simulation/interfaces.hpp>
#include <curf/simulator/config/params.hpp>
#include <curf/simulator/runtime/capacity.hpp>
#include <curf/simulator/runtime/planning.hpp>
#include <curf/simulator/runtime/run_outcome.hpp>
#include <curf/simulator/runtime/session.hpp>
#include <utility>

#include "internal.hpp"

namespace curf {
  namespace {
    using namespace composer_detail;

    constexpr Params kEmptyObject{ParamKind::object, {.object = {nullptr, 0}}};

    // Why `model` does not satisfy `slot`, or empty when it does: the same
    // interface ID and major version, at least the slot's minor version and
    // every required capability bit. Missing IEnvironmentModel bits are named
    // as fields; other interfaces' bits are given as a hexadecimal mask.
    std::string slot_mismatch(const ModelInfo& model, const ModelSlotInfo& slot) {
      const std::string type = model.type_name ? model.type_name : "";
      if (std::strcmp(model.interface_id, slot.interface_id) != 0)
        return "model " + type + " implements " + model.interface_id + "; slot " + slot.name +
               " takes " + slot.interface_id;
      const auto version = [](std::uint32_t major, std::uint32_t minor) {
        return std::to_string(major) + "." + std::to_string(minor);
      };
      if (model.interface_major != slot.interface_major ||
          model.interface_minor < slot.interface_minor)
        return "model " + type + " implements " + model.interface_id + " " +
               version(model.interface_major, model.interface_minor) + "; slot " + slot.name +
               " needs " + version(slot.interface_major, slot.interface_minor) +
               " or a later minor version";
      const std::uint32_t missing = slot.required_capabilities & ~model.capabilities;
      if (!missing) return {};
      if (std::strcmp(slot.interface_id, "IEnvironmentModel") == 0) {
        static constexpr std::pair<std::uint32_t, const char*> kFields[] = {
            {kEnvElevation, "elevation"},
            {kEnvSlope, "slope"},
            {kEnvOrbitalVelocity, "orbital_velocity"},
            {kEnvWetness, "wetness"},
            {kEnvWindVelocity, "wind_velocity"},
            {kEnvRainRate, "rain_rate"},
            {kEnvDisplacement, "displacement"},
            {kEnvJacobian, "jacobian"},
            {kEnvVelocityDivergence, "velocity_divergence"},
            {kEnvLandCover, "land_cover"},
            {kEnvCanopy, "canopy"},
            {kEnvSoilRoughness, "soil_roughness"},
            {kEnvRowDirection, "row_direction"},
            {kEnvFilmElasticity, "film_elasticity"},
            {kEnvBubbleFraction, "bubble_fraction"},
            {kEnvFoamCoverage, "foam_coverage"},
            {kEnvAmbientSlope, "ambient_slope"}};
        std::string names;
        std::uint32_t named = 0;
        for (const auto& [bit, name] : kFields)
          if (missing & bit) {
            names += (names.empty() ? "" : ", ") + std::string(name);
            named |= bit;
          }
        if (named == missing)
          return "model " + type + " lacks fields that slot " + slot.name + " needs: " + names;
      }
      char mask[16];
      std::snprintf(mask, sizeof(mask), "0x%x", static_cast<unsigned>(missing));
      return "model " + type + " lacks capability bits " + mask + " of " + slot.interface_id +
             " that slot " + slot.name + " requires";
    }

    // An RNG key word: an integer, or "0x" followed by 16 hexadecimal digits.
    std::uint64_t rng_word(const Params& value, const std::string& path) {
      if (value.kind == ParamKind::integer) return static_cast<std::uint64_t>(integer(value, path));
      const std::string text = string(value, path);
      if (text.size() != 18 || text.substr(0, 2) != "0x")
        reject(path, "RNG word requires an integer or 0x followed by 16 hexadecimal digits");
      std::uint64_t result = 0;
      for (const char digit : text.substr(2)) {
        std::uint64_t nibble = 0;
        if (digit >= '0' && digit <= '9')
          nibble = static_cast<std::uint64_t>(digit - '0');
        else if (digit >= 'a' && digit <= 'f')
          nibble = static_cast<std::uint64_t>(digit - 'a') + 10;
        else if (digit >= 'A' && digit <= 'F')
          nibble = static_cast<std::uint64_t>(digit - 'A') + 10;
        else
          reject(path, "RNG word contains a non-hexadecimal digit");
        result = (result << 4) | nibble;
      }
      return result;
    }

    // The authored document and every normalized parameter document. Created
    // objects borrow Params from these, so they must outlive every object.
    struct Documents {
      DocumentPtr authored;
      std::vector<DocumentPtr> normalized;
    };

    // Wraps a factory's RegistryOwner so the object also keeps the parsed
    // documents alive. The original reference is released with the wrapper.
    struct BorrowedOwner {
      std::atomic<std::size_t> references{1};
      RegistryOwner original{};
      std::shared_ptr<Documents> documents;

      ~BorrowedOwner() {
        if (original.state) original.release(original.state);
      }

      RegistryOwner handle() noexcept {
        return {this,
                [](void* state) noexcept {
                  BorrowedOwner& owner = *static_cast<BorrowedOwner*>(state);
                  std::size_t count = owner.references.load();
                  do {
                    if (count == std::numeric_limits<std::size_t>::max())
                      return failure(StatusCode::work_limit, "composition owner reference limit");
                  } while (!owner.references.compare_exchange_weak(count, count + 1));
                  return success();
                },
                [](void* state) noexcept {
                  auto* owner = static_cast<BorrowedOwner*>(state);
                  if (owner->references.fetch_sub(1) == 1) delete owner;
                }};
      }
    };

    void keep_documents(RegistryOwner& original, const std::shared_ptr<Documents>& documents) {
      auto owner = std::make_unique<BorrowedOwner>();
      owner->documents = documents;
      owner->original = original;  // Transfer exactly the already-acquired reference.
      original = owner->handle();
      // The handle owns the object now; its release callback deletes it.
      owner.release();  // NOLINT(bugprone-unused-return-value)
    }

    // One model bound to a slot; a repeated slot has one per list entry.
    struct SlotBinding {
      std::size_t slot = 0, model = 0;
    };

    // One named entry under `models:`. `models` binds its own slots.
    struct Model {
      std::string name, type, path;
      const ModelRegistration* registration = nullptr;
      const ParamSchema* schema = nullptr;
      const Params* params = nullptr;
      const Params* bindings = nullptr;
      std::vector<SlotBinding> models;  // In slot order, then list order.
      ModelObject handle{};
      IModel* identity = nullptr;
      bool used = false;
      // The parameters a re-arm replaced (IParamUpdate), normalized; `params` until then.
      DocumentPtr replaced;
      [[nodiscard]] const Params& current() const noexcept {
        return replaced ? config::params(*replaced) : *params;
      }
      ~Model() { destroy_model(handle); }
    };

    // Declared byte and tensor capacity of one port. `names` and `offsets`
    // give each tensor's contract field.
    struct Capacity {
      std::size_t bytes = 0;
      std::vector<std::string> names;
      std::vector<TensorSpec> tensors;
      std::vector<std::size_t> offsets;
      // A deriving producer's description of its SignalBlock stream.
      bool described = false;
      SignalDescription signal{};
      // A deriving producer's range or range-Doppler axes.
      bool has_axes = false;
      MapAxes axes{};
      // A deriving producer's mechanisms behind a carrier or signal stream.
      bool has_mechanisms = false;
      MechanismList mechanisms{};
    };

    // One named entry under `stages:`.
    struct Node {
      std::string name, type, path;
      const StageRegistration* registration = nullptr;
      const Params* params = nullptr;
      StageObject handle{};
      std::vector<SlotBinding> models;  // In slot order, then list order.
      std::vector<Capacity> capacities;
      std::vector<Capacity> input_capacities;
      std::vector<bool> input_declared, output_declared;
      std::vector<HostCopySpec> host_copies;
      std::vector<HostCopyBinding> planned_host_copies;
      // Authored output capacities or host copies; a deriving stage has neither.
      bool capacity_authored = false;
      std::size_t stream = 0;
      // The created stage, which the Pipeline owns once it is added.
      IStage* stage = nullptr;
      ~Node() { destroy_stage(handle); }
    };

    struct Edge {
      std::size_t producer, output, consumer, input;
      std::string path;
    };

    struct Endpoint {
      std::size_t node, port;
    };

    std::size_t port(const PortInfo* ports,
                     std::size_t count,
                     std::string_view name,
                     const std::string& path) {
      for (std::size_t i = 0; i < count; ++i)
        if (name == ports[i].name) return i;
      reject(path, "unknown port name");
    }

    DType dtype(const Params& value, const std::string& path) {
      const std::string name = string(value, path);
      // Listed in DType enumerator order; value 2 is retired.
      constexpr const char* names[] = {"f32",
                                       "f64",
                                       nullptr,
                                       "c64",
                                       "c128",
                                       "ci16",
                                       "i8",
                                       "i16",
                                       "i32",
                                       "i64",
                                       "u8",
                                       "u16",
                                       "u32",
                                       "u64"};
      for (std::size_t i = 0; i < std::size(names); ++i)
        if (names[i] && name == names[i]) return static_cast<DType>(i);
      reject(path, "unknown tensor dtype");
    }

    // A host-copy target is always pinned host memory and cannot name a device.
    TensorSpec tensor(const Params& value, const std::string& path, bool host_copy) {
      keys(value,
           host_copy ? std::initializer_list<std::string_view>{"dtype", "shape"}
                     : std::initializer_list<std::string_view>{"dtype", "shape", "device"},
           path);
      TensorSpec spec{};
      spec.dtype = dtype(required(value, "dtype", path), path + ".dtype");
      spec.device = host_copy ? Device::host_pinned : Device::cuda;
      if (const Params* device = find(value, "device", path)) {
        const std::string name = string(*device, path + ".device");
        if (name == "cuda")
          spec.device = Device::cuda;
        else if (name == "host_pinned")
          spec.device = Device::host_pinned;
        else if (name == "host")
          spec.device = Device::host;
        else
          reject(path + ".device", "unsupported tensor device", StatusCode::not_supported);
      }

      const ParamList shape = list(required(value, "shape", path), path + ".shape");
      if (shape.size > kMaxTensorRank) reject(path + ".shape", "tensor rank exceeds SDK limit");
      spec.rank = static_cast<std::uint8_t>(shape.size);
      for (std::size_t i = 0; i < shape.size; ++i)
        spec.shape[i] = integer(shape.data[i], path + ".shape[" + std::to_string(i) + "]");

      // Use the core overflow/dtype/shape validator without allocating a tensor.
      TensorLayout description{};
      checked(dense_layout(spec.dtype,
                           std::span<const std::int64_t>(spec.shape, spec.rank),
                           description),
              path);
      return spec;
    }

    bool same_tensor(const TensorSpec& left, const TensorSpec& right) {
      return left.dtype == right.dtype && left.rank == right.rank &&
             std::equal(left.shape, left.shape + left.rank, right.shape);
    }
  }  // namespace

  // Members are declared in setup order and destroyed in reverse (the loader
  // before the registry it uses); a single instance makes the padding immaterial.
  struct Composition::Impl {  // NOLINT(clang-analyzer-optin.performance.Padding)
    ComposerOptions options;
    std::string installed_directory;
    std::unique_ptr<Registry> registry;
    std::unique_ptr<PluginLoader> loader;
    std::shared_ptr<Documents> documents;
    std::vector<std::unique_ptr<Model>> models;
    std::vector<std::unique_ptr<Node>> nodes;
    std::vector<Edge> edges;
    std::vector<BlockHeader> blocks;
    std::vector<Endpoint> report_outputs;
    ExecutorOptions execution{};
    QueuedExecutorOptions overlap_options{};
    std::array<Stream, 2> consumer_streams{};
    std::size_t consumer_stream_count = 0;
    bool consumer_prepare_started = false;
    GraphOptions graph_options{};
    PlanningOptions planning_options{};
    PlanReport planning_failure{};
    bool planning_failure_valid = false;
    bool planned_mode = false, repartitioned = false;
    // After repartition this holds the authored headers and `blocks` the planned ones. A
    // re-arm that changes the collection's window count makes the new planned blocks the
    // authored ones too (repartitioned is then false).
    std::vector<BlockHeader> planned_blocks;
    // Windows per block of the memory plan's selected shape (planned mode, after prepare).
    std::int32_t planned_shape = 0;
    // Transmit rows a block's storage holds: the largest block's at configure, and the memory
    // plan's shape in planned mode. A re-arm's blocks are checked against it, not against the
    // current blocks' rows, which follow the collection and may have shrunk.
    std::int32_t prepared_rows = 0;
    bool queued_mode = false;
    std::vector<Endpoint> ingress;
    std::vector<std::int64_t> release_offsets;
    double replay_rate_hz = 0;
    bool real_time = false, pacing_started = false;
    // stop() was called: no further block is admitted.
    bool stopped = false;
    std::chrono::steady_clock::time_point pacing_origin;
    std::size_t admitted = 0;
    std::uint64_t run_id = 0;
    // Re-arm refusal text, valid until the next rearm.
    char rearm_message[512] = {};
    // The run fault of a failed restore of a re-arm's parameters: its own buffer, since the
    // refusal the re-arm returns may point into rearm_message.
    char restore_message[512] = {};
    // Session re-arm bookkeeping, sized at prepare: the blocks sorted by
    // block index (with their position) and which of them this dwell pushed.
    // A push of an unknown or already pushed block marks the dwell stray.
    std::vector<std::pair<std::int64_t, std::size_t>> block_order;
    std::vector<std::uint8_t> block_pushed;
    std::size_t pushed_distinct = 0;
    bool pushed_stray = false;
    // A re-arm started a later collection, so the configured one can no longer be restaged.
    bool rearmed = false;
    // Model names in sorted order with each model's position in `models`, built
    // at the first re-arm that names motion models.
    std::vector<std::pair<std::string_view, std::size_t>> model_index;
    std::unique_ptr<Pipeline> pipeline;
    std::unique_ptr<OneSlotExecutor> one_slot_executor;
    std::unique_ptr<QueuedExecutor> queued_executor;
    Status setup_status = success();
    Status preparation_failure = success();
    CompositionFailureOrigin origin = CompositionFailureOrigin::none;
    bool configured = false, closed = false, truth_enabled = true;
    // The pipeline came from configure (a tree of SI values), not configure_yaml.
    bool si_values = false;

    explicit Impl(const ComposerOptions& value, bool queued) : options(value), queued_mode(queued) {
      // Own the installed directory string; the caller's pointer is borrowed.
      if (options.loader.installed_directory) {
        installed_directory = options.loader.installed_directory;
        options.loader.installed_directory = installed_directory.c_str();
      }
      registry = std::make_unique<Registry>(options.registry);
      loader = std::make_unique<PluginLoader>(*registry, options.loader);
      if (options.builtins)
        setup_status = registry->register_plugin(options.builtins, plugin_host_info());
      if (!is_ok(setup_status)) origin = CompositionFailureOrigin::internal;
    }

    ~Impl() { close(); }

    void clear_consumer_streams() noexcept {
      consumer_stream_count = 0;
      execution.external_streams = nullptr;
      execution.external_stream_count = 0;
      overlap_options.resources.external_streams = nullptr;
      overlap_options.resources.external_stream_count = 0;
      // Prepared executor state and leases hold their own Stream copies, so
      // resetting these does not affect them.
      for (Stream& stream : consumer_streams) stream.reset();
    }

    // Teardown after a failure, a check or destruction: the caller already has
    // its status, so a drain failure here has nowhere to go.
    void close() noexcept {
      if (one_slot_executor) static_cast<void>(one_slot_executor->drain());
      if (queued_executor) static_cast<void>(queued_executor->drain());
      one_slot_executor.reset();
      queued_executor.reset();
      clear_consumer_streams();
      pipeline.reset();
      nodes.clear();
      models.clear();
      documents.reset();
      loader.reset();
      registry.reset();
      closed = true;
      configured = false;
    }

    // Success clears the failure origin; failure keeps the one set before it.
    Status finish(Status status) noexcept {
      if (is_ok(status)) origin = CompositionFailureOrigin::none;
      return status;
    }

    StepResult finish(StepResult result) noexcept {
      if (result.state != StepState::failed) origin = CompositionFailureOrigin::none;
      return result;
    }

    // Find a reportable output port by stage and port name. This lookup runs
    // during execution, so it builds no path strings and allocates nothing.
    bool output_endpoint(ParamString stage,
                         ParamString port_name,
                         std::size_t& node_index,
                         std::size_t& port_index) const noexcept {
      if ((!stage.data && stage.size) || (!port_name.data && port_name.size) || stage.size > 127 ||
          port_name.size > 4096)
        return false;
      const std::string_view stage_view(stage.data ? stage.data : "", stage.size);
      const std::string_view port_view(port_name.data ? port_name.data : "", port_name.size);
      std::size_t index = 0;
      for (; index < nodes.size(); ++index)
        if (nodes[index]->name == stage_view) break;
      if (index == nodes.size()) return false;
      const StageInfo& info = nodes[index]->registration->info;
      std::size_t output = 0;
      for (; output < static_cast<std::size_t>(info.output_count); ++output)
        if (port_view == info.outputs[output].name) break;
      if (output == static_cast<std::size_t>(info.output_count)) return false;
      if (!truth_enabled && info.outputs[output].contract == kTruthRecordId) return false;
      node_index = index;
      port_index = output;
      return true;
    }

    void require_open(const std::string& path) {
      origin = CompositionFailureOrigin::internal;
      checked(setup_status, path);
      if (closed || configured || !registry || !loader)
        reject(path, "composition configuration is closed");
    }

    void load(const PluginRequest& request, const std::string& path) {
      const CompositionFailureOrigin resume = origin;
      require_open(path);
      PluginError error{};
      origin = CompositionFailureOrigin::plugin;
      Status status = loader->load(request, error);
      if (!is_ok(status)) reject(path, error.message, status.code);
      origin = resume;
    }

    // Normalize authored params against a type's schema. A tree from
    // configure already holds SI values; YAML text may carry quantities. The
    // result lives in `documents` for the lifetime of every created object.
    const Params& normalize(const ParamSchema& schema,
                            const Params& authored,
                            const std::string& path) {
      config::Error error{};
      config::Document* result = nullptr;
      checked(
          si_values
              ? config::normalize_params(schema, authored, result, error, options.config)
              : config::normalize_authored_params(schema, authored, result, error, options.config),
          path,
          &error);
      DocumentPtr owner(result);
      documents->normalized.push_back(std::move(owner));
      return config::params(*result);
    }

    void plugins(const Params& root) {
      const Params* value = find(root, "plugins", "$");
      if (!value) return;
      const ParamList entries = list(*value, "$.plugins");
      if (entries.size > options.loader.maximum_libraries)
        reject("$.plugins", "plug-in count limit exceeded", StatusCode::work_limit);
      for (std::size_t i = 0; i < entries.size; ++i) {
        const std::string path = "$.plugins[" + std::to_string(i) + "]";
        keys(entries.data[i], {"path", "sha256", "override"}, path);
        const std::string file = c_string(required(entries.data[i], "path", path), path + ".path");
        const Params* hash_value = find(entries.data[i], "sha256", path);
        const std::string hash = hash_value ? c_string(*hash_value, path + ".sha256") : "";
        load({file.c_str(),
              hash_value ? hash.c_str() : nullptr,
              bool_field(entries.data[i], "override", path)},
             path);
      }
    }

    template <typename T>
    [[nodiscard]] std::size_t named(const std::vector<std::unique_ptr<T>>& collection,
                                    std::string_view name,
                                    const std::string& path) const {
      for (std::size_t i = 0; i < collection.size(); ++i)
        if (collection[i]->name == name) return i;
      reject(path, "unknown instance name");
    }

    // Parse "stage.port" into a node index and an output or input port index.
    [[nodiscard]] Endpoint endpoint(const Params& value,
                                    bool output,
                                    const std::string& path) const {
      const std::string name = string(value, path);
      const std::size_t dot = name.find('.');
      if (dot == std::string::npos || name.find('.', dot + 1) != std::string::npos ||
          !identifier(std::string_view(name).substr(0, dot)) ||
          !identifier(std::string_view(name).substr(dot + 1)))
        reject(path, "endpoint must be stage.port with identifier names");
      const std::size_t index = named(nodes, std::string_view(name).substr(0, dot), path);
      const StageInfo& info = nodes[index]->registration->info;
      return {index,
              port(output ? info.outputs : info.inputs,
                   static_cast<std::size_t>(output ? info.output_count : info.input_count),
                   std::string_view(name).substr(dot + 1),
                   path)};
    }

    // Model-name prefix of the optional receiver hardware plug-in.
    static constexpr const char* kReceiverHardwarePrefix = "curf.receiver_hw.";

    // The receiver hardware effects live in an optional plug-in. Without any
    // of its types registered, name the plug-in to load; with it loaded, the
    // name itself is unknown, so list the registered ones.
    [[noreturn]] void unknown_receiver_hardware(const std::string& path,
                                                const std::string& type,
                                                StatusCode code) const {
      const std::string_view prefix = kReceiverHardwarePrefix;
      std::string known;
      for (std::size_t i = 0; i < registry->size(); ++i) {
        RegisteredType entry{};
        if (is_ok(registry->at(i, entry)) && (entry.name != nullptr) &&
            std::string_view(entry.name).starts_with(prefix))
          known += (known.empty() ? "" : ", ") + std::string(entry.name);
      }
      if (known.empty())
        reject(path,
               "registered type was not found; load the receiver hardware plug-in "
               "curf_receiver_hw_plugin",
               code);
      reject(path, "unknown receiver hardware model " + type + "; registered: " + known, code);
    }

    void model_definitions(const Params& root) {
      const Params* value = find(root, "models", "$");
      if (!value) return;
      const ParamObject entries = object(*value, "$.models");
      if (entries.size > options.maximum_models)
        reject("$.models", "model instance limit exceeded", StatusCode::work_limit);

      for (std::size_t i = 0; i < entries.size; ++i) {
        auto model = std::make_unique<Model>();
        model->name = std::string(raw(entries.data[i].name));
        model->path = "$.models." + model->name;
        if (!identifier(model->name)) reject(model->path, "invalid instance identifier");
        const Params& definition = entries.data[i].value;
        keys(definition, {"type", "params", "models"}, model->path);
        model->type = c_string(required(definition, "type", model->path), model->path + ".type");

        RegisteredType registered{};
        const Status found = registry->find(model->type.c_str(), registered);
        if (!is_ok(found) && std::string_view(model->type).starts_with(kReceiverHardwarePrefix))
          unknown_receiver_hardware(model->path + ".type", model->type, found.code);
        checked(found, model->path + ".type");
        if (registered.kind != RegisteredKind::model)
          reject(model->path + ".type", "registered type is not a model");
        model->registration = registered.model;
        for (std::int32_t j = 0; j < model->registration->model_count; ++j)
          if (!identifier(model->registration->models[j].name))
            reject(model->path + ".type",
                   "model slot name is outside composer grammar",
                   StatusCode::not_supported);
        const Params* params = find(definition, "params", model->path);
        model->schema = registered.schema;
        model->params = &normalize(*registered.schema,
                                   params ? *params : kEmptyObject,
                                   model->path + ".params");
        model->bindings = find(definition, "models", model->path);
        models.push_back(std::move(model));
      }

      // Bind model slots once every name is known, then reject cycles.
      for (const std::unique_ptr<Model>& model : models)
        model->models = slot_bindings(model->registration->models,
                                      static_cast<std::size_t>(model->registration->model_count),
                                      model->bindings,
                                      model->path);
      std::vector<std::uint8_t> state(models.size(), 0);
      for (std::size_t i = 0; i < models.size(); ++i) reject_cycle(i, state);
    }

    // Depth-first search from model `index`; state is 0 unvisited, 1 on the
    // current path and 2 done. Reaching a model on the path is a cycle.
    void reject_cycle(std::size_t index, std::vector<std::uint8_t>& state) {
      if (state[index] == 2) return;
      state[index] = 1;
      const Model& model = *models[index];
      for (const SlotBinding& binding : model.models) {
        if (state[binding.model] == 1)
          reject(model.path + ".models." + model.registration->models[binding.slot].name,
                 "model bindings form a cycle");
        reject_cycle(binding.model, state);
      }
      state[index] = 2;
    }

    // Models in creation and prepare order: each model after the models it
    // binds. Otherwise the order is that of first use by a stage slot, then
    // the definition order.
    [[nodiscard]] std::vector<std::size_t> model_order() const {
      std::vector<std::size_t> order;
      std::vector<bool> placed(models.size(), false);
      const auto place = [&](const auto& self, std::size_t index) -> void {
        if (placed[index]) return;
        placed[index] = true;
        for (const SlotBinding& binding : models[index]->models) self(self, binding.model);
        order.push_back(index);
      };
      for (const std::unique_ptr<Node>& node : nodes)
        for (const SlotBinding& binding : node->models) place(place, binding.model);
      for (std::size_t i = 0; i < models.size(); ++i) place(place, i);
      return order;
    }

    // Parse one port capacity. A known contract supplies the default byte size
    // and the named tensor fields; an unknown one needs explicit view_bytes.
    [[nodiscard]] Capacity capacity_value(const Params& value,
                                          ContractId contract,
                                          const std::string& path) const {
      keys(value, {"view_bytes", "tensors"}, path);
      const Layout* description = layout(contract);
      Capacity out;
      const Params* bytes = find(value, "view_bytes", path);
      if (!bytes && !description)
        reject(path + ".view_bytes", "unknown contract requires explicit byte capacity");
      out.bytes = bytes ? static_cast<std::size_t>(integer(*bytes, path + ".view_bytes"))
                        : description->bytes;
      if (out.bytes > options.pipeline.maximum_view_bytes ||
          (description && out.bytes < description->bytes))
        reject(path + ".view_bytes", "contract byte capacity is outside the allowed range");

      const Params* tensors = find(value, "tensors", path);
      if (!tensors) return out;
      const ParamObject fields = object(*tensors, path + ".tensors");
      if (fields.size > options.pipeline.maximum_tensors_per_port)
        reject(path + ".tensors", "tensor count limit exceeded", StatusCode::work_limit);
      for (std::size_t i = 0; i < fields.size; ++i)
        tensor_field(description,
                     raw(fields.data[i].name),
                     path + ".tensors." + std::string(raw(fields.data[i].name)));
      // Record tensors in contract field order, not authored order.
      if (description)
        for (std::size_t i = 0; i < description->count; ++i) {
          const Params* spec = find(*tensors, description->fields[i].name, path + ".tensors");
          if (!spec) continue;
          out.names.emplace_back(description->fields[i].name);
          out.offsets.push_back(description->fields[i].offset);
          out.tensors.push_back(
              tensor(*spec, path + ".tensors." + description->fields[i].name, false));
        }
      return out;
    }

    // Every output needs a capacity, except TruthRecord outputs while truth
    // is disabled. Input capacities expose ports for Session ingress.
    void capacities(Node& node, const Params* capacity) const {
      const StageInfo& info = node.registration->info;
      node.capacities.resize(static_cast<std::size_t>(info.output_count));
      node.input_capacities.resize(static_cast<std::size_t>(info.input_count));
      node.input_declared.resize(static_cast<std::size_t>(info.input_count), false);

      const Params* outputs = nullptr;
      if (capacity) {
        keys(*capacity, {"outputs", "inputs", "host_copies"}, node.path + ".capacity");
        outputs = find(*capacity, "outputs", node.path + ".capacity");
        node.capacity_authored = (outputs != nullptr) ||
                                 find(*capacity, "host_copies", node.path + ".capacity") != nullptr;
        if (const Params* inputs = find(*capacity, "inputs", node.path + ".capacity")) {
          const std::string inputs_path = node.path + ".capacity.inputs";
          if (!queued_mode)
            reject(inputs_path, "external inputs require Session", StatusCode::not_supported);
          const ParamObject entries = object(*inputs, inputs_path);
          if (entries.size > static_cast<std::size_t>(info.input_count))
            reject(inputs_path, "input capacity count exceeds input ports");
          for (std::size_t i = 0; i < entries.size; ++i) {
            const std::string_view name = raw(entries.data[i].name);
            const std::string next = inputs_path + "." + std::string(name);
            const std::size_t index =
                port(info.inputs, static_cast<std::size_t>(info.input_count), name, next);
            if (!truth_enabled && info.inputs[index].contract == kTruthRecordId)
              reject(next, "truth is disabled; external TruthRecord input is unavailable");
            node.input_capacities[index] =
                capacity_value(entries.data[i].value, info.inputs[index].contract, next);
            node.input_declared[index] = true;
          }
        }
      }

      const std::string outputs_path = node.path + ".capacity.outputs";
      node.output_declared.assign(static_cast<std::size_t>(info.output_count), false);
      const ParamObject entries = outputs ? object(*outputs, outputs_path) : ParamObject{};
      for (std::size_t i = 0; i < entries.size; ++i) {
        const std::string_view name = raw(entries.data[i].name);
        const std::string next = outputs_path + "." + std::string(name);
        const std::size_t index =
            port(info.outputs, static_cast<std::size_t>(info.output_count), name, next);
        node.output_declared[index] = true;
        if (!truth_enabled && info.outputs[index].contract == kTruthRecordId) continue;
        node.capacities[index] =
            capacity_value(entries.data[i].value, info.outputs[index].contract, next);
      }
    }

    // Bind `slots` of the object at `path` to named models whose interface,
    // version and capabilities satisfy each slot, and mark them used. Every
    // required slot needs a binding; an optional slot may stay unbound. A
    // repeated slot takes an ordered list of model names (possibly empty), any
    // other slot one name. Returns the bindings in slot order, then list order.
    std::vector<SlotBinding> slot_bindings(const ModelSlotInfo* slots,
                                           std::size_t slot_count,
                                           const Params* bindings,
                                           const std::string& path) {
      std::vector<bool> bound_slots(slot_count, false);
      std::vector<std::vector<std::size_t>> listed(slot_count);
      const ParamObject bound = bindings ? object(*bindings, path + ".models") : ParamObject{};

      for (std::size_t i = 0; i < bound.size; ++i) {
        const std::string_view slot_name = raw(bound.data[i].name);
        const std::string next = path + ".models." + std::string(slot_name);
        std::size_t slot = 0;
        while (slot < slot_count && slot_name != slots[slot].name) ++slot;
        if (slot == slot_count) reject(next, "unknown model slot");
        if (bound_slots[slot]) reject(next, "model slot is bound twice");
        bound_slots[slot] = true;
        const ModelSlotInfo& slot_info = slots[slot];
        const Params& value = bound.data[i].value;

        // Collect (path, name) for each listed model.
        std::vector<std::pair<std::string, const Params*>> names;
        if (slot_info.repeated) {
          if (value.kind != ParamKind::list)
            reject(next, "repeated model slot takes a list of model names");
          if (value.value.list.size > options.pipeline.maximum_nodes)
            reject(next, "model list exceeds the node limit", StatusCode::work_limit);
          for (std::size_t j = 0; j < value.value.list.size; ++j)
            names.emplace_back(next + "[" + std::to_string(j) + "]", &value.value.list.data[j]);
        } else {
          if (value.kind == ParamKind::list)
            reject(next, "model slot takes one model name, not a list");
          names.emplace_back(next, &value);
        }

        for (const auto& [entry_path, entry] : names) {
          const std::size_t model_index = named(models, string(*entry, entry_path), entry_path);
          Model& model = *models[model_index];
          const std::string mismatch = slot_mismatch(model.registration->info, slot_info);
          if (!mismatch.empty()) reject(entry_path, mismatch);
          listed[slot].push_back(model_index);
          model.used = true;
        }
      }

      std::vector<SlotBinding> out;
      for (std::size_t slot = 0; slot < slot_count; ++slot) {
        if (!bound_slots[slot] && !slots[slot].optional && !slots[slot].repeated)
          reject(path + ".models." + slots[slot].name, "required model slot is missing");
        for (const std::size_t model_index : listed[slot]) out.push_back({slot, model_index});
      }
      return out;
    }

    void stage_definitions(const Params& root) {
      const ParamObject entries = object(required(root, "stages", "$"), "$.stages");
      if (!entries.size) reject("$.stages", "at least one stage is required");
      if (entries.size > options.pipeline.maximum_nodes)
        reject("$.stages", "stage instance limit exceeded", StatusCode::work_limit);

      for (std::size_t i = 0; i < entries.size; ++i) {
        auto node = std::make_unique<Node>();
        node->name = std::string(raw(entries.data[i].name));
        node->path = "$.stages." + node->name;
        if (!identifier(node->name)) reject(node->path, "invalid instance identifier");
        const Params& definition = entries.data[i].value;
        keys(definition, {"type", "params", "models", "stream", "capacity"}, node->path);
        node->type = c_string(required(definition, "type", node->path), node->path + ".type");

        RegisteredType registered{};
        checked(registry->find(node->type.c_str(), registered), node->path + ".type");
        if (registered.kind != RegisteredKind::stage)
          reject(node->path + ".type", "registered type is not a stage");
        node->registration = registered.stage;
        const Params* params = find(definition, "params", node->path);
        node->params =
            &normalize(*registered.schema, params ? *params : kEmptyObject, node->path + ".params");
        node->stream = static_cast<std::size_t>(int_field(definition, "stream", node->path));
        if (node->stream >= execution.stream_capacity)
          reject(node->path + ".stream", "stream index exceeds declared capacity");

        // Endpoints are written "stage.port", so port and slot names must be
        // composer identifiers.
        const StageInfo& info = node->registration->info;
        for (const auto& [ports, count] :
             {std::pair{info.inputs, info.input_count}, std::pair{info.outputs, info.output_count}})
          for (std::int32_t j = 0; j < count; ++j)
            if (!identifier(ports[j].name))
              reject(node->path + ".type",
                     "port name is outside composer grammar",
                     StatusCode::not_supported);
        for (std::int32_t j = 0; j < info.model_count; ++j)
          if (!identifier(info.models[j].name))
            reject(node->path + ".type",
                   "model slot name is outside composer grammar",
                   StatusCode::not_supported);

        node->models = slot_bindings(info.models,
                                     static_cast<std::size_t>(info.model_count),
                                     find(definition, "models", node->path),
                                     node->path);
        capacities(*node, find(definition, "capacity", node->path));
        nodes.push_back(std::move(node));
      }

      for (const std::unique_ptr<Model>& model : models)
        if (!model->used) reject(model->path, "named model is unused");
    }

    // Planner options from `execution.memory_plan`; the queue depths come from
    // the enclosing execution mapping.
    void memory_plan_options(const Params& plan,
                             const Params& execution_value,
                             const std::string& path) {
      const std::string next = path + ".memory_plan";
      keys(plan,
           {"pulses_per_block",
            "maximum_windows",
            "efficiency_windows",
            "natural_unit_windows",
            "latency_budget_ns",
            "maximum_window_interval_ns",
            "memory_budget_bytes",
            "host_memory_budget_bytes",
            "external_device_live_bytes",
            "external_host_live_bytes",
            "external_device_headroom_bytes",
            "external_host_headroom_bytes",
            "shared_dram_host_reservation_bytes"},
           next);
      planning_options.pulses_per_block = static_cast<std::int32_t>(
          int_field(plan, "pulses_per_block", next, 0, kMaximumBlockWindows));
      planning_options.maximum_windows = static_cast<std::int32_t>(
          int_field(plan, "maximum_windows", next, kMaximumBlockWindows, kMaximumBlockWindows, 1));
      planning_options.efficiency_windows = static_cast<std::int32_t>(
          int_field(plan, "efficiency_windows", next, 1, kMaximumBlockWindows, 1));
      planning_options.natural_unit_windows = static_cast<std::int32_t>(
          int_field(plan, "natural_unit_windows", next, 0, kMaximumBlockWindows));
      planning_options.latency_budget_ns = int_field(plan, "latency_budget_ns", next);
      planning_options.maximum_window_interval_ns =
          int_field(plan, "maximum_window_interval_ns", next);
      planning_options.memory_budget_bytes =
          static_cast<std::size_t>(int_field(plan, "memory_budget_bytes", next));
      planning_options.host_memory_budget_bytes =
          static_cast<std::size_t>(int_field(plan, "host_memory_budget_bytes", next));
      planning_options.external_device_live_bytes =
          static_cast<std::size_t>(int_field(plan, "external_device_live_bytes", next));
      planning_options.external_host_live_bytes =
          static_cast<std::size_t>(int_field(plan, "external_host_live_bytes", next));
      planning_options.external_device_headroom_bytes =
          static_cast<std::size_t>(int_field(plan, "external_device_headroom_bytes", next));
      planning_options.external_host_headroom_bytes =
          static_cast<std::size_t>(int_field(plan, "external_host_headroom_bytes", next));
      planning_options.shared_dram_host_reservation_bytes =
          static_cast<std::size_t>(int_field(plan, "shared_dram_host_reservation_bytes", next));
      // Zero lets the planner choose.
      planning_options.blocks_in_flight =
          static_cast<std::size_t>(int_field(execution_value, "blocks_in_flight", path, 0, 64, 1));
      planning_options.completed_queue_depth = static_cast<std::size_t>(
          int_field(execution_value, "completed_queue_depth", path, 0, 64, 1));
      planning_options.host_queue_depth =
          static_cast<std::size_t>(int_field(execution_value, "host_queue_depth", path, 0, 64, 1));
    }

    void block_headers(const Params& value, const std::string& path) {
      const ParamList headers = list(required(value, "blocks", path), path + ".blocks");
      if (!headers.size) reject(path + ".blocks", "at least one block is required");
      if (headers.size > options.maximum_blocks)
        reject(path + ".blocks", "block count limit exceeded", StatusCode::work_limit);
      blocks.reserve(headers.size);

      for (std::size_t i = 0; i < headers.size; ++i) {
        const std::string next = path + ".blocks[" + std::to_string(i) + "]";
        const Params& record = headers.data[i];
        keys(record,
             {"block_index",
              "window_begin",
              "window_count",
              "epoch_gps_ns",
              "scenario_id",
              "receiver_id",
              "presence",
              "scene_version",
              "provenance_hash"},
             next);
        BlockHeader header{};
        header.contract = kPulseBlockId;
        header.run_id = run_id;
        header.block_index = integer(required(record, "block_index", next), next + ".block_index");
        header.window_begin =
            integer(required(record, "window_begin", next), next + ".window_begin");
        header.window_count =
            static_cast<std::int32_t>(integer(required(record, "window_count", next),
                                              next + ".window_count",
                                              0,
                                              std::numeric_limits<std::int32_t>::max()));
        // Blocks author no transmit count: resolve_transmit_counts takes it
        // from the timeline once the models exist.
        header.tx_count = header.window_count;
        header.epoch.gps_ns = integer(required(record, "epoch_gps_ns", next),
                                      next + ".epoch_gps_ns",
                                      std::numeric_limits<std::int64_t>::min());
        header.scenario_id = static_cast<std::uint64_t>(int_field(record, "scenario_id", next));
        header.receiver_id = static_cast<std::uint32_t>(
            int_field(record, "receiver_id", next, 0, std::numeric_limits<std::uint32_t>::max()));
        header.presence = static_cast<std::uint32_t>(
            int_field(record, "presence", next, 0, std::numeric_limits<std::uint32_t>::max()));
        header.scene_version = static_cast<std::uint64_t>(int_field(record, "scene_version", next));
        header.provenance_hash =
            static_cast<std::uint64_t>(int_field(record, "provenance_hash", next));
        checked(validate(header, kPulseBlockId), next);
        for (const BlockHeader& prior : blocks)
          if (prior.block_index == header.block_index)
            reject(next + ".block_index", "duplicate block index");
        blocks.push_back(header);
      }
    }

    // The planner may repartition the run, so the authored blocks must form
    // one contiguous collection with identical metadata. Transmit rows come
    // from the timeline (resolve_transmit_counts).
    void planned_collection(const Params& value, const std::string& path) {
      if (const Params* inputs = find(value, "inputs", path);
          (inputs != nullptr) && (list(*inputs, path + ".inputs").size != 0u))
        reject(path + ".memory_plan",
               "planned repartition does not map external ingress",
               StatusCode::not_supported);
      const BlockHeader& first = blocks.front();
      if (first.window_count < 1)
        reject(path + ".blocks", "planning requires positive windows", StatusCode::not_supported);

      std::int64_t total = 0;
      for (const BlockHeader& header : blocks) {
        if (header.window_count < 1 || total > INT64_MAX - first.window_begin ||
            header.window_begin != first.window_begin + total ||
            header.epoch.gps_ns != first.epoch.gps_ns || header.run_id != first.run_id ||
            header.scenario_id != first.scenario_id ||
            header.scene_version != first.scene_version ||
            header.receiver_id != first.receiver_id || header.presence != first.presence ||
            header.provenance_hash != first.provenance_hash ||
            total > INT64_MAX - header.window_count)
          reject(path + ".blocks",
                 "planning requires one compatible contiguous collection",
                 StatusCode::not_supported);
        total += header.window_count;
      }

      planning_options.first_window = first.window_begin;
      planning_options.window_count = total;
      planning_options.first_block_index = first.block_index;
      planning_options.maximum_blocks = options.maximum_blocks;
      // Reserved now so select_blocks never allocates after preparation starts.
      planned_blocks.reserve(std::min(static_cast<std::size_t>(total), options.maximum_blocks));
    }

    // Real-time pacing releases admitted block k either release_offsets_ns[k]
    // or k / replay_rate_hz seconds after pacing starts.
    void release_schedule(const Params& value, const std::string& path) {
      const Params* offsets = find(value, "release_offsets_ns", path);
      const Params* rate = find(value, "replay_rate_hz", path);
      if (!real_time && (offsets || rate))
        reject(path + ".pacing", "offline pacing forbids release offsets and replay rate");
      if (real_time && static_cast<bool>(offsets) == static_cast<bool>(rate))
        reject(path + ".pacing", "real_time requires exactly one release list or replay rate");

      if (offsets) {
        // Authored releases survive planning only if the planner keeps the
        // authored partition.
        if (planned_mode) {
          if (!planning_options.pulses_per_block)
            reject(path + ".release_offsets_ns",
                   "automatic repartition cannot map authored releases",
                   StatusCode::not_supported);
          std::int64_t begin = planning_options.first_window;
          for (const BlockHeader& block : blocks) {
            const std::int64_t count = std::min<std::int64_t>(
                planning_options.pulses_per_block,
                planning_options.window_count - (begin - planning_options.first_window));
            if (block.window_begin != begin || block.window_count != count)
              reject(path + ".release_offsets_ns",
                     "repartition cannot reuse authored releases",
                     StatusCode::not_supported);
            begin += count;
          }
        }
        const ParamList releases = list(*offsets, path + ".release_offsets_ns");
        if (releases.size != blocks.size())
          reject(path + ".release_offsets_ns", "one release offset per authored block is required");
        for (std::size_t i = 0; i < releases.size; ++i) {
          const std::int64_t offset =
              integer(releases.data[i], path + ".release_offsets_ns[" + std::to_string(i) + "]");
          if (!release_offsets.empty() && offset < release_offsets.back())
            reject(path + ".release_offsets_ns", "release offsets must not decrease");
          release_offsets.push_back(offset);
        }
      }

      if (rate) {
        if (rate->kind == ParamKind::integer)
          replay_rate_hz = static_cast<double>(rate->value.integer);
        else if (rate->kind == ParamKind::real)
          replay_rate_hz = rate->value.real;
        else
          reject(path + ".replay_rate_hz", "replay rate must be a number");
        if (!std::isfinite(replay_rate_hz) || replay_rate_hz <= 0)
          reject(path + ".replay_rate_hz", "replay rate must be finite and positive");
        const long double last_release_ns =
            static_cast<long double>(blocks.size() - 1) * 1.0e9L / replay_rate_hz;
        if (!std::isfinite(last_release_ns) ||
            last_release_ns > std::numeric_limits<std::int64_t>::max())
          reject(path + ".replay_rate_hz", "authored replay schedule exceeds nanosecond range");
      }
    }

    void execution_options(const Params& root) {
      const std::string path = "$.execution";
      const Params& value = required(root, "execution", "$");
      keys(value,
           {"pacing",
            "blocks_in_flight",
            "cuda_graphs",
            "devices",
            "stream_capacity",
            "device_budget_bytes",
            "pinned_budget_bytes",
            "host_budget_bytes",
            "work_limits",
            "rng",
            "run_id",
            "blocks",
            "outputs",
            "inputs",
            "host_queue_depth",
            "host_memory_budget",
            "completed_queue_depth",
            "release_offsets_ns",
            "replay_rate_hz",
            "graph_cache_entries",
            "graph_max_nodes",
            "memory_plan",
            "truth_enabled"},
           path);
      truth_enabled = bool_field(value, "truth_enabled", path, true);
      if (const Params* plan = find(value, "memory_plan", path)) {
        planned_mode = true;
        memory_plan_options(*plan, value, path);
      }

      // Pacing and queueing. Real-time pacing and queues need the Session facade.
      const Params* pacing = find(value, "pacing", path);
      const std::string mode = pacing ? string(*pacing, path + ".pacing") : "offline";
      if (mode != "offline" && mode != "real_time")
        reject(path + ".pacing", "pacing must be offline or real_time");
      real_time = mode == "real_time";
      if (real_time && !queued_mode)
        reject(path + ".pacing", "real-time pacing requires Session", StatusCode::not_supported);
      overlap_options.blocks_in_flight =
          static_cast<std::size_t>(int_field(value, "blocks_in_flight", path, 1, 64, 1));
      if (!queued_mode && overlap_options.blocks_in_flight != 1)
        reject(path + ".blocks_in_flight",
               "only one block slot is supported",
               StatusCode::not_supported);
      if (queued_mode) {
        overlap_options.host_queue_depth =
            static_cast<std::size_t>(int_field(value, "host_queue_depth", path, 2, 64, 1));
        overlap_options.completed_queue_depth = static_cast<std::size_t>(int_field(
            value,
            "completed_queue_depth",
            path,
            static_cast<std::int64_t>(std::min<std::size_t>(2, overlap_options.blocks_in_flight)),
            planned_mode ? 64 : static_cast<std::int64_t>(overlap_options.blocks_in_flight),
            1));
        overlap_options.host_queue_bytes = static_cast<std::size_t>(
            integer(required(value, "host_memory_budget", path), path + ".host_memory_budget", 1));
      } else
        for (const char* name :
             {"inputs", "host_queue_depth", "host_memory_budget", "completed_queue_depth"})
          if (find(value, name, path))
            reject(path + "." + name,
                   "queued execution requires Session",
                   StatusCode::not_supported);

      graph_options.enabled = bool_field(value, "cuda_graphs", path);
      graph_options.maximum_cached_graphs =
          static_cast<std::size_t>(int_field(value, "graph_cache_entries", path, 16, 256, 1));
      graph_options.maximum_nodes_per_graph =
          static_cast<std::size_t>(int_field(value, "graph_max_nodes", path, 4096, 16384, 1));

      // Device resources, identity and RNG.
      if (const Params* devices = find(value, "devices", path)) {
        const ParamList values = list(*devices, path + ".devices");
        if (values.size != 1)
          reject(path + ".devices",
                 "only logical device zero is supported",
                 StatusCode::not_supported);
        if (integer(values.data[0], path + ".devices[0]") != 0)
          reject(path + ".devices[0]",
                 "only logical device zero is supported",
                 StatusCode::not_supported);
      }
      execution.device = 0;
      execution.stream_capacity =
          static_cast<std::size_t>(int_field(value, "stream_capacity", path, 1, 256, 1));
      execution.device_budget_bytes = static_cast<std::size_t>(
          integer(required(value, "device_budget_bytes", path), path + ".device_budget_bytes"));
      execution.pinned_budget_bytes = static_cast<std::size_t>(
          integer(required(value, "pinned_budget_bytes", path), path + ".pinned_budget_bytes"));
      execution.host_budget_bytes = static_cast<std::size_t>(
          integer(required(value, "host_budget_bytes", path), path + ".host_budget_bytes"));
      run_id =
          static_cast<std::uint64_t>(integer(required(value, "run_id", path), path + ".run_id"));
      if (const Params* limits = find(value, "work_limits", path)) {
        const std::string next = path + ".work_limits";
        keys(*limits, {"max_carriers", "max_paths", "max_bytes"}, next);
        execution.limits = {int_field(*limits, "max_carriers", next),
                            int_field(*limits, "max_paths", next),
                            int_field(*limits, "max_bytes", next)};
      }
      if (const Params* rng = find(value, "rng", path)) {
        const ParamList values = list(*rng, path + ".rng");
        if (values.size != 2) reject(path + ".rng", "RNG key requires two words");
        execution.rng = {rng_word(values.data[0], path + ".rng[0]"),
                         rng_word(values.data[1], path + ".rng[1]")};
      }

      block_headers(value, path);
      if (planned_mode) planned_collection(value, path);
      overlap_options.maximum_windows_per_block = 1;
      for (const BlockHeader& block : blocks)
        overlap_options.maximum_windows_per_block =
            std::max(overlap_options.maximum_windows_per_block, block.window_count);
      overlap_options.resources = execution;

      release_schedule(value, path);
    }

    void connections(const Params& root) {
      const Params* value = find(root, "flows", "$");
      if (!value) return;
      const ParamList entries = list(*value, "$.flows");
      if (entries.size > options.pipeline.maximum_edges)
        reject("$.flows", "flow limit exceeded", StatusCode::work_limit);
      for (std::size_t i = 0; i < entries.size; ++i) {
        const std::string path = "$.flows[" + std::to_string(i) + "]";
        const ParamList pair = list(entries.data[i], path);
        if (pair.size != 2) reject(path, "flow requires exactly two endpoints");
        const Endpoint source = endpoint(pair.data[0], true, path + "[0]");
        const Endpoint target = endpoint(pair.data[1], false, path + "[1]");
        const StageInfo& producer = nodes[source.node]->registration->info;
        const StageInfo& consumer = nodes[target.node]->registration->info;
        if (producer.outputs[source.port].contract != consumer.inputs[target.port].contract)
          reject(path, "flow contract identity or version differs");
        // A disabled truth flow is dropped rather than connected.
        if (!truth_enabled && producer.outputs[source.port].contract == kTruthRecordId) continue;
        for (const Edge& edge : edges)
          if (edge.consumer == target.node && edge.input == target.port)
            reject(path + "[1]", "destination input is already connected");
        edges.push_back({source.node, source.port, target.node, target.port, path});
      }
    }

    // Session ingress: unconnected inputs that have a declared input capacity.
    void external_inputs(const Params& execution_value) {
      const Params* inputs = find(execution_value, "inputs", "$.execution");
      if (!inputs) return;
      const ParamList values = list(*inputs, "$.execution.inputs");
      if (values.size > options.pipeline.maximum_edges)
        reject("$.execution.inputs", "external input count limit exceeded", StatusCode::work_limit);
      for (std::size_t i = 0; i < values.size; ++i) {
        const std::string path = "$.execution.inputs[" + std::to_string(i) + "]";
        const Endpoint found = endpoint(values.data[i], false, path);
        if (!nodes[found.node]->input_declared[found.port])
          reject(path, "external input needs an explicit input capacity");
        for (const Edge& edge : edges)
          if (edge.consumer == found.node && edge.input == found.port)
            reject(path, "external input is already connected");
        for (const Endpoint& prior : ingress)
          if (prior.node == found.node && prior.port == found.port)
            reject(path, "duplicate external input");
        ingress.push_back(found);
      }
    }

    void check_inputs() {
      for (std::size_t node_index = 0; node_index < nodes.size(); ++node_index) {
        const StageInfo& info = nodes[node_index]->registration->info;
        for (std::int32_t input = 0; input < info.input_count; ++input) {
          bool connected = false;
          for (const Edge& edge : edges)
            connected |=
                edge.consumer == node_index && edge.input == static_cast<std::size_t>(input);
          bool external = false;
          for (const Endpoint& entry : ingress)
            external |= entry.node == node_index && entry.port == static_cast<std::size_t>(input);
          if (nodes[node_index]->input_declared[static_cast<std::size_t>(input)] && !external)
            reject(nodes[node_index]->path + ".capacity.inputs", "input capacity is not exposed");
          // Disabled truth inputs are skipped here; Pipeline::add rejects any
          // that the constructed stage still requires.
          if (!connected && !external && !info.inputs[input].optional &&
              (truth_enabled || info.inputs[input].contract != kTruthRecordId))
            reject(nodes[node_index]->path + ".inputs." + info.inputs[input].name,
                   "required input is not connected");
        }
      }
    }

    // Kahn's algorithm: every producer precedes its consumers. The order is
    // shorter than `nodes` only when the flows contain a cycle.
    [[nodiscard]] std::vector<std::size_t> topological_order() const {
      std::vector<std::size_t> degree(nodes.size(), 0);
      std::vector<std::size_t> order;
      for (const Edge& edge : edges) ++degree[edge.consumer];
      for (std::size_t i = 0; i < nodes.size(); ++i)
        if (!degree[i]) order.push_back(i);
      for (std::size_t i = 0; i < order.size(); ++i)
        for (const Edge& edge : edges)
          if (edge.producer == order[i] && --degree[edge.consumer] == 0)
            order.push_back(edge.consumer);
      return order;
    }

    void check_acyclic() const {
      if (topological_order().size() != nodes.size()) reject("$.flows", "pipeline has a cycle");
    }

    void reported_outputs(const Params& execution_value) {
      const Params* outputs = find(execution_value, "outputs", "$.execution");
      if (!outputs) return;
      const ParamList values = list(*outputs, "$.execution.outputs");
      if (values.size > options.pipeline.maximum_edges)
        reject("$.execution.outputs",
               "reported output count limit exceeded",
               StatusCode::work_limit);
      for (std::size_t i = 0; i < values.size; ++i) {
        const std::string next = "$.execution.outputs[" + std::to_string(i) + "]";
        const Endpoint found = endpoint(values.data[i], true, next);
        if (!truth_enabled &&
            nodes[found.node]->registration->info.outputs[found.port].contract == kTruthRecordId)
          reject(next, "truth is disabled; reported TruthRecord output is unavailable");
        for (const Endpoint& prior : report_outputs)
          if (prior.node == found.node && prior.port == found.port)
            reject(next, "duplicate reported output");
        report_outputs.push_back(found);
      }
    }

    void flows(const Params& root) {
      connections(root);
      const Params& execution_value = required(root, "execution", "$");
      external_inputs(execution_value);
      check_inputs();
      check_acyclic();
      reported_outputs(execution_value);
    }

    // The capacity feeding input `input` of `node_index`: its producer's
    // output or its exposed input; null when the input is unconnected.
    [[nodiscard]] const Capacity* input_source(std::size_t node_index, std::size_t input) const {
      for (const Edge& edge : edges)
        if (edge.consumer == node_index && edge.input == input)
          return &nodes[edge.producer]->capacities[edge.output];
      if (nodes[node_index]->input_declared[input])
        return &nodes[node_index]->input_capacities[input];
      return nullptr;
    }

    // Largest receive-window count of any block this composition runs: the
    // planner's bound when planned, else the largest authored block.
    [[nodiscard]] std::int32_t maximum_block_windows() const {
      if (planned_mode)
        return planning_options.pulses_per_block > 0 ? planning_options.pulses_per_block
                                                     : planning_options.maximum_windows;
      std::int32_t largest = 0;
      for (const BlockHeader& block : blocks) largest = std::max(largest, block.window_count);
      return largest;
    }

    // Copy a stage-derived port capacity into contract field order.
    [[nodiscard]] Capacity derived_capacity(const PortCapacity& derived,
                                            ContractId contract,
                                            const std::string& path) const {
      const Layout* description = layout(contract);
      if (!description)
        reject(path,
               "derived capacity requires a known contract layout",
               StatusCode::not_supported);
      if (derived.field_count > options.pipeline.maximum_tensors_per_port)
        reject(path, "tensor count limit exceeded", StatusCode::work_limit);
      if (derived.field_count && !derived.fields) reject(path, "derived capacity has no fields");

      Capacity result;
      result.bytes = description->bytes;
      for (std::size_t i = 0; i < description->count; ++i) {
        const TensorSpec* tensor = derived.field(description->fields[i].offset);
        if (!tensor) continue;
        const std::string field_path = path + ".tensors." + description->fields[i].name;
        TensorLayout checked_layout{};
        checked(dense_layout(tensor->dtype,
                             std::span<const std::int64_t>(tensor->shape, tensor->rank),
                             checked_layout),
                field_path);
        result.names.emplace_back(description->fields[i].name);
        result.offsets.push_back(description->fields[i].offset);
        result.tensors.push_back(*tensor);
      }
      // Every derived field must name a distinct TensorView of the contract.
      if (result.tensors.size() != derived.field_count)
        reject(path, "derived capacity names an unknown or repeated contract field");
      if (derived.signal) {
        if (contract != kSignalBlockId)
          reject(path, "only a SignalBlock port carries a signal description");
        checked(validate(*derived.signal), path);
        result.described = true;
        result.signal = *derived.signal;
      }
      if (derived.axes) {
        if (contract != kPulseArrayBlockId && contract != kDetectionMapBlockId)
          reject(path, "only a PulseArrayBlock or DetectionMapBlock port carries map axes");
        result.has_axes = true;
        result.axes = *derived.axes;
      }
      if (derived.mechanisms) {
        if (contract != kCarrierBatchId && contract != kSignalBlockId)
          reject(path, "only a CarrierBatch or SignalBlock port carries a mechanism list");
        const MechanismList& list = *derived.mechanisms;
        bool valid = list.count <= MechanismList::kMaxCount;
        for (std::uint32_t i = 0; valid && i < list.count; ++i) {
          const char* name = list.type_names[i];
          valid = name[0] != '\0' && std::find(name, name + MechanismList::kMaxName, '\0') !=
                                         name + MechanismList::kMaxName;
        }
        if (!valid) reject(path, "derived mechanism list is malformed");
        result.has_mechanisms = true;
        result.mechanisms = list;
      }
      return result;
    }

    // Append one pinned host copy of a CUDA input field, sized like its producer.
    void add_host_copy(Node& node,
                       std::size_t input,
                       const Capacity& source,
                       std::size_t source_index,
                       const TensorSpec& target,
                       const std::string& path) const {
      if (source.tensors[source_index].device != Device::cuda)
        reject(path, "host-copy source must be a CUDA tensor");
      if (node.host_copies.size() >= options.pipeline.maximum_tensors_per_port)
        reject(path, "host copy count limit exceeded", StatusCode::work_limit);
      node.host_copies.push_back({input, source.offsets[source_index], target});
      node.planned_host_copies.push_back({node.host_copies.size() - 1, source_index});
    }

    // Ask every stage that implements IStageCapacity for its output capacities
    // and host copies, producers first so each sees its inputs' capacities.
    // Any other stage must have authored a capacity for every output.
    void derive_capacities() {
      origin = CompositionFailureOrigin::configuration;
      const std::int32_t windows = maximum_block_windows();
      for (const std::size_t node_index : topological_order()) {
        Node& node = *nodes[node_index];
        const StageInfo& info = node.registration->info;
        auto* deriving = dynamic_cast<IStageCapacity*>(node.handle.object);
        if (static_cast<bool>(deriving) != node.registration->derives_capacity)
          reject(node.path + ".type",
                 "stage type " + node.type +
                     (deriving ? " implements IStageCapacity but its registration does not "
                                 "declare derives_capacity"
                               : " declares derives_capacity but does not implement "
                                 "IStageCapacity"),
                 StatusCode::invalid_argument);

        if (!deriving) {
          for (std::int32_t i = 0; i < info.output_count; ++i)
            if (!node.output_declared[static_cast<std::size_t>(i)] &&
                (truth_enabled || info.outputs[i].contract != kTruthRecordId))
              reject(node.path + ".capacity.outputs." + info.outputs[i].name,
                     "output needs explicit capacity");
          continue;
        }
        // One source of truth: a deriving stage's capacity is never authored.
        if (node.capacity_authored)
          reject(node.path + ".capacity", "this stage derives its own capacities");

        // The stage reads its inputs as field lists; `input_fields` owns them.
        const auto input_count = static_cast<std::size_t>(info.input_count);
        std::vector<std::vector<FieldCapacity>> input_fields(input_count);
        std::vector<PortCapacity> inputs(input_count);
        for (std::size_t input = 0; input < input_count; ++input) {
          const Capacity* source = input_source(node_index, input);
          if (!source) continue;
          for (std::size_t i = 0; i < source->tensors.size(); ++i)
            input_fields[input].push_back({source->offsets[i], source->tensors[i]});
          inputs[input] = {true,
                           input_fields[input].data(),
                           input_fields[input].size(),
                           source->described ? &source->signal : nullptr,
                           source->has_axes ? &source->axes : nullptr,
                           source->has_mechanisms ? &source->mechanisms : nullptr};
        }
        std::vector<ModelBinding> bindings;
        bindings.reserve(node.models.size());
        for (const SlotBinding& binding : node.models)
          bindings.push_back(
              {static_cast<std::uint32_t>(binding.slot), models[binding.model]->identity});
        const CapacityQuery query{node.params,
                                  {bindings.data(), bindings.size()},
                                  windows,
                                  inputs.data(),
                                  inputs.size()};

        std::vector<PortCapacity> outputs(static_cast<std::size_t>(info.output_count));
        checked(deriving->output_capacities(query, outputs.data(), outputs.size()),
                node.path + ".capacity");
        for (std::size_t i = 0; i < outputs.size(); ++i) {
          if (!truth_enabled && info.outputs[i].contract == kTruthRecordId) continue;
          const std::string path = node.path + ".capacity.outputs." + info.outputs[i].name;
          Capacity derived = derived_capacity(outputs[i], info.outputs[i].contract, path);
          node.capacities[i] = std::move(derived);
        }

        const HostCopyField* copies = nullptr;
        std::size_t copy_count = 0;
        checked(deriving->host_copies(query, &copies, &copy_count), node.path + ".capacity");
        if (copy_count && !(info.capabilities & kHostStage))
          reject(node.path + ".capacity.host_copies", "host copies require a host stage");
        for (std::size_t i = 0; i < copy_count; ++i) {
          const std::string path = node.path + ".capacity.host_copies[" + std::to_string(i) + "]";
          if (copies[i].input_port >= input_count)
            reject(path, "host copy input port is out of range");
          if (!truth_enabled && info.inputs[copies[i].input_port].contract == kTruthRecordId)
            continue;
          // An unconnected optional input, or a field its producer omits, has nothing to copy.
          const Capacity* source = input_source(node_index, copies[i].input_port);
          if (!source) continue;
          const auto found =
              std::find(source->offsets.begin(), source->offsets.end(), copies[i].field_offset);
          if (found == source->offsets.end()) continue;
          const std::size_t source_index =
              static_cast<std::size_t>(found - source->offsets.begin());
          TensorSpec target = source->tensors[source_index];
          target.device = Device::host_pinned;
          add_host_copy(node, copies[i].input_port, *source, source_index, target, path);
        }
      }
    }

    // Host stages may ask for pinned host copies of CUDA input tensors. Each
    // copy must match the producer's tensor exactly. The first pass (before
    // any factory runs) checks copies of authored sources; the second checks
    // copies whose producer derives its capacity, once it has.
    void host_copies(const Params& root, bool derived_sources) {
      const Params& stages = required(root, "stages", "$");
      for (std::size_t node_index = 0; node_index < nodes.size(); ++node_index) {
        Node& node = *nodes[node_index];
        const Params& value = required(stages, node.name, "$.stages");
        const Params* capacity = find(value, "capacity", node.path);
        if (!capacity) continue;
        const Params* copies = find(*capacity, "host_copies", node.path + ".capacity");
        if (!copies) continue;
        const std::string path = node.path + ".capacity.host_copies";
        const ParamObject inputs = object(*copies, path);
        if (inputs.size && !(node.registration->info.capabilities & kHostStage))
          reject(path, "host copies require a host stage");

        for (std::size_t i = 0; i < inputs.size; ++i) {
          const std::string_view name = raw(inputs.data[i].name);
          const std::string next = path + "." + std::string(name);
          const std::size_t input =
              port(node.registration->info.inputs,
                   static_cast<std::size_t>(node.registration->info.input_count),
                   name,
                   next);
          if (!truth_enabled && node.registration->info.inputs[input].contract == kTruthRecordId)
            continue;

          // The source capacity is the connected producer's output, or the
          // declared capacity of an exposed input.
          const Edge* source = nullptr;
          for (const Edge& edge : edges)
            if (edge.consumer == node_index && edge.input == input) source = &edge;
          const Capacity* producer_capacity = nullptr;
          if (source)
            producer_capacity = &nodes[source->producer]->capacities[source->output];
          else if (node.input_declared[input])
            producer_capacity = &node.input_capacities[input];
          if (!producer_capacity) reject(next, "host copy requires a connected or exposed input");
          const bool derived_source =
              (source != nullptr) && !nodes[source->producer]->output_declared[source->output];
          if (derived_source != derived_sources) continue;

          const Layout* description = layout(node.registration->info.inputs[input].contract);
          const ParamObject fields = object(inputs.data[i].value, next);
          for (std::size_t j = 0; j < fields.size; ++j) {
            const std::string_view field_name = raw(fields.data[j].name);
            const std::string field_path = next + "." + std::string(field_name);
            tensor_field(description, field_name, field_path);  // Rejects a non-tensor field.
            const TensorSpec target = tensor(fields.data[j].value, field_path, true);
            const auto it = std::find(producer_capacity->names.begin(),
                                      producer_capacity->names.end(),
                                      field_name);
            if (it == producer_capacity->names.end())
              reject(field_path, "upstream output has no capacity for this field");
            const std::size_t index =
                static_cast<std::size_t>(it - producer_capacity->names.begin());
            if (!same_tensor(target, producer_capacity->tensors[index]))
              reject(field_path, "host-copy source must match the target dtype and shape");
            add_host_copy(node, input, *producer_capacity, index, target, field_path);
          }
        }
      }
    }

    // Monotonic release time of the admitted block `ordinal`, rounded up to a
    // clock tick, with every overflow reported instead of wrapped.
    Status deadline_for(std::size_t ordinal,
                        std::chrono::steady_clock::time_point& output) const noexcept {
      using Clock = std::chrono::steady_clock;
      std::int64_t offset_ns = 0;
      if (!release_offsets.empty()) {
        if (ordinal >= release_offsets.size())
          return failure(StatusCode::work_limit, "no mapped release remains");
        offset_ns = release_offsets[ordinal];
      } else {
        const long double release_ns =
            std::ceil(static_cast<long double>(ordinal) * 1.0e9L / replay_rate_hz);
        if (!std::isfinite(release_ns) || release_ns > std::numeric_limits<std::int64_t>::max())
          return failure(StatusCode::invalid_argument, "replay release exceeds nanosecond range");
        offset_ns = static_cast<std::int64_t>(release_ns);
      }

      const long double ticks =
          std::chrono::duration<long double, Clock::period>(std::chrono::nanoseconds(offset_ns))
              .count();
      if (std::ceil(ticks) > static_cast<long double>(Clock::duration::max().count()))
        return failure(StatusCode::invalid_argument, "release exceeds monotonic duration range");
      const Clock::duration delay =
          std::chrono::ceil<Clock::duration>(std::chrono::nanoseconds(offset_ns));
      if (pacing_origin > Clock::time_point::max() - delay)
        return failure(StatusCode::invalid_argument, "monotonic release deadline overflows");
      output = pacing_origin + delay;
      return success();
    }

    // The first push or step starts the real-time clock.
    Status start_pacing() noexcept {
      if (!real_time || pacing_started) return success();
      pacing_origin = std::chrono::steady_clock::now();
      std::chrono::steady_clock::time_point last;
      // Validate the complete authored schedule before the first dispatch.
      const Status status = deadline_for(blocks.size() - 1, last);
      if (is_ok(status)) pacing_started = true;
      return status;
    }

    // Index the configured blocks for record_push; allocates once, at prepare.
    void index_blocks() {
      block_order.clear();
      for (std::size_t i = 0; i < blocks.size(); ++i)
        block_order.emplace_back(blocks[i].block_index, i);
      std::sort(block_order.begin(), block_order.end());
      block_pushed.assign(blocks.size(), 0);
      pushed_distinct = 0;
      pushed_stray = false;
    }

    // Mark one accepted push of this dwell; a block index pushed twice or not
    // configured makes the dwell stray.
    void record_push(std::int64_t block_index) noexcept {
      const auto found = std::lower_bound(block_order.begin(),
                                          block_order.end(),
                                          std::pair<std::int64_t, std::size_t>{block_index, 0});
      if (found == block_order.end() || found->first != block_index ||
          (block_pushed[found->second] != 0u)) {
        pushed_stray = true;
        return;
      }
      block_pushed[found->second] = 1;
      ++pushed_distinct;
    }

    // A refusal naming the component: "<name>: <reason>".
    Status named(const std::string& name, Status status) noexcept {
      std::snprintf(rearm_message,
                    sizeof(rearm_message),
                    "%s: %s",
                    name.c_str(),
                    status.message ? status.message : "refused");
      return {status.code, rearm_message};
    }

    // A re-arm target list and its named point scene; `knots` is the scene's trajectory
    // interface when the entry carries a trajectory.
    struct SceneUpdate {
      IPointScene* scene;
      const DwellTargets* entry;
      const std::string* name;
      ITrajectoryScene* knots = nullptr;
    };

    // A re-arm phase code and its named waveform.
    struct ChipUpdate {
      IWaveform* waveform;
      const DwellChips* entry;
      const std::string* name;
    };

    // Pairs each re-arm target list with its named point scene and checks the
    // targets in place; changes nothing.
    Status rearm_scenes(const DwellUpdate& update, std::vector<SceneUpdate>& scenes) {
      for (const DwellTargets& entry : update.targets) {
        if ((!entry.scene.data && entry.scene.size) || entry.scene.size > 127 ||
            (!entry.targets.data() && !entry.targets.empty()))
          return failure(StatusCode::invalid_argument, "re-arm target entry is invalid");
        const std::string_view name = raw(entry.scene);
        IPointScene* scene = nullptr;
        const std::string* scene_name = nullptr;
        for (const std::unique_ptr<Model>& model : models)
          if (model->name == name) {
            scene = dynamic_cast<IPointScene*>(model->identity);
            scene_name = &model->name;
          }
        if (!scene_name) {
          std::snprintf(rearm_message,
                        sizeof(rearm_message),
                        "re-arm targets name no model '%.*s'",
                        static_cast<int>(name.size()),
                        name.data());
          return {StatusCode::invalid_argument, rearm_message};
        }
        if (!scene)
          return named(*scene_name,
                       failure(StatusCode::invalid_argument, "re-arm targets need a point scene"));
        for (const SceneUpdate& prior : scenes)
          if (prior.scene == scene)
            return named(*scene_name,
                         failure(StatusCode::invalid_argument, "re-arm targets repeat this scene"));
        if (entry.trajectory) {
          auto* knots = dynamic_cast<ITrajectoryScene*>(scene);
          if (!knots)
            return named(*scene_name,
                         failure(StatusCode::invalid_argument,
                                 "re-arm trajectory targets need a point scene with trajectories"));
          const Status status = knots->check_trajectories(entry.targets, *entry.trajectory);
          if (!is_ok(status)) return named(*scene_name, status);
          scenes.push_back({scene, &entry, scene_name, knots});
          continue;
        }
        const Status status = scene->check_targets(entry.anchor, entry.targets);
        if (!is_ok(status)) return named(*scene_name, status);
        scenes.push_back({scene, &entry, scene_name});
      }
      return success();
    }

    // Pairs each re-arm phase code with its named waveform and checks the chips
    // in place; changes nothing.
    Status rearm_chips(const DwellUpdate& update, std::vector<ChipUpdate>& codes) {
      for (const DwellChips& entry : update.chips) {
        if ((!entry.waveform.data && entry.waveform.size) || entry.waveform.size > 127 ||
            (!entry.chips.data() && !entry.chips.empty()))
          return failure(StatusCode::invalid_argument, "re-arm chip entry is invalid");
        const std::string_view name = raw(entry.waveform);
        IWaveform* waveform = nullptr;
        const std::string* waveform_name = nullptr;
        for (const std::unique_ptr<Model>& model : models)
          if (model->name == name) {
            waveform = dynamic_cast<IWaveform*>(model->identity);
            waveform_name = &model->name;
          }
        if (!waveform_name) {
          std::snprintf(rearm_message,
                        sizeof(rearm_message),
                        "re-arm chips name no model '%.*s'",
                        static_cast<int>(name.size()),
                        name.data());
          return {StatusCode::invalid_argument, rearm_message};
        }
        if (!waveform)
          return named(*waveform_name,
                       failure(StatusCode::invalid_argument, "re-arm chips need a waveform"));
        for (const ChipUpdate& prior : codes)
          if (prior.waveform == waveform)
            return named(
                *waveform_name,
                failure(StatusCode::invalid_argument, "re-arm chips repeat this waveform"));
        const Status status = waveform->check_chips(0, entry.chips);
        if (!is_ok(status)) return named(*waveform_name, status);
        codes.push_back({waveform, &entry, waveform_name});
      }
      return success();
    }

    // A re-arm knot list and its named motion model.
    struct MotionUpdate {
      IKnotMotion* motion;
      const DwellMotion* entry;
      const std::string* name;
    };

    // Sorted model names with their positions (model_index), built once.
    void index_models() {
      if (model_index.size() == models.size()) return;
      model_index.clear();
      model_index.reserve(models.size());
      for (std::size_t i = 0; i < models.size(); ++i)
        model_index.emplace_back(std::string_view(models[i]->name), i);
      std::sort(model_index.begin(), model_index.end());
    }

    // The position of the model named `name` in `models`, or models.size().
    [[nodiscard]] std::size_t indexed_model(std::string_view name) const noexcept {
      const auto found = std::lower_bound(model_index.begin(),
                                          model_index.end(),
                                          std::pair<std::string_view, std::size_t>{name, 0});
      return found == model_index.end() || found->first != name ? models.size() : found->second;
    }

    // A re-arm parameter entry: its named model and the entry normalized against the model's
    // schema.
    struct ParamUpdate {
      IParamUpdate* target;
      Model* model;
      DocumentPtr params;
    };

    // Pairs each re-arm parameter entry with its named model, copies and normalizes it as
    // configure (or configure_yaml) did the model's parameters, with the same limits, and checks
    // it in place; changes nothing.
    Status rearm_params(const DwellUpdate& update, std::vector<ParamUpdate>& out) {
      if (update.params.empty()) return success();
      index_models();
      std::vector<std::uint8_t> named_once(models.size(), 0);
      out.reserve(update.params.size());
      for (const DwellParams& entry : update.params) {
        if ((entry.model.data == nullptr && entry.model.size != 0) || entry.model.size > 127)
          return failure(StatusCode::invalid_argument, "re-arm parameter entry is invalid");
        const std::string_view name = raw(entry.model);
        const std::size_t index = indexed_model(name);
        if (index == models.size()) {
          std::snprintf(rearm_message,
                        sizeof(rearm_message),
                        "re-arm params name no model '%.*s'",
                        static_cast<int>(name.size()),
                        name.data());
          return {StatusCode::invalid_argument, rearm_message};
        }
        Model& model = *models[index];
        auto* target = dynamic_cast<IParamUpdate*>(model.identity);
        if (!target)
          return named(model.name,
                       failure(StatusCode::invalid_argument,
                               "re-arm params need a model with replaceable parameters"));
        if (named_once[index])
          return named(model.name,
                       failure(StatusCode::invalid_argument, "re-arm params repeat this model"));
        named_once[index] = 1;

        config::Error error{};
        config::Document* copied = nullptr;
        Status status = config::copy_params(entry.params, copied, error, options.config);
        DocumentPtr copy(copied);
        config::Document* normalized = nullptr;
        if (is_ok(status))
          status = si_values ? config::normalize_params(*model.schema,
                                                        config::params(*copy),
                                                        normalized,
                                                        error,
                                                        options.config)
                             : config::normalize_authored_params(*model.schema,
                                                                 config::params(*copy),
                                                                 normalized,
                                                                 error,
                                                                 options.config);
        DocumentPtr owner(normalized);
        if (!is_ok(status)) {
          std::snprintf(rearm_message,
                        sizeof(rearm_message),
                        "%.127s: re-arm params%.160s: %.200s",
                        model.name.c_str(),
                        error.path[0] == '$' ? error.path + 1 : error.path,
                        error.message[0] ? error.message
                        : status.message ? status.message
                                         : "refused");
          return {status.code, rearm_message};
        }
        status = target->check_params(config::params(*owner));
        if (!is_ok(status)) return named(model.name, status);
        out.push_back({target, &model, std::move(owner)});
      }
      return success();
    }

    // Replaces the models' parameters with the checked entries for the rest of the re-arm's
    // checks, and restores the previous ones unless commit() is called: a refusal after it
    // changes nothing. A failed restore is latched as the run fault.
    class TrialParams {
     public:
      TrialParams(Impl& impl, std::vector<ParamUpdate>& updates) noexcept
          : impl_(impl), updates_(updates) {}
      TrialParams(const TrialParams&) = delete;
      TrialParams& operator=(const TrialParams&) = delete;
      ~TrialParams() { restore(); }

      Status apply() noexcept {
        for (ParamUpdate& update : updates_) {
          const Status status = update.target->replace_params(config::params(*update.params));
          if (!is_ok(status)) return impl_.named(update.model->name, status);
          ++applied_;
        }
        return success();
      }

      // The models keep the new parameters; the composer keeps their documents.
      void commit() noexcept {
        for (ParamUpdate& update : updates_) update.model->replaced = std::move(update.params);
        applied_ = 0;
      }

     private:
      void restore() noexcept {
        while (applied_ > 0) {
          const ParamUpdate& update = updates_[--applied_];
          const Status status = update.target->replace_params(update.model->current());
          if (is_ok(status)) continue;
          std::snprintf(impl_.restore_message,
                        sizeof(impl_.restore_message),
                        "%s: restoring the parameters failed: %s",
                        update.model->name.c_str(),
                        status.message ? status.message : "refused");
          impl_.queued_executor->latch_fault({status.code, impl_.restore_message});
        }
      }

      Impl& impl_;
      std::vector<ParamUpdate>& updates_;
      std::size_t applied_ = 0;
    };

    static bool same_description(const SignalDescription& a, const SignalDescription& b) noexcept {
      return a.domain == b.domain && a.unit == b.unit && a.dtype == b.dtype &&
             a.noise_power == b.noise_power && a.noise_bandwidth_hz == b.noise_bandwidth_hz &&
             a.sample_rate_hz == b.sample_rate_hz && a.quantization_step == b.quantization_step &&
             a.fd_fourier_scale_s == b.fd_fourier_scale_s &&
             a.fd_noise_interval_s == b.fd_noise_interval_s && a.proper_noise == b.proper_noise &&
             a.complex_linear == b.complex_linear && a.dc_free == b.dc_free &&
             a.gate_enabled == b.gate_enabled && a.gate_s.begin_s == b.gate_s.begin_s &&
             a.gate_s.end_s == b.gate_s.end_s && a.blanks_s == b.blanks_s &&
             a.blank_count == b.blank_count && a.geometry == b.geometry;
    }

    // After the models took new parameters and every component checked the collection start:
    // a stage output that another stage consumes keeps the description its consumer was
    // composed with (IStageDescriptionUpdate).
    Status check_consumed_descriptions() noexcept {
      for (const Edge& edge : edges) {
        const Node& producer = *nodes[edge.producer];
        const auto* staged = dynamic_cast<const IStageDescriptionUpdate*>(producer.stage);
        if (staged == nullptr || edge.output >= producer.capacities.size()) continue;
        const Capacity& composed = producer.capacities[edge.output];
        const SignalDescription* next = staged->staged_description(edge.output);
        // No description now (null) where the consumer was composed with one is a change too.
        if (!composed.described || (next != nullptr && same_description(*next, composed.signal)))
          continue;
        std::snprintf(rearm_message,
                      sizeof(rearm_message),
                      "%s: re-arm would change the signal description that %s consumes",
                      producer.name.c_str(),
                      nodes[edge.consumer]->name.c_str());
        return {StatusCode::not_supported, rearm_message};
      }
      return success();
    }

    // Parameter entries need every stage to derive its model and timeline values again at the
    // collection start (IParamUpdateStage), and every model to keep none across it
    // (IParamUpdateModel); one that keeps values derived at composition, bind or prepare would
    // run on with stale ones. A re-arm without entries passes; changes nothing.
    Status check_param_stages(const DwellUpdate& update) noexcept {
      if (update.params.empty()) return success();
      for (const std::unique_ptr<Node>& node : nodes)
        if (dynamic_cast<const IParamUpdateStage*>(node->stage) == nullptr) {
          std::snprintf(rearm_message,
                        sizeof(rearm_message),
                        "%s: re-arm params need a stage that follows parameter replacement",
                        node->name.c_str());
          return {StatusCode::not_supported, rearm_message};
        }
      // So does every model: one that keeps a value derived from another model's parameters
      // would run on with it (IParamUpdateModel).
      for (const std::unique_ptr<Model>& model : models)
        if (dynamic_cast<const IParamUpdateModel*>(model->identity) == nullptr) {
          std::snprintf(rearm_message,
                        sizeof(rearm_message),
                        "%s: re-arm params need a model that follows parameter replacement",
                        model->name.c_str());
          return {StatusCode::not_supported, rearm_message};
        }
      return success();
    }

    // A refusal of a new window count, in rearm_message: "<timeline>: re-arm would change the
    // collection's window count: <reason>".
    Status window_refusal(const std::string& timeline, Status refusal) noexcept {
      std::snprintf(rearm_message,
                    sizeof(rearm_message),
                    "%s: re-arm would change the collection's window count: %s",
                    timeline.c_str(),
                    refusal.message ? refusal.message : "refused");
      return {refusal.code, rearm_message};
    }

    // The block list a re-arm stages, and the bookkeeping that goes with it.
    struct NextBlocks {
      std::vector<BlockHeader> blocks, authored;
      std::vector<std::pair<std::int64_t, std::size_t>> order;
      std::vector<std::uint8_t> pushed;
      std::int64_t windows = 0;
      bool replan = false;
    };

    // The next dwell's blocks for the collection `staged` that follows `current` (as the
    // timeline `timeline` staged it): the current headers (and the authored ones after a
    // repartition) moved by the change of collection epoch, or, for another window count,
    // the memory plan's partition of it (replanned_blocks). Changes nothing.
    Status next_blocks(const TimelineDescription& current,
                       const TimelineDescription& staged,
                       const std::string& timeline,
                       NextBlocks& out) {
      const std::int64_t from = current.collection_epoch.gps_ns,
                         to = staged.collection_epoch.gps_ns;
      bool valid = true;
      const auto moved = [&](std::vector<BlockHeader> headers) {
        for (BlockHeader& header : headers) {
          __extension__ const __int128 epoch =
              static_cast<__int128>(header.epoch.gps_ns) - from + to;
          if (epoch < INT64_MIN || epoch > INT64_MAX)
            valid = false;
          else
            header.epoch.gps_ns = static_cast<std::int64_t>(epoch);
        }
        return headers;
      };
      out.blocks = moved(blocks);
      out.windows = staged.planned_windows;
      out.replan = out.windows != current.planned_windows;
      if (repartitioned && !out.replan) out.authored = moved(planned_blocks);
      if (!valid)
        return failure(StatusCode::invalid_argument, "re-arm block epochs exceed the Epoch range");
      if (!out.replan) return success();
      std::vector<BlockHeader> partition;
      const Status status = replanned_blocks(out.windows,
                                             current,
                                             out.blocks.front(),
                                             partition,
                                             out.order,
                                             out.pushed);
      if (!is_ok(status)) return window_refusal(timeline, status);
      out.blocks.swap(partition);
      return success();
    }

    // Install the staged blocks (apply phase; swaps only). After a new window count the
    // configured partition no longer describes the collection: the new blocks are the
    // authored ones too.
    void install_blocks(NextBlocks& next) noexcept {
      blocks.swap(next.blocks);
      if (next.replan) {
        block_order.swap(next.order);
        block_pushed.swap(next.pushed);
        planned_blocks.clear();
        repartitioned = false;
        planning_options.window_count = next.windows;
      } else if (repartitioned) {
        planned_blocks.swap(next.authored);
      }
    }

    // The blocks of a collection of `windows` windows that a re-arm stages in place of the
    // current collection (`current`, whose window count differs), as the memory plan
    // partitions it: blocks of the plan's selected shape from its first window and block
    // index, the last one shorter, each a copy of `model` (the first moved block) otherwise.
    // Only a memory plan's partition of the whole collection follows another count: authored
    // blocks (no plan), authored release offsets and blocks that cover part of the collection
    // keep theirs, so the re-arm is refused with not_supported. The executor must admit the
    // new partition (QueuedExecutor::check_collection_windows). Changes nothing; `order` and
    // `pushed` receive the push bookkeeping of the new list.
    Status replanned_blocks(std::int64_t windows,
                            const TimelineDescription& current,
                            const BlockHeader& model,
                            std::vector<BlockHeader>& out,
                            std::vector<std::pair<std::int64_t, std::size_t>>& order,
                            std::vector<std::uint8_t>& pushed) const {
      if (!planned_mode || planned_shape < 1 || !release_offsets.empty() ||
          planning_options.first_window != current.first_window ||
          planning_options.window_count != current.planned_windows)
        return failure(StatusCode::not_supported,
                       "only a memory plan's partition of the whole collection follows it; "
                       "authored blocks keep their windows");
      const Status status = queued_executor->check_collection_windows(windows);
      if (!is_ok(status)) return status;
      const auto count = static_cast<std::size_t>(
          windows / planned_shape + static_cast<std::int64_t>(windows % planned_shape != 0));
      out.clear();
      out.reserve(count);
      for (std::size_t i = 0; i < count; ++i) {
        const std::int64_t offset = static_cast<std::int64_t>(i) * planned_shape;
        BlockHeader header = model;
        header.block_index = planning_options.first_block_index + static_cast<std::int64_t>(i);
        header.window_begin = planning_options.first_window + offset;
        header.window_count =
            static_cast<std::int32_t>(std::min<std::int64_t>(planned_shape, windows - offset));
        out.push_back(header);  // tx_count: the prepared rows, resolved at apply.
      }
      order.clear();
      order.reserve(count);
      for (std::size_t i = 0; i < count; ++i) order.emplace_back(out[i].block_index, i);
      pushed.assign(count, 0);
      return success();
    }

    // Pairs each re-arm knot list with its named motion model and checks the
    // knots in place; changes nothing. Names are found in model_index, so many
    // entries cost O(entries log models).
    Status rearm_motions(const DwellUpdate& update, std::vector<MotionUpdate>& motions) {
      if (update.motions.empty()) return success();
      index_models();
      std::vector<std::uint8_t> named_once(models.size(), 0);
      motions.reserve(update.motions.size());
      for (const DwellMotion& entry : update.motions) {
        const MotionKnots& knots = entry.knots;
        if ((!entry.model.data && entry.model.size) || entry.model.size > 127 ||
            (!knots.times_s.data() && !knots.times_s.empty()) ||
            (!knots.positions_m.data() && !knots.positions_m.empty()) ||
            (!knots.velocities_m_s.data() && !knots.velocities_m_s.empty()) ||
            (!knots.attitudes.data() && !knots.attitudes.empty()))
          return failure(StatusCode::invalid_argument, "re-arm motion entry is invalid");
        const std::string_view name = raw(entry.model);
        const auto found = std::lower_bound(model_index.begin(),
                                            model_index.end(),
                                            std::pair<std::string_view, std::size_t>{name, 0});
        if (found == model_index.end() || found->first != name) {
          std::snprintf(rearm_message,
                        sizeof(rearm_message),
                        "re-arm motions name no model '%.*s'",
                        static_cast<int>(name.size()),
                        name.data());
          return {StatusCode::invalid_argument, rearm_message};
        }
        const Model& model = *models[found->second];
        auto* motion = dynamic_cast<IKnotMotion*>(model.identity);
        if (!motion)
          return named(model.name,
                       failure(StatusCode::invalid_argument,
                               "re-arm motions need a model with replaceable knots"));
        if (named_once[found->second])
          return named(model.name,
                       failure(StatusCode::invalid_argument, "re-arm motions repeat this model"));
        named_once[found->second] = 1;
        const Status status = motion->check_knots(knots);
        if (!is_ok(status)) return named(model.name, status);
        motions.push_back({motion, &entry, &model.name});
      }
      return success();
    }

    // Session::rearm, two-phase: every check (quiescence, targets, chips,
    // knots, the timeline restart, each component's collection start, the
    // next block headers, and for a collection of another window count the
    // plan's blocks of that count) runs before anything changes. Then the
    // executor takes the new window count, the knots, targets and chips are
    // replaced, the timeline and every other component apply the collection
    // start, and the block headers and pacing move to the new dwell. With `restage`
    // (Session::restage) the timeline stages the configured collection again instead of the next
    // one, and only before any block of it was pushed; everything else is shared.
    Status rearm(const DwellUpdate& update, bool restage) noexcept {
      constexpr Status not_quiescent{StatusCode::invalid_argument,
                                     "re-arm needs a quiescent Session"};
      if (restage && (rearmed || admitted != 0 || pushed_distinct != 0 || pushed_stray))
        return failure(StatusCode::invalid_argument,
                       "restage needs the configured collection with no block pushed");
      if (pushed_stray)
        return failure(StatusCode::invalid_argument,
                       "re-arm needs every block of the dwell pushed exactly once; a block was "
                       "pushed twice or is not one of the dwell's blocks");
      if (pushed_distinct != 0 && pushed_distinct != blocks.size()) return not_quiescent;
      bool idle = false;
      Status status = queued_executor->quiescent(idle);
      if (!is_ok(status)) return status;
      if (!idle) return not_quiescent;

      // Every block is complete, so a device fault found by its checks belongs to this
      // dwell: report it now, as the run fault, rather than against the next dwell.
      const auto drained = [&](const auto* object, const std::string& name) -> Status {
        Status found = success();
        if (const auto* stage = dynamic_cast<const IStageDrainStatus*>(object))
          found = stage->drained_status();
        if (is_ok(found))
          if (const auto* mechanism = dynamic_cast<const IScatteringMechanism*>(object))
            found = mechanism->drained_status();
        if (is_ok(found)) return found;
        found = named(name, found);
        queued_executor->latch_fault(found);
        return found;
      };
      for (const std::unique_ptr<Model>& model : models) {
        status = drained(model->identity, model->name);
        if (!is_ok(status)) return status;
      }
      for (const std::unique_ptr<Node>& node : nodes) {
        status = drained(node->stage, node->name);
        if (!is_ok(status)) return status;
      }

      try {
        // Every stage and model must follow the collection start; exactly one
        // timeline restarts.
        struct Component {
          ICollectionStart* start;
          const std::string* name;
        };
        std::vector<Component> components;
        ICollectionTimeline* restart = nullptr;
        const ITimeline* timeline = nullptr;
        const std::string* timeline_name = nullptr;
        const auto add = [&](auto* object, const std::string& name) -> Status {
          auto* start = dynamic_cast<ICollectionStart*>(object);
          if (!start) {
            std::snprintf(rearm_message,
                          sizeof(rearm_message),
                          "%s does not support re-arm",
                          name.c_str());
            return {StatusCode::not_supported, rearm_message};
          }
          components.push_back({start, &name});
          return success();
        };
        for (const std::unique_ptr<Model>& model : models) {
          status = add(model->identity, model->name);
          if (!is_ok(status)) return status;
          if (auto* candidate = dynamic_cast<ICollectionTimeline*>(model->identity)) {
            if (restart)
              return failure(StatusCode::not_supported, "re-arm needs exactly one timeline model");
            restart = candidate;
            timeline = dynamic_cast<const ITimeline*>(model->identity);
            timeline_name = &model->name;
          }
        }
        for (const std::unique_ptr<Node>& node : nodes) {
          status = add(node->stage, node->name);
          if (!is_ok(status)) return status;
        }
        if (!restart || !timeline)
          return failure(StatusCode::not_supported, "re-arm needs a timeline model that restarts");
        // The models apply their collection start in dependency order (model_order: each
        // after the models it binds, as they were created and prepared), so a model reads
        // what its bound models derived for this collection. components[i] is models[i].
        // Computed here: nothing allocates once the apply phase began.
        const std::vector<std::size_t> apply_order = model_order();
        ICollectionRestage* restager = nullptr;
        if (restage) {
          for (const std::unique_ptr<Model>& model : models)
            if (&model->name == timeline_name)
              restager = dynamic_cast<ICollectionRestage*>(model->identity);
          if (!restager)
            return named(*timeline_name,
                         failure(StatusCode::not_supported,
                                 "restage needs a timeline model that restages its collection"));
        }

        status = check_param_stages(update);
        if (!is_ok(status)) return status;

        // Each target list goes to its named point scene, checked in place.
        std::vector<SceneUpdate> scenes;
        status = rearm_scenes(update, scenes);
        if (!is_ok(status)) return status;

        // Each phase code goes to its named waveform (ID zero), checked in place.
        std::vector<ChipUpdate> codes;
        status = rearm_chips(update, codes);
        if (!is_ok(status)) return status;

        // Each knot list goes to its named motion model, checked in place.
        std::vector<MotionUpdate> motions;
        status = rearm_motions(update, motions);
        if (!is_ok(status)) return status;

        // Each parameter entry goes to its named model, normalized and checked in place.
        std::vector<ParamUpdate> parameters;
        status = rearm_params(update, parameters);
        if (!is_ok(status)) return status;
        // A waveform's chips were checked against its current count; its parameters may give
        // it another code, so one update gives a waveform either chips or parameters.
        for (const ParamUpdate& parameter : parameters)
          for (const ChipUpdate& code : codes)
            if (dynamic_cast<IWaveform*>(parameter.model->identity) == code.waveform)
              return named(parameter.model->name,
                           failure(StatusCode::invalid_argument,
                                   "re-arm chips and params name the same waveform"));

        // Stage the timeline restart, then let every component check it. The models hold
        // their new parameters for these checks; a refusal restores the previous ones.
        TimelineDescription current{};
        status = timeline->describe(current);
        if (!is_ok(status)) return named(*timeline_name, status);
        TrialParams trial(*this, parameters);
        status = trial.apply();
        if (!is_ok(status)) return status;
        CollectionStart start{};
        const Epoch* requested = update.start ? &*update.start : nullptr;
        status = restager ? restager->restage_collection(requested, start)
                          : restart->next_collection(requested, start);
        if (!is_ok(status)) return named(*timeline_name, status);
        for (const Component& component : components) {
          status = component.start->check_collection_start(start);
          if (!is_ok(status)) return named(*component.name, status);
        }
        if (!parameters.empty()) {
          status = check_consumed_descriptions();
          if (!is_ok(status)) return status;
        }

        // The next dwell's blocks: moved to the new epoch, or the plan's partition of a new
        // window count.
        NextBlocks next;
        status = next_blocks(current, start.timeline, *timeline_name, next);
        if (!is_ok(status)) return status;

        // Apply. Nothing below allocates; a failure is latched as the run fault. The executor
        // takes a new window count first, when nothing else has changed yet, so a refusal
        // there still changes nothing (the checks above make it unreachable).
        if (next.replan) {
          status = queued_executor->set_collection_windows(next.windows);
          if (!is_ok(status)) return window_refusal(*timeline_name, status);
        }
        const auto apply = [&](Status value, const std::string& name) noexcept {
          if (is_ok(value)) return value;
          value = named(name, value);
          queued_executor->latch_fault(value);
          return value;
        };
        // The models keep the parameters they took for the checks.
        trial.commit();
        // Knots first: a scene's targets may ride the replaced motion.
        for (const MotionUpdate& motion : motions) {
          status = motion.motion->replace_knots(motion.entry->knots);
          if (!is_ok(status)) return apply(status, *motion.name);
        }
        // Trajectory knots reach the device here, before any work of the new dwell.
        for (const SceneUpdate& update_scene : scenes) {
          status = update_scene.knots
                       ? update_scene.knots->replace_trajectories(update_scene.entry->targets,
                                                                  *update_scene.entry->trajectory)
                       : update_scene.scene->replace_targets(update_scene.entry->anchor,
                                                             update_scene.entry->targets);
          if (!is_ok(status)) return apply(status, *update_scene.name);
        }
        // New chips are on the device before any stage (pulse compression)
        // rebuilds from them in its collection start.
        for (const ChipUpdate& code : codes) {
          status = code.waveform->replace_chips(0, code.entry->chips);
          if (!is_ok(status)) return apply(status, *code.name);
        }
        for (const Component& component : components)
          if (component.name == timeline_name) {
            status = component.start->apply_collection_start(start);
            if (!is_ok(status)) return apply(status, *component.name);
          }
        for (const std::size_t index : apply_order) {
          const Component& component = components[index];
          if (component.name == timeline_name) continue;
          status = component.start->apply_collection_start(start);
          if (!is_ok(status)) return apply(status, *component.name);
        }
        for (std::size_t index = models.size(); index < components.size(); ++index) {
          const Component& component = components[index];
          status = component.start->apply_collection_start(start);
          if (!is_ok(status)) return apply(status, *component.name);
        }
        // The restarted timeline decides each block's transmit rows again.
        // Storage is fixed, so a block that needs more rows than it holds is refused. The
        // authored list a memory plan repartitioned only describes the configuration (see
        // authored_block_at) and holds no storage, so its rows are not bounded.
        for (std::vector<BlockHeader>* headers : {&next.blocks, &next.authored})
          for (BlockHeader& header : *headers) {
            std::int32_t rows = 0;
            status = transmit_rows(header.window_begin, header.window_count, rows);
            if (!is_ok(status)) return apply(status, *timeline_name);
            if (headers == &next.blocks && rows > prepared_rows)
              return apply(failure(StatusCode::work_limit,
                                   "the new collection needs more transmit rows in a block "
                                   "than were prepared"),
                           *timeline_name);
            header.tx_count = rows;
          }
        install_blocks(next);
        admitted = 0;
        std::fill(block_pushed.begin(), block_pushed.end(), std::uint8_t{0});
        pushed_distinct = 0;
        pacing_started = false;
        rearmed = rearmed || !restage;
        return success();
      } catch (const std::bad_alloc&) {
        return failure(StatusCode::out_of_memory, "re-arm allocation failed");
      } catch (...) {
        return failure(StatusCode::internal, "re-arm failed");
      }
    }

    // Source transmit rows of windows [first, first + count): the largest
    // ITimeline::transmit_count of the composition's timelines, or `count`
    // without one. A timeline with a look-back that does not implement the
    // count fails here with not_supported.
    Status transmit_rows(std::int64_t first, std::int32_t count, std::int32_t& out) const noexcept {
      std::int32_t most = count;
      for (const std::unique_ptr<Model>& model : models) {
        const auto* timeline = dynamic_cast<const ITimeline*>(model->identity);
        if (!timeline) continue;
        std::int32_t rows = 0;
        const Status status = timeline->transmit_count(first, count, rows);
        if (!is_ok(status)) return status;
        most = std::max(most, rows);
      }
      out = most;
      return success();
    }

    // Give every authored block the transmit rows its windows hear: the
    // timeline's count, or one per window without a timeline.
    void resolve_transmit_counts() {
      for (std::size_t i = 0; i < blocks.size(); ++i) {
        BlockHeader& header = blocks[i];
        checked(transmit_rows(header.window_begin, header.window_count, header.tx_count),
                "$.execution.blocks[" + std::to_string(i) + "]");
        prepared_rows = std::max(prepared_rows, header.tx_count);
      }
    }

    // Replace the authored blocks with the planner's partition unless they
    // already match it. Authored release offsets cannot follow a repartition.
    void select_blocks(const PlanReport& report) {
      const std::int32_t windows_per_block = report.shape.windows;
      if (windows_per_block < 1)
        reject("$.execution.memory_plan", "planned transport shape differs", StatusCode::internal);
      planned_shape = windows_per_block;
      prepared_rows = report.shape.transmissions;

      bool unchanged = true;
      std::int64_t ordinal = 0;
      for (const BlockHeader& block : blocks) {
        const std::int64_t remaining = planning_options.window_count - ordinal * windows_per_block;
        const std::int64_t count = std::min<std::int64_t>(windows_per_block, remaining);
        if (remaining <= 0 ||
            block.window_begin != planning_options.first_window + ordinal * windows_per_block ||
            block.window_count != count)
          unchanged = false;
        ++ordinal;
      }
      if (ordinal != (planning_options.window_count - 1) / windows_per_block + 1) unchanged = false;
      if (unchanged) return;

      if (!release_offsets.empty())
        reject("$.execution.release_offsets_ns",
               "repartition cannot reuse authored release offsets",
               StatusCode::not_supported);
      const BlockHeader& first = blocks.front();
      for (std::int64_t offset = 0; offset < planning_options.window_count;) {
        if (planned_blocks.size() == planned_blocks.capacity() ||
            planned_blocks.size() > static_cast<std::uint64_t>(INT64_MAX - first.block_index))
          reject("$.execution.memory_plan", "planned block bound differs", StatusCode::internal);
        BlockHeader header = first;
        header.block_index += static_cast<std::int64_t>(planned_blocks.size());
        header.window_begin += offset;
        header.window_count = static_cast<std::int32_t>(
            std::min<std::int64_t>(windows_per_block, planning_options.window_count - offset));
        checked(transmit_rows(header.window_begin, header.window_count, header.tx_count),
                "$.execution.memory_plan");
        if (header.tx_count > report.shape.transmissions)
          reject("$.execution.memory_plan",
                 "planned transmit rows differ from the timeline",
                 StatusCode::internal);
        planned_blocks.push_back(header);  // Reserved before any runtime callback.
        offset += header.window_count;
      }
      blocks.swap(planned_blocks);  // Keep the authored headers for authored_block_at.
      repartitioned = true;
    }

    // Create every model and stage object from its normalized params.
    // Models are created in model_order, so a model's bound models exist
    // when it receives them.
    void create_objects() {
      origin = CompositionFailureOrigin::internal;
      for (const std::size_t index : model_order()) {
        Model& model = *models[index];
        origin = CompositionFailureOrigin::factory;
        checked_model(registry->create_model(model.type.c_str(), *model.params, model.handle),
                      model.path,
                      model.path);
        origin = CompositionFailureOrigin::internal;
        keep_documents(model.handle.owner, documents);
        model.identity = model.handle.object;
        if (!model.registration->model_count) continue;

        auto* binder = dynamic_cast<IModelBinder*>(model.identity);
        if (!binder)
          reject(model.path + ".type",
                 "model declares model slots but does not accept bindings",
                 StatusCode::internal);
        std::vector<ModelBinding> bindings;
        for (const SlotBinding& binding : model.models) {
          // A planning model is prepared after shape selection, so no model
          // that is prepared before it may bind it.
          if (dynamic_cast<IStagePlanning*>(models[binding.model]->identity))
            reject(model.path + ".models." + model.registration->models[binding.slot].name,
                   "a model that implements IStagePlanning cannot be bound by another model",
                   StatusCode::not_supported);
          bindings.push_back(
              {static_cast<std::uint32_t>(binding.slot), models[binding.model]->identity});
        }
        origin = CompositionFailureOrigin::configuration;
        checked_model(binder->bind({bindings.data(), bindings.size()}),
                      model.path,
                      model.path + ".models");
        origin = CompositionFailureOrigin::internal;
      }

      for (const std::unique_ptr<Node>& node : nodes) {
        origin = CompositionFailureOrigin::factory;
        checked(registry->create_stage(node->type.c_str(), *node->params, node->handle),
                node->path);
        origin = CompositionFailureOrigin::internal;
        keep_documents(node->handle.owner, documents);
        // The memory planner needs every stage to declare its planning contract.
        if (planned_mode && !dynamic_cast<IStagePlanning*>(node->handle.object)) {
          origin = CompositionFailureOrigin::configuration;
          reject(node->path,
                 "stage " + node->name + " (" + node->type +
                     ") has no memory planning contract and cannot be used with "
                     "execution.memory_plan",
                 StatusCode::not_supported);
        }
      }
    }

    // Add the models in model_order (the pipeline prepares them in that
    // order) and the created stages, which share the models by identity, to
    // a new Pipeline; then connect the flows and seal it.
    void construct() {
      origin = CompositionFailureOrigin::internal;
      pipeline = std::make_unique<Pipeline>(options.pipeline);
      checked(pipeline->set_truth_enabled(truth_enabled), "$.execution.truth_enabled");
      origin = CompositionFailureOrigin::configuration;
      for (const std::size_t index : model_order())
        checked(pipeline->add_model(models[index]->handle), models[index]->path);

      for (std::size_t node_index = 0; node_index < nodes.size(); ++node_index) {
        Node& node = *nodes[node_index];
        // An unbound optional slot gets no attachment; the stage sees null.
        std::vector<ModelAttachment> attachments;
        attachments.reserve(node.models.size());
        for (const SlotBinding& binding : node.models)
          attachments.push_back(
              {static_cast<std::uint32_t>(binding.slot), nullptr, models[binding.model]->identity});
        std::vector<OutputCapacity> capacities;
        capacities.reserve(node.capacities.size());
        for (const Capacity& capacity : node.capacities)
          capacities.push_back({capacity.bytes, capacity.tensors.data(), capacity.tensors.size()});
        node.stage = node.handle.object;
        NodeDefinition definition{&node.handle,
                                  node.params,
                                  attachments.data(),
                                  attachments.size(),
                                  node.stream,
                                  capacities.data(),
                                  capacities.size(),
                                  node.host_copies.data(),
                                  node.host_copies.size()};

        std::size_t index = 0;
        origin = CompositionFailureOrigin::configuration;
        checked(pipeline->add(definition, index), node.path);
        if (planned_mode)
          checked(pipeline->plan_host_copies(index,
                                             node.planned_host_copies.data(),
                                             node.planned_host_copies.size()),
                  node.path);
        origin = CompositionFailureOrigin::internal;
        if (index != node_index)
          reject(node.path, "pipeline node index differs", StatusCode::internal);
      }

      origin = CompositionFailureOrigin::configuration;
      for (const Edge& edge : edges)
        checked(pipeline->connect(edge.producer, edge.output, edge.consumer, edge.input),
                edge.path);
      for (const Endpoint& entry : ingress) {
        const Capacity& capacity = nodes[entry.node]->input_capacities[entry.port];
        const InputCapacity exposed{capacity.bytes,
                                    capacity.tensors.data(),
                                    capacity.tensors.size(),
                                    capacity.offsets.data()};
        checked(pipeline->expose_input(entry.node, entry.port, exposed), "$.execution.inputs");
      }
      checked(pipeline->seal(), "$.flows");
      configured = true;
    }

    // Build the pipeline from the authored document in `documents`, which
    // either configure entry has just stored.
    void build() {
      const Params& root = config::params(*documents->authored);
      keys(root, {"curf", "plugins", "models", "stages", "flows", "execution"}, "$");
      const Params& version = required(root, "curf", "$");
      keys(version, {"schema"}, "$.curf");
      if (integer(required(version, "schema", "$.curf"), "$.curf.schema") != 1)
        reject("$.curf.schema", "only pipeline schema one is supported", StatusCode::not_supported);

      // Execution options precede stages, which need the stream capacity and
      // the truth policy.
      plugins(root);
      execution_options(root);
      model_definitions(root);
      stage_definitions(root);
      flows(root);
      host_copies(root, false);
      create_objects();
      resolve_transmit_counts();
      derive_capacities();
      host_copies(root, true);
      construct();
    }
  };

  IStageCapacity::~IStageCapacity() = default;
  IStageDescriptionUpdate::~IStageDescriptionUpdate() = default;
  IParamUpdateStage::~IParamUpdateStage() = default;
  IStageDrainStatus::~IStageDrainStatus() = default;
  IRunFaultObserver::~IRunFaultObserver() = default;

  Composition::Composition(const ComposerOptions& options) noexcept : Composition(options, false) {}

  Composition::Composition(const ComposerOptions& options, bool queued) noexcept {
    try {
      impl_ = new Impl(options, queued);
    } catch (...) {
      impl_ = nullptr;  // Every member function checks for a missing Impl.
    }
  }

  Composition::~Composition() { delete impl_; }

  CompositionFailureOrigin Composition::failure_origin() const noexcept {
    return impl_ ? impl_->origin : CompositionFailureOrigin::internal;
  }

  const Registry& Composition::registry() const noexcept {
    if (impl_ && impl_->registry) return *impl_->registry;
    static const Registry empty({0, 0, 0, 0});
    return empty;
  }

  Status Composition::load_plugin(const PluginRequest& request, config::Error& error) noexcept {
    if (impl_) impl_->origin = CompositionFailureOrigin::internal;
    const Status status = guarded(error, [&] {
      if (!impl_) reject("$.plugins", "composition allocation failed", StatusCode::out_of_memory);
      impl_->load(request, "$.plugins");
    });
    return impl_ ? impl_->finish(status) : status;
  }

  Status Composition::configure_yaml(ParamString source,
                                     const CompositionOverride* overrides,
                                     std::size_t count,
                                     config::Error& error) noexcept {
    if (impl_) impl_->origin = CompositionFailureOrigin::internal;
    const Status status = guarded(error, [&] {
      if (!impl_) reject("$", "composition allocation failed", StatusCode::out_of_memory);
      impl_->require_open("$");
      impl_->origin = CompositionFailureOrigin::configuration;
      if (count && !overrides) reject("$", "override list has no storage");
      if (count > impl_->options.config.max_nodes)
        reject("$", "override count limit exceeded", StatusCode::work_limit);

      // Parse, then apply each override to produce a new authored document.
      impl_->documents = std::make_shared<Documents>();
      config::Error detail{};
      config::Document* document = nullptr;
      checked(config::parse_yaml_tree(source, document, detail, impl_->options.config),
              "$",
              &detail);
      impl_->documents->authored.reset(document);
      for (std::size_t i = 0; i < count; ++i) {
        document = nullptr;
        const Status override_status = config::override_yaml(*impl_->documents->authored,
                                                             overrides[i].path,
                                                             overrides[i].value,
                                                             document,
                                                             detail,
                                                             impl_->options.config);
        if (!is_ok(override_status)) {
          std::string location = "$.overrides[" + std::to_string(i) + "]";
          if (overrides[i].path.data &&
              overrides[i].path.size <= impl_->options.config.max_string_bytes)
            location += "[" + quoted(raw(overrides[i].path)) + "]";
          checked(override_status, location, &detail);
        }
        impl_->documents->authored.reset(document);
      }

      impl_->build();
    });
    if (!is_ok(status) && impl_) impl_->close();
    return impl_ ? impl_->finish(status) : status;
  }

  Status Composition::configure(const Params& pipeline, config::Error& error) noexcept {
    if (impl_) impl_->origin = CompositionFailureOrigin::internal;
    const Status status = guarded(error, [&] {
      if (!impl_) reject("$", "composition allocation failed", StatusCode::out_of_memory);
      impl_->require_open("$");
      impl_->origin = CompositionFailureOrigin::configuration;

      // Own a copy, so created objects never borrow the caller's tree.
      impl_->documents = std::make_shared<Documents>();
      config::Error detail{};
      config::Document* document = nullptr;
      checked(config::copy_params(pipeline, document, detail, impl_->options.config), "$", &detail);
      impl_->documents->authored.reset(document);
      impl_->si_values = true;
      impl_->build();
    });
    if (!is_ok(status) && impl_) impl_->close();
    return impl_ ? impl_->finish(status) : status;
  }

  Status Composition::check_without_run_context(config::Error& error) const noexcept {
    return guarded(error, [&] {
      if (!impl_ || !impl_->configured || impl_->closed)
        reject("$", "composition is not configured");
      std::vector<const Node*> needing;
      for (const std::unique_ptr<Node>& node : impl_->nodes)
        if (node->registration->needs_run_context) needing.push_back(node.get());
      if (needing.empty()) return;
      std::string names;
      for (std::size_t i = 0; i < needing.size(); ++i) {
        if (i) names += i + 1 == needing.size() ? " and " : ", ";
        names += needing[i]->name;
      }
      reject(
          needing.front()->path,
          (needing.size() == 1 ? "stage " + names + " prepares" : "stages " + names + " prepare") +
              " against a run context's scene and phases");
    });
  }

  Status Composition::check(config::Error& error) noexcept {
    if (impl_) impl_->origin = CompositionFailureOrigin::internal;
    const Status status = guarded(error, [&] {
      if (!impl_ || !impl_->configured || impl_->closed || impl_->one_slot_executor ||
          impl_->queued_executor)
        reject("$", "composition is not ready for a configuration check");
      impl_->origin = CompositionFailureOrigin::configuration;
      std::size_t node = 0;
      const Status checked_status = impl_->pipeline->check_configuration(node);
      if (is_ok(checked_status)) return;
      const std::string message = checked_status.message ? checked_status.message : "refused";
      if (node >= impl_->nodes.size()) reject("$.models", message, checked_status.code);
      const Node& refused = *impl_->nodes[node];
      reject(
          refused.path,
          "stage " + refused.name + " (" + refused.type + ") refused its configuration: " + message,
          checked_status.code);
    });
    // Configure is one-shot: the checked objects are never prepared.
    if (impl_) impl_->close();
    return impl_ ? impl_->finish(status) : status;
  }

  Status Composition::prepare(config::Error& error) noexcept {
    const RunContext run{impl_ ? impl_->run_id : 0, 0, nullptr, nullptr, nullptr};
    return prepare(run, {}, error);
  }

  Status Composition::prepare(const RunContext& run,
                              const ContractOwner& owner,
                              config::Error& error) noexcept {
    if (impl_) {
      impl_->origin = CompositionFailureOrigin::internal;
      // Session's reservation has already admitted this call. Even an early
      // validation failure freezes the consumer stream list.
      impl_->consumer_prepare_started = true;
    }
    const Status status = guarded(error, [&] {
      if (!impl_ || !impl_->configured || impl_->closed || impl_->one_slot_executor ||
          impl_->queued_executor)
        reject("$.execution", "composition is not ready for preparation");
      impl_->origin = CompositionFailureOrigin::runtime;
      if (run.run_id != impl_->run_id) reject("$.execution.run_id", "RunContext identity differs");
      if (run.device != impl_->execution.device)
        reject("$.execution.devices", "RunContext device differs");
      if ((run.scene || run.phases) && !owner.state)
        reject("$.execution", "scene and phases require a retained owner");
      checked(validate(owner), "$.execution");

      if (impl_->queued_mode) {
        impl_->queued_executor = std::make_unique<QueuedExecutor>();
        const Status prepared = impl_->planned_mode
                                    ? impl_->queued_executor->prepare(*impl_->pipeline,
                                                                      run,
                                                                      impl_->overlap_options,
                                                                      owner,
                                                                      impl_->graph_options,
                                                                      impl_->planning_options,
                                                                      &impl_->planning_failure)
                                    : impl_->queued_executor->prepare(*impl_->pipeline,
                                                                      run,
                                                                      impl_->overlap_options,
                                                                      owner,
                                                                      impl_->graph_options);
        impl_->planning_failure_valid =
            !is_ok(prepared) && impl_->planning_failure.failure_resource != PlanResource::none;
        checked(prepared, "$.execution");
      } else {
        impl_->one_slot_executor = std::make_unique<OneSlotExecutor>();
        const Status prepared = impl_->planned_mode
                                    ? impl_->one_slot_executor->prepare(*impl_->pipeline,
                                                                        run,
                                                                        impl_->execution,
                                                                        owner,
                                                                        impl_->graph_options,
                                                                        impl_->planning_options,
                                                                        &impl_->planning_failure)
                                    : impl_->one_slot_executor->prepare(*impl_->pipeline,
                                                                        run,
                                                                        impl_->execution,
                                                                        owner,
                                                                        impl_->graph_options);
        impl_->planning_failure_valid =
            !is_ok(prepared) && impl_->planning_failure.failure_resource != PlanResource::none;
        checked(prepared, "$.execution");
      }

      if (impl_->planned_mode) {
        PlanReport report{};
        checked(impl_->queued_executor ? impl_->queued_executor->plan_report(report)
                                       : impl_->one_slot_executor->plan_report(report),
                "$.execution.memory_plan");
        impl_->select_blocks(report);
      }
      if (impl_->queued_executor) impl_->index_blocks();
    });
    if (!is_ok(status) && impl_ && (impl_->one_slot_executor || impl_->queued_executor)) {
      impl_->preparation_failure = status;
      impl_->close();
    }
    return impl_ ? impl_->finish(status) : status;
  }

  std::size_t Composition::block_count() const noexcept {
    return impl_ && impl_->configured ? impl_->blocks.size() : 0;
  }

  std::size_t Composition::authored_block_count() const noexcept {
    return !impl_ || !impl_->configured ? 0
           : impl_->repartitioned       ? impl_->planned_blocks.size()
                                        : impl_->blocks.size();
  }

  Status Composition::authored_block_at(std::size_t index, BlockHeader& out) const noexcept {
    if (!impl_ || !impl_->configured)
      return failure(StatusCode::invalid_argument, "composition is not configured");
    const std::vector<BlockHeader>& authored =
        impl_->repartitioned ? impl_->planned_blocks : impl_->blocks;
    if (index >= authored.size())
      return failure(StatusCode::invalid_argument, "invalid authored block index");
    out = authored[index];
    return success();
  }

  Status Composition::graph_stats(GraphStats& out) const noexcept {
    if (!impl_ || (!impl_->queued_executor && !impl_->one_slot_executor))
      return failure(StatusCode::invalid_argument, "composition is not prepared");
    impl_->origin = CompositionFailureOrigin::runtime;
    return impl_->finish(impl_->queued_executor ? impl_->queued_executor->graph_stats(out)
                                                : impl_->one_slot_executor->graph_stats(out));
  }

  Status Composition::plan_report(PlanReport& out) const noexcept {
    // A planning failure is reported even though preparation closed the executor.
    if (impl_ && impl_->planning_failure_valid) {
      out = impl_->planning_failure;
      return success();
    }
    if (!impl_ || (!impl_->queued_executor && !impl_->one_slot_executor))
      return failure(StatusCode::invalid_argument, "composition is not prepared");
    impl_->origin = CompositionFailureOrigin::runtime;
    return impl_->finish(impl_->queued_executor ? impl_->queued_executor->plan_report(out)
                                                : impl_->one_slot_executor->plan_report(out));
  }

  std::size_t Composition::plan_contribution_count() const noexcept {
    return !impl_                     ? 0
           : impl_->queued_executor   ? impl_->queued_executor->plan_contribution_count()
           : impl_->one_slot_executor ? impl_->one_slot_executor->plan_contribution_count()
                                      : 0;
  }

  Status Composition::plan_contribution(std::size_t index, PlanContribution& out) const noexcept {
    if (!impl_ || (!impl_->queued_executor && !impl_->one_slot_executor))
      return failure(StatusCode::invalid_argument, "composition is not prepared");
    impl_->origin = CompositionFailureOrigin::runtime;
    return impl_->finish(impl_->queued_executor
                             ? impl_->queued_executor->plan_contribution(index, out)
                             : impl_->one_slot_executor->plan_contribution(index, out));
  }

  Status Composition::block_at(std::size_t index, BlockHeader& out) const noexcept {
    if (impl_) impl_->origin = CompositionFailureOrigin::internal;
    if (!impl_ || !impl_->configured || index >= impl_->blocks.size())
      return failure(StatusCode::invalid_argument, "invalid configured block index");
    out = impl_->blocks[index];
    return impl_->finish(success());
  }

  std::size_t Composition::output_count() const noexcept {
    return impl_ && impl_->configured ? impl_->report_outputs.size() : 0;
  }

  Status Composition::output_at(std::size_t index,
                                ParamString& stage,
                                ParamString& port_name) const noexcept {
    if (impl_) impl_->origin = CompositionFailureOrigin::internal;
    if (!impl_ || !impl_->configured || index >= impl_->report_outputs.size())
      return failure(StatusCode::invalid_argument, "invalid requested output index");
    const Endpoint endpoint = impl_->report_outputs[index];
    const Node& node = *impl_->nodes[endpoint.node];
    const char* port = node.registration->info.outputs[endpoint.port].name;
    stage = param_string(node.name);
    port_name = {port, std::strlen(port)};
    return impl_->finish(success());
  }

  StepResult Composition::step(const BlockHeader& header) noexcept {
    if (impl_) impl_->origin = CompositionFailureOrigin::internal;
    if (!impl_ || !impl_->one_slot_executor || header.run_id != impl_->run_id)
      return {StepState::failed,
              Pressure::none,
              header.block_index,
              {StatusCode::invalid_argument, "composition is unprepared or run identity differs"}};
    impl_->origin = CompositionFailureOrigin::runtime;
    return impl_->finish(impl_->one_slot_executor->step(header));
  }

  StepResult Composition::poll() noexcept {
    if (impl_) impl_->origin = CompositionFailureOrigin::internal;
    if (!impl_ || !impl_->one_slot_executor) return StepResult{};
    impl_->origin = CompositionFailureOrigin::runtime;
    return impl_->finish(impl_->one_slot_executor->poll());
  }

  Status Composition::output(ParamString stage, ParamString port_name, OutputLease& out) noexcept {
    if (impl_) impl_->origin = CompositionFailureOrigin::internal;
    constexpr Status invalid_output{StatusCode::invalid_argument,
                                    "composition failed; see configuration error"};
    if (!impl_ || !impl_->one_slot_executor)
      return impl_ ? impl_->finish(invalid_output) : invalid_output;
    impl_->origin = CompositionFailureOrigin::runtime;
    std::size_t index = 0;
    std::size_t output = 0;
    if (!impl_->output_endpoint(stage, port_name, index, output))
      return impl_->finish(invalid_output);

    Status status = impl_->one_slot_executor->output(index, output, out);
    if (!is_ok(status)) status.message = invalid_output.message;
    return impl_ ? impl_->finish(status) : status;
  }

  bool Composition::published(ParamString stage, ParamString port_name) const noexcept {
    std::size_t index = 0;
    std::size_t output = 0;
    return (impl_ != nullptr) && impl_->one_slot_executor &&
           impl_->output_endpoint(stage, port_name, index, output) &&
           impl_->one_slot_executor->published(index, output);
  }

  Status Composition::stop() noexcept {
    if (impl_) impl_->origin = CompositionFailureOrigin::internal;
    if (!impl_ || (!impl_->one_slot_executor && !impl_->queued_executor))
      return failure(StatusCode::invalid_argument, "composition is not prepared");
    impl_->stopped = true;
    if (impl_->one_slot_executor) impl_->one_slot_executor->stop();
    if (impl_->queued_executor) impl_->queued_executor->stop();
    return impl_->finish(success());
  }

  Status Composition::drain() noexcept {
    if (!impl_) return success();
    if (impl_->queued_executor) {
      impl_->origin = CompositionFailureOrigin::runtime;
      return impl_->finish(impl_->queued_executor->drain());
    }
    if (!impl_->one_slot_executor) return impl_->finish(success());
    impl_->origin = CompositionFailureOrigin::runtime;
    return impl_->finish(impl_->one_slot_executor->drain());
  }

  StepResult Composition::session_push(const BlockHeader& header,
                                       std::span<const InputBinding> inputs) noexcept {
    const auto fail = [&](Status status) noexcept {
      return StepResult{StepState::failed, Pressure::none, header.block_index, status};
    };
    if (!impl_ || !impl_->queued_executor || impl_->closed)
      return fail(failure(StatusCode::invalid_argument, "Session is not prepared or is closed"));
    impl_->origin = CompositionFailureOrigin::runtime;
    if (impl_->stopped)
      return impl_->finish(
          fail({StatusCode::stopped, "the run was stopped; no further block is accepted"}));

    // With authored release offsets, each push must be the next authored block.
    Status status = validate(header, kPulseBlockId);
    if (is_ok(status) && header.run_id != impl_->run_id)
      status = failure(StatusCode::invalid_argument, "Session run identity differs");
    if (is_ok(status) && !impl_->release_offsets.empty()) {
      if (impl_->admitted >= impl_->blocks.size())
        status = failure(StatusCode::invalid_argument, "no authored release maps this block");
      else {
        const BlockHeader& expected = impl_->blocks[impl_->admitted];
        if (header.contract != expected.contract || header.run_id != expected.run_id ||
            header.scenario_id != expected.scenario_id ||
            header.receiver_id != expected.receiver_id || header.presence != expected.presence ||
            header.block_index != expected.block_index ||
            header.window_begin != expected.window_begin ||
            header.window_count != expected.window_count || header.tx_count != expected.tx_count ||
            header.epoch.gps_ns != expected.epoch.gps_ns ||
            header.scene_version != expected.scene_version ||
            header.provenance_hash != expected.provenance_hash)
          status = failure(StatusCode::invalid_argument, "block differs from its authored release");
      }
    }
    if (is_ok(status) && impl_->admitted == std::numeric_limits<std::size_t>::max())
      status = failure(StatusCode::work_limit, "Session admission ordinal is exhausted");
    if (is_ok(status)) status = impl_->start_pacing();
    if (!is_ok(status)) return impl_->finish(fail(status));

    // An early push gets back pressure; next_deadline tells when to retry.
    if (impl_->real_time) {
      std::chrono::steady_clock::time_point due;
      status = impl_->deadline_for(impl_->admitted, due);
      if (!is_ok(status)) return impl_->finish(fail(status));
      if (std::chrono::steady_clock::now() < due)
        return impl_->finish(
            StepResult{StepState::back_pressure,
                       Pressure::pacing,
                       header.block_index,
                       failure(StatusCode::work_limit, "authored release is not due")});
    }

    StepResult result = impl_->queued_executor->submit(header, inputs);
    if (result.state == StepState::accepted) {
      ++impl_->admitted;
      impl_->record_push(header.block_index);
    }
    return impl_->finish(result);
  }

  StepResult Composition::session_step() noexcept {
    if (!impl_ || !impl_->queued_executor || impl_->closed) return StepResult{};
    impl_->origin = CompositionFailureOrigin::runtime;
    const Status status = impl_->start_pacing();
    if (!is_ok(status))
      return impl_->finish(StepResult{StepState::failed, Pressure::none, -1, status});
    return impl_->finish(impl_->queued_executor->poll());
  }

  Status Composition::session_pull(CompletedBlock& output) noexcept {
    if (!impl_ || !impl_->queued_executor || impl_->closed)
      return failure(StatusCode::invalid_argument, "Session is not prepared or is closed");
    impl_->origin = CompositionFailureOrigin::runtime;
    return impl_->finish(impl_->queued_executor->take(output));
  }

  Status Composition::session_endpoint(ParamString stage,
                                       ParamString port_name,
                                       bool input,
                                       std::size_t& node_index,
                                       std::size_t& port_index) const noexcept {
    if (!impl_ || !impl_->configured || impl_->closed || (!stage.data && stage.size) ||
        (!port_name.data && port_name.size) || stage.size > 127 || port_name.size > 4096)
      return failure(StatusCode::invalid_argument, "invalid Session endpoint lookup");

    // The checks above guarantee that a null pointer comes with a zero size.
    const std::string_view stage_view(stage.data ? stage.data : "", stage.size);
    const std::string_view port_view(port_name.data ? port_name.data : "", port_name.size);
    for (std::size_t i = 0; i < impl_->nodes.size(); ++i) {
      if (impl_->nodes[i]->name != stage_view) continue;
      const StageInfo& info = impl_->nodes[i]->registration->info;
      const PortInfo* ports = input ? info.inputs : info.outputs;
      const auto count = static_cast<std::size_t>(input ? info.input_count : info.output_count);
      for (std::size_t j = 0; j < count; ++j) {
        if (port_view != ports[j].name) continue;
        if (!impl_->truth_enabled && ports[j].contract == kTruthRecordId) break;
        if (input && !impl_->nodes[i]->input_declared[j]) break;
        node_index = i;
        port_index = j;
        return success();
      }
      break;
    }
    return failure(StatusCode::invalid_argument, "Session endpoint was not found");
  }

  Status Composition::session_deadline(std::chrono::steady_clock::time_point& out) const noexcept {
    if (!impl_ || !impl_->queued_executor || impl_->closed)
      return failure(StatusCode::invalid_argument, "Session is not prepared or is closed");
    if (!impl_->real_time || !impl_->pacing_started)
      return failure(StatusCode::work_limit, "no monotonic release deadline exists");
    return impl_->deadline_for(impl_->admitted, out);
  }

  Status Composition::load_antenna_table(ParamString model, const AntennaTableGrid& grid) noexcept {
    if (!impl_) return failure(StatusCode::out_of_memory, "composition allocation failed");
    impl_->origin = CompositionFailureOrigin::internal;
    if (!impl_->configured || impl_->closed || (!model.data && model.size) || model.size > 127)
      return failure(StatusCode::invalid_argument,
                     "an antenna table needs a configured, open pipeline and a model name");
    impl_->origin = CompositionFailureOrigin::configuration;
    // A nonempty name without storage was refused above.
    const std::string_view name(model.data ? model.data : "", model.size);
    for (const auto& entry : impl_->models) {
      if (entry->name != name) continue;
      auto* table = dynamic_cast<IAntennaTable*>(entry->identity);
      if (!table)
        return impl_->named(
            entry->name,
            failure(StatusCode::invalid_argument, "the model takes no antenna table"));
      const Status status = table->load_table(grid);
      return is_ok(status) ? impl_->finish(status) : impl_->named(entry->name, status);
    }
    std::snprintf(impl_->rearm_message,
                  sizeof(impl_->rearm_message),
                  "no model '%.*s' takes an antenna table",
                  static_cast<int>(name.size()),
                  name.data());
    return {StatusCode::invalid_argument, impl_->rearm_message};
  }

  Status Composition::session_rearm(const DwellUpdate& update) noexcept {
    if (!impl_) return failure(StatusCode::out_of_memory, "composition allocation failed");
    impl_->origin = CompositionFailureOrigin::internal;
    if (!impl_->queued_executor || impl_->closed || !impl_->configured)
      return failure(StatusCode::invalid_argument, "re-arm needs a prepared, open Session");
    impl_->origin = CompositionFailureOrigin::runtime;
    return impl_->finish(impl_->rearm(update, false));
  }

  Status Composition::session_restage(const DwellUpdate& update) noexcept {
    if (!impl_) return failure(StatusCode::out_of_memory, "composition allocation failed");
    impl_->origin = CompositionFailureOrigin::internal;
    if (!impl_->queued_executor || impl_->closed || !impl_->configured)
      return failure(StatusCode::invalid_argument, "restage needs a prepared, open Session");
    impl_->origin = CompositionFailureOrigin::runtime;
    return impl_->finish(impl_->rearm(update, true));
  }

  Status Composition::session_close() noexcept {
    if (!impl_) return success();
    impl_->closed = true;
    impl_->configured = false;
    if (!impl_->queued_executor) {
      impl_->clear_consumer_streams();
      return impl_->preparation_failure;
    }
    impl_->origin = CompositionFailureOrigin::runtime;
    const Status status = impl_->queued_executor->drain();
    impl_->clear_consumer_streams();
    return impl_->finish(status);
  }

  Status Composition::session_consumer_streams(std::span<const Stream> streams) noexcept {
    if (!impl_) return failure(StatusCode::out_of_memory, "composition allocation failed");
    impl_->origin = CompositionFailureOrigin::internal;
    if (!impl_->queued_mode || !impl_->configured || impl_->closed ||
        impl_->consumer_prepare_started)
      return failure(StatusCode::invalid_argument, "Session consumer streams are not mutable");
    impl_->origin = CompositionFailureOrigin::runtime;
    if (streams.size() > 2 || streams.size() > 256 - impl_->execution.stream_capacity)
      return failure(StatusCode::work_limit, "Session consumer stream capacity exceeded");
    if (!streams.empty() && !streams.data())
      return failure(StatusCode::invalid_argument, "Session consumer stream storage is absent");

    // Validate into a replacement so a failure leaves the current list intact.
    std::array<Stream, 2> replacement{};
    for (std::size_t i = 0; i < streams.size(); ++i) {
      const Stream& stream = streams[i];
      if (!stream.valid() || !stream.owns_handle() ||
          stream.device_id() != impl_->execution.device || stream.device_id() != 0 ||
          !stream.handle() || stream.handle() == cudaStreamLegacy ||
          stream.handle() == cudaStreamPerThread)
        return failure(StatusCode::invalid_argument,
                       "Session requires owning explicit device-zero streams");
      for (std::size_t j = 0; j < i; ++j)
        if (replacement[j].handle() == stream.handle())
          return failure(StatusCode::invalid_argument, "Session consumer stream repeats");
      replacement[i] = stream;
    }

    impl_->consumer_streams.swap(replacement);
    impl_->consumer_stream_count = streams.size();
    const Stream* storage = streams.empty() ? nullptr : impl_->consumer_streams.data();
    impl_->execution.external_streams = storage;
    impl_->execution.external_stream_count = impl_->consumer_stream_count;
    impl_->overlap_options.resources.external_streams = storage;
    impl_->overlap_options.resources.external_stream_count = impl_->consumer_stream_count;
    // `replacement` now holds the old streams; leaving scope releases them,
    // which may run their CUDA cleanup. No caller span pointer is kept.
    return impl_->finish(success());
  }
}  // namespace curf
