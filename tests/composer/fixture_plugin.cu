// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <curf/contracts/validation.hpp>
#include <curf/simulator/runtime/composer.hpp>
#include <limits>
#include <new>
#include <string>

#include "curf_plugin_build.hpp"

namespace {
  using namespace curf;
  constexpr Params kFalseValue{ParamKind::boolean, {.boolean = false}};
  constexpr Params kGainValue{ParamKind::integer, {.integer = 7}};
  constexpr Params kMultiplierValue{ParamKind::integer, {.integer = 3}};
  constexpr Params kDelayValue{ParamKind::real, {.real = 0.000001}};
  constexpr Params kEmptyValue{ParamKind::string, {.string = {"", 0}}};
  constexpr ParamSchema kBooleanSchema{.type = ParamType::boolean};
  constexpr ParamSchema kIntegerSchema{.type = ParamType::integer,
                                       .description = {"Exact arithmetic factor", 23},
                                       .has_minimum = true,
                                       .has_maximum = true,
                                       .minimum = {ParamKind::integer, {.integer = 1}},
                                       .maximum = {ParamKind::integer, {.integer = 64}}};
  constexpr ParamSchema kDelaySchema{.type = ParamType::real,
                                     .dimension = ParamDimension::time,
                                     .description = {"Test delay in SI seconds", 24},
                                     .has_minimum = true,
                                     .has_maximum = true,
                                     .minimum = {ParamKind::real, {.real = 0}},
                                     .maximum = {ParamKind::real, {.real = 1}}};
  constexpr ParamSchema kStringSchema{.type = ParamType::string};
  constexpr ParamField kFields[] = {
      {{"gain", 4}, &kIntegerSchema, false, true, kGainValue},
      {{"multiplier", 10}, &kIntegerSchema, false, true, kMultiplierValue},
      {{"delay", 5}, &kDelaySchema, false, true, kDelayValue},
      {{"log", 3}, &kStringSchema, false, true, kEmptyValue},
      {{"factory_fail", 12}, &kBooleanSchema, false, true, kFalseValue},
      {{"factory_invalid_argument", 24}, &kBooleanSchema, false, true, kFalseValue},
      {{"factory_not_supported", 21}, &kBooleanSchema, false, true, kFalseValue},
      {{"prepare_fail", 12}, &kBooleanSchema, false, true, kFalseValue},
      {{"execute_fail", 12}, &kBooleanSchema, false, true, kFalseValue},
      {{"owner_fail", 10}, &kBooleanSchema, false, true, kFalseValue}};
  constexpr ParamSchema kSchema{.type = ParamType::object,
                                .description = {"Composer fixture parameters", 27},
                                .fields = kFields,
                                .field_count = std::size(kFields)};
  const Params& param(const Params& params, const char* name) noexcept {
    for (std::size_t i = 0; i < params.value.object.size; ++i) {
      const auto& field = params.value.object.data[i];
      if (field.name.size == std::strlen(name) &&
          std::memcmp(field.name.data, name, field.name.size) == 0)
        return field.value;
    }
    std::abort();
  }
  std::string string(const Params& params, const char* name) {
    const auto& value = param(params, name).value.string;
    return {value.data, value.size};
  }
  void log(const std::string& file, const char* type, const char* operation) noexcept {
    if (file.empty()) return;
    if (auto* stream = std::fopen(file.c_str(), "a")) {
      std::fprintf(stream, "%s %s\n", type, operation);
      std::fclose(stream);
    }
  }
  __global__ void produce(c64* out, float value) {
    const auto start = clock64();
    while (clock64() - start < 1000000ULL) {
    }
    if (threadIdx.x < 4) out[threadIdx.x] = c64(value, -value);
  }
  __global__ void consume(const c64* in, c64* out, float factor) {
    if (threadIdx.x < 4) out[threadIdx.x] = in[threadIdx.x] * factor;
  }
  class Model : public IModel {
    ModelInfo metadata_;

   protected:
    const char* tag_;

   public:
    const Params* params;
    std::string file;
    bool prepared = false;
    Model(const Params& value, ModelInfo metadata, const char* tag = "model")
        : metadata_(metadata), tag_(tag), params(&value), file(string(value, "log")) {
      log(file, tag_, "create");
    }
    ~Model() override {
      // Read borrowed normalized configuration at destruction.
      log(file,
          tag_,
          param(*params, "delay").kind == ParamKind::real ? "document_live" : "document_bad");
      log(file, tag_, "destroy");
    }
    ModelInfo info() const noexcept override { return metadata_; }
    Status prepare(const RunContext&) noexcept override {
      log(file, tag_, "prepare");
      if (prepared) return failure(StatusCode::internal, "model prepared twice");
      prepared = true;
      return success();
    }
    float gain() const noexcept { return static_cast<float>(param(*params, "gain").value.integer); }
  };

  // A model with its own slots: a required `inner` and an optional `extra`.
  // bind logs the inner model's gain; prepare requires the bound inner model
  // to be prepared already.
  constexpr ModelSlotInfo kBinderSlots[] = {{"inner", "IModel", 1, 1, 2},
                                            {"extra", "IModel", 1, 1, 2, true}};
  class Binder final : public Model, public IModelBinder {
    const Model* inner_ = nullptr;

   public:
    Binder(const Params& value, ModelInfo metadata) : Model(value, metadata, "binder") {}
    Status bind(const ModelBindings& bindings) noexcept override {
      inner_ = dynamic_cast<const Model*>(bindings.at(0));
      if (!inner_ || prepared) return failure(StatusCode::invalid_argument, "binder inner differs");
      const std::string line = "bind " + std::to_string(static_cast<int>(inner_->gain())) +
                               (bindings.at(1) ? " extra" : "");
      log(file, tag_, line.c_str());
      return success();
    }
    Status prepare(const RunContext& run) noexcept override {
      if (!inner_ || !inner_->prepared)
        return failure(StatusCode::internal, "binder prepared before its inner model");
      return Model::prepare(run);
    }
  };
  struct PayloadOwner {
    std::atomic<unsigned> refs{1};
    std::string file;
    bool fail = false;
    ContractOwner handle() noexcept {
      return {this,
              [](void* p) noexcept {
                auto& owner = *static_cast<PayloadOwner*>(p);
                if (owner.fail) {
                  log(owner.file, "payload", "retain_fail");
                  return failure(StatusCode::out_of_memory, "fixture payload retain failure");
                }
                ++owner.refs;
                log(owner.file, "payload", "retain");
                return success();
              },
              [](void* p) noexcept {
                auto* owner = static_cast<PayloadOwner*>(p);
                log(owner->file, "payload", "release");
                if (--owner->refs == 0) {
                  log(owner->file, "payload", "destroy");
                  delete owner;
                }
              },
              [](void*, cudaStream_t) noexcept { return success(); },
              [](void*, cudaStream_t) noexcept { return success(); }};
    }
  };
  constexpr PortInfo kSignalPorts[] = {{"signal", kSignalBlockId, false, {}}};
  constexpr PortInfo kConsumerPorts[] = {{"signal", kSignalBlockId, false, {}},
                                         {"optional", kSignalBlockId, true, {}}};
  constexpr ModelSlotInfo kModelSlots[] = {{"primary", "IModel", 1, 1, 2},
                                           {"secondary", "IModel", 1, 1, 2}};
  // Producer slots whose secondary binding may be left out of the configuration.
  constexpr ModelSlotInfo kOptionalSlots[] = {{"primary", "IModel", 1, 1, 2},
                                              {"secondary", "IModel", 1, 1, 2, true}};
  // Producer slots with an ordered, possibly empty list of models.
  constexpr ModelSlotInfo kRepeatedSlots[] = {{"primary", "IModel", 1, 1, 2},
                                              {"effects", "IModel", 1, 1, 2, false, true}};
  enum class Kind { producer, consumer, host, optional_producer, repeated_producer };
  const char* type(Kind kind) {
    return kind == Kind::producer            ? "fixture.producer"
           : kind == Kind::consumer          ? "fixture.consumer"
           : kind == Kind::optional_producer ? "fixture.optional_producer"
           : kind == Kind::repeated_producer ? "fixture.repeated_producer"
                                             : "fixture.host";
  }
  StageInfo info(Kind kind) {
    return {type(kind),
            kind == Kind::producer   ? nullptr
            : kind == Kind::consumer ? kConsumerPorts
                                     : kSignalPorts,
            kind == Kind::producer   ? 0
            : kind == Kind::consumer ? 2
                                     : 1,
            kind == Kind::host ? nullptr : kSignalPorts,
            kind == Kind::host ? 0 : 1,
            kind == Kind::host ? nullptr : kModelSlots,
            kind == Kind::host ? 0 : 2,
            kind == Kind::host ? kHostStage : 0,
            {}};
  }
  class Stage final : public IStage {
    Kind kind_;
    StageInfo metadata_;
    const Params* params_;
    std::string file_;
    Model* model_ = nullptr;
    PayloadOwner* owner_ = nullptr;
    c64* setup_ = nullptr;
    std::uint64_t run_ = 0;

   public:
    Stage(Kind kind, StageInfo metadata, const Params& params)
        : kind_(kind), metadata_(metadata), params_(&params), file_(string(params, "log")) {
      if (kind == Kind::producer || kind == Kind::optional_producer ||
          kind == Kind::repeated_producer) {
        auto owner = std::make_unique<PayloadOwner>();
        owner->file = file_;
        owner_ = owner.release();
      }
      log(file_, type(kind_), "create");
    }
    ~Stage() override {
      if (setup_) {
        c64 value{};
        const auto status = cudaMemcpy(&value, setup_, sizeof(value), cudaMemcpyDeviceToHost);
        log(file_,
            type(kind_),
            status == cudaSuccess && value == c64(17, -17) ? "setup_safe" : "setup_bad");
        cudaFree(setup_);
      }
      log(file_,
          type(kind_),
          param(*params_, "delay").kind == ParamKind::real ? "document_live" : "document_bad");
      if (owner_) owner_->handle().release(owner_);
      log(file_, type(kind_), "destroy");
    }
    StageInfo info() const noexcept override { return metadata_; }
    Status configure(const Params& params, const ModelBindings& bindings) noexcept override {
      if (&params != params_)
        return failure(StatusCode::internal, "normalized params identity changed");
      log(file_, type(kind_), "configure");
      if (kind_ == Kind::optional_producer) {
        // The optional slot must arrive as null when unbound, and as the
        // named model when bound.
        if (!bindings.at(0) || (bindings.at(1) && bindings.at(1) != bindings.at(0)))
          return failure(StatusCode::invalid_argument, "optional model slot identity differs");
        log(file_, type(kind_), bindings.at(1) ? "secondary_bound" : "secondary_null");
        model_ = dynamic_cast<Model*>(bindings.at(0));
        if (!model_) return failure(StatusCode::invalid_argument, "fixture model type differs");
      } else if (kind_ == Kind::repeated_producer) {
        // Log the listed models' gains in list order.
        std::string order = "effects";
        for (std::size_t i = 0; i < bindings.size(1); ++i) {
          const auto* effect = dynamic_cast<Model*>(bindings.at(1, i));
          if (!effect) return failure(StatusCode::invalid_argument, "listed model is absent");
          order += " " + std::to_string(static_cast<int>(effect->gain()));
        }
        log(file_, type(kind_), order.c_str());
        model_ = dynamic_cast<Model*>(bindings.at(0));
        if (!model_) return failure(StatusCode::invalid_argument, "fixture model type differs");
      } else if (kind_ != Kind::host) {
        if (!bindings.at(0) || bindings.at(0) != bindings.at(1))
          return failure(StatusCode::invalid_argument, "named model identity changed");
        model_ = dynamic_cast<Model*>(bindings.at(0));
        if (!model_) return failure(StatusCode::invalid_argument, "fixture model type differs");
      }
      if (owner_) owner_->fail = param(params, "owner_fail").value.boolean;
      return success();
    }
    Status prepare(const RunContext& run) noexcept override {
      log(file_, type(kind_), "prepare");
      run_ = run.run_id;
      if (param(*params_, "prepare_fail").value.boolean) {
        auto status = cuda_status(cudaMalloc(&setup_, 4 * sizeof(c64)));
        if (!is_ok(status)) return status;
        produce<<<1, 4>>>(setup_, 17);
        status = cuda_status(cudaGetLastError());
        return is_ok(status)
                   ? failure(StatusCode::io_error, "fixture prepare failure after enqueue")
                   : status;
      }
      return success();
    }
    Status execute(BlockContext& context,
                   const Inputs& inputs,
                   Outputs& outputs) noexcept override {
      log(file_, type(kind_), "execute");
      if (!context.header || context.header->run_id != run_ || context.header->block_index < 0)
        return failure(StatusCode::internal, "real block/run identity is absent");
      if (kind_ == Kind::host) {
        const auto* message = inputs.at(0);
        if (!message) return failure(StatusCode::invalid_argument, "host input is missing");
        const auto& block = *static_cast<const SignalBlock*>(message->data);
        if (block.data.device != Device::host_pinned ||
            block.header.block_index != static_cast<std::uint64_t>(context.header->block_index))
          return failure(StatusCode::internal, "host data ownership or block identity differs");
        const auto expected = static_cast<float>((7 + context.header->block_index) * 3);
        for (int i = 0; i < 4; ++i)
          if (static_cast<const c64*>(block.data.data)[i] != c64(expected, -expected))
            return failure(StatusCode::internal, "exact host output differs");
        log(file_, type(kind_), "exact");
        return success();
      }
      TensorView target{};
      auto status = context.output_tensor(0, 0, target);
      if (!is_ok(status)) return status;
      if (kind_ == Kind::producer || kind_ == Kind::optional_producer ||
          kind_ == Kind::repeated_producer)
        produce<<<1, 4, 0, context.stream()>>>(
            static_cast<c64*>(target.data),
            model_->gain() + static_cast<float>(context.header->block_index));
      else {
        if (!inputs.at(0) || inputs.at(1))
          return failure(StatusCode::invalid_argument, "required/optional input rule failed");
        const auto& source = *static_cast<const SignalBlock*>(inputs.at(0)->data);
        consume<<<1, 4, 0, context.stream()>>>(
            static_cast<const c64*>(source.data.data),
            static_cast<c64*>(target.data),
            static_cast<float>(param(*params_, "multiplier").value.integer));
      }
      status = cuda_status(cudaGetLastError());
      if (!is_ok(status)) return status;
      if (param(*params_, "execute_fail").value.boolean)
        return failure(StatusCode::io_error, "fixture execute failure after enqueue");
      SignalBlock block{};
      block.header.contract = kSignalBlockId;
      block.header.block_index = static_cast<std::uint64_t>(context.header->block_index);
      block.header.dtype = DType::c64;
      block.header.domain = Domain::fast_time;
      block.header.unit = SampleUnit::sqrt_w;
      block.header.n_ch = 1;
      block.header.n_win = 1;
      block.header.n_samp = 4;
      block.header.axis_step = 1;
      block.header.phase_sgn = -1;
      block.header.nesz_m2 = std::numeric_limits<double>::quiet_NaN();
      block.data = target;
      return outputs.publish(0,
                             kSignalBlockId,
                             &block,
                             sizeof(block),
                             owner_ ? owner_->handle() : ContractOwner{});
    }
    Status finish(const RunContext&) noexcept override {
      log(file_, type(kind_), "finish");
      return success();
    }
  };
  struct MetadataOwner {
    unsigned refs = 0;
    RegistryOwner handle() noexcept {
      return {this,
              [](void* p) noexcept {
                auto& state = *static_cast<MetadataOwner*>(p);
                if (std::getenv("CURF_COMPOSER_RETAIN_FAIL") && state.refs > 0)
                  return failure(StatusCode::out_of_memory, "fixture registry retain failure");
                ++state.refs;
                return success();
              },
              [](void* p) noexcept { --static_cast<MetadataOwner*>(p)->refs; }};
    }
  };
  MetadataOwner metadata_owner;
  Status factory_failure(const Params& params, const char* type) {
    if (param(params, "factory_invalid_argument").value.boolean) {
      log(string(params, "log"), type, "factory_invalid_argument");
      return failure(StatusCode::invalid_argument, "fixture factory invalid argument");
    }
    if (param(params, "factory_not_supported").value.boolean) {
      log(string(params, "log"), type, "factory_not_supported");
      return failure(StatusCode::not_supported, "fixture factory unsupported request");
    }
    if (param(params, "factory_fail").value.boolean)
      return failure(StatusCode::io_error, "fixture factory failure");
    return success();
  }
  Status create_model(void* state, const Params& params, IModel*& out) noexcept {
    try {
      const auto failed = factory_failure(params, "model");
      if (!is_ok(failed)) return failed;
      const ModelInfo& metadata = *static_cast<ModelInfo*>(state);
      if (std::strcmp(metadata.type_name, "fixture.binder") == 0)
        out = new Binder(params, metadata);
      else
        out = new Model(params, metadata);
      return success();
    } catch (...) {
      return failure(StatusCode::out_of_memory, "fixture model allocation");
    }
  }
  struct StageType {
    Kind kind;
    StageInfo metadata;
  };
  Status create_stage(void* state, const Params& params, IStage*& out) noexcept {
    try {
      const auto& type = *static_cast<StageType*>(state);
      const auto failed = factory_failure(params, type.metadata.type_name);
      if (!is_ok(failed)) return failed;
      out = new Stage(type.kind, type.metadata, params);
      return success();
    } catch (...) {
      return failure(StatusCode::out_of_memory, "fixture stage allocation");
    }
  }
  ModelInfo model_types[] = {{"fixture.model", "IModel", 1, 2, 2},
                             {"fixture.wrong_interface", "OtherInterface", 1, 2, 2},
                             {"fixture.low_minor", "IModel", 1, 0, 2},
                             {"fixture.wrong_major", "IModel", 2, 2, 2},
                             {"fixture.no_capability", "IModel", 1, 2, 0},
                             {"fixture.binder", "IModel", 1, 2, 2}};
  constexpr PortInfo kMinorPort[] = {{"signal",
                                      {kSignalBlockId.id,
                                       kSignalBlockId.major,
                                       static_cast<std::uint16_t>(kSignalBlockId.minor + 1)},
                                      false,
                                      {}}};
  constexpr PortInfo kOtherPort[] = {{"signal", kCarrierBatchId, false, {}}};
  StageType stage_types[] = {
      {Kind::producer, info(Kind::producer)},
      {Kind::consumer, info(Kind::consumer)},
      {Kind::host, info(Kind::host)},
      {Kind::consumer,
       {"fixture.contract_minor", kMinorPort, 1, kSignalPorts, 1, kModelSlots, 2, 0, {}}},
      {Kind::consumer,
       {"fixture.contract_identity", kOtherPort, 1, kSignalPorts, 1, kModelSlots, 2, 0, {}}},
      {Kind::optional_producer,
       {"fixture.optional_producer", nullptr, 0, kSignalPorts, 1, kOptionalSlots, 2, 0, {}}},
      {Kind::repeated_producer,
       {"fixture.repeated_producer", nullptr, 0, kSignalPorts, 1, kRepeatedSlots, 2, 0, {}}}};
}  // namespace
extern "C" CURF_PLUGIN_ENTRY const struct curf_plugin_manifest* curf_plugin_manifest() {
  static const struct curf_plugin_manifest manifest {
    sizeof(struct curf_plugin_manifest), CURF_PLUGIN_ABI_MAJOR, CURF_PLUGIN_ABI_MINOR,
        0, CUDART_VERSION, CURF_PLUGIN_LIBSTDCXX_ABI, CURF_PLUGIN_MATX_INDEX_BITS,
        0, CURF_PLUGIN_NAME, CURF_PLUGIN_VERSION, CURF_PLUGIN_SDK_VERSION,
        CURF_PLUGIN_SDK_CONFIG_ID, CURF_PLUGIN_SDK_REVISION, CURF_PLUGIN_CONFIG_ID,
        CURF_PLUGIN_CUDA_VERSION, CURF_PLUGIN_MATX_VERSION, CURF_PLUGIN_CCCL_VERSION,
        CURF_PLUGIN_COMPILER_ID, CURF_PLUGIN_COMPILER_VERSION, CURF_PLUGIN_CUDA_ARCHITECTURES
  };
  return &manifest;
}
extern "C" CURF_PLUGIN_ENTRY int curf_plugin_register(curf_registry* registry,
                                                      const struct curf_host_info*) {
  for (auto& metadata : model_types) {
    ModelRegistration model{metadata,
                            &kSchema,
                            {&metadata, create_model, [](void*, IModel* p) noexcept { delete p; }},
                            metadata_owner.handle()};
    if (std::strcmp(metadata.type_name, "fixture.binder") == 0) {
      model.models = kBinderSlots;
      model.model_count = 2;
    }
    if (!is_ok(registry->add_model(model))) return 1;
  }
  for (auto& type : stage_types) {
    const StageRegistration stage{
        type.metadata,
        &kSchema,
        {&type, create_stage, [](void*, IStage* p) noexcept { delete p; }},
        {}};
    if (!is_ok(registry->add_stage(stage))) return 1;
  }
  return 0;
}
