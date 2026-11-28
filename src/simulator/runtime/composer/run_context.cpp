// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// RunContextOwner: reads a run-context document, YAML text or a tree of SI
// values, into an owned empty-cloud scene snapshot and ideal clock/phase
// stores, and hands the executor a ContractOwner token. The token tracks every
// CUDA stream that used the stores so drain() can wait for those stream tails
// before the storage is freed.
#include <array>
#include <atomic>
#include <curf/simulator/config/params.hpp>
#include <curf/simulator/runtime/run_context.hpp>
#include <mutex>
#include <string>

#include "internal.hpp"

namespace curf {
  namespace {
    ParamSchema integer_schema(std::int64_t minimum, std::int64_t maximum) noexcept {
      ParamSchema result{};
      result.type = ParamType::integer;
      result.has_minimum = result.has_maximum = true;
      result.minimum = {ParamKind::integer, {.integer = minimum}};
      result.maximum = {ParamKind::integer, {.integer = maximum}};
      return result;
    }

    // A required field.
    ParamField field(const char* name, const ParamSchema& schema) noexcept {
      return {param_string(name), &schema, true, false, {}};
    }

    template <std::size_t N>
    ParamSchema object_schema(const std::array<ParamField, N>& fields) noexcept {
      ParamSchema result{};
      result.type = ParamType::object;
      result.fields = fields.data();
      result.field_count = N;
      return result;
    }

    ParamSchema list_schema(const ParamSchema& element,
                            std::size_t minimum,
                            std::size_t maximum) noexcept {
      ParamSchema result{};
      result.type = ParamType::list;
      result.element = &element;
      result.min_items = minimum;
      result.has_max_items = true;
      result.max_items = maximum;
      return result;
    }

    // The run-context schema. Members point at each other, so the object is
    // built once in place and never copied.
    struct Schemas {
      ParamSchema gps = integer_schema(INT64_MIN, INT64_MAX);
      ParamSchema identity = integer_schema(0, INT64_MAX);
      ParamSchema id = integer_schema(0, UINT32_MAX);
      ParamSchema zero = integer_schema(0, 0), one = integer_schema(1, 1);
      ParamSchema real{}, meters{}, text{}, vector{};
      std::array<ParamField, 1> version_fields;
      ParamSchema version;
      std::array<ParamField, 3> frame_fields;
      ParamSchema frame;
      std::array<ParamField, 2> clock_fields;
      ParamSchema clock, clocks;
      std::array<ParamField, 4> phase_fields;
      ParamSchema phase, phases;
      std::array<ParamField, 8> root_fields;
      ParamSchema root;

      Schemas() noexcept {
        real.type = meters.type = ParamType::real;
        meters.dimension = ParamDimension::length;
        text.type = ParamType::string;
        vector = list_schema(meters, 3, 3);
        version_fields = {field("schema", one)};
        version = object_schema(version_fields);
        frame_fields = {field("crs", text),
                        field("reference_anchor", vector),
                        field("recenter_origin", vector)};
        frame = object_schema(frame_fields);
        clock_fields = {field("id", id), field("origin_gps_ns", gps)};
        clock = object_schema(clock_fields);
        clocks = list_schema(clock, 1, 8);
        phase_fields = {field("id", id),
                        field("clock_id", id),
                        field("origin_gps_ns", gps),
                        field("phase_cycles", real)};
        phase = object_schema(phase_fields);
        phases = list_schema(phase, 1, 8);
        root_fields = {field("curf_run_context", version),
                       field("run_id", identity),
                       field("device", zero),
                       field("scenario_id", identity),
                       field("scene_version", identity),
                       field("frame", frame),
                       field("clocks", clocks),
                       field("phases", phases)};
        root = object_schema(root_fields);
      }
    };

    const Schemas& schemas() noexcept {
      static const Schemas value;
      return value;
    }

    TensorView empty_host_tensor(DType dtype, std::initializer_list<std::int64_t> shape) noexcept {
      TensorView result{};
      result.dtype = dtype;
      result.device = Device::host;
      result.device_id = -1;
      result.rank = static_cast<std::uint8_t>(shape.size());
      std::copy(shape.begin(), shape.end(), result.shape);
      return result;
    }
  }  // namespace

  // Reference-counted storage behind RunContextOwner and its ContractOwner
  // tokens. The static members are the ContractOwner callbacks.
  struct RunContextOwner::State {
    std::atomic<std::size_t> references{1};
    std::mutex mutex;
    std::uint64_t run_id = 0;
    SceneSnapshot scene{};
    std::array<ClockReference, 8> clocks{};
    std::array<PhaseReference, 8> phases{};
    PhaseReferenceStore store{};
    std::array<cudaStream_t, 256> streams{};
    std::size_t used = 0;
    bool closed = false;
    bool close_finished = false;
    Status fault = success();

    static Status retain(void* pointer) noexcept {
      State& state = *static_cast<State*>(pointer);
      std::lock_guard lock(state.mutex);
      if (state.closed || state.references.load(std::memory_order_relaxed) == 0)
        return failure(StatusCode::work_limit, "run context is closed");
      state.references.fetch_add(1, std::memory_order_relaxed);
      return success();
    }

    // Stop new uses and synchronize every registered stream once. Later calls
    // return the stored result without CUDA calls.
    Status close() noexcept {
      std::lock_guard lock(mutex);
      if (close_finished) return fault;
      closed = true;
      if (!used) {
        close_finished = true;
        return fault;
      }

      int previous = 0;
      Status status = cuda_status(cudaGetDevice(&previous));
      if (is_ok(status) && previous != 0) status = cuda_status(cudaSetDevice(0));
      if (is_ok(status))
        for (std::size_t i = 0; i < used; ++i) {
          const Status tail = cuda_status(cudaStreamSynchronize(streams[i]));
          if (is_ok(status) && !is_ok(tail)) status = tail;
        }
      if (previous != 0) {
        const Status restore = cuda_status(cudaSetDevice(previous));
        if (is_ok(status) && !is_ok(restore)) status = restore;
      }

      if (is_ok(fault) && !is_ok(status)) fault = status;
      close_finished = true;
      return fault;
    }

    static void release(void* pointer) noexcept {
      State& state = *static_cast<State*>(pointer);
      if (state.references.fetch_sub(1, std::memory_order_acq_rel) != 1) return;
      if (is_ok(state.close())) {
        delete &state;
        return;
      }
      // A stream tail is unproven, so GPU work may still read the stores:
      // keep one reference forever instead of freeing them.
      state.references.store(1, std::memory_order_release);
    }

    static Status ready(void* pointer, cudaStream_t /*stream*/) noexcept {
      State& state = *static_cast<State*>(pointer);
      std::lock_guard lock(state.mutex);
      return state.closed ? failure(StatusCode::work_limit, "run context is closed") : state.fault;
    }

    // Register a stream that reads the stores, so close() can wait for it.
    static Status use(void* pointer, cudaStream_t stream) noexcept {
      State& state = *static_cast<State*>(pointer);
      std::lock_guard lock(state.mutex);
      // Work may already be queued before registration. A rejected stream has
      // no provable tail, so the first failure stays sticky and the stores
      // are never freed.
      const auto reject_use = [&](Status status) noexcept {
        if (is_ok(state.fault)) state.fault = status;
        return state.fault;
      };
      if (state.closed) return reject_use(failure(StatusCode::work_limit, "run context is closed"));
      if (!is_ok(state.fault)) return state.fault;

      for (std::size_t i = 0; i < state.used; ++i)
        if (state.streams[i] == stream) return success();
      if (state.used == state.streams.size())
        return reject_use(failure(StatusCode::work_limit, "run context stream capacity exceeded"));

      // A stream under capture is not asked for its device: some drivers refuse
      // cudaStreamGetDevice there and invalidate the capture.
      cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
      Status status = cuda_status(cudaStreamIsCapturing(stream, &capture));
      if (is_ok(status) && capture == cudaStreamCaptureStatusInvalidated)
        status = cuda_status(cudaErrorStreamCaptureInvalidated);
      if (!is_ok(status)) return reject_use(status);
      if (capture != cudaStreamCaptureStatusActive) {
        int device = -1;
        status = cuda_status(cudaStreamGetDevice(stream, &device));
        if (!is_ok(status)) return reject_use(status);
        if (device != 0)
          return reject_use(
              failure(StatusCode::invalid_argument, "run context stream device differs"));
      }
      state.streams[state.used++] = stream;
      return success();
    }
  };

  const ParamSchema& RunContextOwner::schema() noexcept { return schemas().root; }

  RunContextOwner::~RunContextOwner() {
    if (state_) State::release(state_);
  }

  RunContextOwner::RunContextOwner(RunContextOwner&& other) noexcept
      : state_(std::exchange(other.state_, nullptr)) {}

  RunContextOwner& RunContextOwner::operator=(RunContextOwner&& other) noexcept {
    if (this != &other) {
      if (state_) State::release(state_);
      state_ = std::exchange(other.state_, nullptr);
    }
    return *this;
  }

  // Build the owned stores from a document that schema() has validated and
  // normalized, then check the semantic bounds. `output` changes only on success.
  void RunContextOwner::build(const Params& root, RunContextOwner& output) {
    using namespace composer_detail;
    // The schema has already checked every type and range below.
    auto state = std::make_unique<State>();
    state->run_id = static_cast<std::uint64_t>(integer(required(root, "run_id", "$"), "$.run_id"));
    state->scene.contract = kSceneSnapshotId;
    state->scene.scenario_id =
        static_cast<std::uint64_t>(integer(required(root, "scenario_id", "$"), "$.scenario_id"));
    state->scene.version = static_cast<std::uint64_t>(
        integer(required(root, "scene_version", "$"), "$.scene_version"));

    const Params& frame = required(root, "frame", "$");
    const ParamString& crs = required(frame, "crs", "$.frame").value.string;
    if (crs.size > 63 || (crs.size && std::memchr(crs.data, 0, crs.size)))
      reject("$.frame.crs", "CRS must have at most 63 bytes without a null");
    if (crs.size) std::memcpy(state->scene.frame.crs, crs.data, crs.size);
    for (const auto& [name, target] :
         {std::pair{"reference_anchor", state->scene.frame.reference_anchor},
          std::pair{"recenter_origin", state->scene.frame.recenter_origin}}) {
      const ParamList values = required(frame, name, "$.frame").value.list;
      for (std::size_t i = 0; i < 3; ++i) target[i] = values.data[i].value.real;
    }

    const ParamList clocks = required(root, "clocks", "$").value.list;
    const ParamList phases = required(root, "phases", "$").value.list;
    for (std::size_t i = 0; i < clocks.size; ++i) {
      const Params& row = clocks.data[i];
      state->clocks[i] = {
          static_cast<std::uint32_t>(integer(required(row, "id", "$.clocks"), "$.clocks.id")),
          0,
          {integer(required(row, "origin_gps_ns", "$.clocks"),
                   "$.clocks.origin_gps_ns",
                   INT64_MIN,
                   INT64_MAX)}};
    }
    for (std::size_t i = 0; i < phases.size; ++i) {
      const Params& row = phases.data[i];
      state->phases[i] = {
          static_cast<std::uint32_t>(integer(required(row, "id", "$.phases"), "$.phases.id")),
          static_cast<std::uint32_t>(
              integer(required(row, "clock_id", "$.phases"), "$.phases.clock_id")),
          {integer(required(row, "origin_gps_ns", "$.phases"),
                   "$.phases.origin_gps_ns",
                   INT64_MIN,
                   INT64_MAX)},
          required(row, "phase_cycles", "$.phases").value.real};
    }
    state->store = {state->clocks.data(),
                    static_cast<std::int32_t>(clocks.size),
                    state->phases.data(),
                    static_cast<std::int32_t>(phases.size)};
    checked(validate(state->store), "$.phases");

    // The scene carries the frame only: no instances and no scatterers.
    InstanceTable& instances = state->scene.instances;
    instances.instance_id = empty_host_tensor(DType::i64, {0});
    instances.class_id = empty_host_tensor(DType::u16, {0});
    instances.kinematics_entity = empty_host_tensor(DType::u64, {0});
    instances.pose = empty_host_tensor(DType::f64, {0, 4, 4});
    state->scene.clouds = descriptor_view(static_cast<ScattererCloud*>(nullptr), 0, Device::host);
    checked(validate(state->scene), "$.frame");

    RunContextOwner candidate;
    candidate.state_ = state.release();
    output = std::move(candidate);
  }

  Status RunContextOwner::from_yaml(ParamString input,
                                    RunContextOwner& output,
                                    config::Error& error,
                                    const config::Limits& limits) noexcept {
    using namespace composer_detail;
    return guarded(error, [&] {
      // A run context is small; tighten the caller's input limit. The string
      // limit stays the caller's, so a long frame.crs is refused below at its
      // own key instead of by the YAML reader at the document root.
      config::Limits bounded = limits;
      bounded.max_input_bytes = std::min(bounded.max_input_bytes, std::size_t{128} * 1024);
      config::Document* parsed = nullptr;
      checked(config::parse_yaml(schema(), input, parsed, error, bounded), "$", &error);
      const DocumentPtr document(parsed);
      build(config::params(*document), output);
    });
  }

  Status RunContextOwner::from_params(const Params& input,
                                      RunContextOwner& output,
                                      config::Error& error,
                                      const config::Limits& limits) noexcept {
    using namespace composer_detail;
    return guarded(error, [&] {
      config::Document* normalized = nullptr;
      checked(config::normalize_params(schema(), input, normalized, error, limits), "$", &error);
      const DocumentPtr document(normalized);
      build(config::params(*document), output);
    });
  }

  Status RunContextOwner::context(RunContext& output) const noexcept {
    if (!state_) return failure(StatusCode::invalid_argument, "run context is empty");
    output = {state_->run_id, 0, nullptr, &state_->scene, &state_->store};
    return success();
  }

  Status RunContextOwner::check_composition(const Composition& composition,
                                            config::Error& error) const noexcept {
    using namespace composer_detail;
    return guarded(error, [&] {
      if (!state_ || !composition.block_count())
        reject("$", "run context or configured pipeline is empty");
      for (std::size_t i = 0; i < composition.block_count(); ++i) {
        BlockHeader header{};
        checked(composition.block_at(i, header), "$.execution.blocks");
        const std::string block = "execution.blocks[" + std::to_string(i) + "]";
        if (header.run_id != state_->run_id)
          reject("$.run_id",
                 "run context run_id " + std::to_string(state_->run_id) +
                     " differs from the pipeline's execution.run_id " +
                     std::to_string(header.run_id));
        if (header.scenario_id != state_->scene.scenario_id)
          reject("$.scenario_id",
                 "run context scenario_id " + std::to_string(state_->scene.scenario_id) +
                     " differs from scenario_id " + std::to_string(header.scenario_id) + " of " +
                     block);
        if (header.scene_version != state_->scene.version)
          reject("$.scene_version",
                 "run context scene_version " + std::to_string(state_->scene.version) +
                     " differs from scene_version " + std::to_string(header.scene_version) +
                     " of " + block);
      }
    });
  }

  ContractOwner RunContextOwner::owner() const noexcept {
    return state_ ? ContractOwner{state_, State::retain, State::release, State::ready, State::use}
                  : ContractOwner{};
  }

  Status RunContextOwner::drain() noexcept {
    return state_ ? state_->close() : failure(StatusCode::invalid_argument, "run context is empty");
  }
}  // namespace curf
