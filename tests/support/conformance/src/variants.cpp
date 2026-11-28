// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Runs one case variant through a harness and validates variant records.
 *
 * run_variant creates the subject, optionally delays inputs or captures the
 * call in a CUDA graph, and grades status, outputs, ownership and resources.
 * The validators check fixture records before any run, and the pair helpers
 * compare two runs of the same case.
 */
#include "harness.hpp"

namespace curf::testing::detail {
  namespace {
    // A rejected metadata input must leave every output store untouched.
    void grade_rejected_metadata_unpublished(const Harness& harness, Emitter& emit) {
      const auto empty_owner = [](const ContractOwner& owner) {
        return (owner.state == nullptr) && (owner.retain == nullptr) &&
               (owner.release == nullptr) && (owner.wait_ready == nullptr) &&
               (owner.record_use == nullptr);
      };
      bool unpublished = is_ok(harness.publication_status);
      for (const OutputStore& store : harness.output)
        unpublished &= !store.published && !store.retained && empty_owner(store.owner) &&
                       store.view.contract == ContractId{} && (store.view.data == nullptr) &&
                       (store.view.bytes == 0u) && empty_owner(store.view.owner);
      emit.grade(
          CheckId::ownership,
          "ownership.rejected_metadata_no_publication",
          unpublished,
          unpublished ? success() : invalid("rejected metadata published or attempted an output"),
          unpublished ? 0 : 1,
          0,
          "actual kit publication status, every published/retained flag, owner and "
          "canonical empty MessageView remain untouched after metadata rejection; "
          "prepared capacity is not publication or proof of zero GPU launches");
    }

    void grade_owner_on_error(Harness& harness,
                              const CaseDefinition& definition,
                              const CaseVariant& variant,
                              Status status,
                              Emitter& emit) {
      require((definition.observe_owner != nullptr) && !harness.output.empty(),
              "owner failure needs an observation callback");
      OwnerObservation observed{};
      need(definition.observe_owner(definition.state, harness.output.front().view, observed));
      const OwnerObservation& expected = *variant.expected_owner_on_error;
      const bool matches = observed.references == expected.references &&
                           observed.retain_calls == expected.retain_calls &&
                           observed.release_calls == expected.release_calls &&
                           observed.ready_calls == expected.ready_calls &&
                           observed.use_calls == expected.use_calls;
      emit.grade(
          CheckId::ownership,
          status.code == StatusCode::out_of_memory ? "ownership.failed_retain_reference"
                                                   : "ownership.failed_publication_reference",
          matches,
          matches
              ? success()
              : invalid("failed retain acquired a reference or released an unacquired reference"),
          static_cast<double>(observed.references),
          static_cast<double>(expected.references),
          "publication failure preserves the independently declared acquired references until "
          "safe cleanup");
    }

    // Resource checks for a subject without a prepared run context: the
    // fixture CountingAllocator and kit pools are the whole observation.
    void grade_fixture_resources(Harness& harness,
                                 const CaseDefinition& definition,
                                 const RunOptions& options,
                                 Emitter& emit) {
      const AllocatorCounts counts = harness.allocator.counts();
      emit.grade(CheckId::resources,
                 "resources.setup_allocations",
                 counts.setup_allocations <= definition.maximum_setup_allocations,
                 success(),
                 static_cast<double>(counts.setup_allocations),
                 static_cast<double>(definition.maximum_setup_allocations),
                 "setup IAllocator allocations <= explicit case capacity");
      emit.grade(CheckId::resources,
                 "resources.steady_state_allocations",
                 counts.execution_attempts == 0,
                 counts.execution_attempts ? invalid("subject attempted an execution allocation")
                                           : success(),
                 static_cast<double>(counts.execution_attempts),
                 0,
                 "no allocation through supplied IAllocator during execution");

      const PoolStats device_stats = harness.device.stats();
      const PoolStats allocator_stats = harness.allocator.stats();
      const std::size_t reserved = device_stats.reserved_bytes + allocator_stats.reserved_bytes;
      emit.grade(CheckId::resources,
                 "resources.prepared_capacity",
                 reserved <= options.device_budget_bytes,
                 success(),
                 static_cast<double>(reserved),
                 static_cast<double>(options.device_budget_bytes),
                 "kit-owned storage plus supplied IAllocator reservations remain within device "
                 "budget");
      for (const std::pair<PoolStats, std::size_t>& pool :
           {std::pair{harness.pinned.stats(), options.pinned_budget_bytes},
            std::pair{harness.host.stats(), options.host_budget_bytes}})
        emit.grade(CheckId::resources,
                   "resources.host_capacity",
                   pool.first.reserved_bytes <= pool.second,
                   success(),
                   static_cast<double>(pool.first.reserved_bytes),
                   static_cast<double>(pool.second),
                   "host or pinned storage remains within its explicit budget");
    }

    // The subject must not complete while its input is still held back.
    void grade_delayed_input_hold(Harness& harness, const RunOptions& options, Emitter& emit) {
      Event& fence = harness.fence;
      need(Event::create(options.device, fence));
      need(fence.record(harness.stream));
      bool early = false;
      const Clock::time_point deadline =
          Clock::now() + std::chrono::milliseconds(std::min<std::uint64_t>(50, options.timeout_ms));
      do {
        need(fence.query(early));
        if (early) break;
        std::this_thread::yield();
      } while (Clock::now() < deadline);
      emit.grade(CheckId::streams,
                 "streams.input_readiness",
                 !early,
                 early ? invalid("subject completed before delayed input readiness") : success(),
                 early ? 1 : 0,
                 0,
                 "subject cannot finish while its required input is delayed");
    }
  }  // namespace

  VariantEvidence run_variant(Registry& registry,
                              const RegisteredType& type,
                              const CaseDefinition& definition,
                              const CaseVariant& variant,
                              const RunOptions& options,
                              Emitter& emit,
                              CheckId area,
                              const char* check,
                              bool& quarantine,
                              bool delayed,
                              bool capture,
                              ProviderStorage* provider,
                              bool signal_baseline) {
    HarnessLifetime lifetime(type, definition, variant, options, quarantine, provider);
    Harness& harness = lifetime.get();
    harness.signal_baseline = signal_baseline;
    VariantEvidence evidence;
    bool producer_prepare_reported = false;
    emit.variant = &variant;
    const auto close = [&] {
      const Status status = lifetime.close();
      if (!is_ok(harness.completion_status))
        emit.grade(CheckId::ownership,
                   "ownership.unproven_completion",
                   false,
                   harness.completion_status,
                   static_cast<double>(harness.completion_status.code),
                   0,
                   "failed stream wait retains the complete harness and provider storage");
      return status;
    };

    try {
      harness.create(registry);
      if (signal_selected(definition) && harness.preparation_status.code == StatusCode::cuda_error)
        harness.fail_completion(harness.preparation_status);
      emit.grade(CheckId::resources,
                 "resources.prepare_status",
                 harness.preparation_status.code == variant.expected_prepare,
                 harness.preparation_status,
                 static_cast<double>(harness.preparation_status.code),
                 static_cast<double>(variant.expected_prepare),
                 "preparation status equals declared expectation");
      emit.grade(CheckId::abi,
                 "abi.factory_interface_identity",
                 true,
                 success(),
                 1,
                 1,
                 "factory object and public interface match registration");
      if (harness.setup_producer) {
        emit.grade(CheckId::resources,
                   "setup.producer.prepare_status",
                   harness.setup_producer_prepare_attempted &&
                       is_ok(harness.setup_producer_prepare_status),
                   harness.setup_producer_prepare_status,
                   static_cast<double>(harness.setup_producer_prepare_status.code),
                   0,
                   "one selected actual helper prepares after the same bound models");
        producer_prepare_reported = true;
        run_setup_producer(harness, emit);
      }

      Gate& gate = harness.gate;
      // Arming the gate also warms the CUDA host callback machinery before
      // any capture.
      if (delayed) {
        need(gate.arm(harness.producer.handle()));
        require(gate.wait(), "input delay did not start before deadline");
      }
      harness.load_inputs();
      if (!delayed) need(harness.wait(harness.producer, "inputs.ready"));

      Status status;
      Graph& capture_graph = harness.capture_graph;
      if (capture) {
        // Execute once before capture to warm candidate setup and launch paths.
        status = harness.execute();
        need(status);
        need(harness.wait(harness.stream, "capture.warmup"));
        harness.clear_outputs();
        need(harness.wait(harness.producer, "capture.inputs_complete"));
        bool inputs_complete = false;
        need(harness.input_ready.query(inputs_complete));
        require(inputs_complete, "capture input readiness is not complete");
        need(cuda_status(
            cudaStreamBeginCapture(harness.stream.handle(), cudaStreamCaptureModeGlobal)));
        harness.capture_inputs_ready = true;
        status = harness.execute();
        // execute is noexcept. Reset before every capture-end outcome so a
        // failed or invalidated capture cannot affect a later readiness call.
        harness.capture_inputs_ready = false;
        const cudaError_t capture_end =
            cudaStreamEndCapture(harness.stream.handle(), &capture_graph.graph);
        if (!is_ok(status) || capture_end != cudaSuccess || !capture_graph.graph) {
          emit.grade(area,
                     check,
                     false,
                     !is_ok(status) ? status : cuda_status(capture_end),
                     static_cast<double>(capture_end),
                     0,
                     "supplied-stream capture succeeds and is not invalidated");
          // EndCapture has terminated this recoverable failed capture. Keep
          // the failure in the report and clear CUDA's last-error slot.
          cudaGetLastError();
          need(close());
          return {};
        }
        need(cuda_status(cudaGraphInstantiate(&capture_graph.executable, capture_graph.graph, 0)));
        // Warmup/capture-time output must not be reused as replay evidence.
        harness.reset_replay_destinations();
        status = cuda_status(cudaGraphLaunch(capture_graph.executable, harness.stream.handle()));
      } else
        status = harness.execute();

      // A callback error makes completion uncertain even without
      // signal-evidence opt-in. Latch it before report callbacks can fail.
      if (status.code == StatusCode::cuda_error) harness.fail_completion(status);
      const bool status_match = status.code == variant.expected_execute;
      emit.grade(area,
                 "execution.status",
                 status_match,
                 status,
                 static_cast<double>(status.code),
                 static_cast<double>(variant.expected_execute),
                 "execution status equals independently declared expected status");
      if (harness.stage.object && harness.prepared_context() && is_ok(status) && status_match &&
          harness.stage_input_owners &&
          (!definition.applicability ||
           definition.applicability[static_cast<std::size_t>(CheckId::streams)].applicable)) {
        const auto streams_index = static_cast<std::size_t>(CheckId::streams);
        const bool streams_seen = emit.seen[streams_index];
        emit.grade(CheckId::streams,
                   "streams.stage_input_readiness_calls",
                   harness.stage_input_readiness_calls == harness.stage_input_owners,
                   success(),
                   static_cast<double>(harness.stage_input_readiness_calls),
                   static_cast<double>(harness.stage_input_owners),
                   "direct stage caller invokes each kit input owner's readiness callback before "
                   "IStage.execute; this is caller setup, not a stage callback requirement");
        emit.grade(CheckId::streams,
                   "streams.stage_input_use_calls",
                   harness.stage_input_use_calls == harness.stage_input_owners,
                   success(),
                   static_cast<double>(harness.stage_input_use_calls),
                   static_cast<double>(harness.stage_input_owners),
                   "direct stage caller records each kit input owner's supplied-stream use before "
                   "IStage.execute; hidden allocations are outside this observation");
        // Caller setup alone cannot satisfy a required stream observation.
        emit.seen[streams_index] = streams_seen;
      }
      if (variant.expected_execute == StatusCode::work_limit ||
          status.code == StatusCode::work_limit)
        emit.grade(CheckId::resources,
                   "resources.work_limit_status",
                   status_match,
                   status,
                   static_cast<double>(status.code),
                   static_cast<double>(variant.expected_execute),
                   "work and workspace limits report the independently declared result");

      if (delayed && is_ok(status)) grade_delayed_input_hold(harness, options, emit);
      gate.open();
      need(harness.wait(harness.producer, "inputs.complete"));

      if (is_ok(status) && status_match) {
        const bool copied = harness.copy_outputs(emit);
        need(harness.wait(harness.stream, "outputs.complete"));
        if (copied) {
          if (!harness.no_tensor_protocol())
            evidence.observed = grade_outputs(harness, emit, area, check);
          grade_reference_areas(harness, emit);
          if (harness.signal_probe)
            evidence.signal = observe_signal_inputs(harness, emit, evidence.observed);
          for (std::size_t expected_index = 0; expected_index < variant.expected_count;
               ++expected_index) {
            const ExpectedTensor& expected = variant.expected[expected_index];
            if (scalar_marker(expected)) continue;
            evidence.copies.push_back(harness.output[expected.port].copies[expected.tensor]);
          }
        }
      } else
        need(harness.wait(harness.stream, "execution.complete"));

      if (!is_ok(status) && harness.stage.object && harness.prepared_context() &&
          (definition.reference_area == CheckId::domain ||
           definition.reference_area == CheckId::single_source) &&
          variant.expected_execute == StatusCode::invalid_argument && !variant.expected_count &&
          !definition.invoke_model && !definition.observe_owner &&
          !variant.expected_owner_on_error &&
          (!definition.applicability ||
           definition.applicability[static_cast<std::size_t>(CheckId::ownership)].applicable))
        grade_rejected_metadata_unpublished(harness, emit);
      if (!is_ok(status) && variant.expected_owner_on_error)
        grade_owner_on_error(harness, definition, variant, status, emit);
      require(!gate.timed_out(), "input delay timed out");

      if ((definition.checks & kResources) && harness.prepared_context())
        grade_prepared_resources(harness, emit);
      else if (definition.checks & kResources)
        grade_fixture_resources(harness, definition, options, emit);

      const Status finished = close();
      if (harness.setup_producer && harness.setup_producer_finish_attempted)
        emit.grade(CheckId::resources,
                   "setup.producer.finish_status",
                   is_ok(harness.setup_producer_finish_status),
                   harness.setup_producer_finish_status,
                   static_cast<double>(harness.setup_producer_finish_status.code),
                   0,
                   "actual producer finish is reported separately after proved completion");
      emit.grade(CheckId::ownership,
                 "ownership.finish_and_shutdown",
                 finished.code == variant.expected_finish && !quarantine,
                 finished,
                 static_cast<double>(finished.code),
                 static_cast<double>(variant.expected_finish),
                 "finish and safe drain status equals declared expectation");
      evidence.observed &= finished.code == variant.expected_finish && !quarantine;
      evidence.signal.observed =
          harness.signal_probe && evidence.observed && is_ok(harness.completion_status);
      return evidence;
    } catch (const Problem& problem) {
      if (signal_selected(definition) && problem.status.code == StatusCode::cuda_error)
        harness.fail_completion(problem.status);
      const Status closed = close();
      if (harness.identity_verified && !emit.seen[static_cast<std::size_t>(CheckId::abi)])
        emit.grade(
            CheckId::abi,
            "abi.factory_interface_identity",
            true,
            success(),
            1,
            1,
            "factory object and public interface match registration before partial preparation");
      if (harness.setup_producer) {
        if (harness.setup_producer_prepare_attempted && !producer_prepare_reported)
          emit.grade(CheckId::resources,
                     "setup.producer.prepare_status",
                     is_ok(harness.setup_producer_prepare_status),
                     harness.setup_producer_prepare_status,
                     static_cast<double>(harness.setup_producer_prepare_status.code),
                     0,
                     "actual producer prepare success is required; failure skips subject");
        if (harness.setup_producer_finish_attempted)
          emit.grade(CheckId::resources,
                     "setup.producer.finish_status",
                     is_ok(harness.setup_producer_finish_status),
                     harness.setup_producer_finish_status,
                     static_cast<double>(harness.setup_producer_finish_status.code),
                     0,
                     "actual producer finish is observed only after proved completion");
      }

      // An expected preparation failure is a pass; grade its cleanup instead.
      if (harness.prepare_attempted &&
          harness.preparation_status.code == variant.expected_prepare &&
          variant.expected_prepare != StatusCode::ok) {
        emit.grade(CheckId::resources,
                   "resources.partial_preparation_status",
                   true,
                   problem.status,
                   static_cast<double>(problem.status.code),
                   static_cast<double>(variant.expected_prepare),
                   "partial preparation reports the declared failure");
        emit.grade(CheckId::ownership,
                   "ownership.partial_preparation_cleanup",
                   is_ok(closed),
                   closed,
                   static_cast<double>(closed.code),
                   0,
                   "partial preparation is safely finished and drained");
        const AllocatorCounts counts = harness.allocator.counts();
        if (harness.prepared_context()) {
          emit.grade(CheckId::ownership,
                     "ownership.prepared_adapter_cleanup",
                     !quarantine && harness.prepared_adapter_destroyed,
                     closed,
                     harness.prepared_adapter_destroyed ? 1 : 0,
                     1,
                     "actual runtime completed its streams before destroying setup subjects");
          emit.pending(CheckId::resources,
                       "resources.partial_prepared_pool_release_counts",
                       "failed-prepare public executor has no post-close host/pool counters; "
                       "object destruction and real stream completion are checked separately",
                       false);
        } else if (!quarantine)
          emit.grade(
              CheckId::resources,
              "resources.partial_preparation_released",
              counts.setup_allocations > 0 && counts.live_bytes == 0,
              counts.live_bytes ? invalid("partial preparation leaked its allocation") : success(),
              static_cast<double>(counts.live_bytes),
              0,
              "partial preparation exercises allocation and releases it at safe shutdown");
        else
          emit.pending(CheckId::resources,
                       "resources.partial_preparation_released",
                       "failed wait retains partial setup allocations; safe release is unproven");
        return {};
      }

      if (factory_failed(harness.factory_phase))
        emit.grade(CheckId::abi,
                   "abi.factory_interface_identity",
                   false,
                   problem.status,
                   0,
                   1,
                   "stage, model and bound model factory creation and identity match registration");
      emit.grade(area,
                 check,
                 false,
                 problem.status,
                 static_cast<double>(problem.status.code),
                 0,
                 "case setup, execution, independent observation and safe shutdown succeed");
      if (!is_ok(closed))
        emit.grade(CheckId::ownership,
                   "ownership.failure_cleanup",
                   false,
                   closed,
                   static_cast<double>(closed.code),
                   0,
                   "partial setup drains safely");
    }
    return {};
  }

  bool successful_variant(const CaseVariant& variant) noexcept {
    return variant.expected_prepare == StatusCode::ok &&
           variant.expected_execute == StatusCode::ok &&
           variant.expected_wait_ready == StatusCode::ok &&
           variant.expected_record_use == StatusCode::ok &&
           variant.expected_finish == StatusCode::ok && variant.expected_count > 0;
  }

  // True when two successful variants cover the same physical collection
  // start but split it into different block or tensor shapes.
  bool changed_partition(const CaseVariant& first, const CaseVariant& second) noexcept {
    if (!successful_variant(first) || !successful_variant(second) ||
        first.rng.k0 != second.rng.k0 || first.rng.k1 != second.rng.k1 ||
        first.header.run_id != second.header.run_id ||
        first.header.scenario_id != second.header.scenario_id ||
        first.header.receiver_id != second.header.receiver_id ||
        first.header.window_begin != second.header.window_begin)
      return false;
    if (first.header.window_count != second.header.window_count ||
        first.header.tx_count != second.header.tx_count)
      return true;
    if (first.input_count != second.input_count) return true;
    for (std::size_t port = 0; port < first.input_count; ++port) {
      if (first.inputs[port].tensor_count != second.inputs[port].tensor_count) return true;
      for (std::size_t tensor_index = 0; tensor_index < first.inputs[port].tensor_count;
           ++tensor_index) {
        const TensorSpec& first_spec = first.inputs[port].tensors[tensor_index].spec;
        const TensorSpec& second_spec = second.inputs[port].tensors[tensor_index].spec;
        if (first_spec.rank != second_spec.rank) return true;
        for (std::size_t i = 0; i < first_spec.rank; ++i)
          if (first_spec.shape[i] != second_spec.shape[i]) return true;
      }
    }
    return false;
  }

  bool compare_repeated(const VariantEvidence& first,
                        const VariantEvidence& second,
                        const CaseVariant& variant,
                        Emitter& emit) {
    if (!first.observed || !second.observed ||
        first.copies.size() != tensor_expectations(variant) ||
        second.copies.size() != tensor_expectations(variant))
      return false;

    bool passed = true;
    std::size_t copied = 0;
    for (std::size_t expected_index = 0; expected_index < variant.expected_count;
         ++expected_index) {
      if (scalar_marker(variant.expected[expected_index])) continue;
      // Both observations were already graded against the independent
      // oracle. This pair comparison tests repeatability only; candidate
      // output never substitutes for that oracle.
      ExpectedTensor limits = variant.expected[expected_index];
      limits.values = first.copies[copied].data();
      const ComparisonResult result = compare(second.copies[copied], limits);
      ++copied;
      passed &= result.passed;
      emit.grade(CheckId::repeatability,
                 "repeatability.paired_runs",
                 result.passed,
                 result.status,
                 result.measured,
                 result.expected,
                 "two same-seed observations agree at the fixed tolerance after both independent "
                 "oracle checks");
    }
    return passed;
  }

  namespace {
    // The scalar marker carries a complete ComplexRasterBlock of expected
    // scalars; every TensorView in it must be canonically absent.
    void validate_scalar_marker(const CaseVariant& variant, const ExpectedTensor& entry) {
      require(entry.port == 0 && entry.comparison == Comparison::exact_bytes &&
                  (entry.values != nullptr) && entry.maximum_absolute == 0 &&
                  entry.minimum_ser_db == 0 && entry.value_bytes == sizeof(ComplexRasterBlock) &&
                  variant.output_count == 1 &&
                  variant.outputs[0].contract == kComplexRasterBlockId &&
                  variant.outputs[0].view_bytes == sizeof(ComplexRasterBlock),
              "invalid independent raster scalar marker");

      const ComplexRasterBlock value = expected_raster(variant);
      for (const TensorView* view : {&value.data,
                                     &value.axis_x.values,
                                     &value.axis_y.values,
                                     &value.source_window_index,
                                     &value.source_transmission_id,
                                     &value.source_time_s,
                                     &value.source_srp,
                                     &value.window_x,
                                     &value.window_y})
        require(canonical_absent(*view), "expected scalar record has a noncanonical TensorView");
      need(validate(value.header, kComplexRasterBlockId));
      require(value.source_signal.contract == kSignalBlockId &&
                  (raster_scalar_difference(value, value) == nullptr),
              "expected scalar record has invalid scalar values");

      const auto zero = [](const auto& array) {
        return std::all_of(std::begin(array), std::end(array), [](auto element) {
          return element == 0;
        });
      };
      require(value.header.reserved0 == 0 && zero(value.header.reserved) &&
                  value.source_signal.reserved1 == 0 && zero(value.source_signal.reserved0) &&
                  zero(value.source_signal.reserved) && zero(value.reserved0) &&
                  zero(value.reserved1) && zero(value.axis_x.reserved) &&
                  zero(value.axis_y.reserved) && zero(value.processing.reserved),
              "expected scalar record has nonzero explicit reserved fields");
    }
  }  // namespace

  void validate_variant(const CaseVariant& variant, const RunOptions& options, bool ordered) {
    require(text_ok(variant.name), "variant name is missing");
    require(variant.input_count <= options.maximum_ports &&
                variant.output_count <= options.maximum_ports,
            "case port capacity exceeded");
    require(((variant.input_count == 0u) || (variant.inputs != nullptr)) &&
                ((variant.output_count == 0u) || (variant.outputs != nullptr)) &&
                ((variant.expected_count == 0u) || (variant.expected != nullptr)),
            "case has a null record array");

    for (std::size_t port = 0; port < variant.input_count; ++port) {
      const InputFixture& input = variant.inputs[port];
      require((input.view != nullptr) && (input.view_bytes != 0u) &&
                  input.view_bytes <= options.maximum_view_bytes &&
                  input.tensor_count <= options.maximum_tensors &&
                  ((input.tensor_count == 0u) || (input.tensors != nullptr)),
              "input fixture capacity is invalid");
      for (std::size_t tensor_index = 0; tensor_index < input.tensor_count; ++tensor_index) {
        const TensorFixture& tensor = input.tensors[tensor_index];
        require(tensor.view_offset <= input.view_bytes &&
                    sizeof(TensorView) <= input.view_bytes - tensor.view_offset &&
                    tensor.spec.rank <= kMaxTensorRank && (tensor.values != nullptr) &&
                    (tensor.value_bytes != 0u),
                "input tensor descriptor is invalid");
      }
    }

    for (std::size_t port = 0; port < variant.output_count; ++port) {
      const OutputFixture& output = variant.outputs[port];
      require((output.view_bytes != 0u) && output.view_bytes <= options.maximum_view_bytes &&
                  output.tensor_count <= options.maximum_tensors &&
                  ((output.tensor_count == 0u) ||
                   ((output.tensors != nullptr) && (output.tensor_view_offsets != nullptr))),
              "output fixture capacity is invalid");
      for (std::size_t tensor_index = 0; tensor_index < output.tensor_count; ++tensor_index)
        require(output.tensor_view_offsets[tensor_index] <= output.view_bytes &&
                    sizeof(TensorView) <=
                        output.view_bytes - output.tensor_view_offsets[tensor_index] &&
                    output.tensors[tensor_index].rank <= kMaxTensorRank,
                "output tensor descriptor is invalid");
    }

    bool marked = false;
    for (std::size_t expected_index = 0; expected_index < variant.expected_count;
         ++expected_index) {
      const ExpectedTensor& expected = variant.expected[expected_index];
      if (scalar_marker(expected)) {
        require(ordered && !marked, "raster scalar marker needs one ordered-replay entry");
        marked = true;
        validate_scalar_marker(variant, expected);
        continue;
      }
      require(expected.port < variant.output_count &&
                  expected.tensor < variant.outputs[expected.port].tensor_count &&
                  (expected.values != nullptr) && (expected.value_bytes != 0u) &&
                  std::isfinite(expected.maximum_absolute) && expected.maximum_absolute >= 0 &&
                  std::isfinite(expected.minimum_ser_db) &&
                  expected.comparison <= Comparison::minimum_ser_db,
              "expected tensor is invalid");
      if (ordered) {
        TensorLayout layout;
        const TensorSpec& spec = variant.outputs[expected.port].tensors[expected.tensor];
        need(dense_layout(spec.dtype, {spec.shape, spec.rank}, layout));
        require(layout.bytes == expected.value_bytes,
                "ordered reference bytes differ from output shape");
      }
    }
  }
}  // namespace curf::testing::detail
