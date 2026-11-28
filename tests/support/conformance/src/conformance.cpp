// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Runs every conformance check family over the registered candidates.
 *
 * run() loads and validates every provider case table first, then runs the
 * schema checks per registered type and each selected case's variants through
 * the check families. Areas without evidence are reported pending.
 */
#include "harness.hpp"

namespace curf::testing {
  using namespace detail;

  namespace {
    // Validates one provider case before any subject runs. cases holds the
    // cases accepted so far, for the duplicate type/case check.
    void validate_case(Registry& candidates,
                       const CaseDefinition& definition,
                       const RunOptions& options,
                       const std::vector<const CaseDefinition*>& cases) {
      require(text_ok(definition.type_name) && text_ok(definition.case_name) &&
                  definition.variant_count <= options.maximum_variants &&
                  ((definition.variant_count == 0u) || (definition.variants != nullptr)) &&
                  definition.model_count <= options.maximum_ports &&
                  ((definition.model_count == 0u) || (definition.models != nullptr)),
              "case identity or capacity is invalid");
      require(definition.reference_area < CheckId::count, "case reference area is invalid");
      if (definition.reference_area != CheckId::repeatability)
        require(text_ok(definition.reference_rule) && text_ok(definition.reference_provenance),
                "additional area needs an independent reference rule and provenance");
      for (std::size_t i = 0; i < definition.model_count; ++i) {
        require(text_ok(definition.models[i].type_name), "model fixture name is missing");
      }

      RegisteredType fixture_subject{};
      const bool stage_auxiliary_route =
          ((definition.checks & kPreparedRunContext) != 0u) &&
          is_ok(candidates.find(definition.type_name, fixture_subject)) &&
          fixture_subject.kind == RegisteredKind::stage;
      if (explicit_setup_selected(definition)) {
        need(candidates.find(definition.type_name, fixture_subject));
        if (one_producer_selected(definition))
          validate_one_producer(candidates, fixture_subject, definition, options);
        else
          validate_explicit_setup(candidates, fixture_subject, definition, options);
      } else if (stage_auxiliary_route)
        stage_fixture_types(candidates, fixture_subject, definition);
      else
        for (std::size_t i = 0; i < definition.model_count; ++i)
          for (std::size_t j = 0; j < i; ++j)
            require(definition.models[j].slot != definition.models[i].slot,
                    "duplicate fixture model slot");

      for (const CaseDefinition* prior : cases)
        require(!(same_text(prior->type_name, definition.type_name) &&
                  same_text(prior->case_name, definition.case_name)),
                "duplicate provider type/case");
      if (definition.applicability)
        for (std::size_t area = 0; area < kCheckCount; ++area)
          require(definition.applicability[area].applicable ||
                      text_ok(definition.applicability[area].reason),
                  "inapplicable area needs a concrete reason");

      constexpr std::uint32_t reference_bits =
          kReferencePower | kReferencePolarization | kReferencePhaseSpectra;
      if (definition.checks & reference_bits) {
        for (const auto& [flag, area] : {std::pair{kReferencePower, CheckId::power},
                                         std::pair{kReferencePolarization, CheckId::polarization},
                                         std::pair{kReferencePhaseSpectra, CheckId::phase_spectra}})
          if (definition.checks & flag)
            require((definition.applicability == nullptr) ||
                        definition.applicability[static_cast<std::size_t>(area)].applicable,
                    "selected reference area cannot be declared inapplicable");
        for (std::size_t i = 0; i < definition.variant_count; ++i)
          require(definition.variants[i].output_count > 0,
                  "reference area flags require actual tensor outputs");
      }

      for (std::size_t i = 0; i < definition.variant_count; ++i)
        validate_variant(definition.variants[i],
                         options,
                         (definition.checks & kOrderedChunkReplay) != 0);
      if (definition.checks & kOrderedChunkReplay) validate_ordered_case(candidates, definition);
      if (signal_selected(definition)) {
        RegisteredType signal_type{};
        need(candidates.find(definition.type_name, signal_type));
        validate_signal_case(signal_type, definition);
      }
    }

    // Creates, prepares and validates provider type `index`, then appends its
    // validated cases. The caller keeps the returned provider live.
    std::unique_ptr<Provider> load_provider(Registry& candidates,
                                            Registry& provider_registry,
                                            std::size_t index,
                                            const RunOptions& options,
                                            std::vector<const CaseDefinition*>& cases) {
      RegisteredType type{};
      need(provider_registry.at(index, type));
      require(type.kind == RegisteredKind::model && (type.model != nullptr) &&
                  same_text(type.model->info.interface_id, kProviderInterface) &&
                  type.model->info.interface_major == kProviderMajor &&
                  type.model->info.interface_minor == kProviderMinor,
              "provider type has an incompatible public interface");

      config::Error detail;
      const Params empty{ParamKind::object, {.object = {nullptr, 0}}};
      std::unique_ptr<Provider> provider = std::make_unique<Provider>();
      need(config::normalize_params(*type.schema, empty, provider->document, detail));
      need(provider_registry.create_model(type.name,
                                          config::params(*provider->document),
                                          provider->model));
      const ModelInfo info = provider->model.object->info();
      require(same_text(info.type_name, type.name) &&
                  same_text(info.interface_id, kProviderInterface) &&
                  info.interface_major == kProviderMajor && info.interface_minor == kProviderMinor,
              "provider factory identity differs from its registration");
      auto* interface = dynamic_cast<IConformanceProvider*>(provider->model.object);
      require(interface != nullptr, "provider object does not implement IConformanceProvider");
      need(interface->prepare({0, options.device, nullptr, nullptr, nullptr}));

      provider->table = interface->cases();
      const ProviderV1& table = provider->table;
      require(table.struct_size == sizeof(ProviderV1) && table.abi_major == kProviderMajor &&
                  table.abi_minor == kProviderMinor && table.case_count <= options.maximum_cases &&
                  ((table.case_count == 0u) || (table.cases != nullptr)),
              "provider table ABI or capacity differs");
      require(((table.owner.state == nullptr) && (table.owner.retain == nullptr) &&
               (table.owner.release == nullptr)) ||
                  ((table.owner.state != nullptr) && (table.owner.retain != nullptr) &&
                   (table.owner.release != nullptr)),
              "provider owner is incomplete");
      if (table.owner.state) {
        need(table.owner.retain(table.owner.state));
        provider->retained = true;
      }

      require(cases.size() <= options.maximum_cases - table.case_count,
              "total provider case capacity exceeded");
      for (std::size_t i = 0; i < table.case_count; ++i) {
        const CaseDefinition& definition = table.cases[i];
        validate_case(candidates, definition, options, cases);
        cases.push_back(&definition);
      }
      return provider;
    }

    // Runs every check family for one case and reports pending evidence for
    // each area the case did not establish.
    void run_case(Registry& candidates,
                  const RegisteredType& type,
                  const CaseDefinition& definition,
                  const RunOptions& options,
                  const ReportSink& sink,
                  ReportTotals& totals,
                  Providers& lifetime) {
      const std::size_t original_failed_before = totals.failed;
      Emitter emit{sink, totals, type.name, definition.case_name};
      emit.reference_provenance = definition.reference_provenance;
      if (lifetime.quarantined) {
        for (std::size_t area = 0; area < kCheckCount; ++area)
          emit.pending(static_cast<CheckId>(area),
                       check_name(static_cast<CheckId>(area)),
                       "prior wait failed; harnesses and provider storage are quarantined");
        return;
      }

      emit.seen[static_cast<std::size_t>(CheckId::schema)] = true;
      bool repeat_observed = false, chunk_planned = false;
      std::array<SignalFacts, 5> signal_facts{};
      const bool ordered = (definition.checks & kOrderedChunkReplay) != 0;
      bool chunk_observed = false;
      VariantEvidence ordered_whole;
      if (ordered)
        chunk_observed = run_ordered_replay(candidates,
                                            type,
                                            definition,
                                            options,
                                            emit,
                                            lifetime,
                                            ordered_whole);
      std::vector<bool> chunks_observed(definition.variant_count, false);
      for (std::size_t i = 0; i < definition.variant_count; ++i)
        for (std::size_t j = 0; j < i; ++j)
          chunk_planned |= changed_partition(definition.variants[i], definition.variants[j]);
      if (!definition.variant_count)
        emit.pending(CheckId::repeatability, "case.inputs", "case has no input variants");

      // Ordered replay already ran the whole collection as variant 0.
      for (std::size_t variant_index = 0;
           variant_index < (ordered ? 1 : definition.variant_count) && !lifetime.quarantined;
           ++variant_index) {
        const CaseVariant& variant = definition.variants[variant_index];
        emit.variant = &variant;
        const bool owner_failure = (variant.expected_owner_on_error != nullptr) ||
                                   variant.expected_wait_ready != StatusCode::ok ||
                                   variant.expected_record_use != StatusCode::ok;
        const CheckId baseline_area = owner_failure ? CheckId::ownership
                                      : variant.expected_prepare != StatusCode::ok ||
                                              variant.expected_execute == StatusCode::work_limit
                                          ? CheckId::resources
                                          : definition.reference_area;
        // Ordered replay runs one iteration, so `ordered_whole` is moved from once.
        // NOLINTNEXTLINE(bugprone-use-after-move)
        VariantEvidence baseline = ordered ? std::move(ordered_whole)
                                           : run_variant(candidates,
                                                         type,
                                                         definition,
                                                         variant,
                                                         options,
                                                         emit,
                                                         baseline_area,
                                                         "arithmetic.independent_reference",
                                                         lifetime.quarantined,
                                                         false,
                                                         false,
                                                         lifetime.storage,
                                                         signal_selected(definition));
        if (signal_selected(definition)) signal_facts[variant_index] = baseline.signal;
        if (lifetime.quarantined) break;

        if ((definition.checks & kRepeatability) && successful_variant(variant)) {
          VariantEvidence repeated = run_variant(candidates,
                                                 type,
                                                 definition,
                                                 variant,
                                                 options,
                                                 emit,
                                                 CheckId::repeatability,
                                                 "repeatability.same_seed",
                                                 lifetime.quarantined,
                                                 false,
                                                 false,
                                                 lifetime.storage);
          if (lifetime.quarantined) break;
          repeat_observed |= compare_repeated(baseline, repeated, variant, emit);
        }

        if (!ordered && (definition.checks & kChunkInvariance) && chunk_planned &&
            successful_variant(variant))
          chunks_observed[variant_index] = run_variant(candidates,
                                                       type,
                                                       definition,
                                                       variant,
                                                       options,
                                                       emit,
                                                       CheckId::chunk_invariance,
                                                       "chunk_invariance.independent_reference",
                                                       lifetime.quarantined,
                                                       false,
                                                       false,
                                                       lifetime.storage)
                                               .observed;
        if (lifetime.quarantined) break;

        if ((definition.checks & kDelayedInput) && variant.expected_execute == StatusCode::ok &&
            variant.expected_prepare == StatusCode::ok) {
          if (type.kind == RegisteredKind::stage && (type.stage->info.capabilities & kHostStage))
            emit.pending(CheckId::streams,
                         "streams.host_stage_delayed_input",
                         "direct delayed HostStage execution is unsupported; queued CUDA "
                         "waits do not establish CPU input readiness");
          else
            run_variant(candidates,
                        type,
                        definition,
                        variant,
                        options,
                        emit,
                        CheckId::streams,
                        "streams.delayed_arithmetic",
                        lifetime.quarantined,
                        true,
                        false,
                        lifetime.storage);
        }
        if (lifetime.quarantined) break;

        const bool graph = type.kind == RegisteredKind::stage
                               ? (type.stage->info.capabilities & kGraphCapturable) != 0
                               : (definition.checks & kModelGraphCapturable) != 0;
        if (graph && variant.expected_execute == StatusCode::ok &&
            variant.expected_prepare == StatusCode::ok &&
            variant.expected_wait_ready == StatusCode::ok &&
            variant.expected_record_use == StatusCode::ok)
          run_variant(candidates,
                      type,
                      definition,
                      variant,
                      options,
                      emit,
                      CheckId::streams,
                      "streams.direct_graph_capture",
                      lifetime.quarantined,
                      false,
                      true,
                      lifetime.storage);
        if (lifetime.quarantined) break;

        if ((definition.checks & kOwnership) && variant.expected_execute == StatusCode::ok &&
            variant.expected_prepare == StatusCode::ok &&
            variant.expected_wait_ready == StatusCode::ok &&
            variant.expected_record_use == StatusCode::ok)
          run_ownership(candidates, type, definition, variant, options, emit, lifetime);
        if (lifetime.quarantined) break;

        if ((definition.checks & kConcurrency) && variant.expected_execute == StatusCode::ok)
          run_concurrency(candidates,
                          type,
                          definition,
                          variant,
                          options,
                          emit,
                          lifetime.quarantined,
                          lifetime.storage);
        if (lifetime.quarantined) break;
      }

      if (signal_selected(definition)) {
        const SignalCompletion completed = grade_signal_completion(definition, signal_facts, emit);
        grade_signal_domain(candidates,
                            type,
                            definition,
                            options,
                            emit,
                            lifetime.quarantined,
                            lifetime.storage,
                            completed,
                            signal_facts,
                            totals.failed == original_failed_before);
      }
      for (std::size_t i = 0; i < definition.variant_count; ++i)
        for (std::size_t j = 0; j < i; ++j)
          chunk_observed |= chunks_observed[i] && chunks_observed[j] &&
                            changed_partition(definition.variants[i], definition.variants[j]);
      const auto required = [&](CheckId area) {
        return (definition.applicability == nullptr) ||
               definition.applicability[static_cast<std::size_t>(area)].applicable;
      };
      if (required(CheckId::repeatability) && !repeat_observed)
        emit.pending(CheckId::repeatability,
                     "repeatability.required_pattern",
                     "two same-seed runs with independent observations and a paired comparison "
                     "are required");
      if (required(CheckId::chunk_invariance) && !chunk_observed)
        emit.pending(CheckId::chunk_invariance,
                     "chunk_invariance.required_pattern",
                     "independent observations from at least two changed partitions with the "
                     "same semantic identities are required");
      if (definition.checks & kResources)
        emit.pending(CheckId::resources,
                     "resources.hidden_allocations",
                     ordered
                         ? "supplemental coverage unavailable: ordered runtime allocator calls and "
                           "hidden malloc/new/CUDA calls are not intercepted; other fixture counts "
                           "keep their scope"
                         : "supplemental coverage unavailable: supplied IAllocator is counted; "
                           "hidden malloc/new/CUDA calls are not intercepted",
                     false);
      emit.pending(CheckId::streams,
                   "streams.compute_sanitizer",
                   "supplemental external evidence: this CLI does not launch memcheck or "
                   "racecheck; use the documented lead-run commands",
                   false);

      // Every area without evidence stays pending; a provider declaration alone never passes.
      for (std::size_t area = 0; area < kCheckCount; ++area) {
        if (emit.seen[area]) continue;
        const Applicability* rule =
            definition.applicability ? &definition.applicability[area] : nullptr;
        emit.pending(static_cast<CheckId>(area),
                     check_name(static_cast<CheckId>(area)),
                     rule && !rule->applicable ? rule->reason
                                               : "required independent case is not implemented",
                     (rule == nullptr) || rule->applicable);
      }
    }
  }  // namespace

  IConformanceProvider::~IConformanceProvider() = default;

  const char* check_name(CheckId id) noexcept {
    constexpr const char* names[] = {"schema",
                                     "repeatability",
                                     "chunk_invariance",
                                     "domain",
                                     "block_overlap",
                                     "streams",
                                     "resources",
                                     "ownership",
                                     "concurrency",
                                     "abi",
                                     "single_source",
                                     "time_identity",
                                     "phase_spectra",
                                     "hooks",
                                     "external_rf",
                                     "power",
                                     "polarization"};
    const auto index = static_cast<std::size_t>(id);
    return index < kCheckCount ? names[index] : "invalid";
  }

  const char* state_name(EvidenceState state) noexcept {
    switch (state) {
      case EvidenceState::passed:
        return "passed";
      case EvidenceState::failed:
        return "failed";
      case EvidenceState::pending:
        return "pending";
    }
    return "invalid";
  }

  const char* status_name(StatusCode code) noexcept {
    switch (code) {
      case StatusCode::ok:
        return "ok";
      case StatusCode::invalid_argument:
        return "invalid_argument";
      case StatusCode::not_supported:
        return "not_supported";
      case StatusCode::work_limit:
        return "work_limit";
      case StatusCode::out_of_memory:
        return "out_of_memory";
      case StatusCode::cuda_error:
        return "cuda_error";
      case StatusCode::io_error:
        return "io_error";
      case StatusCode::internal:
        return "internal";
      case StatusCode::stopped:
        return "stopped";
    }
    return "invalid";
  }

  Status run(Registry& candidates,
             Registry& provider_registry,
             const RunOptions& options,
             const ReportSink& sink,
             ReportTotals& totals) noexcept {
    totals = {};
    try {
      require(&candidates != &provider_registry,
              "provider and subject registries must be distinct");
      require((sink.row != nullptr) && options.device == 0 && options.timeout_ms > 0 &&
                  options.timeout_ms <= 60000,
              "invalid conformance run options");

      // Load and validate every provider table before running any subject.
      Providers lifetime;
      std::vector<std::unique_ptr<Provider>>& providers = lifetime.storage->entries;
      std::vector<const CaseDefinition*> cases;
      for (std::size_t i = 0; i < provider_registry.size(); ++i)
        providers.push_back(load_provider(candidates, provider_registry, i, options, cases));

      bool selected_type = false, selected_case = false;
      for (std::size_t i = 0; i < candidates.size(); ++i) {
        RegisteredType type{};
        need(candidates.at(i, type));
        if (options.type_name && !same_text(options.type_name, type.name)) continue;
        selected_type = true;
        Emitter schema{sink, totals, type.name, "registration"};
        schema_checks(type, schema, cases);

        bool found = false;
        for (const CaseDefinition* definition : cases) {
          if (!same_text(definition->type_name, type.name) ||
              (options.case_name && !same_text(options.case_name, definition->case_name)))
            continue;
          found = true;
          selected_case = true;
          run_case(candidates, type, *definition, options, sink, totals, lifetime);
        }
        if (!found) {
          Emitter missing{sink,
                          totals,
                          type.name,
                          options.case_name ? options.case_name : "missing_provider"};
          for (std::size_t area = 1; area < kCheckCount; ++area)
            missing.pending(static_cast<CheckId>(area),
                            check_name(static_cast<CheckId>(area)),
                            "no provider case for the requested registered type");
        }
      }

      if (!selected_type || (options.case_name && !selected_case)) {
        Emitter missing{sink,
                        totals,
                        options.type_name ? options.type_name : "requested_type",
                        options.case_name ? options.case_name : "requested_case"};
        missing.pending(CheckId::abi, "selection.missing", "requested type or case does not exist");
      }
      totals.complete = totals.failed == 0 && totals.required_pending == 0;
      return success();
    } catch (const Problem& problem) {
      return problem.status;
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "conformance setup allocation failed");
    } catch (...) {
      return failure(StatusCode::internal, "conformance callback or setup threw");
    }
  }
}  // namespace curf::testing
