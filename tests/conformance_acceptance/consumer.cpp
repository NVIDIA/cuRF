// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <array>
#include <cstdio>
#include <exception>
#include <string>
#include <vector>

#include "public_fixture.hpp"

namespace acceptance {
  using namespace curf::testing;
  bool manual(const char* candidate);
  static_assert(kCheckCount == 17);
  struct Row {
    std::string type, name, check, rule, reason, variant, provenance;
    CheckId area{};
    EvidenceState state{};
    bool applicable = false;
    StatusCode status{};
    double measured = 0, expected = 0;
    std::int64_t block = -1, semantic = -1;
  };
  std::string copy(const char* value) { return value ? value : ""; }
  Status collect(void* state, const ReportRow& input) noexcept {
    try {
      static_cast<std::vector<Row>*>(state)->push_back({copy(input.type_name),
                                                        copy(input.case_name),
                                                        copy(input.check_name),
                                                        copy(input.rule),
                                                        copy(input.reason),
                                                        copy(input.variant_name),
                                                        copy(input.reference_provenance),
                                                        input.area,
                                                        input.state,
                                                        input.applicable,
                                                        input.status_code,
                                                        input.measured,
                                                        input.expected,
                                                        input.block_index,
                                                        input.semantic_id});
      return success();
    } catch (...) {
      return {StatusCode::out_of_memory, "copied report diagnostics"};
    }
  }
  bool require(bool condition, const char* message) {
    if (!condition) std::fprintf(stderr, "FAIL: %s\n", message);
    return condition;
  }
  bool load(PluginLoader& loader, const char* path) {
    PluginError error{};
    const auto result = loader.load({path}, error);
    if (!is_ok(result)) std::fprintf(stderr, "Load failed: %s\n", error.message);
    return is_ok(result);
  }
  struct Result {
    Status status{};
    ReportTotals totals{};
    std::vector<Row> rows;
    std::int64_t owner_before = 0, owner_after = 0, retains = 0, releases = 0, created = 0,
                 destroyed = 0;
  };
  Result execute(const char* candidate,
                 const char* faults,
                 const char* provider,
                 const RunOptions& options) {
    Result result;
    {
      Registry candidates, providers;
      PluginLoader candidate_loader(candidates), provider_loader(providers);
      if (!load(candidate_loader, candidate) || (faults && !load(candidate_loader, faults)) ||
          (provider && !load(provider_loader, provider))) {
        result.status = {StatusCode::io_error, "acceptance pack load"};
        return result;
      }
      // No provider object/table is inserted into the candidate registry.
      if (providers.size() && candidates.size()) {
        RegisteredType entry{};
        if (is_ok(candidates.find(kProvider, entry))) {
          result.status = {StatusCode::internal, "registries must remain distinct"};
          return result;
        }
      }
      ModelObject observer{};
      ProviderCounters* counters = nullptr;
      std::int64_t retain_before = 0, release_before = 0, create_before = 0, destroy_before = 0;
      if (provider) {
        const auto observed = providers.create_model(kProvider, kEmpty, observer);
        auto* interface = dynamic_cast<IConformanceProvider*>(observer.object);
        if (!is_ok(observed) || !interface) {
          destroy_model(observer);
          result.status = {StatusCode::internal, "independent provider observer"};
          return result;
        }
        counters = static_cast<ProviderCounters*>(interface->cases().owner.state);
        if (!counters) {
          destroy_model(observer);
          result.status = {StatusCode::internal, "independent table owner missing"};
          return result;
        }
        result.owner_before = counters->references.load();
        retain_before = counters->retains.load();
        release_before = counters->releases.load();
        create_before = counters->created.load();
        destroy_before = counters->destroyed.load();
      }
      result.status = run(candidates, providers, options, {&result.rows, collect}, result.totals);
      if (counters) {
        result.owner_after = counters->references.load();
        result.retains = counters->retains.load() - retain_before;
        result.releases = counters->releases.load() - release_before;
        result.created = counters->created.load() - create_before;
        result.destroyed = counters->destroyed.load() - destroy_before;
      }
      destroy_model(observer);
    }
    // All row strings were copied during the callback and remain valid after the
    // registries, loaders and factory provider objects have been destroyed.
    return result;
  }
  bool totals(const Result& result) {
    ReportTotals expected{};
    for (const auto& row : result.rows) {
      if (row.state == EvidenceState::passed)
        ++expected.passed;
      else if (row.state == EvidenceState::failed)
        ++expected.failed;
      else if (row.state == EvidenceState::pending) {
        ++expected.pending;
        if (row.applicable) ++expected.required_pending;
      } else
        return require(false, "unknown row state");
      if (!row.applicable &&
          (!require(row.state != EvidenceState::passed, "inapplicable evidence passed") ||
           !require(!row.reason.empty(), "inapplicable row lacks a reason")))
        return false;
      if (!require(!row.check.empty(), "copied check name is empty") ||
          !require(!row.rule.empty(), "copied rule is empty"))
        return false;
    }
    const bool complete = expected.failed == 0 && expected.required_pending == 0;
    return require(result.totals.passed == expected.passed, "passed total mismatch") &&
           require(result.totals.failed == expected.failed, "failed total mismatch") &&
           require(result.totals.pending == expected.pending, "pending total mismatch") &&
           require(result.totals.required_pending == expected.required_pending,
                   "required pending mismatch") &&
           require(result.totals.complete == complete,
                   "complete does not follow failures and required pending");
  }
  bool selected_row(const Row& row, const char* type, const char* name) {
    return row.type == type &&
           (row.name == name || (row.name == "registration" && row.area == CheckId::schema &&
                                 row.variant == "registration" && row.block == -1 &&
                                 row.semantic == -1 && row.check.rfind("schema.", 0) == 0));
  }
  bool areas(const Result& result, const char* type, const char* name) {
    std::array<bool, kCheckCount> seen{};
    for (const auto& row : result.rows) {
      if (!require(static_cast<std::size_t>(row.area) < kCheckCount, "invalid CheckId"))
        return false;
      if (!require(selected_row(row, type, name), "type/case selector leaked rows")) return false;
      seen[static_cast<std::size_t>(row.area)] = true;
    }
    for (bool value : seen)
      if (!require(value, "selected case did not preserve all 17 areas")) return false;
    return true;
  }
  bool good(const char* candidate, const char* provider) {
    RunOptions options{};
    options.type_name = kStage;
    options.case_name = "affine";
    options.timeout_ms = 3000;
    auto stage = execute(candidate, nullptr, provider, options);
    if (!require(is_ok(stage.status), "good stage run status") || !totals(stage) ||
        !require(stage.totals.complete, "good stage incomplete") ||
        !require(stage.totals.passed > 0, "good stage has no evidence") ||
        !areas(stage, kStage, "affine"))
      return false;
    if (!require(stage.owner_before == stage.owner_after && stage.retains > 0 &&
                     stage.retains == stage.releases,
                 "provider table owner references are not balanced") ||
        !require(stage.created == 1 && stage.destroyed == 1,
                 "kit provider factory create/destroy counts"))
      return false;
    bool independent_reference = false, identity = false;
    for (const auto& row : stage.rows) {
      if (row.provenance.find("independent-public-contract-v1") != std::string::npos &&
          row.state == EvidenceState::passed)
        independent_reference = true;
      if (!row.variant.empty() && row.block >= 19 && row.block <= 23 && row.semantic >= 71)
        identity = true;
      if (!require(selected_row(row, kStage, "affine"), "type/case selector leaked rows"))
        return false;
    }
    if (!require(independent_reference, "reference provenance absent") ||
        !require(identity, "variant/block/semantic identity absent"))
      return false;
    options.type_name = kGain;
    options.case_name = "literal-model";
    auto model = execute(candidate, nullptr, provider, options);
    return require(is_ok(model.status), "good model run status") && totals(model) &&
           require(model.totals.complete, "good direct model incomplete") &&
           areas(model, kGain, "literal-model");
  }
  bool readiness_groups(const Result& result, const char* name, bool omitted) {
    struct VariantIdentity {
      const char* name;
      std::int64_t block, semantic;
    };
    constexpr VariantIdentity variants[]{{"whole", 19, 71},
                                         {"repeat", 19, 71},
                                         {"new-block-same-semantic", 20, 71},
                                         {"left-partition", 21, 71},
                                         {"right-partition", 22, 73},
                                         {"minimum-workspace", 23, 71}};
    if (!require(is_ok(result.status), "readiness suite run status") ||
        !require(result.owner_before == result.owner_after && result.retains > 0 &&
                     result.retains == result.releases && result.created == result.destroyed,
                 "readiness provider references/factories are not balanced"))
      return false;
    const auto expected_state = omitted ? EvidenceState::failed : EvidenceState::passed;
    const auto expected_status = omitted ? StatusCode::invalid_argument : StatusCode::ok;
    bool paired = false, partitioned = false, concurrency_pending = false;
    for (const auto& row : result.rows) {
      if (row.type != kReadinessWaveform || row.name != name) continue;
      if (!omitted && !require(row.state != EvidenceState::failed,
                               "waited readiness control contains a Failed row"))
        return false;
      if (row.area == CheckId::repeatability && row.check == "repeatability.paired_runs" &&
          row.state == EvidenceState::passed && row.status == StatusCode::ok)
        paired = true;
      if (row.area == CheckId::chunk_invariance &&
          row.check == "chunk_invariance.independent_reference" &&
          row.state == EvidenceState::passed && row.status == StatusCode::ok)
        partitioned = true;
      if (row.area == CheckId::concurrency && row.check == "concurrency" && row.applicable &&
          row.state == EvidenceState::pending && row.status == StatusCode::not_supported)
        concurrency_pending = true;
    }
    if (!require(paired && partitioned && concurrency_pending,
                 "readiness repeat/chunk evidence or honest concurrency Pending is absent"))
      return false;
    for (const auto& variant : variants) {
      bool normal = false, graph = false, repeat = false, setup = false, steady = false;
      bool execution = false, readiness = false, arithmetic = false, retained_pending = false;
      unsigned delayed_groups = 0, completed_groups = 0;
      for (const auto& row : result.rows) {
        if (row.type != kReadinessWaveform || row.name != name || row.variant != variant.name ||
            row.block != variant.block || row.semantic != variant.semantic)
          continue;
        const bool passed = row.state == EvidenceState::passed && row.status == StatusCode::ok;
        normal |= passed && row.area == CheckId::phase_spectra &&
                  row.check == "arithmetic.independent_reference";
        graph |=
            passed && row.area == CheckId::streams && row.check == "streams.direct_graph_capture";
        repeat |=
            passed && row.area == CheckId::repeatability && row.check == "repeatability.same_seed";
        setup |=
            passed && row.area == CheckId::resources && row.check == "resources.setup_allocations";
        steady |= passed && row.area == CheckId::resources &&
                  row.check == "resources.steady_state_allocations";
        if (row.area == CheckId::resources && row.check == "resources.prepare_status")
          execution = readiness = arithmetic = false;
        if (row.area == CheckId::streams && row.check == "execution.status") execution = passed;
        if (row.area == CheckId::streams && row.check == "streams.input_readiness") {
          ++delayed_groups;
          readiness = row.state == expected_state && row.status == expected_status;
        }
        if (row.area == CheckId::streams && row.check == "streams.delayed_arithmetic")
          arithmetic = row.state == expected_state && row.status == expected_status;
        if (row.area == CheckId::ownership && row.check == "ownership.finish_and_shutdown" &&
            execution && readiness && arithmetic && passed)
          ++completed_groups;
        if (row.area == CheckId::ownership && row.check == "ownership.retained_output")
          retained_pending |= row.applicable && row.state == EvidenceState::pending &&
                              row.status == StatusCode::not_supported;
      }
      const bool good = normal && graph && repeat && setup && steady && retained_pending &&
                        delayed_groups == 1 && completed_groups == 1;
      if (!good) {
        std::fprintf(stderr,
                     "readiness case=%s variant=%s omitted=%d normal=%d graph=%d repeat=%d "
                     "setup=%d steady=%d retained_pending=%d delayed=%u completed=%u\n",
                     name,
                     variant.name,
                     static_cast<int>(omitted),
                     static_cast<int>(normal),
                     static_cast<int>(graph),
                     static_cast<int>(repeat),
                     static_cast<int>(setup),
                     static_cast<int>(steady),
                     static_cast<int>(retained_pending),
                     delayed_groups,
                     completed_groups);
        return false;
      }
    }
    return true;
  }
  bool faults(const char* candidate, const char* pack, const char* provider) {
    struct Gate {
      const char* name;
      CheckId area;
      CheckId alternative;
    };
    constexpr Gate gates[]{
        {"acceptance.allocate_during_execute", CheckId::resources, CheckId::resources},
        {"acceptance.refuse_capture", CheckId::resources, CheckId::streams},
        {"acceptance.omit_ownership", CheckId::ownership, CheckId::ownership},
        {"acceptance.omit_ready", CheckId::streams, CheckId::ownership},
        {"acceptance.wrong_metadata", CheckId::abi, CheckId::abi},
        {"acceptance.wrong_factory_type", CheckId::abi, CheckId::abi},
        {"acceptance.wrong_arithmetic", CheckId::repeatability, CheckId::repeatability}};
    for (const auto& gate : gates) {
      RunOptions options{};
      options.type_name = gate.name;
      options.case_name = "affine";
      options.timeout_ms = 3000;
      const auto result = execute(candidate, pack, provider, options);
      if (!totals(result) || !require(!result.totals.complete, "bad candidate completed") ||
          !require(result.totals.failed > 0, "bad candidate not rejected") ||
          !areas(result, gate.name, "affine"))
        return false;
      bool named_failure = false;
      for (const auto& row : result.rows)
        if (row.state == EvidenceState::failed &&
            (row.area == gate.area || row.area == gate.alternative))
          named_failure = true;
      if (!require(named_failure, gate.name)) return false;
      if (!std::strcmp(gate.name, kReadinessWaveform) && !readiness_groups(result, "affine", true))
        return false;
    }
    RunOptions waited_options{};
    waited_options.type_name = kReadinessWaveform;
    waited_options.case_name = "waited_control";
    waited_options.timeout_ms = 3000;
    const auto waited = execute(candidate, pack, provider, waited_options);
    return totals(waited) && areas(waited, kReadinessWaveform, "waited_control") &&
           require(!waited.totals.complete && waited.totals.required_pending > 0,
                   "waited control must retain unproved required duties") &&
           require(waited.totals.failed == 0, "waited readiness control failed") &&
           readiness_groups(waited, "waited_control", false);
  }
  bool missing(const char* candidate, const char* provider) {
    RunOptions options{};
    options.type_name = kStage;
    options.case_name = "affine";
    auto absent_provider = execute(candidate, nullptr, nullptr, options);
    if (!totals(absent_provider) ||
        !require(!absent_provider.totals.complete, "missing provider completed") ||
        !require(absent_provider.totals.required_pending > 0,
                 "missing provider not required pending"))
      return false;
    options.type_name = "acceptance.absent_type";
    auto absent_type = execute(candidate, nullptr, provider, options);
    if (!totals(absent_type) ||
        !require(absent_type.totals.required_pending > 0, "missing type not required pending"))
      return false;
    options.type_name = kStage;
    options.case_name = "absent-case";
    auto absent_case = execute(candidate, nullptr, provider, options);
    if (!totals(absent_case) ||
        !require(absent_case.totals.required_pending > 0, "missing case not required pending"))
      return false;
    options.case_name = "expected-work-limit";
    auto expected_error = execute(candidate, nullptr, provider, options);
    if (!totals(expected_error) ||
        !require(!expected_error.totals.complete, "required pending treated as complete"))
      return false;
    bool expected_status = false;
    for (const auto& row : expected_error.rows)
      if (row.state == EvidenceState::passed && row.status == StatusCode::work_limit &&
          row.variant == "expected-work-limit")
        expected_status = true;
    return require(expected_status, "expected non-ok execution status was not graded as passed");
  }
  bool limits(const char* candidate, const char* provider) {
    for (int index = 0; index < 9; ++index) {
      RunOptions options{};
      options.type_name = kStage;
      options.case_name = "affine";
      if (index == 0) options.maximum_cases = 1;
      if (index == 1) options.maximum_variants = 1;
      if (index == 2) options.maximum_ports = 0;
      if (index == 3) options.maximum_tensors = 0;
      if (index == 4) options.maximum_view_bytes = 1;
      if (index == 5) options.device_budget_bytes = 1;
      if (index == 6) options.pinned_budget_bytes = 1;
      if (index == 7) options.host_budget_bytes = 1;
      if (index == 8) options.timeout_ms = 0;
      const auto result = execute(candidate, nullptr, provider, options);
      if (!require(!result.totals.complete, "too-small RunOptions limit completed") ||
          !require(!is_ok(result.status) || result.totals.failed || result.totals.required_pending,
                   "too-small RunOptions limit has no failure/pending/error"))
        return false;
    }
    Registry same;
    ReportTotals ignored{};
    std::vector<Row> rows;
    return require(
        run(same, same, {}, {&rows, collect}, ignored).code == StatusCode::invalid_argument,
        "same candidate/provider registry accepted");
  }
  bool allocator() {
    // The owning Stream is destroyed after the CountingAllocator, including on
    // every early return. Its raw handle remains valid through pool teardown.
    Stream stream;
    CountingAllocator counter;
    if (!require(is_ok(counter.prepare(0, 512)), "counting allocator prepare")) return false;
    if (!require(is_ok(Stream::create(0, stream)), "allocator stream")) return false;
    void* storage = counter.allocate(256, stream.handle());
    if (!require(storage != nullptr, "bounded setup allocation refused")) return false;
    counter.seal();
    if (!require(counter.allocate(32, stream.handle()) == nullptr,
                 "execution allocation was allowed"))
      return false;
    auto counts = counter.counts();
    if (!require(counts.setup_attempts == 1 && counts.setup_allocations == 1 &&
                     counts.setup_bytes == 256,
                 "setup allocator counts") ||
        !require(counts.execution_attempts == 1 && counts.execution_allocations == 0,
                 "execution allocator counts") ||
        !require(counts.live_bytes >= 256 && counts.peak_bytes >= counts.live_bytes,
                 "live/peak allocator counts"))
      return false;
    counter.deallocate(storage, 256, stream.handle());
    const bool passed =
        require(is_ok(counter.drain()), "counting allocator drain") &&
        require(counter.counts().live_bytes == 0, "counting allocator live storage after drain");
    return passed;
  }
}  // namespace acceptance

int main(int argc, char** argv) {
  using namespace acceptance;
  if (argc != 8) {
    std::fprintf(stderr, "Expected MODE and six absolute pack paths\n");
    return 2;
  }
  const std::string mode = argv[1];
  bool passed = false;
  try {
    if (mode == "good")
      passed = good(argv[2], argv[4]);
    else if (mode == "manual")
      passed = manual(argv[2]);
    else if (mode == "faults")
      passed = faults(argv[2], argv[3], argv[4]);
    else if (mode == "missing")
      passed = missing(argv[2], argv[4]);
    else if (mode == "limits")
      passed = limits(argv[2], argv[4]);
    else if (mode == "allocator")
      passed = allocator();
    else if (mode == "provider-major" || mode == "provider-size" || mode == "provider-pointer") {
      RunOptions options{};
      options.type_name = kStage;
      options.case_name = "affine";
      const char* provider = mode == "provider-major"  ? argv[5]
                             : mode == "provider-size" ? argv[6]
                                                       : argv[7];
      const auto result = execute(argv[2], nullptr, provider, options);
      passed = require(result.status.code == StatusCode::invalid_argument ||
                           result.status.code == StatusCode::not_supported,
                       "malformed provider table accepted") &&
               require(!result.totals.complete, "malformed provider completed");
    } else {
      std::fprintf(stderr, "Unknown acceptance mode\n");
      return 2;
    }
  } catch (const std::exception& error) {
    std::fprintf(stderr, "Acceptance exception: %s\n", error.what());
  }
  if (passed) std::printf("Independent acceptance passed: %s\n", mode.c_str());
  return passed ? 0 : 1;
}
