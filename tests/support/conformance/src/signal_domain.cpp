// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Probes how signal models and the receive stage handle the signal domain.
 *
 * Each probe is a fresh harness that calls the receiver effect or receive
 * stage directly. Positive probes check output legality and replay
 * the independent references; rejection probes feed a valid-backed but
 * mismatched Signal pair (domain, block or receiver) and expect
 * invalid_argument or not_supported without any publication.
 */
#include "harness.hpp"

namespace curf::testing::detail {
  namespace {
    // SignalDomainProbe::status slots. Slot 3 is the target call; the rest
    // record the first method failure, the first transfer/CUDA failure, a
    // reporting failure and the close status. Each slot has a matching
    // `attempted` bit.
    constexpr unsigned kTargetSlot = 3;
    constexpr unsigned kFirstFailureSlot = 5;
    constexpr unsigned kTransferSlot = 6;
    constexpr unsigned kReportSlot = 7;
    constexpr unsigned kCloseSlot = 8;

    // The published pair contract covers exactly these point profiles: the
    // built-in receiver effects and the receive stage.
    bool signal_domain_profile(const RegisteredType& type, const CaseDefinition& definition) {
      if (!signal_selected(definition) || !(definition.checks & kPreparedRunContext)) return false;
      const SignalEvidenceV1& record = signal_record(definition);
      const SignalVariantEvidenceV1& first = record.variants[0];
      bool known = false;
      if (type.kind == RegisteredKind::model && type.model &&
          type.model->info.interface_major == 1 && type.model->info.interface_minor == 0) {
        if (first.mode == SignalEvidenceMode::effect &&
            same_text(type.model->info.interface_id, "IReceiverEffect"))
          known = std::string_view(type.name).starts_with("curf.simulation.receiver.");
      } else if (type.kind == RegisteredKind::stage && type.stage &&
                 first.mode == SignalEvidenceMode::receive_stage)
        known = same_text(type.name, "curf.simulation.stage.receive") &&
                type.stage->info.model_count == 1;
      if (!known || (first.domain != Domain::fast_time && first.domain != Domain::fd_stepped))
        return false;

      for (std::size_t variant_index = 0; variant_index < record.variant_count; ++variant_index)
        if (record.variants[variant_index].mode != first.mode ||
            record.variants[variant_index].domain != first.domain ||
            !signal_roles_complete(definition.variants[variant_index],
                                   record.variants[variant_index]))
          return false;
      return true;
    }

    // Throws on failure. A transfer failure is also latched in its slot, and
    // a CUDA error makes completion uncertain.
    void domain_checked(Harness& harness, Status status, bool transfer = false) {
      SignalDomainProbe& probe = *harness.signal_domain;
      if (transfer && !is_ok(status) && is_ok(probe.status[kTransferSlot]))
        probe.status[kTransferSlot] = status;
      if (status.code == StatusCode::cuda_error) harness.fail_completion(status);
      need(status);
    }

    // Records the status of method call `slot` without throwing.
    Status domain_method(Harness& harness, unsigned slot, Status status) noexcept {
      SignalDomainProbe& probe = *harness.signal_domain;
      probe.attempted |= 1u << slot;
      probe.status[slot] = status;
      if (is_ok(status))
        probe.completed |= 1u << slot;
      else if (is_ok(probe.status[kFirstFailureSlot]))
        probe.status[kFirstFailureSlot] = status;
      if (status.code == StatusCode::cuda_error) harness.fail_completion(status);
      return status;
    }

    // True when `actual` describes exactly the owned `capacity` view.
    bool domain_view(const TensorView& actual, const TensorView& capacity) noexcept {
      return actual.data == capacity.data && actual.dtype == capacity.dtype &&
             actual.device == capacity.device && actual.device_id == capacity.device_id &&
             actual.rank == capacity.rank && (actual.reserved == 0u) &&
             std::equal(std::begin(actual.shape),
                        std::end(actual.shape),
                        std::begin(capacity.shape));
    }

    TensorView domain_tensor_view(const Tensor& tensor) {
      TensorView result{};
      AllocationLease lease;
      need(tensor.dense_view(result, lease));
      return result;
    }

    // Confirms the created objects are the expected public implementations.
    void domain_bindings(Harness& harness) {
      const SignalVariantEvidenceV1& entry = signal_entry(harness.definition, harness.variant);
      const std::uint32_t entry_domain = 1u << static_cast<unsigned>(entry.domain);
      if (entry.mode == SignalEvidenceMode::effect) {
        auto* actual = dynamic_cast<IReceiverEffect*>(harness.model.object);
        require((actual != nullptr) && (actual->domains() & entry_domain) != 0,
                "Domain actual receiver mask");
      } else {
        // Every effect bound to the receive stage's repeated slot accepts the domain.
        require(harness.stage.object != nullptr, "Domain actual receive stage");
        for (const ModelBinding& bound : harness.model_bindings) {
          auto* actual = dynamic_cast<IReceiverEffect*>(bound.model);
          require(bound.slot == 0 && (actual != nullptr) &&
                      same_text(actual->info().interface_id, "IReceiverEffect") &&
                      actual->info().interface_major == 1 && actual->info().interface_minor == 0 &&
                      (actual->domains() & entry_domain) != 0,
                  "Domain actual receive effect identities");
        }
      }
    }

    // Writes the returned header, axes, noise and capabilities into output
    // tensors 1-5 so the ordinary reference comparison can grade them.
    void domain_pack_metadata(Harness& harness) {
      const SignalBlockHeader& header = harness.signal_domain->result.header;
      const std::int64_t integers[]{header.contract.id,
                                    header.contract.major,
                                    header.contract.minor,
                                    static_cast<std::int64_t>(header.block_index),
                                    header.receiver_id,
                                    static_cast<std::int64_t>(header.domain),
                                    static_cast<std::int64_t>(header.unit),
                                    static_cast<std::int64_t>(header.dtype),
                                    static_cast<std::int64_t>(header.window_order),
                                    header.n_ch,
                                    header.n_win,
                                    header.n_samp,
                                    header.phase_sgn};
      std::memcpy(harness.output_views[1].data, integers, sizeof(integers));
      std::memcpy(harness.output_views[2].data, &header.axis0, sizeof(double));
      std::memcpy(harness.output_views[3].data, &header.axis_step, sizeof(double));
      std::memcpy(harness.output_views[4].data, &header.noise_power, sizeof(double));
      const std::uint32_t value = dynamic_cast<IReceiverEffect*>(harness.model.object)->domains();
      std::memcpy(harness.output_views[5].data, &value, sizeof(value));
    }

    // True when no output store was published, retained or given an owner.
    bool domain_unpublished(const Harness& harness) noexcept {
      const auto empty = [](const ContractOwner& owner) {
        return (owner.state == nullptr) && (owner.retain == nullptr) &&
               (owner.release == nullptr) && (owner.wait_ready == nullptr) &&
               (owner.record_use == nullptr);
      };
      bool clean = is_ok(harness.publication_status);
      for (const OutputStore& store : harness.output)
        clean &= !store.published && !store.retained && empty(store.owner) &&
                 store.view.contract == ContractId{} && (store.view.data == nullptr) &&
                 (store.view.bytes == 0u) && empty(store.view.owner);
      return clean;
    }

    // Runs one probe. `condition` < 0 is the positive probe; 0-2 select the
    // wrong pair: 0 domain, 1 block index, 2 receiver.
    SignalDomainOutcome run_signal_domain_probe(Registry& registry,
                                                const RegisteredType& type,
                                                const CaseDefinition& definition,
                                                const CaseVariant& variant,
                                                const RunOptions& options,
                                                Emitter& emit,
                                                bool& quarantine,
                                                ProviderStorage* provider,
                                                int condition) {
      HarnessLifetime lifetime(type, definition, variant, options, quarantine, provider);
      Harness& harness = lifetime.get();
      harness.signal_domain = std::make_unique<SignalDomainProbe>();
      SignalDomainProbe& probe = *harness.signal_domain;
      probe.condition = condition;
      const SignalVariantEvidenceV1& entry = signal_entry(definition, variant);
      harness.signal_baseline = condition < 0;
      SignalDomainOutcome outcome;
      emit.variant = &variant;

      // Runs a reporting call; a failure is latched in its slot and rethrown.
      const auto report = [&](auto&& call) {
        try {
          call();
        } catch (const Problem& problem) {
          if (problem.status.code == StatusCode::cuda_error) {
            harness.fail_completion(problem.status);
            if (is_ok(probe.status[kTransferSlot])) probe.status[kTransferSlot] = problem.status;
          } else {
            probe.status[kReportSlot] = problem.status;
            probe.attempted |= 1u << kReportSlot;
          }
          throw;
        }
      };
      const auto close = [&] {
        if (probe.attempted & (1u << kCloseSlot)) return;
        probe.status[kCloseSlot] = lifetime.close();
        probe.attempted |= 1u << kCloseSlot;
        if (!is_ok(harness.completion_status))
          report([&] {
            emit.grade(CheckId::ownership,
                       "ownership.signal_domain_unproven_completion",
                       false,
                       harness.completion_status,
                       static_cast<double>(harness.completion_status.code),
                       0,
                       "first uncertainty retains the entire supplemental Harness and provider");
          });
      };
      try {
        // Setup: create the subject, load inputs and poison the destination.
        harness.create(registry);
        domain_bindings(harness);
        harness.load_inputs();
        domain_checked(harness, harness.wait(harness.producer, "signal.domain.inputs"), true);
        for (const MessageView& input : harness.input_views)
          if (input.owner.state) {
            domain_checked(harness,
                           input.owner.wait_ready(input.owner.state, harness.stream.handle()),
                           true);
            domain_checked(harness,
                           input.owner.record_use(input.owner.state, harness.stream.handle()),
                           true);
          }
        require(guard_signal_inputs(harness), "Domain known input backing changed before method");
        const PulseBlock& pulse =
            *reinterpret_cast<const PulseBlock*>(harness.input[0].bytes.data());
        need(validate(pulse));
        TensorView& destination = harness.output_views[0];
        domain_checked(harness,
                       cuda_status(cudaMemsetAsync(destination.data,
                                                   0x7f,
                                                   harness.output[0].tensors[0].layout().bytes,
                                                   harness.stream.handle())),
                       true);

        // The paired Signal input is the fixture's own.
        const std::size_t signal_port = 1;
        std::memcpy(&probe.paired, harness.input[signal_port].bytes.data(), sizeof(probe.paired));
        need(validate(probe.paired));

        if (condition >= 0) {
          // Change exactly one field of a still-legal pair, then prove only
          // that field differs.
          const SignalBlockHeader unchanged = probe.paired.header;
          if (condition == 0) {
            probe.paired.header.domain = Domain::dechirped;
            probe.paired.header.axis0 = 0;
            probe.paired.header.axis_step = 0.5e-6;
            probe.paired.header.nesz_m2 = std::numeric_limits<double>::quiet_NaN();
          } else if (condition == 1)
            ++probe.paired.header.block_index;
          else
            probe.paired.header.receiver_id = 8;
          const TensorView capacity = domain_tensor_view(harness.input[signal_port].tensors[0]);
          require(domain_view(probe.paired.data, capacity),
                  "Domain paired input exceeds owned backing");
          need(validate(probe.paired));

          const SignalBlockHeader& bad = probe.paired.header;
          const bool wrong =
              condition == 0
                  ? bad.domain != unchanged.domain && bad.block_index == unchanged.block_index &&
                        bad.receiver_id == unchanged.receiver_id
              : condition == 1
                  ? bad.domain == unchanged.domain && bad.axis0 == unchanged.axis0 &&
                        bad.axis_step == unchanged.axis_step &&
                        bad.block_index != static_cast<std::uint64_t>(pulse.header.block_index) &&
                        bad.receiver_id == unchanged.receiver_id
                  : bad.domain == unchanged.domain && bad.axis0 == unchanged.axis0 &&
                        bad.axis_step == unchanged.axis_step &&
                        bad.block_index == unchanged.block_index &&
                        bad.receiver_id != pulse.header.receiver_id;
          require(wrong, "Domain fixture did not create exactly the selected wrong pair");
        }

        // Call the subject directly.
        if (entry.mode == SignalEvidenceMode::effect) {
          probe.result = {};
          probe.result.data = condition < 0 && entry.alias == SignalAliasPolicy::post_apply_signal
                                  ? probe.paired.data
                                  : destination;
          const Status target_status =
              domain_method(harness,
                            kTargetSlot,
                            dynamic_cast<IReceiverEffect*>(harness.model.object)
                                ->apply(pulse, probe.paired, probe.result, harness.context.exec));
          if (condition < 0) domain_checked(harness, target_status);
        } else {
          harness.input_views[1].data = &probe.paired;
          // domain_method records the status in the probe; it is graded below.
          static_cast<void>(domain_method(
              harness,
              kTargetSlot,
              harness.stage.object->execute(harness.context, harness.inputs, harness.publisher)));
        }
        if (!is_ok(harness.completion_status)) need(harness.completion_status);
        domain_checked(harness,
                       harness.wait(harness.stream, "signal.domain.method_complete"),
                       true);

        bool qualified = true;
        if (condition < 0) {
          // Positive probe: grade legality, then copy outputs and replay
          // the ordinary references.
          const bool input_alias =
              entry.alias == SignalAliasPolicy::post_apply_signal &&
              domain_view(probe.result.data,
                          domain_tensor_view(harness.input[signal_port].tensors[0]));
          require(domain_view(probe.result.data, destination) || input_alias,
                  "Domain actual returned view changed known backing");
          const Status legal = validate(probe.result);
          report([&] {
            emit.grade(CheckId::domain,
                       "domain.signal_actual_output_legality",
                       is_ok(legal),
                       legal,
                       is_ok(legal) ? 0 : 1,
                       0,
                       "actual returned Signal fields satisfy public legality; no cal/NESZ default "
                       "equality");
          });
          // A failed legal header must not prevent the independent IQ sensitivity control.
          qualified &= is_ok(legal);
          if (probe.result.data.data != destination.data)
            domain_checked(harness,
                           cuda_status(cudaMemcpyAsync(destination.data,
                                                       probe.result.data.data,
                                                       harness.output[0].tensors[0].layout().bytes,
                                                       cudaMemcpyDeviceToDevice,
                                                       harness.stream.handle())),
                           true);
          domain_pack_metadata(harness);
          for (std::size_t tensor_index = 0; tensor_index < harness.output[0].tensors.size();
               ++tensor_index) {
            const Tensor& actual = harness.output[0].tensors[tensor_index];
            Tensor& copied = harness.output[0].copies[tensor_index];
            if (actual.device() == Device::cuda)
              domain_checked(harness,
                             cuda_status(cudaMemcpyAsync(copied.data(),
                                                         actual.data(),
                                                         actual.layout().bytes,
                                                         cudaMemcpyDeviceToHost,
                                                         harness.stream.handle())),
                             true);
            else
              std::memcpy(copied.data(), actual.data(), actual.layout().bytes);
          }
          domain_checked(harness, harness.wait(harness.stream, "signal.domain.outputs"), true);
          report([&] {
            const bool referenced =
                grade_outputs(harness, emit, CheckId::domain, "domain.signal_direct_reference");
            qualified &= referenced;
            SignalFacts observed = observe_signal_inputs(harness, emit, qualified);
            observed.observed = referenced;
            qualified &= observed.observed && observed.source && observed.complete;
          });
        } else {
          // Rejection probe: the target call must fail cleanly.
          const Status target = probe.status[kTargetSlot];
          const bool allowed = ((probe.attempted & (1u << kTargetSlot)) != 0u) &&
                               (target.code == StatusCode::invalid_argument ||
                                target.code == StatusCode::not_supported);
          qualified &= allowed;
          report([&] {
            emit.grade(CheckId::domain,
                       "domain.signal_valid_backing_rejection",
                       allowed,
                       target,
                       static_cast<double>(target.code),
                       0,
                       "actual valid-backed target rejects the declared wrong pair with "
                       "invalid_argument or not_supported");
          });
          if (entry.mode == SignalEvidenceMode::receive_stage) {
            const bool clean = domain_unpublished(harness);
            qualified &= clean;
            report([&] {
              emit.grade(
                  CheckId::ownership,
                  "ownership.signal_domain_no_publication",
                  clean,
                  clean ? success() : invalid("actual rejected receive attempted publication"),
                  clean ? 0 : 1,
                  0,
                  "all actual publisher/store/view/owner fields remain unpublished");
            });
          }
          // Diagnostics use only owned capacities, never a failed returned output view.
          Tensor& source_copy = harness.input[signal_port].sources[0];
          Tensor& source = harness.input[signal_port].tensors[0];
          domain_checked(harness,
                         cuda_status(cudaMemcpyAsync(source_copy.data(),
                                                     source.data(),
                                                     source.layout().bytes,
                                                     cudaMemcpyDeviceToHost,
                                                     harness.stream.handle())),
                         true);
          domain_checked(harness,
                         cuda_status(cudaMemcpyAsync(harness.output[0].copies[0].data(),
                                                     destination.data,
                                                     harness.output[0].tensors[0].layout().bytes,
                                                     cudaMemcpyDeviceToHost,
                                                     harness.stream.handle())),
                         true);
          domain_checked(harness,
                         harness.wait(harness.stream, "signal.domain.rejection_readback"),
                         true);
        }

        // Any failed resource row disqualifies the probe.
        const std::size_t failed_before_resources = emit.totals.failed;
        report([&] { grade_prepared_resources(harness, emit); });
        qualified &= emit.totals.failed == failed_before_resources;
        close();
        qualified &= harness.closed && !quarantine && is_ok(harness.completion_status) &&
                     is_ok(probe.status[kReportSlot]);
        if (condition < 0) qualified &= is_ok(probe.status[kCloseSlot]);

        report([&] {
          if (probe.attempted & (1u << kTargetSlot))
            emit.emit(CheckId::domain,
                      "domain.signal_method_status",
                      EvidenceState::passed,
                      probe.status[kTargetSlot],
                      static_cast<double>(kTargetSlot),
                      static_cast<double>(condition),
                      "raw attempted method status; target and cleanup are distinct",
                      "diagnostic only; no assumed cleanup status",
                      false);
          emit.emit(CheckId::domain,
                    "domain.signal_method_masks",
                    EvidenceState::passed,
                    probe.status[kFirstFailureSlot],
                    static_cast<double>(probe.attempted & 31u),
                    static_cast<double>(probe.completed & 31u),
                    "measured=attempted target bit (3); expected=OK bits",
                    "diagnostic only; default OK slots are not attempted calls",
                    false);
          emit.emit(CheckId::ownership,
                    "ownership.signal_domain_finish_status",
                    EvidenceState::passed,
                    harness.finish_status,
                    static_cast<double>(harness.finish_status.code),
                    0,
                    "raw actual finish status after proved completion",
                    "no rejection finish enum assumed",
                    false);
          emit.emit(CheckId::ownership,
                    "ownership.signal_domain_close_status",
                    EvidenceState::passed,
                    probe.status[kCloseSlot],
                    static_cast<double>(probe.status[kCloseSlot].code),
                    0,
                    "raw safe close status separate from target",
                    "no rejection cleanup enum assumed",
                    false);
        });
        outcome.qualified = qualified;
      } catch (const Problem& problem) {
        if (problem.status.code == StatusCode::cuda_error) harness.fail_completion(problem.status);
        close();
        report([&] {
          emit.grade(CheckId::domain,
                     "domain.signal_probe_failure",
                     false,
                     problem.status,
                     static_cast<double>(problem.status.code),
                     0,
                     "fresh actual probe, valid backing, independent evidence and safe completion "
                     "are required");
        });
      } catch (...) {
        close();
        report([&] {
          emit.grade(CheckId::domain,
                     "domain.signal_probe_failure",
                     false,
                     failure(StatusCode::internal, "Domain caller exception"),
                     1,
                     0,
                     "caller exceptions cannot qualify a Domain probe");
        });
      }

      outcome.attempted = probe.attempted;
      outcome.completed = probe.completed;
      for (unsigned i = 0; i < 9; ++i) outcome.codes[i] = probe.status[i].code;
      return outcome;
    }
  }  // namespace

  // Runs the positive probes for every variant, then the rejection probes on
  // one base variant. Only a known profile whose original source and time
  // evidence passed is probed.
  void grade_signal_domain(Registry& registry,
                           const RegisteredType& type,
                           const CaseDefinition& definition,
                           const RunOptions& options,
                           Emitter& emit,
                           bool& quarantine,
                           ProviderStorage* provider,
                           SignalCompletion prerequisite,
                           const std::array<SignalFacts, 5>& original,
                           bool original_passed) {
    bool positive = false, rejected = false;
    const bool known = signal_domain_profile(type, definition);
    if (known && original_passed && prerequisite.source && prerequisite.time && !quarantine) {
      SignalDomainFacts facts;
      facts.prerequisite = prerequisite;
      const SignalEvidenceV1& record = signal_record(definition);
      positive = true;
      for (std::size_t variant_index = 0; variant_index < record.variant_count && !quarantine;
           ++variant_index) {
        // The receive stage already ran through the ordinary variant.
        if (record.variants[variant_index].mode == SignalEvidenceMode::receive_stage)
          facts.positive[variant_index].qualified = original[variant_index].observed &&
                                                    original[variant_index].source &&
                                                    original[variant_index].complete;
        else
          facts.positive[variant_index] =
              run_signal_domain_probe(registry,
                                      type,
                                      definition,
                                      definition.variants[variant_index],
                                      options,
                                      emit,
                                      quarantine,
                                      provider,
                                      -1);
        positive &= facts.positive[variant_index].qualified;
        if (!facts.positive[variant_index].qualified) break;
      }

      // Base: a four-window variant with no epoch peer and const inputs.
      std::size_t base = record.variant_count;
      for (std::size_t variant_index = 0; variant_index < record.variant_count; ++variant_index) {
        const SignalVariantEvidenceV1& evidence = record.variants[variant_index];
        if (definition.variants[variant_index].header.window_count == 4 &&
            evidence.epoch_peer == kNoSignalEvidenceIndex &&
            evidence.alias == SignalAliasPolicy::const_inputs) {
          base = variant_index;
          break;
        }
      }
      rejected = positive && base != record.variant_count && !quarantine;
      if (rejected) {
        for (unsigned condition = 0; condition < 3 && !quarantine; ++condition) {
          facts.rejected[condition] = run_signal_domain_probe(registry,
                                                              type,
                                                              definition,
                                                              definition.variants[base],
                                                              options,
                                                              emit,
                                                              quarantine,
                                                              provider,
                                                              static_cast<int>(condition));
          rejected &= facts.rejected[condition].qualified;
        }
      }
    }

    if (positive && rejected && !quarantine)
      emit.grade(CheckId::domain,
                 "domain.signal_complete",
                 true,
                 success(),
                 1,
                 1,
                 "all original source/time/full references, actual output legality and every "
                 "profile pair rejection pass");
    else {
      if (!rejected)
        emit.pending(CheckId::domain,
                     "domain.signal_valid_backing_rejection_pending",
                     "successful metadata/IQ does not prove the separately required "
                     "valid-backing rejection experiment");
      if (!positive)
        emit.pending(CheckId::domain,
                     "domain.signal_output_contract_pending",
                     known ? "actual returned output legality and complete independent replay "
                             "remain required"
                           : "output calibration/NESZ equality and unapproved receive rejection "
                             "statuses have no added contract");
    }
  }
}  // namespace curf::testing::detail
