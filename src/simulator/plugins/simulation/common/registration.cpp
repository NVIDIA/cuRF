// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Registers every simulation model and stage with the runtime registry.
 *
 * Physical scene models come first, then radio and receiver models, the core
 * stages (the synthesize stage owns its synthesis engine), SAR imaging and
 * writers. Registration constructs no model and prepares no GPU resource; it
 * stops at the first registry error.
 */
#include <cstddef>
#include <curf/simulator/scene/models.hpp>

#include "common/models.hpp"
#include "radio/antenna.hpp"
#include "radio/seakeeping.hpp"

namespace curf::scene::detail {
  namespace {
    // The caller (Composition) already applied its document and node budget.
    // The default 65,536 nodes would add a second, smaller one: a timeline
    // lists two values per pulse, which stopped CPIs above about 32,000
    // pulses. A large finite cap still bounds a direct caller's validation.
    config::Limits parameter_limits() noexcept {
      config::Limits limits;
      limits.max_nodes = std::size_t{1} << 26;
      return limits;
    }
  }  // namespace

  // Each entry's kind indexes model_schema() and selects the constructor.
  // Construction exceptions become Status. Stops at the first registry failure;
  // earlier entries remain.
  Status register_models(Registry& registry) noexcept {
    struct Entry {
      std::size_t kind;
      ModelInfo info;
    };
    static const Entry entries[] = {
        {0, model_info("curf.simulation.timeline", "ITimeline")},
        {1, model_info("curf.simulation.platform.linear", "IKinematics")},
        {3, model_info("curf.simulation.waveform.pulsed", "IWaveform")},
        {27, model_info("curf.simulation.waveform.fmcw", "IWaveform")},
        {5, model_info("curf.simulation.antenna.isotropic", "IAntennaPattern")},
        {6, model_info("curf.simulation.propagation.vacuum", "IPropagation")},
        {7, model_info("curf.simulation.propagation.constant_loss", "IPropagation")},
        {11, model_info("curf.simulation.platform.sampled", "IKinematics")},
        {13, model_info("curf.simulation.platform.track", "IKinematics")},
        {28, model_info("curf.simulation.platform.oscillation", "IKinematics")},
        {14, model_info("curf.simulation.antenna.analytic", "IAntennaPattern")},
        {17, model_info("curf.simulation.receiver.thermal_noise", "IReceiverEffect")},
        {20, model_info("curf.simulation.receiver.gate", "IReceiverEffect")},
        {21, model_info("curf.simulation.receiver.phase_error", "IReceiverEffect")},
        {22, model_info("curf.simulation.receiver.gain", "IReceiverEffect")},
        {23, model_info("curf.simulation.receiver.iq_imbalance", "IReceiverEffect")},
        {24, model_info("curf.simulation.receiver.dc_offset", "IReceiverEffect")},
        {25, model_info("curf.simulation.receiver.correction", "IReceiverEffect")},
        {26, model_info("curf.simulation.receiver.blank", "IReceiverEffect")},
        {18, Points::metadata()}};

    for (const Entry& entry : entries) {
      ModelRegistration registration{
          entry.info,
          &model_schema(entry.kind),
          {const_cast<Entry*>(&entry),
           [](void* state, const Params& params, IModel*& out) noexcept {
             // out stays null unless a complete model is constructed.
             out = nullptr;
             const std::size_t kind = static_cast<Entry*>(state)->kind;
             config::Error error{};
             const Status status =
                 config::validate_params(model_schema(kind), params, error, parameter_limits());
             if (!is_ok(status)) return status;

             // guarded_setup turns std::bad_alloc from these allocations into out_of_memory.
             // NOLINTBEGIN(bugprone-unhandled-exception-at-new)
             return guarded_setup([&] {
               switch (kind) {
                 case 0:
                   out = new Timeline(params);
                   break;
                 case 1:
                   out = new Kinematics(params, KinematicsLaw::linear);
                   break;
                 case 3:
                   out = new Waveform(params);
                   break;
                 case 27:
                   out = new FmcwWaveform(params);
                   break;
                 case 5:
                 case 14:
                   out = new Antenna(params, kind == 14);
                   break;
                 case 6:
                 case 7:
                   out = new Propagation(params, kind == 7);
                   break;
                 case 17:
                   out = new ThermalNoise(params);
                   break;
                 case 20:
                   out = new ReceiveGate(params);
                   break;
                 case 21:
                   out = new PhaseError(params);
                   break;
                 case 22:
                   out = new GainError(params);
                   break;
                 case 23:
                   out = new IqImbalance(params);
                   break;
                 case 24:
                   out = new DcOffset(params);
                   break;
                 case 25:
                   out = new Correction(params);
                   break;
                 case 26:
                   out = new ReceiveBlank(params);
                   break;
                 case 11:
                   out = new SampledKinematics(params);
                   break;
                 case 13:
                   out = new TrackMotion(params);
                   break;
                 case 28:
                   out = new OscillationMotion(params);
                   break;
                 case 18:
                   out = new Points();
                   break;
                 default:
                   return invalid("unknown point model");
               }
               return success();
             });
             // NOLINTEND(bugprone-unhandled-exception-at-new)
           },
           delete_model},
          {}};
      // Points binds its scene and RCS models, a timeline its optional FMCW
      // waveform and an oscillation its base motion through their own slots.
      if (entry.kind == 18) {
        registration.models = Points::kSlots;
        registration.model_count = static_cast<std::int32_t>(std::size(Points::kSlots));
      } else if (entry.kind == 0) {
        registration.models = Timeline::kSlots;
        registration.model_count = static_cast<std::int32_t>(std::size(Timeline::kSlots));
      } else if (entry.kind == 28) {
        registration.models = OscillationMotion::kSlots;
        registration.model_count = static_cast<std::int32_t>(std::size(OscillationMotion::kSlots));
      }
      const Status status = registry.add_model(registration);
      if (!is_ok(status)) return status;
    }
    return success();
  }

  // Polarized and table antenna variants, registered separately from the
  // scalar antennas above.
  Status register_polarized_antenna(Registry& registry) noexcept {
    const ModelRegistration registration{
        model_info("curf.simulation.antenna.polarized", "IAntennaPattern"),
        &model_schema(15),
        {nullptr,
         [](void*, const Params& params, IModel*& out) noexcept {
           out = nullptr;
           config::Error error{};
           const Status status =
               config::validate_params(model_schema(15), params, error, parameter_limits());
           if (!is_ok(status)) return status;

           return create_model<Antenna>(out, params, true, true);
         },
         delete_model},
        {}};
    const Status status = registry.add_model(registration);
    if (!is_ok(status)) return status;

    const ModelRegistration table_registration{
        model_info("curf.simulation.antenna.table", "IAntennaPattern"),
        &model_schema(16),
        {nullptr,
         [](void*, const Params& params, IModel*& out) noexcept {
           out = nullptr;
           config::Error error{};
           const Status status =
               config::validate_params(model_schema(16), params, error, parameter_limits());
           if (!is_ok(status)) return status;

           return create_model<Antenna>(out, params, false, false, true);
         },
         delete_model},
        {}};
    return registry.add_model(table_registration);
  }

  Status register_schedule_stage(Registry&) noexcept;
  Status register_scatter_stage(Registry&) noexcept;
  Status register_synthesis_stage(Registry&) noexcept;
  Status register_receive_stage(Registry&) noexcept;

  // The four signal-generation stages, in dependency order.
  Status register_core_stages(Registry& registry) noexcept {
    Status status = register_schedule_stage(registry);
    if (is_ok(status)) status = register_scatter_stage(registry);
    if (is_ok(status)) status = register_synthesis_stage(registry);
    if (is_ok(status)) status = register_receive_stage(registry);
    return status;
  }
}  // namespace curf::scene::detail

namespace curf::scene {
  // Radio models, core stages, SAR processing and writers.
  Status register_signal_types(Registry& registry) noexcept {
    Status status = detail::register_models(registry);
    if (is_ok(status)) status = detail::register_core_stages(registry);
    if (is_ok(status)) status = detail::register_sar_reference_model(registry);
    if (is_ok(status)) status = detail::register_sar_processing_stage(registry);
    if (is_ok(status)) status = detail::register_block_writer(registry);
    if (is_ok(status)) status = detail::register_polarized_antenna(registry);
    if (is_ok(status)) status = detail::register_seakeeping_model(registry);
    return status;
  }

  Status register_point_scene_models(Registry&) noexcept;
  Status register_point_rcs_models(Registry&) noexcept;
  Status register_forward_scatter_rcs_model(Registry&) noexcept;
  Status register_array_models(Registry&) noexcept;

  Status register_types(Registry& registry) noexcept {
    Status status = register_point_scene_models(registry);
    if (is_ok(status)) status = register_point_rcs_models(registry);
    if (is_ok(status)) status = register_forward_scatter_rcs_model(registry);
    if (is_ok(status)) status = register_array_models(registry);
    if (is_ok(status)) status = register_signal_types(registry);
    return status;
  }
}  // namespace curf::scene
