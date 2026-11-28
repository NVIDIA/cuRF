// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Helpers of the object checks (objects_test.cpp):
//   - ObjectsRun: curf.terrain.clutter over a crafted scene, as the mechanism harness
//     (mechanism_support.hpp: PluginModels, CraftedScene, test timeline, waveform and platform,
//     TestSink, Block, Series) runs it, with its repeated `objects` slot bound to
//     curf.terrain.placement models of the same surface. Slots are found by name in
//     the registration;
//   - the end-to-end scene: one pipeline YAML (schedule and two scatter stages) composed with
//     curf::Composition from the built simulation, terrain and complex-scene plug-ins, and
//     the published carriers read back from the device.
// One GPU, through the caller's CUDA_VISIBLE_DEVICES. Expected values never come from the
// plug-ins.

#pragma once

#include <cuda_runtime.h>

#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <curf/core/constants.hpp>
#include <curf/simulator/runtime/composer.hpp>
#include <curf/simulator/runtime/executor.hpp>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "mechanism_support.hpp"
#include "placement_support.hpp"

namespace terrain_test::objects {

  namespace mech = terrain_test::mechanism;
  namespace pl = terrain_test::placement;

  inline std::string simulation_plugin_path;     // argv[3]
  inline std::string complex_scene_plugin_path;  // argv[4]; "none" when not built

  inline constexpr char kObjectsSlotName[] = "objects";
  inline constexpr char kMeshesSlotName[] = "meshes";

  // ---- The clutter mechanism with placements in its objects slot ----

  class ObjectsRun {
   public:
    // Write and import the scene; create and prepare the surface.
    bool make_surface(CheckLog& log,
                      mech::Runtime& runtime,
                      const mech::PluginModels& plugin,
                      const std::filesystem::path& directory,
                      const mech::CraftedScene& scene,
                      const mech::Setup& setup = {}) {
      runtime_ = &runtime;
      timeline_ = std::make_unique<mech::TestTimeline>(setup.timeline);
      waveform_ = std::make_unique<mech::TestWaveform>(setup.pulse_s, setup.bandwidth_hz);
      if (setup.platform) {
        platform_ =
            std::make_unique<mech::TestPlatform>(setup.platform->first, setup.platform->second);
      }
      max_rows_ = setup.max_rows;
      if (!mech::write_scene(log, directory, scene)) return false;
      const CreateOutcome surface =
          plugin.create(mech::kSurfaceName, mech::surface_yaml(scene, directory), surface_);
      if (!surface.created()) return log.is_true("create the surface", false, surface.detail());
      return quiet_status_ok(
                 log,
                 "prepare the surface",
                 surface_.handle.object->prepare(runtime.run_context(&scene_.snapshot))) &&
             cuda_ok(log,
                     "synchronize after the surface prepare",
                     cudaStreamSynchronize(runtime.stream()));
    }

    // A placement bound to `terrain` (default: this run's surface) and prepared.
    curf::Status add_placement(const mech::PluginModels& plugin,
                               const pl::PlacementSpec& spec,
                               curf::IModel* terrain = nullptr) {
      auto placement = std::make_unique<pl::Placement>();
      const CreateOutcome made = placement->create(plugin, pl::placement_yaml(spec));
      if (!made.created()) {
        return curf::failure(curf::StatusCode::invalid_argument, "create the placement");
      }
      curf::Status status = placement->bind({terrain != nullptr ? terrain : surface()});
      if (curf::is_ok(status))
        status = placement->model()->prepare(runtime_->run_context(&scene_.snapshot));
      placements_.push_back(std::move(placement));
      return status;
    }

    bool make_clutter(CheckLog& log,
                      const mech::PluginModels& plugin,
                      const mech::MechanismConfig& config) {
      mech::MechanismConfig sized = config;
      if (!sized.max_block_rows) sized.max_block_rows = max_rows_;
      const CreateOutcome made =
          plugin.create(mech::kClutterModelName, mech::clutter_yaml(sized), mechanism_);
      if (!made.created()) return log.is_true("create the mechanism", false, made.detail());
      scatter_ = dynamic_cast<curf::IScatteringMechanism*>(mechanism_.handle.object);
      binder_ = dynamic_cast<curf::IModelBinder*>(mechanism_.handle.object);
      registration_ = plugin.registration(mech::kClutterModelName);
      return log.is_true("the mechanism is an IScatteringMechanism and an IModelBinder",
                         scatter_ && binder_);
    }

    // Bind terrain, timeline, waveform, the platform when set, `objects` (in order) to the
    // objects slot and `meshes` to the meshes slot; every slot is found by its name.
    curf::Status bind(const std::vector<curf::IModel*>& objects,
                      curf::IModel* terrain = nullptr,
                      const std::vector<curf::IModel*>& meshes = {}) {
      bindings_.clear();
      const auto slot = [&](const char* name) { return pl::slot_index(registration_, name); };
      const std::int32_t terrain_slot = slot("terrain"), timeline_slot = slot("timeline"),
                         waveform_slot = slot("waveform"), platform_slot = slot("platform"),
                         objects_slot = slot(kObjectsSlotName);
      if (terrain_slot < 0 || timeline_slot < 0 || waveform_slot < 0 || objects_slot < 0) {
        return curf::failure(curf::StatusCode::internal,
                             "a clutter slot is missing from the registration");
      }
      const auto add = [&](std::int32_t index, curf::IModel* model) {
        bindings_.push_back({static_cast<std::uint32_t>(index), model});
      };
      add(terrain_slot, terrain != nullptr ? terrain : surface());
      add(timeline_slot, timeline_.get());
      add(waveform_slot, waveform_.get());
      if (platform_ && platform_slot >= 0) add(platform_slot, platform_.get());
      for (curf::IModel* object : objects) add(objects_slot, object);
      if (!meshes.empty()) {
        const std::int32_t meshes_slot = slot(kMeshesSlotName);
        if (meshes_slot < 0) {
          return curf::failure(curf::StatusCode::internal, "the clutter registers no meshes slot");
        }
        for (curf::IModel* mesh : meshes) add(meshes_slot, mesh);
      }
      curf::ModelBindings bindings;
      bindings.data = bindings_.data();
      bindings.count = bindings_.size();
      return binder_->bind(bindings);
    }

    curf::Status prepare_clutter() {
      curf::Status status = scatter_->capacity(capacity_);
      if (curf::is_ok(status)) status = scatter_->prepare(runtime_->run_context(&scene_.snapshot));
      if (curf::is_ok(status) && cudaStreamSynchronize(runtime_->stream()) != cudaSuccess) {
        status =
            curf::failure(curf::StatusCode::cuda_error, "synchronize after the mechanism prepare");
      }
      return status;
    }

    // Called after the placements: appends the models to bind in the meshes slot.
    using MeshHook = std::function<bool(ObjectsRun&, std::vector<curf::IModel*>&)>;

    // The whole start: surface, placements (each bound to the surface), the meshes of `meshes`
    // when given, clutter bound with the placements and meshes, prepared, and the sink sized.
    bool start(CheckLog& log,
               mech::Runtime& runtime,
               const mech::PluginModels& plugin,
               const std::filesystem::path& directory,
               const mech::CraftedScene& scene,
               const mech::MechanismConfig& config,
               const std::vector<pl::PlacementSpec>& objects,
               const mech::Setup& setup = {},
               const MeshHook& meshes = {}) {
      if (!make_surface(log, runtime, plugin, directory, scene, setup)) return false;
      std::vector<curf::IModel*> bound;
      for (const pl::PlacementSpec& spec : objects) {
        if (!log.status_ok("place " + pl::placement_yaml(spec), add_placement(plugin, spec)))
          return false;
        bound.push_back(placements_.back()->model());
      }
      std::vector<curf::IModel*> mesh_models;
      if (meshes && !meshes(*this, mesh_models)) return false;
      return make_clutter(log, plugin, config) &&
             log.status_ok("bind the clutter", bind(bound, nullptr, mesh_models)) &&
             log.status_ok("prepare the clutter", prepare_clutter()) &&
             sink_.size(log,
                        max_rows_,
                        std::max<std::int64_t>(capacity_.carriers, 1),
                        std::max<std::int32_t>(capacity_.sub_batches, 1));
    }

    curf::Status evaluate(const mech::Block& block) {
      const curf::CollectionLookahead lookahead{block.pulse().header.epoch,
                                                block.pulse().header.epoch,
                                                nullptr,
                                                mech::kCollectionId};
      const curf::ExecCtx ctx = runtime_->context();
      curf::Status s = scatter_->prepare_collection(scene_.snapshot, lookahead, ctx);
      if (curf::is_ok(s)) s = scatter_->evaluate(block.pulse(), scene_.snapshot, sink_, ctx);
      return s;
    }

    // Evaluate one block of rows into `series` at row0 (as the mechanism harness's Run::run).
    bool run(CheckLog& log,
             const std::vector<mech::Row>& rows,
             std::int64_t block_index,
             std::size_t row0,
             mech::Series& series) {
      mech::Block block;
      if (!block.build(log, rows, block_index, runtime_->stream(), anchor)) return false;
      if (!sink_.poison(log)) return false;
      const curf::Status s = evaluate(block);
      if (!quiet_status_ok(log, "evaluate block " + std::to_string(block_index), s) ||
          !cuda_ok(log, "synchronize the block", cudaStreamSynchronize(runtime_->stream())))
        return false;
      return mech::download(log,
                            sink_,
                            row0,
                            static_cast<std::int64_t>(rows.size()),
                            runtime_->stream(),
                            series);
    }

    curf::IModel* surface() const { return surface_.handle.object; }
    curf::RunContext run_context() { return runtime_->run_context(&scene_.snapshot); }
    mech::TestSink& sink() { return sink_; }
    const pl::Placement& placement(std::size_t k) const { return *placements_[k]; }
    std::size_t placement_count() const { return placements_.size(); }
    const curf::ModelRegistration* registration() const { return registration_; }
    mech::TestPlatform* platform() const { return platform_.get(); }

    mech::Vec3 anchor{};

   private:
    mech::Runtime* runtime_ = nullptr;
    mech::Scene scene_;
    std::unique_ptr<mech::TestTimeline> timeline_;
    std::unique_ptr<mech::TestWaveform> waveform_;
    std::unique_ptr<mech::TestPlatform> platform_;
    std::int64_t max_rows_ = 16;
    CreatedModel surface_;  // declared first: destroyed after the placements and the mechanism
    std::vector<std::unique_ptr<pl::Placement>> placements_;
    CreatedModel mechanism_;
    curf::IScatteringMechanism* scatter_ = nullptr;
    curf::IModelBinder* binder_ = nullptr;
    const curf::ModelRegistration* registration_ = nullptr;
    std::vector<curf::ModelBinding> bindings_;
    curf::MechanismCapacity capacity_{};
    mech::TestSink sink_;
  };

  // Nonzero in either polarization in row r (absent counts as zero).
  inline bool lit(const mech::Carrier& c, std::size_t r) {
    return r < c.present.size() && c.present[r] &&
           (c.amplitude[r][0] != std::complex<float>(0.0F, 0.0F) ||
            c.amplitude[r][1] != std::complex<float>(0.0F, 0.0F));
  }

  inline bool same_bits(const mech::Pair& a, const mech::Pair& b) {
    return std::memcmp(&a, &b, sizeof(mech::Pair)) == 0;
  }

  // ---- The end-to-end scene: one composed pipeline ----

  inline curf::ParamString text_view(const std::string& s) { return {s.data(), s.size()}; }

  inline std::string indent(const std::string& text, int spaces) {
    std::string out;
    const std::string pad(static_cast<std::size_t>(spaces), ' ');
    std::size_t start = 0;
    while (start < text.size()) {
      const std::size_t end = text.find('\n', start);
      const std::string line =
          text.substr(start, end == std::string::npos ? std::string::npos : end - start);
      if (!line.empty()) out += pad + line + "\n";
      if (end == std::string::npos) break;
      start = end + 1;
    }
    return out;
  }

  // The scene geometry: an airborne X-band FD look along +y at
  // incidence 50 deg from 2000 m altitude, four pulses at 1 kHz flying along +x at 100 m/s,
  // two blocks of two pulses; polarized V/V isotropic antennas, vacuum.
  struct ScenePipeline {
    std::int64_t epoch_ns = 1300000000000000000;
    double altitude_m = 2000.0;
    double incidence_deg = 50.0;
    double speed_m_s = 100.0;
    double prf_hz = 1000.0;
    int pulses = 4;
    int pulses_per_block = 2;
    double carrier_hz = 9.65e9;
    int samples = 65;
    double step_hz = 2.34375e6;  // 64 steps: 150 MHz
    std::string surface_params;  // curf.terrain.surface params (YAML)
    std::string clutter_params;  // curf.terrain.clutter params (YAML)
    std::vector<pl::PlacementSpec> objects;
    std::vector<std::string> obj_paths;  // one OBJ per object
    std::vector<double> max_tile_m;      // PO tile bound per object
    std::vector<std::int64_t> mesh_ids;  // instance_id of each mesh's carriers

    double ground_range_m() const { return altitude_m * std::tan(incidence_deg * kPi / 180.0); }
    pl::Vec3 platform_start() const {
      return {-0.5 * (pulses - 1) / prf_hz * speed_m_s, -ground_range_m(), altitude_m};
    }
    pl::Vec3 platform_at(int pulse) const {
      const pl::Vec3 s = platform_start();
      return {s[0] + speed_m_s * pulse / prf_hz, s[1], s[2]};
    }
    // The SRP (scene origin) Doppler of pulse k in s/s, -2 v.(tx - srp)/|tx - srp|/c, at the
    // TX the timeline and the linear platform give (t = k (1/PRF), tx = start + v t in
    // binary64). Evaluated in extended precision and rounded once, as the scenario front end
    // does (radar.cpp srp_doppler), so it lies in the interval FD synthesis certifies.
    double srp_doppler(int pulse) const {
      const pl::Vec3 s = platform_start();
      const std::array<double, 3> v{speed_m_s, 0.0, 0.0};
      const double time_s = static_cast<double>(pulse) * (1 / prf_hz);
      long double dot = 0, norm_squared = 0;
      for (std::size_t i = 0; i < 3; ++i) {
        const double position_m = s[i] + v[i] * time_s;
        const long double offset_m = static_cast<long double>(position_m);
        dot += static_cast<long double>(v[i]) * offset_m;
        norm_squared += offset_m * offset_m;
      }
      const long double rate_mps = 2 * dot / std::sqrt(norm_squared);
      const double doppler = static_cast<double>(-rate_mps / curf::kSpeedOfLight);
      return doppler == 0 ? 0.0 : doppler;
    }
  };

  inline std::string scene_pipeline_yaml(const ScenePipeline& p) {
    std::string y = "curf:\n  schema: 1\nplugins: []\nmodels:\n";
    std::string ids;
    for (int k = 0; k < p.pulses; ++k)
      ids += std::string(k ? ", " : "") + std::to_string(7000000001LL + 11LL * k);
    const pl::Vec3 start = p.platform_start();
    y += "  timing:\n    type: curf.simulation.timeline\n    params:\n";
    y += "      domain: fd_stepped\n      collection_id: 282195190\n      first_window: 1000000\n";
    y += "      epoch_gps_ns: " + std::to_string(p.epoch_ns) + "\n";
    y += "      transmission_ids: [" + ids + "]\n";
    y += "      carrier_hz: " + yaml_real(p.carrier_hz) +
         "\n      peak_power_w: 1.0\n      tx_loss: 1.0\n";
    y += "      sample_count: " + std::to_string(p.samples) + "\n";
    y += "      axis0: " + yaml_real(p.carrier_hz - 0.5 * (p.samples - 1) * p.step_hz) + "\n";
    y += "      axis_step: " + yaml_real(p.step_hz) + "\n";
    y += "      receiver_id: 7\n      transmitter_id: 7\n      tx_phase_ref_id: 1\n      "
         "rx_phase_ref_id: 1\n";
    y += "      nominal_rx_jones: [[0.0, 0.0], [1.0, 0.0]]\n";
    std::string afdop;  // one per pulse: the platform moves
    for (int k = 0; k < p.pulses; ++k)
      afdop += std::string(k ? ", " : "") + yaml_real(p.srp_doppler(k));
    y += "      srp_scene_m: [[0.0, 0.0, 0.0]]\n      sar_afdop: [" + afdop + "]\n";
    y += "      sar_toa1_s: [-1.0e-06]\n      sar_toa2_s: [1.0e-06]\n";
    y += "      timing: {mode: fixed_prf, pulse_count: " + std::to_string(p.pulses) +
         ", start_time_s: 0.0, prf_hz: " + yaml_real(p.prf_hz) + "}\n";
    y += "  platform:\n    type: curf.simulation.platform.linear\n    params:\n      entity_id: "
         "7\n";
    y += "      reference_epoch_gps_ns: " + std::to_string(p.epoch_ns) + "\n";
    y += "      position_m: [" + yaml_real(start[0]) + ", " + yaml_real(start[1]) + ", " +
         yaml_real(start[2]) + "]\n";
    y += "      velocity_m_s: [" + yaml_real(p.speed_m_s) +
         ", 0.0, 0.0]\n      attitude: [1.0, 0.0, 0.0, 0.0]\n";
    y += "  waveform:\n    type: curf.simulation.waveform.pulsed\n    params: {family: lfm, "
         "duration: 1.0e-05, bandwidth: " +
         yaml_real(1.1 * (p.samples - 1) * p.step_hz) + ", phase_policy: reset}\n";
    for (const char* antenna : {"tx_antenna", "rx_antenna"}) {
      y += std::string("  ") + antenna +
           ":\n    type: curf.simulation.antenna.polarized\n    params: {family: isotropic, "
           "power_gain: 1.0, "
           "polarization: {kind: V}}\n";
    }
    y += "  propagation:\n    type: curf.simulation.propagation.vacuum\n    params: {}\n";
    y += "  surface:\n    type: curf.terrain.surface\n    params:\n" + indent(p.surface_params, 6);
    std::string objects;
    for (std::size_t k = 0; k < p.objects.size(); ++k) {
      const std::string place = "place_" + std::to_string(k);
      objects += std::string(k ? ", " : "") + place;
      y += "  " + place +
           ":\n    type: curf.terrain.placement\n    models: {terrain: surface}\n    params:\n" +
           indent(pl::placement_yaml(p.objects[k]), 6);
      y += "  mesh_" + std::to_string(k) +
           ":\n    type: curf.complex_scene.mesh\n    models: {kinematics: [" + place +
           "]}\n    params:\n      epoch_gps_ns: " + std::to_string(p.epoch_ns) +
           "\n      mesh: {obj: " + yaml_string(p.obj_paths[k]) +
           ", id: " + std::to_string(p.mesh_ids[k]) + "}\n";
      y += "  po_" + std::to_string(k) +
           ":\n    type: curf.complex_scene.po\n    models: {scene: mesh_" + std::to_string(k) +
           "}\n    params: {polarization: vv, max_tile_m: " + yaml_real(p.max_tile_m[k]) +
           ", shadowing: true}\n";
    }
    y += "  clutter:\n    type: curf.terrain.clutter\n    models:\n      terrain: surface\n     "
         " timeline: timing\n"
         "      waveform: waveform\n      platform: platform\n      objects: [" +
         objects + "]\n    params:\n" + indent(p.clutter_params, 6);
    std::string pos;
    for (std::size_t k = 0; k < p.objects.size(); ++k)
      pos += std::string(k ? ", " : "") + "po_" + std::to_string(k);
    const std::string scatter_models =
        "      tx_antenna: tx_antenna\n      rx_antenna: rx_antenna\n      propagation: "
        "propagation\n"
        "      timeline: timing\n";
    y += "stages:\n  schedule:\n    type: curf.simulation.stage.schedule\n    models: "
         "{timeline: timing, "
         "platform: platform}\n";
    y += "  terrain_scatter:\n    type: curf.simulation.stage.scatter\n    models:\n      "
         "mechanism: "
         "[clutter]\n" +
         scatter_models;
    y += "  objects_scatter:\n    type: curf.simulation.stage.scatter\n    models:\n      "
         "mechanism: [" +
         pos + "]\n" + scatter_models;
    y += "flows:\n- [schedule.pulse, terrain_scatter.pulse]\n- [schedule.pulse, "
         "objects_scatter.pulse]\n";
    y += "execution:\n  run_id: 997016044\n  devices: [0]\n  stream_capacity: 1\n";
    y += "  device_budget_bytes: 2147483648\n  pinned_budget_bytes: 268435456\n  "
         "host_budget_bytes: 268435456\n";
    y += "  work_limits: {max_carriers: 4000000, max_paths: 100000000, max_bytes: 2147483648}\n";
    y += "  rng: ['0xc5d8c32abc74eca3', '0xfbf577f43cf3541c']\n";
    y += "  outputs: [terrain_scatter.carrier, objects_scatter.carrier]\n  blocks:\n";
    for (int b = 0; b * p.pulses_per_block < p.pulses; ++b) {
      y += "  - {block_index: " + std::to_string(b) +
           ", window_begin: " + std::to_string(1000000 + b * p.pulses_per_block) +
           ", window_count: " + std::to_string(p.pulses_per_block) +
           ", epoch_gps_ns: " + std::to_string(p.epoch_ns) +
           ", scenario_id: 991, receiver_id: 7, presence: 1, scene_version: 17, provenance_hash: "
           "9007199254740993}\n";
    }
    y += "  truth_enabled: false\n  blocks_in_flight: 1\n";
    y += "  memory_plan: {pulses_per_block: " + std::to_string(p.pulses_per_block) +
         ", maximum_windows: " + std::to_string(p.pulses_per_block) + "}\n";
    return y;
  }

  // One published carrier row on the host: absolute positions (m) of the carriers whose
  // amplitude is nonzero, with their class labels when published (kHasLabels).
  struct PublishedRow {
    std::vector<pl::Vec3> position;
    std::vector<std::uint16_t> class_id;  // empty without labels
  };

  // Reads a projected carrier batch (layout per_tx or static_c; positions f64 or f32).
  inline bool read_published(CheckLog& log,
                             const curf::CarrierBatch& batch,
                             std::vector<PublishedRow>& rows) {
    const curf::CarrierBatchHeader& h = batch.header;
    const curf::CarrierArrays& a = batch.arrays;
    if (h.layout == curf::CarrierLayout::per_tx_channel) {
      return log.is_true("published carriers in layout per_tx or static_c", false);
    }
    const std::size_t t_count = static_cast<std::size_t>(std::max(h.n_tx, 1));
    const std::size_t c = static_cast<std::size_t>(std::max(h.n_carriers, 0));
    const bool per_tx = h.layout == curf::CarrierLayout::per_tx;
    const std::size_t pos_rows = per_tx ? t_count : 1;
    std::size_t amp_elements = 1;
    for (int k = 0; k < a.amplitude.rank; ++k)
      amp_elements *= static_cast<std::size_t>(a.amplitude.shape[k]);
    const std::size_t per_carrier = (pos_rows * c) == 0 ? 0 : amp_elements / (pos_rows * c);
    if (cudaDeviceSynchronize() != cudaSuccess)
      return log.is_true("synchronize before reading carriers", false);
    std::vector<double> anchor(a.anchor.rank == 2 ? 3 * t_count : 3);
    std::vector<curf::c64> amplitude(amp_elements);
    std::vector<double> position(3 * pos_rows * c);
    const bool f64_positions = a.entry_pos.dtype == curf::DType::f64;
    bool ok = cudaMemcpy(anchor.data(),
                         a.anchor.data,
                         anchor.size() * sizeof(double),
                         cudaMemcpyDeviceToHost) == cudaSuccess &&
              cudaMemcpy(amplitude.data(),
                         a.amplitude.data,
                         amp_elements * sizeof(curf::c64),
                         cudaMemcpyDeviceToHost) == cudaSuccess;
    if (f64_positions) {
      std::vector<double> raw(3 * pos_rows * c);
      ok = ok && cudaMemcpy(raw.data(),
                            a.entry_pos.data,
                            raw.size() * sizeof(double),
                            cudaMemcpyDeviceToHost) == cudaSuccess;
      for (std::size_t k = 0; k < raw.size(); ++k) position[k] = raw[k];
    } else {
      std::vector<float> raw(3 * pos_rows * c);
      ok = ok && cudaMemcpy(raw.data(),
                            a.entry_pos.data,
                            raw.size() * sizeof(float),
                            cudaMemcpyDeviceToHost) == cudaSuccess;
      for (std::size_t k = 0; k < raw.size(); ++k) position[k] = raw[k];
    }
    std::vector<std::uint16_t> labels;
    if ((h.presence & curf::kHasLabels) != 0 && a.class_id.data != nullptr) {
      labels.resize(c);
      ok = ok && cudaMemcpy(labels.data(),
                            a.class_id.data,
                            c * sizeof(std::uint16_t),
                            cudaMemcpyDeviceToHost) == cudaSuccess;
    }
    if (!log.is_true("copy the published carriers", ok)) return false;
    rows.assign(t_count, {});
    for (std::size_t t = 0; t < t_count; ++t) {
      const std::size_t prow = per_tx ? t : 0;
      const std::size_t arow = a.anchor.rank == 2 ? t : 0;
      for (std::size_t k = 0; k < c; ++k) {
        bool nonzero = false;
        for (std::size_t q = 0; q < per_carrier; ++q) {
          const curf::c64 v = amplitude[(prow * c + k) * per_carrier + q];
          nonzero = nonzero || v != curf::c64(0.0F, 0.0F);
        }
        if (!nonzero) continue;
        const double* p = &position[3 * (prow * c + k)];
        rows[t].position.push_back(
            {anchor[3 * arow] + p[0], anchor[3 * arow + 1] + p[1], anchor[3 * arow + 2] + p[2]});
        if (!labels.empty()) rows[t].class_id.push_back(labels[k]);
      }
    }
    return true;
  }

  // Composes, prepares and runs every block of `yaml`; reads each listed stage's carriers per
  // block (rows appended in block order). On a refusal `stage` names the step.
  struct ComposedRun {
    std::vector<std::vector<PublishedRow>> carriers;  // per output stage, per TX row
    std::string stage;
    std::string message;
  };

  inline bool compose_and_run(CheckLog& log,
                              const std::string& yaml,
                              const std::vector<std::string>& plugins,
                              const std::vector<std::string>& stages,
                              ComposedRun& out,
                              bool quiet = false) {
    curf::Composition composition;
    curf::config::Error error{};
    const auto fail = [&](const char* step, const curf::Status& status) {
      out.stage = step;
      out.message = std::string(error.path) + " " + error.message + " " +
                    (status.message ? status.message : "");
      return quiet ? false : log.is_true(std::string("composition: ") + step, false, out.message);
    };
    for (const std::string& plugin : plugins) {
      const curf::Status loaded = composition.load_plugin({plugin.c_str()}, error);
      if (!curf::is_ok(loaded)) return fail("load_plugin", loaded);
    }
    curf::Status status = composition.configure_yaml(text_view(yaml), nullptr, 0, error);
    if (!curf::is_ok(status)) return fail("configure", status);
    status = composition.prepare(error);
    if (!curf::is_ok(status)) return fail("prepare", status);
    out.carriers.assign(stages.size(), {});
    for (std::size_t i = 0; i < composition.block_count(); ++i) {
      curf::BlockHeader header{};
      status = composition.block_at(i, header);
      if (!curf::is_ok(status)) return fail("block_at", status);
      curf::StepResult result = composition.step(header);
      const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(600);
      while (result.state != curf::StepState::completed &&
             result.state != curf::StepState::failed) {
        if (std::chrono::steady_clock::now() > deadline)
          return fail("step (timeout)", result.status);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        result = result.state == curf::StepState::back_pressure ? composition.step(header)
                                                                : composition.poll();
      }
      if (result.state != curf::StepState::completed) return fail("step", result.status);
      for (std::size_t s = 0; s < stages.size(); ++s) {
        curf::OutputLease lease;
        const std::string port = "carrier";
        status = composition.output(text_view(stages[s]), text_view(port), lease);
        if (!curf::is_ok(status)) return fail("output", status);
        std::vector<PublishedRow> rows;
        if (!read_published(log, *static_cast<const curf::CarrierBatch*>(lease.view().data), rows))
          return false;
        out.carriers[s].insert(out.carriers[s].end(), rows.begin(), rows.end());
      }
    }
    status = composition.drain();
    if (!curf::is_ok(status)) return fail("drain", status);
    out.stage = "ok";
    return true;
  }

}  // namespace terrain_test::objects
