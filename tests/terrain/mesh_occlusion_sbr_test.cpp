// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The terrain in scene_sbr compositions, composed in process from the built simulation, terrain
// and complex-scene plug-ins (as terrain.objects.scene):
// - other_terrain: scene_sbr refuses a mesh placed on another terrain than its surface;
// - ridge: a crest in front of a box hides it (the horizon reach of the static plan);
// - materials_chain: the terrain's materials reach scene_sbr in one call.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <curf/simulator/runtime/run_context.hpp>
#include <filesystem>
#include <iostream>
#include <limits>
#include <regex>
#include <set>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include "mesh_occlusion_checks.hpp"

namespace terrain_test::mesh_occlusion_checks {

  namespace {

    constexpr std::int64_t kEpochNs = 1300000000000000000;

    std::size_t count_of(const std::string& text, const std::string& needle) {
      std::size_t count = 0;
      for (std::size_t at = text.find(needle); at != std::string::npos;
           at = text.find(needle, at + needle.size()))
        ++count;
      return count;
    }

    // ======================================================================================
    // The scene_sbr compositions (other_terrain, ridge, materials_chain)
    // ======================================================================================

    struct SbrObject {
      pl::PlacementSpec spec;
      std::string terrain;  // the surface model its placement stands on
      std::string obj;
      std::int64_t mesh_id = 51;
    };

    // An X-band FD look along +y at incidence 50 deg from 2000 m (psi 40 deg), static radar,
    // pulses at 1 kHz in blocks of two; polarized V/V isotropic antennas, vacuum; one scatter
    // stage with curf.complex_scene.scene_sbr over the objects' meshes.
    struct SbrPipeline {
      double altitude_m = 2000.0;
      double incidence_deg = 50.0;
      int pulses = 4;
      int pulses_per_block = 2;
      double prf_hz = 1000.0;
      double carrier_hz = 9.65e9;
      int samples = 65;
      double step_hz = 2.34375e6;
      std::vector<std::pair<std::string, std::string>> surfaces;  // name, params
      std::vector<SbrObject> objects;
      std::string scene_surface;  // bound to scene_sbr's surface slot
      double max_tile_m = 0.1;
      int max_bounces = 2;

      double radar_y() const { return -altitude_m * std::tan(incidence_deg * kPi / 180.0); }
    };

    std::string sbr_pipeline_yaml(const SbrPipeline& p) {
      std::string y = "curf:\n  schema: 1\nplugins: []\nmodels:\n";
      std::string ids, afdop;
      for (int k = 0; k < p.pulses; ++k) {
        ids += std::string(k ? ", " : "") + std::to_string(7000000001LL + 11LL * k);
        afdop += std::string(k ? ", " : "") + "0.0";
      }
      y += "  timing:\n    type: curf.simulation.timeline\n    params:\n";
      y +=
          "      domain: fd_stepped\n      collection_id: 282195190\n      first_window: 1000000\n";
      y += "      epoch_gps_ns: " + std::to_string(kEpochNs) + "\n";
      y += "      transmission_ids: [" + ids + "]\n";
      y += "      carrier_hz: " + yaml_real(p.carrier_hz) +
           "\n      peak_power_w: 1.0\n      tx_loss: 1.0\n";
      y += "      sample_count: " + std::to_string(p.samples) + "\n";
      y += "      axis0: " + yaml_real(p.carrier_hz - 0.5 * (p.samples - 1) * p.step_hz) + "\n";
      y += "      axis_step: " + yaml_real(p.step_hz) + "\n";
      y += "      receiver_id: 7\n      transmitter_id: 7\n      tx_phase_ref_id: 1\n      "
           "rx_phase_ref_id: 1\n";
      y += "      nominal_rx_jones: [[0.0, 0.0], [1.0, 0.0]]\n";
      y += "      srp_scene_m: [[0.0, 0.0, 0.0]]\n      sar_afdop: [" + afdop + "]\n";
      y += "      sar_toa1_s: [-1.0e-06]\n      sar_toa2_s: [1.0e-06]\n";
      y += "      timing: {mode: fixed_prf, pulse_count: " + std::to_string(p.pulses) +
           ", start_time_s: 0.0, prf_hz: " + yaml_real(p.prf_hz) + "}\n";
      y += "  platform:\n    type: curf.simulation.platform.linear\n    params:\n"
           "      entity_id: 7\n";
      y += "      reference_epoch_gps_ns: " + std::to_string(kEpochNs) + "\n";
      y += "      position_m: [0.0, " + yaml_real(p.radar_y()) + ", " + yaml_real(p.altitude_m) +
           "]\n";
      y += "      velocity_m_s: [0.0, 0.0, 0.0]\n      attitude: [1.0, 0.0, 0.0, 0.0]\n";
      for (const char* antenna : {"tx_antenna", "rx_antenna"})
        y += std::string("  ") + antenna +
             ":\n    type: curf.simulation.antenna.polarized\n    params: {family: isotropic, "
             "power_gain: 1.0, "
             "polarization: {kind: V}}\n";
      y += "  propagation:\n    type: curf.simulation.propagation.vacuum\n    params: {}\n";
      for (const auto& [name, params] : p.surfaces)
        y += "  " + name + ":\n    type: curf.terrain.surface\n    params:\n" +
             ob::indent(params, 6);
      std::string meshes;
      for (std::size_t k = 0; k < p.objects.size(); ++k) {
        const SbrObject& o = p.objects[k];
        const std::string place = "place_" + std::to_string(k), mesh = "mesh_" + std::to_string(k);
        meshes += std::string(k ? ", " : "") + mesh;
        y += "  " + place +
             ":\n    type: curf.terrain.placement\n    models: {terrain: " + o.terrain +
             "}\n    params:\n" + ob::indent(pl::placement_yaml(o.spec), 6);
        y += "  " + mesh + ":\n    type: curf.complex_scene.mesh\n    models: {kinematics: [" +
             place + "]}\n    params:\n      epoch_gps_ns: " + std::to_string(kEpochNs) +
             "\n      mesh: {obj: " + yaml_string(o.obj) + ", id: " + std::to_string(o.mesh_id) +
             "}\n";
      }
      y += "  scene:\n    type: curf.complex_scene.scene_sbr\n    models:\n      meshes: [" +
           meshes + "]\n";
      if (!p.scene_surface.empty()) y += "      surface: " + p.scene_surface + "\n";
      y += "      timeline: timing\n      platform: platform\n";
      y += "    params: {polarization: vv, max_tile_m: " + yaml_real(p.max_tile_m) +
           ", max_bounces: " + std::to_string(p.max_bounces) +
           ", max_paths_per_row: 65536, diagnostics: true}\n";
      y += "stages:\n  schedule:\n    type: curf.simulation.stage.schedule\n    models: "
           "{timeline: timing, platform: platform}\n";
      y += "  objects_scatter:\n    type: curf.simulation.stage.scatter\n    models:\n      "
           "mechanism: [scene]\n"
           "      tx_antenna: tx_antenna\n      rx_antenna: rx_antenna\n      propagation: "
           "propagation\n"
           "      timeline: timing\n";
      y += "flows:\n- [schedule.pulse, objects_scatter.pulse]\n";
      y += "execution:\n  run_id: 997016044\n  devices: [0]\n  stream_capacity: 1\n";
      y += "  device_budget_bytes: 4294967296\n  pinned_budget_bytes: 268435456\n  "
           "host_budget_bytes: 1073741824\n";
      y += "  work_limits: {max_carriers: 4000000, max_paths: 100000000, max_bytes: 4294967296}\n";
      y += "  rng: ['0xc5d8c32abc74eca3', '0xfbf577f43cf3541c']\n";
      y += "  outputs: [objects_scatter.carrier]\n  blocks:\n";
      for (int b = 0; b * p.pulses_per_block < p.pulses; ++b)
        y += "  - {block_index: " + std::to_string(b) +
             ", window_begin: " + std::to_string(1000000 + b * p.pulses_per_block) +
             ", window_count: " + std::to_string(p.pulses_per_block) +
             ", epoch_gps_ns: " + std::to_string(kEpochNs) +
             ", scenario_id: 991, receiver_id: 7, presence: 1, scene_version: 17, provenance_hash: "
             "9007199254740993}\n";
      y += "  truth_enabled: false\n  blocks_in_flight: 1\n";
      y += "  memory_plan: {pulses_per_block: " + std::to_string(p.pulses_per_block) +
           ", maximum_windows: " + std::to_string(p.pulses_per_block) + "}\n";
      return y;
    }

    std::string run_context_yaml() {
      const std::string epoch = std::to_string(kEpochNs);
      return "{\"curf_run_context\": {\"schema\": 1}, \"run_id\": 997016044, \"device\": 0, "
             "\"scenario_id\": 991, \"scene_version\": 17, \"frame\": {\"crs\": \"\", "
             "\"reference_anchor\": "
             "[0, 0, 0], \"recenter_origin\": [0, 0, 0]}, \"clocks\": [{\"id\": 1, "
             "\"origin_gps_ns\": " +
             epoch + "}], \"phases\": [{\"id\": 1, \"clock_id\": 1, \"origin_gps_ns\": " + epoch +
             ", \"phase_cycles\": 0}]}\n";
    }

    // Every carrier of every published row: absolute position, the summed |amplitude| over the
    // polarization terms (exactly 0 when every term is 0), the amplitude bits and the labels.
    struct SbrRow {
      std::vector<std::array<double, 3>> position;
      std::vector<std::vector<curf::c64>> amplitude;
      std::vector<std::uint8_t> bounce;
    };

    struct SbrRun {
      bool prepared = false;
      curf::Status status{curf::StatusCode::ok, nullptr};
      std::string step;
      std::string message;
      std::string stderr_text;
      std::vector<SbrRow> rows;
    };

    bool read_rows(CheckLog& log, const curf::CarrierBatch& batch, std::vector<SbrRow>& rows) {
      const curf::CarrierBatchHeader& h = batch.header;
      const curf::CarrierArrays& a = batch.arrays;
      if (h.layout == curf::CarrierLayout::per_tx_channel)
        return log.is_true("published carriers in layout per_tx or static_c", false);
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
      std::vector<std::uint8_t> bounce(c, 0);
      bool ok = cudaMemcpy(anchor.data(),
                           a.anchor.data,
                           anchor.size() * sizeof(double),
                           cudaMemcpyDeviceToHost) == cudaSuccess &&
                (amp_elements == 0 || cudaMemcpy(amplitude.data(),
                                                 a.amplitude.data,
                                                 amp_elements * sizeof(curf::c64),
                                                 cudaMemcpyDeviceToHost) == cudaSuccess);
      if (a.entry_pos.dtype == curf::DType::f64) {
        std::vector<double> raw(3 * pos_rows * c);
        ok = ok && (raw.empty() || cudaMemcpy(raw.data(),
                                              a.entry_pos.data,
                                              raw.size() * sizeof(double),
                                              cudaMemcpyDeviceToHost) == cudaSuccess);
        for (std::size_t k = 0; k < raw.size(); ++k) position[k] = raw[k];
      } else {
        std::vector<float> raw(3 * pos_rows * c);
        ok = ok && (raw.empty() || cudaMemcpy(raw.data(),
                                              a.entry_pos.data,
                                              raw.size() * sizeof(float),
                                              cudaMemcpyDeviceToHost) == cudaSuccess);
        for (std::size_t k = 0; k < raw.size(); ++k) position[k] = raw[k];
      }
      if (a.bounce_order.data != nullptr && c > 0)
        ok = ok && cudaMemcpy(bounce.data(), a.bounce_order.data, c, cudaMemcpyDeviceToHost) ==
                       cudaSuccess;
      if (!log.is_true("copy the published carriers", ok)) return false;
      for (std::size_t t = 0; t < t_count; ++t) {
        SbrRow row;
        const std::size_t prow = per_tx ? t : 0;
        const std::size_t arow = a.anchor.rank == 2 ? t : 0;
        for (std::size_t k = 0; k < c; ++k) {
          const double* p = &position[3 * (prow * c + k)];
          row.position.push_back(
              {anchor[3 * arow] + p[0], anchor[3 * arow + 1] + p[1], anchor[3 * arow + 2] + p[2]});
          std::vector<curf::c64> terms(per_carrier);
          for (std::size_t q = 0; q < per_carrier; ++q)
            terms[q] = amplitude[(t * c + k) * per_carrier + q];
          row.amplitude.push_back(terms);
        }
        row.bounce = bounce;
        rows.push_back(std::move(row));
      }
      return true;
    }

    // Composes, prepares and runs `yaml`; a refusal at any step is recorded in run (not a check
    // failure), with the log captured from stderr.
    bool run_sbr(CheckLog& log, const std::string& yaml, SbrRun& run) {
      const std::vector<std::string> plugins{ob::simulation_plugin_path,
                                             plugin_path,
                                             ob::complex_scene_plugin_path};
      curf::config::Error error{};
      curf::RunContextOwner context;
      StderrCapture capture;
      if (!log.is_true("capture stderr", capture.begin())) return false;
      const auto stop = [&](const char* step, const curf::Status& status) {
        run.step = step;
        run.status = status;
        run.message = std::string(error.path) + " " + error.message + " " +
                      (status.message ? status.message : "");
        return false;
      };
      const auto finish = [&](bool completed) {
        run.stderr_text = capture.end();
        return completed;
      };
      curf::Status status =
          curf::RunContextOwner::from_yaml(ob::text_view(run_context_yaml()), context, error);
      if (!curf::is_ok(status)) return finish(stop("run context", status));
      curf::RunContext run_context{};
      status = context.context(run_context);
      if (!curf::is_ok(status)) return finish(stop("run context", status));
      bool completed = false;
      {
        curf::Composition composition;
        struct Cleanup {
          curf::Composition& composition;
          curf::RunContextOwner& context;
          bool finished = false;
          curf::Status close() {
            finished = true;
            curf::Status result = composition.drain();
            const curf::Status context_status = context.drain();
            return curf::is_ok(result) ? context_status : result;
          }
          ~Cleanup() {
            if (!finished) static_cast<void>(close());  // A destructor cannot report a failure.
          }
        } cleanup{composition, context};
        const auto body = [&]() {
          for (const std::string& path : plugins) {
            status = composition.load_plugin({path.c_str()}, error);
            if (!curf::is_ok(status)) return stop("load_plugin", status);
          }
          status = composition.configure_yaml(ob::text_view(yaml), nullptr, 0, error);
          if (!curf::is_ok(status)) return stop("configure", status);
          status = context.check_composition(composition, error);
          if (!curf::is_ok(status)) return stop("check_composition", status);
          status = composition.prepare(run_context, context.owner(), error);
          if (!curf::is_ok(status)) return stop("prepare", status);
          run.prepared = true;
          for (std::size_t i = 0; i < composition.block_count(); ++i) {
            curf::BlockHeader header{};
            status = composition.block_at(i, header);
            if (!curf::is_ok(status)) return stop("block_at", status);
            curf::StepResult result = composition.step(header);
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(900);
            while (result.state != curf::StepState::completed &&
                   result.state != curf::StepState::failed) {
              if (std::chrono::steady_clock::now() > deadline)
                return stop("step (timeout)", result.status);
              std::this_thread::sleep_for(std::chrono::milliseconds(1));
              result = result.state == curf::StepState::back_pressure ? composition.step(header)
                                                                      : composition.poll();
            }
            if (result.state != curf::StepState::completed) return stop("step", result.status);
            curf::OutputLease lease;
            status = composition.output(ob::text_view("objects_scatter"),
                                        ob::text_view("carrier"),
                                        lease);
            if (!curf::is_ok(status)) return stop("output", status);
            if (!read_rows(log,
                           *static_cast<const curf::CarrierBatch*>(lease.view().data),
                           run.rows))
              return stop("read", curf::failure(curf::StatusCode::internal, "read the carriers"));
          }
          status = cleanup.close();
          if (!curf::is_ok(status)) return stop("drain", status);
          return true;
        };
        completed = body();
      }
      if (completed) run.step = "ok";
      return finish(completed);
    }

    // The scene_sbr diagnostics record (the JSON after "complex_scene scene_sbr diagnostics ").
    std::string diagnostics_record(const std::string& text) {
      const std::string marker = "complex_scene scene_sbr diagnostics ";
      const std::size_t at = text.find(marker);
      if (at == std::string::npos) return "";
      const std::size_t end = text.find('\n', at);
      return text.substr(at + marker.size(),
                         end == std::string::npos ? std::string::npos : end - at - marker.size());
    }

    // Every number after "key": in the record (one per patch for the patch keys).
    std::vector<double> numbers_of(const std::string& record, const std::string& key) {
      std::vector<double> values;
      const std::regex pattern("\"" + key + "\":\\[?(-?[0-9.eE+-]+|true|false)");
      for (auto it = std::sregex_iterator(record.begin(), record.end(), pattern);
           it != std::sregex_iterator();
           ++it) {
        const std::string text = (*it)[1].str();
        values.push_back(text == "true" ? 1.0 : text == "false" ? 0.0 : std::stod(text));
      }
      return values;
    }

    // The [lo, hi] pairs of a patch key ("x_m" or "y_m").
    std::vector<std::array<double, 2>> pairs_of(const std::string& record, const std::string& key) {
      std::vector<std::array<double, 2>> values;
      const std::regex pattern("\"" + key + "\":\\[(-?[0-9.eE+-]+),(-?[0-9.eE+-]+)\\]");
      for (auto it = std::sregex_iterator(record.begin(), record.end(), pattern);
           it != std::sregex_iterator();
           ++it)
        values.push_back({std::stod((*it)[1].str()), std::stod((*it)[2].str())});
      return values;
    }

    double magnitude(const curf::c64& value) {
      return std::hypot(static_cast<double>(value.real()), static_cast<double>(value.imag()));
    }

    double distance(const curf::c64& a, const curf::c64& b) {
      return std::hypot(static_cast<double>(a.real()) - static_cast<double>(b.real()),
                        static_cast<double>(a.imag()) - static_cast<double>(b.imag()));
    }

    bool zero(const std::vector<curf::c64>& terms) {
      for (const curf::c64& term : terms)
        if (term != curf::c64(0.0F, 0.0F)) return false;
      return true;
    }

    // The flat scene of other_terrain and the ridge scenes.
    mech::CraftedScene flat_scene(double half_m) {
      const int cells = static_cast<int>(2.0 * half_m / kSpacing);
      mech::CraftedScene scene(-half_m - 0.25, -half_m - 0.25, kSpacing, cells, cells);
      scene.set_class(kBareSoil, [](double, double) { return true; });
      for (float& m : scene.soil_moisture) m = 0.20F;
      for (float& r : scene.soil_rms) r = 0.005F;
      return scene;
    }

    // ---- ridge and materials_chain ----

    // 256 x 256 m at 0.5 m, origin (-128.25, -128.25) (lattice vertices are layer centers), bare
    // soil m_v 0.20, rms 0.005 m, z = ridge * max(0, 1 - |y + 20| / 10); a road stripe
    // x in [-6, -2) with road_stripe.
    mech::CraftedScene ridge_scene(double ridge_m, bool road_stripe) {
      mech::CraftedScene scene = flat_scene(128.0);
      scene.set_elevation([ridge_m](double, double y) {
        return ridge_m * std::max(0.0, 1.0 - std::abs(y + 20.0) / 10.0);
      });
      if (road_stripe) {
        scene.for_cells([&](int, int, std::size_t c, double x, double) {
          if (x >= -6.0 && x < -2.0) {
            scene.land_cover[c] = kRoad;
            scene.soil_moisture[c] = kRoadMoisture;
            scene.soil_rms[c] = kRoadRms;
          }
        });
      }
      return scene;
    }

    SbrPipeline ridge_pipeline(const std::filesystem::path& dir) {
      SbrPipeline p;
      SbrObject box;
      box.spec.x = 0.0;
      box.spec.y = 0.0;
      box.spec.mode = std::string("upright");
      box.spec.length = 4.0;
      box.spec.width = 2.0;
      box.spec.height = 2.0;
      box.obj = (dir / "box.obj").string();
      box.terrain = "surface";
      p.objects = {box};
      p.surfaces = {{"surface", mech::surface_yaml(ridge_scene(0.0, false), dir / "layers")}};
      p.scene_surface = "surface";
      p.max_tile_m = 0.1;
      p.max_bounces = 2;
      return p;
    }

    bool run_ridge(CheckLog& log,
                   const std::filesystem::path& dir,
                   const std::string& name,
                   const mech::CraftedScene& scene,
                   SbrRun& run) {
      const auto layers = dir / ("layers_" + name);
      if (!mech::write_scene(log, layers, scene)) return false;
      SbrPipeline p = ridge_pipeline(dir);
      p.surfaces = {{"surface", mech::surface_yaml(scene, layers)}};
      const bool completed = run_sbr(log, sbr_pipeline_yaml(p), run);
      std::filesystem::remove_all(layers);
      if (!completed)
        std::cout << run.stderr_text.substr(run.stderr_text.size() -
                                            std::min<std::size_t>(run.stderr_text.size(), 4000));
      const std::string record = diagnostics_record(run.stderr_text);
      log.note(name + ": diagnostics " + record.substr(0, 1500));
      return log.is_true(name + ": the composition runs",
                         completed,
                         run.step + ": " + run.message) &&
             log.equal(name + ": rows written",
                       static_cast<std::int64_t>(run.rows.size()),
                       p.pulses);
    }

  }  // namespace

  // ---- other_terrain ----

  int other_terrain() {
    CheckLog log("terrain.mesh_occlusion.other_terrain");
    if (!composition_ready(log)) return log.finish();
    const mech::CraftedScene scene = flat_scene(32.0);
    const auto dir = fresh_directory("mesh_occlusion_other_terrain");
    if (!mech::write_scene(log, dir / "layers", scene) ||
        !write_box_obj(log, dir / "box.obj", 2.0, 1.0, 0.0, 2.0))
      return log.finish();
    SbrPipeline p;
    p.surfaces = {{"surface_a", mech::surface_yaml(scene, dir / "layers")},
                  {"surface_b", mech::surface_yaml(scene, dir / "layers")}};
    SbrObject box;
    box.spec.x = 0.0;
    box.spec.y = 0.0;
    box.spec.mode = std::string("upright");
    box.spec.length = 4.0;
    box.spec.width = 2.0;
    box.spec.height = 2.0;
    box.obj = (dir / "box.obj").string();
    box.terrain = "surface_b";
    p.objects = {box};
    p.scene_surface = "surface_a";
    p.max_tile_m = 0.3;
    {
      SbrRun run;
      const bool completed = run_sbr(log, sbr_pipeline_yaml(p), run);
      log.is_true("a box placed on surface B with scene_sbr's surface A is refused",
                  !completed,
                  run.step + ": " + run.message);
      log.is_true("refused at prepare", run.step == "prepare", run.step);
      log.status_code("the refusal's status", run.status, curf::StatusCode::invalid_argument);
      // The composition reports the stage; scene_sbr's own text is in the log.
      const bool named =
          std::regex_search(run.message, std::regex("environment differs.*surface")) ||
          std::regex_search(run.stderr_text, std::regex("environment differs.*surface"));
      log.is_true("the refusal names the environment and the surface", named, run.message);
      log.equal("carrier rows written", static_cast<std::int64_t>(run.rows.size()), 0);
    }
    {
      p.objects[0].terrain = "surface_a";
      p.surfaces.pop_back();  // surface B is unused
      SbrRun run;
      const bool completed = run_sbr(log, sbr_pipeline_yaml(p), run);
      log.is_true("control: the box on surface A runs", completed, run.step + ": " + run.message);
      std::int64_t nonfinite = 0, carriers = 0, lit = 0;
      for (const SbrRow& row : run.rows)
        for (std::size_t k = 0; k < row.amplitude.size(); ++k) {
          ++carriers;
          lit += zero(row.amplitude[k]) ? 0 : 1;
          for (const curf::c64& term : row.amplitude[k])
            nonfinite += std::isfinite(term.real()) && std::isfinite(term.imag()) ? 0 : 1;
        }
      log.equal("control: rows written", static_cast<std::int64_t>(run.rows.size()), p.pulses);
      log.equal("control: nonfinite amplitudes", nonfinite, 0);
      log.at_least("control: nonzero carriers", static_cast<double>(lit), 1);
      log.note("control: carrier-rows " + std::to_string(carriers) + ", nonzero " +
               std::to_string(lit));
    }
    remove_if_passed(log, dir);
    return log.finish();
  }

  // ---- ridge and materials_chain ----

  int ridge() {
    CheckLog log("terrain.mesh_occlusion.ridge");
    if (!composition_ready(log)) return log.finish();
    const auto dir = fresh_directory("mesh_occlusion_ridge");
    if (!write_box_obj(log, dir / "box.obj", 2.0, 1.0, 0.0, 2.0)) return log.finish();
    const SbrPipeline p = ridge_pipeline(dir);
    const double radar_y = p.radar_y(), radar_z = p.altitude_m;
    const double crest_y = -20.0;
    // The line of sight at the crest (finite radar).
    for (const double z : {0.0, 1.0, 2.0})
      log.note("line of sight from the front face (y = -1, z = " + format(z) + ") at the crest: " +
               format(mesh_occlusion::line_of_sight_at(-1.0, z, crest_y, radar_y, radar_z), 6) +
               " m");
    log.note("from the far roof edge (y = 1, z = 2): " +
             format(mesh_occlusion::line_of_sight_at(1.0, 2.0, crest_y, radar_y, radar_z), 6) +
             " m");

    SbrRun flat, half, full;
    if (!run_ridge(log, dir, "flat", ridge_scene(0.0, false), flat) ||
        !run_ridge(log, dir, "half", ridge_scene(17.0, false), half) ||
        !run_ridge(log, dir, "full", ridge_scene(21.0, false), full))
      return log.finish();

    // Full: every carrier exactly 0; the patch reaches the crest.
    std::int64_t lit_full = 0, carriers_full = 0;
    for (const SbrRow& row : full.rows)
      for (const auto& terms : row.amplitude) {
        ++carriers_full;
        lit_full += zero(terms) ? 0 : 1;
      }
    log.equal("full (21 m): nonzero carrier-rows (tiles and paths)", lit_full, 0);
    log.note("full: carrier-rows " + std::to_string(carriers_full));
    const std::string full_record = diagnostics_record(full.stderr_text);
    const std::vector<std::array<double, 2>> full_y = pairs_of(full_record, "y_m");
    const std::vector<double> full_horizon = numbers_of(full_record, "horizon_m");
    double lowest_y = std::numeric_limits<double>::infinity(), largest_h = 0.0;
    for (const auto& y : full_y) lowest_y = std::min(lowest_y, y[0]);
    for (const double h : full_horizon) largest_h = std::max(largest_h, h);
    log.is_true("full: a diagnostics record with patches",
                !full_y.empty() && !full_horizon.empty(),
                full_record);
    log.at_most("full: the patch's lowest y (m)", lowest_y, -20.5);
    log.at_least("full: horizon_m", largest_h, 19.0);

    // Flat control: no horizon; every front-face tile lit.
    const std::string flat_record = diagnostics_record(flat.stderr_text);
    for (const double h : numbers_of(flat_record, "horizon_m"))
      log.near_abs("flat: horizon_m", h, 0.0, 0.0);
    std::int64_t front = 0, front_dark = 0;
    const SbrRow& first = flat.rows.front();
    for (std::size_t k = 0; k < first.position.size(); ++k) {
      if (first.bounce[k] != 1 || std::abs(first.position[k][1] + 1.0) > 1e-3) continue;
      ++front;
      for (const SbrRow& row : flat.rows) front_dark += zero(row.amplitude[k]) ? 1 : 0;
    }
    log.at_least("flat: front-face tile columns", static_cast<double>(front), 50);
    log.equal("flat: front-face tile column-rows that are 0", front_dark, 0);

    // Half: tiles by their line of sight at the crest.
    std::int64_t hidden = 0, hidden_lit = 0, visible = 0, visible_wrong = 0, columns_differ = 0;
    for (std::size_t r = 0; r < half.rows.size(); ++r) {
      const SbrRow& a = half.rows[r];
      const SbrRow& b = flat.rows[r];
      double largest = 0.0;
      for (const auto& terms : b.amplitude)
        for (const curf::c64& term : terms) largest = std::max(largest, magnitude(term));
      for (std::size_t k = 0; k < a.position.size() && k < b.position.size(); ++k) {
        if (a.bounce[k] != 1) continue;
        if (b.bounce[k] != 1 || a.position[k] != b.position[k]) {
          ++columns_differ;
          continue;
        }
        const double los = mesh_occlusion::line_of_sight_at(a.position[k][1],
                                                            a.position[k][2],
                                                            crest_y,
                                                            radar_y,
                                                            radar_z);
        if (los <= 16.85) {
          if (r == 0) ++hidden;
          hidden_lit += zero(a.amplitude[k]) ? 0 : 1;
        } else if (los >= 17.15 && !zero(b.amplitude[k])) {
          if (r == 0) ++visible;
          bool same = !zero(a.amplitude[k]);
          for (std::size_t q = 0; q < a.amplitude[k].size() && same; ++q) {
            const double reference = magnitude(b.amplitude[k][q]);
            same =
                distance(a.amplitude[k][q], b.amplitude[k][q]) <= 1e-6 * reference + 1e-9 * largest;
          }
          visible_wrong += same ? 0 : 1;
        }
      }
    }
    log.equal("half: tile columns that differ from the flat control's (position or kind)",
              columns_differ,
              0);
    log.at_least("half: tile columns with the line of sight <= 16.85 m",
                 static_cast<double>(hidden),
                 50);
    log.equal("half: such tile column-rows that are not exactly 0", hidden_lit, 0);
    log.at_least("half: tile columns with the line of sight >= 17.15 m (lit when flat)",
                 static_cast<double>(visible),
                 50);
    log.equal("half: such tile column-rows zero or off the flat control beyond rho",
              visible_wrong,
              0);

    // The box near the area's radar-side edge (y = -128.25 m), flat around it, with a wall
    // rising toward the radar from y = -118 m up to the edge (slope 3, above the line of sight
    // from about 9.5 m in front of the box): the specular plan stays on the flat ground, the
    // horizon reach runs to the edge, and the swept occluder stops at the last finite vertices
    // instead of refusing the plan.
    {
      const auto layers = dir / "layers_edge";
      mech::CraftedScene edge = flat_scene(128.0);
      edge.set_elevation([](double, double y) { return 3.0 * std::max(0.0, -118.0 - y); });
      if (!mech::write_scene(log, layers, edge)) return log.finish();
      SbrPipeline p = ridge_pipeline(dir);
      p.objects[0].spec.y = -110.0;
      p.surfaces = {{"surface", mech::surface_yaml(edge, layers)}};
      SbrRun run;
      const bool completed = run_sbr(log, sbr_pipeline_yaml(p), run);
      std::filesystem::remove_all(layers);
      if (!completed)
        std::cout << run.stderr_text.substr(run.stderr_text.size() -
                                            std::min<std::size_t>(run.stderr_text.size(), 4000));
      const std::string record = diagnostics_record(run.stderr_text);
      log.note("edge: diagnostics " + record.substr(0, 1500));
      log.is_true("edge: a box near the area's edge on rising ground runs",
                  completed,
                  run.step + ": " + run.message);
      log.equal("edge: rows written", static_cast<std::int64_t>(run.rows.size()), p.pulses);
      double largest_h = 0.0, lowest_y = std::numeric_limits<double>::infinity();
      for (const double h : numbers_of(record, "horizon_m")) largest_h = std::max(largest_h, h);
      for (const auto& y : pairs_of(record, "y_m")) lowest_y = std::min(lowest_y, y[0]);
      log.at_least("edge: horizon_m (the search reached the edge)", largest_h, 15.0);
      log.at_least("edge: the patch's lowest y stays inside the area (m)", lowest_y, edge.grid.y0);
    }
    remove_if_passed(log, dir);
    return log.finish();
  }

  int materials_chain() {
    CheckLog log("terrain.mesh_occlusion.materials_chain");
    if (!composition_ready(log)) return log.finish();
    const auto dir = fresh_directory("mesh_occlusion_materials_chain");
    if (!write_box_obj(log, dir / "box.obj", 2.0, 1.0, 0.0, 2.0)) return log.finish();
    const mech::CraftedScene scene = ridge_scene(0.0, true);
    SbrRun run;
    if (!run_ridge(log, dir, "road stripe", scene, run)) return log.finish();
    const std::string record = diagnostics_record(run.stderr_text);
    const std::vector<double> is_static = numbers_of(record, "surface_static");
    log.is_true("surface_static is true", is_static.size() == 1 && is_static[0] == 1.0, record);
    log.equal(
        "reflectivity() calls (terrain log lines)",
        static_cast<std::int64_t>(count_of(run.stderr_text, "curf.terrain.surface reflectivity:")),
        1);
    // The distinct (class, m_v, rms) patterns of the covered lattice cells: each cell center's
    // nearest layer cell.
    std::set<std::tuple<int, float, float>> patterns;
    const std::vector<std::array<double, 2>> xs = pairs_of(record, "x_m"),
                                             ys = pairs_of(record, "y_m");
    for (std::size_t patch = 0; patch < xs.size() && patch < ys.size(); ++patch)
      for (double x = xs[patch][0] + 0.25; x < xs[patch][1]; x += kSpacing)
        for (double y = ys[patch][0] + 0.25; y < ys[patch][1]; y += kSpacing) {
          const int i = std::clamp(static_cast<int>(std::floor((x - scene.grid.x0) / kSpacing)),
                                   0,
                                   scene.grid.nx - 1);
          const int j = std::clamp(static_cast<int>(std::floor((y - scene.grid.y0) / kSpacing)),
                                   0,
                                   scene.grid.ny - 1);
          const std::size_t c = scene.index(i, j);
          patterns.insert({scene.land_cover[c], scene.soil_moisture[c], scene.soil_rms[c]});
        }
    const std::vector<double> count = numbers_of(record, "surface_material_count");
    log.equal("distinct (class, m_v, rms) patterns of the covered cells",
              static_cast<std::int64_t>(patterns.size()),
              2);
    log.is_true("surface_material_count equals the covered patterns",
                count.size() == 1 && static_cast<std::size_t>(count[0]) == patterns.size(),
                record);
    remove_if_passed(log, dir);
    return log.finish();
  }

}  // namespace terrain_test::mesh_occlusion_checks
