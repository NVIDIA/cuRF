// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Pulse-Doppler graph: raw writer, pulse compression, beamforming (with an array),
 * range-Doppler, CFAR, detections.
 */
#include "spec.hpp"

namespace curf::scenario_detail {
  namespace {
    // Waveform and timeline give PD processing its matched filter and axes.
    Node pd_models() {
      Node models = Node::map();
      models.set("waveform", "waveform");
      models.set("timeline", "timeline");
      return models;
    }

  }  // namespace

  // Broadside, noise-preserving steering; processing.beam overrides any of it.
  Node beam_params(const Processing& processing) {
    Node params = Node::map();
    params.set("azimuth_rad", 0.0);
    params.set("elevation_rad", 0.0);
    params.set("normalization", "unit_noise");
    if (processing.beam) params.merge(*processing.beam);
    return params;
  }

  // Cell-averaging CFAR defaults; processing.cfar overrides any of them.
  Node cfar_params(const Node& authored) {
    Node params = Node::map();
    params.set("doppler_train", 2);
    params.set("doppler_guard", 1);
    params.set("range_train", 4);
    params.set("range_guard", 1);
    if (authored.find("fa_prob_bits") == nullptr) params.set("fa_prob", 1.0e-4);
    params.merge(authored);
    return params;
  }

  std::vector<std::string> add_pd_processing(const Scenario& scenario, Pipeline& pipeline) {
    const Processing& processing = scenario.processing;
    if (processing.beam && !scenario.radar.array)
      reject("$.processing.beam", "beamforming requires radar.array");

    pipeline.stage("raw",
                   "curf.signal_io.signal_writer",
                   Node::map(),
                   writer_params(scenario, "raw"));
    // Compression checks that the radar's receive window holds the waveform,
    // which relates several radar keys; its params are processing.compress.
    section(pipeline.stage("compress",
                           "curf.dsp_pc_rd.pulse_compression",
                           pd_models(),
                           processing.compress),
            "$.radar",
            "$.processing.compress");

    // Compression keeps one channel per array element; the beamformer steers
    // them into the one beam range-Doppler takes.
    std::string doppler_input = "compress.array_out";
    if (scenario.radar.array) {
      Node beam_models = Node::map();
      beam_models.set("array", "array");
      beam_models.set("timeline", "timeline");
      section(pipeline.stage("beam",
                             "curf.dsp_beamforming.beamforming",
                             beam_models,
                             beam_params(processing)),
              "$.processing.beam",
              "$.processing.beam");
      doppler_input = "beam.array_out";
    }

    section(
        pipeline.stage("doppler", "curf.dsp_pc_rd.range_doppler", pd_models(), processing.doppler),
        "$.processing.doppler",
        "$.processing.doppler");
    section(pipeline.stage("cfar", "curf.dsp_cfar.cfar", Node::map(), cfar_params(processing.cfar)),
            "$.processing.cfar",
            "$.processing.cfar");
    pipeline.stage("detections",
                   "curf.signal_io.detection_writer",
                   Node::map(),
                   writer_params(scenario, "detections"));

    pipeline.flow("receive.signal", "raw.signal");
    pipeline.flow("receive.signal", "compress.signal");
    if (scenario.radar.array) pipeline.flow("compress.array_out", "beam.array_in");
    pipeline.flow(doppler_input, "doppler.array_in");
    pipeline.flow("doppler.frame_out", "cfar.array_in");
    pipeline.flow("cfar.frame_out", "detections.frame");
    return {};
  }
}  // namespace curf::scenario_detail
