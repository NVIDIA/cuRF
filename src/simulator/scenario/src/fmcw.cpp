// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief FMCW graph: raw writer, range FFT, beamforming (with an array), Doppler FFT, CFAR,
 * detections.
 *
 * The range and Doppler FFTs bind the timeline and waveform and publish the
 * map's range and Doppler axes, which the detection writer reads. An array
 * with several transmit antennas (time-division MIMO) ends the graph at the
 * range FFT: the beamformer and the Doppler FFT would treat the chirps of
 * all antennas as one sequence. DDM scenarios write native raw IQ and code
 * metadata for standalone processing.
 */
#include "spec.hpp"

namespace curf::scenario_detail {
  namespace {
    // The FFT stages' default window, a taper object.
    Node hamming() {
      Node window = Node::map();
      window.set("family", "hamming");
      return window;
    }

    // The source's timeline and FMCW waveform give the FFT stages their axes.
    Node source_models() {
      Node models = Node::map();
      models.set("timeline", "timeline");
      models.set("waveform", "waveform");
      return models;
    }

    // Transmit antennas of radar.array: the rows of tx_offsets_body_m, else one.
    std::size_t transmit_antennas(const Radar& radar) {
      if (!radar.array) return 1;
      const Node* offsets = radar.array->find("tx_offsets_body_m");
      if (!offsets || offsets->kind() != Node::Kind::list || offsets->items().empty()) return 1;
      return offsets->items().size();
    }

    std::int64_t chirp_selection(const Node& doppler,
                                 const char* key,
                                 std::int64_t fallback,
                                 std::int64_t minimum) {
      const Node* value = doppler.find(key);
      if (!value) return fallback;
      if (value->kind() != Node::Kind::integer || value->integer() < minimum)
        reject(field_path("$.processing.doppler", key),
               "expected an integer at least " + std::to_string(minimum));
      return value->integer();
    }

    // Triangle ramp indices alternate from the start of the collection.
    // Doppler selects rows of the whole collection (its coherent interval,
    // which may span blocks) and publishes one set of axes, so it must select
    // one ramp direction.
    void check_triangle_selection(const Scenario& scenario, const Node& doppler) {
      const std::int64_t ramps = scenario.radar.pulses;
      const std::int64_t first = chirp_selection(doppler, "first_chirp", 0, 0);
      const std::int64_t stride = chirp_selection(doppler, "chirp_stride", 1, 1);
      if (first >= ramps)
        reject("$.processing.doppler.first_chirp", "must select a ramp of the collection");
      const std::int64_t selectable = (ramps - 1 - first) / stride + 1;
      const std::int64_t chirps = chirp_selection(doppler, "chirps", selectable, 1);
      if (chirps > selectable)
        reject("$.processing.doppler.chirps", "selected chirps must fit in the collection");
      if (chirps > 1 && stride % 2 != 0)
        reject("$.processing.doppler.chirp_stride",
               "triangle Doppler must select one ramp direction. Use chirp_stride: 2 with "
               "first_chirp: 0 for up ramps or first_chirp: 1 for down ramps");
    }
  }  // namespace

  std::vector<std::string> add_fmcw_processing(const Scenario& scenario, Pipeline& pipeline) {
    const Processing& processing = scenario.processing;
    const bool ddm = scenario.radar.ramp.ddm_transmitters != 0;
    Node raw_models = Node::map();
    if (ddm) raw_models.set("timeline", "timeline");
    pipeline.stage("raw",
                   "curf.signal_io.signal_writer",
                   raw_models,
                   writer_params(scenario, "raw"));
    if (ddm) {
      pipeline.flow("schedule.pulse", "raw.pulse");
      pipeline.flow("receive.signal", "raw.signal");
      return {};
    }

    Node range = Node::map();
    range.set("fft_size", scenario.radar.samples);
    range.set("window", hamming());
    range.merge(processing.range);
    section(pipeline.stage("range", "curf.dsp_fmcw_fft.range_fft", source_models(), range),
            "$.processing.range",
            "$.processing.range");

    // Time-division transmit antennas: the raw signal is written and the range
    // FFT of every chirp is the output port range.array, which no stage
    // writes. Forming the virtual array and compensating the Doppler phase
    // between antennas is left to the user's processing.
    if (transmit_antennas(scenario.radar) > 1) {
      const char* refusal =
          "the built-in FMCW chain is not TDM-aware: with several transmit antennas "
          "(radar.array.tx_offsets_body_m) the scenario writes the raw signal and stops at "
          "the range FFT";
      if (processing.beam) reject("$.processing.beam", refusal);
      if (processing.doppler_authored) reject("$.processing.doppler", refusal);
      if (processing.cfar_authored) reject("$.processing.cfar", refusal);
      pipeline.flow("receive.signal", "raw.signal");
      pipeline.flow("receive.signal", "range.signal");
      return {"range.array"};
    }

    // With an array, beamforming steers the channels into the one beam Doppler
    // takes; processing.beam overrides its broadside defaults.
    if (processing.beam && !scenario.radar.array)
      reject("$.processing.beam", "beamforming requires radar.array");
    std::string doppler_input = "range.array";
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
      pipeline.flow("range.array", "beam.array_in");
      doppler_input = "beam.array_out";
    }

    Node doppler = Node::map();
    doppler.set("fft_size", scenario.radar.pulses);
    doppler.set("window", hamming());
    doppler.set("reference_epoch_gps_ns", scenario.epoch_gps_ns);
    doppler.set("time_origin_s", 0.0);
    doppler.merge(processing.doppler);
    if (scenario.radar.ramp.sweep == "triangle") check_triangle_selection(scenario, doppler);
    // The range FFT binds the source's models, so it already puts down-ramp
    // range bins in range order; reversing them again would mirror them.
    const Node* reverse = doppler.find("reverse_range_bins");
    if (reverse && reverse->kind() == Node::Kind::boolean && reverse->boolean())
      reject("$.processing.doppler.reverse_range_bins",
             "must be false: the range FFT already puts down-ramp range bins in range order");
    // Doppler also checks its chirp selection against the source's models.
    section(pipeline.stage("doppler", "curf.dsp_fmcw_fft.doppler_fft", source_models(), doppler),
            "$.processing.doppler",
            "$.processing.doppler");
    section(pipeline.stage("cfar", "curf.dsp_cfar.cfar", Node::map(), cfar_params(processing.cfar)),
            "$.processing.cfar",
            "$.processing.cfar");
    pipeline.stage("detections",
                   "curf.signal_io.detection_writer",
                   Node::map(),
                   writer_params(scenario, "detections"));

    pipeline.flow(doppler_input, "doppler.array");
    pipeline.flow("doppler.rdmap", "cfar.array_in");
    pipeline.flow("cfar.frame_out", "detections.frame");
    pipeline.flow("receive.signal", "raw.signal");
    pipeline.flow("receive.signal", "range.signal");
    if (scenario.radar.array) return {"range.array", "beam.array_out"};
    return {"range.array"};
  }
}  // namespace curf::scenario_detail
