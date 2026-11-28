// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Spotlight SAR graph: matched point image and one block writer for every product.
 *
 * The writer records the carriers of the scatter stage `scatter` only; when the simulation has
 * none (every mechanism in sea_scatter or mesh_scatter), it records no carriers. It names the
 * mechanisms behind the IQ and the carrier records either way.
 *
 * TD images fast-time pulses through a matched TD reference; FD images
 * stepped-frequency pulses through the matched FD reference. The image grid
 * is centered on the scene reference point (SRP).
 */
#include "spec.hpp"

namespace curf::scenario_detail {
  namespace {
    Node vector_node(const Vector3& value) { return Node::list({value[0], value[1], value[2]}); }

    // An authored integer value, or `fallback`.
    std::int64_t integer_or(const Node* value, std::int64_t fallback) {
      return value && value->kind() == Node::Kind::integer ? value->integer() : fallback;
    }

    Node reference_params(const Scenario& scenario) {
      // The reference's setup work (quadrature terms times frequencies) is counted in paths and
      // grows with the LFM bandwidth plus the stepped span, times the pulse length and the step
      // count: the sea-clutter SAR example's collection needs about 1.3e8. The default 2^34 paths
      // (the examples' own limit, about 15 s of setup) runs every realistic collection and still
      // refuses a unit slip such as a 1 s pulse at once; an authored
      // `execution.work_limits.max_paths`/`max_bytes` replaces it. No carriers are set up.
      const Node& authored = scenario.execution.authored_work_limits;
      Node limits = Node::map();
      limits.set("max_carriers", 0);
      limits.set("max_paths", integer_or(authored.find("max_paths"), std::int64_t{1} << 34));
      limits.set("max_bytes", integer_or(authored.find("max_bytes"), 67108864));
      Node params = Node::map();
      params.set("setup_work_limits", limits);
      if (scenario.domain == Domain::fd) return params;

      const Image& image = scenario.processing.image;
      params.set("fft_length", scenario.radar.samples);
      params.set("first_bin", image.first_bin);
      params.set("frequency_count", image.frequency_count);
      params.set("processing_srp_scene_m", Node::list({vector_node(image.center_m)}));
      return params;
    }

    // nx by ny pixels spaced dx, dy along the grid directions around the SRP.
    Node image_params(const Image& image) {
      const double half_width_m = 0.5 * static_cast<double>(image.nx - 1) * image.dx_m;
      const double half_height_m = 0.5 * static_cast<double>(image.ny - 1) * image.dy_m;
      Vector3 origin_m{};
      for (std::size_t i = 0; i < 3; ++i)
        origin_m[i] = image.center_m[i] - half_width_m * image.x_direction[i] -
                      half_height_m * image.y_direction[i];

      Node params = Node::map();
      params.set("nx", authored(image.nx, "$.processing.image.nx"));
      params.set("ny", authored(image.ny, "$.processing.image.ny"));
      params.set("dx", authored(image.dx_m, "$.processing.image.dx_m"));
      params.set("dy", authored(image.dy_m, "$.processing.image.dy_m"));
      params.set("grid_origin_m", vector_node(origin_m));
      params.set("grid_x_direction", vector_node(image.x_direction));
      params.set("grid_y_direction", vector_node(image.y_direction));
      params.merge(image.stage);
      return params;
    }
  }  // namespace

  std::vector<std::string> add_sar_processing(const Scenario& scenario, Pipeline& pipeline) {
    const bool frequency_domain = scenario.domain == Domain::fd;
    pipeline.model(
        "reference",
        frequency_domain ? "curf.simulation.sar.matched_fd" : "curf.simulation.sar.matched_td",
        reference_params(scenario));

    Node process = Node::map();
    process.set("timeline", "timeline");
    process.set("waveform", "waveform");
    process.set("reference", "reference");
    section(pipeline.stage(
                "process",
                frequency_domain ? "curf.simulation.sar.image" : "curf.simulation.sar.image_td",
                process,
                image_params(scenario.processing.image)),
            "$.processing.image");

    // The block writer records pulses, carriers, signal and image together; its carriers are
    // the scatter stage's, never sea_scatter's or mesh_scatter's, and none without it.
    const bool carriers = pipeline.stages.find("scatter") != nullptr;
    Node write = Node::map();
    write.set("waveform", "waveform");
    write.set("timeline", "timeline");
    write.set("reference", "reference");
    pipeline.stage("raw", "curf.simulation.io.block_writer", write, writer_params(scenario, "raw"));

    pipeline.flow("schedule.pulse", "process.pulse");
    pipeline.flow("receive.signal", "process.signal");
    pipeline.flow("schedule.pulse", "raw.pulse");
    if (carriers) pipeline.flow("scatter.carrier", "raw.carrier");
    pipeline.flow("receive.signal", "raw.signal");
    pipeline.flow("process.product", "raw.product");
    return {"schedule.pulse", "receive.signal", "process.product"};
  }
}  // namespace curf::scenario_detail
