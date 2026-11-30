// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_EXAMPLES_IMAGE_FORMATION_CPP_COLLECTION_HPP_
#define CURF_EXAMPLES_IMAGE_FORMATION_CPP_COLLECTION_HPP_

#include <matx.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <stdexcept>

#include "config.hpp"
#include "curf/interop/matx.hpp"
#include "curf/io/cphd.hpp"

namespace image_formation {

  /**
   * @brief Host metadata for the selected pulses, not an owner of the CPHD file or signal payload.
   * @details MatX owns ordinary CPU allocations. Position tensors are pulse-major [pulses, 3]
   * double ECEF metres. Frequency arrays are [pulses] in hertz. positions reserves caller-owned
   * storage filled by later library setup. transmit, receive and references preserve native TxPos,
   * RcvPos and SRPPos without a scientific conversion.
   */
  struct ApertureMetadata {
    std::int64_t first;    ///< First selected pulse index within the CPHD channel.
    std::int64_t pulses;   ///< Selected pulse count, shared by all per-pulse arrays.
    std::int64_t samples;  ///< Native frequency samples per pulse.
    std::int64_t bins;     ///< Example-selected FFT length and compressed-profile extent.
    curf_cphd_spotlight_metadata spotlight{};
    matx::tensor_t<double, 1> tx_time, rx_time, fx_min, fx_max;
    matx::tensor_t<double, 2> tx_velocity, rx_velocity;
    matx::tensor_t<double, 2> positions;   ///< Effective positions [pulses,3], filled by setup.
    matx::tensor_t<double, 2> references;  ///< Native SRPPos [pulses,3] in ECEF metres.
    matx::tensor_t<double, 2> transmit;    ///< Native TxPos [pulses,3] in ECEF metres.
    matx::tensor_t<double, 2> receive;     ///< Native RcvPos [pulses,3] in ECEF metres.
    matx::tensor_t<double, 1> first_hz;    ///< Native SC0 frequency origins [pulses] in hertz.
    matx::tensor_t<double, 1> step_hz;     ///< Native SCSS frequency increments [pulses] in hertz.
  };

  /**
   * @brief Canonical CPHD example: select native metadata into application-owned host MatX tensors.
   * @details This function deliberately shows both sides of the boundary. The application chooses
   * a pulse range, owns output arrays and decides which values its processing chain accepts.
   * cuRF resolves standard CPHD fields, validates formats/layouts and reads native values.
   * No signal samples are read and no CUDA work is submitted here; main uses the returned selection
   * for its separate signal read and requests library setup before image formation.
   * @param[in] file Open cuRF file owner, retained by main for the later signal read.
   * @param[in] config Application options already validated by parse().
   * @return Selected native arrays, caller output storage and the example-selected FFT extent.
   * @throws curf::Error If a cuRF metadata query or native read fails.
   * @throws std::invalid_argument If this example's selection, budget or processing policy fails.
   * @throws std::bad_alloc If application storage or export metadata cannot be allocated.
   * @note Read failures propagate: local arrays are released and no partial result is returned.
   */
  inline ApertureMetadata read_aperture_metadata(curf::io::cphd::File& file,
                                                 const Config& config,
                                                 bool autofocus) {
    ApertureMetadata aperture{};

    // 1. APPLICATION: choose a channel and consecutive pulse range; select the centre by default.
    // cuRF supplies channel extents. It does not choose an aperture or impose our phase sign.
    const auto channel = file.channel(config.channel);
    aperture.first = config.first;
    aperture.pulses = config.pulses;
    aperture.samples = channel.samples;
    if (aperture.first == -1) aperture.first = (channel.vectors - aperture.pulses) / 2;
    if (aperture.first < 0 || aperture.first > channel.vectors ||
        aperture.pulses > channel.vectors - aperture.first)
      throw std::invalid_argument("Selected aperture is outside the CPHD channel");
    if (file.metadata().sample_domain != curf::io::cphd::SampleDomain::fx)
      throw std::runtime_error("Image formation requires FX-domain CPHD; TOA is I/O-only here");
    if (file.metadata().fourier_sign != -1)
      throw std::invalid_argument("This example requires SGN=-1; it does not convert CPHD signs");

    // 2. APPLICATION: choose FFT padding and enforce this small example's existing size limits.
    constexpr std::int64_t max_samples_per_pulse = std::int64_t{1} << 20;
    constexpr std::uint64_t max_selected_pvp_bytes = 64ULL << 20;
    constexpr std::uint64_t max_history_and_profiles_bytes = 1ULL << 30;
    if (aperture.samples < 2 || aperture.samples > max_samples_per_pulse)
      throw std::invalid_argument("This example supports 2..1048576 samples per pulse");
    aperture.bins = 1;
    while (aperture.bins < aperture.samples) aperture.bins *= 2;
    ++aperture.bins;
    if (aperture.bins > std::numeric_limits<int>::max())
      throw std::invalid_argument("Selected FFT length exceeds the example's integer range");

    // This retained selection cap is application policy, not cuRF's staging requirement:
    // read_sar_metadata reads bounded batches rather than allocating the whole PVP span.
    const auto selected_pvp_bytes = file.pvp_record_bytes(aperture.pulses);
    if (selected_pvp_bytes > max_selected_pvp_bytes)
      throw std::invalid_argument("Selected PVP span exceeds the example's 64 MiB selection limit");
    // Formation holds one profile buffer. Autofocus also holds the corrected profiles.
    const auto history_and_profiles_bytes =
        static_cast<std::uint64_t>(aperture.pulses) *
        (aperture.samples + (autofocus ? 2 : 1) * aperture.bins) * sizeof(std::complex<float>);
    if (history_and_profiles_bytes > max_history_and_profiles_bytes)
      throw std::invalid_argument("Selected history and profile buffers exceed the 1 GiB limit");

    // 3. APPLICATION: allocate host MatX tensors. These are ordinary CPU allocations, not
    // managed/device memory: CPHD metadata reading and numerical setup are synchronous host work.
    // The output-parameter make_tensor form binds new storage to an existing tensor member.
    // Native positions/axes remain double independently of later float samples/images.
    if (!config.sicd && config.model == CURF_BACKPROJECTION_EFFECTIVE_CENTER)
      matx::make_tensor(aperture.positions, {aperture.pulses, 3}, matx::MATX_HOST_MALLOC_MEMORY);
    matx::make_tensor(aperture.references, {aperture.pulses, 3}, matx::MATX_HOST_MALLOC_MEMORY);
    matx::make_tensor(aperture.transmit, {aperture.pulses, 3}, matx::MATX_HOST_MALLOC_MEMORY);
    matx::make_tensor(aperture.receive, {aperture.pulses, 3}, matx::MATX_HOST_MALLOC_MEMORY);
    matx::make_tensor(aperture.first_hz, {aperture.pulses}, matx::MATX_HOST_MALLOC_MEMORY);
    matx::make_tensor(aperture.step_hz, {aperture.pulses}, matx::MATX_HOST_MALLOC_MEMORY);

    // SIGNAL is optional. Allocate/read flags only when the native field exists; step 5 applies
    // the example's policy. An absent tensor is never exported or read.
    const auto& fields = file.pvp_schema().fields;
    const bool has_signal_field = std::any_of(fields.begin(), fields.end(), [](const auto& field) {
      return field.name == "SIGNAL";
    });
    matx::tensor_t<std::int64_t, 1> signal_flags;
    if (has_signal_field)
      matx::make_tensor(signal_flags, {aperture.pulses}, matx::MATX_HOST_MALLOC_MEMORY);

    // 4. LIBRARY: read standard native metadata using the same channel/first/count for every field.
    // SarMetadataOutputs binds named tensors; the optional MatX adapter supplies DLPack metadata.
    // The application retains these tensor owners through the synchronous read. cuRF handles
    // schema offsets, component/byte order, output validation and bounded record staging.
    const curf::io::cphd::SarMetadataOutputs outputs{
        .transmit_position_m = aperture.transmit,
        .receive_position_m = aperture.receive,
        .reference_position_m = aperture.references,
        .frequency_origin_hz = aperture.first_hz,
        .frequency_step_hz = aperture.step_hz,
        .signal = has_signal_field ? &signal_flags : nullptr};
    if (config.sicd) {
      for (auto* tensor :
           {&aperture.tx_time, &aperture.rx_time, &aperture.fx_min, &aperture.fx_max})
        matx::make_tensor(*tensor, {aperture.pulses}, matx::MATX_HOST_MALLOC_MEMORY);
      for (auto* tensor : {&aperture.tx_velocity, &aperture.rx_velocity})
        matx::make_tensor(*tensor, {aperture.pulses, 3}, matx::MATX_HOST_MALLOC_MEMORY);
      aperture.spotlight = curf::io::cphd::read_spotlight(file,
                                                             outputs,
                                                             {aperture.tx_time,
                                                              aperture.rx_time,
                                                              aperture.fx_min,
                                                              aperture.fx_max,
                                                              aperture.tx_velocity,
                                                              aperture.rx_velocity},
                                                             config.channel,
                                                             aperture.first,
                                                             aperture.pulses);
    } else {
      curf::io::cphd::read_sar_metadata(file,
                                           outputs,
                                           config.channel,
                                           aperture.first,
                                           aperture.pulses);
    }

    // 5. APPLICATION: require values usable by this particular image-formation chain.
    // Native extraction preserves nonfinite values and raw flags. We reject flagged pulses rather
    // than dropping/reindexing them, so metadata and the later signal read keep the same pulse
    // order. Without SIGNAL, no per-pulse flag check is performed; no substitute flags are
    // manufactured.
    if (has_signal_field) {
      for (std::int64_t pulse = 0; pulse < aperture.pulses; ++pulse) {
        if (signal_flags(pulse) != 1)
          throw std::invalid_argument("Selected pulses require SIGNAL=1; no pulses are discarded");
      }
    }
    // The library setup call in main validates numerical metadata and derives effective positions,
    // sampling, both image geometries and suitability. Native extraction performs none of that
    // work.
    return aperture;
  }

}  // namespace image_formation

#endif  // CURF_EXAMPLES_IMAGE_FORMATION_CPP_COLLECTION_HPP_
