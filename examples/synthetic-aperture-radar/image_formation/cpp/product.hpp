// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_EXAMPLES_IMAGE_FORMATION_CPP_PRODUCT_HPP_
#define CURF_EXAMPLES_IMAGE_FORMATION_CPP_PRODUCT_HPP_

#include <nvtx3/nvToolsExt.h>

#include "collection.hpp"
#include "curf/io/cphd_device.hpp"
#include "curf/signal/sar_processing.hpp"
#include "curf/signal/sar_setup.hpp"

namespace image_formation {
  inline curf::signal::SarApertureInputs setup_inputs(const ApertureMetadata& data) {
    return {data.transmit,
            data.receive,
            data.references,
            data.first_hz,
            data.step_hz,
            data.samples,
            data.bins};
  }

  inline void compress(const ApertureMetadata& data,
                       const curf::TensorOutput& history,
                       const curf::TensorOutput& profiles,
                       cudaStream_t stream) {
    const auto compression = nvtxRangeStartA("Range compression");
    curf::signal::sar_range_compress<float>(history.tensor(),
                                               profiles,
                                               curf::signal::WindowSpec{},
                                               data.bins,
                                               curf::signal::FftNormalization::backward,
                                               stream);
    nvtxRangeEnd(compression);
  }

  inline void read_compressed(curf::io::cphd::File& file,
                              const Config& config,
                              const ApertureMetadata& data,
                              const curf::TensorOutput& history,
                              const curf::TensorOutput& profiles,
                              cudaStream_t stream) {
    const auto read = nvtxRangeStartA("CPHD signal read");
    // The CPHD reader applies AmpSF while decoding the native negative-phase samples.
    curf::io::cphd::read_signal_device<float>(file,
                                                 history,
                                                 config.channel,
                                                 data.first,
                                                 data.pulses,
                                                 stream);
    nvtxRangeEnd(read);
    compress(data, history, profiles, stream);
  }
}  // namespace image_formation
#endif  // CURF_EXAMPLES_IMAGE_FORMATION_CPP_PRODUCT_HPP_
