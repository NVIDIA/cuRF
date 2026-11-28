// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief Checked header-only CPHD device decoding and file-to-device calls.
 */
#ifndef CURF_INCLUDE_CURF_IO_CPHD_DEVICE_HPP_
#define CURF_INCLUDE_CURF_IO_CPHD_DEVICE_HPP_

#include <cuda_runtime_api.h>
#include <dlpack/dlpack.h>

#include <cstdint>

#include "curf/io/cphd.hpp"
#include "curf/io/cphd_device.h"
#include "curf/io/cphd_writer.hpp"
#include "curf/tensor_argument.hpp"

namespace curf::io::cphd {
  /** @brief Enqueue CF8 decoding from caller device bytes; preserve explicit C++ precision checks.
   */
  template <typename T>
  void decode_signal_device(const TensorInput& stored,
                            const TensorInput& scales,
                            const TensorOutput& output,
                            SampleFormat format,
                            std::int64_t vectors,
                            std::int64_t samples,
                            AmplitudeScaling scaling,
                            cudaStream_t stream = cudaStreamPerThread) {
    detail::check_io_contract();
    const auto& stored_tensor = stored.tensor();
    const auto* scales_tensor = scales.get();
    const auto& output_tensor = output.tensor();
    detail::precision<T, true>(output_tensor);
    curf_error error = CURF_ERROR_INIT;
    detail::checked(
        curf_cphd_decode_signal_device(&stored_tensor,
                                       scales_tensor,
                                       &output_tensor,
                                       static_cast<curf_cphd_sample_format>(format),
                                       vectors,
                                       samples,
                                       static_cast<curf_cphd_amplitude_scaling>(scaling),
                                       stream,
                                       &error),
        error);
  }

  /** @brief Read/upload/decode with file-retained staging; caller output remains borrowed. */
  template <typename T>
  void read_signal_device(File& file,
                          const TensorOutput& output,
                          std::int64_t channel,
                          std::int64_t first,
                          std::int64_t count,
                          cudaStream_t stream = cudaStreamPerThread) {
    detail::check_io_contract();
    const auto& output_tensor = output.tensor();
    detail::precision<T, true>(output_tensor);
    curf_error error = CURF_ERROR_INIT;
    detail::checked(curf_cphd_read_signal_device(file.native_handle(),
                                                 &output_tensor,
                                                 channel,
                                                 first,
                                                 count,
                                                 stream,
                                                 &error),
                    error);
  }

  /** @brief Pack/copy device inputs and finish encoding/filesystem writes before returning. */
  template <typename T>
  void write_signal_device(Writer& writer,
                           const TensorInput& samples,
                           const TensorInput& scales,
                           std::int64_t channel,
                           std::int64_t first,
                           std::int64_t count,
                           WriteConversion conversion = WriteConversion::exact,
                           cudaStream_t stream = cudaStreamPerThread) {
    detail::check_io_contract();
    const auto& input = samples.tensor();
    detail::precision<T, true>(input);
    curf_error error = CURF_ERROR_INIT;
    detail::checked(curf_cphd_write_signal_device(writer.native_handle(),
                                                  &input,
                                                  scales.get(),
                                                  channel,
                                                  first,
                                                  count,
                                                  static_cast<curf_cphd_conversion>(conversion),
                                                  stream,
                                                  &error),
                    error);
  }

  /** @brief Synchronous device-source write using native PVP factors without a duplicate tensor. */
  template <typename T>
  void write_signal_device(Writer& writer,
                           const TensorInput& samples,
                           std::int64_t channel,
                           std::int64_t first,
                           std::int64_t count,
                           WriteConversion conversion = WriteConversion::exact,
                           cudaStream_t stream = cudaStreamPerThread) {
    write_signal_device<T>(writer, samples, nullptr, channel, first, count, conversion, stream);
  }

}  // namespace curf::io::cphd
#endif  // CURF_INCLUDE_CURF_IO_CPHD_DEVICE_HPP_
