// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief C++20 SICD CUDA tensor transfers.
 */
#ifndef CURF_INCLUDE_CURF_IO_SICD_DEVICE_HPP_
#define CURF_INCLUDE_CURF_IO_SICD_DEVICE_HPP_

#include "curf/io/sicd_device.h"
#include "curf/io/sicd_writer.hpp"

namespace curf::io::sicd {
  template <typename T>
  void read_device(File& file,
                   const TensorOutput& output,
                   std::int64_t row,
                   std::int64_t column,
                   cudaStream_t stream = cudaStreamPerThread) {
    curf_error error = CURF_ERROR_INIT;
    detail::checked(curf_sicd_read_image_device(file.native_handle(),
                                                detail::precision<T>(output.get()),
                                                row,
                                                column,
                                                stream,
                                                &error),
                    error);
  }

  template <typename T>
  void write_device(Writer& writer,
                    const TensorInput& input,
                    std::int64_t row,
                    std::int64_t column,
                    Conversion conversion = Conversion::native,
                    cudaStream_t stream = cudaStreamPerThread) {
    curf_error error = CURF_ERROR_INIT;
    detail::checked(
        curf_sicd_write_image_device(writer.native_handle(),
                                     detail::precision<T>(input.get()),
                                     row,
                                     column,
                                     static_cast<curf_sicd_write_conversion>(conversion),
                                     stream,
                                     &error),
        error);
  }
  template <typename T>
  void read_image_device(const std::filesystem::path& path,
                         const TensorOutput& output,
                         std::int64_t row,
                         std::int64_t column,
                         cudaStream_t stream = cudaStreamPerThread) {
    File file(path);
    read_device<T>(file, output, row, column, stream);
    file.close();
  }

  template <typename T>
  void write_image_device(const std::filesystem::path& path,
                          MetadataView metadata,
                          const TensorInput& input,
                          Conversion conversion = Conversion::native,
                          CreateMode mode = CreateMode::exclusive,
                          cudaStream_t stream = cudaStreamPerThread) {
    Writer writer(path, metadata, mode);
    write_device<T>(writer, input, 0, 0, conversion, stream);
    writer.finalize();
    writer.close();
  }
}  // namespace curf::io::sicd

#endif  // CURF_INCLUDE_CURF_IO_SICD_DEVICE_HPP_
