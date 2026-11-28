// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief C++20 SICD file owner and synchronous host reads.
 */
#ifndef CURF_INCLUDE_CURF_IO_SICD_HPP_
#define CURF_INCLUDE_CURF_IO_SICD_HPP_

#include <filesystem>
#include <memory>
#include <type_traits>

#include "curf/io/sicd.h"
#include "curf/io/sicd_metadata.hpp"
#include "curf/tensor_argument.hpp"

namespace curf::io::sicd {
  namespace detail {
    template <typename T>
    const DLTensor* precision(const DLTensor* tensor) {
      static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>);
      if (!tensor || tensor->dtype.code != kDLComplex || tensor->dtype.bits != 16 * sizeof(T) ||
          tensor->dtype.lanes != 1)
        curf::detail::tensor_argument_error("SICD requires complex dtype matching the precision");
      return tensor;
    }
  }  // namespace detail

  class File {
    struct Delete {
      void operator()(curf_sicd_file* handle) const { curf_sicd_close(&handle, nullptr); }
    };

   public:
    explicit File(const std::filesystem::path& path) {
      detail::check_sicd_contract();
      const auto& name = path.native();
      curf_sicd_file* handle = nullptr;
      curf_error error = CURF_ERROR_INIT;
      detail::checked(curf_sicd_open({name.data(), name.size()}, &handle, &error), error);
      handle_.reset(handle);
    }

    curf_sicd_file* native_handle() noexcept { return handle_.get(); }
    const curf_sicd_file* native_handle() const noexcept { return handle_.get(); }

    MetadataView metadata() const {
      const curf_sicd_metadata* metadata = nullptr;
      curf_error error = CURF_ERROR_INIT;
      detail::checked(curf_sicd_get_metadata(handle_.get(), &metadata, &error), error);
      return MetadataView(metadata);
    }

    template <typename T>
    void read(const TensorOutput& output, std::int64_t row, std::int64_t column) const {
      curf_error error = CURF_ERROR_INIT;
      detail::checked(curf_sicd_read_image_host(handle_.get(),
                                                detail::precision<T>(output.get()),
                                                row,
                                                column,
                                                &error),
                      error);
    }

    void close() {
      auto* handle = handle_.release();
      curf_error error = CURF_ERROR_INIT;
      detail::checked(curf_sicd_close(&handle, &error), error);
    }

   private:
    std::unique_ptr<curf_sicd_file, Delete> handle_;
  };

  template <typename T>
  void read_image(const std::filesystem::path& path,
                  const TensorOutput& output,
                  std::int64_t row,
                  std::int64_t column) {
    File file(path);
    file.read<T>(output, row, column);
    file.close();
  }
}  // namespace curf::io::sicd

#endif  // CURF_INCLUDE_CURF_IO_SICD_HPP_
