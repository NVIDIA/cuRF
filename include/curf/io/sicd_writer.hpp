// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief C++20 SICD writer and host publication helpers.
 */
#ifndef CURF_INCLUDE_CURF_IO_SICD_WRITER_HPP_
#define CURF_INCLUDE_CURF_IO_SICD_WRITER_HPP_

#include "curf/io/sicd.hpp"
#include "curf/io/sicd_writer.h"

namespace curf::io::sicd {
  using WriterStatus = curf_sicd_writer_status;
  enum class CreateMode : curf_sicd_create_mode {
    exclusive = CURF_SICD_EXCLUSIVE,
    replace = CURF_SICD_REPLACE,
  };
  enum class Conversion : curf_sicd_write_conversion {
    native = CURF_SICD_NATIVE_WRITE,
    narrow = CURF_SICD_NARROW_WRITE,
  };

  class Writer {
    struct Delete {
      void operator()(curf_sicd_writer* handle) const { curf_sicd_writer_close(&handle, nullptr); }
    };

   public:
    Writer(const std::filesystem::path& path,
           MetadataView metadata,
           CreateMode mode = CreateMode::exclusive) {
      detail::check_sicd_contract();
      const auto& name = path.native();
      curf_sicd_writer* handle = nullptr;
      curf_error error = CURF_ERROR_INIT;
      detail::checked(curf_sicd_writer_create({name.data(), name.size()},
                                              metadata.native_handle(),
                                              &handle,
                                              static_cast<curf_sicd_create_mode>(mode),
                                              &error),
                      error);
      handle_.reset(handle);
    }

    curf_sicd_writer* native_handle() const noexcept { return handle_.get(); }

    template <typename T>
    void write(const TensorInput& input,
               std::int64_t row,
               std::int64_t column,
               Conversion conversion = Conversion::native) {
      curf_error error = CURF_ERROR_INIT;
      detail::checked(
          curf_sicd_write_image_host(handle_.get(),
                                     detail::precision<T>(input.get()),
                                     row,
                                     column,
                                     static_cast<curf_sicd_write_conversion>(conversion),
                                     &error),
          error);
    }

    WriterStatus status() const {
      WriterStatus result{};
      curf_error error = CURF_ERROR_INIT;
      detail::checked(curf_sicd_writer_get_status(handle_.get(), &result, &error), error);
      return result;
    }

    void finalize() {
      curf_error error = CURF_ERROR_INIT;
      detail::checked(curf_sicd_writer_finalize(handle_.get(), &error), error);
    }

    void close() {
      auto* handle = handle_.release();
      curf_error error = CURF_ERROR_INIT;
      detail::checked(curf_sicd_writer_close(&handle, &error), error);
    }

   private:
    std::unique_ptr<curf_sicd_writer, Delete> handle_;
  };

  template <typename T>
  void write_image(const std::filesystem::path& path,
                   MetadataView metadata,
                   const TensorInput& input,
                   Conversion conversion = Conversion::native,
                   CreateMode mode = CreateMode::exclusive) {
    Writer writer(path, metadata, mode);
    writer.write<T>(input, 0, 0, conversion);
    writer.finalize();
    writer.close();
  }
}  // namespace curf::io::sicd

#endif  // CURF_INCLUDE_CURF_IO_SICD_WRITER_HPP_
