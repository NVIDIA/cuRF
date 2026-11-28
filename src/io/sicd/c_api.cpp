// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <memory>
#include <mutex>
#include <numbers>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>

#include "common/processing/c_api_guard.hpp"
#include "common/processing/metadata_regions.hpp"
#include "coordinates/processing/wgs84.hpp"
#include "curf/contract.h"
#include "curf/io/sicd_device.h"
#include "io/sicd/coverage.hpp"
#include "io/sicd/device.hpp"
#include "io/sicd/host.hpp"
#include "io/sicd/product_metadata.hpp"

namespace {
  namespace impl = curf::io::sicd::detail;

  template <typename T>
  T& required(T* value) {
    if (!value) throw std::invalid_argument("Null SICD API argument");
    return *value;
  }

  [[noreturn]] void failure(curf_status status, std::string_view message, int native = 0) {
    curf_error error = CURF_ERROR_INIT;
    curf::detail::write_error(&error,
                              native ? CURF_ERROR_DOMAIN_SYSTEM : CURF_ERROR_DOMAIN_NONE,
                              native,
                              {},
                              message);
    throw curf::Error(status, error);
  }

  template <typename Run>
  auto io(Run run) {
    try {
      return run();
    } catch (const impl::UnsupportedNitf& error) {
      failure(CURF_ERROR_NOT_SUPPORTED, error.what());
    } catch (const std::system_error& error) {
      failure(CURF_ERROR_IO, error.what(), error.code().value());
    } catch (const std::runtime_error& error) {
      failure(CURF_ERROR_IO, error.what());
    }
  }

  class Descriptor {
   public:
    Descriptor() = default;
    explicit Descriptor(int fd) : fd_(fd) {
      if (fd_ == -1) failure(CURF_ERROR_IO, "Opening SICD file failed", errno);
    }
    ~Descriptor() {
      if (fd_ >= 0) ::close(fd_);
    }
    Descriptor(Descriptor&& other) noexcept : fd_(std::exchange(other.fd_, -1)) {}
    Descriptor& operator=(Descriptor&& other) noexcept {
      std::swap(fd_, other.fd_);
      return *this;
    }
    int get() const noexcept { return fd_; }
    void close() {
      if (fd_ >= 0 && ::close(std::exchange(fd_, -1)) == -1)
        failure(CURF_ERROR_IO, "Closing SICD file failed", errno);
    }

   private:
    int fd_ = -1;
  };

  std::string path_string(curf_sicd_string path) {
    if (!path.data || !path.size || path.size > INT64_MAX)
      throw std::invalid_argument("Invalid counted SICD path");
    std::string value(path.data, path.size);
    if (value.find('\0') != value.npos) throw std::invalid_argument("Embedded NUL in SICD path");
    return value;
  }

  void write_text(int fd, std::string_view bytes, std::uint64_t offset) {
    impl::write_bytes(fd, std::as_bytes(std::span(bytes.data(), bytes.size())), offset);
  }

  curf_sicd_info public_info(const impl::MetadataInfo& info) {
    curf_sicd_info result{};
    result.profile = static_cast<curf_sicd_profile>(info.profile);
    result.first_row = static_cast<int64_t>(info.first_row);
    result.first_column = static_cast<int64_t>(info.first_column);
    result.rows = static_cast<int64_t>(info.rows);
    result.columns = static_cast<int64_t>(info.columns);
    auto& grid = result.grid;
    grid.grid_type = static_cast<curf_sicd_grid_type>(info.grid_type);
    grid.image_plane = static_cast<curf_sicd_image_plane>(info.image_plane);
    grid.full_rows = static_cast<int64_t>(info.full_rows);
    grid.full_columns = static_cast<int64_t>(info.full_columns);
    grid.scp_row = static_cast<int64_t>(info.scp_row);
    grid.scp_column = static_cast<int64_t>(info.scp_column);
    for (std::size_t i = 0; i < 3; ++i) {
      grid.scp_ecef_m[i] = info.scp_ecef_m[i];
      grid.row_unit_ecef[i] = info.row.unit_ecef[i];
      grid.column_unit_ecef[i] = info.column.unit_ecef[i];
    }
    grid.row_spacing_m = info.row.spacing_m;
    grid.column_spacing_m = info.column.spacing_m;
    return result;
  }
}  // namespace

struct curf_sicd_metadata {
  impl::Metadata value;
};

struct curf_sicd_file {
  Descriptor file;
  impl::ImageLayout layout;
  std::uint64_t offset;
  curf_sicd_metadata metadata;
  std::mutex staging_mutex;
  impl::DeviceStaging staging;
};

struct curf_sicd_writer {
  Descriptor file;
  std::string target;
  std::string temporary;
  impl::ImageLayout layout;
  impl::Coverage coverage;
  std::uint64_t offset;
  bool replace;
  bool finalized = false;
  bool poisoned = false;
  impl::DeviceStaging staging;

  ~curf_sicd_writer() {
    if (!temporary.empty()) ::unlink(temporary.c_str());
  }

  void writable() const {
    if (finalized || poisoned) throw std::invalid_argument("SICD writer is finalized or poisoned");
  }
};

extern "C" const char* curf_sicd_contract_digest(void) { return CURF_CONTRACT_DIGEST; }

extern "C" curf_status curf_sicd_open(curf_sicd_string path,
                                      curf_sicd_file** out,
                                      curf_error* error) {
  return curf::detail::guard_call("curf_sicd_open", error, [&] {
    required(out);
    const auto name = path_string(path);
    Descriptor file(::open(name.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK));
    auto product = io([&] { return impl::read_product(file.get()); });
    const impl::ImageLayout layout = product.container.layout;
    const std::uint64_t offset = product.container.image_offset;
    auto metadata = io([&] { return impl::import_metadata(std::move(product)); });
    *out = new curf_sicd_file{std::move(file), layout, offset, {std::move(metadata)}, {}, {}};
  });
}

extern "C" curf_status curf_sicd_close(curf_sicd_file** file, curf_error* error) {
  return curf::detail::guard_call("curf_sicd_close", error, [&] {
    if (file && *file) {
      std::unique_ptr<curf_sicd_file> owner(std::exchange(*file, nullptr));
      owner->staging.close();
      owner->file.close();
    }
  });
}

extern "C" curf_status curf_sicd_get_metadata(const curf_sicd_file* file,
                                              const curf_sicd_metadata** out,
                                              curf_error* error) {
  return curf::detail::guard_call("curf_sicd_get_metadata", error, [&] {
    required(out) = &required(file).metadata;
  });
}

extern "C" curf_status curf_sicd_metadata_create(const curf_sicd_entry* entries,
                                                 uint64_t count,
                                                 curf_sicd_metadata** out,
                                                 curf_error* error) {
  return curf::detail::guard_call("curf_sicd_metadata_create", error, [&] {
    required(out);
    try {
      *out = new curf_sicd_metadata{impl::create_metadata(entries, count)};
    } catch (const impl::UnsupportedNitf& exception) {
      failure(CURF_ERROR_NOT_SUPPORTED, exception.what());
    } catch (const std::runtime_error& exception) {
      throw std::invalid_argument(exception.what());
    }
  });
}

extern "C" void curf_sicd_metadata_destroy(curf_sicd_metadata** metadata) {
  if (metadata) delete std::exchange(*metadata, nullptr);
}

extern "C" curf_status curf_sicd_metadata_get_info(const curf_sicd_metadata* metadata,
                                                   curf_sicd_info* out,
                                                   curf_error* error) {
  return curf::detail::guard_call("curf_sicd_metadata_get_info", error, [&] {
    required(out) = public_info(required(metadata).value.info);
  });
}

extern "C" curf_status curf_sicd_metadata_get_entries(const curf_sicd_metadata* metadata,
                                                      const curf_sicd_entry** out,
                                                      uint64_t* count,
                                                      curf_error* error) {
  return curf::detail::guard_call("curf_sicd_metadata_get_entries", error, [&] {
    required(out);
    required(count);
    curf::detail::require_disjoint_metadata(curf::detail::metadata_region_for(std::span(out, 1)),
                                            curf::detail::metadata_region_for(std::span(count, 1)));
    const auto& entries = required(metadata).value.views;
    *out = entries.data();
    *count = entries.size();
  });
}

extern "C" curf_status curf_sicd_metadata_copy(const curf_sicd_metadata* metadata,
                                               curf_sicd_entry* entries,
                                               uint64_t entry_capacity,
                                               char* strings,
                                               uint64_t string_capacity,
                                               uint64_t* entry_count,
                                               uint64_t* string_bytes,
                                               curf_error* error) {
  return curf::detail::guard_call("curf_sicd_metadata_copy", error, [&] {
    required(entry_count);
    required(string_bytes);
    using curf::detail::metadata_region_for;
    using curf::detail::require_disjoint_metadata;
    const auto count_region = metadata_region_for(std::span(entry_count, 1));
    const auto bytes_region = metadata_region_for(std::span(string_bytes, 1));
    require_disjoint_metadata(count_region, bytes_region);
    const auto& source = required(metadata).value.views;
    std::uint64_t size = 0;
    for (const auto& entry : source) size += entry.name.size + entry.value.size;
    const bool query = !entries && !strings && !entry_capacity && !string_capacity;
    if (!query) {
      if (!entries || !strings || entry_capacity < source.size() || string_capacity < size)
        throw std::invalid_argument("Insufficient SICD metadata copy buffers");
      const auto entry_region = metadata_region_for(std::span(entries, source.size()));
      const auto text_region = metadata_region_for(std::span(strings, size));
      require_disjoint_metadata(entry_region, text_region);
      for (const auto region :
           {count_region, bytes_region, metadata_region_for(std::span(source))}) {
        require_disjoint_metadata(region, entry_region);
        require_disjoint_metadata(region, text_region);
      }
      for (const auto& entry : source) {
        for (const auto value : {entry.name, entry.value}) {
          const auto region = metadata_region_for(std::span(value.data, value.size));
          require_disjoint_metadata(region, entry_region);
          require_disjoint_metadata(region, text_region);
        }
      }
      const auto copy = [&](curf_sicd_string value) {
        const auto* start = strings;
        std::memcpy(strings, value.data, value.size);
        strings += value.size;
        return curf_sicd_string{start, value.size};
      };
      for (const auto& entry : source)
        *entries++ = {entry.parent, entry.kind, copy(entry.name), copy(entry.value)};
    }
    *entry_count = source.size();
    *string_bytes = size;
  });
}

extern "C" curf_status curf_sicd_read_image_host(const curf_sicd_file* file,
                                                 const DLTensor* output,
                                                 int64_t row,
                                                 int64_t column,
                                                 curf_error* error) {
  return curf::detail::guard_call("curf_sicd_read_image_host", error, [&] {
    const auto& owner = required(file);
    const impl::TensorView view = impl::tensor_view(required(output), owner.layout, row, column);
    io([&] { impl::read_host(owner.file.get(), owner.layout, owner.offset, view); });
  });
}

extern "C" curf_status curf_sicd_writer_create(curf_sicd_string path,
                                               const curf_sicd_metadata* metadata,
                                               curf_sicd_writer** out,
                                               curf_sicd_create_mode mode,
                                               curf_error* error) {
  return curf::detail::guard_call("curf_sicd_writer_create", error, [&] {
    required(out);
    if (mode != CURF_SICD_EXCLUSIVE && mode != CURF_SICD_REPLACE)
      throw std::invalid_argument("Invalid SICD creation mode");
    const auto& source = required(metadata).value;
    const impl::ImageLayout layout(source.info.rows, source.info.columns);
    impl::NitfHeaders headers;
    try {
      headers = impl::make_nitf_headers(layout, source.fields, source.xml.size());
    } catch (const impl::UnsupportedNitf& exception) {
      failure(CURF_ERROR_NOT_SUPPORTED, exception.what());
    }
    const std::uint64_t offset = headers.image_offset();
    auto destination = path_string(path);
    auto temporary = destination + ".curf-XXXXXX";
    std::unique_ptr<curf_sicd_writer> owner(new curf_sicd_writer{{},
                                                                 std::move(destination),
                                                                 {},
                                                                 layout,
                                                                 impl::Coverage(layout),
                                                                 offset,
                                                                 mode == CURF_SICD_REPLACE,
                                                                 false,
                                                                 false,
                                                                 {}});
    owner->file = Descriptor(::mkostemp(temporary.data(), O_CLOEXEC));
    owner->temporary = std::move(temporary);
    io([&] {
      write_text(owner->file.get(), headers.file, 0);
      write_text(owner->file.get(), headers.image, headers.file.size());
      write_text(owner->file.get(), headers.des, offset + layout.bytes());
      write_text(owner->file.get(), source.xml, offset + layout.bytes() + headers.des.size());
    });
    *out = owner.release();
  });
}

extern "C" curf_status curf_sicd_writer_get_status(const curf_sicd_writer* writer,
                                                   curf_sicd_writer_status* out,
                                                   curf_error* error) {
  return curf::detail::guard_call("curf_sicd_writer_get_status", error, [&] {
    const auto& owner = required(writer);
    required(out) = {owner.coverage.pending(),
                     owner.coverage.intervals(),
                     owner.coverage.bytes(),
                     impl::Coverage::limit_bytes,
                     owner.finalized,
                     owner.poisoned};
  });
}

extern "C" curf_status curf_sicd_write_image_host(curf_sicd_writer* writer,
                                                  const DLTensor* input,
                                                  int64_t row,
                                                  int64_t column,
                                                  curf_sicd_write_conversion conversion,
                                                  curf_error* error) {
  return curf::detail::guard_call("curf_sicd_write_image_host", error, [&] {
    auto& owner = required(writer);
    owner.writable();
    if (conversion != CURF_SICD_NATIVE_WRITE && conversion != CURF_SICD_NARROW_WRITE)
      throw std::invalid_argument("Invalid SICD write conversion");
    const impl::TensorView view = impl::tensor_view(required(input), owner.layout, row, column);
    const bool narrow = conversion == CURF_SICD_NARROW_WRITE;
    impl::validate_write(view, narrow);
    owner.coverage.prepare(view.window);
    try {
      io([&] { impl::write_host(owner.file.get(), owner.layout, owner.offset, view, narrow); });
    } catch (const curf::Error& exception) {
      owner.coverage.discard();
      owner.poisoned = exception.status() == CURF_ERROR_IO;
      throw;
    } catch (...) {
      owner.coverage.discard();
      throw;
    }
    owner.coverage.commit();
  });
}

extern "C" curf_status curf_sicd_writer_finalize(curf_sicd_writer* writer, curf_error* error) {
  return curf::detail::guard_call("curf_sicd_writer_finalize", error, [&] {
    auto& owner = required(writer);
    if (owner.finalized) return;
    owner.writable();
    if (owner.coverage.pending()) throw std::invalid_argument("SICD image is incomplete");
    owner.poisoned = true;
    owner.file.close();
    if (owner.replace) {
      if (::rename(owner.temporary.c_str(), owner.target.c_str()) != 0)
        failure(CURF_ERROR_IO, "Publishing replacement SICD failed", errno);
    } else if (::renameat2(AT_FDCWD,
                           owner.temporary.c_str(),
                           AT_FDCWD,
                           owner.target.c_str(),
                           RENAME_NOREPLACE) != 0) {
      failure(CURF_ERROR_IO, "Publishing exclusive SICD failed", errno);
    }
    owner.temporary.clear();
    owner.finalized = true;
    owner.poisoned = false;
  });
}

extern "C" curf_status curf_sicd_writer_close(curf_sicd_writer** writer, curf_error* error) {
  return curf::detail::guard_call("curf_sicd_writer_close", error, [&] {
    if (writer && *writer) {
      std::unique_ptr<curf_sicd_writer> owner(std::exchange(*writer, nullptr));
      owner->staging.close();
      owner->file.close();
      if (!owner->temporary.empty() && ::unlink(owner->temporary.c_str()) != 0 && errno != ENOENT)
        failure(CURF_ERROR_IO, "Removing incomplete SICD file failed", errno);
      owner->temporary.clear();
    }
  });
}

extern "C" curf_status curf_sicd_metadata_crop(const curf_sicd_metadata* metadata,
                                               curf_sicd_window window,
                                               const curf_sicd_corner corners[4],
                                               curf_sicd_metadata** out,
                                               curf_error* error) {
  return curf::detail::guard_call("curf_sicd_metadata_crop", error, [&] {
    required(out);
    required(corners);
    try {
      *out = new curf_sicd_metadata{
          impl::crop_metadata(required(metadata).value,
                              window,
                              {corners[0], corners[1], corners[2], corners[3]})};
    } catch (const impl::UnsupportedNitf& exception) {
      failure(CURF_ERROR_NOT_SUPPORTED, exception.what());
    } catch (const std::runtime_error& exception) {
      throw std::invalid_argument(exception.what());
    }
  });
}

extern "C" curf_status curf_sicd_metadata_to_image_grid(const curf_sicd_metadata* metadata,
                                                        curf_image_grid* out,
                                                        curf_error* error) {
  return curf::detail::guard_call("curf_sicd_metadata_to_image_grid", error, [&] {
    required(out);
    const curf_sicd_info info = public_info(required(metadata).value.info);
    const auto& grid = info.grid;
    if (grid.grid_type != CURF_SICD_PLANE)
      failure(CURF_ERROR_NOT_SUPPORTED, "Only the SICD PLANE grid maps to an affine ECEF grid");
    curf_image_grid result{};
    result.frame.frame_type = CURF_COORDINATE_FRAME_ECEF;
    result.frame.ellipsoid = CURF_ELLIPSOID_WGS84;
    result.rows = info.rows;
    result.columns = info.columns;
    for (std::size_t i = 0; i < 3; ++i) {
      result.row_step_m[i] = grid.row_unit_ecef[i] * grid.row_spacing_m;
      result.column_step_m[i] = grid.column_unit_ecef[i] * grid.column_spacing_m;
      result.origin_m[i] = std::fma(info.first_row - grid.scp_row,
                                    result.row_step_m[i],
                                    std::fma(info.first_column - grid.scp_column,
                                             result.column_step_m[i],
                                             grid.scp_ecef_m[i]));
    }
    curf_error diagnostic = CURF_ERROR_INIT;
    const auto status = curf_image_grid_validate(&result, &diagnostic);
    if (status != CURF_SUCCESS) throw curf::Error(status, diagnostic);
    *out = result;
  });
}

extern "C" curf_status curf_sicd_grid_from_image_grid(const curf_image_grid* grid,
                                                      curf_sicd_grid* out,
                                                      curf_sicd_corner corners[4],
                                                      int64_t scp_row,
                                                      int64_t scp_column,
                                                      curf_error* error) {
  return curf::detail::guard_call("curf_sicd_grid_from_image_grid", error, [&] {
    required(out);
    required(corners);
    const auto& input = required(grid);
    curf_error diagnostic = CURF_ERROR_INIT;
    const auto status = curf_image_grid_validate(grid, &diagnostic);
    if (status != CURF_SUCCESS) throw curf::Error(status, diagnostic);
    if (input.frame.frame_type != CURF_COORDINATE_FRAME_ECEF)
      throw std::invalid_argument("SICD affine grids require WGS84 ECEF");
    if (scp_row < 0 || scp_row >= input.rows || scp_column < 0 || scp_column >= input.columns)
      throw std::invalid_argument("SICD scene-center pixel is outside the supplied grid");
    curf_sicd_grid result{};
    result.grid_type = CURF_SICD_PLANE;
    result.image_plane = CURF_SICD_IMAGE_PLANE_OTHER;
    result.full_rows = input.rows;
    result.full_columns = input.columns;
    result.scp_row = scp_row;
    result.scp_column = scp_column;
    const auto norm = [](const double* step) { return std::hypot(step[0], step[1], step[2]); };
    result.row_spacing_m = norm(input.row_step_m);
    result.column_spacing_m = norm(input.column_step_m);
    if (!std::isfinite(result.row_spacing_m) || !std::isfinite(result.column_spacing_m))
      throw std::invalid_argument("SICD step magnitude is out of range");
    const auto point = [&](int64_t y, int64_t x, double* ecef) {
      for (std::size_t i = 0; i < 3; ++i)
        ecef[i] = std::fma(y,
                           input.row_step_m[i],
                           std::fma(x, input.column_step_m[i], input.origin_m[i]));
      const auto llh = curf::detail::wgs84::inverse(ecef);
      if (!std::isfinite(llh.height) || std::abs(llh.height) > 100'000.0)
        throw std::invalid_argument("SICD ECEF grid lies outside the WGS84 near-surface domain");
      constexpr double degrees = 180.0 / std::numbers::pi;
      return curf_sicd_corner{llh.latitude * degrees, llh.longitude * degrees};
    };
    double dot = 0;
    for (std::size_t i = 0; i < 3; ++i) {
      result.row_unit_ecef[i] = input.row_step_m[i] / result.row_spacing_m;
      result.column_unit_ecef[i] = input.column_step_m[i] / result.column_spacing_m;
      dot += result.row_unit_ecef[i] * result.column_unit_ecef[i];
    }
    if (std::abs(dot) > 1e-10) throw std::invalid_argument("SICD PLANE steps must be orthogonal");
    point(scp_row, scp_column, result.scp_ecef_m);
    double scratch[3];
    const std::array points{point(0, 0, scratch),
                            point(0, input.columns - 1, scratch),
                            point(input.rows - 1, input.columns - 1, scratch),
                            point(input.rows - 1, 0, scratch)};
    *out = result;
    std::copy(points.begin(), points.end(), corners);
  });
}

extern "C" curf_status curf_sicd_read_image_device(curf_sicd_file* file,
                                                   const DLTensor* output,
                                                   int64_t row,
                                                   int64_t column,
                                                   cudaStream_t stream,
                                                   curf_error* error) {
  return curf::detail::guard_call("curf_sicd_read_image_device", error, [&] {
    impl::admit_stream(stream);
    auto& owner = required(file);
    const auto& tensor = required(output);
    const impl::TensorView view = impl::tensor_view(tensor, owner.layout, row, column, true);
    const std::lock_guard lock(owner.staging_mutex);
    owner.staging.admit(tensor, view);
    if (!view.data) return;
    io([&] { owner.staging.read(owner.file.get(), owner.layout, owner.offset, view, stream); });
  });
}

extern "C" curf_status curf_sicd_write_image_device(curf_sicd_writer* writer,
                                                    const DLTensor* input,
                                                    int64_t row,
                                                    int64_t column,
                                                    curf_sicd_write_conversion conversion,
                                                    cudaStream_t stream,
                                                    curf_error* error) {
  return curf::detail::guard_call("curf_sicd_write_image_device", error, [&] {
    impl::admit_stream(stream);
    auto& owner = required(writer);
    owner.writable();
    if (conversion != CURF_SICD_NATIVE_WRITE && conversion != CURF_SICD_NARROW_WRITE)
      throw std::invalid_argument("Invalid SICD write conversion");
    const auto& tensor = required(input);
    const impl::TensorView view = impl::tensor_view(tensor, owner.layout, row, column, true);
    const bool narrow = conversion == CURF_SICD_NARROW_WRITE;
    if (narrow != (view.sample_bytes == 16))
      throw std::invalid_argument("Select native complex64 or explicit complex128 narrowing");
    owner.staging.admit(tensor, view);
    if (!view.data) return;
    owner.coverage.prepare(view.window);
    bool wrote = false;
    try {
      io([&] {
        owner.staging
            .write(owner.file.get(), owner.layout, owner.offset, view, narrow, wrote, stream);
      });
    } catch (...) {
      owner.coverage.discard();
      owner.poisoned = wrote;
      throw;
    }
    owner.coverage.commit();
  });
}
