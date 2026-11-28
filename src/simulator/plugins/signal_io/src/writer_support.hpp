// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <curf/core/tensor.hpp>
#include <curf/io/output_directory.hpp>
#include <curf/io/product_writer.hpp>
#include <curf/simulator/runtime/capacity.hpp>
#include <curf/simulator/runtime/factory.hpp>
#include <initializer_list>
#include <limits>
namespace curf::io {
  // The largest frame a writer input can carry: the dense bytes of the named
  // fields of its port capacity, which the producer sizes for the largest
  // block the composition (or its memory plan) runs. 0 when the input or a
  // field is absent or its size does not fit; the caller then keeps its
  // fallback cap.
  inline std::size_t frame_capacity_bytes(const PortCapacity* input,
                                          std::initializer_list<std::size_t> offsets) noexcept {
    if (!input) return 0;
    std::size_t total = 0;
    for (const std::size_t offset : offsets) {
      const TensorSpec* spec = input->field(offset);
      if (!spec || !spec->rank) return 0;
      TensorLayout layout;
      if (!is_ok(dense_layout(spec->dtype, {spec->shape, spec->rank}, layout)) ||
          layout.bytes > std::numeric_limits<std::size_t>::max() - total)
        return 0;
      total += layout.bytes;
    }
    return total;
  }

  // The cap a writer applies when max_frame_bytes is not authored.
  inline constexpr std::size_t kFallbackFrameBytes = std::size_t{64} * 1024 * 1024;

  // An optional positive byte count; leaves `bytes` unchanged when absent.
  inline Status byte_limit(const Params& params, const char* key, std::size_t& bytes) noexcept {
    return guarded_setup([&] {
      const Params* limit = find(params, key);
      if (!limit) return success();
      const std::int64_t value = integer(*limit);
      if (static_cast<std::uint64_t>(value) > std::numeric_limits<std::size_t>::max())
        return invalid("writer byte limit overflows");
      bytes = static_cast<std::size_t>(value);
      return success();
    });
  }

  inline Status configure_output(OutputDirectory& output, const Params& params) noexcept {
    if constexpr (std::endian::native != std::endian::little)
      return failure(StatusCode::not_supported, "writer requires a little-endian host");
    ParamString path{};
    const Status status = guarded_setup([&] { path = text(get(params, "output_dir")); });
    if (!is_ok(status)) return status;
    return output.configure(std::string_view(path.data, path.size));
  }
}  // namespace curf::io
