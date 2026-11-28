// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <dlpack/dlpack.h>

#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <stdexcept>
#include <string_view>

#include "common/processing/c_api_guard.hpp"
#include "common/processing/diagnostics.hpp"
#include "common/processing/precision.hpp"
#include "common/processing/scalar_controls.hpp"
#include "curf/detail/dtype.hpp"
#include "curf/error.h"
#include "curf/error.hpp"
#include "tests/processing/error_boundary_probe.h"

static_assert(curf::detail::precision_for<float>() == CURF_PRECISION_FLOAT32);
static_assert(curf::detail::precision_for<double>() == CURF_PRECISION_FLOAT64);

extern "C" std::int32_t curf_test_descriptor_dtype(DLDataType dtype) {
  return curf::detail::is_descriptor_dtype_supported(dtype) ? 1 : 0;
}

extern "C" DLDataType curf_test_inferred_dtype(std::int32_t index) {
  constexpr auto dtypes =
      std::array{curf::detail::descriptor_dtype_for<const float>(),
                 curf::detail::descriptor_dtype_for<double>(),
                 curf::detail::descriptor_dtype_for<std::complex<float>>(),
                 curf::detail::descriptor_dtype_for<const volatile std::complex<double>>(),
                 curf::detail::descriptor_dtype_for<std::int8_t>(),
                 curf::detail::descriptor_dtype_for<std::int16_t>(),
                 curf::detail::descriptor_dtype_for<std::int32_t>(),
                 curf::detail::descriptor_dtype_for<std::int64_t>(),
                 curf::detail::descriptor_dtype_for<std::uint8_t>(),
                 curf::detail::descriptor_dtype_for<std::uint16_t>(),
                 curf::detail::descriptor_dtype_for<std::uint32_t>(),
                 curf::detail::descriptor_dtype_for<std::uint64_t>(),
                 curf::detail::descriptor_dtype_for<bool>()};
  if (index < 0 || static_cast<std::size_t>(index) >= dtypes.size()) {
    return {UINT8_MAX, 0, 0};
  }
  return dtypes[static_cast<std::size_t>(index)];
}

extern "C" curf_status curf_test_precisions(curf_precision sample,
                                            curf_precision geometry,
                                            curf_error* diagnostic) {
  return curf::detail::guard_call("curf_test_precisions", diagnostic, [=] {
    curf::detail::validate_sar_precisions(sample, geometry);
  });
}

extern "C" curf_status curf_test_error_case(std::int32_t scenario, curf_error* diagnostic) {
  return curf::detail::guard_call("curf_test_error_case", diagnostic, [scenario] {
    switch (scenario) {
      case 0:
        return;
      case 1:
        throw std::invalid_argument("Invalid boundary argument");
      case 2:
        curf::detail::convert_control<float>(std::numeric_limits<double>::max(),
                                             [](double) { return true; });
        return;
      case 3:
        throw std::bad_alloc();
      case 4:
        throw std::runtime_error("Unexpected standard exception");
      case 5:
        throw 233;
      default:
        throw std::invalid_argument("Unknown test scenario");
    }
  });
}

extern "C" curf_status curf_test_mapped_error(curf_status status,
                                              std::uint32_t domain,
                                              std::int64_t native_code,
                                              curf_error* diagnostic) {
  return curf::detail::guard_call("curf_test_mapped_error", diagnostic, [=] {
    std::array<char, 1024> text;
    text.fill('x');
    curf_error native = CURF_ERROR_INIT;
    curf::detail::write_error(&native,
                              domain,
                              native_code,
                              "private adapter",
                              std::string_view(text.data(), text.size()));
    throw curf::Error(status, native);
  });
}
