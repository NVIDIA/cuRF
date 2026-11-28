// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_SRC_DETAIL_COMMON_C_API_GUARD_HPP_
#define CURF_SRC_DETAIL_COMMON_C_API_GUARD_HPP_

#include <exception>
#include <new>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <utility>

#include "common/processing/diagnostics.hpp"
#include "curf/error.h"
#include "curf/error.hpp"

namespace curf::detail {

  // Operation adapters supply status/native mappings through Error. This guard
  // observes host failures only: it neither synchronizes CUDA nor infers numerical outcomes.
  template <typename Function>
  curf_status guard_call(std::string_view operation,
                         curf_error* diagnostic,
                         Function&& function) noexcept {
    static_assert(std::is_void_v<std::invoke_result_t<Function&&>>);
    try {
      std::forward<Function>(function)();
      clear_error(diagnostic);
      return CURF_SUCCESS;
    } catch (const Error& error) {
      if (error.status() == CURF_SUCCESS) {
        write_error(diagnostic,
                    CURF_ERROR_DOMAIN_NONE,
                    0,
                    operation,
                    "Unexpected success status in exception");
        return CURF_ERROR_INTERNAL;
      }
      const auto& native = error.diagnostic();
      write_error(diagnostic, native.domain, native.native_code, operation, error.what());
      if (diagnostic != nullptr) {
        diagnostic->flags |= native.flags & CURF_ERROR_MESSAGE_TRUNCATED;
      }
      return error.status();
    } catch (const std::bad_alloc& error) {
      write_error(diagnostic, CURF_ERROR_DOMAIN_NONE, 0, operation, error.what());
      return CURF_ERROR_OUT_OF_MEMORY;
    } catch (const std::invalid_argument& error) {
      write_error(diagnostic, CURF_ERROR_DOMAIN_NONE, 0, operation, error.what());
      return CURF_ERROR_INVALID_ARGUMENT;
    } catch (const std::out_of_range& error) {
      write_error(diagnostic, CURF_ERROR_DOMAIN_NONE, 0, operation, error.what());
      return CURF_ERROR_INVALID_ARGUMENT;
    } catch (const std::exception& error) {
      write_error(diagnostic, CURF_ERROR_DOMAIN_NONE, 0, operation, error.what());
      return CURF_ERROR_INTERNAL;
    } catch (...) {
      write_error(diagnostic, CURF_ERROR_DOMAIN_NONE, 0, operation, "Unknown C++ exception");
      return CURF_ERROR_INTERNAL;
    }
  }

}  // namespace curf::detail

#endif  // CURF_SRC_DETAIL_COMMON_C_API_GUARD_HPP_
