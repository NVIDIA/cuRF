// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief Owned C++ exceptions preserving C status and native diagnostics.
 */

#ifndef CURF_INCLUDE_CURF_ERROR_HPP_
#define CURF_INCLUDE_CURF_ERROR_HPP_

#include <cstddef>
#include <cstring>
#include <exception>

#include "curf/error.h"

namespace curf {
  namespace detail {

    inline const char* status_description(curf_status status) noexcept {
      switch (status) {
        case CURF_SUCCESS:
          return "Success";
        case CURF_ERROR_INVALID_ARGUMENT:
          return "Invalid cuRF argument";
        case CURF_ERROR_NOT_SUPPORTED:
          return "Unsupported cuRF operation";
        case CURF_ERROR_OUT_OF_MEMORY:
          return "cuRF allocation failure";
        case CURF_ERROR_CUDA:
          return "Observed CUDA failure";
        case CURF_ERROR_BACKEND:
          return "Observed numerical backend failure";
        case CURF_ERROR_IO:
          return "cuRF I/O failure";
        case CURF_ERROR_INTERNAL:
          return "Internal cuRF failure";
        default:
          return "Unknown cuRF error";
      }
    }

  }  // namespace detail

  /**
   * @brief C++ exception owning the C status and a complete diagnostic snapshot.
   */
  class Error : public std::exception {
   public:
    /**
     * @brief Copy diagnostics and bound termination without allocating storage.
     */
    Error(curf_status status, const curf_error& diagnostic) noexcept
        : status_(status), diagnostic_(diagnostic) {
      // Valid library records are already terminated. Bound what() even for manually filled
      // records.
      if (std::memchr(diagnostic_.operation, 0, sizeof(diagnostic_.operation)) == nullptr) {
        diagnostic_.operation[sizeof(diagnostic_.operation) - 1] = '\0';
        diagnostic_.flags |= CURF_ERROR_OPERATION_TRUNCATED;
      }
      if (std::memchr(diagnostic_.message, 0, sizeof(diagnostic_.message)) == nullptr) {
        diagnostic_.message[sizeof(diagnostic_.message) - 1] = '\0';
        diagnostic_.flags |= CURF_ERROR_MESSAGE_TRUNCATED;
      }
    }

    /// @brief Return the machine-readable C status.
    curf_status status() const noexcept { return status_; }

    /// @brief Borrow the owned diagnostic record for this exception.
    const curf_error& diagnostic() const noexcept { return diagnostic_; }

    /// @brief Borrow bounded failure text, falling back to a status description.
    const char* what() const noexcept override {
      return diagnostic_.message[0] != '\0' ? diagnostic_.message
                                            : detail::status_description(status_);
    }

   private:
    curf_status status_;
    curf_error diagnostic_;
  };

  namespace detail {
    template <std::size_t Operation, std::size_t Message>
    [[noreturn]] inline void argument_error(const char (&operation)[Operation],
                                            const char (&message)[Message]) {
      static_assert(Operation <= sizeof(curf_error{}.operation));
      static_assert(Message <= sizeof(curf_error{}.message));
      curf_error error = CURF_ERROR_INIT;
      std::memcpy(error.operation, operation, Operation);
      std::memcpy(error.message, message, Message);
      throw Error(CURF_ERROR_INVALID_ARGUMENT, error);
    }

    /// @brief Throw the owned diagnostic exception for an observed C failure status.
    inline void checked(curf_status status, const curf_error& error) {
      if (status != CURF_SUCCESS) throw Error(status, error);
    }
  }  // namespace detail

}  // namespace curf

#endif  // CURF_INCLUDE_CURF_ERROR_HPP_
