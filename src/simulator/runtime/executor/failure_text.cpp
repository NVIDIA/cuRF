// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Process-lifetime copies of failure messages, so a callback's text outlives its owner.
 */
#include <cstddef>
#include <cstring>
#include <functional>
#include <mutex>
#include <new>
#include <set>
#include <string>
#include <string_view>

#include "internal.hpp"

namespace curf::executor_detail {
  namespace {
    // Distinct messages kept before kept_failure_text() gives up, and the bytes kept of each:
    // one less than config::Error::message, which receives them with its terminator.
    constexpr std::size_t kMaxKeptMessages = 256;
    constexpr std::size_t kMaxKeptBytes = 511;

    struct KeptMessages {
      std::mutex mutex;
      // Node-based: a kept string never moves while later ones are added.
      std::set<std::string, std::less<>> messages;
    };

    // Never destroyed: a status may be read after static destruction has begun. Null when
    // the store could not be allocated.
    KeptMessages* kept_messages() noexcept {
      // NOLINTNEXTLINE(cppcoreguidelines-owning-memory)
      static auto* const kept = new (std::nothrow) KeptMessages;
      return kept;
    }
  }  // namespace

  const char* kept_failure_text(const char* message) noexcept {
    if (!message || !*message) return nullptr;
    const std::string_view text(message, strnlen(message, kMaxKeptBytes));
    KeptMessages* kept = kept_messages();
    if (!kept) return nullptr;
    try {
      const std::scoped_lock lock(kept->mutex);
      if (const auto found = kept->messages.find(text); found != kept->messages.end())
        return found->c_str();
      if (kept->messages.size() >= kMaxKeptMessages) return nullptr;
      return kept->messages.emplace(text).first->c_str();
    } catch (...) {
      return nullptr;
    }
  }
}  // namespace curf::executor_detail
