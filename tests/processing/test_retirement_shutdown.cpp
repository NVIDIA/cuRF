// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>

#include "common/processing/retirement.hpp"

namespace {
  constexpr int initial_count = 100;
  constexpr int followup_count = 20;
  std::array<curf::detail::DeferredRetirement, initial_count + followup_count> tasks;
  std::atomic<bool> entered{false}, released{false};
  std::atomic<int> completed{0};

  /// @brief Check after the queue's shutdown destructor, while task storage is still alive.
  void verify_shutdown() {
    if (completed.load() != initial_count + followup_count) {
      std::fprintf(stderr,
                   "Retirement shutdown completed %d/%d ready tasks\n",
                   completed.load(),
                   initial_count + followup_count);
      std::_Exit(EXIT_FAILURE);
    }
  }

  /// @brief Let the first cleanup return as process shutdown starts draining the worker.
  void release_cleanup() {
    released = true;
    released.notify_one();
  }

  /// @brief Model slow cleanup, a queued backlog and ready work published by cleanup itself.
  void destroy(void* owner) noexcept {
    if (owner == &tasks[0]) {
      entered = true;
      entered.notify_one();
      released.wait(false);
      // Give the exiting main thread time to request worker shutdown before this batch ends.
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    } else if (owner == &tasks[1]) {
      for (int i = initial_count; i < initial_count + followup_count; ++i)
        curf::detail::enqueue_retirement(&tasks[i]);
    }
    ++completed;
  }
}  // namespace

int main() {
  if (std::atexit(verify_shutdown) != 0) return EXIT_FAILURE;
  curf::detail::prepare_deferred_retirement();
  if (std::atexit(release_cleanup) != 0) std::_Exit(EXIT_FAILURE);
  for (auto& task : tasks) {
    task.owner = &task;
    task.destroy = destroy;
  }
  curf::detail::enqueue_retirement(&tasks[0]);
  entered.wait(false);
  for (int i = 1; i < initial_count; ++i) curf::detail::enqueue_retirement(&tasks[i]);
  return EXIT_SUCCESS;
}
