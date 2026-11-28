// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_SRC_IO_SICD_COVERAGE_HPP_
#define CURF_SRC_IO_SICD_COVERAGE_HPP_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <utility>

#include "io/sicd/layout.hpp"

namespace curf::io::sicd::detail {
  /// @brief Track completed file-order pixel ranges with capped transactional workspace.
  class Coverage {
    struct Interval {
      std::uint64_t first;
      std::uint64_t end;
    };

   public:
    static constexpr std::size_t limit_bytes = 8 * 1024 * 1024;

    explicit Coverage(ImageLayout layout) : layout_(layout), pending_(layout.pixels()) {}

    std::uint64_t pending() const noexcept { return pending_; }
    std::size_t intervals() const noexcept { return size_; }
    std::size_t bytes() const noexcept { return (size_ + prepared_size_) * sizeof(Interval); }

    /// @brief Validate a complete window and prepare the ledger without changing completed
    /// coverage.
    void prepare(Window window) {
      discard();
      window.validate(layout_);
      if (window.rows == 0 || window.columns == 0) return;

      const auto remaining = limit_bytes / sizeof(Interval) - size_;
      std::size_t emitted = 0;
      const auto count = merge(window, [remaining, &emitted](Interval) {
        if (++emitted > remaining)
          throw std::invalid_argument("SICD writer coverage exceeds the interval budget");
      });
      auto next = std::make_unique<Interval[]>(count);
      std::size_t index = 0;
      merge(window, [&next, &index](Interval interval) { next[index++] = interval; });
      prepared_ = std::move(next);
      prepared_size_ = count;
      prepared_pixels_ = window.rows * window.columns;
    }

    /// @brief Commit only after all bytes for the prepared window have been written.
    void commit() noexcept {
      if (!prepared_) return;
      completed_ = std::move(prepared_);
      size_ = prepared_size_;
      pending_ -= prepared_pixels_;
      discard();
    }

    void discard() noexcept {
      prepared_.reset();
      prepared_size_ = 0;
      prepared_pixels_ = 0;
    }

   private:
    template <typename Emit>
    std::size_t merge(Window window, Emit emit) const {
      const std::span<const Interval> completed(completed_.get(), size_);
      const bool full_rows = window.columns == layout_.columns;
      const std::uint64_t incoming_count = full_rows ? 1 : window.rows;
      std::uint64_t row = 0;
      std::size_t old = 0;
      std::size_t count = 0;
      Interval current{};
      while (old < completed.size() || row < incoming_count) {
        Interval next{};
        if (row < incoming_count) {
          const auto first = (window.row + row) * layout_.columns + window.column;
          next = {first, first + (full_rows ? window.rows * layout_.columns : window.columns)};
        }
        if (old < completed.size() &&
            (row == incoming_count || completed[old].first <= next.first)) {
          next = completed[old++];
        } else {
          ++row;
        }

        if (next.first < current.end) {
          throw std::invalid_argument("SICD writer window overlaps completed coverage");
        }
        if (next.first == current.end) {
          current.end = next.end;
        } else {
          if (current.end != 0) {
            emit(current);
            ++count;
          }
          current = next;
        }
      }
      emit(current);
      return count + 1;
    }

    ImageLayout layout_;
    std::uint64_t pending_;
    std::unique_ptr<Interval[]> completed_;
    std::unique_ptr<Interval[]> prepared_;
    std::size_t size_ = 0;
    std::size_t prepared_size_ = 0;
    std::uint64_t prepared_pixels_ = 0;
  };
}  // namespace curf::io::sicd::detail

#endif  // CURF_SRC_IO_SICD_COVERAGE_HPP_
