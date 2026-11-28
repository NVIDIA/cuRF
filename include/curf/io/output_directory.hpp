// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Parameter, file and fault helpers shared by the signal and detection writers.
 *
 * OutputDirectory owns a fresh output directory with its frames.jsonl manifest
 * and keeps the first failure, so a partial write is never extended. After a
 * re-arm it writes into a fresh `collection-<id>` subdirectory instead.
 *
 * Completion follows the block writer: each directory gets manifest.partial
 * with "complete":false when it is created. A collection that ends cleanly
 * (its writer finishes or re-arms with no fault and no stop) rewrites it with
 * "complete":true and renames it to manifest.json.
 */
#pragma once
#include <bit>
#include <cstdio>
#include <cstring>
#include <curf/core/status.hpp>
#include <curf/io/record_json.hpp>
#include <filesystem>
#include <limits>
#include <string>
#include <string_view>

namespace curf::io {
  // Files already written are left in place after an I/O failure.
  inline Status io_error() noexcept {
    return failure(StatusCode::io_error, "writer output file operation failed");
  }

  // The completion record of a writer directory.
  inline constexpr char kPartialManifest[] = "{\"format_version\":1,\"complete\":false}\n";
  inline constexpr char kCompleteManifest[] = "{\"format_version\":1,\"complete\":true}\n";

  /** A fresh output directory with its frames.jsonl manifest. Each payload
   * file is closed before its manifest row is appended, so readers trust only
   * completed rows. After the first fault every later call fails.
   */
  class OutputDirectory {
    std::filesystem::path root_, path_;  // the configured directory and the current one
    std::FILE* manifest_ = nullptr;
    Status fault_ = success();
    // A run fault or a stop: the current collection stays incomplete.
    bool incomplete_ = false;

    std::filesystem::path collection_path(std::uint64_t collection_id) const {
      return root_ / ("collection-" + std::to_string(collection_id));
    }

   public:
    OutputDirectory() = default;
    OutputDirectory(const OutputDirectory&) = delete;
    OutputDirectory& operator=(const OutputDirectory&) = delete;

    // Best-effort close; close() is the checked close.
    ~OutputDirectory() {
      if (manifest_) std::fclose(manifest_);
    }

    const Status& fault() const noexcept { return fault_; }

    // The run faulted or was stopped: leave manifest.partial incomplete.
    void mark_incomplete() noexcept { incomplete_ = true; }

    // Keep the earliest error, even if closing the failed run also fails.
    Status fail(Status status) noexcept {
      if (is_ok(fault_) && !is_ok(status)) fault_ = status;
      return fault_;
    }

    // Reads output_dir, which must be absolute and normalized.
    Status configure(std::string_view path) noexcept {
      if constexpr (std::endian::native != std::endian::little)
        return failure(StatusCode::not_supported, "writer requires a little-endian host");
      if (path.size() == 0 || path.size() > 4096 || std::memchr(path.data(), 0, path.size()))
        return invalid("invalid writer output path");
      try {
        path_ = std::string(path.data(), path.size());
        if (!path_.is_absolute() || path_ != path_.lexically_normal())
          return invalid("writer output path must be absolute and normalized");
        root_ = path_;
      } catch (...) {
        return failure(StatusCode::out_of_memory, "writer path allocation failed");
      }
      return success();
    }

    // Creates the directory, which must not exist yet, and its manifest. A
    // partial directory is left in place on a later failure.
    Status create() noexcept {
      if (!is_ok(fault_)) return fault_;
      try {
        std::filesystem::create_directories(path_.parent_path());
        if (!std::filesystem::create_directory(path_))
          return fail(invalid("writer output directory already exists"));
        manifest_ = std::fopen((path_ / "frames.jsonl").c_str(), "wbx");
        if (!manifest_) return fail(io_error());
        return write_file("manifest.partial", kPartialManifest, sizeof(kPartialManifest) - 1);
      } catch (...) {
        return fail(io_error());
      }
    }

    // Whether start_collection could begin this collection: the directory is
    // open and healthy and its collection-<id> subdirectory does not exist.
    Status check_collection(std::uint64_t collection_id) const noexcept {
      if (!is_ok(fault_)) return fault_;
      if (!manifest_) return invalid("writer output directory is not open");
      try {
        std::error_code error;
        if (!std::filesystem::is_directory(root_, error) || error)
          return invalid("writer output directory no longer exists");
        if (std::filesystem::exists(collection_path(collection_id), error) || error)
          return invalid("writer collection directory already exists");
        return success();
      } catch (...) {
        return failure(StatusCode::out_of_memory, "writer path allocation failed");
      }
    }

    // Close the current manifest, mark the finished collection complete, and
    // write the next collection's files and frames.jsonl into
    // root/collection-<id>. A failure is kept as the fault.
    Status start_collection(std::uint64_t collection_id) noexcept {
      if (!is_ok(fault_)) return fault_;
      const Status closed = close();
      if (!is_ok(closed)) return closed;
      try {
        path_ = collection_path(collection_id);
        if (!std::filesystem::create_directory(path_))
          return fail(invalid("writer collection directory already exists"));
        manifest_ = std::fopen((path_ / "frames.jsonl").c_str(), "wbx");
        if (!manifest_) return fail(io_error());
        return write_file("manifest.partial", kPartialManifest, sizeof(kPartialManifest) - 1);
      } catch (...) {
        return fail(io_error());
      }
    }

    // Exclusive creation stops a repeated block index from replacing a file.
    Status write_file(const std::string& filename, const void* data, std::size_t bytes) noexcept {
      try {
        std::FILE* file = std::fopen((path_ / filename).c_str(), "wbx");
        if (!file) return fail(io_error());
        const bool written = std::fwrite(data, 1, bytes, file) == bytes;
        const bool closed = std::fclose(file) == 0;
        return written && closed ? success() : fail(io_error());
      } catch (...) {
        return fail(io_error());
      }
    }

    // Appends one finished row, flushed for immediate readback (no fsync).
    Status append_row(const radio::JsonBuffer& row) noexcept {
      if (std::fwrite(row.data, 1, row.used, manifest_) != row.used || std::fflush(manifest_) != 0)
        return fail(io_error());
      return success();
    }

    // Idempotent; returns the first write or close error. Closing an open
    // collection with no fault and no stop publishes manifest.json: the
    // complete record replaces manifest.partial's text, which is then renamed.
    Status close() noexcept {
      if (manifest_) {
        std::FILE* file = manifest_;
        manifest_ = nullptr;
        if (std::fclose(file) != 0) return fail(io_error());
        if (is_ok(fault_) && !incomplete_) {
          try {
            const std::filesystem::path partial = path_ / "manifest.partial";
            std::FILE* record = std::fopen(partial.c_str(), "wb");
            if (!record) return fail(io_error());
            const bool written =
                std::fwrite(kCompleteManifest, 1, sizeof(kCompleteManifest) - 1, record) ==
                sizeof(kCompleteManifest) - 1;
            if (std::fclose(record) != 0 || !written) return fail(io_error());
            std::error_code error;
            std::filesystem::rename(partial, path_ / "manifest.json", error);
            if (error) return fail(io_error());
          } catch (...) {
            return fail(io_error());
          }
        }
      }
      return fault_;
    }
  };
}  // namespace curf::io
