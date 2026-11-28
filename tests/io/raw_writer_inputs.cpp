// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <curf/io/raw_writer.hpp>
#include <filesystem>

namespace {
  void check(bool condition, const char* message) {
    if (!condition) {
      std::fprintf(stderr, "%s\n", message);
      std::exit(1);
    }
  }
}  // namespace

int main(int argc, char** argv) {
  using namespace curf;
  using namespace curf::scene::detail;
  check(argc == 2, "output path required");
  RawWriterOptions options;
  std::snprintf(options.directory, sizeof(options.directory), "%s", argv[1]);
  options.file_limit = 4096;
  options.metadata_limit = options.chunk_size = 256;
  const auto refused = [](const RawWriterOptions& bad) {
    RawRecordWriter writer(bad);
    check(!is_ok(writer.check_path()), "invalid options accepted");
    check(!is_ok(writer.prepare(1, {}, {})), "invalid options prepared");
  };
  auto bad = options;
  std::memset(bad.directory, 'x', sizeof(bad.directory));
  refused(bad);
  for (const char* path : {"relative", "/", "/a/", "/a/../b", "/a/./b", "/a/..", "/a/."}) {
    bad = options;
    std::snprintf(bad.directory, sizeof(bad.directory), "%s", path);
    refused(bad);
  }
  for (auto RawWriterOptions::*member : {&RawWriterOptions::file_limit,
                                         &RawWriterOptions::metadata_limit,
                                         &RawWriterOptions::chunk_size}) {
    bad = options;
    bad.*member = 0;
    refused(bad);
    bad.*member = 67108865;
    refused(bad);
  }
  RawRecordWriter writer(options);
  check(!is_ok(writer.preflight({})), "unprepared preflight accepted");
  check(!is_ok(writer.prepare(1, {}, {})), "absent buffers accepted");
  MemoryPool pool;
  check(is_ok(MemoryPool::create({Device::host, -1, 2048}, pool)), "host pool failed");
  Tensor small, chunk, metadata;
  check(is_ok(Tensor::allocate(pool, DType::u8, std::array<std::int64_t, 1>{1}, small)),
        "small buffer failed");
  check(is_ok(Tensor::allocate(pool, DType::u8, std::array<std::int64_t, 1>{256}, chunk)),
        "chunk failed");
  check(is_ok(Tensor::allocate(pool, DType::u8, std::array<std::int64_t, 1>{256}, metadata)),
        "metadata failed");
  check(!is_ok(writer.prepare(1, small, metadata)), "undersized chunk accepted");
  check(!is_ok(writer.prepare(1, chunk, small)), "undersized metadata accepted");
  check(is_ok(writer.prepare(1, chunk, metadata)), "valid prepare failed after rejected inputs");
  check(!is_ok(writer.prepare(1, chunk, metadata)), "second prepare accepted");
  const Status first = failure(StatusCode::work_limit, "first failure");
  check(writer.abort(first).code == first.code, "abort failed");
  check(writer.preflight({}).code == first.code, "preflight lost first failure");
  check(writer.close().code == first.code, "close lost first failure");
  check(writer.close().code == first.code, "second close lost first failure");
  check(!std::filesystem::exists(options.directory), "input checks created output");
  return 0;
}
