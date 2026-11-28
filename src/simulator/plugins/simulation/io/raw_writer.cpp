// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "io/raw_writer.hpp"
namespace curf::scene::detail {
  using namespace processing;
  namespace {
    // Read and check the output path and size limits; throws ParamError.
    RawWriterOptions raw_writer_options(const Params& params, bool truth_enabled) {
      RawWriterOptions options;
      options.truth_enabled = truth_enabled;
      const ParamString path = text(get(params, "output_dir"));
      require((path.data != nullptr) && path.size > 1 && path.size < sizeof(options.directory) &&
                  path.data[0] == '/',
              "raw writer needs an absolute bounded output directory");
      require((std::memchr(path.data, 0, path.size) == nullptr) && path.data[path.size - 1] != '/',
              "raw writer path contains NUL or a trailing separator");
      std::memcpy(options.directory, path.data, path.size);
      options.directory[path.size] = '\0';
      const std::string_view value(options.directory, path.size);
      require(value.find("/../") == std::string_view::npos &&
                  value.find("/./") == std::string_view::npos && !value.ends_with("/..") &&
                  !value.ends_with("/."),
              "raw writer path must not contain parent/current components");
      options.file_limit = static_cast<std::size_t>(integer(params, "file_limit_bytes", 67108864));
      options.metadata_limit =
          static_cast<std::size_t>(integer(params, "metadata_limit_bytes", 262144));
      options.chunk_size = static_cast<std::size_t>(integer(params, "chunk_bytes", 65536));
      require((options.file_limit != 0u) && options.file_limit <= 67108864 &&
                  (options.metadata_limit != 0u) && options.metadata_limit <= 262144 &&
                  (options.chunk_size != 0u) && options.chunk_size <= 65536 &&
                  !boolean(params, "overwrite"),
              "raw writer size limits or overwrite differs");
      return options;
    }

  }  // namespace
  RawWriter::RawWriter(const Params& params, bool truth_enabled)
      : RawWriter(raw_writer_options(params, truth_enabled)) {}
  RawWriter::RawWriter(const RawWriterOptions& options)
      : RawRecordWriter(options), options_(options) {}

  Status RawWriter::prepare(const RunContext& run) noexcept {
    if (is_prepared()) return invalid("raw writer is already prepared");
    Status status = pool_limits(run);
    if (is_ok(status)) status = check_run_context(run);
    if (is_ok(status)) status = check_path();
    if (!is_ok(status)) return status;
    const std::int64_t chunk_dims[] = {static_cast<std::int64_t>(options_.chunk_size)};
    const std::int64_t metadata_dims[] = {static_cast<std::int64_t>(options_.metadata_limit)};
    status = prepare_tensor(run, DType::u8, Device::host, chunk_dims, chunk_buffer());
    if (is_ok(status))
      status = prepare_tensor(run, DType::u8, Device::host, metadata_dims, metadata_buffer());
    if (!is_ok(status)) return status;
    return complete_prepare(run.run_id);
  }

  Status RawWriter::preflight(const Inputs& values) noexcept {
    const Status lifecycle = check_preflight();
    if (!is_ok(lifecycle)) return lifecycle;
    const auto* pulse_block = input<PulseBlock>(values, 0, kPulseBlockId);
    const auto* carrier_batch = input<CarrierBatch>(values, 1, kCarrierBatchId);
    const auto* signal_block = input<SignalBlock>(values, 2, kSignalBlockId);
    const auto* truth_record = input<TruthRecord>(values, 3, kTruthRecordId);
    const auto* raster_block = input<ComplexRasterBlock>(values, 4, kComplexRasterBlockId);
    if (!pulse_block || (values.at(1) && !carrier_batch) || !signal_block ||
        (options_.truth_enabled && !truth_record) || (!options_.truth_enabled && values.at(3)) ||
        (values.at(4) && !raster_block))
      return abort(invalid("raw writer preflight exact contracts differ"));

    return RawRecordWriter::preflight(
        {pulse_block, carrier_batch, signal_block, truth_record, raster_block});
  }
}  // namespace curf::scene::detail
