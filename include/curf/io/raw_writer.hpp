// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Raw directory writer owned by the curf.simulation.io.block_writer stage.
 *
 * WriterExecution carries the radio metadata and the signal description the
 * writer records next to each block; RawWriter writes one run directory as a
 * transaction.
 */
#pragma once

#include <curf/core/tensor.hpp>
#include <curf/io/export.hpp>
#include <curf/io/record_json.hpp>
#include <curf/io/record_validation.hpp>
#include <curf/signal/sar_reference.hpp>

namespace curf::scene::detail {
  // Metadata recorded with the raw output. Units: W, Hz, seconds; losses are
  // linear. timeline shares a copy of the timeline's rows, and the signal
  // description borrows its blank intervals from the receiver effect.
  struct WriterExecution {
    RngKey rng{};
    double tx_loss = 1;
    bool truth_enabled = true;
    double waveform_energy_s = 0;
    // Physical FD carries normalized sqrt(W) samples; Tref converts them back
    // to continuous Fourier units. The noise interval and waveform support
    // describe the clock-corrected SRP observation basis.
    bool physical_fd = false;
    double fd_fourier_scale_s = 0, fd_noise_interval_s = 0;
    double fd_support_begin_s = 0, fd_support_end_s = 0;
    std::shared_ptr<const radio::TimelineRows> timeline;
    SceneFrameInfo frame{};
    std::array<ClockReference, 8> clocks{};
    std::array<PhaseReference, 8> phases{};
    std::int32_t clock_count = 0, phase_count = 0;
    bool signal_described = false;
    SignalDescription signal{};
    // The mechanisms behind the signal and behind the carrier records, as the
    // composition published them (PortCapacity::mechanisms); *_listed is false
    // when the producer published no list. Without a carrier input the run
    // directory holds no carrier records.
    bool carrier_connected = true;
    bool signal_listed = false, carrier_listed = false;
    MechanismList signal_mechanisms{}, carrier_mechanisms{};
  };
  static_assert(sizeof(WriterExecution) <= 32768);

  struct RawWriterOptions {
    char directory[4096]{};
    std::size_t file_limit = 67108864, metadata_limit = 262144, chunk_size = 65536;
    bool truth_enabled = true;
  };

  // carrier is null when the run records no carriers; truth and raster when absent.
  struct RawRecordSet {
    const PulseBlock* pulse;
    const CarrierBatch* carrier;
    const SignalBlock* signal;
    const TruthRecord* truth;
    const ComplexRasterBlock* raster;
  };

  /**
   * Host writer for one run directory: raw little-endian tensor files plus a
   * JSON sidecar per record, each listed with its SHA-256 in manifest.json,
   * which is published only after a fully successful run. It owns its file
   * descriptors and pool buffers and borrows the execution metadata and input
   * views. fault_ keeps the first failure; nothing is written after close.
   */
  class CURF_IO_EXPORT RawRecordWriter {
   public:
    // Copies options; invalid options are reported by check_path() and prepare().
    explicit RawRecordWriter(const RawWriterOptions& options);
    RawRecordWriter(const RawRecordWriter&) = delete;
    RawRecordWriter& operator=(const RawRecordWriter&) = delete;

    // Callers close explicitly; this is a best-effort fallback.
    ~RawRecordWriter();

    // Host pool bytes prepare() allocates: the I/O chunk and metadata buffers.
    std::size_t host_buffer_bytes() const noexcept { return chunk_size_ + metadata_limit_; }

    // Check that the parent, if it exists, is a directory and that the output
    // directory does not exist, then allocate the chunk and metadata buffers.
    // Creates nothing on disk; open() creates missing parents.
    Status check_path() noexcept;
    Status prepare(std::uint64_t run_id, Tensor chunk, Tensor metadata) noexcept;

    // Create the output directory and manifest.partial; called once every
    // check of the first block has passed.
    Status open(std::uint64_t run_id) noexcept;

    // Keep the metadata recorded with the rows written next (its arrays stay
    // borrowed).
    Status set_execution(const WriterExecution& value) noexcept;

    // Attach the sealed SAR reference before preflight. Opens no files; the
    // reference models must outlive the writes.
    Status set_sar_reference(const SarImageReferenceProfile& value) noexcept;

    // Attach this block's completed TD snapshot before preflight. The caller
    // keeps the image event and the block alive while writing.
    Status set_sar_td_snapshot(const BlockHeader& header, const SarTdSnapshot& value) noexcept;

    // Record the failure so close() cannot publish the manifest.
    Status abort(Status status) noexcept;

    // Check lifecycle before adapting inputs; preserves the first failure.
    Status check_preflight() const noexcept;

    // Check the host inputs before anything is opened or written.
    Status preflight(const RawRecordSet& values) noexcept;

    // Write one host-exported record; each serializer validates it first.
    Status write(ContractId id, const void* value) noexcept;

    // Finish and publish the manifest; idempotent.
    Status close() noexcept;

   protected:
    bool is_prepared() const noexcept { return prepared_; }
    // Simulator preparation checks the path before allocating into these same
    // owners, preserving partial-allocation lifetime and the original error order.
    Tensor& chunk_buffer() noexcept { return chunk_; }
    Tensor& metadata_buffer() noexcept { return metadata_storage_; }
    Status complete_prepare(std::uint64_t run_id) noexcept;

   private:
    char directory_[4096]{};
    std::size_t file_limit_ = 67108864, metadata_limit_ = 262144, chunk_size_ = 65536;
    Tensor chunk_, metadata_storage_;
    WriterExecution execution_{};
    // Views into the sealed SAR reference; its models outlive the writes.
    SarImageReferenceProfile sar_reference_{};
    bool sar_reference_set_ = false;
    // The current block's TD snapshot, valid only for its header's block.
    SarTdSnapshot sar_td_snapshot_{};
    BlockHeader sar_td_snapshot_header_{};
    bool sar_td_snapshot_set_ = false;
    std::uint64_t run_ = 0, manifest_bytes_ = 0, file_count_ = 0;
    std::int64_t current_block_ = -1, first_window_ = -1, received_windows_ = 0;
    int directory_fd_ = -1, manifest_fd_ = -1;
    bool prepared_ = false, opened_ = false, closed_ = false, execution_set_ = false,
         preflight_ = false, truth_enabled_ = true, timeline_written_ = false;
    Status fault_ = success();

    Status fail(Status status) noexcept;
    Status manifest_add(std::string_view value) noexcept;
    Status manifest_header() noexcept;
    Status manifest_file(const char* name, std::uint64_t bytes, const char* digest) noexcept;
    Status write_file(const char* name, const void* pointer, std::size_t count) noexcept;
    bool filename(char (&out)[512],
                  const char* record,
                  const char* field,
                  const char* suffix) const noexcept;
    bool accepts(ContractId id) const noexcept;
    void signal_json(radio::JsonBuffer& json) const noexcept;
    void execution_json(radio::JsonBuffer& json) noexcept;
    void scene_contents_json(radio::JsonBuffer& json) const noexcept;
    radio::JsonBuffer begin(const char* record, ContractId id) noexcept;
    Status tensor(radio::JsonBuffer& json,
                  const char* record,
                  const char* field,
                  const TensorView& view,
                  bool first,
                  bool payload = true) noexcept;
    Status describe(radio::JsonBuffer& json,
                    const char* field,
                    const TensorView& view,
                    bool first,
                    const char* file) noexcept;
    Status sidecar(const char* record, radio::JsonBuffer& json) noexcept;
    Status timeline() noexcept;
    Status pulse(const PulseBlock& value) noexcept;
    Status carrier(const CarrierBatch& value) noexcept;
    Status signal(const SignalBlock& value) noexcept;
    Status truth(const TruthRecord& value) noexcept;
    Status raster(const ComplexRasterBlock& value) noexcept;
  };
}  // namespace curf::scene::detail
