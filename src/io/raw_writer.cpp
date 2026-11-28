// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Raw directory writer: binary tensor payloads plus JSON sidecars.
 *
 * RawWriter writes each host-exported pulse, carrier, signal, truth and raster
 * record as raw little-endian tensor files plus a JSON sidecar describing
 * shapes, units, frames, provenance and the signal description. The
 * collection timeline (per-window pulse times, transmission IDs and SRPs) is
 * written once per run as collection-timeline-* payload files with their own
 * sidecar, which every block sidecar names, so sidecars do not grow with the
 * collection length. Every file is
 * listed with its SHA-256 in manifest.json, which is published only after a
 * fully successful run; a failed run keeps its partial output. A dry
 * preflight runs the same serializers without I/O before anything is opened.
 * For SAR the sealed matched reference (and, for TD, each block's history
 * snapshot) is recorded with the image.
 */
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <bit>
#include <cerrno>
#include <cstdio>
#include <curf/contracts/validation.hpp>
#include <curf/io/raw_writer.hpp>
#include <filesystem>
#include <system_error>

namespace curf::scene::detail {
  using namespace processing;
  using radio::JsonBuffer;

  namespace {
    // Partial output is kept for diagnosis.
    inline Status io_error() noexcept {
      return failure(StatusCode::io_error, "raw writer I/O failed; partial output is preserved");
    }

    // Same width as a real digest, so preflight charges the exact bytes.
    constexpr const char* kPreflightDigest =
        "0000000000000000000000000000000000000000000000000000000000000000";

    // Streaming SHA-256 (FIPS 180-4) with fixed storage. Callers add bytes only
    // after they were written successfully.
    struct Sha256 {
      std::array<std::uint32_t, 8> state{0x6a09e667,
                                         0xbb67ae85,
                                         0x3c6ef372,
                                         0xa54ff53a,
                                         0x510e527f,
                                         0x9b05688c,
                                         0x1f83d9ab,
                                         0x5be0cd19};
      std::array<std::uint8_t, 64> pending{};
      std::uint64_t bytes = 0;
      std::size_t used = 0;

      // Compress one 64-byte block. Names follow the standard: k round
      // constants, w message schedule, a..h working variables.
      void block(const std::uint8_t* data) noexcept {
        static constexpr std::uint32_t k[] = {
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
            0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
            0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
            0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
            0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
            0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
            0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
            0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
            0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
            0xc67178f2};
        std::array<std::uint32_t, 64> w{};
        for (std::size_t i = 0; i < 16; ++i)
          w[i] = static_cast<std::uint32_t>(data[4 * i]) << 24 |
                 static_cast<std::uint32_t>(data[4 * i + 1]) << 16 |
                 static_cast<std::uint32_t>(data[4 * i + 2]) << 8 | data[4 * i + 3];
        for (std::size_t i = 16; i < 64; ++i) {
          const std::uint32_t w15 = w[i - 15], w2 = w[i - 2];
          const std::uint32_t s0 = std::rotr(w15, 7) ^ std::rotr(w15, 18) ^ (w15 >> 3);
          const std::uint32_t s1 = std::rotr(w2, 17) ^ std::rotr(w2, 19) ^ (w2 >> 10);
          w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        std::uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
        std::uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
        for (std::size_t i = 0; i < 64; ++i) {
          const std::uint32_t s1 = std::rotr(e, 6) ^ std::rotr(e, 11) ^ std::rotr(e, 25);
          const std::uint32_t choose = (e & f) ^ (~e & g);
          const std::uint32_t t1 = h + s1 + choose + k[i] + w[i];
          const std::uint32_t s0 = std::rotr(a, 2) ^ std::rotr(a, 13) ^ std::rotr(a, 22);
          const std::uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
          const std::uint32_t t2 = s0 + majority;
          h = g;
          g = f;
          f = e;
          e = d + t1;
          d = c;
          c = b;
          b = a;
          a = t1 + t2;
        }
        state[0] += a;
        state[1] += b;
        state[2] += c;
        state[3] += d;
        state[4] += e;
        state[5] += f;
        state[6] += g;
        state[7] += h;
      }

      void add(const void* value, std::size_t count) noexcept {
        const auto* data = static_cast<const std::uint8_t*>(value);
        bytes += count;
        while (count) {
          const std::size_t size = std::min(count, pending.size() - used);
          std::memcpy(pending.data() + used, data, size);
          used += size;
          data += size;
          count -= size;
          if (used == pending.size()) {
            block(pending.data());
            used = 0;
          }
        }
      }

      // Pad, finish and write the lowercase hex digest with a terminating NUL.
      // Finalizes the state, so call it once.
      void hex(char (&out)[65]) noexcept {
        const std::uint64_t bits = bytes * 8;
        pending[used++] = 0x80;
        if (used > 56) {
          std::fill(pending.begin() + used, pending.end(), 0);
          block(pending.data());
          used = 0;
        }
        std::fill(pending.begin() + used, pending.begin() + 56, 0);
        for (std::size_t i = 0; i < 8; ++i)
          pending[63 - i] = static_cast<std::uint8_t>(bits >> (8 * i));
        block(pending.data());
        static constexpr char digits[] = "0123456789abcdef";
        for (std::size_t i = 0; i < 32; ++i) {
          const auto byte = static_cast<std::uint8_t>(state[i / 4] >> (24 - 8 * (i % 4)));
          out[2 * i] = digits[byte >> 4];
          out[2 * i + 1] = digits[byte & 15];
        }
        out[64] = '\0';
      }
    };
    void frame_json(JsonBuffer& json, const SceneFrameInfo& frame) noexcept {
      json.add("{\"crs\":");
      json.bounded_text(frame.crs, sizeof(frame.crs));
      json.add(",\"reference_anchor_m\":");
      json.vector(frame.reference_anchor, 3);
      json.add(",\"recenter_origin_m\":");
      json.vector(frame.recenter_origin, 3);
      json.add("}");
    }

    // File suffix of a dtype's little-endian encoding; null if unsupported.
    const char* dtype_name(DType dtype) noexcept {
      switch (dtype) {
        case DType::i8:
          return "i8";
        case DType::i16:
          return "i16le";
        case DType::u8:
          return "u8";
        case DType::u16:
          return "u16le";
        case DType::u32:
          return "u32le";
        case DType::u64:
          return "u64le";
        case DType::i32:
          return "i32le";
        case DType::i64:
          return "i64le";
        case DType::f32:
          return "f32le";
        case DType::f64:
          return "f64le";
        case DType::c64:
          return "c64le";
        case DType::c128:
          return "c128le";
        case DType::ci16:
          return "ci16le";
        case DType::boolean:
        case DType::f16:
          return nullptr;
      }
      return nullptr;
    }

    // Write every byte, retrying short writes and EINTR.
    Status write_all(int fd, const void* pointer, std::size_t count) noexcept {
      const auto* bytes = static_cast<const std::byte*>(pointer);
      while (count) {
        const ssize_t written = ::write(fd, bytes, count);
        if (written < 0 && errno == EINTR) continue;
        if (written <= 0) return io_error();
        const auto size = static_cast<std::size_t>(written);
        bytes += size;
        count -= size;
      }
      return success();
    }

    // An absent tensor has rank zero, unlike a shaped empty one.
    bool present(const TensorView& value) noexcept { return value.rank != 0; }

    // The run's collection timeline: one sidecar and its payload files, written once.
    constexpr char kTimelineMetadataFile[] = "collection-timeline-metadata.json";

    // A read-only host view of [windows] (columns 1) or [windows, columns]
    // timeline rows; absent when the rows are empty. The writer only reads it.
    template <class T>
    TensorView host_rows(const std::vector<T>& rows,
                         DType dtype,
                         std::int64_t windows,
                         std::int64_t columns) noexcept {
      TensorView view{};
      if (rows.empty()) return view;
      view.data = const_cast<T*>(rows.data());
      view.dtype = dtype;
      view.device = Device::host;
      view.device_id = -1;
      view.rank = columns == 1 ? 1 : 2;
      view.shape[0] = windows;
      if (columns != 1) view.shape[1] = columns;
      return view;
    }
  }  // namespace

  // Keep the first failure through later cleanup.
  Status RawRecordWriter::fail(Status status) noexcept {
    if (is_ok(fault_)) fault_ = status;
    return fault_;
  }

  // Append to the manifest (counted, not written, during preflight). The
  // file limit also covers the closing tail.
  Status RawRecordWriter::manifest_add(std::string_view value) noexcept {
    if (value.size() > file_limit_ - manifest_bytes_)
      return fail(failure(StatusCode::work_limit, "raw writer manifest exceeds file limit"));
    if (!preflight_) {
      const Status status = write_all(manifest_fd_, value.data(), value.size());
      if (!is_ok(status)) return fail(status);
    }
    manifest_bytes_ += value.size();
    return success();
  }

  Status RawRecordWriter::manifest_header() noexcept {
    char data[128];
    JsonBuffer json{data, sizeof(data)};
    json.add(R"({"format_version":1,"run_id":)");
    json.unsigned_integer(run_);
    if (!truth_enabled_) json.add(",\"truth_enabled\":false");
    json.add(",\"files\":[");
    if (!json.valid) return fail(invalid("raw writer manifest header exceeds bound"));
    return manifest_add({data, json.used});
  }

  // Append one {file, bytes, sha256} manifest entry.
  Status RawRecordWriter::manifest_file(const char* name,
                                        std::uint64_t bytes,
                                        const char* digest) noexcept {
    char data[1024];
    JsonBuffer json{data, sizeof(data)};
    if (file_count_) json.add(",");
    json.add("{\"file\":");
    json.quote(name);
    json.add(",\"bytes\":");
    json.unsigned_integer(bytes);
    json.add(",\"sha256\":");
    json.quote(digest);
    json.add("}");
    if (!json.valid) return fail(invalid("raw writer manifest record exceeds bound"));
    Status status = manifest_add({data, json.used});
    if (is_ok(status)) ++file_count_;
    return status;
  }

  // Create a new file in the run directory, write it in chunks, hash what
  // was written and fsync it before adding its manifest entry. A failed
  // file is left in place.
  Status RawRecordWriter::write_file(const char* name,
                                     const void* pointer,
                                     std::size_t count) noexcept {
    if (count > file_limit_ || (!pointer && count))
      return fail(invalid("raw writer payload exceeds file limit"));
    if (preflight_) return manifest_file(name, count, kPreflightDigest);
    const int fd =
        ::openat(directory_fd_, name, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (fd < 0) return fail(io_error());
    Sha256 digest;
    const auto* data = static_cast<const std::byte*>(pointer);
    Status status = success();
    std::size_t done = 0;
    while (done < count && is_ok(status)) {
      const std::size_t size = std::min(chunk_size_, count - done);
      status = write_all(fd, data + done, size);
      if (is_ok(status)) {
        digest.add(data + done, size);
        done += size;
      }
    }
    if (is_ok(status) && ::fsync(fd) != 0) status = io_error();
    if (::close(fd) != 0 && is_ok(status)) status = io_error();
    if (!is_ok(status)) return fail(status);
    char hash[65];
    digest.hex(hash);
    return manifest_file(name, count, hash);
  }

  // block-<index>-<record>-<field>.<suffix>; false if it would not fit.
  bool RawRecordWriter::filename(char (&out)[512],
                                 const char* record,
                                 const char* field,
                                 const char* suffix) const noexcept {
    const int count = std::snprintf(out,
                                    sizeof(out),
                                    "block-%lld-%s-%s.%s",
                                    static_cast<long long>(current_block_),
                                    record,
                                    field,
                                    suffix);
    return count >= 0 && static_cast<std::size_t>(count) < sizeof(out);
  }

  // The description of the written signal stream: its domain, unit, noise
  // power, noise bandwidth, sample rate, quantization step and noise
  // properties after every receiver effect, and the receive
  // controls (record_json.hpp states their time reference).
  void RawRecordWriter::signal_json(JsonBuffer& json) const noexcept {
    if (!execution_.signal_described) return;
    const SignalDescription& signal = execution_.signal;
    json.add(",\"signal_description\":");
    radio::signal_description_json(json, signal);
    if (signal.gate_enabled || signal.blank_count) {
      json.add(",\"receive_controls\":");
      radio::receive_controls_json(json, signal);
    }
  }

  // What the run simulated, as the composition described it: the mechanisms
  // behind the signal (null when its producer published no list), whether the
  // run directory holds carrier records, and the mechanisms behind them. A
  // list is a lower bound when its `complete` flag is false.
  void RawRecordWriter::scene_contents_json(JsonBuffer& json) const noexcept {
    const auto list = [&json](bool listed, const MechanismList& mechanisms) {
      if (!listed) {
        json.add("null");
        return;
      }
      json.add("[");
      for (std::uint32_t i = 0; i < mechanisms.count; ++i) {
        if (i) json.add(",");
        json.quote(mechanisms.type_names[i]);
      }
      json.add("]");
    };
    const bool carriers = execution_.carrier_connected;
    json.add(R"(,"scene_contents":{"signal_mechanisms":)");
    list(execution_.signal_listed, execution_.signal_mechanisms);
    json.add(",\"signal_mechanisms_complete\":");
    json.add(execution_.signal_listed && execution_.signal_mechanisms.complete ? "true" : "false");
    json.add(",\"carriers_recorded\":");
    json.add(carriers ? "true" : "false");
    json.add(",\"carrier_mechanisms\":");
    list(!carriers || execution_.carrier_listed, execution_.carrier_mechanisms);
    json.add(",\"carrier_mechanisms_complete\":");
    json.add(!carriers || (execution_.carrier_listed && execution_.carrier_mechanisms.complete)
                 ? "true"
                 : "false");
    json.add("}");
  }

  // The "execution" object: RNG key, scene contents, scene frame, clocks, the
  // collection timeline and the signal description.
  void RawRecordWriter::execution_json(JsonBuffer& json) noexcept {
    json.add(",\"execution\":");
    if (!execution_set_) {
      json.add("null");
      return;
    }
    json.add("{\"rng_key\":[");
    json.unsigned_integer(execution_.rng.k0);
    json.add(",");
    json.unsigned_integer(execution_.rng.k1);
    json.add(
        "],\"rng_key_role\":\"caller-supplied full-width semantic key; used unchanged\","
        "\"tx_loss\":");
    json.real(execution_.tx_loss);
    if (!truth_enabled_) json.add(",\"truth_enabled\":false");
    json.add(",\"waveform_energy_s\":");
    json.real(execution_.waveform_energy_s);
    if (execution_.physical_fd) {
      // The truth signal power omits |W/Tref|^2, so it stays the nominal
      // link power, not the per-bin output power.
      json.add(
          ",\"signal_product\":\"normalized_waveform_fd_response\","
          "\"fd_fourier_scale_s\":");
      json.real(execution_.fd_fourier_scale_s);
      json.add(",\"fd_noise_interval_s\":");
      json.real(execution_.fd_noise_interval_s);
      json.add(
          ",\"fd_spectrum_units\":\"sqrt(W) after W(nu)/Tref normalization\","
          "\"fd_physical_fourier_units\":\"sqrt(W)*s after multiplying by Tref\","
          "\"fd_observation_time_basis\":\"clock_corrected_srp\","
          "\"truth_signal_power_reference\":\"unweighted_nominal_link_power\"");
    }
    scene_contents_json(json);
    json.add(",\"frame\":");
    frame_json(json, execution_.frame);
    json.add(",\"clocks\":[");
    for (int i = 0; i < execution_.clock_count; ++i) {
      if (i) json.add(",");
      json.add("{\"id\":");
      json.unsigned_integer(execution_.clocks[i].id);
      json.add(",\"origin_gps_ns\":");
      json.integer(execution_.clocks[i].origin.gps_ns);
      json.add("}");
    }
    json.add("],\"phases\":[");
    for (int i = 0; i < execution_.phase_count; ++i) {
      if (i) json.add(",");
      const PhaseReference& phase = execution_.phases[i];
      json.add("{\"id\":");
      json.unsigned_integer(phase.id);
      json.add(",\"clock_id\":");
      json.unsigned_integer(phase.clock_id);
      json.add(",\"origin_gps_ns\":");
      json.integer(phase.origin.gps_ns);
      json.add(",\"phase_cycles\":");
      json.real(phase.phase_cycles);
      json.add("}");
    }
    const radio::TimelineRows& acquisition = *execution_.timeline;
    json.add("],\"collection_id\":");
    json.unsigned_integer(acquisition.collection_id);
    json.add(",\"collection_epoch_gps_ns\":");
    json.integer(acquisition.collection_epoch.gps_ns);
    json.add(",\"collection_first_window\":");
    json.integer(acquisition.first_window);
    json.add(",\"planned_windows\":");
    json.integer(acquisition.planned_windows);
    // The per-window rows are written once per run (see timeline()), so a
    // sidecar's size does not grow with the collection.
    json.add(",\"timeline_metadata\":");
    json.quote(kTimelineMetadataFile);
    json.add(",\"carrier_hz\":");
    json.real(acquisition.carrier_hz);
    json.add(",\"sample_axis0\":");
    json.real(acquisition.axis0);
    json.add(",\"sample_axis_step\":");
    json.real(acquisition.axis_step);
    json.add(",\"tx_phase_ref_id\":");
    json.unsigned_integer(acquisition.tx_phase_ref_id);
    json.add(",\"rx_phase_ref_id\":");
    json.unsigned_integer(acquisition.rx_phase_ref_id);
    signal_json(json);
    json.add("}");
  }

  // Start a sidecar in the metadata buffer, with the common header fields
  // and the execution object.
  JsonBuffer RawRecordWriter::begin(const char* record, ContractId id) noexcept {
    JsonBuffer json{static_cast<char*>(metadata_storage_.data()), metadata_limit_};
    json.add(R"({"format_version":1,"record":)");
    json.quote(record);
    json.add(",\"contract\":");
    radio::contract_json(json, id);
    json.add(",\"run_id\":");
    json.unsigned_integer(run_);
    json.add(",\"block_index\":");
    json.integer(current_block_);
    json.add(R"(,"endianness":"little","complex_encoding":"real,imag IEEE754 pairs")");
    execution_json(json);
    return json;
  }

  // Describe one host tensor of the current block in the sidecar and, if
  // payload is set, write its bytes to the block's file for `field`;
  // otherwise "file" is null (used for an incomplete raster's samples).
  Status RawRecordWriter::tensor(JsonBuffer& json,
                                 const char* record,
                                 const char* field,
                                 const TensorView& view,
                                 bool first,
                                 bool payload) noexcept {
    char output[512];
    const char* encoding = present(view) ? dtype_name(view.dtype) : nullptr;
    const bool named = payload && (encoding != nullptr);
    if (named && !filename(output, record, field, encoding))
      return fail(invalid("raw writer filename exceeds bound"));
    return describe(json, field, view, first, named ? output : nullptr);
  }

  // Describe one host tensor in a sidecar and, unless file is null, write its
  // bytes to that file; a null file is recorded as "file":null.
  Status RawRecordWriter::describe(JsonBuffer& json,
                                   const char* field,
                                   const TensorView& view,
                                   bool first,
                                   const char* file) noexcept {
    if (!first) json.add(",");
    json.add("{\"name\":");
    json.quote(field);
    if (!present(view)) {
      json.add(",\"present\":false}");
      return success();
    }
    Status status = validate_dense_view(view);
    if (!is_ok(status)) return fail(status);
    if (view.device != Device::host && view.device != Device::host_pinned)
      return fail(invalid("raw writer requires explicit completed host exports"));
    TensorLayout layout{};
    status = dense_layout(view.dtype, {view.shape, view.rank}, layout);
    if (!is_ok(status)) return fail(status);
    if (layout.bytes > file_limit_)
      return fail(failure(StatusCode::work_limit, "raw writer planned tensor exceeds file limit"));
    const char* encoding = dtype_name(view.dtype);
    if (!encoding) return fail(unsupported("raw writer tensor dtype is unsupported"));
    json.add(R"(,"present":true,"encoding":)");
    json.quote(encoding);
    json.add(",\"dtype\":");
    json.unsigned_integer(static_cast<unsigned>(view.dtype));
    json.add(",\"shape\":[");
    for (std::size_t i = 0; i < view.rank; ++i) {
      if (i) json.add(",");
      json.integer(view.shape[i]);
    }
    json.add("],\"element_strides\":[");
    for (std::size_t i = 0; i < view.rank; ++i) {
      if (i) json.add(",");
      json.integer(layout.strides[i]);
    }
    json.add("],\"bytes\":");
    json.unsigned_integer(layout.bytes);
    json.add(",\"file\":");
    if (file) {
      json.quote(file);
      status = write_file(file, view.data, layout.bytes);
      if (!is_ok(status)) return status;
    } else
      json.add("null");
    json.add("}");
    return json.valid ? success()
                      : fail(failure(StatusCode::work_limit, "raw writer metadata exceeds limit"));
  }

  // Write the collection timeline once per run: the per-window pulse times,
  // transmission IDs and SRPs as payload files, described by one sidecar
  // that every block's "execution" object names. Its size grows with the
  // planned windows only through the payload files, which are written from
  // the borrowed rows in chunks, so no metadata or pool buffer grows with
  // the collection. Preflight counts the files without writing them.
  Status RawRecordWriter::timeline() noexcept {
    if (timeline_written_) return success();
    if (!execution_set_) return fail(invalid("raw writer timeline requires execution metadata"));
    const radio::TimelineRows& rows = *execution_.timeline;
    const std::int64_t windows = rows.planned_windows;
    if (!rows.srp_scene_m.empty() &&
        rows.srp_scene_m.size() != static_cast<std::size_t>(windows) * 3)
      return fail(invalid("raw writer timeline SRP rows differ from planned windows"));
    JsonBuffer json{static_cast<char*>(metadata_storage_.data()), metadata_limit_};
    json.add(R"({"format_version":1,"record":"collection_timeline","run_id":)");
    json.unsigned_integer(run_);
    json.add(",\"collection_id\":");
    json.unsigned_integer(rows.collection_id);
    json.add(",\"collection_first_window\":");
    json.integer(rows.first_window);
    json.add(",\"planned_windows\":");
    json.integer(windows);
    json.add(R"(,"endianness":"little","units":{"pulse_times_s":"s","srp_scene_m":"m"})");
    json.add(",\"tensors\":[");
    struct Rows {
      const char* field;
      const char* file;
      TensorView view;
    };
    const Rows tensors[] = {{"pulse_times_s",
                             "collection-timeline-pulse_times_s.f64le",
                             host_rows(rows.pulse_times_s, DType::f64, windows, 1)},
                            {"transmission_ids",
                             "collection-timeline-transmission_ids.i64le",
                             host_rows(rows.transmission_ids, DType::i64, windows, 1)},
                            {"srp_scene_m",
                             "collection-timeline-srp_scene_m.f64le",
                             host_rows(rows.srp_scene_m, DType::f64, windows, 3)}};
    bool first = true;
    for (const Rows& entry : tensors) {
      const Status status = describe(json,
                                     entry.field,
                                     entry.view,
                                     first,
                                     present(entry.view) ? entry.file : nullptr);
      if (!is_ok(status)) return status;
      first = false;
    }
    json.add("]}\n");
    if (!json.valid)
      return fail(failure(StatusCode::work_limit, "raw writer metadata exceeds limit"));
    const Status status = write_file(kTimelineMetadataFile, json.data, json.used);
    if (is_ok(status) && !preflight_) timeline_written_ = true;
    return status;
  }

  // Close the JSON object and write it as the record's metadata file.
  Status RawRecordWriter::sidecar(const char* record, JsonBuffer& json) noexcept {
    json.add("}\n");
    if (!json.valid)
      return fail(failure(StatusCode::work_limit, "raw writer metadata exceeds limit"));
    char output[512];
    if (!filename(output, record, "metadata", "json"))
      return fail(invalid("raw writer filename exceeds bound"));
    return write_file(output, json.data, json.used);
  }

  RawRecordWriter::RawRecordWriter(const RawWriterOptions& options)
      : file_limit_(options.file_limit),
        metadata_limit_(options.metadata_limit),
        chunk_size_(options.chunk_size),
        truth_enabled_(options.truth_enabled) {
    std::memcpy(directory_, options.directory, sizeof(directory_));
    const auto* end = static_cast<const char*>(std::memchr(directory_, 0, sizeof(directory_)));
    if (!end || end - directory_ <= 1 || directory_[0] != '/' || end[-1] == '/') {
      fault_ = invalid("raw writer needs an absolute bounded output directory");
      return;
    }
    const std::string_view path(directory_, end - directory_);
    if (path.find("/../") != std::string_view::npos || path.find("/./") != std::string_view::npos ||
        path.ends_with("/..") || path.ends_with("/."))
      fault_ = invalid("raw writer path must not contain parent/current components");
    if (!file_limit_ || file_limit_ > 67108864 || !metadata_limit_ || metadata_limit_ > 262144 ||
        !chunk_size_ || chunk_size_ > 65536)
      fault_ = invalid("raw writer size limits or overwrite differs");
  }

  Status RawRecordWriter::check_path() noexcept {
    if (!is_ok(fault_)) return fault_;
    if (prepared_) return invalid("raw writer is already prepared");
    // These checks are advisory; mkdir and O_EXCL still catch races at open.
    struct stat leaf {};
    if (::lstat(directory_, &leaf) == 0) return invalid("raw writer output leaf already exists");
    if (errno != ENOENT) return io_error();
    char parent[sizeof(directory_)]{};
    const char* slash = std::strrchr(directory_, '/');
    const auto length = static_cast<std::size_t>(slash - directory_);
    if (!length)
      parent[0] = '/';
    else
      std::memcpy(parent, directory_, length);
    struct stat parent_info {};
    if (::stat(parent, &parent_info) != 0) {
      if (errno != ENOENT) return io_error();
    } else if (!S_ISDIR(parent_info.st_mode))
      return invalid("raw writer output parent is not a directory");
    if constexpr (std::endian::native != std::endian::little)
      return unsupported("raw writer requires a little-endian host");
    return success();
  }

  Status RawRecordWriter::prepare(std::uint64_t run_id, Tensor chunk, Tensor metadata) noexcept {
    if (prepared_) return invalid("raw writer is already prepared");
    const Status path_status = check_path();
    if (!is_ok(path_status)) return path_status;
    const auto valid_buffer = [](const Tensor& buffer, std::size_t bytes) {
      return buffer.valid() && buffer.dtype() == DType::u8 && buffer.device() == Device::host &&
             buffer.dense() && buffer.data() != nullptr && buffer.layout().bytes >= bytes;
    };
    if (!valid_buffer(chunk, chunk_size_) || !valid_buffer(metadata, metadata_limit_))
      return invalid("raw writer host buffers differ");
    chunk_ = std::move(chunk);
    metadata_storage_ = std::move(metadata);
    return complete_prepare(run_id);
  }

  Status RawRecordWriter::complete_prepare(std::uint64_t run_id) noexcept {
    run_ = run_id;
    prepared_ = true;
    return success();
  }

  // Callers close explicitly; this is a best-effort fallback.
  RawRecordWriter::~RawRecordWriter() { (void)close(); }

  // Check that the parent, if it exists, is a directory and that the output
  // directory does not exist, then allocate the chunk and metadata buffers.
  // Creates nothing on disk; open() creates missing parents.
  bool RawRecordWriter::accepts(ContractId id) const noexcept {
    return id == kPulseBlockId || id == kCarrierBatchId || id == kSignalBlockId ||
           (truth_enabled_ && id == kTruthRecordId) || id == kComplexRasterBlockId;
  }

  // On failure the descriptors stay open for close().
  Status RawRecordWriter::open(std::uint64_t run_id) noexcept {
    if (!prepared_ || opened_ || closed_ || run_id != run_)
      return invalid("raw writer open run or lifecycle differs");
    if (!is_ok(fault_)) return fault_;
    // Create missing parent directories, as the signal and detection writers do.
    try {
      std::error_code error;
      std::filesystem::create_directories(std::filesystem::path(directory_).parent_path(), error);
      if (error) return fail(io_error());
    } catch (...) {
      return fail(failure(StatusCode::out_of_memory, "raw writer path allocation failed"));
    }
    if (::mkdir(directory_, 0700) != 0) return fail(io_error());
    directory_fd_ = ::open(directory_, O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
    if (directory_fd_ < 0) return fail(io_error());
    manifest_fd_ = ::openat(directory_fd_,
                            "manifest.partial",
                            O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW,
                            0600);
    if (manifest_fd_ < 0) return fail(io_error());
    opened_ = true;
    return manifest_header();
  }

  // Keep the execution metadata (its timeline rows are shared) after checking
  // that the execution object fits the metadata buffer.
  Status RawRecordWriter::set_execution(const WriterExecution& value) noexcept {
    if (closed_ || !prepared_ || !value.timeline || value.timeline->planned_windows < 1 ||
        value.timeline->pulse_times_s.size() !=
            static_cast<std::size_t>(value.timeline->planned_windows) ||
        value.timeline->transmission_ids.size() != value.timeline->pulse_times_s.size() ||
        value.clock_count < 0 || value.clock_count > 8 || value.phase_count < 0 ||
        value.phase_count > 8 || !std::isfinite(value.tx_loss) || value.tx_loss < 1 ||
        value.truth_enabled != truth_enabled_ ||
        value.signal_mechanisms.count > MechanismList::kMaxCount ||
        value.carrier_mechanisms.count > MechanismList::kMaxCount)
      return invalid("raw writer execution metadata differs");
    if (value.signal_described && value.signal.domain != value.timeline->domain)
      return invalid("raw writer signal description domain differs");
    execution_ = value;
    execution_set_ = true;
    JsonBuffer capacity{static_cast<char*>(metadata_storage_.data()), metadata_limit_};
    execution_json(capacity);
    if (!capacity.valid) {
      execution_set_ = false;
      return failure(StatusCode::work_limit,
                     "signal description and timeline exceed metadata capacity");
    }
    return success();
  }

  // Keep the sealed reference's views after checking its identity, scales
  // and pinned host shapes. The write stage already matched its models.
  Status RawRecordWriter::set_sar_reference(const SarImageReferenceProfile& value) noexcept {
    const bool td = value.input_law == SarReferenceInputLaw::td_sampled_zoh;
    if (!prepared_ || closed_ || !execution_set_ || !value.signal.timeline ||
        (!td && !execution_.physical_fd) ||
        (td && execution_.timeline->domain != Domain::fast_time) || value.run_id != run_ ||
        value.signal.product !=
            (td ? SignalProduct::received_td_iq : SignalProduct::normalized_waveform_fd_response) ||
        value.signal.timeline->collection_id != execution_.timeline->collection_id ||
        value.signal.timeline->sample_count != execution_.timeline->sample_count ||
        value.signal.timeline->planned_windows != execution_.timeline->planned_windows ||
        value.signal.fd_fourier_scale_s != execution_.fd_fourier_scale_s ||
        value.signal.fd_noise_interval_s != execution_.fd_noise_interval_s ||
        !std::isfinite(value.denominator) || value.denominator <= 0 ||
        !std::isfinite(value.sum_scale) || value.sum_scale <= 0)
      return fail(invalid("raw writer SAR reference identity/scales differ"));
    const std::int64_t frequency_count =
        td ? value.td.frequency_count : execution_.timeline->sample_count;
    const auto pulse_count = static_cast<std::int32_t>(execution_.timeline->planned_windows);
    Status status = processing::shape(value.waveform_weights,
                                      DType::c64,
                                      Device::host_pinned,
                                      {frequency_count});
    if (is_ok(status))
      status = processing::shape(value.frequency_weights,
                                 DType::f64,
                                 Device::host_pinned,
                                 {frequency_count});
    if (is_ok(status))
      status =
          processing::shape(value.pulse_weights, DType::f64, Device::host_pinned, {pulse_count});
    if (!is_ok(status)) return fail(status);
    sar_reference_ = value;
    sar_reference_set_ = true;
    sar_td_snapshot_set_ = false;
    return success();
  }

  // Keep this block's TD snapshot after checking its window and shapes.
  // The write stage's image input makes it ready; no CUDA wait here.
  Status RawRecordWriter::set_sar_td_snapshot(const BlockHeader& header,
                                              const SarTdSnapshot& value) noexcept {
    if (!sar_reference_set_ || sar_reference_.input_law != SarReferenceInputLaw::td_sampled_zoh ||
        header.run_id != run_ || header.receiver_id != sar_reference_.signal.timeline->receiver_id)
      return fail(invalid("raw writer SAR TD snapshot reference differs"));
    const radio::TimelineRows& timing = *sar_reference_.signal.timeline;
    if (header.window_begin < timing.first_window || header.window_count < 1 ||
        header.window_begin - timing.first_window > timing.planned_windows ||
        header.window_count > timing.planned_windows - (header.window_begin - timing.first_window))
      return fail(invalid("raw writer SAR TD snapshot window differs"));
    Status status = processing::shape(value.history,
                                      DType::c64,
                                      Device::host_pinned,
                                      {header.window_count, sar_reference_.td.frequency_count});
    if (is_ok(status))
      status = processing::shape(value.tx_phase_centers,
                                 DType::f64,
                                 Device::host_pinned,
                                 {header.window_count, 3});
    if (is_ok(status))
      status = processing::shape(value.rx_phase_centers,
                                 DType::f64,
                                 Device::host_pinned,
                                 {header.window_count, 3});
    if (!is_ok(status)) return fail(status);
    sar_td_snapshot_ = value;
    sar_td_snapshot_header_ = header;
    sar_td_snapshot_set_ = true;
    return success();
  }

  // Mark an upstream failure so close() cannot publish the manifest.
  Status RawRecordWriter::abort(Status status) noexcept { return fail(status); }

  // Run every serializer and the manifest accounting without I/O, then
  // restore the bookkeeping. Validation failures are kept.
  Status RawRecordWriter::check_preflight() const noexcept {
    if (!prepared_ || closed_ || !is_ok(fault_))
      return is_ok(fault_) ? invalid("raw writer preflight lifecycle differs") : fault_;
    return success();
  }

  Status RawRecordWriter::preflight(const RawRecordSet& values) noexcept {
    const Status lifecycle = check_preflight();
    if (!is_ok(lifecycle)) return lifecycle;
    const auto* pulse_block = values.pulse;
    const auto* carrier_batch = values.carrier;
    const auto* signal_block = values.signal;
    const auto* truth_record = values.truth;
    const auto* raster_block = values.raster;
    if (!pulse_block || !signal_block || (truth_enabled_ && !truth_record) ||
        (!truth_enabled_ && truth_record) ||
        (execution_set_ && execution_.carrier_connected != (carrier_batch != nullptr)))
      return fail(invalid("raw writer preflight exact contracts differ"));

    const std::int64_t saved_block = current_block_;
    const std::uint64_t saved_manifest_bytes = manifest_bytes_;
    const std::uint64_t saved_file_count = file_count_;
    preflight_ = true;
    Status status = opened_ ? success() : manifest_header();
    if (is_ok(status)) status = timeline();
    if (is_ok(status)) status = pulse(*pulse_block);
    if (is_ok(status) && carrier_batch) status = carrier(*carrier_batch);
    if (is_ok(status)) status = signal(*signal_block);
    if (is_ok(status) && truth_record) status = truth(*truth_record);
    if (is_ok(status) && raster_block) status = raster(*raster_block);
    if (is_ok(status)) status = manifest_add("],\"complete\":true}\n");
    preflight_ = false;
    current_block_ = saved_block;
    manifest_bytes_ = saved_manifest_bytes;
    file_count_ = saved_file_count;
    return status;
  }

  // Each serializer validates its record before reading any tensor.
  Status RawRecordWriter::write(ContractId id, const void* value) noexcept {
    if (!prepared_ || !opened_ || closed_ || !value || !accepts(id))
      return fail(invalid("raw writer write lifecycle or exact contract differs"));
    if (!is_ok(fault_)) return fault_;
    const Status status = timeline();
    if (!is_ok(status)) return status;
    if (id == kPulseBlockId) return pulse(*static_cast<const PulseBlock*>(value));
    if (id == kCarrierBatchId) return carrier(*static_cast<const CarrierBatch*>(value));
    if (id == kSignalBlockId) return signal(*static_cast<const SignalBlock*>(value));
    if (id == kTruthRecordId) return truth(*static_cast<const TruthRecord*>(value));
    return raster(*static_cast<const ComplexRasterBlock*>(value));
  }

  // Finish the manifest (complete only without faults and with every
  // planned window received), sync everything and, on success, rename it
  // to manifest.json. If that publication fails afterwards, rename it back
  // and mark it failed. Payload files are always kept. Idempotent.
  Status RawRecordWriter::close() noexcept {
    if (closed_) return fault_;
    closed_ = true;
    if (!opened_) {
      if (manifest_fd_ >= 0) {
        if (::close(manifest_fd_) != 0) (void)fail(io_error());
        manifest_fd_ = -1;
      }
      if (directory_fd_ >= 0) {
        if (::close(directory_fd_) != 0) (void)fail(io_error());
        directory_fd_ = -1;
      }
      return fault_;
    }
    if (execution_set_ && received_windows_ != execution_.timeline->planned_windows)
      (void)fail(invalid("raw writer collection is incomplete at close"));
    const bool complete = is_ok(fault_);
    const std::string_view tail = complete ? std::string_view("],\"complete\":true}\n")
                                           : std::string_view("],\"complete\":false}\n");
    if (tail.size() <= file_limit_ - manifest_bytes_) {
      const Status status = write_all(manifest_fd_, tail.data(), tail.size());
      if (!is_ok(status))
        (void)fail(status);
      else
        manifest_bytes_ += tail.size();
    } else
      (void)fail(failure(StatusCode::work_limit, "raw writer manifest exceeds file limit"));
    if (::fsync(manifest_fd_) != 0) (void)fail(io_error());
    if (::close(manifest_fd_) != 0) (void)fail(io_error());
    manifest_fd_ = -1;
    // Sync the directory entries before publishing.
    if (::fsync(directory_fd_) != 0) (void)fail(io_error());
    bool published = false;
    if (is_ok(fault_)) {
      if (::renameat(directory_fd_, "manifest.partial", directory_fd_, "manifest.json") != 0)
        (void)fail(io_error());
      else
        published = true;
    }
    if (published && ::fsync(directory_fd_) != 0) (void)fail(io_error());
    if (::close(directory_fd_) != 0) (void)fail(io_error());
    directory_fd_ = -1;
    if (published && !is_ok(fault_)) {
      // The directory descriptor is closed (even a failed close may have
      // released it), so roll back through absolute paths.
      char final_path[sizeof(directory_) + sizeof("/manifest.json")]{};
      char partial_path[sizeof(directory_) + sizeof("/manifest.partial")]{};
      const int final_count =
          std::snprintf(final_path, sizeof(final_path), "%s/manifest.json", directory_);
      const int partial_count =
          std::snprintf(partial_path, sizeof(partial_path), "%s/manifest.partial", directory_);
      if (final_count < 0 || static_cast<std::size_t>(final_count) >= sizeof(final_path) ||
          partial_count < 0 || static_cast<std::size_t>(partial_count) >= sizeof(partial_path) ||
          ::rename(final_path, partial_path) != 0) {
        fault_ = failure(StatusCode::io_error,
                         "raw writer final publication failed and rollback failed; run is failed");
      } else {
        // The failed tail without its newline has the same length as the
        // successful tail, so overwriting in place keeps the file size.
        constexpr std::string_view successful_tail = "],\"complete\":true}\n";
        constexpr std::string_view failed_tail = "],\"complete\":false}";
        static_assert(successful_tail.size() == failed_tail.size());
        const int partial_fd = ::open(partial_path, O_WRONLY | O_CLOEXEC | O_NOFOLLOW);
        if (partial_fd < 0) {
          fault_ = failure(StatusCode::io_error,
                           "raw writer restored partial name but could not mark its failed tail");
        } else {
          const auto offset = static_cast<off_t>(manifest_bytes_ - successful_tail.size());
          if (::lseek(partial_fd, offset, SEEK_SET) != offset ||
              !is_ok(write_all(partial_fd, failed_tail.data(), failed_tail.size())))
            fault_ = failure(StatusCode::io_error,
                             "raw writer restored partial name but failed-tail write failed");
          if (::fsync(partial_fd) != 0)
            fault_ = failure(StatusCode::io_error,
                             "raw writer restored partial manifest but failed-tail sync failed");
          if (::close(partial_fd) != 0)
            fault_ = failure(StatusCode::io_error,
                             "raw writer restored partial manifest but failed-tail close failed");
        }
        const int rollback_fd = ::open(directory_, O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
        if (rollback_fd < 0) {
          fault_ = failure(StatusCode::io_error,
                           "raw writer restored partial manifest but rollback sync could not open");
        } else {
          if (::fsync(rollback_fd) != 0)
            fault_ = failure(StatusCode::io_error,
                             "raw writer restored partial manifest but rollback sync failed");
          if (::close(rollback_fd) != 0)
            fault_ = failure(StatusCode::io_error,
                             "raw writer restored partial manifest but rollback close failed");
        }
      }
    }
    return fault_;
  }

  // Pulse sidecar and tensors. Received windows are counted only after a
  // real (not preflight) sidecar write succeeds.
  Status RawRecordWriter::pulse(const PulseBlock& value) noexcept {
    Status status = validate(value, ContractLocation::host_export);
    if (!is_ok(status)) return fail(status);
    if (value.header.run_id != run_ || value.header.block_index < 0)
      return fail(invalid("raw writer pulse run identity differs"));
    if (execution_set_ &&
        (value.header.window_begin != execution_.timeline->first_window + received_windows_ ||
         value.header.window_count > execution_.timeline->planned_windows - received_windows_))
      return fail(invalid("raw writer collection windows differ"));
    current_block_ = value.header.block_index;
    JsonBuffer json = begin("pulse", kPulseBlockId);
    json.add(",\"header\":");
    radio::block_header_json(json, value.header);
    json.add(
        ",\"units\":{\"time\":\"s relative to block epoch\",\"position\":\"m scene frame\","
        "\"velocity\":\"m/s\",\"carrier_hz\":\"Hz\",\"peak_power_w\":\"W\","
        "\"attitude\":\"body-to-scene unit quaternion\"}");
    if (execution_.physical_fd && (value.header.presence & kHasSarGroup)) {
      // Observation intervals on the clock-corrected SRP basis, not the raw
      // RX clock; the raw oscillator phase stays in the IQ. null marks an
      // interval whose endpoints overflow.
      json.add(",\"fd_observation_intervals_s\":[");
      for (int i = 0; i < value.header.window_count; ++i) {
        if (i) json.add(",");
        const double toa1_s = static_cast<const double*>(value.sar.TOA1.data)[i];
        const double toa2_s = static_cast<const double*>(value.sar.TOA2.data)[i];
        const double interval_begin_s = toa1_s + execution_.fd_support_begin_s;
        const double interval_end_s = interval_begin_s + execution_.fd_noise_interval_s;
        if (std::isfinite(interval_begin_s) && std::isfinite(interval_end_s)) {
          json.add("{\"begin\":");
          json.real(interval_begin_s);
          json.add(",\"end\":");
          json.real(interval_end_s);
          json.add(",\"complete_support\":");
          const double width_s = execution_.fd_support_end_s - execution_.fd_support_begin_s;
          const double total_support = width_s + (toa2_s - toa1_s);
          json.add(std::isfinite(total_support) && total_support <= execution_.fd_noise_interval_s
                       ? "true"
                       : "false");
          json.add("}");
        } else
          json.add("null");
      }
      json.add("]");
    }
    json.add(",\"channels\":[");
    for (std::int64_t i = 0; i < value.channels.shape[0]; ++i) {
      ChannelInfo channel{};
      std::memcpy(&channel,
                  static_cast<const std::byte*>(value.channels.data) +
                      static_cast<std::size_t>(i) * sizeof(channel),
                  sizeof(channel));
      if (i) json.add(",");
      json.add("{\"phase_center_body_m\":");
      json.vector(channel.phase_center_body, 3);
      json.add(",\"pol_channel\":");
      json.unsigned_integer(channel.pol_channel);
      json.add(",\"window_offset_s\":");
      json.real(channel.window_offset_s);
      json.add(",\"gain\":[");
      json.real(channel.gain.real());
      json.add(",");
      json.real(channel.gain.imag());
      json.add("]}");
    }
    // The transmit antenna table, when the block carries one: row
    // tx_tx_config_id of a transmission is its antenna.
    if (value.tx_antennas.data) {
      json.add("],\"tx_antennas\":[");
      for (std::int64_t i = 0; i < value.tx_antennas.shape[0]; ++i) {
        TxAntennaInfo antenna{};
        std::memcpy(&antenna,
                    static_cast<const std::byte*>(value.tx_antennas.data) +
                        static_cast<std::size_t>(i) * sizeof(antenna),
                    sizeof(antenna));
        if (i) json.add(",");
        json.add("{\"phase_center_body_m\":");
        json.vector(antenna.phase_center_body, 3);
        json.add("}");
      }
    }
    json.add("],\"pol_channels\":[");
    for (std::int64_t i = 0; i < value.pol_channels.shape[0]; ++i) {
      PolChannelInfo channel{};
      std::memcpy(&channel,
                  static_cast<const std::byte*>(value.pol_channels.data) +
                      static_cast<std::size_t>(i) * sizeof(channel),
                  sizeof(channel));
      if (i) json.add(",");
      json.add("{\"rx_pattern_id\":");
      json.unsigned_integer(channel.rx_pattern_id);
      json.add(",\"nominal_jones\":[");
      for (int component = 0; component < 2; ++component) {
        if (component) json.add(",");
        json.add("[");
        json.real(channel.nominal_jones[component].real());
        json.add(",");
        json.real(channel.nominal_jones[component].imag());
        json.add("]");
      }
      json.add("]}");
    }
    json.add("],\"tensors\":[");
    bool first = true;
#define PT_PULSE(field, label)                                 \
  do {                                                         \
    status = tensor(json, "pulse", label, value.field, first); \
    first = false;                                             \
    if (!is_ok(status)) return status;                         \
  } while (false)
    PT_PULSE(tx.transmission_id, "tx_transmission_id");
    PT_PULSE(tx.transmitter_id, "tx_transmitter_id");
    PT_PULSE(tx.kind, "tx_kind");
    PT_PULSE(tx.TxTime, "tx_TxTime");
    PT_PULSE(tx.TxPos, "tx_TxPos");
    PT_PULSE(tx.TxVel, "tx_TxVel");
    PT_PULSE(tx.TxAtt, "tx_TxAtt");
    PT_PULSE(tx.tx_config_id, "tx_tx_config_id");
    PT_PULSE(tx.waveform_id, "tx_waveform_id");
    PT_PULSE(tx.beam_cmd_id, "tx_beam_cmd_id");
    PT_PULSE(tx.tx_pattern_id, "tx_tx_pattern_id");
    PT_PULSE(tx.tx_phase_ref_id, "tx_tx_phase_ref_id");
    if (value.tx.code_phase_cycles.rank) PT_PULSE(tx.code_phase_cycles, "tx_code_phase_cycles");
    PT_PULSE(tx.carrier_hz, "tx_carrier_hz");
    PT_PULSE(tx.peak_power_w, "tx_peak_power_w");
    PT_PULSE(tx.TxPosReported, "tx_TxPosReported");
    PT_PULSE(tx.TxVelReported, "tx_TxVelReported");
    PT_PULSE(tx.TxAttReported, "tx_TxAttReported");
    PT_PULSE(windows.NominalTx, "windows_NominalTx");
    PT_PULSE(windows.RcvTime, "windows_RcvTime");
    PT_PULSE(windows.RcvPos, "windows_RcvPos");
    PT_PULSE(windows.RcvVel, "windows_RcvVel");
    PT_PULSE(windows.RcvAtt, "windows_RcvAtt");
    PT_PULSE(windows.SC0, "windows_SC0");
    PT_PULSE(windows.SCSS, "windows_SCSS");
    PT_PULSE(windows.RxBeamId, "windows_RxBeamId");
    PT_PULSE(windows.RxPhaseRefId, "windows_RxPhaseRefId");
    PT_PULSE(windows.AmpSF, "windows_AmpSF");
    PT_PULSE(windows.BlankBegin, "windows_BlankBegin");
    PT_PULSE(windows.BlankEnd, "windows_BlankEnd");
    PT_PULSE(windows_reported.RcvPos, "windows_reported_RcvPos");
    PT_PULSE(windows_reported.RcvVel, "windows_reported_RcvVel");
    PT_PULSE(windows_reported.RcvAtt, "windows_reported_RcvAtt");
    PT_PULSE(sar.SRPPos, "sar_SRPPos");
    PT_PULSE(sar.aFDOP, "sar_aFDOP");
    PT_PULSE(sar.aFRR1, "sar_aFRR1");
    PT_PULSE(sar.aFRR2, "sar_aFRR2");
    PT_PULSE(sar.TOA1, "sar_TOA1");
    PT_PULSE(sar.TOA2, "sar_TOA2");
    PT_PULSE(sar.TDTropoSRP, "sar_TDTropoSRP");
    PT_PULSE(sar.SIGNAL, "sar_SIGNAL");
    PT_PULSE(device.anchor, "device_anchor");
    PT_PULSE(device.transmission_id, "device_transmission_id");
    PT_PULSE(device.tx_time, "device_tx_time");
    PT_PULSE(device.tx_pos, "device_tx_pos");
    PT_PULSE(device.tx_vel, "device_tx_vel");
    PT_PULSE(device.tx_att, "device_tx_att");
    PT_PULSE(device.carrier_hz, "device_carrier_hz");
    PT_PULSE(device.waveform_id, "device_waveform_id");
    PT_PULSE(device.beam_cmd_id, "device_beam_cmd_id");
    PT_PULSE(device.tx_pattern_id, "device_tx_pattern_id");
    PT_PULSE(device.tx_phase_ref_id, "device_tx_phase_ref_id");
    if (value.device.code_phase_cycles.rank)
      PT_PULSE(device.code_phase_cycles, "device_code_phase_cycles");
    PT_PULSE(device.peak_power_w, "device_peak_power_w");
    PT_PULSE(device.nominal_tx, "device_nominal_tx");
    PT_PULSE(device.rcv_time, "device_rcv_time");
    PT_PULSE(device.rcv_pos, "device_rcv_pos");
    PT_PULSE(device.rcv_vel, "device_rcv_vel");
    PT_PULSE(device.rcv_att, "device_rcv_att");
    PT_PULSE(device.rx_phase_ref_id, "device_rx_phase_ref_id");
    PT_PULSE(device.sc0, "device_sc0");
    PT_PULSE(device.scss, "device_scss");
    PT_PULSE(device.srp, "device_srp");
    PT_PULSE(device.blank_begin, "device_blank_begin");
    PT_PULSE(device.blank_end, "device_blank_end");
    PT_PULSE(device.rx_phase_center, "device_rx_phase_center");
#undef PT_PULSE
    json.add("]");
    status = sidecar("pulse", json);
    if (is_ok(status) && !preflight_) {
      if (first_window_ < 0) first_window_ = value.header.window_begin;
      received_windows_ += value.header.window_count;
    }
    return status;
  }

  Status RawRecordWriter::carrier(const CarrierBatch& value) noexcept {
    Status status = validate(value, ContractLocation::host_export);
    if (!is_ok(status)) return fail(status);
    if (value.header.block_index >
        static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()))
      return fail(invalid("raw writer carrier block identity exceeds range"));
    current_block_ = static_cast<std::int64_t>(value.header.block_index);
    JsonBuffer json = begin("carrier", kCarrierBatchId);
    const CarrierBatchHeader& header = value.header;
    json.add(R"(,"header":{"contract":)");
    radio::contract_json(json, header.contract);
    json.add(",\"block_index\":");
    json.unsigned_integer(header.block_index);
    json.add(",\"mechanism_id\":");
    json.unsigned_integer(header.mechanism_id);
    json.add(",\"presence\":");
    json.unsigned_integer(header.presence);
    json.add(",\"applied\":");
    json.unsigned_integer(header.applied);
    json.add(",\"layout\":");
    json.unsigned_integer(static_cast<unsigned>(header.layout));
    json.add(",\"freq_dep\":");
    json.unsigned_integer(static_cast<unsigned>(header.freq_dep));
    json.add(",\"end_of_block\":");
    json.unsigned_integer(header.end_of_block);
    json.add(",\"amp_form\":");
    json.unsigned_integer(static_cast<unsigned>(header.amp_form));
    json.add(",\"alpha_num\":");
    json.integer(header.alpha_num);
    json.add(",\"alpha_den\":");
    json.integer(header.alpha_den);
    json.add(",\"n_tx\":");
    json.integer(header.n_tx);
    json.add(",\"n_ch\":");
    json.integer(header.n_ch);
    json.add(",\"n_carriers\":");
    json.integer(header.n_carriers);
    json.add(",\"sub_batch\":");
    json.integer(header.sub_batch);
    json.add(",\"n_pol\":");
    json.integer(header.n_pol);
    json.add(",\"n_terms\":");
    json.integer(header.n_terms);
    json.add(
        "},\"units\":{\"anchor\":\"m scene frame\",\"entry_pos\":\"m relative to anchor\","
        "\"exit_pos\":\"m relative to anchor\",\"internal_path\":\"m\","
        "\"velocity\":\"m/s\",\"amplitude\":\"projected physical scattering coefficient\"}");
    json.add(",\"tensors\":[");
    bool first = true;
#define PT_CARRIER(field)                                                \
  do {                                                                   \
    status = tensor(json, "carrier", #field, value.arrays.field, first); \
    first = false;                                                       \
    if (!is_ok(status)) return status;                                   \
  } while (false)
    PT_CARRIER(anchor);
    PT_CARRIER(entry_pos);
    PT_CARRIER(exit_pos);
    PT_CARRIER(internal_path);
    PT_CARRIER(velocity);
    PT_CARRIER(amplitude);
    PT_CARRIER(freq_table_id);
    PT_CARRIER(spectral_curve_id);
    PT_CARRIER(tec);
    PT_CARRIER(source_emission);
    PT_CARRIER(instance_id);
    PT_CARRIER(class_id);
    PT_CARRIER(bounce_order);
#undef PT_CARRIER
    json.add("]");
    return sidecar("carrier", json);
  }

  Status RawRecordWriter::signal(const SignalBlock& value) noexcept {
    Status status = validate(value, false);
    if (!is_ok(status)) return fail(status);
    if (value.header.block_index >
        static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()))
      return fail(invalid("raw writer signal block identity exceeds range"));
    current_block_ = static_cast<std::int64_t>(value.header.block_index);
    JsonBuffer json = begin("signal", kSignalBlockId);
    json.add(",\"header\":");
    radio::signal_header_json(json, value.header);
    json.add(
        ",\"units\":{\"data\":\"SampleUnit enum in header\","
        "\"noise_power\":\"sample unit squared\",\"phase_sgn\":\"exp(j*2*pi*f*t) convention\"}");
    json.add(",\"tensors\":[");
    status = tensor(json, "signal", "data", value.data, true);
    if (!is_ok(status)) return status;
    json.add("]");
    return sidecar("signal", json);
  }

  // Nonfinite signal powers stay in the f64 payload; the sidecar only counts
  // them, since JSON has no representation for them.
  Status RawRecordWriter::truth(const TruthRecord& value) noexcept {
    if (!truth_enabled_) return fail(invalid("raw writer truth is disabled for this run"));
    Status status = validate(value);
    if (!is_ok(status)) return fail(status);
    if (value.header.run_id != run_) return fail(invalid("raw writer truth run identity differs"));
    current_block_ = value.header.block_index;
    JsonBuffer json = begin("truth", kTruthRecordId);
    json.add(",\"header\":");
    radio::block_header_json(json, value.header);
    json.add(
        ",\"units\":{\"time\":\"s relative to block epoch\",\"position\":\"m scene frame\","
        "\"velocity\":\"m/s\",\"energy\":\"J\",\"range\":\"two-leg path/2 in "
        "m\",\"leg_ranges\":\"m\","
        "\"doppler\":\"Hz\",\"angles\":\"rad\",\"signal_power\":\"W at the receiver input\","
        "\"rcs\":\"m^2\"}");
    std::uint64_t positive_infinity = 0, negative_infinity = 0, nan = 0;
    if (present(value.point_targets.signal_power_w)) {
      for (std::int64_t i = 0; i < value.point_targets.signal_power_w.shape[0]; ++i) {
        const double power =
            host_double(value.point_targets.signal_power_w, static_cast<std::size_t>(i));
        if (std::isnan(power))
          ++nan;
        else if (std::isinf(power) && power > 0)
          ++positive_infinity;
        else if (std::isinf(power))
          ++negative_infinity;
      }
    }
    json.add(
        ",\"signal_power_nonfinite\":{\"encoding\":\"IEEE754 values in typed f64 payload; JSON "
        "uses "
        "tags\","
        "\"positive_infinity_tag\":\"positive_infinity\",\"positive_infinity_count\":");
    json.unsigned_integer(positive_infinity);
    json.add(R"(,"negative_infinity_tag":"negative_infinity","negative_infinity_count":)");
    json.unsigned_integer(negative_infinity);
    json.add(R"(,"nan_tag":"nan","nan_count":)");
    json.unsigned_integer(nan);
    json.add("}");
    json.add(",\"tensors\":[");
    bool first = true;
#define PT_TRUTH(field, label)                                 \
  do {                                                         \
    status = tensor(json, "truth", label, value.field, first); \
    first = false;                                             \
    if (!is_ok(status)) return status;                         \
  } while (false)
    PT_TRUTH(tracks.instance_id, "tracks_instance_id");
    PT_TRUTH(tracks.class_id, "tracks_class_id");
    PT_TRUTH(tracks.time, "tracks_time");
    PT_TRUTH(tracks.position, "tracks_position");
    PT_TRUTH(tracks.velocity, "tracks_velocity");
    PT_TRUTH(energy.instance_id, "energy_instance_id");
    PT_TRUTH(energy.mechanism_id, "energy_mechanism_id");
    PT_TRUTH(energy.bounce_order, "energy_bounce_order");
    PT_TRUTH(energy.external_rf_id, "energy_external_rf_id");
    PT_TRUTH(energy.energy_j, "energy_energy_j");
    PT_TRUTH(point_targets.instance_id, "point_targets_instance_id");
    PT_TRUTH(point_targets.window_index, "point_targets_window_index");
    PT_TRUTH(point_targets.range_m, "point_targets_range_m");
    PT_TRUTH(point_targets.doppler_hz, "point_targets_doppler_hz");
    PT_TRUTH(point_targets.azimuth_rad, "point_targets_azimuth_rad");
    PT_TRUTH(point_targets.elevation_rad, "point_targets_elevation_rad");
    PT_TRUTH(point_targets.signal_power_w, "point_targets_signal_power_w");
    PT_TRUTH(point_targets.tx_range_m, "point_targets_tx_range_m");
    PT_TRUTH(point_targets.rx_range_m, "point_targets_rx_range_m");
    PT_TRUTH(point_targets.bistatic_angle_rad, "point_targets_bistatic_angle_rad");
    PT_TRUTH(point_targets.rcs_sqm, "point_targets_rcs_sqm");
    PT_TRUTH(provenance.plugin_names, "provenance_plugin_names");
    PT_TRUTH(provenance.plugin_versions, "provenance_plugin_versions");
    PT_TRUTH(provenance.plugin_sha256, "provenance_plugin_sha256");
    PT_TRUTH(provenance.rng_namespaces, "provenance_rng_namespaces");
#undef PT_TRUTH
    json.add("]");
    return sidecar("truth", json);
  }

  // Raster sidecar and tensors. A partial image records its metadata but
  // writes no image or reference payloads; those are written once, with the
  // complete image. With a SAR reference, the image must match it exactly.
  Status RawRecordWriter::raster(const ComplexRasterBlock& value) noexcept {
    Status status = validate(value, ContractLocation::host_export);
    if (!is_ok(status)) return fail(status);
    if (value.header.run_id != run_) return fail(invalid("raw writer raster run identity differs"));
    if (sar_reference_set_) {
      const SarImageReferenceProfile& reference = sar_reference_;
      const bool td = reference.input_law == SarReferenceInputLaw::td_sampled_zoh;
      const radio::TimelineRows& timing = *reference.signal.timeline;
      // Raster validation only bounds the raster's own (possibly shorter)
      // collection, so check the counts and window shapes before the
      // reference-sized memcmp calls below.
      if (value.kind != RasterKind::sar_image || value.collection_id != timing.collection_id ||
          value.collection_epoch.gps_ns != timing.collection_epoch.gps_ns ||
          value.collection_first_window != timing.first_window ||
          value.collection_windows != timing.planned_windows ||
          value.source_signal.domain != timing.domain ||
          value.source_signal.n_samp != timing.sample_count ||
          value.source_signal.axis0 != timing.axis0 ||
          value.source_signal.axis_step != timing.axis_step ||
          value.header.receiver_id != timing.receiver_id ||
          value.tx_phase_ref_id != timing.tx_phase_ref_id ||
          value.rx_phase_ref_id != timing.rx_phase_ref_id)
        return fail(invalid("raw writer SAR collection or sampling identity differs"));
      if (!td)
        status = processing::shape(value.window_x,
                                   DType::f64,
                                   Device::host_pinned,
                                   {timing.sample_count});
      if (td && (value.window_x.rank || value.window_x.data ||
                 value.processing.window_x != RasterWindow::rectangular ||
                 value.processing.window_length_x != timing.sample_count ||
                 value.processing.fft_length_x != reference.td.fft_length ||
                 value.processing.fft_scale_x != 1 || !sar_td_snapshot_set_ ||
                 !same_acquisition(sar_td_snapshot_header_, value.header)))
        return fail(invalid("raw writer SAR TD window or history snapshot differs"));
      if (td) {
        // The TD processing SRPs do not come from the pulses, so compare the
        // full planned arrays rather than trusting the collection ID.
        const auto count = static_cast<std::size_t>(timing.planned_windows);
        if (std::memcmp(value.source_transmission_id.data,
                        timing.transmission_ids.data(),
                        count * sizeof(std::int64_t)) != 0 ||
            std::memcmp(value.source_time_s.data,
                        timing.pulse_times_s.data(),
                        count * sizeof(double)) != 0 ||
            std::memcmp(value.source_srp.data,
                        reference.td.processing_srp_scene_m.data,
                        count * 3 * sizeof(double)) != 0)
          return fail(invalid("raw writer SAR TD original IDs/times or processing SRP differs"));
      }
      if (is_ok(status))
        status = processing::shape(value.window_y,
                                   DType::f64,
                                   Device::host_pinned,
                                   {timing.planned_windows});
      if (!is_ok(status)) return fail(status);
      if (value.processing.sum_scale != reference.sum_scale ||
          std::memcmp(value.processing.normalization_id,
                      reference.normalization_id,
                      sizeof(reference.normalization_id)) != 0 ||
          value.source_signal.noise_power != reference.output_noise_power_w ||
          (!td && std::memcmp(value.window_x.data,
                              reference.frequency_weights.data,
                              static_cast<std::size_t>(reference.signal.timeline->sample_count) *
                                  sizeof(double)) != 0) ||
          std::memcmp(value.window_y.data,
                      reference.pulse_weights.data,
                      static_cast<std::size_t>(reference.signal.timeline->planned_windows) *
                          sizeof(double)) != 0)
        return fail(invalid("raw writer image and actual matched reference differ"));
    }
    current_block_ = value.header.block_index;
    JsonBuffer json = begin("product", kComplexRasterBlockId);
    json.add(",\"header\":");
    radio::block_header_json(json, value.header);
    json.add(",\"source_signal\":");
    radio::signal_header_json(json, value.source_signal);
    json.add(",\"collection_id\":");
    json.unsigned_integer(value.collection_id);
    json.add(",\"collection_epoch_gps_ns\":");
    json.integer(value.collection_epoch.gps_ns);
    json.add(",\"collection_first_window\":");
    json.integer(value.collection_first_window);
    json.add(",\"collection_windows\":");
    json.integer(value.collection_windows);
    json.add(",\"contributing_windows\":");
    json.integer(value.contributing_windows);
    json.add(",\"complete\":");
    json.add(value.complete ? "true" : "false");
    json.add(",\"kind\":");
    json.unsigned_integer(static_cast<unsigned>(value.kind));
    json.add(",\"value_unit\":");
    json.unsigned_integer(static_cast<unsigned>(value.unit));
    json.add(",\"phase_reference\":");
    json.unsigned_integer(static_cast<unsigned>(value.phase_reference));
    json.add(",\"dtype\":");
    json.unsigned_integer(static_cast<unsigned>(value.dtype));
    json.add(",\"shape\":[");
    json.integer(value.n_ch);
    json.add(",");
    json.integer(value.n_y);
    json.add(",");
    json.integer(value.n_x);
    json.add("]");
    json.add(",\"frame\":");
    frame_json(json, value.frame);
    json.add(",\"tx_phase_ref_id\":");
    json.unsigned_integer(value.tx_phase_ref_id);
    json.add(",\"rx_phase_ref_id\":");
    json.unsigned_integer(value.rx_phase_ref_id);
    json.add(",\"grid_origin_scene_m\":");
    json.vector(value.grid_origin_scene, 3);
    json.add(",\"grid_x_direction\":");
    json.vector(value.grid_x_direction, 3);
    json.add(",\"grid_y_direction\":");
    json.vector(value.grid_y_direction, 3);
    json.add(R"(,"axis_x":{"kind":)");
    json.unsigned_integer(static_cast<unsigned>(value.axis_x.kind));
    json.add(",\"unit\":");
    json.unsigned_integer(static_cast<unsigned>(value.axis_x.unit));
    json.add(R"(},"axis_y":{"kind":)");
    json.unsigned_integer(static_cast<unsigned>(value.axis_y.kind));
    json.add(",\"unit\":");
    json.unsigned_integer(static_cast<unsigned>(value.axis_y.unit));
    json.add("}");
    const RasterProcessing& process = value.processing;
    json.add(R"(,"processing":{"fft_length_x":)");
    json.integer(process.fft_length_x);
    json.add(",\"fft_length_y\":");
    json.integer(process.fft_length_y);
    json.add(",\"window_length_x\":");
    json.integer(process.window_length_x);
    json.add(",\"window_length_y\":");
    json.integer(process.window_length_y);
    json.add(",\"window_x\":");
    json.unsigned_integer(static_cast<unsigned>(process.window_x));
    json.add(",\"window_y\":");
    json.unsigned_integer(static_cast<unsigned>(process.window_y));
    json.add(",\"fft_scale_x\":");
    json.real(process.fft_scale_x);
    json.add(",\"fft_scale_y\":");
    json.real(process.fft_scale_y);
    json.add(",\"sum_scale\":");
    json.real(process.sum_scale);
    json.add(",\"normalization_id\":");
    json.bounded_text(process.normalization_id, sizeof(process.normalization_id));
    json.add(R"(},"noise_power":)");
    json.real(value.noise_power);
    if (sar_reference_set_) {
      // The matched sum that formed the image: clock removal, the
      // full-collection denominator and sqrt(W) link amplitude (not RCS).
      const SarImageReferenceProfile& reference = sar_reference_;
      const bool td = reference.input_law == SarReferenceInputLaw::td_sampled_zoh;
      if (td)
        json.add(
            ",\"sar_reference\":{\"version\":1,\"product\":\"received_td_iq\","
            "\"input_law\":\"td_sampled_zoh\",\"method\":\"matched_sampled_zoh_refocus\","
            "\"value_meaning\":\"physical_link_amplitude_sqrt_w\","
            "\"fourier_sign\":-1,\"clock_correction\":\"exp(-i*2*pi*Phi(fRF))\","
            "\"observation_basis\":\"native_absolute_td_to_processing_srp\","
            "\"geometry_source\":\"original nominal TX ID and actual receive phase centre\","
            "\"waveform_weights_tensor\":\"sar_waveform_reference\",\"fourier_scale_s\":");
      else
        json.add(
            ",\"sar_reference\":{\"version\":1,\"product\":\"normalized_waveform_fd_response\","
            "\"method\":\"matched_direct_refocus\",\"value_meaning\":\"physical_link_amplitude_"
            "sqrt_w\","
            "\"fourier_sign\":-1,\"clock_correction\":\"exp(-i*2*pi*Phi(fRF))\","
            "\"observation_basis\":\"clock_corrected_srp\","
            "\"geometry_source\":\"pulse records by collection/window/original transmission ID\","
            "\"waveform_weights_tensor\":\"sar_waveform_reference\",\"fourier_scale_s\":");
      json.real(reference.signal.fd_fourier_scale_s);
      json.add(",\"noise_interval_s\":");
      json.real(reference.signal.fd_noise_interval_s);
      json.add(",\"denominator\":");
      json.real(reference.denominator);
      json.add(",\"sum_scale\":");
      json.real(reference.sum_scale);
      json.add(",\"frequency_noise_energy\":");
      json.real(reference.frequency_noise_energy);
      json.add(",\"input_noise_power_w\":");
      json.real(reference.output_noise_power_w);
      json.add(",\"waveform_envelope\":");
      json.unsigned_integer(static_cast<unsigned>(reference.signal.waveform.family));
      json.add(",\"waveform_support_begin_s\":");
      json.real(reference.signal.waveform.sample_origin_s);
      json.add(",\"waveform_support_end_s\":");
      json.real(reference.signal.waveform.support_end_s);
      json.add(",\"waveform_energy_s\":");
      json.real(reference.signal.waveform.energy_s);
      if (td) {
        // For TD the FD-only scale and interval above are zero; the sampled
        // E_zoh, Tref and the observed and FFT intervals are recorded here.
        const SarTdTransformProfile& td_profile = reference.td;
        json.add(R"(,"td_transform":{"law":"left_zero_order_hold","input_samples":)");
        json.integer(td_profile.input_samples);
        json.add(",\"fft_length\":");
        json.integer(td_profile.fft_length);
        json.add(",\"first_bin\":");
        json.integer(td_profile.first_bin);
        json.add(",\"frequency_count\":");
        json.integer(td_profile.frequency_count);
        json.add(",\"sample_interval_s\":");
        json.real(td_profile.sample_interval_s);
        json.add(",\"fft_period_s\":");
        json.real(static_cast<double>(td_profile.fft_length) * td_profile.sample_interval_s);
        json.add(",\"observed_interval_s\":");
        json.real(static_cast<double>(td_profile.input_samples) * td_profile.sample_interval_s);
        json.add(",\"reference_samples\":");
        json.integer(td_profile.reference_samples);
        json.add(",\"reference_origin_s\":");
        json.real(td_profile.reference_origin_s);
        json.add(",\"reference_sample_rate_hz\":");
        json.real(td_profile.reference_sample_rate_hz);
        json.add(",\"reference_uses_author_grid\":");
        json.add(td_profile.reference_uses_author_grid ? "true" : "false");
        json.add(",\"sampled_energy_s\":");
        json.real(td_profile.sampled_energy_s);
        json.add(",\"continuous_energy_s\":");
        json.real(reference.signal.waveform.energy_s);
        json.add(",\"fourier_scale_s\":");
        json.real(td_profile.fourier_scale_s);
        json.add(",\"frequency0_hz\":");
        json.real(td_profile.frequency0_hz);
        json.add(",\"frequency_step_hz\":");
        json.real(td_profile.frequency_step_hz);
        json.add(",\"proper_noise_qualified\":");
        json.add(td_profile.proper_noise_qualified ? "true" : "false");
        json.add(
            ",\"fft_scale\":1,\"noise_basis\":\"per_selected_frequency_variance\","
            "\"history_tensor\":\"sar_td_history\","
            "\"history_rows\":\"new native receive windows in this block\","
            "\"processing_srp_tensor\":\"sar_processing_srp\","
            "\"tx_phase_centers_tensor\":\"sar_tx_phase_centers\","
            "\"rx_phase_centers_tensor\":\"sar_rx_phase_centers\","
            "\"phase_center_basis\":\"native scene-frame f64 poses plus rotated channel offset; "
            "native source cache precision retained\"}");
      }
      json.add(",\"clocks\":[");
      bool first_clock = true;
      for (const PhaseReference* clock :
           {&reference.signal.transmitter_clock, &reference.signal.receiver_clock}) {
        if (!first_clock) json.add(",");
        first_clock = false;
        json.add("{\"id\":");
        json.unsigned_integer(clock->id);
        json.add(",\"clock_id\":");
        json.unsigned_integer(clock->clock_id);
        json.add(",\"origin_gps_ns\":");
        json.integer(clock->origin.gps_ns);
        json.add(",\"phase_cycles\":");
        json.real(clock->phase_cycles);
        json.add("}");
      }
      json.add("]}");
    }
    json.add(",\"tensors\":[");
    bool first = true;
#define PT_RASTER(field, label, payload)                                  \
  do {                                                                    \
    status = tensor(json, "product", label, value.field, first, payload); \
    first = false;                                                        \
    if (!is_ok(status)) return status;                                    \
  } while (false)
    PT_RASTER(data, "data", value.complete != 0);
    PT_RASTER(axis_x.values, "axis_x", true);
    PT_RASTER(axis_y.values, "axis_y", true);
    PT_RASTER(source_window_index, "source_window_index", true);
    PT_RASTER(source_transmission_id, "source_transmission_id", true);
    PT_RASTER(source_time_s, "source_time_s", true);
    PT_RASTER(source_srp, "source_srp", true);
    PT_RASTER(window_x, "window_x", true);
    PT_RASTER(window_y, "window_y", true);
    if (sar_reference_set_) {
      status = tensor(json,
                      "product",
                      "sar_waveform_reference",
                      sar_reference_.waveform_weights,
                      first,
                      value.complete != 0);
      first = false;
      if (!is_ok(status)) return status;
      if (sar_reference_.input_law == SarReferenceInputLaw::td_sampled_zoh) {
        const SarTdTransformProfile& td = sar_reference_.td;
        // The history and phase centers hold only this block's rows, so
        // they are written with every block.
        for (const auto& item : std::initializer_list<std::pair<const char*, const TensorView*>>{
                 {"sar_frequency_weights", &sar_reference_.frequency_weights},
                 {"sar_rf_frequencies", &td.rf_frequencies_hz},
                 {"sar_frequency_noise_power", &td.frequency_noise_power_w},
                 {"sar_processing_srp", &td.processing_srp_scene_m},
                 {"sar_sampled_reference", &td.sampled_reference}}) {
          status = tensor(json, "product", item.first, *item.second, first, value.complete != 0);
          first = false;
          if (!is_ok(status)) return status;
        }
        for (const auto& item : std::initializer_list<std::pair<const char*, const TensorView*>>{
                 {"sar_td_history", &sar_td_snapshot_.history},
                 {"sar_tx_phase_centers", &sar_td_snapshot_.tx_phase_centers},
                 {"sar_rx_phase_centers", &sar_td_snapshot_.rx_phase_centers}}) {
          status = tensor(json, "product", item.first, *item.second, first, true);
          first = false;
          if (!is_ok(status)) return status;
        }
      }
    }
#undef PT_RASTER
    json.add("]");
    return sidecar("product", json);
  }
}  // namespace curf::scene::detail
