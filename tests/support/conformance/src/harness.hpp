// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Declares conformance internals shared by the checker sources.
 *
 * The per-variant Harness (fixture storage, subject creation, execution and
 * teardown), the evidence Emitter, case-record helpers and the signal source
 * packer live here; each check family keeps its private helpers in its own
 * source.
 */
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <curf/contracts/validation.hpp>
#include <curf/testing/conformance.hpp>
#include <curf/validation/comparison.hpp>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace curf::testing::detail {
  using Clock = std::chrono::steady_clock;

  // Nonempty and at most 4096 characters.
  bool text_ok(const char* text) noexcept;
  bool same_text(const char* left, const char* right) noexcept;
  bool model_identity(IModel* object, const ModelInfo& registered) noexcept;

  // Thrown by need/require; caught where the failure becomes a returned Status.
  struct Problem {
    Status status;
  };

  struct Graph {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t executable = nullptr;
    ~Graph() {
      if (executable) cudaGraphExecDestroy(executable);
      if (graph) cudaGraphDestroy(graph);
    }
  };

  // Inline so that static analysis sees the throw: code after a failed check never runs.
  inline void need(Status status) {
    if (!is_ok(status)) throw Problem{status};
  }

  inline void require(bool value, const char* reason) {
    if (!value) throw Problem{invalid(reason)};
  }

  // Accessors for the optional records CaseDefinition::state can hold. The
  // *_record functions validate the record and throw Problem when it is malformed.
  bool signal_selected(const CaseDefinition& definition) noexcept;
  const SignalEvidenceV1& signal_record(const CaseDefinition& definition);
  void* model_callback_state(const CaseDefinition& definition) noexcept;
  const SignalVariantEvidenceV1& signal_entry(const CaseDefinition& definition,
                                              const CaseVariant& variant);
  bool one_producer_selected(const CaseDefinition& definition) noexcept;
  const OneProducerStageSetupV1& one_producer_record(const CaseDefinition& definition);
  bool explicit_setup_selected(const CaseDefinition& definition) noexcept;
  const StageSetupV1& explicit_setup_record(const CaseDefinition& definition);

  // Writes report rows for one case and keeps the totals; seen marks areas
  // that already have evidence.
  struct Emitter {
    const ReportSink& sink;
    ReportTotals& totals;
    const char* type;
    const char* case_name;
    std::array<bool, kCheckCount> seen{};
    const CaseVariant* variant = nullptr;
    const char* reference_provenance = nullptr;

    void emit(CheckId area,
              const char* check,
              EvidenceState state,
              Status status,
              double measured,
              double expected,
              const char* rule,
              const char* reason,
              bool applicable = true) {
      const ReportRow row{type,
                          case_name,
                          area,
                          check,
                          state,
                          applicable,
                          status.code,
                          measured,
                          expected,
                          rule,
                          reason,
                          variant ? variant->name : "registration",
                          variant ? variant->header.block_index : -1,
                          variant ? variant->header.window_begin : -1,
                          reference_provenance};
      need(sink.row(sink.state, row));
      if (state == EvidenceState::passed)
        ++totals.passed;
      else if (state == EvidenceState::failed)
        ++totals.failed;
      else {
        ++totals.pending;
        if (applicable) ++totals.required_pending;
      }
      if (applicable || state != EvidenceState::pending)
        seen[static_cast<std::size_t>(area)] = true;
    }

    void grade(CheckId area,
               const char* check,
               bool pass,
               Status status,
               double measured,
               double expected,
               const char* rule) {
      if (!pass && is_ok(status)) status = invalid(rule);
      emit(area,
           check,
           pass ? EvidenceState::passed : EvidenceState::failed,
           status,
           measured,
           expected,
           rule,
           pass ? "rule satisfied" : status.message);
    }

    void pending(CheckId area, const char* check, const char* reason, bool applicable = true) {
      emit(area,
           check,
           EvidenceState::pending,
           failure(StatusCode::not_supported, reason),
           0,
           0,
           "independent evidence required",
           reason,
           applicable);
    }
  };

  // Blocks a CUDA stream from a host callback until open() or the timeout, so
  // a check can hold queued work in flight.
  class Gate {
    std::mutex mutex_;
    std::condition_variable condition_;
    bool entered_ = false, open_ = false, timeout_ = false;
    std::uint64_t timeout_ms_;
    cudaStream_t stream_ = nullptr;

    static void CUDART_CB callback(void* opaque) {
      Gate& gate = *static_cast<Gate*>(opaque);
      std::unique_lock lock(gate.mutex_);
      gate.entered_ = true;
      gate.condition_.notify_all();
      if (!gate.condition_.wait_for(lock, std::chrono::milliseconds(gate.timeout_ms_), [&] {
            return gate.open_;
          }))
        gate.timeout_ = true;
    }

   public:
    explicit Gate(std::uint64_t timeout_ms) : timeout_ms_(timeout_ms) {}

    Status arm(cudaStream_t stream) noexcept {
      stream_ = stream;
      return cuda_status(cudaLaunchHostFunc(stream, callback, this));
    }

    // True once the callback has started on the stream.
    bool wait() {
      std::unique_lock lock(mutex_);
      return condition_.wait_for(lock, std::chrono::milliseconds(timeout_ms_), [&] {
        return entered_;
      });
    }

    void open() noexcept {
      std::lock_guard lock(mutex_);
      open_ = true;
      condition_.notify_all();
    }

    bool timed_out() noexcept {
      std::lock_guard lock(mutex_);
      return timeout_;
    }

    bool armed() const noexcept { return stream_ != nullptr; }

    ~Gate() {
      open();
      if (stream_) cudaStreamSynchronize(stream_);
    }
  };

  void schema_checks(const RegisteredType& type,
                     Emitter& emit,
                     const std::vector<const CaseDefinition*>& cases);
  // True when model implements the named public interface.
  bool model_interface(IModel* model, const char* id) noexcept;
  bool stage_identity(const StageInfo& left, const StageInfo& right) noexcept;

  // Host bytes with a 256-byte-aligned data() pointer.
  struct PlainBytes {
    std::vector<std::byte> storage;

    void resize(std::size_t bytes) { storage.resize(bytes + 255); }

    std::byte* data() noexcept {
      const auto address = reinterpret_cast<std::uintptr_t>(storage.data());
      return reinterpret_cast<std::byte*>((address + 255) & ~std::uintptr_t{255});
    }
  };

  // Offsets of every TensorView in PulseBlock and CarrierBatch, in canonical
  // pack order. Signal checks refer to fields by their index in these tables.
  constexpr std::array<std::size_t, 67> kSignalPulseOffsets{
      offsetof(PulseBlock, tx) + offsetof(TransmitSlice, transmission_id),
      offsetof(PulseBlock, tx) + offsetof(TransmitSlice, transmitter_id),
      offsetof(PulseBlock, tx) + offsetof(TransmitSlice, kind),
      offsetof(PulseBlock, tx) + offsetof(TransmitSlice, TxTime),
      offsetof(PulseBlock, tx) + offsetof(TransmitSlice, TxPos),
      offsetof(PulseBlock, tx) + offsetof(TransmitSlice, TxVel),
      offsetof(PulseBlock, tx) + offsetof(TransmitSlice, TxAtt),
      offsetof(PulseBlock, tx) + offsetof(TransmitSlice, tx_config_id),
      offsetof(PulseBlock, tx) + offsetof(TransmitSlice, waveform_id),
      offsetof(PulseBlock, tx) + offsetof(TransmitSlice, beam_cmd_id),
      offsetof(PulseBlock, tx) + offsetof(TransmitSlice, tx_pattern_id),
      offsetof(PulseBlock, tx) + offsetof(TransmitSlice, tx_phase_ref_id),
      offsetof(PulseBlock, tx) + offsetof(TransmitSlice, carrier_hz),
      offsetof(PulseBlock, tx) + offsetof(TransmitSlice, peak_power_w),
      offsetof(PulseBlock, tx) + offsetof(TransmitSlice, TxPosReported),
      offsetof(PulseBlock, tx) + offsetof(TransmitSlice, TxVelReported),
      offsetof(PulseBlock, tx) + offsetof(TransmitSlice, TxAttReported),
      offsetof(PulseBlock, windows) + offsetof(Windows, NominalTx),
      offsetof(PulseBlock, windows) + offsetof(Windows, RcvTime),
      offsetof(PulseBlock, windows) + offsetof(Windows, RcvPos),
      offsetof(PulseBlock, windows) + offsetof(Windows, RcvVel),
      offsetof(PulseBlock, windows) + offsetof(Windows, RcvAtt),
      offsetof(PulseBlock, windows) + offsetof(Windows, SC0),
      offsetof(PulseBlock, windows) + offsetof(Windows, SCSS),
      offsetof(PulseBlock, windows) + offsetof(Windows, RxBeamId),
      offsetof(PulseBlock, windows) + offsetof(Windows, RxPhaseRefId),
      offsetof(PulseBlock, windows) + offsetof(Windows, AmpSF),
      offsetof(PulseBlock, windows) + offsetof(Windows, BlankBegin),
      offsetof(PulseBlock, windows) + offsetof(Windows, BlankEnd),
      offsetof(PulseBlock, windows_reported) + offsetof(WindowsReported, RcvPos),
      offsetof(PulseBlock, windows_reported) + offsetof(WindowsReported, RcvVel),
      offsetof(PulseBlock, windows_reported) + offsetof(WindowsReported, RcvAtt),
      offsetof(PulseBlock, sar) + offsetof(WindowSar, SRPPos),
      offsetof(PulseBlock, sar) + offsetof(WindowSar, aFDOP),
      offsetof(PulseBlock, sar) + offsetof(WindowSar, aFRR1),
      offsetof(PulseBlock, sar) + offsetof(WindowSar, aFRR2),
      offsetof(PulseBlock, sar) + offsetof(WindowSar, TOA1),
      offsetof(PulseBlock, sar) + offsetof(WindowSar, TOA2),
      offsetof(PulseBlock, sar) + offsetof(WindowSar, TDTropoSRP),
      offsetof(PulseBlock, sar) + offsetof(WindowSar, SIGNAL),
      offsetof(PulseBlock, channels),
      offsetof(PulseBlock, pol_channels),
      offsetof(PulseBlock, device) + offsetof(PulseBlockDevice, anchor),
      offsetof(PulseBlock, device) + offsetof(PulseBlockDevice, transmission_id),
      offsetof(PulseBlock, device) + offsetof(PulseBlockDevice, tx_time),
      offsetof(PulseBlock, device) + offsetof(PulseBlockDevice, tx_pos),
      offsetof(PulseBlock, device) + offsetof(PulseBlockDevice, tx_vel),
      offsetof(PulseBlock, device) + offsetof(PulseBlockDevice, tx_att),
      offsetof(PulseBlock, device) + offsetof(PulseBlockDevice, carrier_hz),
      offsetof(PulseBlock, device) + offsetof(PulseBlockDevice, waveform_id),
      offsetof(PulseBlock, device) + offsetof(PulseBlockDevice, beam_cmd_id),
      offsetof(PulseBlock, device) + offsetof(PulseBlockDevice, tx_pattern_id),
      offsetof(PulseBlock, device) + offsetof(PulseBlockDevice, tx_phase_ref_id),
      offsetof(PulseBlock, device) + offsetof(PulseBlockDevice, peak_power_w),
      offsetof(PulseBlock, device) + offsetof(PulseBlockDevice, nominal_tx),
      offsetof(PulseBlock, device) + offsetof(PulseBlockDevice, rcv_time),
      offsetof(PulseBlock, device) + offsetof(PulseBlockDevice, rcv_pos),
      offsetof(PulseBlock, device) + offsetof(PulseBlockDevice, rcv_vel),
      offsetof(PulseBlock, device) + offsetof(PulseBlockDevice, rcv_att),
      offsetof(PulseBlock, device) + offsetof(PulseBlockDevice, rx_phase_ref_id),
      offsetof(PulseBlock, device) + offsetof(PulseBlockDevice, sc0),
      offsetof(PulseBlock, device) + offsetof(PulseBlockDevice, scss),
      offsetof(PulseBlock, device) + offsetof(PulseBlockDevice, srp),
      offsetof(PulseBlock, device) + offsetof(PulseBlockDevice, blank_begin),
      offsetof(PulseBlock, device) + offsetof(PulseBlockDevice, blank_end),
      offsetof(PulseBlock, device) + offsetof(PulseBlockDevice, rx_phase_center),
      // Appended, so the field numbers above keep their meaning.
      offsetof(PulseBlock, tx_antennas),
  };

  // Where one source field was copied inside SignalProbe::raw.
  struct SignalCopy {
    std::size_t port = 0, tensor = 0, offset = 0;
  };

  struct SignalFacts {
    bool observed = false, source = false, complete = false;
    std::int64_t epoch = 0;
    std::uint64_t run = 0, scenario = 0, scene = 0, provenance = 0;
    std::int64_t block = 0, first = 0;
    std::uint32_t receiver = 0;
    std::int32_t count = 0;
    RngKey rng{};
    std::array<std::int64_t, 4> tx_ids{}, nominal_ids{}, device_ids{};
    std::array<std::int32_t, 4> local_ids{};
    std::array<std::uint32_t, 4> tx_phase{}, rx_phase{};
    std::array<double, 4> tx_times{}, rx_times{};
    std::array<double, 4> device_tx{}, device_rx{};
  };

  struct SignalProbe {
    Tensor raw, signal, expected, actual;
    std::vector<SignalCopy> copies;
    std::size_t expected_bytes = 0, alias_begin = 0, alias_bytes = 0;
  };

  // Complete, single-Harness storage for the bounded public Domain experiment.
  // No callback or queued method borrows a stack SignalBlock.
  struct alignas(64) SignalDomainProbe {
    SignalBlock result{}, paired{};
    // Slot 3 is the target call; then first, transfer, reporting and close.
    // Slots 0-2 and 4 are unused. Unattempted slots never count as
    // successful calls.
    Status status[9]{};
    std::uint32_t attempted = 0, completed = 0;
    int condition = -1;
  };
  static_assert(sizeof(SignalDomainProbe) <= 2048 && alignof(SignalDomainProbe) >= 64);

  struct SignalCompletion {
    bool source = false, time = false;
  };

  struct SignalDomainOutcome {
    StatusCode codes[9]{};
    std::uint32_t attempted = 0, completed = 0;
    bool qualified = false;
  };

  struct SignalDomainFacts {
    SignalDomainOutcome positive[5]{}, rejected[4]{};
    SignalCompletion prerequisite{};
  };
  static_assert(sizeof(SignalDomainFacts) <= 512);

  // Serializes signal sources into a canonical little-endian byte map (at
  // most 8192 bytes) so two observations compare with memcmp. Padding and
  // pointers never enter the map.
  struct SignalPack {
    std::byte* data;
    std::size_t size = 0;

    void integer(std::uint64_t value, std::size_t width) {
      require(width <= 8 && size <= 8192 - width, "signal canonical map exceeds 8192 bytes");
      for (std::size_t i = 0; i < width; ++i) data[size++] = std::byte((value >> (8 * i)) & 255);
    }

    template <class T>
    void scalar(T value) {
      static_assert(sizeof(T) <= 8);
      std::uint64_t bits = 0;
      if constexpr (std::is_floating_point_v<T> && sizeof(T) == 4) {
        std::uint32_t word = 0;
        std::memcpy(&word, &value, sizeof(word));
        bits = word;
      } else if constexpr (std::is_floating_point_v<T>)
        std::memcpy(&bits, &value, sizeof(T));
      else
        bits = static_cast<std::uint64_t>(value);
      integer(bits, sizeof(T));
    }

    void contract(ContractId id) {
      scalar(id.id);
      scalar(id.major);
      scalar(id.minor);
    }

    void block(const BlockHeader& header) {
      contract(header.contract);
      scalar(header.run_id);
      scalar(header.scenario_id);
      scalar(header.receiver_id);
      scalar(header.presence);
      scalar(header.block_index);
      scalar(header.window_begin);
      scalar(header.window_count);
      scalar(header.tx_count);
      scalar(header.epoch.gps_ns);
      scalar(header.scene_version);
      scalar(header.provenance_hash);
    }

    void signal_header(const SignalBlockHeader& header) {
      contract(header.contract);
      scalar(header.block_index);
      scalar(header.receiver_id);
      scalar(header.domain);
      scalar(header.unit);
      scalar(header.dtype);
      scalar(header.window_order);
      scalar(header.n_ch);
      scalar(header.n_win);
      scalar(header.n_samp);
      scalar(header.axis0);
      scalar(header.axis_step);
      scalar(header.noise_power);
      // Every NaN NESZ packs as the one canonical quiet NaN.
      if (std::isnan(header.nesz_m2))
        integer(UINT64_C(0x7ff8000000000000), 8);
      else
        scalar(header.nesz_m2);
      scalar(header.cal_constant);
      scalar(header.phase_sgn);
      scalar(header.chirps_per_loop);
      scalar(header.loops);
    }

    // Presence tag (1 backed, 2 typed empty, 0 otherwise), then type and shape.
    void view(const TensorView& tensor_view) {
      bool nonempty = tensor_view.rank != 0;
      for (std::size_t i = 0; i < tensor_view.rank; ++i) nonempty &= tensor_view.shape[i] != 0;
      integer(tensor_view.data ? 1 : tensor_view.rank && !nonempty ? 2 : 0, 1);
      scalar(tensor_view.dtype);
      scalar(tensor_view.device);
      scalar(tensor_view.rank);
      scalar(tensor_view.device_id);
      for (const std::int64_t extent : tensor_view.shape) scalar(extent);
    }

    // Packs the field's values. logical 1 and 2 decode a ChannelInfo or
    // PolChannelInfo record field by field; 0 packs dtype-width scalars.
    void payload(const TensorView& tensor_view,
                 const void* pointer,
                 std::size_t bytes,
                 int logical = 0) {
      if (!bytes) return;
      require(pointer, "signal source payload is missing");
      const auto* source = static_cast<const std::byte*>(pointer);
      if (logical == 1) {
        require(bytes == sizeof(ChannelInfo), "signal channel profile differs");
        ChannelInfo value{};
        std::memcpy(&value, source, sizeof(value));
        for (const double component : value.phase_center_body) scalar(component);
        scalar(value.pol_channel);
        scalar(value.window_offset_s);
        scalar(value.gain.real());
        scalar(value.gain.imag());
        return;
      }
      if (logical == 2) {
        require(bytes == sizeof(PolChannelInfo), "signal polarization profile differs");
        PolChannelInfo value{};
        std::memcpy(&value, source, sizeof(value));
        require(!value.reserved, "signal polarization reserved field is nonzero");
        scalar(value.rx_pattern_id);
        for (const c64 jones : value.nominal_jones) {
          scalar(jones.real());
          scalar(jones.imag());
        }
        return;
      }

      std::size_t width = 0;
      switch (tensor_view.dtype) {
        case DType::u8:
        case DType::i8:
          width = 1;
          break;
        case DType::u16:
        case DType::i16:
        case DType::ci16:
          width = 2;
          break;
        case DType::u32:
        case DType::i32:
        case DType::f32:
        case DType::c64:
          width = 4;
          break;
        case DType::u64:
        case DType::i64:
        case DType::f64:
        case DType::c128:
          width = 8;
          break;
        case DType::f16:
        case DType::boolean:
          break;  // Not a signal source scalar; width 0 is rejected below.
      }
      require(width && bytes % width == 0, "signal source scalar width differs");
      for (std::size_t i = 0; i < bytes; i += width) {
        std::uint64_t bits = 0;
        if (width == 1)
          bits = static_cast<unsigned char>(source[i]);
        else if (width == 2) {
          std::uint16_t word = 0;
          std::memcpy(&word, source + i, 2);
          bits = word;
        } else if (width == 4) {
          std::uint32_t word = 0;
          std::memcpy(&word, source + i, 4);
          bits = word;
        } else
          std::memcpy(&bits, source + i, 8);
        integer(bits, width);
      }
    }
  };

  // Fixture lookups by TensorView offset inside an input record.
  const TensorFixture* signal_fixture_field(const InputFixture& fixture, std::size_t offset);
  TensorView signal_fixture_view(const InputFixture& fixture, std::size_t offset);
  bool signal_roles_complete(const CaseVariant& variant, const SignalVariantEvidenceV1& entry);
  void validate_signal_case(const RegisteredType& type, const CaseDefinition& definition);

  struct SignalRead {
    TensorView view{};
    const void* data = nullptr;
    std::size_t bytes = 0;
  };

  // Packs every signal source of one variant in canonical order: the Pulse
  // record and fields, then the signal input.
  // record(port) returns the input record bytes and field(port, offset) a
  // SignalRead, so the same packer serves authored fixtures and the values a
  // subject actually saw. alias_begin/alias_bytes locate the signal payload
  // that a post-apply receiver effect may overwrite.
  template <class RecordReader, class FieldReader>
  void pack_signal_sources(const CaseVariant& variant,
                           const SignalVariantEvidenceV1& entry,
                           SignalPack& pack,
                           RecordReader record,
                           FieldReader field,
                           std::size_t& alias_begin,
                           std::size_t& alias_bytes) {
    PulseBlock pulse{};
    std::memcpy(&pulse, record(0), sizeof(pulse));
    require(!pulse.header.reserved0 && std::all_of(std::begin(pulse.header.reserved),
                                                   std::end(pulse.header.reserved),
                                                   [](auto value) { return !value; }),
            "signal Pulse reserved scalar changed");
    pack.block(pulse.header);
    pack.scalar(pulse.tx.count);
    for (std::size_t i = 0; i < kSignalPulseOffsets.size(); ++i) {
      const SignalRead read = field(0, kSignalPulseOffsets[i]);
      pack.view(read.view);
      // Fields 40 and 41 are the channel and polarization profile records.
      pack.payload(read.view, read.data, read.bytes, i == 40 ? 1 : i == 41 ? 2 : 0);
    }

    {
      const int port = 1;
      SignalBlock signal{};
      std::memcpy(&signal, record(port), sizeof(signal));
      const SignalBlockHeader& header = signal.header;
      require(!header.reserved1 &&
                  std::all_of(std::begin(header.reserved0),
                              std::end(header.reserved0),
                              [](auto value) { return !value; }) &&
                  std::all_of(std::begin(header.reserved),
                              std::end(header.reserved),
                              [](auto value) { return !value; }),
              "signal input reserved fields changed");
      pack.signal_header(header);
      const SignalRead read = field(port, offsetof(SignalBlock, data));
      pack.view(read.view);
      if (entry.alias == SignalAliasPolicy::post_apply_signal) {
        alias_begin = pack.size;
        alias_bytes = read.bytes;
      }
      pack.payload(read.view, read.data, read.bytes);
    }
    (void)variant;
  }

  SignalRead immutable_signal_field(const CaseVariant& variant,
                                    std::size_t port,
                                    std::size_t offset);

  // One input port: record bytes, device/host tensors the subject reads, and
  // pinned host sources that load_inputs copies from.
  struct InputStore {
    PlainBytes bytes;
    std::vector<Tensor> tensors, sources;
    MessageView view{};
  };

  // One output port: prepared capacity tensors, host copies for grading, and
  // the published record with its retained owner.
  struct OutputStore {
    PlainBytes bytes;
    std::vector<Tensor> tensors, copies;
    ContractOwner owner{};
    MessageView view{};
    bool published = false, retained = false;
  };

  // Which factory call is in progress, so a throw can be attributed to it.
  enum class FactoryPhase { none, stage, model, bound_model, complete };
  bool factory_failed(FactoryPhase phase) noexcept;

  struct ExplicitStageTypes {
    const StageSetupV1* setup = nullptr;
    std::vector<RegisteredType> models, stages;
  };

  ExplicitStageTypes validate_explicit_setup(Registry& registry,
                                             const RegisteredType& type,
                                             const CaseDefinition& definition,
                                             const RunOptions& options);
  std::vector<RegisteredType> stage_fixture_types(Registry& registry,
                                                  const RegisteredType& type,
                                                  const CaseDefinition& definition);

  // Configure-only helper stages that run before the subject is configured.
  struct AuxiliaryStages {
    struct Entry {
      StageObject handle{};
      config::Document* parameters = nullptr;
      IModel* target = nullptr;
      std::vector<ModelBinding> bindings;

      ~Entry() {
        destroy_stage(handle);
        config::destroy_document(parameters);
      }
    };

    std::vector<std::unique_ptr<Entry>> entries;
    // Nonempty only for explicit setup. The existing ownership setup node
    // owns these exact models once; the subject borrows explicit aliases.
    std::vector<std::string> model_names;
    std::vector<ModelSlotInfo> model_slots;
    std::vector<ModelBinding> owned_bindings;
    bool entered = false, destroyed = false;

    Status configure() noexcept {
      if (entered || destroyed) return invalid("auxiliary configuration is not active");
      entered = true;
      for (const std::unique_ptr<Entry>& entry : entries) {
        // A fixture auxiliary borrows its target model at slot 0.
        const ModelBinding binding{0, entry->target};
        const ModelBindings actual =
            entry->bindings.empty() ? ModelBindings{&binding, 1}
                                    : ModelBindings{entry->bindings.data(), entry->bindings.size()};
        const Status status =
            entry->handle.object->configure(config::params(*entry->parameters), actual);
        if (!is_ok(status)) return status;
      }
      return success();
    }

    void destroy_stages() noexcept {
      if (destroyed) return;
      for (auto it = entries.rbegin(); it != entries.rend(); ++it) destroy_stage((*it)->handle);
      destroyed = true;
    }

    ~AuxiliaryStages() { destroy_stages(); }
  };

  std::shared_ptr<AuxiliaryStages> make_auxiliary_stages(Registry& registry,
                                                         const CaseDefinition& definition,
                                                         const std::vector<RegisteredType>& types,
                                                         const std::vector<ModelBinding>& bindings,
                                                         FactoryPhase& phase);
  std::vector<IModel*> create_explicit_models(Registry& registry,
                                              const ExplicitStageTypes& types,
                                              std::vector<ModelObject>& objects,
                                              std::vector<config::Document*>& documents,
                                              std::vector<ModelBinding>& subject,
                                              FactoryPhase& phase);
  std::shared_ptr<AuxiliaryStages> make_explicit_auxiliary(Registry& registry,
                                                           const ExplicitStageTypes& types,
                                                           const std::vector<IModel*>& indexed,
                                                           FactoryPhase& phase);

  struct ProviderStorage;

  // Caller-owned buffers for the model caller-buffer check: snapshots of each
  // tensor before and after the call, copied on a separate consumer stream.
  struct ModelCallerStorage {
    struct Buffer {
      Tensor source, before, after;
      bool output = false;
      std::size_t port = 0, tensor = 0;
    };

    std::vector<Buffer> buffers;
    Stream primary, consumer;
    Event copied;
    Gate gate;
    std::thread host_reader;
    std::mutex mutex;
    std::condition_variable condition;
    bool host_entered = false, release_host = false, host_timeout = false;
    bool detached = false, copied_all = false;

    explicit ModelCallerStorage(std::uint64_t timeout_ms) : gate(timeout_ms) {}

    void open() noexcept {
      gate.open();
      std::lock_guard lock(mutex);
      release_host = true;
      condition.notify_all();
    }
  };

  struct Harness;
  void prepare_signal_probe(Harness&);
  void prepare_model_caller_storage(Harness&);
  ContractOwner make_prepared_provider_owner(ProviderStorage*);

  // Fixture storage and lifetime for one subject running one variant. The
  // direct route creates and prepares the subject here; the prepared route
  // (create_prepared, harness.cpp) prepares it through a real executor.
  // close() never destroys anything while queued work may still use it.
  struct Harness : std::enable_shared_from_this<Harness> {
    const RegisteredType type;
    const CaseDefinition& definition;
    const CaseVariant& variant;
    const RunOptions options;
    ProviderStorage* prepared_provider = nullptr;
    bool fixture_only = false;
    bool signal_baseline = false;
    std::unique_ptr<SignalProbe> signal_probe;
    std::unique_ptr<SignalDomainProbe> signal_domain;
    // The real adapter retains both callers after partial preparation or an
    // uncertain wait. The companion never creates a second actual subject.
    std::shared_ptr<Harness> concurrent_fixture;
    // Fixture storage only. It shares these pools/streams and never creates
    // another model, producer stage, Pipeline or allocation budget.
    CaseDefinition setup_producer_definition{};
    CaseVariant setup_producer_variant{};
    std::shared_ptr<Harness> setup_producer;
    Harness* completion_parent = nullptr;
    ModelCallerStorage* model_caller = nullptr;  // Owned by the complete private caller group.
    IStage* borrowed_stage = nullptr;
    bool setup_producer_prepare_attempted = false, setup_producer_finish_attempted = false;
    Status setup_producer_prepare_status = success(), setup_producer_finish_status = success();
    // Keep the real allocator, pools and streams until all fixture owners close.
    std::unique_ptr<Pipeline> prepared_pipeline;
    std::unique_ptr<OneSlotExecutor> prepared_executor;
    ContractOwner prepared_provider_owner{};
    Stream fixture_stream;
    StageObject binding_stage;
    std::shared_ptr<AuxiliaryStages> auxiliary;
    config::Document* binding_document = nullptr;
    std::array<PoolStats, 3> prepared_stats{};
    bool prepared_stats_valid = false, prepared_entered = false, prepared_executor_ready = false;
    bool prepared_adapter_destroyed = false;
    CountingAllocator allocator;
    MemoryPool device, pinned, host;
    Stream stream, producer;
    Event input_ready, fence;
    Gate gate;
    Graph capture_graph;
    StageObject stage;
    ModelObject model;
    std::vector<ModelObject> models;
    std::vector<ModelBinding> model_bindings;
    std::vector<config::Document*> model_documents;
    Tensor workspace, persistent;
    std::vector<InputStore> input;
    std::vector<MessageView> input_views;
    std::vector<OutputStore> output;
    std::vector<TensorView> output_views;
    RunContext run{};
    config::Document* document = nullptr;
    BlockContext context{};
    Inputs inputs{};
    Outputs publisher{};
    bool prepare_attempted = false, finish_attempted = false, closed = false;
    bool capture_inputs_ready = false;
    std::size_t input_readiness_calls = 0, input_use_calls = 0;
    std::size_t stage_input_owners = 0, stage_input_readiness_calls = 0, stage_input_use_calls = 0;
    bool identity_verified = false;
    FactoryPhase factory_phase = FactoryPhase::none;
    Status completion_status = success(), finish_status = success(), closure_status = success();
    Status publication_status = success();
    Status preparation_status = failure(StatusCode::not_supported, "preparation was not attempted");

    explicit Harness(const RegisteredType& subject_type,
                     const CaseDefinition& case_definition,
                     const CaseVariant& case_variant,
                     const RunOptions& run_options,
                     ProviderStorage* provider = nullptr)
        : type(subject_type),
          definition(case_definition),
          variant(case_variant),
          options(run_options),
          prepared_provider(provider),
          gate(run_options.timeout_ms) {}

    // A prepared context runs the subject through a real executor prepare.
    bool prepared_context() const noexcept {
      return !fixture_only && ((definition.checks & kPreparedRunContext) ||
                               (type.kind == RegisteredKind::model && definition.model_count != 0));
    }

    void create_prepared(Registry&);
    Status prepare_actual(const RunContext&) noexcept;
    Status finish_actual() noexcept;
    void destroy_prepared_objects() noexcept;

    // A prepared output-less stage (a writer) is graded on resources only.
    bool no_tensor_protocol() const noexcept {
      return prepared_context() && variant.output_count == 0 &&
             type.kind == RegisteredKind::stage && type.stage->info.output_count == 0;
    }

    // Records the first completion failure here and in the parent harness.
    void fail_completion(Status status) noexcept {
      if (is_ok(status)) return;
      if (is_ok(completion_status)) completion_status = status;
      if (completion_parent && is_ok(completion_parent->completion_status))
        completion_parent->completion_status = status;
    }

    Status wait(Stream& target, const char* point) noexcept {
      if (!target.valid()) return success();
      const Status status = target.synchronize();
      (void)point;
      fail_completion(status);
      return status;
    }

    // ContractOwner callbacks for the kit's input records.
    static Status input_wait(void* state, cudaStream_t stream) noexcept {
      Harness& harness = *static_cast<Harness*>(state);
      ++harness.input_readiness_calls;
      Stream borrowed;
      const Status status = Stream::borrow(stream, harness.options.device, borrowed);
      if (!is_ok(status)) return status;
      // Capture can use this completed kit input without importing an event
      // recorded on uncaptured producer work. The subject still calls its
      // readiness callback; all other routes keep the real event wait.
      return harness.capture_inputs_ready ? success() : harness.input_ready.wait(borrowed);
    }

    static Status input_retain(void*) noexcept { return success(); }

    static void input_release(void*) noexcept {}

    static Status input_use(void* state, cudaStream_t) noexcept {
      ++static_cast<Harness*>(state)->input_use_calls;
      return success();
    }

    // BlockContext::output_tensor_fn: the prepared capacity tensor of an output.
    static Status tensor(void* state,
                         std::size_t port,
                         std::size_t index,
                         TensorView& out) noexcept {
      Harness& harness = *static_cast<Harness*>(state);
      if (port >= harness.output.size() || index >= harness.output[port].tensors.size())
        return invalid("output tensor exceeds prepared capacity");
      AllocationLease lease;
      return harness.output[port].tensors[index].dense_view(out, lease);
    }

    // Outputs::publish: copies the record, retains its owner and checks every
    // published tensor against the prepared capacity. The first failure sticks.
    static Status publish(void* state,
                          std::size_t port,
                          ContractId id,
                          const void* data,
                          std::size_t bytes,
                          const ContractOwner& owner) noexcept {
      Harness& harness = *static_cast<Harness*>(state);
      if (!is_ok(harness.publication_status)) return harness.publication_status;
      const auto fail = [&](Status value) {
        if (is_ok(harness.publication_status)) harness.publication_status = value;
        return harness.publication_status;
      };
      if (port >= harness.output.size()) return fail(invalid("unknown output port"));
      OutputStore& store = harness.output[port];
      const OutputFixture& spec = harness.variant.outputs[port];
      if (store.published || id != spec.contract || bytes != spec.view_bytes || !data)
        return fail(invalid("published output differs from fixture capacity"));
      Status status = validate(owner);
      if (!is_ok(status)) return fail(status);

      std::memcpy(store.bytes.data(), data, bytes);
      store.view = {id, store.bytes.data(), bytes, owner};
      if (owner.state) {
        status = owner.retain(owner.state);
        if (!is_ok(status)) return fail(status);  // Failed retain acquires no reference.
        store.owner = owner;
        store.retained = true;
      }

      for (std::size_t i = 0; i < spec.tensor_count; ++i) {
        TensorView actual{};
        std::memcpy(&actual, store.bytes.data() + spec.tensor_view_offsets[i], sizeof(actual));
        AllocationLease lease;
        TensorView capacity{};
        status = store.tensors[i].dense_view(capacity, lease);
        if (!is_ok(status)) return fail(status);
        if (actual.data != capacity.data && !owner.state)
          return fail(invalid("external output tensor has no retained owner"));
        status = validate_dense_view(actual);
        if (!is_ok(status)) return fail(status);
        if (actual.dtype != capacity.dtype || actual.device != capacity.device ||
            actual.device_id != capacity.device_id || actual.rank != capacity.rank)
          return fail(invalid("output tensor type differs from prepared capacity"));
        for (std::size_t j = 0; j < actual.rank; ++j)
          if (actual.shape[j] != capacity.shape[j])
            return fail(invalid("output tensor shape differs from prepared capacity"));
      }
      store.published = true;
      return success();
    }

    Status allocate(const TensorSpec& spec, Tensor& result) noexcept {
      const std::span<const std::int64_t> shape(spec.shape, spec.rank);
      if (spec.device == Device::cuda)
        return Tensor::allocate(device, spec.dtype, shape, stream, result);
      if (spec.device == Device::host_pinned)
        return Tensor::allocate(pinned, spec.dtype, shape, stream, result);
      if (spec.device == Device::host) return Tensor::allocate(host, spec.dtype, shape, result);
      return invalid("fixture memory category is unsupported");
    }

    // Allocates fixture storage. shared_storage, when given, supplies the
    // streams and pools so a companion harness adds no new budget.
    void setup(Harness* shared_storage = nullptr) {
      if (shared_storage) {
        stream = shared_storage->stream;
        producer = shared_storage->producer;
        device = shared_storage->device;
        pinned = shared_storage->pinned;
        host = shared_storage->host;
      } else {
        need(Stream::create(options.device, stream));
        need(Stream::create(options.device, producer));
      }
      need(Event::create(options.device, input_ready));
      if (!shared_storage) {
        need(MemoryPool::create({Device::cuda, options.device, options.device_budget_bytes},
                                device));
        need(MemoryPool::create({Device::host_pinned, -1, options.pinned_budget_bytes}, pinned));
        need(MemoryPool::create({Device::host, -1, options.host_budget_bytes}, host));
        need(allocator.prepare(options.device, options.device_budget_bytes));
      }

      config::Error detail;
      need(config::normalize_params(*type.schema, definition.params, document, detail));
      if (type.kind == RegisteredKind::stage) {
        need(type.stage ? success() : invalid("stage registration missing"));
        // Factory object creation is always controlled by the kit.
      }

      // Input tensors start zeroed; load_inputs later copies the fixture
      // values in from the pinned sources on the producer stream.
      input.resize(variant.input_count);
      input_views.resize(variant.input_count);
      for (std::size_t port = 0; port < input.size(); ++port) {
        InputStore& store = input[port];
        const InputFixture& spec = variant.inputs[port];
        store.bytes.resize(spec.view_bytes);
        std::memcpy(store.bytes.data(), spec.view, spec.view_bytes);
        store.tensors.resize(spec.tensor_count);
        store.sources.resize(spec.tensor_count);
        for (std::size_t i = 0; i < spec.tensor_count; ++i) {
          const TensorFixture& fixture = spec.tensors[i];
          need(allocate(fixture.spec, store.tensors[i]));
          TensorSpec source = fixture.spec;
          source.device = Device::host_pinned;
          need(allocate(source, store.sources[i]));
          require(store.tensors[i].layout().bytes == fixture.value_bytes,
                  "input fixture bytes differ from dense tensor shape");
          std::memcpy(store.sources[i].data(), fixture.values, fixture.value_bytes);
          TensorView view{};
          AllocationLease lease;
          need(store.tensors[i].dense_view(view, lease));
          std::memcpy(store.bytes.data() + fixture.view_offset, &view, sizeof(view));
          if (fixture.spec.device == Device::cuda)
            need(cuda_status(cudaMemsetAsync(view.data, 0, fixture.value_bytes, stream.handle())));
          else
            std::memset(view.data, 0, fixture.value_bytes);
        }
        store.view = {spec.contract,
                      store.bytes.data(),
                      spec.view_bytes,
                      {this, input_retain, input_release, input_wait, input_use}};
        input_views[port] = store.view;
      }

      output.resize(variant.output_count);
      for (std::size_t port = 0; port < output.size(); ++port) {
        OutputStore& store = output[port];
        const OutputFixture& spec = variant.outputs[port];
        store.bytes.resize(spec.view_bytes);
        store.tensors.resize(spec.tensor_count);
        store.copies.resize(spec.tensor_count);
        for (std::size_t i = 0; i < spec.tensor_count; ++i) {
          need(allocate(spec.tensors[i], store.tensors[i]));
          TensorSpec copy = spec.tensors[i];
          copy.device = Device::host_pinned;
          need(allocate(copy, store.copies[i]));
          TensorView view{};
          AllocationLease lease;
          need(store.tensors[i].dense_view(view, lease));
          output_views.push_back(view);
        }
      }

      inputs = {input_views.data(), input_views.size()};
      publisher = {this, publish};
      context.header = &variant.header;
      context
          .exec = {stream.handle(), options.device, &allocator, {}, variant.rng, &variant.limits};
      context.state = this;
      context.output_tensor_fn = tensor;
      run = {variant.header.run_id,
             options.device,
             &allocator,
             definition.scene,
             definition.phases};
      if (model_caller) prepare_model_caller_storage(*this);
      if (signal_baseline) prepare_signal_probe(*this);
      need(wait(stream, "setup.complete"));
    }

    // Direct route: create, configure and prepare the subject here, then seal
    // the allocator so execution allocations are refused.
    void create(Registry& registry) {
      if (prepared_context()) {
        create_prepared(registry);
        return;
      }

      setup();
      WorkspaceRequirements requirements{};
      if (type.kind == RegisteredKind::stage) {
        factory_phase = FactoryPhase::stage;
        need(registry.create_stage(type.name, config::params(*document), stage));
        require(stage.object && stage_identity(stage.object->info(), type.stage->info),
                "stage factory identity differs from registered metadata");
        factory_phase = FactoryPhase::none;
        models.resize(definition.model_count);
        model_documents.resize(definition.model_count, nullptr);
        model_bindings.reserve(definition.model_count);
        for (std::size_t i = 0; i < definition.model_count; ++i) {
          const ModelFixture& fixture = definition.models[i];
          RegisteredType registered{};
          need(registry.find(fixture.type_name, registered));
          require(registered.kind == RegisteredKind::model, "model binding names a stage");
          config::Error error;
          need(config::normalize_params(*registered.schema,
                                        fixture.params,
                                        model_documents[i],
                                        error));
          factory_phase = FactoryPhase::bound_model;
          need(registry.create_model(fixture.type_name,
                                     config::params(*model_documents[i]),
                                     models[i]));
          const ModelInfo actual = models[i].object->info();
          require(model_identity(models[i].object, registered.model->info) &&
                      model_interface(models[i].object, actual.interface_id),
                  "bound model factory identity differs");
          factory_phase = FactoryPhase::none;
          model_bindings.push_back({fixture.slot, models[i].object});
        }
        for (std::int32_t i = 0; i < type.stage->info.model_count; ++i) {
          const ModelSlotInfo& slot = type.stage->info.models[i];
          IModel* bound = ModelBindings{model_bindings.data(), model_bindings.size()}.at(
              static_cast<std::uint32_t>(i));
          require(bound, "required model slot has no public fixture binding");
          const ModelInfo metadata = bound->info();
          require(same_text(slot.interface_id, metadata.interface_id) &&
                      slot.interface_major == metadata.interface_major &&
                      metadata.interface_minor >= slot.interface_minor &&
                      (metadata.capabilities & slot.required_capabilities) ==
                          slot.required_capabilities,
                  "fixture model binding does not meet slot interface and capabilities");
        }
        identity_verified = true;
        factory_phase = FactoryPhase::complete;
        need(stage.object->configure(config::params(*document),
                                     {model_bindings.data(), model_bindings.size()}));
        for (ModelObject& bound : models) need(bound.object->prepare(run));
        requirements = stage.object->info().workspace;
      } else {
        factory_phase = FactoryPhase::model;
        need(registry.create_model(type.name, config::params(*document), model));
        const ModelInfo actual = model.object->info();
        const ModelInfo expected = type.model->info;
        require(same_text(actual.type_name, expected.type_name) &&
                    same_text(actual.interface_id, expected.interface_id) &&
                    actual.interface_major == expected.interface_major &&
                    actual.interface_minor == expected.interface_minor &&
                    actual.capabilities == expected.capabilities &&
                    model_interface(model.object, expected.interface_id),
                "model factory identity or public interface differs from registered metadata");
        identity_verified = true;
        factory_phase = FactoryPhase::complete;
        require(definition.invoke_model != nullptr, "model case has no typed invocation");
        requirements = model.object->workspace_requirements(variant.header.window_count);
      }

      const std::size_t bytes =
          variant.override_workspace ? variant.workspace_bytes : requirements.preferred_bytes;
      require(bytes <= options.device_budget_bytes && bytes <= static_cast<std::size_t>(INT64_MAX),
              "workspace exceeds explicit device capacity");
      for (const auto& [size_bytes, target] :
           {std::pair{bytes, &workspace}, std::pair{requirements.persistent_bytes, &persistent}}) {
        if (size_bytes) {
          const TensorSpec spec{DType::u8,
                                Device::cuda,
                                1,
                                {static_cast<std::int64_t>(size_bytes)}};
          need(allocate(spec, *target));
        }
      }
      AllocationLease lease;
      if (workspace.valid()) need(workspace.dense_view(context.exec.workspace, lease));
      if (persistent.valid()) need(persistent.dense_view(context.persistent, lease));
      prepare_attempted = true;
      preparation_status = stage.object ? stage.object->prepare(run) : model.object->prepare(run);
      need(preparation_status);
      allocator.seal();
    }

    // Copies fixture values into the input tensors on the producer stream and
    // records input_ready after them.
    void load_inputs() {
      capture_inputs_ready = false;
      for (std::size_t port = 0; port < input.size(); ++port)
        for (std::size_t i = 0; i < input[port].tensors.size(); ++i) {
          Tensor& target = input[port].tensors[i];
          Tensor& source = input[port].sources[i];
          if (target.device() == Device::cuda)
            need(cuda_status(cudaMemcpyAsync(target.data(),
                                             source.data(),
                                             source.layout().bytes,
                                             cudaMemcpyHostToDevice,
                                             producer.handle())));
          else
            std::memcpy(target.data(), source.data(), source.layout().bytes);
        }
      need(input_ready.record_after_completion(producer));
    }

    // Releases retained output owners and forgets the publications.
    void clear_outputs() {
      for (OutputStore& store : output) {
        if (store.retained) store.owner.release(store.owner.state);
        store.owner = {};
        store.retained = false;
        store.published = false;
        store.view = {};
      }
      publication_status = success();
    }

    // Before a graph replay, fill each output with a byte that differs from
    // the first expected byte, so a replay that writes nothing cannot pass.
    void reset_replay_destinations() {
      for (std::size_t port = 0; port < output.size(); ++port) {
        OutputStore& store = output[port];
        if (stage.object) require(store.published, "capture did not publish its required output");
        if (store.owner.state) {
          need(store.owner.wait_ready(store.owner.state, stream.handle()));
          need(store.owner.record_use(store.owner.state, stream.handle()));
        }
        for (std::size_t i = 0; i < output[port].tensors.size(); ++i) {
          unsigned char sentinel = 0xff;
          for (std::size_t j = 0; j < variant.expected_count; ++j) {
            const ExpectedTensor& expected = variant.expected[j];
            if (expected.port == port && expected.tensor == i &&
                expected.comparison == Comparison::exact_bytes)
              sentinel =
                  static_cast<unsigned char>(~*static_cast<const unsigned char*>(expected.values));
          }
          TensorView destination{};
          AllocationLease lease;
          if (stage.object)
            std::memcpy(&destination,
                        store.bytes.data() + variant.outputs[port].tensor_view_offsets[i],
                        sizeof(destination));
          else
            need(store.tensors[i].dense_view(destination, lease));
          need(validate_dense_view(destination));
          const std::size_t bytes = store.tensors[i].layout().bytes;
          if (destination.device == Device::cuda)
            need(cuda_status(cudaMemsetAsync(destination.data, sentinel, bytes, stream.handle())));
          else {
            // Readiness can enqueue work even for host storage. The acquired
            // owner reference remains live through this wait and host write.
            need(wait(stream, "replay.host_reset"));
            std::memset(destination.data, sentinel, bytes);
          }
        }
      }
    }

    // Runs the subject once: a stage directly, a model through the provider's
    // typed invoke_model callback.
    Status execute(IModel* shared_model = nullptr) noexcept {
      Status status;
      if (stage.object || borrowed_stage) {
        // The direct caller supplies the same input owner preconditions as
        // executor bind_inputs. A stage need not bind its inputs a second time.
        const std::size_t ready_before = input_readiness_calls;
        const std::size_t use_before = input_use_calls;
        stage_input_owners = stage_input_readiness_calls = stage_input_use_calls = 0;
        for (const MessageView& input_view : input_views) {
          if (!input_view.owner.state) continue;
          ++stage_input_owners;
          status = input_view.owner.wait_ready(input_view.owner.state, context.exec.stream);
          if (!is_ok(status)) {
            if (setup_producer || borrowed_stage) fail_completion(status);
            return status;
          }
          status = input_view.owner.record_use(input_view.owner.state, context.exec.stream);
          if (!is_ok(status)) {
            if (setup_producer || borrowed_stage) fail_completion(status);
            return status;
          }
        }
        stage_input_readiness_calls = input_readiness_calls - ready_before;
        stage_input_use_calls = input_use_calls - use_before;
        status =
            (stage.object ? stage.object : borrowed_stage)->execute(context, inputs, publisher);
      } else
        status = definition.invoke_model(model_callback_state(definition),
                                         {shared_model ? shared_model : model.object,
                                          &variant.header,
                                          &inputs,
                                          output_views.data(),
                                          output_views.size(),
                                          context.exec});
      if (is_ok(status) && !is_ok(publication_status)) return publication_status;
      return status;
    }

    // Grades the owner callbacks of each published output, then copies every
    // output tensor to its host copy. supplemental grades the setup producer
    // under resources instead of ownership. Returns false on a callback failure.
    bool copy_outputs(Emitter& emit, bool supplemental = false) {
      for (std::size_t port = 0; port < output.size(); ++port) {
        OutputStore& store = output[port];
        const OutputFixture& spec = variant.outputs[port];
        if (stage.object || borrowed_stage)
          require(store.published, "required output was not published");
        if (store.owner.state) {
          Status status = store.owner.wait_ready(store.owner.state, stream.handle());
          emit.grade(
              supplemental ? CheckId::resources : CheckId::ownership,
              supplemental ? "setup.producer.readiness_status" : "ownership.readiness_status",
              status.code == variant.expected_wait_ready,
              status,
              static_cast<double>(status.code),
              static_cast<double>(variant.expected_wait_ready),
              "readiness callback status equals independently declared expectation");
          if (!is_ok(status)) {
            if (supplemental) fail_completion(status);
            return false;
          }
          status = store.owner.record_use(store.owner.state, stream.handle());
          emit.grade(supplemental ? CheckId::resources : CheckId::ownership,
                     supplemental ? "setup.producer.use_status" : "ownership.use_status",
                     status.code == variant.expected_record_use,
                     status,
                     static_cast<double>(status.code),
                     static_cast<double>(variant.expected_record_use),
                     "use callback status equals independently declared expectation");
          if (!is_ok(status)) {
            if (supplemental) fail_completion(status);
            return false;
          }
        } else {
          require(variant.expected_wait_ready == StatusCode::ok &&
                      variant.expected_record_use == StatusCode::ok,
                  "callback failure case published no callback owner");
        }

        bool host_ready = false;
        for (std::size_t i = 0; i < store.tensors.size(); ++i) {
          TensorView view{};
          AllocationLease lease;
          if (stage.object || borrowed_stage)
            std::memcpy(&view, store.bytes.data() + spec.tensor_view_offsets[i], sizeof(view));
          else
            need(store.tensors[i].dense_view(view, lease));
          Tensor& copied = store.copies[i];
          if (view.device == Device::cuda)
            need(cuda_status(cudaMemcpyAsync(copied.data(),
                                             view.data,
                                             copied.layout().bytes,
                                             cudaMemcpyDeviceToHost,
                                             stream.handle())));
          else {
            if (copied.layout().bytes && !host_ready) {
              need(wait(stream, "outputs.host_ready"));
              host_ready = true;
            }
            std::memcpy(copied.data(), view.data, copied.layout().bytes);
          }
        }
      }
      return true;
    }

    Status drain_streams() noexcept {
      gate.open();
      // wait() records a failure in completion_status.
      static_cast<void>(wait(stream, "close.execution"));
      static_cast<void>(wait(producer, "close.producer"));
      return completion_status;
    }

    // Drains, finishes and destroys everything this harness created. After a
    // failed wait it returns early and leaves every object alive.
    Status close(bool already_drained = false) noexcept {
      capture_inputs_ready = false;
      if (closed) return closure_status;
      if ((setup_producer || completion_parent) && !is_ok(completion_status))
        return completion_status;
      if (setup_producer) {
        const Status producer_completion = setup_producer->drain_streams();
        if (!is_ok(producer_completion) && is_ok(completion_status))
          completion_status = producer_completion;
        if (!is_ok(completion_status)) return completion_status;
      }

      Status status = already_drained ? completion_status : drain_streams();
      // A failed wait must not be converted into destruction, even if a later
      // best-effort wait succeeds. The heap owner retains this entire object.
      if (!is_ok(completion_status)) return completion_status;
      if (prepared_context()) {
        // Prove completion and run opt-in finish before entering runtime
        // drain. A failed finish wait must not start runtime destruction.
        if (setup_producer) {
          const Status finished = finish_actual();
          if (!is_ok(completion_status)) return completion_status;
          if (is_ok(status)) status = finished;
        }
        const Status runtime = prepared_executor_ready ? prepared_executor->drain() : success();
        if (!is_ok(completion_status)) return completion_status;
        // A failed prepare can retain its internal executor state before the
        // public executor receives that state. Its adapter owns this harness.
        if (prepared_entered && !prepared_adapter_destroyed) {
          completion_status = failure(StatusCode::cuda_error,
                                      "prepared context cleanup retained its complete owner");
          return completion_status;
        }
        if (!prepared_entered) prepared_pipeline.reset();
        if (!prepared_adapter_destroyed) destroy_prepared_objects();
        if (is_ok(status)) status = runtime;
        closed = true;
        clear_outputs();
        if (prepared_provider_owner.state) {
          prepared_provider_owner.release(prepared_provider_owner.state);
          prepared_provider_owner = {};
        }
        const Status released = allocator.drain();
        if (is_ok(status)) status = released;
        closure_status = status;
        return closure_status;
      }

      if (stage.object && prepare_attempted && !finish_attempted) {
        finish_attempted = true;
        finish_status = stage.object->finish(run);
        // finish can enqueue on a cached supplied stream, including when it
        // returns a declared error. Keep every owner until that work completes.
        static_cast<void>(wait(stream, "close.after_finish.execution"));
        static_cast<void>(wait(producer, "close.after_finish.producer"));
        if (!is_ok(completion_status)) return completion_status;
      }
      if (is_ok(status)) status = finish_status;
      closed = true;
      clear_outputs();
      destroy_stage(stage);
      destroy_model(model);
      for (ModelObject& bound : models) destroy_model(bound);
      for (config::Document* parameters : model_documents) config::destroy_document(parameters);
      model_documents.clear();
      config::destroy_document(document);
      document = nullptr;
      const Status drained = allocator.drain();
      if (is_ok(status)) status = drained;
      closure_status = status;
      return closure_status;
    }

    ~Harness() { static_cast<void>(close()); }  // A destructor cannot report a failure.
  };

  SignalRead actual_signal_field(Harness& harness, std::size_t port, std::size_t offset);
  // False when the subject changed any signal source view the kit wrote.
  bool guard_signal_inputs(Harness& harness);

  // Owns one Harness. When close() finds a failed wait, the harness is
  // deliberately leaked and quarantine is set, since queued work may still
  // reference it. A prepared harness is shared with its executor adapter.
  struct HarnessLifetime {
    bool& quarantine;
    std::unique_ptr<Harness> owned;
    std::unique_ptr<std::shared_ptr<Harness>> prepared_owned;

    HarnessLifetime(const RegisteredType& type,
                    const CaseDefinition& definition,
                    const CaseVariant& variant,
                    const RunOptions& options,
                    bool& quarantine_flag,
                    ProviderStorage* provider = nullptr)
        : quarantine(quarantine_flag) {
      if ((definition.checks & kPreparedRunContext) ||
          (type.kind == RegisteredKind::model && definition.model_count != 0))
        prepared_owned = std::make_unique<std::shared_ptr<Harness>>(
            std::make_shared<Harness>(type, definition, variant, options, provider));
      else
        owned = std::make_unique<Harness>(type, definition, variant, options);
    }

    Harness& get() noexcept { return prepared_owned ? **prepared_owned : *owned; }

    Status close() noexcept {
      if (!owned && !prepared_owned) return success();
      Harness& harness = get();
      const Status status = harness.close();
      if (!is_ok(harness.completion_status)) {
        // Quarantine leak: unproven completion may still read the storage, so it is never freed.
        quarantine = true;
        owned.release();  // NOLINT(bugprone-unused-return-value)
        // Allocated before any work. Retain without allocating on the failure path.
        prepared_owned.release();  // NOLINT(bugprone-unused-return-value)
      }
      return status;  // NOLINT(clang-analyzer-cplusplus.NewDeleteLeaks): the quarantine above
    }

    ~HarnessLifetime() { static_cast<void>(close()); }  // A destructor cannot report a failure.
  };

  struct ComparisonResult {
    bool passed;
    Status status;
    double measured, expected;
    const char* rule;
  };

  bool scalar_marker(const ExpectedTensor& expected) noexcept;
  std::size_t tensor_expectations(const CaseVariant& variant) noexcept;

  // Floating-point values must also be finite to compare equal.
  template <class T>
  bool scalar_equal(T left, T right) noexcept {
    if constexpr (std::is_floating_point_v<T>)
      return std::isfinite(left) && std::isfinite(right) && left == right;
    else
      return left == right;
  }

  template <class T, std::size_t N>
  bool scalar_array_equal(const T (&left)[N], const T (&right)[N]) noexcept {
    return std::equal(std::begin(left), std::end(left), std::begin(right), [](T x, T y) {
      return scalar_equal(x, y);
    });
  }

  const char* raster_scalar_difference(const ComplexRasterBlock& left,
                                       const ComplexRasterBlock& right) noexcept;
  bool canonical_absent(const TensorView& view) noexcept;
  ComplexRasterBlock expected_raster(const CaseVariant& variant);
  bool grade_raster_scalars(const ComplexRasterBlock& actual,
                            const CaseDefinition& definition,
                            const CaseVariant& variant,
                            Emitter& emit);
  bool raster_source_reference(const CaseDefinition& definition,
                               const CaseVariant& variant,
                               const ExpectedTensor& expected) noexcept;
  ComparisonResult compare(const Tensor& actual, const ExpectedTensor& expected);
  SignalFacts observe_signal_inputs(Harness& harness, Emitter& emit, bool references_passed);
  SignalCompletion grade_signal_completion(const CaseDefinition& definition,
                                           const std::array<SignalFacts, 5>& facts,
                                           Emitter& emit);
  bool grade_outputs(Harness& harness, Emitter& emit, CheckId area, const char* check);
  void grade_reference_areas(Harness& harness, Emitter& emit);
  void grade_prepared_resources(Harness& harness, Emitter& emit);

  // One loaded provider model and its retained case table.
  struct Provider {
    ModelObject model{};
    config::Document* document = nullptr;
    ProviderV1 table{};
    bool retained = false;
    ~Provider() {
      if (retained) table.owner.release(table.owner.state);
      destroy_model(model);
      config::destroy_document(document);
    }
  };

  // Reference-counted pack of every loaded provider. Case records point into
  // it, so it lives until the last harness or runtime owner releases it.
  struct ProviderStorage {
    std::atomic<std::size_t> references{1};
    std::vector<std::unique_ptr<Provider>> entries;

    static Status retain(void* state) noexcept {
      static_cast<ProviderStorage*>(state)->references.fetch_add(1, std::memory_order_relaxed);
      return success();
    }

    static void release(void* state) noexcept {
      auto* value = static_cast<ProviderStorage*>(state);
      if (value->references.fetch_sub(1, std::memory_order_acq_rel) == 1) delete value;
    }
  };

  struct ProviderLease {
    ProviderStorage* storage;

    explicit ProviderLease(ProviderStorage* value) noexcept : storage(value) {
      static_cast<void>(ProviderStorage::retain(storage));  // Always succeeds.
    }

    ProviderLease(const ProviderLease&) = delete;
    ProviderLease& operator=(const ProviderLease&) = delete;

    ~ProviderLease() { ProviderStorage::release(storage); }
  };

  // run()'s reference to the provider pack; quarantined once any harness was leaked.
  struct Providers {
    ProviderStorage* storage = new ProviderStorage;
    bool quarantined = false;

    ~Providers() {
      // A quarantined ordinary harness borrows records from this complete
      // pack. Runtime owner bridges also retain it independently.
      if (!quarantined) ProviderStorage::release(storage);
    }
  };

  // ContractOwner handed to the runtime; each reference keeps the provider pack alive.
  struct RuntimeProviderOwner {
    std::atomic<std::size_t> references{1};
    ProviderLease provider;

    explicit RuntimeProviderOwner(ProviderStorage* storage) noexcept : provider(storage) {}

    static Status retain(void* state) noexcept {
      static_cast<RuntimeProviderOwner*>(state)->references.fetch_add(1, std::memory_order_relaxed);
      return success();
    }

    static void release(void* state) noexcept {
      auto* value = static_cast<RuntimeProviderOwner*>(state);
      if (value->references.fetch_sub(1, std::memory_order_acq_rel) == 1) delete value;
    }

    ContractOwner owner() noexcept {
      return {this,
              retain,
              release,
              [](void*, cudaStream_t) noexcept { return success(); },
              [](void*, cudaStream_t) noexcept { return success(); }};
    }
  };

  struct RuntimeProviderDeleter {
    void operator()(RuntimeProviderOwner* value) const noexcept {
      RuntimeProviderOwner::release(value);
    }
  };

  // Pipeline node that configures the auxiliary stages when the runtime
  // configures it. For explicit setup it also owns the models through its slots.
  class AuxiliaryConfigureStage final : public IStage {
    std::shared_ptr<AuxiliaryStages> auxiliary_;
    ProviderLease provider_;

   public:
    AuxiliaryConfigureStage(std::shared_ptr<AuxiliaryStages> auxiliary, ProviderStorage* provider)
        : auxiliary_(std::move(auxiliary)), provider_(provider) {}

    ~AuxiliaryConfigureStage() override { auxiliary_->destroy_stages(); }

    StageInfo info() const noexcept override {
      return {"curf.testing.auxiliary_configure",
              nullptr,
              0,
              nullptr,
              0,
              auxiliary_->model_slots.empty() ? nullptr : auxiliary_->model_slots.data(),
              static_cast<std::int32_t>(auxiliary_->model_slots.size()),
              0,
              {}};
    }

    Status configure(const Params&, const ModelBindings& actual) noexcept override {
      if (!auxiliary_->owned_bindings.empty()) {
        if (actual.count != auxiliary_->owned_bindings.size())
          return invalid("explicit ownership setup model count differs");
        for (const ModelBinding& bound : auxiliary_->owned_bindings)
          if (actual.at(bound.slot) != bound.model)
            return invalid("explicit ownership setup model identity differs");
      }
      return auxiliary_->configure();
    }

    Status prepare(const RunContext&) noexcept override { return success(); }

    Status execute(BlockContext&, const Inputs&, Outputs&) noexcept override { return success(); }

    Status finish(const RunContext&) noexcept override { return success(); }
  };

  // Storage for the ownership check, which runs the subject in a real
  // Pipeline and holds its output leases on a separate consumer.
  struct OwnershipState {
    const RegisteredType type;
    const CaseDefinition& definition;
    const CaseVariant& variant;
    const RunOptions options;
    std::unique_ptr<RuntimeProviderOwner, RuntimeProviderDeleter> runtime_owner;
    Stream consumer;
    MemoryPool pinned;
    Gate gate;
    std::vector<OutputLease> leases;
    std::vector<std::vector<Tensor>> copied;
    std::unique_ptr<Pipeline> pipeline;
    std::unique_ptr<OneSlotExecutor> executor;
    StageObject subject{}, input{}, setup{};
    std::shared_ptr<AuxiliaryStages> auxiliary;
    std::vector<ModelObject> models;
    config::Document* document = nullptr;
    std::vector<config::Document*> model_documents;
    std::thread host_consumer;
    std::mutex host_mutex;
    std::condition_variable host_condition;
    bool host_valid = false, host_entered = false, release_host = false, host_timeout = false;
    bool executor_prepared = false, closed = false;
    FactoryPhase factory_phase = FactoryPhase::none;
    Status completion_status = success(), runtime_status = success();

    OwnershipState(const RegisteredType& subject_type,
                   const CaseDefinition& case_definition,
                   const CaseVariant& case_variant,
                   const RunOptions& run_options,
                   ProviderStorage* storage)
        : type(subject_type),
          definition(case_definition),
          variant(case_variant),
          options(run_options),
          runtime_owner(new RuntimeProviderOwner(storage)),
          gate(run_options.timeout_ms) {}

    void observe(const char* point) noexcept { (void)point; }

    Status wait_consumer(const char* point) noexcept {
      if (!consumer.valid()) return success();
      const Status status = consumer.synchronize();
      (void)point;
      if (!is_ok(status) && is_ok(completion_status)) completion_status = status;
      return status;
    }

    Status drain_executor() noexcept {
      if (!executor || !executor_prepared) return success();
      const Status status = executor->drain();
      if (!is_ok(status) && status.code != StatusCode::work_limit && is_ok(runtime_status))
        runtime_status = status;
      observe("ownership.executor_drained");
      return status;
    }

    void detach_runtime() noexcept {
      executor.reset();
      executor_prepared = false;
      pipeline.reset();
      observe("ownership.runtime_detached");
    }

    Status close() noexcept {
      if (closed) return success();
      gate.open();
      {
        std::lock_guard lock(host_mutex);
        release_host = true;
        host_condition.notify_all();
      }
      if (host_consumer.joinable()) {
        try {
          host_consumer.join();
        } catch (...) {
          completion_status = failure(StatusCode::internal, "ownership host wait failed");
        }
      }
      // drain_executor records a failure other than work_limit in runtime_status;
      // wait_consumer records one in completion_status.
      static_cast<void>(drain_executor());
      static_cast<void>(wait_consumer("ownership.close.consumer"));
      if (!is_ok(completion_status)) return completion_status;
      for (OutputLease& lease : leases) lease.reset();
      // Before configure starts, Pipeline's default member destruction would
      // drop models before nodes. Dispose only unused auxiliaries first, and
      // only when no unpublished runtime State still retains provider backing.
      if (auxiliary && !auxiliary->entered && !auxiliary->destroyed) {
        if (runtime_owner->references.load(std::memory_order_acquire) != 1) {
          completion_status =
              failure(StatusCode::io_error, "unstarted auxiliary setup still has runtime backing");
          return completion_status;
        }
        auxiliary->destroy_stages();
      }
      detach_runtime();
      static_cast<void>(wait_consumer("ownership.close.after_runtime"));
      if (!is_ok(completion_status)) return completion_status;
      // An accepted runtime State can survive failed prepare/poll/drain or
      // destruction. Its scene owner retains this provider token. Check only
      // after every kit lease and public runtime handle has been dropped.
      if (runtime_owner->references.load(std::memory_order_acquire) != 1) {
        completion_status =
            failure(StatusCode::io_error,
                    "runtime still retains provider backing after ownership shutdown");
        return completion_status;
      }
      closed = true;
      return success();
    }

    ~OwnershipState() {
      destroy_stage(subject);
      destroy_stage(input);
      destroy_stage(setup);
      if (auxiliary) auxiliary->destroy_stages();
      for (ModelObject& object : models) destroy_model(object);
      auxiliary.reset();
      for (config::Document* parameters : model_documents) config::destroy_document(parameters);
      config::destroy_document(document);
    }
  };

  void run_ownership(Registry& registry,
                     const RegisteredType& type,
                     const CaseDefinition& definition,
                     const CaseVariant& variant,
                     const RunOptions& options,
                     Emitter& emit,
                     Providers& providers);
  void run_concurrency(Registry& registry,
                       const RegisteredType& type,
                       const CaseDefinition& definition,
                       const CaseVariant& variant,
                       const RunOptions& options,
                       Emitter& emit,
                       bool& quarantine,
                       ProviderStorage* provider);
  void run_setup_producer(Harness& harness, Emitter& emit);
  void grade_signal_domain(Registry& registry,
                           const RegisteredType& type,
                           const CaseDefinition& definition,
                           const RunOptions& options,
                           Emitter& emit,
                           bool& quarantine,
                           ProviderStorage* provider,
                           SignalCompletion prerequisite,
                           const std::array<SignalFacts, 5>& original,
                           bool original_passed);

  // What one variant run observed: whether outputs were graded, their host
  // copies, and the signal facts seen on the inputs.
  struct VariantEvidence {
    bool observed = false;
    std::vector<Tensor> copies;
    SignalFacts signal{};
  };

  VariantEvidence run_variant(Registry& registry,
                              const RegisteredType& type,
                              const CaseDefinition& definition,
                              const CaseVariant& variant,
                              const RunOptions& options,
                              Emitter& emit,
                              CheckId area,
                              const char* check,
                              bool& quarantine,
                              bool delayed = false,
                              bool capture = false,
                              ProviderStorage* provider = nullptr,
                              bool signal_baseline = false);
  bool successful_variant(const CaseVariant& variant) noexcept;
  bool changed_partition(const CaseVariant& first, const CaseVariant& second) noexcept;
  bool compare_repeated(const VariantEvidence& first,
                        const VariantEvidence& second,
                        const CaseVariant& variant,
                        Emitter& emit);
  void validate_variant(const CaseVariant& variant,
                        const RunOptions& options,
                        bool ordered = false);
  std::size_t checked_sum(std::size_t total, std::size_t addend);
  bool same_spec(const TensorSpec& first, const TensorSpec& second) noexcept;
  std::size_t checked_tensor_bytes(const TensorSpec& spec);
  void validate_one_producer(Registry& registry,
                             const RegisteredType& type,
                             const CaseDefinition& definition,
                             const RunOptions& options);
  void validate_ordered_case(Registry& registry, const CaseDefinition& definition);
  bool run_ordered_replay(Registry& registry,
                          const RegisteredType& type,
                          const CaseDefinition& definition,
                          const RunOptions& options,
                          Emitter& emit,
                          Providers& providers,
                          VariantEvidence& whole_evidence);
}  // namespace curf::testing::detail
