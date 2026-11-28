// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Carrier buffers that a scattering mechanism fills and the scatter stage copies.
 *
 * PreparedSink implements ICarrierSink's reserve/submit/cancel protocol with
 * seven tensors per slot (one slot per sub-batch, each with its own carrier
 * capacity), ready/tail events and a refcounted ContractOwner. SubBatchRange
 * gives one mechanism of several a contiguous range of the slots.
 * Slots move free -> reserved -> submitted -> pending -> free. An event fault
 * quarantines the sink rather than free buffers that may still be in use.
 * The stage serializes all calls; the refcount does not make it thread safe.
 */
#pragma once
#include "common/models.hpp"

namespace curf::scene::detail {
  // The MechanismCapacity::amp_forms bit of a source form.
  constexpr std::uint32_t amp_form_bit(AmpForm form) noexcept {
    return 1u << static_cast<std::uint32_t>(form);
  }

  // The source forms a sink slot may hold.
  constexpr std::uint32_t kSupportedAmpForms =
      amp_form_bit(AmpForm::scalar_identity) | amp_form_bit(AmpForm::diagonal);

  // Coefficients per carrier of the source forms the sink holds: [a] or [S_hh, S_vv].
  constexpr std::int64_t sink_components(AmpForm form) noexcept {
    return form == AmpForm::diagonal ? 2 : 1;
  }

  // Coefficients per carrier of a slot that may hold any of `amp_forms`.
  constexpr std::int64_t sink_components(std::uint32_t amp_forms) noexcept {
    return amp_forms & amp_form_bit(AmpForm::diagonal) ? sink_components(AmpForm::diagonal)
                                                       : sink_components(AmpForm::scalar_identity);
  }

  // One sink slot's capacity: carriers per source TX and the AmpForm bits
  // (scalar_identity and/or diagonal) its reservations may use.
  struct SinkSlotCapacity {
    std::size_t carriers = 0;
    std::uint32_t amp_forms = amp_form_bit(AmpForm::scalar_identity);
    bool path_correction = false;
  };

  // One prepared reservation per sub-batch of the bound mechanisms' capacities.
  class PreparedSink final : public ICarrierSink {
    // One partition's tensors, the batch views into them and the generation
    // token. `ready` fences the producer; `tail` fences the last consumer.
    struct Slot {
      std::array<Tensor, 7> storage{};
      Tensor path_correction;
      CarrierBatch batch{};
      Event ready, tail;
      std::uint64_t token = 0;
      std::size_t maximum_carriers = 0;
      std::uint32_t amp_forms = 0;  // AmpForm bits a reservation may use
      bool supports_path_correction = false;
      enum class Phase { free, reserved, submitted, pending, quarantined } phase = Phase::free;
      bool ready_recorded = false, tail_recorded = false;
    };

    // Shared lifetime root for all slots and the stream. The sink and each
    // outstanding reservation hold a reference. A failed root is never freed.
    struct State {
      std::atomic<std::size_t> references{1};
      std::vector<Slot> slots;
      Stream stream;
      std::size_t count = 0, windows = kMaximumWindows;
      std::uint64_t next = 1;
      bool failed = false, closed = false;
      // Callbacks in order: retain, release, wait_ready (orders a consumer
      // after every recorded ready event) and record_use (on the one prepared
      // stream). The last release drains the stream before delete; if that
      // fails, the root is leaked on purpose.
      ContractOwner owner() noexcept {
        return {this,
                [](void* root) noexcept {
                  static_cast<State*>(root)->references.fetch_add(1);
                  return success();
                },
                [](void* root) noexcept {
                  State* state = static_cast<State*>(root);
                  if (state->references.fetch_sub(1) != 1) return;
                  if (state->failed) return;
                  const Status status = state->stream.synchronize();
                  if (!is_ok(status)) {
                    state->failed = true;
                    return;
                  }
                  delete state;
                },
                [](void* root, cudaStream_t stream) noexcept {
                  State& state = *static_cast<State*>(root);
                  if (state.failed)
                    return failure(StatusCode::cuda_error, "carrier sink is quarantined");
                  for (std::size_t i = 0; i < state.count; ++i)
                    if (state.slots[i].ready_recorded) {
                      const cudaError_t error =
                          cudaStreamWaitEvent(stream, state.slots[i].ready.handle(), 0);
                      if (error != cudaSuccess) {
                        state.failed = true;
                        return cuda_status(error);
                      }
                    }
                  return success();
                },
                [](void* root, cudaStream_t stream) noexcept {
                  State& state = *static_cast<State*>(root);
                  if (stream != state.stream.handle()) {
                    state.failed = true;
                    return invalid("carrier sink consumer stream was not prepared");
                  }
                  for (std::size_t i = 0; i < state.count; ++i)
                    for (Tensor& tensor : state.slots[i].storage)
                      if (tensor.lease().valid()) {
                        const Status status = tensor.record_use(state.stream);
                        if (!is_ok(status)) {
                          state.failed = true;
                          return status;
                        }
                      }
                  return success();
                }};
      }
    };

    State* state_ = nullptr;

   public:
    // Close admission and drop the sink's reference; outstanding reservations
    // can keep State alive after the sink is gone.
    ~PreparedSink() override {
      if (state_) {
        state_->closed = true;
        state_->owner().release(state_);
      }
    }

    // Allocate tensors and events once, one slot per entry of `slots`.
    // Slot i stores f64 anchor[3], f64 position[TX,carrier,3], f32
    // velocity[TX,carrier,3], c64 coefficients[TX,carrier,K] and per-carrier
    // ID/class/bounce labels for up to slots[i].carriers carriers; a block's
    // reservation may use fewer. K is 2 when slots[i].amp_forms includes
    // diagonal, else 1.
    Status prepare(const RunContext& run,
                   std::span<const SinkSlotCapacity> slots,
                   std::uint32_t applied,
                   std::size_t windows = kMaximumWindows) noexcept {
      if (state_ || slots.empty() || slots.size() > std::numeric_limits<std::int32_t>::max() ||
          windows < 1 || windows > kMaximumHistory)
        return invalid("carrier sink capacity differs");
      for (const SinkSlotCapacity& slot : slots)
        if (slot.carriers > std::numeric_limits<std::int32_t>::max() || !slot.amp_forms ||
            (slot.amp_forms & ~kSupportedAmpForms))
          return invalid("carrier sink capacity differs");
      try {
        auto storage = std::make_unique<State>();
        State* state = storage.get();
        state->count = slots.size();
        state->slots.resize(state->count);
        state->windows = windows;

        Status status = prepare_stream(run, state->stream);
        for (std::size_t i = 0; is_ok(status) && i < state->count; ++i) {
          Slot& slot = state->slots[i];
          const std::size_t carriers = slots[i].carriers;
          const std::int64_t components = sink_components(slots[i].amp_forms);
          slot.maximum_carriers = carriers;
          slot.amp_forms = slots[i].amp_forms;
          slot.supports_path_correction = slots[i].path_correction;

          CarrierBatchHeader& header = slot.batch.header;
          header.contract = kCarrierBatchId;
          header.mechanism_id = 1;
          header.presence = kHasVelocity | kHasLabels;
          header.applied = applied;
          header.layout = CarrierLayout::per_tx;
          header.freq_dep = FreqDep::none;
          header.amp_form = AmpForm::scalar_identity;
          header.n_tx = static_cast<std::int32_t>(windows);
          header.n_ch = 1;
          header.n_carriers = static_cast<std::int32_t>(carriers);
          header.n_pol = 1;
          header.n_terms = 1;

          const std::int64_t anchor_shape[] = {3},
                             vector_shape[] = {static_cast<std::int64_t>(windows),
                                               static_cast<std::int64_t>(carriers),
                                               3},
                             amplitude_shape[] = {static_cast<std::int64_t>(windows),
                                                  static_cast<std::int64_t>(carriers),
                                                  components},
                             label_shape[] = {static_cast<std::int64_t>(carriers)};
          status = prepare_tensor(run, DType::f64, Device::cuda, anchor_shape, slot.storage[0]);
          if (is_ok(status))
            status = prepare_tensor(run, DType::f64, Device::cuda, vector_shape, slot.storage[1]);
          if (is_ok(status))
            status = prepare_tensor(run, DType::f32, Device::cuda, vector_shape, slot.storage[2]);
          if (is_ok(status))
            status =
                prepare_tensor(run, DType::c64, Device::cuda, amplitude_shape, slot.storage[3]);
          if (is_ok(status))
            status = prepare_tensor(run, DType::i64, Device::cuda, label_shape, slot.storage[4]);
          if (is_ok(status))
            status = prepare_tensor(run, DType::u16, Device::cuda, label_shape, slot.storage[5]);
          if (is_ok(status))
            status = prepare_tensor(run, DType::u8, Device::cuda, label_shape, slot.storage[6]);
          if (is_ok(status) && slot.supports_path_correction)
            status = prepare_tensor(run,
                                    DType::f32,
                                    Device::cuda,
                                    std::span(vector_shape).first<2>(),
                                    slot.path_correction);
          if (is_ok(status)) status = Event::create(run.device, slot.ready);
          if (is_ok(status)) status = Event::create(run.device, slot.tail);
        }
        if (!is_ok(status)) {
          return status;
        }

        state_ = storage.release();
        return success();
      } catch (const std::bad_alloc&) {
        return failure(StatusCode::out_of_memory, "carrier sink setup allocation failed");
      } catch (...) {
        return failure(StatusCode::internal, "carrier sink setup failed");
      }
    }

    // Admit an exact header and return views of the active rows plus a new
    // token. Spectral stores are not supported. A slot whose tail is still
    // pending is refused rather than waited on. Success adds one root
    // reference, released by cancel or retire. Failure clears *out.
    Status reserve(const CarrierBatchHeader& header,
                   const SpectralCurveBinding& spectra,
                   CarrierReservation* out,
                   const ExecCtx& ctx) noexcept override {
      if (out) *out = {};
      const Status binding_status = validate(spectra);
      if (!is_ok(binding_status)) return binding_status;
      if (!out || !state_ || state_->closed || state_->failed ||
          ctx.stream != state_->stream.handle() || ctx.device != 0 || spectra.store ||
          spectra.owner.state || header.sub_batch < 0 ||
          static_cast<std::size_t>(header.sub_batch) >= state_->count)
        return invalid("carrier sink reserve differs");

      Slot& slot = state_->slots[static_cast<std::size_t>(header.sub_batch)];
      if (slot.phase == Slot::Phase::pending) {
        bool complete = false;
        const Status status = slot.tail.query(complete);
        if (!is_ok(status)) {
          state_->failed = true;
          return status;
        }
        if (!complete) return failure(StatusCode::work_limit, "point reservation tail is pending");
        slot.phase = Slot::Phase::free;
      }
      if (slot.phase != Slot::Phase::free)
        return failure(StatusCode::work_limit, "point reservation is occupied");

      // Only the per-block fields, the mechanism ID and a declared source form
      // may differ from the prepared header.
      if (header.amp_form > AmpForm::full || !(slot.amp_forms & amp_form_bit(header.amp_form)))
        return invalid("carrier form is not one of the mechanism's declared amp_forms");
      CarrierBatchHeader expected = slot.batch.header;
      expected.block_index = header.block_index;
      expected.mechanism_id = header.mechanism_id;
      expected.amp_form = header.amp_form;
      expected.presence = kHasVelocity | kHasLabels;
      if (slot.supports_path_correction && (header.presence & kHasPathCorrection))
        expected.presence |= kHasPathCorrection;
      if (header.n_carriers < 0 || std::size_t(header.n_carriers) > slot.maximum_carriers)
        return invalid("carrier rows exceed prepared capacity");
      expected.n_carriers = header.n_carriers;
      expected.n_tx = header.n_tx;
      expected.sub_batch = header.sub_batch;
      expected.end_of_block = header.end_of_block;
      if (header.n_tx < 0 || header.n_tx > static_cast<std::int32_t>(state_->windows) ||
          std::memcmp(&expected, &header, sizeof(header)) != 0 ||
          state_->next == std::numeric_limits<std::uint64_t>::max())
        return invalid("point reservation metadata differs");

      CarrierArrays arrays{};
      TensorView* views[] = {&arrays.anchor,
                             &arrays.entry_pos,
                             &arrays.velocity,
                             &arrays.amplitude,
                             &arrays.instance_id,
                             &arrays.class_id,
                             &arrays.bounce_order};
      for (std::size_t i = 0; i < slot.storage.size(); ++i) {
        AllocationLease lease;
        const Status status = slot.storage[i].dense_view(*views[i], lease);
        if (!is_ok(status)) return status;
        // Shrink the views to this block's TX and carrier rows and the
        // amplitude to the form's coefficients.
        if (i == 1 || i == 2 || i == 3) {
          views[i]->shape[0] = header.n_tx;
          views[i]->shape[1] = header.n_carriers;
        } else if (i >= 4)
          views[i]->shape[0] = header.n_carriers;
      }
      arrays.amplitude.shape[2] = sink_components(header.amp_form);
      if (header.presence & kHasPathCorrection) {
        AllocationLease lease;
        const Status status = slot.path_correction.dense_view(arrays.internal_path, lease);
        if (!is_ok(status)) return status;
        arrays.internal_path.shape[0] = header.n_tx;
        arrays.internal_path.shape[1] = header.n_carriers;
      }

      slot.batch.header = header;
      slot.batch.arrays = arrays;
      slot.batch.spectra = nullptr;
      slot.token = state_->next++;
      slot.phase = Slot::Phase::reserved;
      // This owner's retain only counts a reference and always succeeds.
      static_cast<void>(state_->owner().retain(state_));
      *out = {slot.token, arrays};
      return success();
    }

    // Seal a reserved batch by recording `ready` on the producer stream; this
    // does not wait for the host. An event failure quarantines the slot and
    // the sink; cancel cannot free it afterwards.
    Status submit(const CarrierBatchHeader& header,
                  std::uint64_t token,
                  const ExecCtx& ctx) noexcept override {
      Slot* slot = find_slot(token);
      if (!slot || slot->phase != Slot::Phase::reserved || ctx.stream != state_->stream.handle() ||
          std::memcmp(&slot->batch.header, &header, sizeof(header)))
        return invalid("carrier sink submit differs");

      const Status status = slot->ready.record_after_completion(state_->stream);
      if (!is_ok(status)) {
        slot->phase = Slot::Phase::quarantined;
        state_->failed = true;
        return status;
      }
      slot->ready_recorded = true;
      slot->phase = Slot::Phase::submitted;
      return success();
    }

    // Retire a reserved token. Producer work may already be queued, so this
    // records a tail event instead of treating the buffer as unused.
    Status cancel(std::uint64_t token, const ExecCtx& ctx) noexcept override {
      Slot* slot = find_slot(token);
      if (!slot || slot->phase != Slot::Phase::reserved || ctx.stream != state_->stream.handle())
        return invalid("carrier sink cancel differs");
      return retire(*slot);
    }

    // The submitted batch in slot `index`, or null if there is none.
    const CarrierBatch* submitted(std::size_t index) const noexcept {
      return state_ && index < state_->count && state_->slots[index].phase == Slot::Phase::submitted
                 ? &state_->slots[index].batch
                 : nullptr;
    }

    // Number of prepared slots (sub-batches).
    std::size_t count() const noexcept { return state_ ? state_->count : 0; }

    // The slot index holding `token`, or count() when no slot holds it.
    std::size_t slot_of(std::uint64_t token) const noexcept {
      for (std::size_t i = 0; state_ && token && i < state_->count; ++i)
        if (state_->slots[i].token == token) return i;
      return count();
    }

    // Cancel every reservation still open in slots [first, first + count), as
    // after a failing mechanism. Returns the first failure; it is secondary to
    // that mechanism's own status.
    Status cancel_open(std::size_t first, std::size_t count) noexcept {
      if (!state_) return invalid("carrier sink is absent");
      Status result = success();
      for (std::size_t i = first; i < first + count && i < state_->count; ++i) {
        Slot& slot = state_->slots[i];
        if (slot.phase != Slot::Phase::reserved) continue;
        const Status status = retire(slot);
        if (is_ok(result)) result = status;
      }
      return result;
    }

    // Retire all submitted batches after the caller has queued their reads.
    Status retire_all() noexcept {
      if (!state_) return invalid("carrier sink is absent");
      for (std::size_t i = 0; i < state_->count; ++i) {
        Slot& slot = state_->slots[i];
        if (slot.phase == Slot::Phase::submitted) {
          const Status status = retire(slot);
          if (!is_ok(status)) return status;
        }
      }
      return success();
    }

    // Close new reservations and drain the stream. A failed drain marks State
    // unsafe to destroy.
    Status finish() noexcept {
      if (!state_) return success();
      state_->closed = true;
      const Status status = state_->stream.synchronize();
      if (!is_ok(status)) state_->failed = true;
      return status;
    }

   private:
    Slot* find_slot(std::uint64_t token) noexcept {
      if (!state_ || !token) return nullptr;
      for (std::size_t i = 0; i < state_->count; ++i)
        if (state_->slots[i].token == token) return &state_->slots[i];
      return nullptr;
    }

    // Record the last reader's tail on the stream, then drop the reservation's
    // reference. A later reserve checks this event before reusing the slot.
    Status retire(Slot& slot) noexcept {
      const Status status = slot.tail.record_after_completion(state_->stream);
      if (!is_ok(status)) {
        slot.phase = Slot::Phase::quarantined;
        state_->failed = true;
        return status;
      }
      slot.tail_recorded = true;
      slot.phase = Slot::Phase::pending;
      state_->owner().release(state_);
      return success();
    }
  };

  // One mechanism's view of a PreparedSink: its local sub-batches
  // 0 .. count - 1 are the sink's slots first .. first + count - 1. Headers
  // are translated on reserve and submit; a local sub-batch, or a token on
  // cancel, outside the range is refused, so a mechanism never reaches
  // another mechanism's slots.
  // Borrows the sink for one evaluate call.
  class SubBatchRange final : public ICarrierSink {
   public:
    SubBatchRange(PreparedSink& sink, std::int32_t first, std::int32_t count) noexcept
        : sink_(sink), first_(first), count_(count) {}

    Status reserve(const CarrierBatchHeader& header,
                   const SpectralCurveBinding& spectra,
                   CarrierReservation* out,
                   const ExecCtx& ctx) noexcept override {
      CarrierBatchHeader slot_header = header;
      if (!translate(slot_header)) {
        if (out) *out = {};
        return invalid("mechanism sub-batch is outside its declared sub-batches");
      }
      return sink_.reserve(slot_header, spectra, out, ctx);
    }

    Status submit(const CarrierBatchHeader& header,
                  std::uint64_t token,
                  const ExecCtx& ctx) noexcept override {
      CarrierBatchHeader slot_header = header;
      if (!translate(slot_header))
        return invalid("mechanism sub-batch is outside its declared sub-batches");
      return sink_.submit(slot_header, token, ctx);
    }

    Status cancel(std::uint64_t token, const ExecCtx& ctx) noexcept override {
      const std::size_t slot = sink_.slot_of(token);
      if (slot < static_cast<std::size_t>(first_) ||
          slot >= static_cast<std::size_t>(first_) + static_cast<std::size_t>(count_))
        return invalid("mechanism token is outside its declared sub-batches");
      return sink_.cancel(token, ctx);
    }

    // Close what a failing mechanism left open in its range. Its own status
    // is the one reported, so a cancel failure here is not.
    void cancel_open() noexcept {
      (void)sink_.cancel_open(static_cast<std::size_t>(first_), static_cast<std::size_t>(count_));
    }

   private:
    bool translate(CarrierBatchHeader& header) const noexcept {
      if (header.sub_batch < 0 || header.sub_batch >= count_) return false;
      header.sub_batch += first_;
      return true;
    }

    PreparedSink& sink_;
    std::int32_t first_, count_;
  };
}  // namespace curf::scene::detail
