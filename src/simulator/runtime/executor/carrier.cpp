// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief CarrierSink: a fixed pool of device carrier batches handed from a
 * scattering producer to consumer streams.
 *
 * Each prepared capacity owns one reservation. A batch moves free -> reserved
 * -> submitted -> released and returns to free once every stream that used it
 * has completed.
 */
#include <algorithm>
#include <array>
#include <cstdint>
#include <new>

#include "internal.hpp"

namespace curf::executor_detail {
  namespace {
    enum class ReservationPhase : std::uint8_t { free, reserved, submitted, released };

    struct Reservation {
      CarrierCapacity capacity{};
      CarrierBatch batch{};
      std::array<Tensor, kCarrierArrayViewCount> tensors;
      ContractOwner spectral_owner{};
      Event readiness;
      std::vector<ExternalUse> external;
      std::uint64_t token = 0;
      std::size_t leases = 0;
      ReservationPhase phase = ReservationPhase::free;
      bool recorded = false;
      bool taken = false;
      ~Reservation() { release(spectral_owner); }
    };

    // The carrier array views in for_each_view order, which indexes the reservation tensors.
    std::array<TensorView*, kCarrierArrayViewCount> fields(CarrierArrays& arrays) noexcept {
      std::array<TensorView*, kCarrierArrayViewCount> views{};
      std::size_t index = 0;
      for_each_view(arrays, [&](TensorView& view) { views[index++] = &view; });
      return views;
    }

    // Complex amplitude components per carrier for one amplitude form.
    std::size_t components(AmpForm form, std::uint8_t polarization_count) noexcept {
      switch (form) {
        case AmpForm::scalar_identity:
          return 1;
        case AmpForm::diagonal:
          return 2;
        case AmpForm::symmetric:
          return 3;
        case AmpForm::full:
          return 4;
        case AmpForm::projected:
          return polarization_count;
      }
      return 0;
    }

    // Leading [transmitter][channel] axes follow the layout, then the carrier
    // axis, then up to two trailing axes (a zero extent is omitted).
    TensorSpec carrier_spec(const CarrierBatchHeader& header,
                            DType dtype,
                            int trailing_extent = 0,
                            int last_extent = 0) noexcept {
      TensorSpec spec{dtype, Device::cuda, 0, {}};
      if (header.layout != CarrierLayout::static_c) spec.shape[spec.rank++] = header.n_tx;
      if (header.layout == CarrierLayout::per_tx_channel) spec.shape[spec.rank++] = header.n_ch;
      spec.shape[spec.rank++] = header.n_carriers;
      if (trailing_extent) spec.shape[spec.rank++] = trailing_extent;
      if (last_extent) spec.shape[spec.rank++] = last_extent;
      return spec;
    }

    // One spec per carrier array; an absent optional array has rank 0.
    std::array<TensorSpec, kCarrierArrayViewCount> carrier_specs(
        const CarrierCapacity& capacity) noexcept {
      const CarrierBatchHeader& header = capacity.header;
      std::array<TensorSpec, kCarrierArrayViewCount> specs{};
      specs[0] = {DType::f64, Device::cuda, 1, {3}};
      specs[1] = carrier_spec(header, capacity.geometry_dtype, 3);
      if (header.presence & kHasExitPos)
        specs[2] = carrier_spec(header, capacity.geometry_dtype, 3);
      if (header.presence & (kHasInternalPath | kHasPathCorrection))
        specs[3] = carrier_spec(header, DType::f32);
      if (header.presence & kHasVelocity)
        specs[4] = carrier_spec(header, capacity.geometry_dtype, 3);

      const bool independent = header.freq_dep == FreqDep::component_curves;
      const bool projected = header.amp_form == AmpForm::projected;
      specs[5] = carrier_spec(header,
                              DType::c64,
                              independent && projected
                                  ? header.n_terms
                                  : static_cast<int>(components(header.amp_form, header.n_pol)),
                              independent && projected ? header.n_pol : 0);

      if (header.presence & kHasFreqTableId)
        specs[6] = {DType::u16, Device::cuda, 1, {header.n_carriers}};
      if (header.presence & kHasSpectralCurves)
        specs[7] = carrier_spec(header, DType::u32, header.n_terms);
      if (header.presence & kHasTec) specs[8] = {DType::f32, Device::cuda, 1, {header.n_carriers}};
      if (header.presence & kHasSourceEmission)
        specs[9] = {DType::i64, Device::cuda, 1, {header.n_carriers}};
      if (header.presence & kHasLabels) {
        specs[10] = {DType::i64, Device::cuda, 1, {header.n_carriers}};
        specs[11] = {DType::u16, Device::cuda, 1, {header.n_carriers}};
        specs[12] = {DType::u8, Device::cuda, 1, {header.n_carriers}};
      }
      return specs;
    }

    // A batch fits when its extents are within the capacity and every other
    // header byte matches, ignoring the per-batch block and sub-batch fields.
    bool fits(const CarrierBatchHeader& header, const CarrierCapacity& capacity) noexcept {
      const CarrierBatchHeader& maximum = capacity.header;
      if (header.n_tx < 0 || header.n_tx > maximum.n_tx || header.n_ch < 0 ||
          header.n_ch > maximum.n_ch || header.n_carriers < 0 ||
          header.n_carriers > maximum.n_carriers || header.sub_batch < 0 || header.end_of_block > 1)
        return false;

      CarrierBatchHeader normalized = header;
      normalized.block_index = maximum.block_index;
      normalized.sub_batch = maximum.sub_batch;
      normalized.end_of_block = maximum.end_of_block;
      normalized.n_tx = maximum.n_tx;
      normalized.n_ch = maximum.n_ch;
      normalized.n_carriers = maximum.n_carriers;
      return std::memcmp(&normalized, &maximum, sizeof(maximum)) == 0;
    }

    // Views of the reserved tensors reshaped to the active (possibly smaller) header.
    Status active_arrays(const Reservation& reservation,
                         const CarrierBatchHeader& header,
                         CarrierArrays& out) noexcept {
      CarrierCapacity active = reservation.capacity;
      active.header = header;
      const std::array<TensorSpec, kCarrierArrayViewCount> specs = carrier_specs(active);
      std::array<TensorView*, kCarrierArrayViewCount> views = fields(out);
      for (std::size_t i = 0; i < kCarrierArrayViewCount; ++i) {
        if (!specs[i].rank) {
          *views[i] = {};
          continue;
        }
        Status status = tensor_view(reservation.tensors[i], *views[i]);
        if (!is_ok(status)) return status;
        views[i]->rank = specs[i].rank;
        std::copy(std::begin(specs[i].shape),
                  std::end(specs[i].shape),
                  std::begin(views[i]->shape));
      }
      return success();
    }
  }  // namespace

  struct CarrierState {
    MemoryPool pool;
    Stream producer;
    std::vector<Stream> streams;
    std::vector<std::unique_ptr<Reservation>> reservations;
    CarrierSinkOptions options;
    std::uint64_t next_token = 1;
    Status fault = success();
    bool closed = false;
    bool device_drain_required = false;
    bool permanent_quarantine = false;
    std::shared_ptr<CarrierState> quarantine;

    Reservation* find(std::uint64_t token) noexcept {
      if (!token) return nullptr;
      for (std::unique_ptr<Reservation>& reservation : reservations)
        if (reservation->token == token && reservation->phase != ReservationPhase::free)
          return reservation.get();
      return nullptr;
    }

    // Mark the end of producer work on a reservation; a failure faults the sink.
    Status terminal_fence(Reservation& reservation) noexcept {
      Status status = reservation.readiness.record_after_completion(producer);
      if (is_ok(status))
        reservation.recorded = true;
      else
        first_error(fault, status);
      return status;
    }

    // Return released reservations to the free list once the producer and
    // every consumer stream that used them have completed.
    Status collect() noexcept {
      if (!is_ok(fault)) return fault;
      for (std::unique_ptr<Reservation>& owner : reservations) {
        Reservation& reservation = *owner;
        if (reservation.phase != ReservationPhase::released || reservation.leases) continue;

        bool complete = false;
        Status status = reservation.readiness.query(complete);
        if (!is_ok(status)) {
          first_error(fault, status);
          return status;
        }
        if (!complete) continue;

        for (ExternalUse& external : reservation.external)
          if (external.used) {
            if (!external.recorded) {
              status = external.fence.record_after_completion(external.stream);
              if (!is_ok(status)) {
                first_error(fault, status);
                return status;
              }
              external.recorded = true;
            }
            status = external.fence.query(complete);
            if (!is_ok(status)) {
              first_error(fault, status);
              return status;
            }
            if (!complete) break;
          }
        if (!complete) continue;

        release(reservation.spectral_owner);
        reservation.batch.spectra = nullptr;
        reservation.token = 0;
        reservation.phase = ReservationPhase::free;
      }
      return success();
    }

    // Close the sink. With `discard`, unleased reservations are freed; without
    // it, a reserved or untaken submitted batch counts as retained. Storage is
    // released only after every stream synchronized and nothing is retained.
    Status shutdown(bool discard) noexcept {
      closed = true;
      Status synchronization = success();
      for (const Stream& stream : streams) first_error(synchronization, stream.synchronize());
      if (device_drain_required) first_error(synchronization, synchronize_device(options.device));
      first_error(fault, synchronization);

      const bool safe_to_release = is_ok(synchronization) && !permanent_quarantine;
      bool retained = false;
      for (std::unique_ptr<Reservation>& owner : reservations) {
        Reservation& reservation = *owner;
        retained |= reservation.leases != 0;
        if (!discard && (reservation.phase == ReservationPhase::reserved ||
                         (reservation.phase == ReservationPhase::submitted && !reservation.taken)))
          retained = true;
        if (safe_to_release && !reservation.leases && discard) {
          release(reservation.spectral_owner);
          reservation.phase = ReservationPhase::free;
          reservation.token = 0;
        }
      }

      if (safe_to_release && !retained) quarantine.reset();
      if (!is_ok(fault)) return fault;
      return retained ? work_limit("carrier reservation or output is retained") : success();
    }
  };
}  // namespace curf::executor_detail

namespace curf {
  CarrierSink::~CarrierSink() {
    if (state_) {
      state_->quarantine = state_;
      // A destructor cannot report a failure.
      static_cast<void>(state_->shutdown(true));
    }
  }

  Status CarrierSink::prepare(const CarrierCapacity* capacities,
                              std::size_t count,
                              const Stream& producer,
                              const CarrierSinkOptions& options) noexcept {
    using namespace executor_detail;
    if (state_ || !capacities || !count || count > 256 || !producer.valid() ||
        producer.device_id() != options.device || options.external_stream_count > 256 ||
        (options.external_stream_count && !options.external_streams))
      return invalid("invalid carrier sink preparation");

    try {
      auto state = std::make_shared<CarrierState>();
      state->options = options;
      state->producer = producer;
      state->streams.push_back(producer);
      for (std::size_t i = 0; i < options.external_stream_count; ++i) {
        const Stream& stream = options.external_streams[i];
        if (!stream.valid() || stream.device_id() != options.device)
          return invalid("invalid carrier consumer stream");
        for (const Stream& known : state->streams)
          if (known.handle() == stream.handle()) return invalid("duplicate carrier stream");
        state->streams.push_back(stream);
      }

      Status status =
          MemoryPool::create({Device::cuda, options.device, options.device_budget_bytes},
                             state->pool);
      if (!is_ok(status)) return status;

      for (std::size_t i = 0; i < count; ++i) {
        const CarrierCapacity& capacity = capacities[i];
        if (capacity.header.n_tx < 0 || capacity.header.n_ch < 0 ||
            capacity.header.n_carriers < 0 ||
            capacity.header.layout > CarrierLayout::per_tx_channel ||
            capacity.header.amp_form > AmpForm::projected ||
            capacity.header.freq_dep > FreqDep::component_curves ||
            (capacity.geometry_dtype != DType::f32 && capacity.geometry_dtype != DType::f64))
          return invalid("invalid carrier capacity");

        auto reservation = std::make_unique<Reservation>();
        reservation->capacity = capacity;
        status = Event::create(options.device, reservation->readiness);
        if (!is_ok(status)) return status;
        reservation->external.resize(options.external_stream_count);
        for (std::size_t j = 0; j < reservation->external.size(); ++j) {
          reservation->external[j].stream = options.external_streams[j];
          status = Event::create(options.device, reservation->external[j].fence);
          if (!is_ok(status)) return status;
        }

        const std::array<TensorSpec, kCarrierArrayViewCount> specs = carrier_specs(capacity);
        for (std::size_t array_index = 0; array_index < kCarrierArrayViewCount; ++array_index)
          if (specs[array_index].rank) {
            status = Tensor::allocate(
                state->pool,
                specs[array_index].dtype,
                std::span<const std::int64_t>(specs[array_index].shape, specs[array_index].rank),
                producer,
                reservation->tensors[array_index]);
            if (!is_ok(status)) return status;
            status = register_tensor(reservation->tensors[array_index], state->streams);
            if (!is_ok(status)) return status;
          }
        state->reservations.push_back(std::move(reservation));
      }

      state_ = std::move(state);
      return success();
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "carrier sink setup allocation failed");
    } catch (...) {
      return failure(StatusCode::internal, "carrier sink setup failed");
    }
  }

  Status CarrierSink::reserve(const CarrierBatchHeader& header,
                              const SpectralCurveBinding& binding,
                              CarrierReservation* out,
                              const ExecCtx& context) noexcept {
    using namespace executor_detail;
    if (out) *out = {};
    if (!state_ || !out || state_->closed || context.stream != state_->producer.handle() ||
        context.device != state_->options.device)
      return invalid("invalid carrier reserve context");
    Status status = validate(binding);
    if (!is_ok(status)) return status;
    status = state_->collect();
    if (!is_ok(status)) return status;
    if (state_->next_token == std::numeric_limits<std::uint64_t>::max())
      return work_limit("carrier token space exhausted");

    // A fitting but occupied capacity is back-pressure; no fitting capacity is an error.
    Reservation* selected = nullptr;
    bool compatible = false;
    for (std::unique_ptr<Reservation>& reservation : state_->reservations)
      if (fits(header, reservation->capacity)) {
        compatible = true;
        if (reservation->phase == ReservationPhase::free) {
          selected = reservation.get();
          break;
        }
      }
    if (!selected)
      return compatible ? work_limit("carrier capacity is occupied")
                        : invalid("carrier metadata does not fit a prepared capacity");

    CarrierBatch batch{header, {}, binding.store};
    status = active_arrays(*selected, header, batch.arrays);
    if (is_ok(status)) status = validate(batch);
    if (!is_ok(status)) return status;

    status = retain(binding.owner);
    if (!is_ok(status)) return status;
    selected->spectral_owner = binding.owner;
    status = use(binding.owner, state_->producer);
    if (is_ok(status)) status = ready(binding.owner, state_->producer);
    if (!is_ok(status)) {
      first_error(state_->fault, status);
      state_->quarantine = state_;
      return status;
    }

    selected->batch = batch;
    selected->token = state_->next_token++;
    selected->phase = ReservationPhase::reserved;
    selected->recorded = false;
    selected->taken = false;
    for (ExternalUse& consumer : selected->external) {
      consumer.used = false;
      consumer.recorded = false;
    }
    state_->quarantine = state_;
    *out = {selected->token, selected->batch.arrays};
    return success();
  }

  Status CarrierSink::submit(const CarrierBatchHeader& header,
                             std::uint64_t token,
                             const ExecCtx& context) noexcept {
    using namespace executor_detail;
    if (!state_ || state_->closed || context.stream != state_->producer.handle() ||
        context.device != state_->options.device)
      return invalid("invalid carrier submit context");
    Reservation* reservation = state_->find(token);
    if (!reservation || reservation->phase != ReservationPhase::reserved ||
        std::memcmp(&header, &reservation->batch.header, sizeof(header)) != 0)
      return invalid("stale carrier token or substituted metadata");

    Status status = state_->terminal_fence(*reservation);
    if (!is_ok(status)) return status;
    reservation->phase = ReservationPhase::submitted;
    return success();
  }

  Status CarrierSink::cancel(std::uint64_t token, const ExecCtx& context) noexcept {
    using namespace executor_detail;
    if (!state_ || state_->closed || context.stream != state_->producer.handle() ||
        context.device != state_->options.device)
      return invalid("invalid carrier cancel context");
    Reservation* reservation = state_->find(token);
    if (!reservation || reservation->phase != ReservationPhase::reserved)
      return invalid("stale carrier cancellation token");

    Status status = state_->terminal_fence(*reservation);
    if (!is_ok(status)) return status;
    reservation->phase = ReservationPhase::released;
    return success();
  }

  Status CarrierSink::take(std::uint64_t token, CarrierLease& out) noexcept {
    using namespace executor_detail;
    if (!state_ || state_->closed || out.valid()) return invalid("invalid carrier take output");
    Reservation* reservation = state_->find(token);
    if (!reservation || reservation->phase != ReservationPhase::submitted || reservation->taken)
      return invalid("carrier batch is unavailable");

    reservation->taken = true;
    reservation->leases = 1;
    for (std::size_t i = 0; i < state_->reservations.size(); ++i)
      if (state_->reservations[i].get() == reservation) out.reservation_ = i;
    out.state_ = state_;
    return success();
  }

  Status CarrierSink::poll() noexcept {
    return state_ ? state_->collect() : invalid("carrier sink is not prepared");
  }

  Status CarrierSink::drain() noexcept {
    if (!state_) return invalid("carrier sink is not prepared");
    if (!is_ok(state_->fault)) {
      state_->quarantine = state_;
      return state_->shutdown(true);
    }

    Status status = state_->producer.synchronize();
    if (!is_ok(status)) {
      executor_detail::first_error(state_->fault, status);
      return status;
    }
    for (const Stream& stream : state_->streams) {
      status = stream.synchronize();
      if (!is_ok(status)) {
        executor_detail::first_error(state_->fault, status);
        return status;
      }
    }

    status = state_->collect();
    if (!is_ok(status)) return status;
    for (const std::unique_ptr<executor_detail::Reservation>& reservation : state_->reservations)
      if (reservation->phase != executor_detail::ReservationPhase::free)
        return work_limit("carrier reservation or output is retained");
    state_->quarantine.reset();
    return success();
  }

  PoolStats CarrierSink::stats() const noexcept {
    return state_ ? state_->pool.stats() : PoolStats{};
  }

  CarrierLease::~CarrierLease() { reset(); }

  CarrierLease::CarrierLease(CarrierLease&& other) noexcept
      : state_(std::move(other.state_)), reservation_(other.reservation_) {}

  CarrierLease& CarrierLease::operator=(CarrierLease&& other) noexcept {
    if (this != &other) {
      reset();
      state_ = std::move(other.state_);
      reservation_ = other.reservation_;
    }
    return *this;
  }

  bool CarrierLease::valid() const noexcept { return static_cast<bool>(state_); }

  const CarrierBatch* CarrierLease::batch() const noexcept {
    return state_ ? &state_->reservations[reservation_]->batch : nullptr;
  }

  // Order `stream` after the producer and the spectral store owner. Only a
  // consumer stream named at prepare() may wait.
  Status CarrierLease::wait_ready(const Stream& stream) const noexcept {
    using namespace executor_detail;
    if (!state_ || !stream.valid() || stream.device_id() != state_->options.device)
      return invalid("invalid carrier readiness stream");
    Reservation& reservation = *state_->reservations[reservation_];
    for (ExternalUse& consumer : reservation.external)
      if (consumer.stream.handle() == stream.handle()) {
        consumer.used = true;
        state_->quarantine = state_;
        Status status = reservation.readiness.wait(stream);
        if (is_ok(status)) status = ready(reservation.spectral_owner, stream);
        first_error(state_->fault, status);
        return status;
      }
    return invalid("carrier consumer stream was not prepared");
  }

  // Record that `stream` read the batch. An unknown stream may have used the
  // storage already, so it faults the sink and forces a drain before reuse.
  Status CarrierLease::record_use(const Stream& stream) noexcept {
    using namespace executor_detail;
    if (!state_) return invalid("invalid carrier use stream");
    if (!stream.valid() || stream.device_id() != state_->options.device) {
      Status status = invalid("invalid carrier use stream");
      if (stream.valid())
        state_->permanent_quarantine = true;
      else
        state_->device_drain_required = true;
      state_->quarantine = state_;
      first_error(state_->fault, status);
      return status;
    }

    Reservation& reservation = *state_->reservations[reservation_];
    for (ExternalUse& consumer : reservation.external)
      if (consumer.stream.handle() == stream.handle()) {
        consumer.used = true;
        state_->quarantine = state_;
        Status status = use(reservation.spectral_owner, stream);
        if (!is_ok(status)) first_error(state_->fault, status);
        return status;
      }

    Status status = invalid("carrier consumer stream was not prepared");
    state_->device_drain_required = true;
    state_->quarantine = state_;
    first_error(state_->fault, status);
    return status;
  }

  void CarrierLease::reset() noexcept {
    if (!state_) return;
    std::shared_ptr<executor_detail::CarrierState> state = std::move(state_);
    executor_detail::Reservation& reservation = *state->reservations[reservation_];
    --reservation.leases;
    reservation.phase = executor_detail::ReservationPhase::released;
    // reset() cannot report; shutdown records its failure in the state's fault.
    if (state->closed) static_cast<void>(state->shutdown(true));
  }
}  // namespace curf
