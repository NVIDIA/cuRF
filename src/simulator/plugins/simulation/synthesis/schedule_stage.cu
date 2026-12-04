// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Builds each block's PulseBlock and its CUDA caches for the signal stages.
 *
 * The schedule stage reads the timeline (only through ITimeline), the
 * platform, an optional receiver platform and an optional array. TX poses come
 * from the platform; RX poses come from the receiver platform when one is
 * bound (a bistatic timeline), else from the platform too. With receive
 * history, source transmissions and receive windows have independent row
 * counts. Host rows keep original IDs and scene positions; CUDA caches store
 * anchor-relative f64 positions and times. Array RX
 * offsets are cached per element; scalar FD instead folds its one RX offset
 * into RcvPos. Each transmission's TxPos is moved by the offset of its
 * transmit antenna (TransmitSlice::tx_config_id): an FMCW timeline switches
 * antennas ramp by ramp, every other timeline uses antenna 0. Velocities stay
 * the platform's translational velocities: no omega x offset term is added.
 */
#include <curf/simulation/sar/fd_sar_support.hpp>

#include "common/models.hpp"
#include "common/stage_planning.hpp"
#include "radio/device_math.cuh"
#include "synthesis/cache_kernels.cuh"
#include "synthesis/transmit_antennas.hpp"

namespace curf::scene::detail {
  namespace {
    // Leading axes of one PulseBlock field: none ([width]), the block's
    // transmissions T, its receive windows W, [Ch, W] array elements by
    // window, the channels Ch, one polarization row, or the array's transmit
    // antennas A.
    enum class Rows : std::uint8_t {
      none,
      transmissions,
      windows,
      channel_windows,
      channels,
      one,
      antennas
    };

    // Which blocks carry a field: every block, FD SAR only, arrays with
    // per-element receive phase centers only, or any bound array.
    enum class Group : std::uint8_t { always, sar, spatial, array, ddm };

    // One output field; width 0 means no trailing axis.
    struct ScheduleField {
      std::size_t field_offset;
      DType dtype;
      Device device;
      Rows rows;
      std::int64_t width = 0;
      Group group = Group::always;
    };

    // Every PulseBlock field the schedule publishes, in contract order, which
    // is also the runtime's output tensor order. Host rows come first, then
    // the CUDA caches, then the channel records.
    constexpr Device kHostMemory = Device::host_pinned;
    constexpr Device kCudaMemory = Device::cuda;
    constexpr Rows kPerTx = Rows::transmissions;
    constexpr Rows kPerWindow = Rows::windows;
    constexpr ScheduleField kScheduleFields[] = {
        {offsetof(PulseBlock, tx.transmission_id), DType::i64, kHostMemory, kPerTx},
        {offsetof(PulseBlock, tx.transmitter_id), DType::u32, kHostMemory, kPerTx},
        {offsetof(PulseBlock, tx.kind), DType::u8, kHostMemory, kPerTx},
        {offsetof(PulseBlock, tx.TxTime), DType::f64, kHostMemory, kPerTx},
        {offsetof(PulseBlock, tx.TxPos), DType::f64, kHostMemory, kPerTx, 3},
        {offsetof(PulseBlock, tx.TxVel), DType::f64, kHostMemory, kPerTx, 3},
        {offsetof(PulseBlock, tx.TxAtt), DType::f64, kHostMemory, kPerTx, 4},
        {offsetof(PulseBlock, tx.tx_config_id), DType::u32, kHostMemory, kPerTx},
        {offsetof(PulseBlock, tx.waveform_id), DType::u32, kHostMemory, kPerTx},
        {offsetof(PulseBlock, tx.beam_cmd_id), DType::u32, kHostMemory, kPerTx},
        {offsetof(PulseBlock, tx.tx_pattern_id), DType::u32, kHostMemory, kPerTx},
        {offsetof(PulseBlock, tx.tx_phase_ref_id), DType::u32, kHostMemory, kPerTx},
        {offsetof(PulseBlock, tx.carrier_hz), DType::f64, kHostMemory, kPerTx},
        {offsetof(PulseBlock, tx.peak_power_w), DType::f32, kHostMemory, kPerTx},
        {offsetof(PulseBlock, tx.code_phase_cycles),
         DType::f64,
         kHostMemory,
         kPerTx,
         0,
         Group::ddm},
        {offsetof(PulseBlock, windows.NominalTx), DType::i64, kHostMemory, kPerWindow},
        {offsetof(PulseBlock, windows.RcvTime), DType::f64, kHostMemory, kPerWindow},
        {offsetof(PulseBlock, windows.RcvPos), DType::f64, kHostMemory, kPerWindow, 3},
        {offsetof(PulseBlock, windows.RcvVel), DType::f64, kHostMemory, kPerWindow, 3},
        {offsetof(PulseBlock, windows.RcvAtt), DType::f64, kHostMemory, kPerWindow, 4},
        {offsetof(PulseBlock, windows.SC0), DType::f64, kHostMemory, kPerWindow},
        {offsetof(PulseBlock, windows.SCSS), DType::f64, kHostMemory, kPerWindow},
        {offsetof(PulseBlock, windows.RxBeamId), DType::u32, kHostMemory, kPerWindow},
        {offsetof(PulseBlock, windows.RxPhaseRefId), DType::u32, kHostMemory, kPerWindow},
        {offsetof(PulseBlock, sar.SRPPos), DType::f64, kHostMemory, kPerWindow, 3, Group::sar},
        {offsetof(PulseBlock, sar.aFDOP), DType::f64, kHostMemory, kPerWindow, 0, Group::sar},
        {offsetof(PulseBlock, sar.aFRR1), DType::f64, kHostMemory, kPerWindow, 0, Group::sar},
        {offsetof(PulseBlock, sar.aFRR2), DType::f64, kHostMemory, kPerWindow, 0, Group::sar},
        {offsetof(PulseBlock, sar.TOA1), DType::f64, kHostMemory, kPerWindow, 0, Group::sar},
        {offsetof(PulseBlock, sar.TOA2), DType::f64, kHostMemory, kPerWindow, 0, Group::sar},
        {offsetof(PulseBlock, sar.TDTropoSRP), DType::f64, kHostMemory, kPerWindow, 0, Group::sar},
        {offsetof(PulseBlock, device.anchor), DType::f64, kCudaMemory, Rows::none, 3},
        {offsetof(PulseBlock, device.transmission_id), DType::i64, kCudaMemory, kPerTx},
        {offsetof(PulseBlock, device.tx_time), DType::f64, kCudaMemory, kPerTx},
        {offsetof(PulseBlock, device.tx_pos), DType::f64, kCudaMemory, kPerTx, 3},
        {offsetof(PulseBlock, device.tx_vel), DType::f32, kCudaMemory, kPerTx, 3},
        {offsetof(PulseBlock, device.tx_att), DType::f32, kCudaMemory, kPerTx, 4},
        {offsetof(PulseBlock, device.carrier_hz), DType::f64, kCudaMemory, kPerTx},
        {offsetof(PulseBlock, device.waveform_id), DType::u32, kCudaMemory, kPerTx},
        {offsetof(PulseBlock, device.beam_cmd_id), DType::u32, kCudaMemory, kPerTx},
        {offsetof(PulseBlock, device.tx_pattern_id), DType::u32, kCudaMemory, kPerTx},
        {offsetof(PulseBlock, device.tx_phase_ref_id), DType::u32, kCudaMemory, kPerTx},
        {offsetof(PulseBlock, device.code_phase_cycles),
         DType::f64,
         kCudaMemory,
         kPerTx,
         0,
         Group::ddm},
        {offsetof(PulseBlock, device.peak_power_w), DType::f32, kCudaMemory, kPerTx},
        {offsetof(PulseBlock, device.nominal_tx), DType::i32, kCudaMemory, kPerWindow},
        {offsetof(PulseBlock, device.rcv_time), DType::f64, kCudaMemory, kPerWindow},
        {offsetof(PulseBlock, device.rcv_pos), DType::f64, kCudaMemory, kPerWindow, 3},
        {offsetof(PulseBlock, device.rcv_vel), DType::f32, kCudaMemory, kPerWindow, 3},
        {offsetof(PulseBlock, device.rcv_att), DType::f32, kCudaMemory, kPerWindow, 4},
        {offsetof(PulseBlock, device.rx_phase_ref_id), DType::u32, kCudaMemory, kPerWindow},
        {offsetof(PulseBlock, device.sc0), DType::f64, kCudaMemory, kPerWindow},
        {offsetof(PulseBlock, device.scss), DType::f64, kCudaMemory, kPerWindow},
        {offsetof(PulseBlock, device.srp), DType::f64, kCudaMemory, kPerWindow, 3, Group::sar},
        {offsetof(PulseBlock, device.rx_phase_center),
         DType::f32,
         kCudaMemory,
         Rows::channel_windows,
         3,
         Group::spatial},
        {offsetof(PulseBlock, channels),
         DType::u8,
         kHostMemory,
         Rows::channels,
         static_cast<std::int64_t>(sizeof(ChannelInfo))},
        {offsetof(PulseBlock, pol_channels),
         DType::u8,
         kHostMemory,
         Rows::one,
         static_cast<std::int64_t>(sizeof(PolChannelInfo))},
        {offsetof(PulseBlock, tx_antennas),
         DType::u8,
         kHostMemory,
         Rows::antennas,
         static_cast<std::int64_t>(sizeof(TxAntennaInfo)),
         Group::array}};
    constexpr std::size_t kScheduleFieldCount = std::size(kScheduleFields);

    // The tensor of one field for T transmissions, W windows, Ch channels and
    // A transmit antennas.
    TensorSpec field_tensor(const ScheduleField& field,
                            std::int64_t transmissions,
                            std::int64_t windows,
                            std::int64_t channels,
                            std::int64_t antennas) noexcept {
      TensorSpec tensor{field.dtype, field.device, 0, {}};
      switch (field.rows) {
        case Rows::none:
          break;
        case Rows::transmissions:
          tensor.shape[tensor.rank++] = transmissions;
          break;
        case Rows::windows:
          tensor.shape[tensor.rank++] = windows;
          break;
        case Rows::channel_windows:
          tensor.shape[tensor.rank++] = channels;
          tensor.shape[tensor.rank++] = windows;
          break;
        case Rows::channels:
          tensor.shape[tensor.rank++] = channels;
          break;
        case Rows::one:
          tensor.shape[tensor.rank++] = 1;
          break;
        case Rows::antennas:
          tensor.shape[tensor.rank++] = antennas;
          break;
      }
      if (field.width) tensor.shape[tensor.rank++] = field.width;
      return tensor;
    }

    constexpr PortInfo kOutputs[] = {{"pulse", kPulseBlockId, false, {}}};
    // An unbound array gives one channel at the platform center. A bound
    // receiver_platform gives the receive poses of a bistatic timeline.
    constexpr ModelSlotInfo kSlots[] = {{"timeline", "ITimeline", 1, 0, 0},
                                        {"platform", "IKinematics", 1, 0, 0},
                                        {"array", "IArrayGeometry", 1, 0, 0, true},
                                        {"receiver_platform", "IKinematics", 1, 0, 0, true}};
    constexpr StageInfo kMetadata{"curf.simulation.stage.schedule",
                                  nullptr,
                                  0,
                                  kOutputs,
                                  1,
                                  kSlots,
                                  4,
                                  kGraphCapturable,
                                  {},
                                  ReusePolicy::gpu_complete};

    // Borrows the timeline and platform models. Array offsets are copied when
    // the models are bound; pulse_ describes runtime-owned output tensors.
    // Stepped FD keeps the timeline's nominal rows so poses are queried at the
    // original times on the timeline's own clock.
    class Schedule final : public IStage,
                           public StagePlanning,
                           public IStageCapacity,
                           public ICollectionStart,
                           public IParamUpdateStage {
      ITimeline* timeline_ = nullptr;
      IKinematics* platform_ = nullptr;
      // The receive poses' source: the receiver platform, or the platform.
      IKinematics* receiver_ = nullptr;
      TimelineDescription timing_{};
      radio::TimelineRows fd_rows_{};
      // Body-frame phase-center offsets (m) from the array model.
      std::vector<std::array<double, 3>> receive_offsets_;
      // One row per transmit antenna; a transmission's tx_config_id selects
      // its row. An unbound array is one antenna at the platform center.
      std::vector<std::array<double, 3>> transmit_offsets_ = std::vector<std::array<double, 3>>(1);
      // The antenna of each window's own transmission over one repetition,
      // for the prepare log line.
      std::vector<std::uint32_t> transmit_order_{0};
      bool array_bound_ = false, spatial_array_ = false;
      RunContext run_{};
      PulseBlock pulse_{};
      std::array<FieldCapacity, kScheduleFieldCount> capacities_{};
      bool configured_ = false, prepared_ = false;

      // Bind timeline and platforms and read the optional array geometry.
      // Arrays allow 1..64 elements; the 32-element tile only bounds kernel
      // arguments. Capacity derivation and configure both bind, so the
      // derived and published shapes come from the same models. A bistatic
      // timeline needs a bound receiver platform, and a bound receiver
      // platform a bistatic timeline.
      Status bind(const ModelBindings& bindings) noexcept {
        timeline_ = dynamic_cast<ITimeline*>(bindings.at(0));
        platform_ = dynamic_cast<IKinematics*>(bindings.at(1));
        if (!timeline_ || !platform_) return invalid("schedule model bindings differ");
        Status status = radio::checked_description(*timeline_, timing_);
        if (!is_ok(status)) return status;
        receiver_ = platform_;
        if (bindings.at(3)) {
          receiver_ = dynamic_cast<IKinematics*>(bindings.at(3));
          if (!receiver_) return invalid("schedule receiver_platform is not an IKinematics");
          if (timing_.geometry != LinkGeometry::bistatic)
            return invalid(
                "schedule binds a receiver_platform, so its timeline needs geometry: bistatic");
        } else if (timing_.geometry == LinkGeometry::bistatic) {
          return invalid("a bistatic timeline needs the schedule's receiver_platform bound");
        }
        const bool stepped_fd = timing_.domain == Domain::fd_stepped;
        if (stepped_fd) {
          status = radio::timeline_rows(*timeline_, fd_rows_);
          if (!is_ok(status)) return status;
        }

        array_bound_ = bindings.at(2) != nullptr;
        spatial_array_ = false;
        transmit_offsets_.assign(1, {});
        transmit_order_.assign(1, 0);
        if (array_bound_) {
          const IArrayGeometry* array = dynamic_cast<const IArrayGeometry*>(bindings.at(2));
          if (!array) return invalid("schedule array binding is not an IArrayGeometry");
          status = radio::array_geometry(*array, 64, receive_offsets_, transmit_offsets_);
          if (!is_ok(status)) return status;
          spatial_array_ = !stepped_fd;
          if (!spatial_array_ && receive_offsets_.size() != 1)
            return unsupported("FD SAR supports one shared receive phase centre");
        }
        if (timing_.domain == Domain::dechirped)
          return transmit_antenna_order(*timeline_,
                                        timing_,
                                        transmit_offsets_.size(),
                                        array_bound_,
                                        transmit_order_);
        if (transmit_offsets_.size() > 1)
          return unsupported(
              "an array with several transmit antennas needs a dechirped (FMCW) timeline, "
              "whose fmcw.tx_sequence switches them ramp by ramp");
        return success();
      }

      // Array elements are separate channels; an unbound array is one channel.
      std::int64_t channel_count() const noexcept {
        return array_bound_ ? static_cast<std::int64_t>(receive_offsets_.size()) : 1;
      }

      // Transmit antennas of the array; an unbound array is one antenna.
      std::int64_t antenna_count() const noexcept {
        return static_cast<std::int64_t>(transmit_offsets_.size());
      }

      // Whether this stage's blocks carry `field`.
      bool publishes(const ScheduleField& field) const noexcept {
        switch (field.group) {
          case Group::sar:
            return timing_.domain == Domain::fd_stepped;
          case Group::spatial:
            return spatial_array_;
          case Group::ddm:
            return timing_.ddm_transmitters != 0;
          case Group::array:
            return array_bound_;
          default:
            return true;
        }
      }

     public:
      StageInfo info() const noexcept override { return kMetadata; }

      // Size every published field for the largest block: maximum_windows
      // windows, the most sources such a block can hear, and every array
      // element.
      Status output_capacities(const CapacityQuery& query,
                               PortCapacity* outputs,
                               std::size_t output_count) noexcept override {
        if (output_count != 1) return invalid("schedule has one output port");
        Status status = bind(query.models);
        if (!is_ok(status)) return status;
        std::int32_t transmissions = 0;
        status = radio::maximum_history(*timeline_,
                                        query.maximum_windows,
                                        static_cast<std::int32_t>(kMaximumHistory),
                                        transmissions);
        if (!is_ok(status)) return status;

        std::size_t count = 0;
        for (const ScheduleField& field : kScheduleFields)
          if (publishes(field))
            capacities_[count++] = {field.field_offset,
                                    field_tensor(field,
                                                 transmissions,
                                                 query.maximum_windows,
                                                 channel_count(),
                                                 antenna_count())};
        outputs[0] = port_capacity(capacities_.data(), count);
        return success();
      }

      // Bind the models and plan the per-TX and per-window output sizes.
      Status configure(const Params&, const ModelBindings& bindings) noexcept override {
        if (configured_) return invalid("schedule is already configured");
        const Status status = bind(bindings);
        if (!is_ok(status)) return status;

        // Output tensor indices count only the published fields.
        std::size_t index = 0;
        for (const ScheduleField& field : kScheduleFields) {
          if (!publishes(field)) continue;
          if (field.rows == Rows::transmissions) plan_axis(0, index, 0, 0, 1);
          if (field.rows == Rows::windows) plan_axis(0, index, 0, 1);
          if (field.rows == Rows::channel_windows) plan_axis(0, index, 1, 1);
          ++index;
        }
        configured_ = true;
        return success();
      }

      // A re-arm keeps the bindings and replaces the cached description; the
      // windows and poses are queried from the restarted timeline per block.
      Status check_collection_start(const CollectionStart&) const noexcept override {
        return success();
      }
      Status apply_collection_start(const CollectionStart& start) noexcept override {
        timing_ = start.timeline;
        return success();
      }

      Status prepare(const RunContext& run) noexcept override {
        if (prepared_ || !timeline_ || !platform_ || !receiver_)
          return invalid("schedule setup differs");
        const Status status = check_run_context(run);
        if (is_ok(status)) {
          run_ = run;
          prepared_ = true;
          if (array_bound_)
            log_array(receive_offsets_.size(), transmit_offsets_.size(), transmit_order_);
        }
        return status;
      }

      // Fill the PulseBlock's host rows for one block, validate them, then
      // queue the cache kernels on ctx.stream. After a launch error the
      // runtime must complete queued work before reusing the outputs.
      Status execute(BlockContext& ctx, const Inputs&, Outputs& outputs) noexcept override {
        if (!prepared_ || !ctx.header) return invalid("schedule is not prepared");
        const BlockHeader& header = *ctx.header;
        const std::int32_t window_count = header.window_count;
        const std::int32_t tx_count = header.tx_count;
        const std::int64_t channels = channel_count();
        const bool sar = timing_.domain == Domain::fd_stepped;
        if (header.run_id != run_.run_id || header.scenario_id != run_.scene->scenario_id ||
            header.scene_version != run_.scene->version ||
            header.receiver_id != timing_.receiver_id || tx_count <= 0 ||
            tx_count > static_cast<std::int32_t>(kMaximumHistory) || window_count <= 0 ||
            window_count > static_cast<std::int32_t>(kMaximumWindows) ||
            header.window_begin < timing_.first_window ||
            (timing_.bounded &&
             header.window_begin - timing_.first_window > timing_.planned_windows - window_count) ||
            header.presence != (sar ? kHasSarGroup : 0))
          return invalid("schedule block differs from the immutable timeline/context");
        Status status = gpu_context(ctx.exec);
        if (!is_ok(status)) return status;

        // Acquire every published field, in output tensor order.
        pulse_ = {};
        pulse_.header = header;
        pulse_.tx.count = tx_count;
        std::size_t index = 0;
        for (const ScheduleField& field : kScheduleFields) {
          if (!publishes(field)) continue;
          status = output(ctx,
                          0,
                          index++,
                          field_tensor(field, tx_count, window_count, channels, antenna_count()),
                          record_field(pulse_, field.field_offset));
          if (!is_ok(status)) return status;
        }
        TensorView extra;
        if (is_ok(ctx.output_tensor(0, index, extra)))
          return invalid("schedule output profile has extra fields");

        // Fill host timing rows: the windows, then every source transmission
        // the windows hear (earlier echoes included), then query poses.
        status = timeline_->windows(header.window_begin,
                                    window_count,
                                    header.epoch,
                                    pulse_.windows,
                                    pulse_.sar);
        if (!is_ok(status)) return status;
        status =
            timeline_->transmit_history(header.window_begin, window_count, header.epoch, pulse_.tx);
        if (!is_ok(status)) return status;
        if (pulse_.tx.count != tx_count)
          return invalid("schedule tx_count differs from the windows' transmit history");

        Epoch pose_epoch = header.epoch;
        TensorView tx_times = pulse_.tx.TxTime, rx_times = pulse_.windows.RcvTime;
        if (sar) {
          // The published block times are rebased. Stepped-FD poses are
          // queried at the original times on the timeline's clock.
          const std::size_t window_offset =
              static_cast<std::size_t>(header.window_begin - timing_.first_window);
          pose_epoch = timing_.collection_epoch;
          tx_times = rx_times = {fd_rows_.pulse_times_s.data() + window_offset,
                                 DType::f64,
                                 Device::host,
                                 1,
                                 0,
                                 -1,
                                 {window_count}};
        }
        // TX poses at each source time from the platform, RX poses at each
        // receive time from the receiver platform (the platform when
        // monostatic). An earlier echo keeps its source pose even in a later
        // receive window.
        status = platform_->pose(pose_epoch,
                                 tx_times,
                                 pulse_.tx.TxPos,
                                 pulse_.tx.TxVel,
                                 pulse_.tx.TxAtt,
                                 TensorView{});
        if (!is_ok(status)) return status;
        status = receiver_->pose(pose_epoch,
                                 rx_times,
                                 pulse_.windows.RcvPos,
                                 pulse_.windows.RcvVel,
                                 pulse_.windows.RcvAtt,
                                 TensorView{});
        if (!is_ok(status)) return status;

        // Host NominalTx holds the physical ID; the device cache holds the
        // row index within this block's source slice.
        std::array<std::int32_t, kMaximumWindows> nominal{};
        for (int i = 0; i < window_count; ++i) {
          nominal[i] = nominal_row(pulse_, i);
          if (nominal[i] < 0) return invalid("schedule window's nominal transmission is absent");
        }

        // Every transmission names one of the array's transmit antennas. The
        // sequence was checked when the models were bound; this guards the
        // rows this block actually received.
        for (int i = 0; i < tx_count; ++i)
          if (static_cast<const std::uint32_t*>(pulse_.tx.tx_config_id.data)[i] >=
              transmit_offsets_.size())
            return invalid(
                "a transmission's tx_config_id is not a transmit antenna of the "
                "schedule's array");

        if (array_bound_) {
          // Add the rotated body offsets to the positions only; the platform
          // supplies no angular velocity for an omega x offset velocity term.
          // Each transmission's antenna offset (its tx_config_id row) rotates
          // with its TxAtt, the RX offsets with RcvAtt (the receiver
          // platform's attitude when bistatic). Time-domain RX poses stay at
          // the receiver center because their element offsets are cached
          // separately.
          for (int i = 0; i < tx_count; ++i) {
            const std::array<double, 3>& body = transmit_offsets_[static_cast<const std::uint32_t*>(
                pulse_.tx.tx_config_id.data)[i]];
            if (body == std::array<double, 3>{}) continue;
            const std::array<double, 3> rotated =
                radio::rotate_array_offset(static_cast<const double*>(pulse_.tx.TxAtt.data) + 4 * i,
                                           body.data());
            double* position = static_cast<double*>(pulse_.tx.TxPos.data) + 3 * i;
            for (int j = 0; j < 3; ++j) position[j] += rotated[j];
          }
          if (sar)
            for (int i = 0; i < window_count; ++i) {
              // Scalar FD has a single phase center; folding it into RcvPos
              // avoids a second spatial cache and a double displacement.
              const std::array<double, 3> rotated = radio::rotate_array_offset(
                  static_cast<const double*>(pulse_.windows.RcvAtt.data) + 4 * i,
                  receive_offsets_[0].data());
              double* position = static_cast<double*>(pulse_.windows.RcvPos.data) + 3 * i;
              for (int j = 0; j < 3; ++j) position[j] += rotated[j];
            }
        }

        // Array elements are separate channels sharing one polarization
        // record. Antenna and propagation gains are applied later.
        ChannelInfo channel{};
        channel.gain = {1, 0};
        PolChannelInfo polarization{};
        for (std::size_t component = 0; component < 2; ++component)
          polarization.nominal_jones[component] = timing_.nominal_rx_jones[component];
        for (int element = 0; element < channels; ++element) {
          if (spatial_array_)
            std::copy_n(receive_offsets_[element].data(), 3, channel.phase_center_body);
          std::memcpy(static_cast<std::byte*>(pulse_.channels.data) + element * sizeof(channel),
                      &channel,
                      sizeof(channel));
        }
        std::memcpy(pulse_.pol_channels.data, &polarization, sizeof(polarization));
        // The transmit antenna table that tx_config_id indexes, with an array.
        if (array_bound_)
          for (std::size_t antenna = 0; antenna < transmit_offsets_.size(); ++antenna) {
            TxAntennaInfo info{};
            std::copy_n(transmit_offsets_[antenna].data(), 3, info.phase_center_body);
            std::memcpy(static_cast<std::byte*>(pulse_.tx_antennas.data) + antenna * sizeof(info),
                        &info,
                        sizeof(info));
          }
        status = validate(pulse_);
        if (!is_ok(status)) return status;

        // Validate every tile and rotated offset before the first cache launch,
        // so a bad element never leaves earlier launches queued behind a host
        // error.
        if (spatial_array_)
          for (int i = 0; i < window_count; ++i)
            for (int first = 0; first < channels; first += kArrayTileElements) {
              const std::int64_t count =
                  std::min<std::int64_t>(kArrayTileElements, channels - first);
              if (count < 1 || count > kArrayTileElements || first > channels - count)
                return invalid("array cache tile bounds differ");
              for (int local = 0; local < count; ++local) {
                const std::array<double, 3> rotated = radio::rotate_array_offset(
                    static_cast<const double*>(pulse_.windows.RcvAtt.data) + 4 * i,
                    receive_offsets_[first + local].data());
                for (double value : rotated)
                  if (!std::isfinite(value) || std::abs(value) > std::numeric_limits<float>::max())
                    return invalid("array phase-center offset is not representable");
              }
            }
        if (sar) {
          // Same rule for the FD/SAR geometry: check every host row first.
          for (int i = 0; i < window_count; ++i) {
            fd_sar::Row geometry{};
            const std::pair<const TensorView*, fd_sar::Vector*> vectors[]{
                {&pulse_.tx.TxPos, &geometry.tx},
                {&pulse_.windows.RcvPos, &geometry.rx},
                {&pulse_.sar.SRPPos, &geometry.srp},
                {&pulse_.tx.TxVel, &geometry.tx_velocity},
                {&pulse_.windows.RcvVel, &geometry.rx_velocity}};
            for (const auto& [source, destination] : vectors)
              std::copy_n(static_cast<const double*>(source->data) + 3 * i,
                          3,
                          destination->begin());
            const auto scalar = [i](const TensorView& value) noexcept {
              return static_cast<const double*>(value.data)[i];
            };
            status = fd_sar::validate_row(geometry,
                                          scalar(pulse_.sar.aFDOP),
                                          scalar(pulse_.sar.TOA1),
                                          scalar(pulse_.sar.TOA2),
                                          scalar(pulse_.sar.aFRR1),
                                          scalar(pulse_.sar.aFRR2),
                                          scalar(pulse_.sar.TDTropoSRP));
            if (!is_ok(status)) return status;
          }
        }

        // Launch one cache_rows per tile of 64 rows; the tile is passed by value.
        const int row_count = std::max(tx_count, window_count);
        RowTile tile{};
        for (int i = 0; i < row_count; ++i) {
          if (i % kRowTileSize == 0) {
            tile = {};
            tile.first = i;
          }
          Row& row = tile.rows[tile.count++];
          std::copy_n(run_.scene->frame.reference_anchor, 3, row.anchor);
          if (i < tx_count) {
            std::copy_n(static_cast<const double*>(pulse_.tx.TxPos.data) + 3 * i, 3, row.tx_pos);
            std::copy_n(static_cast<const double*>(pulse_.tx.TxVel.data) + 3 * i, 3, row.tx_vel);
            std::copy_n(static_cast<const double*>(pulse_.tx.TxAtt.data) + 4 * i, 4, row.tx_att);
            row.tx_time = static_cast<const double*>(pulse_.tx.TxTime.data)[i];
            row.id = static_cast<const std::int64_t*>(pulse_.tx.transmission_id.data)[i];
            // Each source keeps its own carrier (a dechirped ramp's mid-ADC RF
            // frequency), power, clock and waveform ID.
            row.carrier_hz = static_cast<const double*>(pulse_.tx.carrier_hz.data)[i];
            row.power = static_cast<const float*>(pulse_.tx.peak_power_w.data)[i];
            if (pulse_.tx.code_phase_cycles.rank)
              row.code_phase_cycles =
                  static_cast<const double*>(pulse_.tx.code_phase_cycles.data)[i];
            row.tx_phase = static_cast<const std::uint32_t*>(pulse_.tx.tx_phase_ref_id.data)[i];
            row.waveform = static_cast<const std::uint32_t*>(pulse_.tx.waveform_id.data)[i];
            row.beam = static_cast<const std::uint32_t*>(pulse_.tx.beam_cmd_id.data)[i];
            row.pattern = static_cast<const std::uint32_t*>(pulse_.tx.tx_pattern_id.data)[i];
          }
          if (i < window_count) {
            std::copy_n(static_cast<const double*>(pulse_.windows.RcvPos.data) + 3 * i,
                        3,
                        row.rx_pos);
            std::copy_n(static_cast<const double*>(pulse_.windows.RcvVel.data) + 3 * i,
                        3,
                        row.rx_vel);
            std::copy_n(static_cast<const double*>(pulse_.windows.RcvAtt.data) + 4 * i,
                        4,
                        row.rx_att);
            row.rx_time = static_cast<const double*>(pulse_.windows.RcvTime.data)[i];
            row.nominal = nominal[i];
            row.rx_phase = static_cast<const std::uint32_t*>(pulse_.windows.RxPhaseRefId.data)[i];
            row.axis0 = static_cast<const double*>(pulse_.windows.SC0.data)[i];
            row.axis_step = static_cast<const double*>(pulse_.windows.SCSS.data)[i];
          }
          if (sar)
            std::copy_n(static_cast<const double*>(pulse_.sar.SRPPos.data) + 3 * i, 3, row.srp);
          if (tile.count == kRowTileSize || i + 1 == row_count) {
            cache_rows<<<1, kRowTileSize, 0, ctx.stream()>>>(pulse_.device,
                                                             tile,
                                                             sar,
                                                             tx_count,
                                                             window_count);
            status = launch_status();
            if (!is_ok(status)) return status;
          }
        }

        // Launch the array offset tiles; the last tile may be shorter than 32.
        if (spatial_array_)
          for (int i = 0; i < window_count; ++i)
            for (int first = 0; first < channels; first += kArrayTileElements) {
              ArrayOffsets offsets{};
              offsets.first_element = first;
              offsets.count =
                  static_cast<int>(std::min<std::int64_t>(kArrayTileElements, channels - first));
              for (int local = 0; local < offsets.count; ++local) {
                const std::array<double, 3> rotated = radio::rotate_array_offset(
                    static_cast<const double*>(pulse_.windows.RcvAtt.data) + 4 * i,
                    receive_offsets_[first + local].data());
                std::copy_n(rotated.data(), 3, offsets.values[local]);
              }
              cache_array<<<1, kArrayTileElements, 0, ctx.stream()>>>(pulse_.device, offsets, i);
              status = launch_status();
              if (!is_ok(status)) return status;
            }

        return publish(outputs, 0, kPulseBlockId, &pulse_, sizeof(pulse_));
      }

      // Output completion is tracked by the runtime leases.
      Status finish(const RunContext&) noexcept override { return success(); }
    };
  }  // namespace

  // Load both kernels with warm-up arguments that return before any pointer
  // access; the caller completes the setup stream.
  Status warm_schedule_kernel(cudaStream_t stream) noexcept {
    cache_rows<<<1, 1, 0, stream>>>(PulseBlockDevice{}, RowTile{}, false, 0, 0);
    const Status status = launch_status();
    if (!is_ok(status)) return status;
    cache_array<<<1, 1, 0, stream>>>(PulseBlockDevice{}, ArrayOffsets{}, -1);
    return launch_status();
  }

  Status register_schedule_stage(Registry& registry) noexcept {
    return registry.add_stage(
        {kMetadata,
         &empty_schema(),
         {nullptr,
          [](void*, const Params&, IStage*& out) noexcept { return create_stage<Schedule>(out); },
          delete_stage},
         {},
         true,
         // prepare refuses a run context without a scene and phases.
         true});
  }
}  // namespace curf::scene::detail
