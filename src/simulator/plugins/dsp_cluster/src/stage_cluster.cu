// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief GPU DBSCAN adapter for detections of a DetectionMapBlock.
 *
 * The stage compacts the device maps, clusters the detected cells, and publishes a
 * DetectionClustersBlock: bin indices, labels, weights, noise, phase, core
 * rows and physical range, Doppler and radial-velocity coordinates on the
 * MapAxes its input port carries (range sum and range-rate sum when those
 * axes are bistatic; the published axes record which).
 */
#include <curf/signal/grouping.h>
#include <curf/signal/sparse.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <curf/contracts/validation.hpp>
#include <curf/simulator/config/params.hpp>
#include <curf/simulator/runtime/capacity.hpp>
#include <curf/simulator/runtime/executor.hpp>
#include <curf/simulator/runtime/factory.hpp>
#include <curf/simulator/runtime/planning.hpp>
#include <curf_internal/dl_cuda_tensor.hpp>
#include <curf_internal/native_stream.hpp>
#include <curf_internal/native_tensor.hpp>
#include <curf_internal/processing_status.hpp>
#include <limits>
#include <new>

namespace curf::dsp {
  namespace {
    constexpr ParamSchema kCountSchema{.type = ParamType::integer,
                                       .has_minimum = true,
                                       .has_maximum = true,
                                       .minimum = integer_value(1),
                                       .maximum = integer_value(INT32_MAX)};
    constexpr ParamSchema kCapacitySchema = [] {
      ParamSchema schema = kCountSchema;
      schema.maximum = integer_value(CURF_DBSCAN_MAX_ROWS);
      return schema;
    }();
    constexpr ParamSchema kOneSchema{.type = ParamType::integer,
                                     .has_minimum = true,
                                     .has_maximum = true,
                                     .minimum = integer_value(1),
                                     .maximum = integer_value(1)};
    constexpr ParamSchema kRealSchema{.type = ParamType::real};
    constexpr ParamSchema kExtentsSchema{.type = ParamType::list,
                                         .element = &kRealSchema,
                                         .min_items = 3,
                                         .has_max_items = true,
                                         .max_items = 3};
    constexpr Params kMetricNames[]{string_value("euclidean"), string_value("manhattan")};
    constexpr ParamSchema kMetricSchema{.type = ParamType::string,
                                        .enum_values = kMetricNames,
                                        .enum_count = 2};
    constexpr ParamField kFields[]{
        {.name = param_string("max_detections"), .schema = &kCapacitySchema, .required = true},
        {.name = param_string("cluster_extents"), .schema = &kExtentsSchema, .required = true},
        {.name = param_string("min_samples"), .schema = &kCountSchema},
        {.name = param_string("metric"), .schema = &kMetricSchema},
        {.name = param_string("n_jobs"), .schema = &kOneSchema}};
    constexpr ParamSchema kSchema{.type = ParamType::object,
                                  .fields = kFields,
                                  .field_count = std::size(kFields)};
    // The input is optional: a block whose producer published no map (every block of a
    // multi-block CPI but the last) gets no work and no output.
    constexpr PortInfo kInputPorts[]{{"frame", kDetectionMapBlockId, true, {}}};
    constexpr PortInfo kOutputPorts[]{{"clusters", kDetectionClustersBlockId, false, {}}};
    constexpr StageInfo kStageInfo{"curf.dsp_cluster.detection_cluster",
                                   kInputPorts,
                                   1,
                                   kOutputPorts,
                                   1,
                                   nullptr,
                                   0,
                                   0,
                                   {},
                                   ReusePolicy::block_retired};

    __global__ void make_mask(const float* detections, std::uint8_t* mask, std::int64_t cells) {
      for (std::int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < cells;
           i += gridDim.x * blockDim.x)
        mask[i] = detections[i] > 0;
    }

    __global__ void gather_rows(const std::int64_t* samples,
                                const std::int64_t* count,
                                std::int64_t capacity,
                                std::int64_t doppler,
                                std::int64_t ranges,
                                double e0,
                                double e1,
                                double e2,
                                const c64* map,
                                const float* power,
                                const float* noise,
                                double* points,
                                float* weights,
                                float* noise_rows,
                                float* phase) {
      const std::int64_t rows = *count;
      if (rows < 0 || rows > capacity) return;
      for (std::int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < rows;
           i += gridDim.x * blockDim.x) {
        const auto* row = samples + i * 3;
        points[i * 3] = e0 > 0 ? static_cast<double>(row[0]) / e0 : 0;
        points[i * 3 + 1] = e1 > 0 ? static_cast<double>(row[1]) / e1 : 0;
        points[i * 3 + 2] = e2 > 0 ? static_cast<double>(row[2]) / e2 : 0;
        const std::int64_t cell = (row[0] * doppler + row[1]) * ranges + row[2];
        const c64 value = map[cell];
        weights[i] = power[cell] / noise[cell];
        noise_rows[i] = noise[cell];
        phase[i] = atan2f(value.imag(), value.real());
      }
    }

    unsigned blocks(std::int64_t elements) {
      return static_cast<unsigned>(std::min<std::int64_t>((elements + 255) / 256, 65535));
    }

    // Check a runtime host output of at least rows rows (and exactly columns
    // columns when nonzero), then shrink its view to rows.
    Status expose(TensorView& view, DType dtype, std::int64_t rows, std::int64_t columns = 0) {
      if ((view.device != Device::host && view.device != Device::host_pinned) ||
          view.device_id != -1 || view.dtype != dtype || view.rank != (columns ? 2 : 1) ||
          view.shape[0] < rows || (columns && view.shape[1] != columns))
        return invalid("cluster output capacity differs");
      const Status status = validate_dense_view(view);
      if (!is_ok(status)) return status;
      view.shape[0] = rows;
      return success();
    }

    // The seven outputs must be aligned, must not overlap each other, the
    // input maps or any private storage lease.
    Status disjoint_outputs(std::span<const TensorView> outputs,
                            std::initializer_list<const TensorView*> inputs,
                            std::initializer_list<const Tensor*> storage) {
      using Region = internal::ByteSpan;
      auto region = [](const void* data, std::size_t bytes, Region& out) {
        const auto begin = reinterpret_cast<std::uintptr_t>(data);
        if ((bytes && !data) || bytes > std::numeric_limits<std::uintptr_t>::max() - begin)
          return false;
        out = {begin, bytes};
        return true;
      };
      std::array<Region, 7> targets{};
      if (outputs.size() != targets.size()) return invalid("cluster output count differs");
      for (std::size_t i = 0; i < outputs.size(); ++i) {
        const TensorView& view = outputs[i];
        TensorLayout layout;
        Status status = dense_layout(view.dtype, {view.shape, view.rank}, layout);
        if (!is_ok(status)) return status;
        if (reinterpret_cast<std::uintptr_t>(view.data) % dtype_size(view.dtype) ||
            !region(view.data, layout.bytes, targets[i]))
          return invalid("cluster output span or alignment differs");
        for (std::size_t j = 0; j < i; ++j)
          if (internal::overlap(targets[i], targets[j])) return invalid("cluster outputs overlap");
        for (const TensorView* input : inputs) {
          status = dense_layout(input->dtype, {input->shape, input->rank}, layout);
          if (!is_ok(status)) return status;
          Region source{};
          if (!region(input->data, layout.bytes, source) || internal::overlap(targets[i], source))
            return invalid("cluster output overlaps an input");
        }
        for (const Tensor* tensor : storage) {
          const AllocationLease lease = tensor->lease();
          Region source{};
          if (!region(lease.data(), lease.requested_bytes(), source) ||
              internal::overlap(targets[i], source))
            return invalid("cluster output overlaps private storage");
        }
      }
      return success();
    }

    class Stage final : public IStage,
                        public IStagePlanning,
                        public IStageCapacity,
                        public CollectionIndependent {
      bool attempted_ = false, configured_ = false, prepared_ = false, finished_ = false;
      bool shape_selected_ = false;
      Status fault_ = success();
      std::array<std::int64_t, 3> shape_{};
      std::array<double, 3> extents_{};
      std::int64_t max_detections_ = 0;
      // The input map's axes, read from its port capacity at composition.
      MapAxes axes_{};
      std::int64_t min_samples_ = 1;
      std::uint32_t metric_ = CURF_DBSCAN_EUCLIDEAN;
      bool input_known_ = false;
      std::array<std::int64_t, 3> input_shape_{};
      std::array<FieldCapacity, 7> output_fields_{};
      Stream stream_;
      enum Role {
        mask,
        samples,
        points,
        labels,
        weights,
        noise,
        phase,
        core,
        count,
        clusters,
        overflow,
        compact_flags,
        cluster_flags,
        workspace,
        host_core,
        host_count,
        host_clusters,
        host_overflow,
        host_compact_flags,
        host_cluster_flags,
        role_count
      };
      std::array<Tensor, role_count> storage_{};
      std::array<AllocationScale, role_count> plan_allocations_{};
      std::array<TensorLayout, role_count> layouts_{};
      static constexpr DType types_[role_count]{
          DType::u8, DType::i64, DType::f64, DType::i64, DType::f32, DType::f32, DType::f32,
          DType::u8, DType::i64, DType::i64, DType::u8,  DType::u32, DType::u32, DType::u8,
          DType::u8, DType::i64, DType::i64, DType::u8,  DType::u32, DType::u32};

      Status size_workspace(const Stream& stream) noexcept {
        std::uint64_t scan = 0, clustering = 0;
        Status status =
            internal::processing_status(curf_compact_detections_scan_workspace_size(
                                            static_cast<std::int64_t>(layouts_[mask].elements),
                                            &scan,
                                            stream.handle(),
                                            nullptr),
                                        "clustering scan workspace query failed");
        if (is_ok(status))
          status = internal::processing_status(curf_dbscan_workspace_size(1,
                                                                          max_detections_,
                                                                          0,
                                                                          &clustering,
                                                                          stream.handle(),
                                                                          nullptr),
                                               "DBSCAN workspace query failed");
        if (!is_ok(status)) return status;
        // The calls are serialized on one stream, so their scratch can alias.
        const std::uint64_t bytes = std::max(scan, clustering);
        if (bytes > INT64_MAX)
          return failure(StatusCode::not_supported, "clustering workspace exceeds tensor limits");
        const std::int64_t shape[]{static_cast<std::int64_t>(bytes)};
        status = dense_layout(DType::u8, shape, layouts_[workspace]);
        if (is_ok(status))
          plan_allocations_[workspace] = {Device::cuda, layouts_[workspace].bytes, 0, 0};
        return status;
      }

      // Keep the first fault and return it.
      Status fail(Status status) {
        if (is_ok(fault_) && !is_ok(status)) fault_ = status;
        return fault_;
      }

      // Read the params for a [batch, Doppler, range] source map with axes_
      // and check them against it. output_capacities and configure share it.
      Status describe(const Params& params, const std::array<std::int64_t, 3>& shape) {
        config::Error error{};
        Status status = config::validate_params(kSchema, params, error);
        if (!is_ok(status)) return status;

        shape_ = shape;
        status = guarded_setup([&] {
          const ParamList extents = list(get(params, "cluster_extents"), 3, 3);
          for (std::size_t i = 0; i < 3; ++i) {
            extents_[i] = number(extents.data[i]);
            if (extents_[i] == 0 || std::isnan(extents_[i]))
              return invalid("cluster extents must be nonzero");
          }
          max_detections_ = integer(get(params, "max_detections"));
          TensorLayout layout;
          const Status layout_status = dense_layout(DType::c64, shape_, layout);
          if (!is_ok(layout_status)) return layout_status;
          if (std::uint64_t(max_detections_) > layout.elements)
            return invalid("max_detections exceeds source elements");
          min_samples_ = integer(params, "min_samples", 1);
          metric_ = CURF_DBSCAN_EUCLIDEAN;
          if (const Params* value = find(params, "metric"))
            if (equal(text(*value), "manhattan")) metric_ = CURF_DBSCAN_MANHATTAN;
          return success();
        });
        if (!is_ok(status)) return status;

        if (axes_.doppler_zero_bin >= shape_[1]) return invalid("cluster Doppler zero bin differs");
        if (!std::isfinite(axes_.range_origin_m)) return invalid("cluster range origin is invalid");
        for (double step : {axes_.range_bin_spacing_m, axes_.doppler_bin_spacing_hz})
          if (!std::isfinite(step) || step <= 0 ||
              !std::isfinite(step * double(std::max(shape_[1], shape_[2]))))
            return invalid("cluster physical spacing is invalid or overflows");
        if (!std::isfinite(axes_.velocity_bin_spacing_mps) || axes_.velocity_bin_spacing_mps == 0 ||
            !std::isfinite(axes_.velocity_bin_spacing_mps * double(shape_[1])))
          return invalid("cluster radial velocity spacing is invalid or overflows");
        return success();
      }

     public:
      [[nodiscard]] StageInfo info() const noexcept override { return kStageInfo; }

      // Each host output holds up to max_detections rows: samples and
      // physical_coordinates [M, 3], the other five [M].
      Status output_capacities(const CapacityQuery& query,
                               PortCapacity* outputs,
                               std::size_t output_count) noexcept override {
        const PortCapacity* input = query.input(0);
        // Composition accepts an unconnected optional input; refuse it here.
        if (!input) return invalid("clustering input frame is not connected");
        const TensorSpec* rdmap = input->field(offsetof(DetectionMapBlock, rdmap));
        if (output_count != 1 || !query.params || !rdmap || rdmap->rank != 3 ||
            rdmap->dtype != DType::c64)
          return invalid("clustering needs a rank-3 c64 input rdmap capacity");
        if (!input->axes)
          return invalid(
              "clustering input has no range axis: the stage that forms the range bins (PD "
              "pulse compression, or the FMCW range FFT with its timeline and waveform bound) "
              "publishes it");
        if (!input->axes->has_doppler())
          return invalid(
              "clustering input has no Doppler axis: the Doppler stage publishes it (PD "
              "range-Doppler, or the FMCW Doppler FFT with its timeline and waveform bound and "
              "uniformly spaced selected chirps)");
        axes_ = *input->axes;

        const std::array<std::int64_t, 3> shape{rdmap->shape[0], rdmap->shape[1], rdmap->shape[2]};
        const Status status = describe(*query.params, shape);
        if (!is_ok(status)) return status;
        input_shape_ = shape;
        input_known_ = true;

        // samples, labels, weights, noise_estimate, phase, core_indices, physical_coordinates
        constexpr std::size_t offsets[]{offsetof(DetectionClustersBlock, samples),
                                        offsetof(DetectionClustersBlock, labels),
                                        offsetof(DetectionClustersBlock, weights),
                                        offsetof(DetectionClustersBlock, noise_estimate),
                                        offsetof(DetectionClustersBlock, phase),
                                        offsetof(DetectionClustersBlock, core_indices),
                                        offsetof(DetectionClustersBlock, physical_coordinates)};
        constexpr DType types[]{DType::i64,
                                DType::i64,
                                DType::f32,
                                DType::f32,
                                DType::f32,
                                DType::i64,
                                DType::f64};
        for (std::size_t i = 0; i < output_fields_.size(); ++i) {
          const bool rows_of_three = i == 0 || i == 6;
          output_fields_[i] = {offsets[i],
                               {types[i],
                                Device::host_pinned,
                                static_cast<std::uint8_t>(rows_of_three ? 2 : 1),
                                {max_detections_, rows_of_three ? 3 : 0}}};
        }
        outputs[0] = {true, output_fields_.data(), output_fields_.size()};
        return success();
      }

      Status configure(const Params& params, const ModelBindings& models) noexcept override {
        if (attempted_ || finished_) return invalid("clustering configuration state differs");
        attempted_ = true;
        if (models.count) return invalid("clustering does not accept model bindings");
        if (!input_known_) return invalid("clustering needs its input capacity before configure");
        Status status = describe(params, input_shape_);
        if (!is_ok(status)) return status;

        const std::int64_t matrix[]{max_detections_, 3};
        const std::int64_t vector[]{max_detections_};
        const std::int64_t scalar[]{1};
        plan_allocations_[workspace] = {Device::cuda, 0, 0, 0};
        for (std::size_t i = 0; i < storage_.size(); ++i) {
          if (i == workspace) continue;
          std::span<const std::int64_t> shape = scalar;
          if (i == mask) shape = shape_;
          if (i == samples || i == points) shape = matrix;
          if ((i >= labels && i <= core) || i == host_core) shape = vector;
          status = dense_layout(types_[i], shape, layouts_[i]);
          if (!is_ok(status)) return status;
          const Device device = i >= host_core ? Device::host_pinned : Device::cuda;
          plan_allocations_[i] = {device, layouts_[i].bytes, 0, 0};
        }
        configured_ = true;
        return success();
      }

      Status discover(const RunContext& run) noexcept override {
        if (!configured_ || prepared_ || finished_)
          return invalid("clustering discovery state differs");
        Stream stream;
        const Status status = prepare_stream(run, stream);
        return is_ok(status) ? size_workspace(stream) : status;
      }

      Status planning_info(PlanningStageInfo& out) const noexcept override {
        if (!configured_) return invalid("clustering planning requires configuration");
        out = {};
        out.private_allocations = plan_allocations_.data();
        out.private_count = plan_allocations_.size();
        return success();
      }

      // Blocks of 1..512 windows with one transmission per window. A CPI that
      // spans several blocks publishes one map, on its last block, and the
      // stage clusters that whole map.
      Status select_shape(PlanShape shape) noexcept override {
        if (!configured_ || shape_selected_ || prepared_ || finished_ || shape.windows < 1 ||
            shape.windows > kMaximumBlockWindows || shape.transmissions < shape.windows)
          return invalid("clustering planned frame differs");
        shape_selected_ = true;
        return success();
      }

      Status prepare(const RunContext& run) noexcept override {
        if (!is_ok(fault_)) return fault_;
        if (!configured_ || prepared_ || finished_)
          return invalid("clustering preparation state differs");
        Status status = prepare_stream(run, stream_);
        if (is_ok(status) && !layouts_[workspace].rank) status = size_workspace(stream_);
        for (std::size_t i = 0; is_ok(status) && i < storage_.size(); ++i) {
          const auto& layout = layouts_[i];
          status = prepare_tensor(run,
                                  types_[i],
                                  plan_allocations_[i].device,
                                  {layout.shape.data(), layout.rank},
                                  storage_[i]);
        }
        for (Role role : {samples, weights, noise, phase}) {
          if (!is_ok(status)) break;
          status = storage_[role].record_use(stream_);
          if (is_ok(status)) status = storage_[role].wait_ready(stream_);
          if (is_ok(status))
            status = cuda_status(
                cudaMemsetAsync(storage_[role].data(), 0, layouts_[role].bytes, stream_.handle()));
        }
        if (!is_ok(status)) return fail(status);
        prepared_ = true;
        return success();
      }

      Status execute(BlockContext& context,
                     const Inputs& inputs,
                     Outputs& outputs) noexcept override {
        if (!is_ok(fault_)) return fault_;
        if (!prepared_ || finished_ || !context.header || !outputs.publish_fn ||
            reinterpret_cast<std::uintptr_t>(context.header) % alignof(BlockHeader) ||
            inputs.count != 1)
          return fail(invalid("clustering execution state differs"));
        Status status = validate(*context.header, kPulseBlockId);
        if (!is_ok(status)) return fail(status);

        // No map for this block: publish nothing.
        const MessageView* message = inputs.at(0);
        if (!message) return success();

        if (!message->data || message->contract != kDetectionMapBlockId ||
            message->bytes != sizeof(DetectionMapBlock))
          return fail(invalid("clustering input contract differs"));
        DetectionMapBlock input;
        std::memcpy(&input, message->data, sizeof(input));
        status = validate(input, ContractLocation::internal_device);
        if (!is_ok(status)) return fail(status);
        if (input.header.presence != kDetectionMapsPresent ||
            !same_acquisition(input.header, *context.header) ||
            context.exec.device != stream_.device_id() || context.stream() != stream_.handle())
          return fail(invalid("clustering input identity, presence or stream differs"));
        status = internal::require_current_device(stream_.device_id());
        if (!is_ok(status)) return fail(status);
        const TensorView* maps[]{&input.rdmap,
                                 &input.power,
                                 &input.noise_estimate,
                                 &input.rdmap_detects};
        for (std::size_t i = 0; i < std::size(maps); ++i) {
          const auto& map = *maps[i];
          if (map.device != Device::cuda || map.device_id != stream_.device_id() ||
              map.dtype != (i ? DType::f32 : DType::c64) || map.rank != 3 ||
              !std::equal(shape_.begin(), shape_.end(), map.shape))
            return fail(invalid("clustering input shape, dtype or device differs"));
        }

        std::array<TensorView, 7> views{};
        constexpr DType types[]{DType::i64,
                                DType::i64,
                                DType::f32,
                                DType::f32,
                                DType::f32,
                                DType::i64,
                                DType::f64};
        for (std::size_t i = 0; i < views.size(); ++i) {
          status = context.output_tensor(0, i, views[i]);
          if (is_ok(status))
            status = expose(views[i], types[i], max_detections_, (i == 0 || i == 6) ? 3 : 0);
          if (!is_ok(status)) return fail(status);
        }
        status = disjoint_outputs(views,
                                  {maps[0], maps[1], maps[2], maps[3]},
                                  {&storage_[host_core],
                                   &storage_[host_count],
                                   &storage_[host_clusters],
                                   &storage_[host_overflow],
                                   &storage_[host_compact_flags],
                                   &storage_[host_cluster_flags]});
        if (!is_ok(status)) return fail(status);

        for (const Tensor& tensor : storage_) {
          status = tensor.record_use(stream_);
          if (is_ok(status)) status = tensor.wait_ready(stream_);
          if (!is_ok(status)) return fail(status);
        }
        constexpr DLDataType u8 = internal::dl_data_type(DType::u8);
        constexpr DLDataType u32 = internal::dl_data_type(DType::u32);
        constexpr DLDataType i64 = internal::dl_data_type(DType::i64);
        constexpr DLDataType f64 = internal::dl_data_type(DType::f64);
        const DLTensor mask_view = internal::dl_cuda_tensor(storage_[mask], u8);
        const DLTensor samples_view = internal::dl_cuda_tensor(storage_[samples], i64);
        const DLTensor count_view = internal::dl_cuda_tensor(storage_[count], i64, true);
        const DLTensor overflow_view = internal::dl_cuda_tensor(storage_[overflow], u8, true);
        const DLTensor compact_status =
            internal::dl_cuda_tensor(storage_[compact_flags], u32, true);
        const DLTensor points_view = internal::dl_cuda_tensor(storage_[points], f64);
        const DLTensor labels_view = internal::dl_cuda_tensor(storage_[labels], i64);
        const DLTensor cluster_count_view = internal::dl_cuda_tensor(storage_[clusters], i64, true);
        const DLTensor cluster_status =
            internal::dl_cuda_tensor(storage_[cluster_flags], u32, true);
        const DLTensor core_view = internal::dl_cuda_tensor(storage_[core], u8);
        const cudaStream_t stream = stream_.handle();
        const auto cells = static_cast<std::int64_t>(layouts_[mask].elements);
        const DLTensor scratch_view = internal::dl_cuda_tensor(storage_[workspace], u8);
        make_mask<<<blocks(cells), 256, 0, stream>>>(
            static_cast<const float*>(input.rdmap_detects.data),
            static_cast<std::uint8_t*>(storage_[mask].data()),
            cells);
        status = cuda_status(cudaGetLastError());
        if (is_ok(status))
          status = internal::processing_status(
              curf_compact_detections_scan_with_workspace(&mask_view,
                                                          3,
                                                          &samples_view,
                                                          &count_view,
                                                          &overflow_view,
                                                          &compact_status,
                                                          CURF_REQUIRE_COMPLETE,
                                                          &scratch_view,
                                                          stream,
                                                          nullptr),
              "clustering compaction failed");
        if (!is_ok(status)) return fail(status);
        gather_rows<<<blocks(max_detections_), 256, 0, stream>>>(
            static_cast<const std::int64_t*>(storage_[samples].data()),
            static_cast<const std::int64_t*>(storage_[count].data()),
            max_detections_,
            shape_[1],
            shape_[2],
            extents_[0],
            extents_[1],
            extents_[2],
            static_cast<const c64*>(input.rdmap.data),
            static_cast<const float*>(input.power.data),
            static_cast<const float*>(input.noise_estimate.data),
            static_cast<double*>(storage_[points].data()),
            static_cast<float*>(storage_[weights].data()),
            static_cast<float*>(storage_[noise].data()),
            static_cast<float*>(storage_[phase].data()));
        status = cuda_status(cudaGetLastError());
        if (!is_ok(status)) return fail(status);
        const double radii[]{extents_[0] > 0 && std::isfinite(extents_[0]) ? 1.0 : 0.0,
                             extents_[1] > 0 && std::isfinite(extents_[1]) ? 1.0 : 0.0,
                             extents_[2] > 0 && std::isfinite(extents_[2]) ? 1.0 : 0.0};
        status = internal::processing_status(curf_dbscan_with_workspace(&points_view,
                                                                        &count_view,
                                                                        &compact_status,
                                                                        radii,
                                                                        3,
                                                                        min_samples_,
                                                                        CURF_DBSCAN_COMPONENT_ORDER,
                                                                        &labels_view,
                                                                        &cluster_count_view,
                                                                        &cluster_status,
                                                                        nullptr,
                                                                        nullptr,
                                                                        metric_,
                                                                        &core_view,
                                                                        &scratch_view,
                                                                        stream,
                                                                        nullptr),
                                             "clustering DBSCAN failed");
        const auto copy = [&](Role source, void* destination) {
          if (is_ok(status))
            status = cuda_status(cudaMemcpyAsync(destination,
                                                 storage_[source].data(),
                                                 layouts_[source].bytes,
                                                 cudaMemcpyDeviceToHost,
                                                 stream));
        };
        copy(samples, views[0].data);
        copy(labels, views[1].data);
        copy(weights, views[2].data);
        copy(noise, views[3].data);
        copy(phase, views[4].data);
        copy(core, storage_[host_core].data());
        copy(count, storage_[host_count].data());
        copy(clusters, storage_[host_clusters].data());
        copy(overflow, storage_[host_overflow].data());
        copy(compact_flags, storage_[host_compact_flags].data());
        copy(cluster_flags, storage_[host_cluster_flags].data());
        if (is_ok(status)) status = stream_.synchronize();
        if (!is_ok(status)) return fail(status);
        if (*static_cast<const std::uint8_t*>(storage_[host_overflow].data()))
          return fail(failure(StatusCode::work_limit, "clustering detection capacity exceeded"));
        if (*static_cast<const std::uint32_t*>(storage_[host_compact_flags].data()) ||
            *static_cast<const std::uint32_t*>(storage_[host_cluster_flags].data()))
          return fail(invalid("clustering device status reports invalid data"));
        const auto rows = *static_cast<const std::int64_t*>(storage_[host_count].data());
        if (rows < 0 || rows > max_detections_)
          return fail(invalid("clustering returned an invalid row count"));
        for (TensorView& view : views) view.shape[0] = rows;
        auto* core_indices = static_cast<std::int64_t*>(views[5].data);
        const auto* core_mask = static_cast<const std::uint8_t*>(storage_[host_core].data());
        std::int64_t core_count = 0;
        const auto* published_weights = static_cast<const float*>(views[2].data);
        for (std::int64_t i = 0; i < rows; ++i) {
          if (!std::isfinite(published_weights[i]))
            return fail(failure(StatusCode::not_supported, "clustering requires finite weights"));
          if (core_mask[i]) core_indices[core_count++] = i;
        }
        views[5].shape[0] = core_count;

        // Publish physical coordinates on the source map's axes.
        const auto* bins = static_cast<const std::int64_t*>(views[0].data);
        auto* physical = static_cast<double*>(views[6].data);
        for (std::int64_t i = 0; i < rows; ++i) {
          physical[3 * i] =
              axes_.range_origin_m + double(bins[3 * i + 2]) * axes_.range_bin_spacing_m;
          physical[3 * i + 1] =
              double(bins[3 * i + 1] - axes_.doppler_zero_bin) * axes_.doppler_bin_spacing_hz;
          physical[3 * i + 2] =
              double(bins[3 * i + 1] - axes_.doppler_zero_bin) * axes_.velocity_bin_spacing_mps;
        }

        DetectionClustersBlock result{};
        result.header = input.header;
        result.header.contract = kDetectionClustersBlockId;
        result.header.presence = 0;
        result.samples = views[0];
        result.labels = views[1];
        result.weights = views[2];
        result.noise_estimate = views[3];
        result.phase = views[4];
        result.core_indices = views[5];
        result.physical_coordinates = views[6];
        result.tnow = input.tnow;
        std::copy(shape_.begin(), shape_.end(), result.source_shape);
        result.cluster_count = *static_cast<const std::int64_t*>(storage_[host_clusters].data());
        result.axes = axes_;
        result.policy = input.policy;
        status = validate(result);
        if (is_ok(status))
          status = outputs.publish(0, kDetectionClustersBlockId, &result, sizeof(result));
        return is_ok(status) ? status : fail(status);
      }

      Status finish(const RunContext& /*run*/) noexcept override {
        if (!is_ok(fault_)) return fault_;
        if (finished_) return success();
        const Status status = prepared_ ? stream_.synchronize() : success();
        if (!is_ok(status)) return fail(status);
        finished_ = true;
        return success();
      }
    };
  }  // namespace

  Status register_detection_cluster_types(Registry& registry) noexcept {
    return registry.add_stage({kStageInfo,
                               &kSchema,
                               {nullptr,
                                [](void*, const Params&, IStage*& out) noexcept -> Status {
                                  return create_stage<Stage>(out);
                                },
                                delete_stage},
                               {},
                               true});
  }
}  // namespace curf::dsp
