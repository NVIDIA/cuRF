// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Runtime stage that forms one receive beam from [element, pulse, range] data.
 *
 * The array model supplies body-frame element offsets and the timeline the
 * steering carrier, phase sign and pulse axis (the collection, at most 512
 * windows); the input capacity gives the range axis. Configure builds one
 * fixed receive response and prepare uploads it. Execute applies its adjoint
 * directly to each real pulse block using the checked beamforming API.
 */
#include <cuda_runtime.h>
#include <curf/signal/beamforming.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <curf/contracts/validation.hpp>
#include <curf/core/constants.hpp>
#include <curf/simulation/radio/processing.hpp>
#include <curf/simulation/radio/propagation_math.cuh>
#include <curf/simulator/config/params.hpp>
#include <curf/simulator/runtime/capacity.hpp>
#include <curf/simulator/runtime/executor.hpp>
#include <curf/simulator/runtime/factory.hpp>
#include <curf/simulator/runtime/planning.hpp>
#include <curf_internal/dl_cuda_tensor.hpp>
#include <curf_internal/native_stream.hpp>
#include <curf_internal/native_tensor.hpp>
#include <curf_internal/processing_status.hpp>
#include <initializer_list>
#include <limits>
#include <new>
#include <string_view>
#include <vector>

#include "beamforming_stage.hpp"

namespace curf::dsp {
  namespace beamforming_stage_detail {
    using Span = internal::ByteSpan;
    // Keep the simulator stage’s established index32 admission limit.
    constexpr std::size_t kMaximumIndex = std::numeric_limits<std::int32_t>::max();

    constexpr PortInfo kInputs[] = {{"array_in", kPulseArrayBlockId, false, {}}};
    constexpr PortInfo kOutputs[] = {{"array_out", kPulseArrayBlockId, false, {}}};
    constexpr ParamSchema kRealSchema{.type = ParamType::real};
    constexpr Params kNormalizations[] = {string_value("unit_noise"), string_value("none")};
    constexpr ParamSchema kNormalizationSchema{.type = ParamType::string,
                                               .enum_values = kNormalizations,
                                               .enum_count = 2};
    // normalization defaults to unit_noise.
    constexpr ParamField kFields[] = {
        {.name = param_string("azimuth_rad"), .schema = &kRealSchema},
        {.name = param_string("elevation_rad"), .schema = &kRealSchema},
        {.name = param_string("normalization"), .schema = &kNormalizationSchema}};
    constexpr ParamSchema kSchema{.type = ParamType::object,
                                  .fields = kFields,
                                  .field_count = std::size(kFields)};
    constexpr ModelSlotInfo kModels[] = {{"array", "IArrayGeometry", 1, 0, 0},
                                         {"timeline", "ITimeline", 1, 0, 0}};
    constexpr StageInfo kInfoValue{"curf.dsp_beamforming.beamforming",
                                   kInputs,
                                   1,
                                   kOutputs,
                                   1,
                                   kModels,
                                   2,
                                   0,
                                   {},
                                   ReusePolicy::gpu_complete};

    Status span(const Tensor& tensor, int device, Span& out) noexcept {
      if (!internal::gpu_memory(tensor.device()) || device < 0 || tensor.device_id() != device)
        return invalid("Beamforming Stage requires a same-device CUDA/managed tensor");
      Status status = internal::native_tensor_layout(tensor);
      if (!is_ok(status)) return status;
      const TensorLayout& layout = tensor.layout();
      for (std::size_t i = 0; i < layout.rank; ++i) {
        if (layout.strides[i] < 0)
          return unsupported("Beamforming Stage negative strides remain Pending");
        if (layout.shape[i] > static_cast<std::int64_t>(kMaximumIndex) ||
            layout.strides[i] > static_cast<std::int64_t>(kMaximumIndex))
          return unsupported("Beamforming Stage tensor shape or stride exceeds index32");
      }
      const std::size_t width = dtype_size(tensor.dtype());
      status = internal::native_tensor_span(tensor, width, out);
      if (!is_ok(status)) return status;
      if (!layout.elements)
        return unsupported("Beamforming Stage typed empty domain remains Pending");
      if (layout.elements > kMaximumIndex || out.bytes / width > kMaximumIndex)
        return unsupported("Beamforming Stage addressed span exceeds source index32");
      return success();
    }

    // Allocate a CUDA tensor with this layout from the runtime pool.
    Status allocate(const RunContext& run,
                    DType dtype,
                    const TensorLayout& layout,
                    Tensor& out) noexcept {
      return prepare_tensor(run, dtype, Device::cuda, {layout.shape.data(), layout.rank}, out);
    }

    // Require a runtime payload with exactly this dtype and shape, on the
    // device and 256-byte aligned, and return its byte span.
    Status view_span(const TensorView& view,
                     const TensorLayout& layout,
                     DType dtype,
                     int device,
                     Span& result) noexcept {
      if (view.dtype != dtype || view.rank != layout.rank || view.reserved ||
          view.device_id != device || !internal::gpu_memory(view.device))
        return invalid("Beamforming Stage payload type/rank/device differs");
      for (std::size_t i = 0; i < kMaxTensorRank; ++i)
        if (view.shape[i] != layout.shape[i])
          return invalid("Beamforming Stage payload shape differs");
      const std::uintptr_t pointer = reinterpret_cast<std::uintptr_t>(view.data);
      if (!pointer || pointer % 256 ||
          layout.bytes > std::numeric_limits<std::uintptr_t>::max() - pointer)
        return invalid("Beamforming Stage payload alignment/span differs");
      result = {pointer, layout.bytes};
      return success();
    }

    Status admission(const Stream& stream) noexcept {
      const Status status = internal::require_current_stream_device(stream);
      return is_ok(status) ? internal::refuse_capture(stream) : status;
    }

    // One configured receive beam. The host steering values live until the
    // upload in prepare has synchronized; execute reads the device copy.
    class Stage final : public IStage,
                        public IStagePlanning,
                        public IStageCapacity,
                        public CollectionIndependent {
      Stream stream_;
      Tensor weights_;
      std::vector<c64> weight_values_;
      std::int64_t channels_ = 0, pulses_ = 0;
      TensorLayout input_layout_, output_layout_, weight_layout_;
      DType dtype_ = DType::c64;
      Status fault_ = success();
      int device_ = -1;
      bool configured_ = false, prepared_ = false;
      bool closed_ = false, keep_ = false, uncertain_ = false;
      bool discovered_ = false, shape_selected_ = false;
      // Input pulse axis (the longest block) and range axis (compressed PD
      // samples or FMCW range bins), learned from the input capacity; zero
      // until then. The pulse axis must fit the stage's own (pulses_).
      std::int64_t input_windows_ = 0, input_samples_ = 0;
      // The derived output field; the composer copies it.
      FieldCapacity output_field_{};

      // The runtime charges the output slot. Steering is the only private allocation.
      AllocationScale plan_allocation_{};

      // Keep the first fault, but return a CUDA error as is so the runtime can
      // quarantine it. retain (or a CUDA error) keeps the stage and everything
      // it owns alive, because GPU work may still use it.
      Status fail(Status value, bool retain = false) noexcept {
        if (is_ok(fault_) && !is_ok(value)) fault_ = value;
        keep_ |= retain || value.code == StatusCode::cuda_error;
        uncertain_ |= value.code == StatusCode::cuda_error;
        return value.code == StatusCode::cuda_error ? value : fault_;
      }

      Status spans(Span input, Span output) noexcept {
        Span weights{};
        const auto status = span(weights_, device_, weights);
        if (!is_ok(status)) return status;
        if (internal::overlap(input, output) || internal::overlap(weights, output))
          return invalid("Beamforming Stage read/write roles overlap");
        return success();
      }

      // Host-only setup shared by output_capacities and configure: read the
      // array geometry and timeline, build the fixed body-frame steering
      // vector and compute every layout from them and input_samples_.
      Status describe(const Params& params, const ModelBindings& models) noexcept {
        config::Error error{};
        Status status = config::validate_params(kSchema, params, error);
        if (!is_ok(status)) return status;

        // Element offsets and timeline. The transmit antenna offsets do not
        // affect receive-only steering.
        const IArrayGeometry* array = dynamic_cast<const IArrayGeometry*>(models.at(0));
        const ITimeline* timeline = dynamic_cast<const ITimeline*>(models.at(1));
        if (!array || !timeline) return invalid("Beamforming model bindings differ");
        std::vector<std::array<double, 3>> receive_offsets;
        std::vector<std::array<double, 3>> transmit_offsets;
        status = radio::array_geometry(*array, 64, receive_offsets, transmit_offsets);
        if (!is_ok(status)) return status;
        TimelineDescription profile{};
        double carrier_hz = 0;
        status = radio::checked_description(*timeline, profile);
        if (!is_ok(status)) return status;
        if (profile.domain != Domain::fast_time && profile.domain != Domain::dechirped)
          return unsupported("Beamforming requires a fast-time or dechirped timeline");
        // A fixed carrier applies to every pulse or chirp in the collection.
        if (!profile.bounded) return unsupported("Beamforming needs a bounded timeline (bounded)");
        if (!profile.constant_carrier)
          return unsupported("Beamforming needs one carrier for every pulse (constant_carrier)");
        status = radio::nominal_carrier(*timeline, carrier_hz);
        if (!is_ok(status)) return status;

        pulses_ = std::min<std::int64_t>(profile.planned_windows, kMaximumBlockWindows);
        if (input_windows_ < 1 || input_windows_ > pulses_)
          return invalid("Beamforming input pulse capacity exceeds the collection or 512 windows");
        channels_ = static_cast<std::int64_t>(receive_offsets.size());
        dtype_ = DType::c64;

        // Steering direction and gain. An absent angle is zero.
        double azimuth_rad = 0, elevation_rad = 0;
        bool unnormalized = false;
        status = guarded_setup([&] {
          azimuth_rad = real(params, "azimuth_rad", 0.0);
          elevation_rad = real(params, "elevation_rad", 0.0);
          const Params* normalization = find(params, "normalization");
          unnormalized = normalization && equal(text(*normalization), "none");
        });
        if (!is_ok(status)) return status;
        if (!std::isfinite(azimuth_rad) || !std::isfinite(elevation_rad) ||
            std::abs(elevation_rad) > kPi / 2)
          return invalid("Beamforming steering angles are nonfinite or outside elevation limits");
        const double gain = unnormalized ? 1.0 : 1 / std::sqrt(double(channels_));
        // Body azimuth runs from +x toward +y; elevation is above the x-y plane.
        const Vec3 direction{std::cos(elevation_rad) * std::cos(azimuth_rad),
                             std::cos(elevation_rad) * std::sin(azimuth_rad),
                             std::sin(elevation_rad)};
        try {
          weight_values_.resize(receive_offsets.size());
        } catch (...) {
          return failure(StatusCode::out_of_memory, "Beamforming weight allocation failed");
        }
        // u is the body-frame look direction and r an element's body offset in
        // meters; k = 2*pi*carrier/c. A pulsed receive plane wave has phase
        // exp(+i*k*u.r); a dechirped beat has the opposite sign. The checked
        // projection applies the adjoint of the supplied receive response.
        // unit_noise divides by sqrt(E): channel noise power is unchanged and
        // aligned equal returns gain sqrt(E) in amplitude; none gives E. This is
        // narrowband steering at one carrier; it does not remove broadband or
        // chirp-dependent delay.
        const double sign = profile.domain == Domain::dechirped ? -1 : 1;
        for (int channel = 0; channel < channels_; ++channel) {
          const std::array<double, 3>& offset_m = receive_offsets[channel];
          const double cycles =
              radio::propagation::steering_cycles(carrier_hz,
                                                  direction,
                                                  {offset_m[0], offset_m[1], offset_m[2]});
          if (!std::isfinite(cycles)) return invalid("Beamforming steering phase overflows");
          const c128 weight = gain * phase_value(sign * cycles);
          weight_values_[channel] = {static_cast<float>(weight.real()),
                                     static_cast<float>(weight.imag())};
        }

        // Layouts and size limits.
        for (const std::int64_t axis : {channels_, pulses_, input_samples_, std::int64_t{1}}) {
          if (axis < 0) return invalid("Beamforming Stage axis is negative");
          if (!axis) return unsupported("Beamforming Stage typed empty axes remain Pending");
          if (static_cast<std::size_t>(axis) > kMaximumIndex)
            return unsupported("Beamforming Stage axis exceeds source index32/BLAS int");
        }
        const std::int64_t input_shape[] = {channels_, pulses_, input_samples_};
        const std::int64_t output_shape[] = {1, pulses_, input_samples_};
        const std::int64_t weight_shape[] = {1, channels_};
        status = dense_layout(dtype_, input_shape, input_layout_);
        if (is_ok(status)) status = dense_layout(dtype_, output_shape, output_layout_);
        if (is_ok(status)) status = dense_layout(dtype_, weight_shape, weight_layout_);
        if (!is_ok(status)) return status;
        for (const auto* layout : {&input_layout_, &output_layout_, &weight_layout_})
          if (layout->elements > kMaximumIndex)
            return unsupported("Beamforming Stage product exceeds source index32");

        return success();
      }

     public:
      ~Stage() noexcept override = default;

      StageInfo info() const noexcept override { return kInfoValue; }

      // The c64 input is [element, pulse, range]: elements from the array,
      // pulses from the timeline. The output is one beam [1, pulse, range].
      Status output_capacities(const CapacityQuery& query,
                               PortCapacity* outputs,
                               std::size_t output_count) noexcept override {
        const PortCapacity* input = query.input(0);
        const TensorSpec* data = input ? input->field(offsetof(PulseArrayBlock, data)) : nullptr;
        if (output_count != 1 || !query.params || !data || data->rank != 3 ||
            data->dtype != DType::c64)
          return invalid("Beamforming Stage needs a rank-3 c64 input capacity");

        input_windows_ = data->shape[1];
        input_samples_ = data->shape[2];
        const Status status = describe(*query.params, query.models);
        if (!is_ok(status)) return status;
        if (data->shape[0] != channels_)
          return invalid("Beamforming input capacity differs from the array");

        // One beam keeps the pulse and range bins, so their axes pass through.
        output_field_ = {offsetof(PulseArrayBlock, data), {dtype_, Device::cuda, 3, {}}};
        for (std::size_t axis = 0; axis < 3; ++axis)
          output_field_.tensor.shape[axis] = output_layout_.shape[axis];
        outputs[0] = {true, &output_field_, 1, nullptr, input->axes};
        return success();
      }

      // CUDA allocation and the weight upload happen in prepare.
      Status configure(const Params& params, const ModelBindings& models) noexcept override {
        if (!is_ok(fault_)) return fault_;
        if (configured_ || closed_ || models.count != 2)
          return invalid("Beamforming Stage configure lifecycle differs");
        if (!input_samples_)
          return invalid("Beamforming Stage needs its input capacity before configure");
        const Status status = describe(params, models);
        if (!is_ok(status)) return status;

        plan_allocation_ = {Device::cuda, weight_layout_.bytes, 0, 0};
        configured_ = true;
        return success();
      }

      // Discover the owning stream before allocation.
      Status discover(const RunContext& run) noexcept override {
        if (!is_ok(fault_)) return fault_;
        if (!configured_ || prepared_ || closed_)
          return invalid("Beamforming discovery lifecycle differs");
        if (discovered_)
          return run.device == device_ ? success()
                                       : invalid("Beamforming discovery device differs");

        Status status = prepare_stream(run, stream_);
        if (!is_ok(status)) return fail(status);
        device_ = run.device;
        status = internal::require_owning_stream(stream_, device_);
        if (!is_ok(status)) return fail(status);
        status = admission(stream_);
        if (!is_ok(status)) return fail(status, true);

        discovered_ = true;
        return success();
      }

      // Report the fixed private allocations; the runtime charges the output.
      // Any block up to the pulse axis works, so the stage declares partitions.
      Status planning_info(PlanningStageInfo& out) const noexcept override {
        if (!configured_) return invalid("Beamforming planning requires configuration");
        out = {};
        out.private_allocations = &plan_allocation_;
        out.private_count = 1;
        out.maximum_windows = static_cast<std::int32_t>(pulses_);
        out.partitions = true;
        return success();
      }

      // Blocks up to the pulse axis; a look-back halo is not read.
      Status select_shape(PlanShape shape) noexcept override {
        if (!configured_ || shape_selected_ || prepared_ || closed_ || shape.windows < 1 ||
            shape.windows > pulses_ || shape.transmissions < shape.windows)
          return invalid("Beamforming planned frame differs");
        shape_selected_ = true;
        return success();
      }

      // Upload the fixed response and retire the host staging copy.
      Status prepare(const RunContext& run) noexcept override {
        if (!is_ok(fault_)) return fault_;
        if (!configured_ || prepared_ || closed_)
          return invalid("Beamforming Stage prepare lifecycle differs");
        Status status = discover(run);
        if (!is_ok(status)) return status;
        // Discovery may have run earlier, so check the device and capture again.
        status = internal::require_owning_stream(stream_, run.device);
        if (is_ok(status)) status = admission(stream_);
        if (!is_ok(status)) return fail(status, true);

        status = allocate(run, dtype_, weight_layout_, weights_);
        if (!is_ok(status)) return fail(status);
        status = cuda_status(cudaMemcpyAsync(weights_.data(),
                                             weight_values_.data(),
                                             weight_layout_.bytes,
                                             cudaMemcpyHostToDevice,
                                             stream_.handle()));
        if (is_ok(status)) status = stream_.synchronize();
        if (!is_ok(status)) return fail(status, true);

        prepared_ = true;
        return success();
      }

      // Bind the actual block directly to the runtime output slot.
      Status execute(BlockContext& context,
                     const Inputs& input,
                     Outputs& output) noexcept override {
        if (uncertain_)
          return failure(StatusCode::cuda_error, "Beamforming Stage retains uncertain work");
        if (!is_ok(fault_)) return fault_;
        if (!prepared_ || closed_ || !context.header || !output.publish_fn || input.count != 1 ||
            reinterpret_cast<std::uintptr_t>(context.header) % alignof(BlockHeader) ||
            context.exec.device != device_ || context.stream() != stream_.handle())
          return fail(invalid("Beamforming Stage execution context differs"));
        Status status = validate(*context.header, kPulseBlockId);
        if (!is_ok(status)) return fail(status);

        // Input record; its header must match the context exactly.
        const MessageView* message = input.at(0);
        if (!message || !message->data || message->contract.id != kPulseArrayBlockId.id ||
            message->contract.major != kPulseArrayBlockId.major ||
            message->contract.minor != kPulseArrayBlockId.minor ||
            message->bytes != sizeof(PulseArrayBlock))
          return fail(invalid("Beamforming Stage input record differs"));
        PulseArrayBlock source;
        std::memcpy(&source, message->data, sizeof(source));
        status = validate(source);
        if (!is_ok(status)) return fail(status);
        BlockHeader expected;
        std::memcpy(&expected, context.header, sizeof(expected));
        expected.contract = kPulseArrayBlockId;
        if (std::memcmp(&source.header, &expected, sizeof(expected)))
          return fail(invalid("Beamforming Stage full input/context identity differs"));

        // The block's pulses: all of the pulse axis, or a shorter last block.
        const std::int64_t windows = source.header.window_count;
        if (windows < 1 || windows > pulses_)
          return fail(invalid("Beamforming block exceeds the planned pulse axis"));
        TensorLayout block_input = input_layout_, block_output = output_layout_;
        const std::int64_t input_dims[] = {channels_, windows, input_samples_};
        const std::int64_t output_dims[] = {1, windows, input_samples_};
        status = dense_layout(dtype_, input_dims, block_input);
        if (is_ok(status)) status = dense_layout(dtype_, output_dims, block_output);
        if (!is_ok(status)) return fail(status);

        // Output slot, aliasing and stream.
        PulseArrayBlock result{};
        std::memcpy(&result.header, &source.header, sizeof(BlockHeader));
        // Steering keeps the range bins, and so their matched-filter taper.
        result.range_taper = source.range_taper;
        Span input_span{}, output_span{};
        status = view_span(source.data, block_input, dtype_, device_, input_span);
        if (is_ok(status)) status = context.output_tensor(0, 0, result.data);
        if (is_ok(status) && (result.data.rank != 3 || result.data.shape[1] < windows))
          status = invalid("Beamforming Stage output capacity is short");
        if (is_ok(status)) {
          result.data.shape[1] = windows;
          status = validate(result);
        }
        if (is_ok(status))
          status = view_span(result.data, block_output, dtype_, device_, output_span);
        if (is_ok(status) && result.data.device != Device::cuda)
          status = invalid("Beamforming Stage output must be runtime CUDA storage");
        if (is_ok(status)) status = spans(input_span, output_span);
        if (is_ok(status)) status = internal::require_owning_stream(stream_, device_);
        if (!is_ok(status)) return fail(status);

        status = admission(stream_);
        if (!is_ok(status)) return fail(status, true);
        status = weights_.wait_ready(stream_);
        if (!is_ok(status)) return fail(status, true);

        constexpr DLDataType complex64 = internal::dl_data_type(DType::c64);
        const DLTensor x = internal::dl_cuda_tensor(source.data.data,
                                                    source.data.device,
                                                    device_,
                                                    complex64,
                                                    3,
                                                    block_input.shape.data(),
                                                    block_input.strides.data());
        const DLTensor w = internal::dl_cuda_tensor(weights_, complex64);
        const DLTensor y = internal::dl_cuda_tensor(result.data.data,
                                                    result.data.device,
                                                    device_,
                                                    complex64,
                                                    3,
                                                    block_output.shape.data(),
                                                    block_output.strides.data());
        status = internal::processing_status(
            curf_beamform(&x, &w, nullptr, &y, nullptr, 0, stream_.handle(), nullptr),
            "Checked beamforming submission failed");
        // A vendor/internal failure after submission may leave in-flight GPU work.
        if (status.code != StatusCode::ok && status.code != StatusCode::invalid_argument &&
            status.code != StatusCode::not_supported && status.code != StatusCode::out_of_memory)
          status.code = StatusCode::cuda_error;
        if (!is_ok(status)) return fail(status);
        status = weights_.record_use(stream_);
        if (!is_ok(status)) return fail(status, true);
        status = output.publish(0, kPulseArrayBlockId, &result, sizeof(result));
        return is_ok(status) ? status : fail(status);
      }

      // Retire the uploaded response after the last checked submission.
      Status finish(const RunContext&) noexcept override {
        if (uncertain_)
          return failure(StatusCode::cuda_error, "Beamforming Stage retains uncertain work");
        if (closed_ || keep_) return fault_;
        if (prepared_) {
          const auto status = stream_.synchronize();
          if (!is_ok(status)) return fail(status, true);
        }
        closed_ = true;
        return fault_;
      }

      // True when the stage finished cleanly and may be deleted.
      bool destroyable() noexcept {
        if (keep_ || uncertain_) return false;
        // Teardown has no caller to report to; closed_ and keep_ carry the outcome.
        static_cast<void>(finish(RunContext{}));
        return closed_ && !keep_;
      }
    };

    // Factory; CUDA setup happens in prepare.
    Status create(void*, const Params&, IStage*& out) noexcept { return create_stage<Stage>(out); }

    // Delete only a cleanly finished stage; otherwise leak it on purpose so
    // possibly running GPU work keeps its storage.
    void destroy(void*, IStage* raw) noexcept {
      Stage* stage = static_cast<Stage*>(raw);
      if (stage && stage->destroyable()) delete stage;
    }
  }  // namespace beamforming_stage_detail

  Status register_beamforming_stage(Registry& registry) noexcept {
    using namespace beamforming_stage_detail;
    return registry.add_stage({kInfoValue, &kSchema, {nullptr, create, destroy}, {}, true});
  }
}  // namespace curf::dsp
