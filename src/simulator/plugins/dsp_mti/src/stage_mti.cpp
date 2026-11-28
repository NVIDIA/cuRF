// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Pipeline stage that applies the MTI filter to a whole-CPI PulseArray.
 *
 * The dtype and [channel, pulse, sample] shape come from the input capacity at
 * composition; each block is written into a runtime-owned output slot.
 */
#include <curf/signal/conditioning.h>

#include <array>
#include <cstddef>
#include <cstring>
#include <curf/contracts/validation.hpp>
#include <curf/core/status.hpp>
#include <curf/simulator/config/params.hpp>
#include <curf/simulator/runtime/capacity.hpp>
#include <curf/simulator/runtime/executor.hpp>
#include <curf/simulator/runtime/factory.hpp>
#include <curf_internal/dl_cuda_tensor.hpp>
#include <curf_internal/native_stream.hpp>
#include <curf_internal/native_tensor.hpp>
#include <curf_internal/processing_status.hpp>
#include <limits>
#include <new>
#include <span>
#include <utility>

#include "mti_stage.hpp"

namespace curf::dsp {
  namespace {
    // No params: dtype and shape come from the input.
    constexpr ParamSchema kSchema{
        .type = ParamType::object,
        .description = param_string(
            "Three-pulse MTI canceller: filters each range bin along the pulse axis with the "
            "second difference x[p-1] - 2x[p] + x[p+1], and the first and last pulse of a block "
            "with one-sided first differences. Each block is filtered on its own, with no state "
            "kept between blocks, so the first and last pulse of every block use the one-sided "
            "form. Takes no parameters; each block is written to a runtime-owned dense output "
            "slot.")};
    constexpr PortInfo kInputs[] = {{"array_in", kPulseArrayBlockId, false, {}}};
    constexpr PortInfo kOutputs[] = {{"array_out", kPulseArrayBlockId, false, {}}};
    constexpr StageInfo kMetadata{"curf.dsp_mti.mti",
                                  kInputs,
                                  1,
                                  kOutputs,
                                  1,
                                  nullptr,
                                  0,
                                  0,
                                  {},
                                  ReusePolicy::gpu_complete};

    // Check the dense [channel, pulse, sample] input form against the MTI
    // limits. output_capacities and configure share it.
    Status describe(DType dtype,
                    std::span<const std::int64_t> shape,
                    TensorLayout& layout) noexcept {
      if (shape.size() != 3) return invalid("MTI input must have rank 3");
      Status status = dense_layout(dtype, shape, layout);
      if (!is_ok(status)) return status;
      if (dtype != DType::f32 && dtype != DType::f64 && dtype != DType::c64 && dtype != DType::c128)
        return failure(StatusCode::not_supported, "unsupported MTI dtype");

      if (shape[1] < 2) return invalid("MTI needs at least two pulses");
      constexpr std::int32_t maximum = std::numeric_limits<std::int32_t>::max();
      if (layout.elements > static_cast<std::size_t>(maximum))
        return failure(StatusCode::not_supported, "MTI tensor exceeds 32-bit indexing");
      for (std::size_t i = 0; i < 3; ++i)
        if (layout.shape[i] > maximum || layout.strides[i] > maximum)
          return failure(StatusCode::not_supported, "MTI shape or stride exceeds 32-bit indexing");
      return success();
    }

    // After the first fault every later call returns it.
    class MtiStage final : public IStage, public IStageCapacity, public CollectionIndependent {
      TensorLayout layout_;
      DType dtype_ = DType::f32;
      // Input form learned from the input capacity, and the derived output
      // field; the composer copies the field.
      bool input_known_ = false;
      DType input_dtype_ = DType::f32;
      std::array<std::int64_t, 3> input_shape_{};
      FieldCapacity output_field_{};
      Stream stream_;
      int device_ = -1;
      bool configured_ = false, prepared_ = false;
      Status fault_ = success();

      Status fail(Status status) noexcept {
        if (is_ok(fault_) && !is_ok(status)) fault_ = status;
        return fault_;
      }

      [[nodiscard]] bool shape_matches(const TensorView& view) const noexcept {
        if (view.dtype != dtype_ || view.rank != 3) return false;
        for (std::size_t i = 0; i < 3; ++i)
          if (view.shape[i] != layout_.shape[i]) return false;
        return true;
      }

     public:
      [[nodiscard]] StageInfo info() const noexcept override { return kMetadata; }

      // The output keeps the input dtype, [channel, pulse, sample] shape and axes.
      Status output_capacities(const CapacityQuery& query,
                               PortCapacity* outputs,
                               std::size_t output_count) noexcept override {
        const PortCapacity* input = query.input(0);
        const TensorSpec* data = input ? input->field(offsetof(PulseArrayBlock, data)) : nullptr;
        if (output_count != 1 || !data || data->rank != 3)
          return invalid("MTI stage needs a rank-3 input capacity");

        const std::array<std::int64_t, 3> shape{data->shape[0], data->shape[1], data->shape[2]};
        TensorLayout layout;
        const Status status = describe(data->dtype, shape, layout);
        if (!is_ok(status)) return status;
        input_dtype_ = data->dtype;
        input_shape_ = shape;
        input_known_ = true;

        output_field_ = {offsetof(PulseArrayBlock, data), {input_dtype_, Device::cuda, 3, {}}};
        for (std::size_t axis = 0; axis < 3; ++axis)
          output_field_.tensor.shape[axis] = input_shape_[axis];
        outputs[0] = {true, &output_field_, 1, nullptr, input->axes};
        return success();
      }

      Status configure(const Params& params, const ModelBindings& models) noexcept override {
        if (configured_) return invalid("MTI stage is already configured");
        if (models.count) return invalid("MTI stage has no model slots");
        if (!input_known_) return invalid("MTI stage needs its input capacity before configure");
        config::Error error{};
        Status status = config::validate_params(kSchema, params, error);
        if (!is_ok(status)) return status;

        TensorLayout layout;
        status = describe(input_dtype_, input_shape_, layout);
        if (!is_ok(status)) return status;
        layout_ = layout;
        dtype_ = input_dtype_;
        configured_ = true;
        return success();
      }

      Status prepare(const RunContext& run) noexcept override {
        if (!is_ok(fault_)) return fault_;
        if (!configured_ || prepared_) return invalid("invalid MTI stage preparation");
        Status status = prepare_stream(run, stream_);
        if (!is_ok(status)) return fail(status);
        device_ = run.device;
        prepared_ = true;
        return success();
      }

      Status execute(BlockContext& context,
                     const Inputs& input,
                     Outputs& result) noexcept override {
        if (!is_ok(fault_)) return fault_;
        if (!prepared_ || !context.header || !result.publish_fn || input.count != 1 ||
            reinterpret_cast<std::uintptr_t>(context.header) % alignof(BlockHeader) != 0 ||
            context.exec.device != device_ || context.stream() != stream_.handle())
          return fail(invalid("invalid MTI stage execution context"));
        Status status = validate(*context.header, kPulseBlockId);
        if (!is_ok(status)) return fail(status);

        const MessageView* message = input.at(0);
        if (!message || message->contract != kPulseArrayBlockId ||
            message->bytes != sizeof(PulseArrayBlock))
          return fail(invalid("invalid MTI input record"));
        PulseArrayBlock source;
        std::memcpy(&source, message->data, sizeof(source));
        status = validate(source);
        if (!is_ok(status)) return fail(status);
        if (!same_acquisition(source.header, *context.header) || !shape_matches(source.data) ||
            source.data.device_id != device_)
          return fail(invalid("MTI input identity, shape or device differs"));

        PulseArrayBlock output{};
        output.header = *context.header;
        output.header.contract = kPulseArrayBlockId;
        output.header.presence = 0;
        // MTI keeps the range bins, and so their matched-filter taper.
        output.range_taper = source.range_taper;
        status = context.output_tensor(0, 0, output.data);
        if (!is_ok(status)) return fail(status);
        status = validate(output);
        if (!is_ok(status)) return fail(status);
        if (!shape_matches(output.data) || output.data.device != Device::cuda ||
            output.data.device_id != device_)
          return fail(invalid("MTI output shape or device differs"));
        if (internal::overlap({reinterpret_cast<std::uintptr_t>(source.data.data), layout_.bytes},
                              {reinterpret_cast<std::uintptr_t>(output.data.data), layout_.bytes}))
          return fail(invalid("MTI input and output must not overlap"));

        status = internal::require_current_device(device_);
        if (!is_ok(status)) return fail(status);
        if (layout_.elements) {
          const DLDataType dtype = internal::dl_data_type(dtype_);
          const DLTensor input_view = internal::dl_cuda_tensor(source.data.data,
                                                               source.data.device,
                                                               device_,
                                                               dtype,
                                                               3,
                                                               layout_.shape.data(),
                                                               layout_.strides.data());
          const DLTensor output_view = internal::dl_cuda_tensor(output.data.data,
                                                                Device::cuda,
                                                                device_,
                                                                dtype,
                                                                3,
                                                                layout_.shape.data(),
                                                                layout_.strides.data());
          status = internal::processing_status(
              curf_suppress_clutter(&input_view,
                                    nullptr,
                                    &output_view,
                                    nullptr,
                                    1,
                                    CURF_CLUTTER_DOUBLE_DELAY_PRESERVE_LENGTH,
                                    stream_.handle(),
                                    nullptr),
              "MTI clutter filtering failed");
          if (!is_ok(status)) return fail(status);
        }

        status = result.publish(0, kPulseArrayBlockId, &output, sizeof(output));
        return is_ok(status) ? status : fail(status);
      }

      Status finish(const RunContext& /*run*/) noexcept override { return fault_; }
    };
  }  // namespace

  Status register_types(Registry& registry) noexcept {
    return registry.add_stage(
        {kMetadata,
         &kSchema,
         {nullptr,
          [](void*, const Params&, IStage*& out) noexcept { return create_stage<MtiStage>(out); },
          delete_stage},
         {},
         true});
  }
}  // namespace curf::dsp
