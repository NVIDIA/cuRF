// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Runtime stage that runs CA-CFAR on complete PD/FMCW range-Doppler maps.
 *
 * The dense [batch, Doppler, range] map shape and dtype come from the input
 * capacity at composition; prepare allocates the coefficient table from the runtime CUDA pool.
 * Each execute checks every role before writing, copies the unfiltered map into
 * the output block and submits the shared CA detector for the power, noise and detection maps.
 * The input is optional: a block whose producer published no map gets no work
 * and no output.
 */
#include <array>
#include <bit>
#include <climits>
#include <cstddef>
#include <cstring>
#include <curf/contracts/validation.hpp>
#include <curf/simulator/config/params.hpp>
#include <curf/simulator/runtime/capacity.hpp>
#include <curf/simulator/runtime/executor.hpp>
#include <curf/simulator/runtime/factory.hpp>
#include <curf/simulator/runtime/planning.hpp>
#include <curf_internal/native_tensor.hpp>
#include <limits>
#include <new>
#include <span>
#include <string_view>

#include "cfar_stage.hpp"
#include "detection/cfar_internal.hpp"

namespace curf::dsp {
  namespace {
    static_assert(CHAR_BIT == 8 && sizeof(std::uint64_t) == 8 &&
                  std::numeric_limits<std::uint64_t>::digits == 64);
    static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559 &&
                  std::numeric_limits<double>::radix == 2 &&
                  std::numeric_limits<double>::digits == 53 &&
                  std::numeric_limits<double>::max_exponent == 1024 &&
                  std::numeric_limits<double>::min_exponent == -1021);

    constexpr ParamSchema kBitsSchema{
        .type = ParamType::string,
        .description = param_string(
            "False-alarm probability as the 16 lowercase hexadecimal digits of its IEEE-754 "
            "binary64 bits; the value must lie in the open interval (0, 1). Give exactly one of "
            "fa_prob and fa_prob_bits.")};
    constexpr ParamSchema kUintSchema{
        .type = ParamType::integer,
        .has_minimum = true,
        .has_maximum = true,
        .minimum = integer_value(0),
        .maximum = integer_value(std::numeric_limits<std::uint32_t>::max())};
    constexpr ParamSchema kProbabilitySchema{
        .type = ParamType::real,
        .description = param_string(
            "False-alarm probability per cell, in the open interval (0, 1). Give exactly one of "
            "fa_prob and fa_prob_bits."),
        .has_minimum = true,
        .has_maximum = true,
        .minimum = real_value(0.0),
        .maximum = real_value(1.0),
        .exclusive_minimum = true,
        .exclusive_maximum = true};
    constexpr ParamField kFields[] = {
        {.name = param_string("doppler_train"), .schema = &kUintSchema, .required = true},
        {.name = param_string("doppler_guard"), .schema = &kUintSchema, .required = true},
        {.name = param_string("range_train"), .schema = &kUintSchema, .required = true},
        {.name = param_string("range_guard"), .schema = &kUintSchema, .required = true},
        {.name = param_string("fa_prob"), .schema = &kProbabilitySchema},
        {.name = param_string("fa_prob_bits"), .schema = &kBitsSchema}};
    constexpr ParamSchema kSchema{
        .type = ParamType::object,
        .description = param_string(
            "Complete-CPI CFAR with atomic unfiltered RDM, power, noise, metric and caller time."),
        .fields = kFields,
        .field_count = std::size(kFields)};
    constexpr PortInfo kInputs[] = {{"array_in", kDetectionMapBlockId, true, {}}};
    constexpr PortInfo kOutputs[] = {{"frame_out", kDetectionMapBlockId, false, {}}};
    constexpr StageInfo kMetadata{"curf.dsp_cfar.cfar",
                                  kInputs,
                                  1,
                                  kOutputs,
                                  1,
                                  nullptr,
                                  0,
                                  0,
                                  {},
                                  ReusePolicy::gpu_complete};

    // Read the false-alarm probability from exactly one of fa_prob or
    // fa_prob_bits. The 16-digit hex form carries all 64 IEEE bits; either
    // form must give a value in the open interval (0, 1).
    Status pfa(const Params* real, const Params* bits, double& output) noexcept {
      if ((real == nullptr) == (bits == nullptr))
        return invalid("exactly one CFAR Pfa field is required");

      if (real) {
        const double value = real->kind == ParamKind::integer
                                 ? static_cast<double>(real->value.integer)
                                 : real->value.real;
        if (!(value > 0 && value < 1)) return invalid("CFAR fa_prob must lie in (0, 1)");
        output = value;
        return success();
      }
      if (bits->kind != ParamKind::string || !bits->value.string.data ||
          bits->value.string.size != 16)
        return invalid("CFAR Pfa bits require exactly16 lowercase hexadecimal characters");

      std::uint64_t word = 0;
      for (std::size_t i = 0; i < 16; ++i) {
        const char digit = bits->value.string.data[i];
        unsigned nibble = 0;
        if (digit >= '0' && digit <= '9')
          nibble = static_cast<unsigned>(digit - '0');
        else if (digit >= 'a' && digit <= 'f')
          nibble = static_cast<unsigned>(digit - 'a') + 10;
        else
          return invalid("CFAR Pfa bits contain a non-lowercase-hex character");
        word = (word << 4) | nibble;
      }
      const auto value = std::bit_cast<double>(word);
      if (!(value > 0 && value < 1))
        return invalid("CFAR fa_prob_bits must encode a value in (0, 1)");
      output = value;
      return success();
    }

    // Form an overflow-safe interval; a zero-byte role may have a null pointer.
    Status span(const void* pointer, std::size_t bytes, internal::ByteSpan& output) noexcept {
      const auto address = reinterpret_cast<std::uintptr_t>(pointer);
      if ((bytes && !address) || bytes > std::numeric_limits<std::uintptr_t>::max() - address)
        return invalid("CFAR Stage active span overflows");
      output = {address, bytes};
      return success();
    }

    // Real component type of the three computed maps.
    DType real_dtype(DType dtype) noexcept {
      return dtype == DType::f32 || dtype == DType::c64 ? DType::f32 : DType::f64;
    }

    // Parse the training and guard bin counts and Pfa, size the coefficient
    // plane to the [Doppler, range] extent of the input map and check every size
    // limit. output_capacities and configure share it.
    Status describe(const Params& params,
                    DType dtype,
                    std::span<const std::int64_t> shape,
                    CfarOptions& options) noexcept {
      config::Error error{};
      Status status = config::validate_params(kSchema, params, error);
      if (!is_ok(status)) return status;
      if (shape.size() != 3) return invalid("CFAR Stage input shape must have rank 3");

      CfarOptions parsed{};
      parsed.num_pulses = shape[1];
      parsed.num_samples = shape[2];
      status = guarded_setup([&] {
        const auto bins = [&](std::string_view key) {
          return static_cast<std::uint32_t>(integer(get(params, key)));
        };
        parsed.doppler_train = bins("doppler_train");
        parsed.doppler_guard = bins("doppler_guard");
        parsed.range_train = bins("range_train");
        parsed.range_guard = bins("range_guard");
        return pfa(find(params, "fa_prob"),
                   find(params, "fa_prob_bits"),
                   parsed.false_alarm_probability);
      });
      if (!is_ok(status)) return status;

      status = cfar_detail::stage_configuration(dtype, shape, parsed);
      if (!is_ok(status)) return status;
      options = parsed;
      return success();
    }

    // One configured complete-CPI CFAR stage. It never stores runtime output
    // allocations. The first preparation or execution fault is sticky.
    class CfarStage final : public IStage,
                            public IStagePlanning,
                            public IStageCapacity,
                            public CollectionIndependent {
      Stream stream_;
      Tensor alpha_;
      CfarOptions options_;
      TensorLayout layout_;
      DType dtype_ = DType::f32;
      int device_ = -1;
      bool configured_ = false, prepared_ = false, finished_ = false;
      Status fault_ = success();

      AllocationScale plan_allocation_{};
      bool shape_selected_ = false;

      // Input map dtype and shape learned from the input capacity, and the
      // four derived output fields; the composer copies the fields.
      bool input_known_ = false;
      DType input_dtype_ = DType::f32;
      std::array<std::int64_t, 3> input_shape_{};
      std::array<FieldCapacity, 4> output_fields_{};

      // Keep the first failure so later calls cannot hide it.
      Status fail(Status value) noexcept {
        if (is_ok(fault_) && !is_ok(value)) fault_ = value;
        return fault_;
      }

      // Check the configured [batch, Doppler, range] shape and dtype.
      [[nodiscard]] bool shape_matches(const TensorView& view, DType dtype) const noexcept {
        if (view.dtype != dtype || view.rank != 3) return false;
        for (std::size_t i = 0; i < 3; ++i)
          if (view.shape[i] != layout_.shape[i]) return false;
        return true;
      }

      // Describe a validated dense view for the CFAR kernels, without ownership.
      static Status descriptor(const TensorView& view, cfar_detail::Array& output) noexcept {
        TensorLayout layout;
        const Status status = dense_layout(view.dtype, {view.shape, view.rank}, layout);
        if (!is_ok(status)) return status;
        output = {view.data, layout, view.dtype, view.device, view.device_id};
        return success();
      }

     public:
      ~CfarStage() noexcept override = default;

      [[nodiscard]] StageInfo info() const noexcept override { return kMetadata; }

      // Every output map has the input map's [batch, Doppler, range] shape:
      // rdmap keeps the input dtype, the other three its real component type.
      Status output_capacities(const CapacityQuery& query,
                               PortCapacity* outputs,
                               std::size_t output_count) noexcept override {
        const PortCapacity* input = query.input(0);
        // The input is optional per block, so composition no longer rejects an
        // unconnected one; say so here.
        if (!input) return invalid("CFAR Stage input array_in is not connected");
        const TensorSpec* rdmap = input->field(offsetof(DetectionMapBlock, rdmap));
        if (output_count != 1 || !query.params || !rdmap || rdmap->rank != 3)
          return invalid("CFAR Stage needs a rank-3 input rdmap capacity");

        const std::array<std::int64_t, 3> shape{rdmap->shape[0], rdmap->shape[1], rdmap->shape[2]};
        CfarOptions options{};
        const Status status = describe(*query.params, rdmap->dtype, shape, options);
        if (!is_ok(status)) return status;
        input_dtype_ = rdmap->dtype;
        input_shape_ = shape;
        input_known_ = true;

        const std::size_t offsets[] = {offsetof(DetectionMapBlock, rdmap),
                                       offsetof(DetectionMapBlock, power),
                                       offsetof(DetectionMapBlock, noise_estimate),
                                       offsetof(DetectionMapBlock, rdmap_detects)};
        for (std::size_t i = 0; i < output_fields_.size(); ++i) {
          const DType dtype = i ? real_dtype(input_dtype_) : input_dtype_;
          output_fields_[i] = {offsets[i], {dtype, Device::cuda, 3, {}}};
          for (std::size_t axis = 0; axis < 3; ++axis)
            output_fields_[i].tensor.shape[axis] = input_shape_[axis];
        }
        // CFAR neither crops nor decimates: every map keeps the input's bins and axes.
        outputs[0] = {true, output_fields_.data(), output_fields_.size(), nullptr, input->axes};
        return success();
      }

      // Use the input map learned at composition, parse the training and
      // guard bin counts and Pfa, and check every size limit before storing
      // anything.
      Status configure(const Params& params, const ModelBindings& models) noexcept override {
        if (!is_ok(fault_)) return fault_;
        if (configured_ || finished_) return invalid("CFAR Stage is already configured or closed");
        if (models.count) return invalid("CFAR Stage has no model slots");
        if (!input_known_) return invalid("CFAR Stage needs its input capacity before configure");

        CfarOptions options{};
        Status status = describe(params, input_dtype_, input_shape_, options);
        if (!is_ok(status)) return status;
        TensorLayout layout;
        status = dense_layout(input_dtype_, input_shape_, layout);
        if (!is_ok(status)) return status;
        options_ = options;
        layout_ = layout;
        dtype_ = input_dtype_;

        // Output maps are separately charged by the runtime.
        TensorLayout table;
        const std::int64_t table_shape[] = {cfar_detail::stage_coefficient_count(options_)};
        status = dense_layout(DType::f64, table_shape, table);
        if (!is_ok(status)) return status;
        plan_allocation_ = {Device::cuda, table.bytes, 0, 0};
        configured_ = true;
        return success();
      }

      // Every coefficient layout is known after configure; nothing to discover.
      Status discover(const RunContext& /*run*/) noexcept override {
        return configured_ && !prepared_ && !finished_ ? success()
                                                       : invalid("CFAR discovery state differs");
      }

      // Private allocations are fixed; they do not scale with the planned shape.
      Status planning_info(PlanningStageInfo& out) const noexcept override {
        if (!configured_) return invalid("CFAR planning requires configuration");
        out = {};
        if (plan_allocation_.fixed_bytes) {
          out.private_allocations = &plan_allocation_;
          out.private_count = 1;
        }
        return success();
      }

      // Accept blocks of 1..512 windows with one transmission per window. The
      // Doppler axis is the map's, unrelated to the block: a CPI that spans
      // several blocks publishes one map, on its last block, and CFAR runs once
      // on that whole map.
      Status select_shape(PlanShape shape) noexcept override {
        if (!configured_ || shape_selected_ || prepared_ || finished_ || shape.windows < 1 ||
            shape.windows > kMaximumBlockWindows || shape.transmissions < shape.windows)
          return invalid("CFAR planned frame differs");
        shape_selected_ = true;
        return success();
      }

      // Prepare the configured training-count table before admitting any frames.
      Status prepare(const RunContext& run) noexcept override {
        if (!is_ok(fault_)) return fault_;
        if (!configured_ || prepared_ || finished_)
          return invalid("invalid CFAR Stage preparation");
        Status status = prepare_stream(run, stream_);
        if (!is_ok(status)) return fail(status);
        device_ = run.device;

        const std::int64_t table_shape[] = {cfar_detail::stage_coefficient_count(options_)};
        if (table_shape[0])
          status = prepare_tensor(run, DType::f64, Device::cuda, table_shape, alpha_);
        if (is_ok(status)) status = cfar_detail::prepare_stage(options_, alpha_, stream_);
        if (!is_ok(status)) return fail(status);

        PoolStats statistics{};
        status = prepare_pool_stats(run, Device::cuda, statistics);
        if (!is_ok(status)) return fail(status);
        prepared_ = true;
        return success();
      }

      // Read one input-only DetectionMapBlock and publish one block with all
      // four [batch, Doppler, range] maps, or nothing when the input is
      // absent. Identity, outputs, private storage, aliasing and the stream
      // are all checked before any copy or kernel. Work is submitted
      // asynchronously; the runtime keeps the payloads alive.
      Status execute(BlockContext& context,
                     const Inputs& input,
                     Outputs& result) noexcept override {
        if (!is_ok(fault_)) return fault_;
        if (!prepared_ || finished_ || !context.header || !result.publish_fn || input.count != 1 ||
            reinterpret_cast<std::uintptr_t>(context.header) % alignof(BlockHeader) ||
            context.exec.device != device_ || context.stream() != stream_.handle())
          return fail(invalid("invalid CFAR Stage execution context"));
        Status status = validate(*context.header, kPulseBlockId);
        if (!is_ok(status)) return fail(status);

        // No map for this block: queue nothing and publish nothing.
        const MessageView* message = input.at(0);
        if (!message) return success();
        if (message->contract != kDetectionMapBlockId ||
            message->bytes != sizeof(DetectionMapBlock))
          return fail(invalid("invalid CFAR Stage input record"));
        DetectionMapBlock source;
        std::memcpy(&source, message->data, sizeof(source));
        status = validate(source);
        if (!is_ok(status)) return fail(status);
        if (source.header.presence != 0 || !same_acquisition(source.header, *context.header) ||
            !shape_matches(source.rdmap, dtype_) || source.rdmap.device_id != device_)
          return fail(invalid("CFAR Stage input identity, form, shape, dtype or device differs"));

        DetectionMapBlock output{};
        output.header = *context.header;
        output.header.contract = kDetectionMapBlockId;
        output.header.presence = kDetectionMapsPresent;
        output.policy = DetectionMapPolicy::strict;
        // tnow is opaque caller clock data: copy its bits unchanged.
        std::memcpy(&output.tnow, &source.tnow, sizeof(output.tnow));
        // The windows that formed the map describe CFAR's maps too.
        output.doppler_window = source.doppler_window;
        output.range_taper = source.range_taper;
        TensorView* maps[] = {&output.rdmap,
                              &output.power,
                              &output.noise_estimate,
                              &output.rdmap_detects};
        for (std::size_t i = 0; i < std::size(maps); ++i) {
          status = context.output_tensor(0, i, *maps[i]);
          if (!is_ok(status)) return fail(status);
        }
        status = validate(output);
        if (!is_ok(status)) return fail(status);

        // Map 0 is the copied input; the other three use its real component type.
        const DType real = real_dtype(dtype_);
        std::array<cfar_detail::Array, 4> arrays{};
        for (std::size_t i = 0; i < std::size(maps); ++i) {
          if (!shape_matches(*maps[i], i ? real : dtype_) || maps[i]->device != Device::cuda ||
              maps[i]->device_id != device_)
            return fail(invalid("CFAR Stage output capacity shape, dtype or device differs"));
          status = descriptor(*maps[i], arrays[i]);
          if (!is_ok(status)) return fail(status);
        }
        cfar_detail::Array source_map;
        status = descriptor(source.rdmap, source_map);
        if (!is_ok(status)) return fail(status);

        // Check the input, the copied map, the three computed maps and the
        // coefficient table for pairwise aliasing.
        std::array<internal::ByteSpan, 6> spans{};
        status = span(source_map.data(), source_map.layout().bytes, spans[0]);
        for (std::size_t i = 0; is_ok(status) && i < arrays.size(); ++i)
          status = span(arrays[i].data(), arrays[i].layout().bytes, spans[i + 1]);
        if (is_ok(status) && alpha_.valid())
          status = span(alpha_.data(), alpha_.layout().bytes, spans.back());
        if (!is_ok(status)) return fail(status);
        for (std::size_t i = 0; i < spans.size(); ++i)
          for (std::size_t j = 0; j < i; ++j)
            if (internal::overlap(spans[i], spans[j]))
              return fail(invalid("CFAR Stage input, four outputs and private storage overlap"));

        cfar_detail::Outputs computed{arrays[1], arrays[2], arrays[3]};
        status =
            cfar_detail::stage_preflight(dtype_, source_map, computed, options_, alpha_, stream_);
        if (!is_ok(status)) return fail(status);
        status = cfar_detail::stream_admission(stream_, layout_.elements != 0);
        if (!is_ok(status)) return fail(status);

        if (layout_.elements) {
          if (alpha_.valid()) {
            status = alpha_.record_use(stream_);
            if (is_ok(status)) status = alpha_.wait_ready(stream_);
            if (!is_ok(status)) return fail(status);
          }
          status = cuda_status(cudaMemcpyAsync(output.rdmap.data,
                                               source.rdmap.data,
                                               layout_.bytes,
                                               cudaMemcpyDeviceToDevice,
                                               stream_.handle()));
          if (!is_ok(status)) return fail(status);
          status = cfar_detail::run(dtype_, source_map, computed, alpha_, options_, stream_);
          if (!is_ok(status)) return fail(status);
        }

        // Publish last, so no partial result escapes after a failure.
        status = result.publish(0, kDetectionMapBlockId, &output, sizeof(output));
        return is_ok(status) ? status : fail(status);
      }

      // Stop accepting work and report the first fault. Does not synchronize;
      // the runtime waits for GPU completion.
      Status finish(const RunContext& /*run*/) noexcept override {
        finished_ = true;
        return fault_;
      }
    };
  }  // namespace

  Status register_cfar_types(Registry& registry) noexcept {
    return registry.add_stage({kMetadata,
                               &kSchema,
                               {nullptr,
                                [](void*, const Params&, IStage*& output) noexcept {
                                  return create_stage<CfarStage>(output);
                                },
                                delete_stage},
                               {},
                               true});
  }
}  // namespace curf::dsp
