// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief test.sea_clutter.fixed_carriers: a test-only scene generator (IScatteringMechanism)
 * for the diagonal-carrier checks.
 *
 * Each configured point is its own sub-batch: one carrier per source transmission at a fixed
 * scene position (m), zero velocity and fixed source-form coefficients in sqrt(m^2), [a] for
 * scalar_identity, [S_hh, S_vv] for diagonal, [S_hh, S_hv, S_vv] for symmetric, with the
 * point's own `form` in its header. `declared_forms` is the set reported in
 * MechanismCapacity::amp_forms, so a test can declare a form the stage refuses, or submit a
 * form it did not declare. Header layout (data.hpp:335-342, 360; carrier_link.cu:354, 383-386):
 * per_tx, FreqDep::none, n_ch = n_pol = n_terms = 1, amplitude c64 [T, C, K], K the form's
 * count. The kernel never writes past the coefficient count the sink's reservation holds. Only
 * public SDK headers are used; it is built out of tree against the installed SDK.
 *
 * Optional keys for the checks of several mechanisms bound to one scatter stage; without them
 * nothing changes:
 * - `fail_at_point` k submits points 0..k-1, reserves point k's sub-batch and then returns
 *   io_error "fixed_carriers: <label> failure" without submitting or canceling that token, so
 *   the stage must cancel it. With `cancel_before_fail` the mechanism cancels it itself first.
 * - `fail_prepare_collection` makes prepare_collection return io_error
 *   "fixed_carriers: <label> prepare_collection failure".
 * - `fail_label` is "injected" (default) or "alternate"; the messages are string literals, so
 *   they outlive the model.
 * - `sub_batches` replaces the declared MechanismCapacity::sub_batches (default: the point
 *   count). It is deliberately not checked against the point count, so a test can declare spare
 *   sub-batches, too few, zero or a count whose sum overflows int32.
 * - `workspace_bytes` n declares workspace_requirements {n, n, 0, per_slot}. The PD and SAR
 *   scatter stages do not plan a workspace, so the runtime refuses such a mechanism there with
 *   "model workspace needs planned preparation".
 */
#include <cstddef>
#include <cstdint>
#include <curf/contracts/validation.hpp>
#include <curf/core/status.hpp>
#include <curf/simulation/interfaces.hpp>
#include <curf/simulator/config/schema.hpp>
#include <curf/simulator/runtime/registry.hpp>
#include <iterator>
#include <limits>
#include <new>
#include <string>

namespace sea_clutter_test {
  namespace {
    using namespace curf;

    constexpr ParamString text(const char* value) {
      std::size_t size = 0;
      while (value[size]) ++size;
      return {value, size};
    }

    constexpr std::size_t kMaximumPoints = 16;
    constexpr std::size_t kMaximumCoefficients = 3;

    constexpr ParamSchema kComponentSchema{.type = ParamType::real};
    constexpr ParamSchema kPositionSchema{.type = ParamType::list,
                                          .description = text("Scene position [x, y, z], m."),
                                          .element = &kComponentSchema,
                                          .min_items = 3,
                                          .has_max_items = true,
                                          .max_items = 3};
    constexpr ParamSchema kPairSchema{.type = ParamType::list,
                                      .description = text("[re, im] in sqrt(m^2)."),
                                      .element = &kComponentSchema,
                                      .min_items = 2,
                                      .has_max_items = true,
                                      .max_items = 2};
    constexpr ParamSchema kCoefficientsSchema{
        .type = ParamType::list,
        .description = text("Source-form coefficients in the order of the point's form."),
        .element = &kPairSchema,
        .min_items = 1,
        .has_max_items = true,
        .max_items = kMaximumCoefficients};
    constexpr ParamSchema kFormSchema{
        .type = ParamType::string,
        .description = text("scalar_identity, diagonal or symmetric.")};
    constexpr ParamSchema kFormsSchema{.type = ParamType::list,
                                       .description = text("The declared forms."),
                                       .element = &kFormSchema,
                                       .min_items = 1,
                                       .has_max_items = true,
                                       .max_items = 3};
    constexpr ParamField kPointFields[] = {
        {.name = text("position_m"), .schema = &kPositionSchema, .required = true},
        {.name = text("form"), .schema = &kFormSchema, .required = true},
        {.name = text("coefficients"), .schema = &kCoefficientsSchema, .required = true}};
    constexpr ParamSchema kPointSchema{.type = ParamType::object,
                                       .fields = kPointFields,
                                       .field_count = std::size(kPointFields)};
    constexpr ParamSchema kPointsSchema{.type = ParamType::list,
                                        .description = text("Up to 16 fixed points."),
                                        .element = &kPointSchema,
                                        .min_items = 1,
                                        .has_max_items = true,
                                        .max_items = kMaximumPoints};
    constexpr ParamSchema kFailSchema{
        .type = ParamType::integer,
        .description = text("The point whose reservation is left open before failing.")};
    constexpr ParamSchema kLabelSchema{
        .type = ParamType::string,
        .description = text("\"injected\" (default) or \"alternate\" failure messages.")};
    constexpr ParamSchema kCancelSchema{
        .type = ParamType::boolean,
        .description = text("Cancel the fail_at_point token before failing.")};
    constexpr ParamSchema kCollectionSchema{
        .type = ParamType::boolean,
        .description = text("prepare_collection fails with io_error.")};
    constexpr ParamSchema kSubBatchesSchema{
        .type = ParamType::integer,
        .description = text("Declared capacity sub-batches (default: the point count).")};
    constexpr ParamSchema kWorkspaceSchema{
        .type = ParamType::integer,
        .description = text("Declared workspace bytes; the scatter stages refuse it.")};
    constexpr ParamField kFields[] = {
        {.name = text("declared_forms"), .schema = &kFormsSchema, .required = true},
        {.name = text("points"), .schema = &kPointsSchema, .required = true},
        {.name = text("fail_at_point"), .schema = &kFailSchema, .required = false},
        {.name = text("fail_label"), .schema = &kLabelSchema, .required = false},
        {.name = text("cancel_before_fail"), .schema = &kCancelSchema, .required = false},
        {.name = text("fail_prepare_collection"), .schema = &kCollectionSchema, .required = false},
        {.name = text("sub_batches"), .schema = &kSubBatchesSchema, .required = false},
        {.name = text("workspace_bytes"), .schema = &kWorkspaceSchema, .required = false}};
    constexpr ParamSchema kSchema{.type = ParamType::object,
                                  .description = text("Fixed source-form carriers for tests."),
                                  .fields = kFields,
                                  .field_count = std::size(kFields)};

    constexpr ModelInfo kMetadata{"test.sea_clutter.fixed_carriers",
                                  "IScatteringMechanism",
                                  1,
                                  1,  // IScatteringMechanism 1.1; no truth
                                  0,
                                  ReusePolicy::immutable_model};

    constexpr std::uint32_t kMechanismId = 101;

    const Params* field(const Params& params, const char* name) noexcept {
      const ParamString key = text(name);
      if (params.kind != ParamKind::object) return nullptr;
      for (std::size_t i = 0; i < params.value.object.size; ++i) {
        const ParamEntry& entry = params.value.object.data[i];
        if (entry.name.size == key.size &&
            std::char_traits<char>::compare(entry.name.data, key.data, key.size) == 0)
          return &entry.value;
      }
      return nullptr;
    }

    double number(const Params& value) noexcept {
      return value.kind == ParamKind::integer ? static_cast<double>(value.value.integer)
                                              : value.value.real;
    }

    bool equal(const ParamString& value, const char* expected) noexcept {
      const ParamString key = text(expected);
      return value.size == key.size &&
             std::char_traits<char>::compare(value.data, key.data, key.size) == 0;
    }

    // The form named by a string parameter, and its coefficient count K.
    bool read_form(const Params* value, AmpForm& form, std::uint32_t& count) noexcept {
      if (!value || value->kind != ParamKind::string) return false;
      const ParamString name = value->value.string;
      if (equal(name, "scalar_identity")) {
        form = AmpForm::scalar_identity;
        count = 1;
      } else if (equal(name, "diagonal")) {
        form = AmpForm::diagonal;
        count = 2;
      } else if (equal(name, "symmetric")) {
        form = AmpForm::symmetric;
        count = 3;
      } else {
        return false;
      }
      return true;
    }

    constexpr std::uint32_t form_bit(AmpForm form) noexcept {
      return 1u << static_cast<std::uint32_t>(form);
    }

    struct Points {
      double position_m[kMaximumPoints][3];
      double coefficients[kMaximumPoints][kMaximumCoefficients][2];
      AmpForm form[kMaximumPoints];
      std::uint32_t count_of[kMaximumPoints];  // K of each point's form
      std::uint32_t count;
      std::int64_t fail_at = -1;  // fail_at_point, or -1
    };

    // Test options (host only): the declared capacity and workspace and the injected failures.
    struct Options {
      std::int32_t sub_batches = 0;  // MechanismCapacity::sub_batches
      std::size_t workspace_bytes = 0;
      bool alternate = false;  // fail_label "alternate"
      bool cancel_before_fail = false;
      bool fail_prepare_collection = false;
    };

    // One thread per TX row of one point's sub-batch (C = 1); thread 0 also copies the block
    // anchor. Coefficient q goes to amplitude[tx * stride + q] for q < written.
    __global__ void emit_kernel(CarrierArrays carriers,
                                const double* block_anchor,
                                const __grid_constant__ Points points,
                                std::uint32_t point,
                                double anchor_x,
                                double anchor_y,
                                double anchor_z,
                                std::uint32_t tx_count,
                                std::uint32_t stride,
                                std::uint32_t written) {
      const std::size_t tx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (tx == 0)
        for (int axis = 0; axis < 3; ++axis)
          static_cast<double*>(carriers.anchor.data)[axis] = block_anchor[axis];
      if (tx >= tx_count) return;

      const double anchor[3] = {anchor_x, anchor_y, anchor_z};
      for (int axis = 0; axis < 3; ++axis) {
        static_cast<double*>(carriers.entry_pos.data)[3 * tx + axis] =
            (points.position_m[point][axis] - anchor[axis]);
        static_cast<float*>(carriers.velocity.data)[3 * tx + axis] = 0;
      }
      c64* amplitude = static_cast<c64*>(carriers.amplitude.data) + tx * stride;
      for (std::uint32_t q = 0; q < written; ++q)
        amplitude[q] = {static_cast<float>(points.coefficients[point][q][0]),
                        static_cast<float>(points.coefficients[point][q][1])};
      if (tx == 0) {
        static_cast<std::int64_t*>(carriers.instance_id.data)[0] =
            static_cast<std::int64_t>(point) + 1;
        static_cast<std::uint16_t*>(carriers.class_id.data)[0] = 0;
        static_cast<std::uint8_t*>(carriers.bounce_order.data)[0] = 1;
      }
    }

    class FixedCarriers final : public IScatteringMechanism {
     public:
      FixedCarriers(const Points& points, std::uint32_t declared, const Options& options)
          : points_(points), declared_(declared), options_(options) {}

      ModelInfo info() const noexcept override { return kMetadata; }

      Status prepare(const RunContext& run) noexcept override {
        return run.device >= 0 && run.scene ? success()
                                            : invalid("fixed_carriers needs a CUDA device");
      }

      WorkspaceRequirements workspace_requirements(std::int32_t) const noexcept override {
        return {options_.workspace_bytes, options_.workspace_bytes, 0, ScratchPolicy::per_slot};
      }

      // One sub-batch per point (unless `sub_batches` says otherwise), one carrier per source
      // transmission each.
      Status capacity(MechanismCapacity& out) const noexcept override {
        out = MechanismCapacity{};
        out.carriers = 1;
        out.sub_batches = options_.sub_batches;
        out.amp_forms = declared_;
        return success();
      }

      Status prepare_collection(const SceneSnapshot&,
                                const CollectionLookahead&,
                                const ExecCtx&) noexcept override {
        if (!options_.fail_prepare_collection) return success();
        return failure(StatusCode::io_error,
                       options_.alternate ? "fixed_carriers: alternate prepare_collection failure"
                                          : "fixed_carriers: injected prepare_collection failure");
      }

      Status evaluate(const PulseBlock& pulse,
                      const SceneSnapshot& scene,
                      ICarrierSink& sink,
                      const ExecCtx& ctx) const noexcept override {
        if (!ctx.stream || pulse.header.tx_count < 0) return invalid("fixed_carriers call differs");
        for (std::uint32_t point = 0; point < points_.count; ++point) {
          CarrierBatchHeader header{};
          header.contract = kCarrierBatchId;
          header.block_index = static_cast<std::uint64_t>(pulse.header.block_index);
          header.mechanism_id = kMechanismId;
          header.presence = kHasVelocity | kHasLabels;
          header.layout = CarrierLayout::per_tx;
          header.freq_dep = FreqDep::none;
          header.end_of_block = point + 1 == points_.count ? 1 : 0;
          header.amp_form = points_.form[point];
          header.n_tx = pulse.header.tx_count;
          header.n_ch = 1;
          header.n_carriers = 1;
          header.sub_batch = static_cast<std::int32_t>(point);
          header.n_pol = 1;
          header.n_terms = 1;
          CarrierReservation reservation{};
          Status status = sink.reserve(header, {}, &reservation, ctx);
          if (!is_ok(status)) return status;
          // Leave this token open (or cancel it first) and fail; the stage must cancel
          // an open token exactly once.
          if (static_cast<std::int64_t>(point) == points_.fail_at) {
            if (options_.cancel_before_fail) {
              status = sink.cancel(reservation.token, ctx);
              if (!is_ok(status)) return status;
            }
            return failure(StatusCode::io_error,
                           options_.alternate ? "fixed_carriers: alternate failure"
                                              : "fixed_carriers: injected failure");
          }

          // The coefficient count the reservation holds: the last axis of [T, C, K].
          const TensorView& amplitude = reservation.arrays.amplitude;
          const std::uint32_t stride =
              amplitude.rank >= 3 ? static_cast<std::uint32_t>(amplitude.shape[amplitude.rank - 1])
                                  : 1u;
          const std::uint32_t wanted = points_.count_of[point];
          const std::uint32_t written = wanted < stride ? wanted : stride;
          const unsigned blocks = static_cast<unsigned>(pulse.header.tx_count / 256 + 1);
          emit_kernel<<<blocks, 256, 0, ctx.stream>>>(
              reservation.arrays,
              static_cast<const double*>(pulse.device.anchor.data),
              points_,
              point,
              scene.frame.reference_anchor[0],
              scene.frame.reference_anchor[1],
              scene.frame.reference_anchor[2],
              static_cast<std::uint32_t>(pulse.header.tx_count),
              stride,
              written);
          status = launch_status();
          if (!is_ok(status)) {
            const Status cancel = sink.cancel(reservation.token, ctx);
            return is_ok(cancel) ? status : cancel;
          }
          status = sink.submit(header, reservation.token, ctx);
          if (!is_ok(status)) return status;
        }
        return success();
      }

     private:
      Points points_;
      std::uint32_t declared_;
      Options options_;
    };

    // A boolean key: absent is false; any other kind than boolean is refused.
    bool read_flag(const Params& params, const char* name, bool& out) noexcept {
      out = false;
      const Params* value = field(params, name);
      if (!value) return true;
      if (value->kind != ParamKind::boolean) return false;
      out = value->value.boolean;
      return true;
    }

    // The test options; sub_batches defaults to the point count.
    Status read_options(const Params& params, std::uint32_t point_count, Options& out) noexcept {
      out = Options{};
      out.sub_batches = static_cast<std::int32_t>(point_count);
      if (const Params* value = field(params, "sub_batches")) {
        if (value->kind != ParamKind::integer || value->value.integer < 0 ||
            value->value.integer > std::numeric_limits<std::int32_t>::max())
          return invalid("fixed_carriers sub_batches must be an int32 count");
        out.sub_batches = static_cast<std::int32_t>(value->value.integer);
      }
      if (const Params* value = field(params, "workspace_bytes")) {
        if (value->kind != ParamKind::integer || value->value.integer < 0)
          return invalid("fixed_carriers workspace_bytes must be a byte count");
        out.workspace_bytes = static_cast<std::size_t>(value->value.integer);
      }
      if (const Params* value = field(params, "fail_label")) {
        if (value->kind == ParamKind::string && equal(value->value.string, "alternate"))
          out.alternate = true;
        else if (value->kind != ParamKind::string || !equal(value->value.string, "injected"))
          return invalid("fixed_carriers fail_label is injected or alternate");
      }
      if (!read_flag(params, "cancel_before_fail", out.cancel_before_fail) ||
          !read_flag(params, "fail_prepare_collection", out.fail_prepare_collection))
        return invalid("fixed_carriers failure switches are booleans");
      return success();
    }

    Status create(void*, const Params& params, IModel*& out) noexcept {
      out = nullptr;
      const Params* forms = field(params, "declared_forms");
      if (!forms || forms->kind != ParamKind::list || forms->value.list.size == 0)
        return invalid("fixed_carriers needs declared_forms");
      std::uint32_t declared = 0;
      for (std::size_t i = 0; i < forms->value.list.size; ++i) {
        AmpForm form{};
        std::uint32_t count = 0;
        if (!read_form(&forms->value.list.data[i], form, count))
          return invalid("fixed_carriers forms are scalar_identity, diagonal or symmetric");
        declared |= form_bit(form);
      }
      const Params* list = field(params, "points");
      if (!list || list->kind != ParamKind::list || list->value.list.size == 0 ||
          list->value.list.size > kMaximumPoints)
        return invalid("fixed_carriers needs a list of 1 to 16 points");
      Points points{};
      points.count = static_cast<std::uint32_t>(list->value.list.size);
      if (const Params* fail = field(params, "fail_at_point")) {
        if (fail->kind != ParamKind::integer || fail->value.integer < 0 ||
            fail->value.integer >= static_cast<std::int64_t>(points.count))
          return invalid("fixed_carriers fail_at_point must index a point");
        points.fail_at = fail->value.integer;
      }
      for (std::uint32_t i = 0; i < points.count; ++i) {
        const Params& point = list->value.list.data[i];
        const Params* position = field(point, "position_m");
        const Params* coefficients = field(point, "coefficients");
        if (!position || !coefficients) return invalid("fixed_carriers point is incomplete");
        if (!read_form(field(point, "form"), points.form[i], points.count_of[i]))
          return invalid("fixed_carriers point form is scalar_identity, diagonal or symmetric");
        if (coefficients->value.list.size != points.count_of[i])
          return invalid("fixed_carriers coefficients must match the point's form");
        for (int axis = 0; axis < 3; ++axis)
          points.position_m[i][axis] = number(position->value.list.data[axis]);
        for (std::uint32_t q = 0; q < points.count_of[i]; ++q) {
          const Params& pair = coefficients->value.list.data[q];
          for (int part = 0; part < 2; ++part)
            points.coefficients[i][q][part] = number(pair.value.list.data[part]);
        }
      }
      Options options{};
      const Status parsed = read_options(params, points.count, options);
      if (!is_ok(parsed)) return parsed;
      if (options.cancel_before_fail && points.fail_at < 0)
        return invalid("fixed_carriers cancel_before_fail needs fail_at_point");
      out = new (std::nothrow) FixedCarriers(points, declared, options);
      return out ? success()
                 : failure(StatusCode::out_of_memory, "fixed_carriers allocation failed");
    }
  }  // namespace

  curf::Status register_fixed_carriers(curf::Registry& registry) noexcept {
    return registry.add_model(
        {kMetadata,
         &kSchema,
         {nullptr, create, [](void*, IModel* model) noexcept { delete model; }},
         {}});
  }
}  // namespace sea_clutter_test
