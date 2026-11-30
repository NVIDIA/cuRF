// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief curf.simulation.platform.seakeeping (seakeeping.hpp): parameters and the RAO file, the
 * prepare-time response table and the interpolated pose.
 *
 * The wave-follower modes are integrated exactly for a forcing that is cubic Hermite
 * between table rows: the state (u, v) of q'' + 2 z w q' + w^2 q = w^2 f + 2 z w f' + a f''
 * (u = q - a f, v = u' - b f, b = (1 - a) 2 z w; a = 0 for the angles) advances by the
 * exponential of the 6 x 6 matrix that also carries the forcing's Taylor coefficients.
 */
#include "radio/seakeeping.hpp"

#include <cuda_runtime_api.h>

#include <cmath>
#include <cstdio>
#include <curf/core/constants.hpp>
#include <curf/core/diagnostics.hpp>
#include <curf/simulation/timeline_span.hpp>
#include <curf/simulator/config/schema.hpp>
#include <curf_internal/device_buffer.hpp>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>

#include "radio/pose_rows.hpp"

namespace curf::scene::detail {
  namespace {
    using internal::DeviceBuffer;
    using internal::queue_upload;

    // The heave added-mass fraction alpha of the forcing term alpha f'' (fixed).
    constexpr double kHeaveAddedMassFraction = 0.5;
    // The spin-up is max(5, 1.1 / zeta_min) times the longest natural period: every mode's
    // start transient decays by at least exp(-2 pi 1.1) = 1e-3 before the first window.
    constexpr double kSpinupPeriods = 5.0;
    constexpr double kSpinupDecay = 1.1;
    // Waves with exp(-k T / 2) below 1e-9 cannot move the wave follower: k >= 2 ln(1e9) / T.
    constexpr double kSmithCutoffExponent = 41.446531673892822;  // 2 ln(1e9)
    // The RAO method requests waves up to twice the table's top frequency (in deep water
    // without current), then keeps exactly those at or below it.
    constexpr double kRaoBandFrequencyFactor = 2.0;
    // Rows of the table beyond the last receive time.
    constexpr double kTablePadding_s = 1.0;
    constexpr std::int64_t kMaxTableRows = std::int64_t{1} << 22;
    constexpr std::int32_t kMaxWaterplanePoints = 512;
    constexpr const char* kOpenEnded =
        "seakeeping refuses an open-ended timeline: the response table needs the run's last "
        "window";
    constexpr const char* kDofNames[6] = {"surge", "sway", "heave", "roll", "pitch", "yaw"};

    // ---- Schema ----

    constexpr ParamSchema kEntitySchema{
        .type = ParamType::integer,
        .description = param_string("Positive entity ID of the moving body (default 1)."),
        .has_minimum = true,
        .minimum = integer_value(1)};
    constexpr Params kMethods[] = {string_value("wave_follower"), string_value("rao")};
    constexpr ParamSchema kMethodSchema{
        .type = ParamType::string,
        .description = param_string(
            "wave_follower: heave, roll and pitch modes driven by the waterplane's mean "
            "height and slopes; rao: the RAO table at rao_path."),
        .enum_values = kMethods,
        .enum_count = std::size(kMethods)};
    constexpr ParamSchema kLengthSchema{.type = ParamType::real,
                                        .dimension = ParamDimension::length,
                                        .description = param_string("Length in m, > 0.")};
    constexpr ParamSchema kCoordinateSchema{.type = ParamType::real,
                                            .dimension = ParamDimension::length};
    constexpr ParamSchema kCenterSchema{
        .type = ParamType::list,
        .description =
            param_string("Center of gravity [x, y, z] in m, in mesh coordinates (those of "
                         "body.rotation_center_m); z = 0 is the design waterline."),
        .element = &kCoordinateSchema,
        .min_items = 3,
        .has_max_items = true,
        .max_items = 3};
    constexpr ParamSchema kPeriodSchema{.type = ParamType::real,
                                        .dimension = ParamDimension::time,
                                        .description = param_string("Period in s, > 0.")};
    constexpr ParamField kPeriodFields[] = {
        {.name = param_string("heave"), .schema = &kPeriodSchema, .required = true},
        {.name = param_string("roll"), .schema = &kPeriodSchema, .required = true},
        {.name = param_string("pitch"), .schema = &kPeriodSchema, .required = true}};
    constexpr ParamSchema kPeriodsSchema{
        .type = ParamType::object,
        .description = param_string("Undamped natural periods; give these or gm_t_m and gm_l_m."),
        .fields = kPeriodFields,
        .field_count = std::size(kPeriodFields)};
    constexpr ParamSchema kMetacentricSchema{
        .type = ParamType::real,
        .dimension = ParamDimension::length,
        .description = param_string("Metacentric height in m, > 0; with the other GM it "
                                    "replaces natural_periods_s.")};
    constexpr ParamSchema kRatioSchema{.type = ParamType::real,
                                       .description = param_string("Damping ratio in (0, 1).")};
    constexpr ParamField kDampingFields[] = {
        {.name = param_string("heave"), .schema = &kRatioSchema, .required = true},
        {.name = param_string("roll"), .schema = &kRatioSchema, .required = true},
        {.name = param_string("pitch"), .schema = &kRatioSchema, .required = true}};
    constexpr ParamSchema kDampingSchema{.type = ParamType::object,
                                         .description = param_string("Modal damping ratios."),
                                         .fields = kDampingFields,
                                         .field_count = std::size(kDampingFields)};
    constexpr Params kShapes[] = {string_value("rectangle"), string_value("ellipse")};
    constexpr ParamSchema kShapeSchema{
        .type = ParamType::string,
        .description = param_string("Waterplane outline, length_m by beam_m (default rectangle)."),
        .enum_values = kShapes,
        .enum_count = std::size(kShapes)};
    constexpr ParamSchema kCountSchema{.type = ParamType::integer};
    constexpr ParamSchema kPointsSchema{
        .type = ParamType::list,
        .description = param_string("Gauss-Legendre nodes [along the length, across the beam], "
                                    "each in 2..512 (default [64, 16])."),
        .element = &kCountSchema,
        .min_items = 2,
        .has_max_items = true,
        .max_items = 2};
    constexpr ParamField kWaterplaneFields[] = {
        {.name = param_string("shape"), .schema = &kShapeSchema},
        {.name = param_string("points"), .schema = &kPointsSchema}};
    constexpr ParamSchema kWaterplaneSchema{
        .type = ParamType::object,
        .description = param_string("The waterplane rule, centered on the center of gravity."),
        .fields = kWaterplaneFields,
        .field_count = std::size(kWaterplaneFields)};
    constexpr ParamField kHullFields[] = {
        {.name = param_string("length_m"), .schema = &kLengthSchema, .required = true},
        {.name = param_string("beam_m"), .schema = &kLengthSchema, .required = true},
        {.name = param_string("draft_m"), .schema = &kLengthSchema, .required = true},
        {.name = param_string("center_of_gravity_m"), .schema = &kCenterSchema, .required = true},
        {.name = param_string("natural_periods_s"), .schema = &kPeriodsSchema},
        {.name = param_string("gm_t_m"), .schema = &kMetacentricSchema},
        {.name = param_string("gm_l_m"), .schema = &kMetacentricSchema},
        {.name = param_string("damping_ratio"), .schema = &kDampingSchema, .required = true},
        {.name = param_string("waterplane"), .schema = &kWaterplaneSchema}};
    constexpr ParamSchema kHullSchema{.type = ParamType::object,
                                      .description = param_string("The hull in its body frame."),
                                      .fields = kHullFields,
                                      .field_count = std::size(kHullFields)};
    constexpr ParamSchema kPathSchema{
        .type = ParamType::string,
        .description = param_string("curf.rao JSON file of method rao.")};
    constexpr ParamSchema kStepSchema{
        .type = ParamType::real,
        .dimension = ParamDimension::time,
        .description = param_string("Response table step in s, > 0 (default 0.05).")};
    constexpr ParamSchema kFlagSchema{
        .type = ParamType::boolean,
        .description = param_string("Log a summary of the response table (default false).")};
    constexpr ParamField kModelFields[] = {
        {.name = param_string("entity_id"), .schema = &kEntitySchema},
        {.name = param_string("method"),
         .schema = &kMethodSchema,
         .has_default = true,
         .default_value = string_value("wave_follower")},
        {.name = param_string("hull"), .schema = &kHullSchema, .required = true},
        {.name = param_string("rao_path"), .schema = &kPathSchema},
        {.name = param_string("step_s"),
         .schema = &kStepSchema,
         .has_default = true,
         .default_value = real_value(0.05)},
        {.name = param_string("diagnostics"),
         .schema = &kFlagSchema,
         .has_default = true,
         .default_value = boolean_value(false)}};
    constexpr ParamSchema kModelSchema{
        .type = ParamType::object,
        .description = param_string(
            "Heave, roll and pitch (or six RAO DOFs) of a hull on the bound sea, about its "
            "center of gravity, added to the bound base motion."),
        .fields = kModelFields,
        .field_count = std::size(kModelFields)};

    // ---- Parameters ----

    std::string path_text(const Params& value) {
      const ParamString path = text(value);
      return {path.data, path.size};
    }

    double positive(const Params& object, std::string_view key, const char* message) {
      const Params* value = find(object, key);
      require(value != nullptr, message);
      const double result = number(*value);
      require(result > 0, message);
      return result;
    }

    std::array<double, 3> mode_triple(const Params& object, const char* message) {
      std::array<double, 3> out{};
      const char* names[3] = {"heave", "roll", "pitch"};
      for (int mode = 0; mode < 3; ++mode) {
        const Params* value = find(object, names[mode]);
        require(value != nullptr, message);
        out[mode] = number(*value);
      }
      return out;
    }

    SeakeepingHull read_hull(const Params& hull) {
      SeakeepingHull out;
      out.length_m = positive(hull, "length_m", "seakeeping hull.length_m must be positive");
      out.beam_m = positive(hull, "beam_m", "seakeeping hull.beam_m must be positive");
      out.draft_m = positive(hull, "draft_m", "seakeeping hull.draft_m must be positive");
      out.center_of_gravity_m = vector3(get(hull, "center_of_gravity_m"));

      const Params* periods = find(hull, "natural_periods_s");
      const Params* gm_t = find(hull, "gm_t_m");
      const Params* gm_l = find(hull, "gm_l_m");
      require((periods != nullptr) != (gm_t != nullptr || gm_l != nullptr),
              "seakeeping hull needs exactly one of natural_periods_s or gm_t_m with gm_l_m");
      if (periods != nullptr) {
        out.natural_period_s =
            mode_triple(*periods, "seakeeping hull.natural_periods_s needs heave, roll and pitch");
        for (const double period_s : out.natural_period_s)
          require(period_s > 0, "seakeeping hull.natural_periods_s values must be positive");
      } else {
        require(gm_t != nullptr && gm_l != nullptr,
                "seakeeping hull.gm_t_m and hull.gm_l_m must be given together");
        const double gm_t_m = number(*gm_t);
        const double gm_l_m = number(*gm_l);
        require(gm_t_m > 0 && gm_l_m > 0,
                "seakeeping hull.gm_t_m and hull.gm_l_m must be positive");
        // Box-hull heave with added mass equal to the mass, roll gyradius 0.35 B, pitch
        // gyradius 0.25 L with added inertia equal to the inertia
        // (docs/explanation/simulation/physics/ship-motion-and-ship-sea.md).
        out.natural_period_s = {
            2 * curf::kPi * std::sqrt(2 * out.draft_m / curf::kStandardGravity),
            2 * curf::kPi * 0.35 * out.beam_m / std::sqrt(curf::kStandardGravity * gm_t_m),
            2 * curf::kPi * 0.25 * out.length_m * std::sqrt(2 / (curf::kStandardGravity * gm_l_m))};
      }

      out.damping_ratio = mode_triple(get(hull, "damping_ratio"),
                                      "seakeeping hull.damping_ratio needs heave, roll and pitch");
      for (const double ratio : out.damping_ratio)
        require(ratio > 0 && ratio < 1, "seakeeping hull.damping_ratio values must be in (0, 1)");

      out.waterplane_points = {64, 16};
      if (const Params* waterplane = find(hull, "waterplane")) {
        if (const Params* shape = find(*waterplane, "shape")) {
          const ParamString name = text(*shape);
          require(equal(name, "rectangle") || equal(name, "ellipse"),
                  "seakeeping hull.waterplane.shape must be rectangle or ellipse");
          out.waterplane =
              equal(name, "ellipse") ? WaterplaneShape::ellipse : WaterplaneShape::rectangle;
        }
        if (const Params* points = find(*waterplane, "points")) {
          const ParamList counts = list(*points, 2, 2);
          for (int axis = 0; axis < 2; ++axis) {
            const std::int64_t count = integer(counts.data[axis]);
            require(count >= 2 && count <= kMaxWaterplanePoints,
                    "seakeeping hull.waterplane.points must be two integers in [2, 512]");
            out.waterplane_points[axis] = static_cast<std::int32_t>(count);
          }
        }
      }
      return out;
    }

    // ---- RAO file ----

    struct DocumentDeleter {
      void operator()(config::Document* document) const noexcept {
        config::destroy_document(document);
      }
    };

    // A strictly increasing list of finite numbers.
    std::vector<double> increasing_axis(const Params& value, const char* message) {
      require(value.kind == ParamKind::list && value.value.list.size >= 1, message);
      std::vector<double> axis;
      for (std::size_t i = 0; i < value.value.list.size; ++i) {
        const Params& entry = value.value.list.data[i];
        require(entry.kind == ParamKind::real || entry.kind == ParamKind::integer, message);
        axis.push_back(number(entry));
        require(i == 0 || axis[i] > axis[i - 1], message);
      }
      return axis;
    }

    // Values of a [speed][heading][frequency] (or [heading][frequency]) array, in that order.
    void read_grid(const Params& value,
                   bool speed_axis,
                   std::size_t speeds,
                   std::size_t headings,
                   std::size_t frequencies,
                   std::vector<double>& out) {
      static constexpr const char* message =
          "seakeeping RAO amplitude and phase_deg must be [speed][heading][frequency] arrays (or "
          "[heading][frequency] without speed_m_s) of finite numbers";
      const auto items = [&](const Params& node, std::size_t count) -> const Params* {
        require(node.kind == ParamKind::list && node.value.list.size == count, message);
        return node.value.list.data;
      };
      const auto heading_rows = [&](const Params& block) {
        const Params* rows = items(block, headings);
        for (std::size_t h = 0; h < headings; ++h) {
          const Params* cells = items(rows[h], frequencies);
          for (std::size_t f = 0; f < frequencies; ++f) {
            require(cells[f].kind == ParamKind::real || cells[f].kind == ParamKind::integer,
                    message);
            out.push_back(number(cells[f]));
          }
        }
      };
      out.clear();
      if (!speed_axis) {
        heading_rows(value);
        return;
      }
      const Params* blocks = items(value, speeds);
      for (std::size_t s = 0; s < speeds; ++s) heading_rows(blocks[s]);
    }

    // A string field equal to `expected`, or ParamError with message.
    void require_text(const Params& object,
                      std::string_view key,
                      std::string_view expected,
                      const char* message) {
      const Params* value = find(object, key);
      require(value != nullptr && value->kind == ParamKind::string &&
                  equal(value->value.string, expected),
              message);
    }

    // ---- Gauss-Legendre rule and the mode step ----

    // n-point Gauss-Legendre nodes (increasing) and weights on [-1, 1], by Newton's method
    // on the Legendre polynomial P_n.
    void gauss_legendre(int count, std::vector<double>& nodes, std::vector<double>& weights) {
      nodes.assign(count, 0.0);
      weights.assign(count, 0.0);
      for (int i = 0; i < (count + 1) / 2; ++i) {
        double x = std::cos(curf::kPi * (i + 0.75) / (count + 0.5));
        double derivative = 1.0;
        for (int iteration = 0; iteration < 100; ++iteration) {
          double previous = 1.0, current = x;
          for (int order = 2; order <= count; ++order) {
            const double next = ((2 * order - 1) * x * current - (order - 1) * previous) / order;
            previous = current;
            current = next;
          }
          derivative = count * (x * current - previous) / (x * x - 1.0);
          const double step = current / derivative;
          x -= step;
          if (std::abs(step) < 1e-16) break;
        }
        const double weight = 2.0 / ((1.0 - x * x) * derivative * derivative);
        nodes[count - 1 - i] = x;
        nodes[i] = -x;
        weights[i] = weights[count - 1 - i] = weight;
      }
    }

    using Matrix6 = std::array<double, 36>;

    Matrix6 product(const Matrix6& a, const Matrix6& b) {
      Matrix6 out{};
      for (int row = 0; row < 6; ++row)
        for (int k = 0; k < 6; ++k)
          for (int column = 0; column < 6; ++column)
            out[6 * row + column] += a[6 * row + k] * b[6 * k + column];
      return out;
    }

    // exp(A): scaled to a row-sum norm <= 1/4, 24 Taylor terms, then squared back.
    Matrix6 exponential(const Matrix6& a) {
      double norm = 0.0;
      for (int row = 0; row < 6; ++row) {
        double sum = 0.0;
        for (int column = 0; column < 6; ++column) sum += std::abs(a[6 * row + column]);
        norm = std::max(norm, sum);
      }
      int squarings = 0;
      double scale = 1.0;
      while (norm * scale > 0.25) {
        scale *= 0.5;
        ++squarings;
      }
      Matrix6 scaled{}, result{}, term{};
      for (int i = 0; i < 36; ++i) scaled[i] = a[i] * scale;
      for (std::size_t i = 0; i < 6; ++i) result[7 * i] = term[7 * i] = 1.0;
      for (int order = 1; order <= 24; ++order) {
        term = product(term, scaled);
        for (double& value : term) value /= order;
        for (int i = 0; i < 36; ++i) result[i] += term[i];
      }
      for (int i = 0; i < squarings; ++i) result = product(result, result);
      return result;
    }

    // One table step of a mode: x(h) = transition x(0) + forcing (f0, f0', f1, f1') for
    // x = (u, v) and the cubic Hermite forcing between the rows.
    struct ModeStep {
      double transition[2][2];
      double forcing[2][4];
    };

    ModeStep mode_step(double omega, double zeta, double alpha, double beta, double h) {
      // Rows u, v and the forcing's value and first three derivatives at the step start.
      Matrix6 generator{};
      generator[1] = 1.0;
      generator[2] = beta;
      generator[6] = -omega * omega;
      generator[7] = -2.0 * zeta * omega;
      generator[8] = (1.0 - alpha) * omega * omega - 2.0 * zeta * omega * beta;
      generator[6 * 2 + 3] = 1.0;
      generator[6 * 3 + 4] = 1.0;
      generator[6 * 4 + 5] = 1.0;
      for (double& value : generator) value *= h;
      const Matrix6 propagator = exponential(generator);

      // f(0), f'(0), f''(0), f'''(0) of the Hermite cubic in terms of (f0, d0, f1, d1).
      const double h2 = h * h, h3 = h2 * h;
      const double derivatives[4][4] = {{1.0, 0.0, 0.0, 0.0},
                                        {0.0, 1.0, 0.0, 0.0},
                                        {-6.0 / h2, -4.0 / h, 6.0 / h2, -2.0 / h},
                                        {12.0 / h3, 6.0 / h2, -12.0 / h3, 6.0 / h2}};
      ModeStep step{};
      for (int row = 0; row < 2; ++row) {
        for (int column = 0; column < 2; ++column)
          step.transition[row][column] = propagator[6 * row + column];
        for (int column = 0; column < 4; ++column)
          for (int k = 0; k < 4; ++k)
            step.forcing[row][column] += propagator[6 * row + 2 + k] * derivatives[k][column];
      }
      return step;
    }

    // ---- Device scratch ----

    class PrivateStream {
     public:
      PrivateStream() = default;
      PrivateStream(const PrivateStream&) = delete;
      PrivateStream& operator=(const PrivateStream&) = delete;
      ~PrivateStream() {
        if (stream_) cudaStreamDestroy(stream_);
      }
      Status create() {
        return cuda_status(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
      }
      [[nodiscard]] cudaStream_t get() const noexcept { return stream_; }

     private:
      cudaStream_t stream_ = nullptr;
    };

    TensorView host_tensor(void* data, DType dtype, std::int64_t rows, std::int64_t width = 0) {
      TensorView
          view{data, dtype, Device::host, static_cast<std::uint8_t>(width ? 2 : 1), 0, -1, {rows}};
      if (width) view.shape[1] = width;
      return view;
    }

    const ModelInfo kSeakeepingInfo =
        model_info("curf.simulation.platform.seakeeping", "IKinematics");

    // The RAO table packed for the device: the axes, then the values as (real, imaginary).
    std::vector<double> packed_rao_table(const RaoTable& rao) {
      std::vector<double> table_data = rao.frequency_rad_s;
      table_data.insert(table_data.end(), rao.heading_deg.begin(), rao.heading_deg.end());
      table_data.insert(table_data.end(), rao.speed_mps.begin(), rao.speed_mps.end());
      for (const std::complex<double>& value : rao.values) {
        table_data.push_back(value.real());
        table_data.push_back(value.imag());
      }
      return table_data;
    }

    // The hull's waterplane quadrature: Gauss-Legendre weights normalized to sum 1 per axis,
    // the waterplane second moments, and in rule_nodes the length nodes, length weights, beam
    // nodes and beam weights in that order.
    WaterplaneRule waterplane_rule(const SeakeepingHull& hull, std::vector<double>& rule_nodes) {
      std::vector<double> length_nodes, length_weights, beam_nodes, beam_weights;
      gauss_legendre(hull.waterplane_points[0], length_nodes, length_weights);
      gauss_legendre(hull.waterplane_points[1], beam_nodes, beam_weights);
      const auto normalize = [](std::vector<double>& weights) {
        double sum = 0.0;
        for (const double weight : weights) sum += weight;
        for (double& weight : weights) weight /= sum;
      };
      normalize(length_weights);
      normalize(beam_weights);
      WaterplaneRule rule{hull.waterplane,
                          hull.waterplane_points[0],
                          hull.waterplane_points[1],
                          nullptr,
                          0.5 * hull.length_m,
                          0.5 * hull.beam_m,
                          hull.draft_m,
                          1.0,
                          0.0,
                          0.0};
      if (hull.waterplane == WaterplaneShape::rectangle) {
        for (std::size_t n = 0; n < length_nodes.size(); ++n)
          rule.length_second_moment += length_weights[n] * length_nodes[n] * length_nodes[n];
        for (std::size_t m = 0; m < beam_nodes.size(); ++m)
          rule.beam_second_moment += beam_weights[m] * beam_nodes[m] * beam_nodes[m];
      } else {
        double sum = 0.0;
        for (std::size_t n = 0; n < length_nodes.size(); ++n) {
          const double half_chord = std::sqrt(1.0 - length_nodes[n] * length_nodes[n]);
          for (std::size_t m = 0; m < beam_nodes.size(); ++m) {
            const double weight = length_weights[n] * beam_weights[m] * half_chord;
            const double v = half_chord * beam_nodes[m];
            sum += weight;
            rule.length_second_moment += weight * length_nodes[n] * length_nodes[n];
            rule.beam_second_moment += weight * v * v;
          }
        }
        rule.weight_sum = sum;
        rule.length_second_moment /= sum;
        rule.beam_second_moment /= sum;
      }
      for (const std::vector<double>* part :
           {&length_nodes, &length_weights, &beam_nodes, &beam_weights})
        rule_nodes.insert(rule_nodes.end(), part->begin(), part->end());
      return rule;
    }
  }  // namespace

  RaoTable read_rao_table(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    require(file.good(), "seakeeping rao_path cannot be read");
    const std::string source{std::istreambuf_iterator<char>(file),
                             std::istreambuf_iterator<char>()};
    require(!file.bad(), "seakeeping rao_path cannot be read");

    // An RAO table is larger than a configuration: up to 256 MiB of JSON.
    config::Limits limits;
    limits.max_input_bytes = std::size_t{1} << 28;
    limits.max_nodes = std::size_t{1} << 24;
    limits.max_output_bytes = std::size_t{1} << 30;
    config::Document* parsed = nullptr;
    config::Error error{};
    const Status status =
        config::parse_yaml_tree({source.data(), source.size()}, parsed, error, limits);
    require(is_ok(status), "seakeeping RAO file at rao_path is not valid JSON");
    const std::unique_ptr<config::Document, DocumentDeleter> document(parsed);
    const Params& root = config::params(*document);
    require(root.kind == ParamKind::object, "seakeeping RAO file must hold a JSON object");

    require_text(root, "format", "curf.rao", "seakeeping RAO format must be curf.rao");
    const Params* version = find(root, "version");
    require(
        version != nullptr && version->kind == ParamKind::integer && version->value.integer == 1,
        "seakeeping RAO version must be 1");
    require_text(root,
                 "reference",
                 "rotation_center",
                 "seakeeping RAO reference must be rotation_center");
    const Params* convention = find(root, "time_convention");
    constexpr const char* convention_message =
        "seakeeping RAO time_convention must be exp(-i omega t) or exp(+i omega t)";
    require(convention != nullptr && convention->kind == ParamKind::string, convention_message);
    double phase_sign = 1.0;
    if (equal(convention->value.string, "exp(+i omega t)"))
      phase_sign = -1.0;  // the conjugate RAO describes the same motion
    else
      require(equal(convention->value.string, "exp(-i omega t)"), convention_message);

    RaoTable table;
    const Params* frequencies = find(root, "frequency_rad_s");
    constexpr const char* frequency_message =
        "seakeeping RAO frequency_rad_s must be a strictly increasing list of positive numbers";
    require(frequencies != nullptr, frequency_message);
    table.frequency_rad_s = increasing_axis(*frequencies, frequency_message);
    require(table.frequency_rad_s.front() > 0, frequency_message);
    const Params* headings = find(root, "heading_deg");
    constexpr const char* heading_message =
        "seakeeping RAO heading_deg must be strictly increasing and span less than 360 degrees";
    require(headings != nullptr, heading_message);
    table.heading_deg = increasing_axis(*headings, heading_message);
    require(table.heading_deg.back() - table.heading_deg.front() < 360.0, heading_message);
    const Params* speeds = find(root, "speed_m_s");
    const bool speed_axis = speeds != nullptr;
    if (speed_axis) {
      constexpr const char* speed_message =
          "seakeeping RAO speed_m_s must be a strictly increasing list of numbers >= 0";
      table.speed_mps = increasing_axis(*speeds, speed_message);
      require(table.speed_mps.front() >= 0, speed_message);
    } else {
      table.speed_mps = {0.0};
    }

    const std::size_t frequency_count = table.frequency_rad_s.size();
    const std::size_t heading_count = table.heading_deg.size();
    const std::size_t speed_count = table.speed_mps.size();
    const std::size_t cells = frequency_count * heading_count * speed_count;
    table.values.assign(6 * cells, std::complex<double>(0.0, 0.0));
    const Params* dofs = find(root, "dofs");
    constexpr const char* dof_message =
        "seakeeping RAO dofs must map some of surge, sway, heave, roll, pitch and yaw to "
        "{units, amplitude, phase_deg}";
    require(dofs != nullptr && dofs->kind == ParamKind::object && dofs->value.object.size > 0,
            dof_message);
    std::vector<double> amplitude, phase;
    for (std::size_t entry = 0; entry < dofs->value.object.size; ++entry) {
      const ParamEntry& dof = dofs->value.object.data[entry];
      int index = -1;
      for (int candidate = 0; candidate < 6; ++candidate)
        if (equal(dof.name, kDofNames[candidate])) index = candidate;
      require(index >= 0 && dof.value.kind == ParamKind::object, dof_message);
      require_text(dof.value,
                   "units",
                   index < 3 ? "m/m" : "rad/m",
                   "seakeeping RAO units must be m/m for surge, sway and heave and rad/m for "
                   "roll, pitch and yaw");
      const Params* amplitude_value = find(dof.value, "amplitude");
      const Params* phase_value = find(dof.value, "phase_deg");
      require(amplitude_value != nullptr && phase_value != nullptr, dof_message);
      read_grid(*amplitude_value,
                speed_axis,
                speed_count,
                heading_count,
                frequency_count,
                amplitude);
      read_grid(*phase_value, speed_axis, speed_count, heading_count, frequency_count, phase);
      for (std::size_t cell = 0; cell < cells; ++cell) {
        require(amplitude[cell] >= 0, "seakeeping RAO amplitudes must be >= 0");
        table.values[index * cells + cell] =
            std::polar(amplitude[cell], phase_sign * phase[cell] * curf::kPi / 180.0);
      }
    }
    return table;
  }

  SeakeepingMotion::SeakeepingMotion(const Params& params) : id_(positive_entity(params)) {
    if (const Params* method = find(params, "method")) {
      const ParamString name = text(*method);
      require(equal(name, "wave_follower") || equal(name, "rao"),
              "seakeeping method must be wave_follower or rao");
      method_ = equal(name, "rao") ? Method::rao : Method::wave_follower;
    }
    hull_ = read_hull(get(params, "hull"));
    step_s_ = real(params, "step_s", 0.05);
    require(step_s_ > 0, "seakeeping step_s must be positive");
    diagnostics_ = boolean(params, "diagnostics", false);
    const Params* path = find(params, "rao_path");
    if (method_ == Method::rao) {
      require(path != nullptr, "seakeeping method rao needs rao_path");
      rao_ = read_rao_table(path_text(*path));
    } else {
      require(path == nullptr, "seakeeping rao_path applies only to method rao");
    }
  }

  ModelInfo SeakeepingMotion::info() const noexcept { return kSeakeepingInfo; }

  Status SeakeepingMotion::bind(const ModelBindings& bindings) noexcept {
    if (prepared_ || base_) return invalid("seakeeping binds once, before prepare");
    const auto* base = dynamic_cast<const IKinematics*>(bindings.at(0));
    const auto* environment = dynamic_cast<const IEnvironmentModel*>(bindings.at(1));
    const auto* timeline = dynamic_cast<const ITimeline*>(bindings.at(2));
    if (!base || !environment || !timeline)
      return invalid("seakeeping needs base kinematics, a sea and a timeline");
    // No wake feedback on motion: the hull moves on the base sea, never on a layer over it.
    if (dynamic_cast<const IEnvironmentLayer*>(environment) != nullptr) {
      const IEnvironmentModel* root = root_environment(environment);
      const char* root_type = root != nullptr ? root->info().type_name : nullptr;
      try {
        log(LogLevel::error,
            std::string(
                "curf.simulation.platform.seakeeping: the sea is a layer over a base sea; bind "
                "its base sea, ") +
                (root_type != nullptr ? root_type : "unresolved") + ", instead");
      } catch (...) {
        log(LogLevel::error,
            "curf.simulation.platform.seakeeping: the sea is a layer over a base sea");
      }
      return invalid(
          "seakeeping needs a base sea, not a layer over one such as a wake; bind the base sea");
    }
    const auto* waves = dynamic_cast<const IWaveComponents*>(bindings.at(1));
    if (!waves)
      return invalid(
          "seakeeping needs a sea that lists its waves (IWaveComponents), such as "
          "curf.ocean_surface.components");
    TimelineDescription description{};
    const Status status = timeline->describe(description);
    if (!is_ok(status)) return status;
    if (!description.bounded || timeline->total_windows() < 0) return invalid(kOpenEnded);
    base_ = base;
    sea_ = waves;
    environment_ = environment;
    timeline_ = timeline;
    return success();
  }

  Status SeakeepingMotion::table_span(double& first_s, double& last_s) noexcept {
    TimelineDescription description{};
    Status status = timeline_->describe(description);
    if (!is_ok(status)) return status;
    const std::int64_t windows = timeline_->total_windows();
    if (!description.bounded || windows < 0) return invalid(kOpenEnded);
    if (windows < 1 || windows > std::numeric_limits<std::int32_t>::max())
      return invalid("seakeeping needs a timeline with 1 to 2^31 - 1 receive windows");
    const auto count = static_cast<std::int32_t>(windows);
    table_epoch_ = description.collection_epoch;

    return guarded_setup([&]() -> Status {
      double earliest_s = 0.0, latest_s = 0.0;
      status = receive_time_range(*timeline_, description, count, earliest_s, latest_s);
      if (!is_ok(status)) return status;

      // Every transmission heard by the windows (the look-back) and every receive time
      // they cover.
      const double receive_span_s =
          description.domain == Domain::fd_stepped
              ? 0.0
              : std::max(0.0, description.axis0 + description.sample_count * description.axis_step);
      double spinup_s = 0.0;
      if (method_ == Method::wave_follower) {
        const double longest_s =
            *std::max_element(hull_.natural_period_s.begin(), hull_.natural_period_s.end());
        const double least_damping =
            *std::min_element(hull_.damping_ratio.begin(), hull_.damping_ratio.end());
        spinup_s = std::max(kSpinupPeriods, kSpinupDecay / least_damping) * longest_s;
      }
      first_s = earliest_s - std::max(0.0, description.lookback_s) - spinup_s - 2 * step_s_;
      last_s = latest_s + receive_span_s + kTablePadding_s + 2 * step_s_;
      if (!std::isfinite(first_s) || !std::isfinite(last_s))
        return invalid("seakeeping timeline span is not finite");
      return success();
    });
  }

  Status SeakeepingMotion::prepare(const RunContext& run) noexcept {
    if (prepared_) return invalid("seakeeping is already prepared");
    if (!base_ || !sea_ || !timeline_)
      return invalid("seakeeping needs base, sea and timeline bindings");
    Status status = check_run_context(run);
    if (!is_ok(status)) return status;

    double first_s = 0.0, last_s = 0.0;
    status = table_span(first_s, last_s);
    if (!is_ok(status)) return status;
    const double intervals = std::ceil((last_s - first_s) / step_s_);
    if (!(intervals < static_cast<double>(kMaxTableRows)))
      return failure(StatusCode::work_limit,
                     "seakeeping response table exceeds 2^22 rows; increase step_s");
    const std::int64_t row_count =
        std::max<std::int64_t>(2, static_cast<std::int64_t>(intervals) + 1);

    status = guarded_setup([&] { return build_table(first_s, row_count); });
    if (!is_ok(status)) {
      values_.clear();
      rates_.clear();
      return status;
    }
    prepared_ = true;
    return success();
  }

  Status SeakeepingMotion::build_table(double first_s, std::int64_t row_count) {
    const auto rows = static_cast<std::size_t>(row_count);

    // The base pose at every row.
    std::vector<double> times_s(rows), position(3 * rows), velocity(3 * rows), attitude(4 * rows),
        angular(3 * rows);
    for (std::size_t i = 0; i < rows; ++i) times_s[i] = first_s + static_cast<double>(i) * step_s_;
    Status status = base_->pose(table_epoch_,
                                host_tensor(times_s.data(), DType::f64, row_count),
                                host_tensor(position.data(), DType::f64, row_count, 3),
                                host_tensor(velocity.data(), DType::f64, row_count, 3),
                                host_tensor(attitude.data(), DType::f64, row_count, 4),
                                host_tensor(angular.data(), DType::f64, row_count, 3));
    if (!is_ok(status)) return status;

    const Epoch wave_epoch = sea_->wave_epoch();
    std::vector<HullRow> hull_rows(rows);
    for (std::size_t i = 0; i < rows; ++i) {
      const rigid::Quat quaternion{attitude[4 * i],
                                   attitude[4 * i + 1],
                                   attitude[4 * i + 2],
                                   attitude[4 * i + 3]};
      const rigid::Vec3 bow = rigid::rotate(quaternion, {1.0, 0.0, 0.0});
      const double horizontal = std::hypot(bow[0], bow[1]);
      if (!(horizontal > 0.0) || !std::isfinite(horizontal))
        return invalid("seakeeping base attitude has no horizontal heading");
      double heading_rate_deg_s = 0.0, speed_rate_m_s2 = 0.0;
      if (method_ == Method::rao && rao_.heading_deg.size() > 1) {
        const rigid::Vec3 bow_rate =
            rigid::cross({angular[3 * i], angular[3 * i + 1], angular[3 * i + 2]}, bow);
        heading_rate_deg_s =
            (bow[0] / horizontal * bow_rate[1] - bow[1] / horizontal * bow_rate[0]) / horizontal *
            (180.0 / curf::kPi);
      }
      if (method_ == Method::rao && rao_.speed_mps.size() > 1) {
        // The base pose provides velocity. Center the speed difference at this row,
        // with a one-sided difference at the table ends.
        const std::size_t before = i == 0 ? i : i - 1;
        const std::size_t after = i + 1 == rows ? i : i + 1;
        speed_rate_m_s2 = (std::hypot(velocity[3 * after], velocity[3 * after + 1]) -
                           std::hypot(velocity[3 * before], velocity[3 * before + 1])) /
                          (static_cast<double>(after - before) * step_s_);
      }
      hull_rows[i] = {seconds(table_epoch_, wave_epoch, times_s[i]),
                      {position[3 * i], position[3 * i + 1]},
                      {velocity[3 * i], velocity[3 * i + 1]},
                      {bow[0] / horizontal, bow[1] / horizontal},
                      heading_rate_deg_s,
                      speed_rate_m_s2};
    }

    // The sea's waves. The wave follower drops those its Smith factors erase; the RAO
    // method keeps those at or below the table's top frequency (the RAO is 0 above it).
    const double top_frequency_rad_s = method_ == Method::rao ? rao_.frequency_rad_s.back() : 0.0;
    const double band_frequency_rad_s = kRaoBandFrequencyFactor * top_frequency_rad_s;
    const SpectralBand band{
        0.0,
        method_ == Method::wave_follower
            ? kSmithCutoffExponent / hull_.draft_m
            : band_frequency_rad_s * band_frequency_rad_s / curf::kStandardGravity};
    std::int64_t component_count = 0;
    status = sea_->wave_components(band, nullptr, 0, component_count);
    if (!is_ok(status)) return status;
    std::vector<WaveComponent> components(static_cast<std::size_t>(component_count));
    status = sea_->wave_components(band, components.data(), component_count, component_count);
    if (!is_ok(status)) return status;
    std::vector<SeaWave> waves;
    waves.reserve(components.size());
    for (const WaveComponent& component : components) {
      if (method_ == Method::rao && component.omega_rad_s > top_frequency_rad_s) continue;
      waves.push_back({{component.k_rad_m[0], component.k_rad_m[1]},
                       std::hypot(component.k_rad_m[0], component.k_rad_m[1]),
                       component.omega_rad_s,
                       {component.amplitude_m.real(), component.amplitude_m.imag()}});
    }
    const auto wave_count = static_cast<std::int64_t>(waves.size());

    // On a straight course (heading and velocity the same at every row) each wave's
    // coefficients are computed once instead of at every row.
    bool straight_course = true;
    for (const HullRow& row : hull_rows)
      straight_course = straight_course && row.heading[0] == hull_rows[0].heading[0] &&
                        row.heading[1] == hull_rows[0].heading[1] &&
                        row.velocity_mps[0] == hull_rows[0].velocity_mps[0] &&
                        row.velocity_mps[1] == hull_rows[0].velocity_mps[1] &&
                        row.heading_rate_deg_s == 0.0;

    // The waterplane rule and the modes.
    std::vector<double> rule_nodes;
    WaterplaneRule rule = waterplane_rule(hull_, rule_nodes);
    HullModes modes{};
    for (int mode = 0; mode < 3; ++mode) {
      modes.omega_rad_s[mode] = 2 * curf::kPi / hull_.natural_period_s[mode];
      modes.damping[mode] = hull_.damping_ratio[mode];
    }
    modes.added_mass_fraction = kHeaveAddedMassFraction;

    // The sea under the hull on the device, copied to the host once.
    const HullResponse response =
        method_ == Method::rao ? HullResponse::rao : HullResponse::forcing;
    const int channels = response_channels(response);
    std::vector<double> sums(rows * 2 * channels, 0.0), steady(6, 0.0);
    if (!waves.empty()) {
      PrivateStream stream;
      DeviceBuffer device_waves, device_rows, device_rule, device_table, device_sums, device_steady,
          device_coefficients;
      std::vector<double> table_data;
      RaoTableView table{};
      status = stream.create();
      if (is_ok(status)) status = queue_upload(waves, device_waves, stream.get());
      if (is_ok(status)) status = queue_upload(hull_rows, device_rows, stream.get());
      if (is_ok(status)) status = queue_upload(rule_nodes, device_rule, stream.get());
      if (is_ok(status) && method_ == Method::rao) {
        table_data = packed_rao_table(rao_);
        status = queue_upload(table_data, device_table, stream.get());
        table.frequency_count = static_cast<std::int32_t>(rao_.frequency_rad_s.size());
        table.heading_count = static_cast<std::int32_t>(rao_.heading_deg.size());
        table.speed_count = static_cast<std::int32_t>(rao_.speed_mps.size());
        table.frequency_rad_s = device_table.as<double>();
        table.heading_deg = table.frequency_rad_s + table.frequency_count;
        table.speed_mps = table.heading_deg + table.heading_count;
        table.values = table.speed_mps + table.speed_count;
      }
      rule.nodes = device_rule.as<double>();
      if (is_ok(status)) status = device_sums.allocate(sums.size() * sizeof(double));
      if (is_ok(status)) status = device_steady.allocate(steady.size() * sizeof(double));
      if (is_ok(status) && straight_course)
        status = device_coefficients.allocate(static_cast<std::size_t>(wave_count) * 2 * channels *
                                              sizeof(double));
      const double nyquist_rad_s = curf::kPi / step_s_;
      if (is_ok(status))
        status = launch_hull_response(response,
                                      device_waves.as<SeaWave>(),
                                      wave_count,
                                      device_rows.as<HullRow>(),
                                      row_count,
                                      rule,
                                      modes,
                                      table,
                                      nyquist_rad_s,
                                      device_coefficients.as<double>(),
                                      device_sums.as<double>(),
                                      stream.get());
      if (is_ok(status) && response == HullResponse::forcing)
        status = launch_hull_response(HullResponse::steady,
                                      device_waves.as<SeaWave>(),
                                      wave_count,
                                      device_rows.as<HullRow>(),
                                      1,
                                      rule,
                                      modes,
                                      table,
                                      nyquist_rad_s,
                                      nullptr,
                                      device_steady.as<double>(),
                                      stream.get());
      if (is_ok(status))
        status = cuda_status(cudaMemcpyAsync(sums.data(),
                                             device_sums.data(),
                                             sums.size() * sizeof(double),
                                             cudaMemcpyDeviceToHost,
                                             stream.get()));
      if (is_ok(status) && response == HullResponse::forcing)
        status = cuda_status(cudaMemcpyAsync(steady.data(),
                                             device_steady.data(),
                                             steady.size() * sizeof(double),
                                             cudaMemcpyDeviceToHost,
                                             stream.get()));
      // Wait even after a failed launch or copy, but report the first error.
      if (stream.get()) {
        const Status completion = cuda_status(cudaStreamSynchronize(stream.get()));
        if (is_ok(status)) status = completion;
      }
      if (!is_ok(status)) return status;
    }

    // The response table.
    values_.assign(rows, std::array<double, 6>{});
    rates_.assign(rows, std::array<double, 6>{});
    if (response == HullResponse::rao) {
      for (std::size_t i = 0; i < rows; ++i)
        for (int dof = 0; dof < 6; ++dof) {
          values_[i][dof] = sums[12 * i + dof];
          rates_[i][dof] = sums[12 * i + 6 + dof];
        }
    } else {
      // Heave, roll and pitch from the steady state at the first row.
      for (int mode = 0; mode < 3; ++mode) {
        const double omega = modes.omega_rad_s[mode], zeta = modes.damping[mode];
        const double alpha = mode == 0 ? kHeaveAddedMassFraction : 0.0;
        const double beta = (1.0 - alpha) * 2.0 * zeta * omega * (mode == 0 ? 1.0 : 0.0);
        const ModeStep step = mode_step(omega, zeta, alpha, beta, step_s_);
        const auto force = [&](std::size_t row) { return sums[6 * row + mode]; };
        const auto force_rate = [&](std::size_t row) { return sums[6 * row + 3 + mode]; };
        double u = steady[mode] - alpha * force(0);
        double v = steady[3 + mode] - beta * force(0) - alpha * force_rate(0);
        for (std::size_t i = 0; i < rows; ++i) {
          values_[i][2 + mode] = u + alpha * force(i);
          rates_[i][2 + mode] = v + beta * force(i) + alpha * force_rate(i);
          if (i + 1 == rows) break;
          const double inputs[4] = {force(i), force_rate(i), force(i + 1), force_rate(i + 1)};
          double next[2] = {0.0, 0.0};
          for (int r = 0; r < 2; ++r) {
            next[r] = step.transition[r][0] * u + step.transition[r][1] * v;
            for (int k = 0; k < 4; ++k) next[r] += step.forcing[r][k] * inputs[k];
          }
          u = next[0];
          v = next[1];
        }
      }
    }
    for (std::size_t i = 0; i < rows; ++i)
      for (int dof = 0; dof < 6; ++dof)
        if (!std::isfinite(values_[i][dof]) || !std::isfinite(rates_[i][dof]))
          return invalid("seakeeping response is not finite");
    table_start_s_ = first_s;

    if (diagnostics_) {
      std::array<double, 6> peak{};
      for (const std::array<double, 6>& row : values_)
        for (int dof = 0; dof < 6; ++dof) peak[dof] = std::max(peak[dof], std::abs(row[dof]));
      char line[512];
      std::snprintf(
          line,
          sizeof(line),
          "curf.simulation.platform.seakeeping diagnostics: entity %llu, method %s, %lld waves, "
          "%lld rows at %.6g s from %.6f s, peak |heave| %.6g m, |roll| %.6g rad, "
          "|pitch| %.6g rad, |surge| %.6g m, |sway| %.6g m, |yaw| %.6g rad",
          static_cast<unsigned long long>(id_),
          method_ == Method::rao ? "rao" : "wave_follower",
          static_cast<long long>(wave_count),
          static_cast<long long>(row_count),
          step_s_,
          first_s,
          peak[2],
          peak[3],
          peak[4],
          peak[0],
          peak[1],
          peak[5]);
      log(LogLevel::info, line);
    }
    return success();
  }

  Status SeakeepingMotion::pose(Epoch epoch,
                                const TensorView& time,
                                TensorView position,
                                TensorView velocity,
                                TensorView attitude,
                                TensorView angular_velocity) const noexcept {
    if (!prepared_) return invalid("seakeeping is not prepared");
    const Status status = pose_views(time, position, velocity, attitude, angular_velocity);
    if (!is_ok(status)) return status;
    const double* query_s = host_data<double>(time);
    for (std::int64_t i = 0; i < time.shape[0]; ++i)
      if (!std::isfinite(query_s[i])) return invalid("kinematics time must be finite");

    const std::int64_t last_row = static_cast<std::int64_t>(values_.size()) - 1;
    return pose_on_base(
        *base_,
        epoch,
        time,
        position,
        velocity,
        attitude,
        angular_velocity,
        [&](std::int64_t row, const RigidPose& base, RigidPose& out) noexcept {
          // Cubic Hermite on the bracketing rows: values to O(h^4), rates to O(h^3).
          const double offset =
              (seconds(epoch, table_epoch_, query_s[row]) - table_start_s_) / step_s_;
          if (!(offset >= 0.0 && offset <= static_cast<double>(last_row)))
            return invalid("seakeeping pose time is outside the prepared run span");
          const std::int64_t lower =
              std::min(static_cast<std::int64_t>(std::floor(offset)), last_row - 1);
          const double s = offset - static_cast<double>(lower);
          const double s2 = s * s, s3 = s2 * s;
          const double h00 = 2 * s3 - 3 * s2 + 1, h10 = s3 - 2 * s2 + s, h01 = -2 * s3 + 3 * s2,
                       h11 = s3 - s2;
          const double d00 = 6 * s2 - 6 * s, d10 = 3 * s2 - 4 * s + 1, d11 = 3 * s2 - 2 * s;
          const std::array<double, 6>& q0 = values_[lower];
          const std::array<double, 6>& q1 = values_[lower + 1];
          const std::array<double, 6>& r0 = rates_[lower];
          const std::array<double, 6>& r1 = rates_[lower + 1];
          std::array<double, 6> value{}, rate{};
          for (int dof = 0; dof < 6; ++dof) {
            value[dof] =
                h00 * q0[dof] + h10 * step_s_ * r0[dof] + h01 * q1[dof] + h11 * step_s_ * r1[dof];
            rate[dof] = d00 * (q0[dof] - q1[dof]) / step_s_ + d10 * r0[dof] + d11 * r1[dof];
          }
          out = OscillationLaw::compose(value, rate, base);
          return finite(out) ? success() : invalid("seakeeping pose overflows");
        });
  }

  Status register_seakeeping_model(Registry& registry) noexcept {
    ModelRegistration registration{kSeakeepingInfo,
                                   &kModelSchema,
                                   {nullptr,
                                    [](void*, const Params& params, IModel*& out) noexcept {
                                      out = nullptr;
                                      config::Error error{};
                                      const Status status =
                                          config::validate_params(kModelSchema, params, error);
                                      if (!is_ok(status)) return status;
                                      return create_model<SeakeepingMotion>(out, params);
                                    },
                                    delete_model},
                                   {}};
    registration.models = SeakeepingMotion::kSlots;
    registration.model_count = static_cast<std::int32_t>(std::size(SeakeepingMotion::kSlots));
    return registry.add_model(registration);
  }
}  // namespace curf::scene::detail
