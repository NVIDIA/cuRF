// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Forward-scatter RCS (docs/explanation/simulation/physics/bistatic.md).
 *
 * - law: bistatic_angle, airy_power and forward_scatter_rcs
 *   (include/curf/simulation/scene/forward_scatter.hpp) against an independent
 *   closed form: J1 from Bessel's integral (1 / 2 pi) int cos(t - x sin t) dt
 *   by the 4096-point trapezoid rule in long double (spectrally exact for a
 *   periodic integrand; the aliasing error is J_4095(x), nil for x < 1000),
 *   itself checked against four 25-digit values of J1. bessel_j1 and airy_power
 *   equal it within 1e-15 absolute at x = 0.01, 0.5, 0.999, 1, 1.001, 24.99,
 *   25, 25.01, 100 and 1000 (each branch and both switch points). At 10 GHz and A = 2
 *   m^2, beta = 0, 90, 170, 178, 179.5 and 180 deg and sigma_mono = 10 m^2:
 *   F and mean sigma within relative 1e-9 (every F here exceeds 1e-12); the
 *   angle within 1e-15 rad of beta and exactly 0 for equal looks; sigma_FS
 *   5.59e4 m^2 (to three digits), the first null at 1.31 deg and half power
 *   at 0.55 deg (bisection on the production F, to the stated digits).
 * - model_host: through the registry, curf.simulation.rcs.swerling
 *   (seed 42) bound as base of curf.simulation.rcs.forward_scatter with targets
 *   1 (A = 2) and 3 (A = 0.5): unlisted targets equal the base bitwise; a
 *   Swerling-0 target's realized sigma is the law's mean exactly; for
 *   Swerling 1, 2 and 4 realized / mean equals base(sigma_mono) / sigma_mono
 *   within 1 ulp, and for sigma_mono = 0 the base's unit-nominal draw.
 * - model_device: sample_device on a [7 transmissions, 6 targets] grid
 *   of random geometry equals the host sample: unlisted targets as the
 *   Swerling device test (2 ulp, exact for fixed RCS), listed ones within
 *   relative 1e-12 of max(host, 1e-9 sigma_FS) (device cosine and sine);
 *   and the device path queues no host sync (a capturable stream).
 * - params: the model refuses a missing or empty targets list, a
 *   missing, negative or duplicate target id, a missing, zero, negative or
 *   nonfinite silhouette_area_m2, an unknown key and a missing base binding.
 *
 * Usage: curf_forward_scatter_test law|model_host|model_device|params
 */
#include <cuda_runtime_api.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <curf/core/constants.hpp>
#include <curf/simulation/interfaces.hpp>
#include <curf/simulation/scene/forward_scatter.hpp>
#include <curf/simulator/config/params.hpp>
#include <curf/simulator/config/schema.hpp>
#include <curf/simulator/runtime/registry.hpp>
#include <curf/simulator/runtime/stage_io.hpp>
#include <curf/simulator/scene/models.hpp>
#include <functional>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
  using namespace curf;
  constexpr long double kPi = 3.141592653589793238462643383279502884L;

  void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
  }
  void ok(Status status, const std::string& what) {
    require(is_ok(status), what + ": " + (status.message ? status.message : ""));
  }

  // J1(x) by Bessel's integral over one period, trapezoid rule, long double.
  long double reference_j1(long double x) {
    constexpr int points = 4096;
    long double sum = 0;
    for (int j = 0; j < points; ++j) {
      const long double t = 2 * kPi * j / points;
      sum += cosl(t - x * sinl(t));
    }
    return sum / points;
  }

  long double reference_airy(long double x) {
    // At beta=180 deg, extended-precision pi can leave a tiny nonzero x.
    // The quadrature has absolute cancellation error there; dividing by x
    // magnifies it. The analytic series has omitted amplitude term
    // -x^6/9216, below 1.1e-52 for |x|<1e-8, without relaxing the check.
    if (fabsl(x) < 1e-8L) {
      const long double x2 = x * x;
      const long double amplitude = 1 - x2 / 8 + x2 * x2 / 192;
      return amplitude * amplitude;
    }
    const long double amplitude = 2 * reference_j1(x) / x;
    return amplitude * amplitude;
  }

  double relative(double value, long double reference) {
    return static_cast<double>(fabsl(value - reference) / fabsl(reference));
  }

  int law() {
    // The reference J1 against tabulated 25-digit values.
    const std::pair<long double, long double> table[] = {{1.0L, 0.4400505857449335159596822L},
                                                         {5.0L, -0.3275791375914652220377343L},
                                                         {30.0L, -0.1187510626166229365202343L},
                                                         {100.0L, -0.07714535201411215803268550L}};
    for (const auto& [x, value] : table)
      require(fabsl(reference_j1(x) - value) < 1e-17L, "reference J1 differs from its table");
    // Every branch of bessel_j1 (series, Miller, Hankel) and both switch points.
    for (const double x : {0.01, 0.5, 0.999, 1.0, 1.001, 24.99, 25.0, 25.01, 100.0, 1000.0}) {
      const long double j1 = reference_j1(x);
      const double j1_error = static_cast<double>(fabsl(scene::bessel_j1(x) - j1));
      const double f_error = static_cast<double>(fabsl(scene::airy_power(x) - reference_airy(x)));
      std::printf("x %8.3f: |J1 error| %.1e, |F error| %.1e\n", x, j1_error, f_error);
      require(j1_error <= 1e-15, "J1 at x = " + std::to_string(x));
      require(f_error <= 1e-15, "F at x = " + std::to_string(x));
      require(scene::bessel_j1(-x) == -scene::bessel_j1(x), "J1 is odd");
    }

    const double wavelength = kSpeedOfLight / 1e10, area = 2.0, monostatic = 10.0;
    const long double peak_reference =
        4 * kPi * area * area / ((long double)wavelength * wavelength);
    const long double scale = 2 * kPi / wavelength * sqrtl(area / kPi);  // k a
    const double peak = scene::forward_scatter_peak_sqm(area, wavelength);
    require(relative(peak, peak_reference) <= 1e-12, "sigma_FS differs from 4 pi A^2 / lambda^2");
    require(std::round(peak / 1e2) == 559, "sigma_FS is not 5.59e4 m^2");

    for (const double degrees : {0.0, 90.0, 170.0, 178.0, 179.5, 180.0}) {
      const long double beta = degrees * kPi / 180;
      const double tx[3] = {1, 0, 0};
      const double rx[3] = {static_cast<double>(cosl(beta)), static_cast<double>(sinl(beta)), 0};
      const double angle = scene::bistatic_angle(tx, rx);
      require(fabsl(angle - beta) <= 1e-15L, "bistatic angle at " + std::to_string(degrees));
      const long double x_reference = scale * (kPi - beta);
      const long double f_reference = reference_airy(x_reference);
      require(f_reference > 1e-12L, "every tested F exceeds 1e-12");
      const double x = scene::forward_scatter_argument(area, wavelength, static_cast<double>(beta));
      const double f = scene::airy_power(x);
      const double mean = scene::forward_scatter_rcs(monostatic, area, wavelength, tx, rx);
      const long double mean_reference = monostatic + peak_reference * f_reference;
      std::printf("beta %6.1f deg: x %.6f F %.12e (rel %.1e) mean %.6f m^2 (rel %.1e)\n",
                  degrees,
                  x,
                  f,
                  relative(f, f_reference),
                  mean,
                  relative(mean, mean_reference));
      require(relative(f, f_reference) <= 1e-9, "F at " + std::to_string(degrees));
      require(relative(mean, mean_reference) <= 1e-9, "mean sigma at " + std::to_string(degrees));
    }
    const double same[3] = {0.3, -0.4, 0.5};
    require(scene::bistatic_angle(same, same) == 0, "equal looks give beta = 0 exactly");
    require(scene::airy_power(0) == 1, "F(0) = 1");

    // The first null and the half-power angle off the forward direction.
    const auto f_at = [&](double theta_deg) {
      return scene::airy_power(
          scene::forward_scatter_argument(area, wavelength, kPi - theta_deg * kPi / 180));
    };
    const auto bisect = [&](double low, double high, const std::function<bool(double)>& above) {
      for (int i = 0; i < 200; ++i) {
        const double middle = (low + high) / 2;
        (above(middle) ? low : high) = middle;
      }
      return (low + high) / 2;
    };
    const double null = bisect(1.0, 1.6, [&](double t) {
      const double x = scene::forward_scatter_argument(area, wavelength, kPi - t * kPi / 180);
      return scene::bessel_j1(x) > 0;
    });
    const double half = bisect(0.1, 1.0, [&](double t) { return f_at(t) > 0.5; });
    std::printf("sigma_FS %.1f m^2, first null %.4f deg, half power %.4f deg\n", peak, null, half);
    require(std::round(null * 100) == 131, "first null is not at 1.31 deg");
    require(std::round(half * 100) == 55, "half power is not at 0.55 deg");
    return 0;
  }

  // A registry with the simulation types; models from YAML params.
  class Models {
   public:
    Models() { ok(scene::register_types(registry_), "register simulation types"); }
    ~Models() {
      for (config::Document* document : documents_) config::destroy_document(document);
    }

    Status create(const char* type,
                  const std::string& yaml,
                  ModelObject& out,
                  std::string& message) {
      RegisteredType registered{};
      ok(registry_.find(type, registered), type);
      config::Document* tree = nullptr;
      config::Error error{};
      Status status = config::parse_yaml_tree(param_string(yaml), tree, error);
      if (!is_ok(status)) {
        message = error.message;
        return status;
      }
      documents_.push_back(tree);
      config::Document* normalized = nullptr;
      status = config::normalize_authored_params(*registered.schema,
                                                 config::params(*tree),
                                                 normalized,
                                                 error);
      if (!is_ok(status)) {
        message = std::string(error.path) + ": " + error.message;
        return status;
      }
      documents_.push_back(normalized);
      status = registry_.create_model(type, config::params(*normalized), out);
      if (!is_ok(status)) message = status.message ? status.message : "";
      return status;
    }

   private:
    Registry registry_;
    std::vector<config::Document*> documents_;
  };

  constexpr char kTargets[] =
      "targets: [{id: 1, silhouette_area_m2: 2.0}, {id: 3, silhouette_area_m2: 0.5}]";

  // Swerling (seed 42) bound as the base of forward scatter, both prepared.
  struct Pair {
    Models models;
    ModelObject base{}, forward{};
    const IRcsModel* swerling = nullptr;
    const IRcsModel* lobe = nullptr;

    Pair() {
      std::string message;
      ok(models.create("curf.simulation.rcs.swerling", "seed: 42", base, message), message);
      ok(models.create("curf.simulation.rcs.forward_scatter", kTargets, forward, message), message);
      const ModelBinding binding{0, base.object};
      ModelBindings bindings{};
      bindings.data = &binding;
      bindings.count = 1;
      ok(dynamic_cast<IModelBinder&>(*forward.object).bind(bindings), "bind base");
      const RunContext run{};
      ok(base.object->prepare(run), "prepare base");
      ok(forward.object->prepare(run), "prepare forward scatter");
      swerling = dynamic_cast<const IRcsModel*>(base.object);
      lobe = dynamic_cast<const IRcsModel*>(forward.object);
    }
    ~Pair() {
      destroy_model(forward);
      destroy_model(base);
    }
  };

  // Queries for targets 1..4 at random geometry: targets 1 and 3 are listed.
  std::vector<RcsQuery> queries(std::mt19937_64& random, std::size_t count) {
    std::uniform_real_distribution<double> unit(-1, 1);
    const std::uint32_t models[] = {0, 1, 2, 4};
    const double nominal[] = {10, 3, 0, 7};
    std::vector<RcsQuery> out;
    for (std::size_t i = 0; i < count; ++i) {
      RcsQuery query{};
      query.target_id = 1 + i % 4;
      query.coherence_id = 5;
      query.transmission_id = static_cast<std::int64_t>(i / 4 + 11);
      query.fluctuation_model = models[(i / 4) % 4];
      query.nominal_rcs_sqm = nominal[i % 4];
      double tx[3], rx[3], tx_norm = 0, rx_norm = 0;
      for (int j = 0; j < 3; ++j) {
        tx[j] = unit(random);
        rx[j] = unit(random);
        tx_norm += tx[j] * tx[j];
        rx_norm += rx[j] * rx[j];
      }
      // Every other query is nearly forward, inside the lobe.
      if (i % 2) {
        for (int j = 0; j < 3; ++j) rx[j] = -tx[j] + 0.01 * rx[j];
        rx_norm = 0;
        for (int j = 0; j < 3; ++j) rx_norm += rx[j] * rx[j];
      }
      for (int j = 0; j < 3; ++j) {
        query.tx_look[j] = tx[j] / std::sqrt(tx_norm);
        query.rx_look[j] = rx[j] / std::sqrt(rx_norm);
      }
      query.wavelength_m = kSpeedOfLight / 1e10;
      out.push_back(query);
    }
    return out;
  }

  double area_of(std::uint64_t id) { return id == 1 ? 2.0 : id == 3 ? 0.5 : 0.0; }

  bool within_ulp(double a, double b, int ulps) {
    double x = a;
    for (int i = 0; i < ulps; ++i) x = std::nextafter(x, b);
    return x == b;
  }

  int model_host() {
    Pair pair;
    std::mt19937_64 random(7);
    const std::vector<RcsQuery> batch = queries(random, 64);
    std::vector<double> base(batch.size()), realized(batch.size());
    ok(pair.swerling->sample(batch, base), "base sample");
    ok(pair.lobe->sample(batch, realized), "forward-scatter sample");
    int listed = 0;
    for (std::size_t i = 0; i < batch.size(); ++i) {
      const RcsQuery& query = batch[i];
      const double area = area_of(query.target_id);
      if (!area) {
        require(realized[i] == base[i], "an unlisted target is not the base value bitwise");
        continue;
      }
      ++listed;
      const double mean = scene::forward_scatter_rcs(query.nominal_rcs_sqm,
                                                     area,
                                                     query.wavelength_m,
                                                     query.tx_look.data(),
                                                     query.rx_look.data());
      double ratio = 0;
      if (query.nominal_rcs_sqm > 0) {
        ratio = base[i] / query.nominal_rcs_sqm;
      } else {
        RcsQuery unit = query;
        unit.nominal_rcs_sqm = 1;
        double draw = 0;
        ok(pair.swerling->sample(std::span(&unit, 1), std::span(&draw, 1)), "unit draw");
        ratio = draw;
      }
      if (query.fluctuation_model == 0) {
        require(realized[i] == mean, "a Swerling-0 target's realized sigma is the mean");
        continue;
      }
      require(within_ulp(realized[i] / mean, ratio, 1),
              "realized / mean differs from the base's realized / nominal by over 1 ulp");
    }
    require(listed == 32, "half the queries are listed");
    std::printf("model_host: %d listed and %zu unlisted queries checked\n",
                listed,
                batch.size() - listed);
    return 0;
  }

  template <class T>
  T* device_copy(const std::vector<T>& host) {
    T* device = nullptr;
    require(cudaMalloc(reinterpret_cast<void**>(&device), host.size() * sizeof(T)) == cudaSuccess,
            "cudaMalloc");
    require(cudaMemcpy(device, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice) ==
                cudaSuccess,
            "upload");
    return device;
  }

  TensorView view(void* data, std::initializer_list<std::int64_t> shape, DType dtype) {
    TensorView out{data, dtype, Device::cuda, static_cast<std::uint8_t>(shape.size()), 0, 0, {}};
    std::size_t i = 0;
    for (const std::int64_t extent : shape) out.shape[i++] = extent;
    return out;
  }

  int model_device() {
    Pair pair;
    std::mt19937_64 random(11);
    constexpr std::size_t times = 7, count = 6;
    // Target rows: IDs 1..4 then 1 and 3 again with other nominals.
    std::vector<RcsQuery> targets = queries(random, count);
    targets[4].nominal_rcs_sqm = 0;
    targets[4].fluctuation_model = 2;
    targets[5].fluctuation_model = 1;
    const std::vector<std::int64_t> transmissions = {0, 3, 4, 9, 17, 18, 40};
    std::vector<double> tx_look(times * count * 3), rx_look(times * count * 3), wavelength(times);
    std::vector<double> expected(times * count);
    std::uniform_real_distribution<double> carrier(9e9, 11e9);
    for (std::size_t t = 0; t < times; ++t) {
      wavelength[t] = kSpeedOfLight / carrier(random);
      const std::vector<RcsQuery> geometry = queries(random, count);
      for (std::size_t i = 0; i < count; ++i) {
        RcsQuery query = targets[i];
        query.transmission_id = transmissions[t];
        query.tx_look = geometry[i].tx_look;
        query.rx_look = geometry[i].rx_look;
        query.wavelength_m = wavelength[t];
        for (int j = 0; j < 3; ++j) {
          tx_look[3 * (t * count + i) + j] = query.tx_look[j];
          rx_look[3 * (t * count + i) + j] = query.rx_look[j];
        }
        ok(pair.lobe->sample(std::span(&query, 1), std::span(&expected[t * count + i], 1)),
           "host sample");
      }
    }
    double* d_tx = device_copy(tx_look);
    double* d_rx = device_copy(rx_look);
    double* d_wavelength = device_copy(wavelength);
    double* d_rcs = nullptr;
    std::byte* d_workspace = nullptr;
    const std::size_t bytes = pair.lobe->sample_workspace_bytes(count, times);
    require(
        cudaMalloc(reinterpret_cast<void**>(&d_rcs), times * count * sizeof(double)) == cudaSuccess,
        "cudaMalloc");
    require(cudaMalloc(reinterpret_cast<void**>(&d_workspace), bytes) == cudaSuccess, "cudaMalloc");
    const RcsGeometry geometry{view(d_tx, {times, count, 3}, DType::f64),
                               view(d_rx, {times, count, 3}, DType::f64),
                               view(d_wavelength, {times}, DType::f64)};
    cudaStream_t stream = nullptr;
    require(cudaStreamCreate(&stream) == cudaSuccess, "stream");
    ExecCtx ctx{};
    ctx.stream = stream;
    ctx.workspace = view(d_workspace, {static_cast<std::int64_t>(bytes)}, DType::u8);
    // A capturing stream refuses any host synchronization queued on it.
    cudaGraph_t graph = nullptr;
    require(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess,
            "begin capture");
    const Status sampled = pair.lobe->sample_device(targets,
                                                    transmissions,
                                                    geometry,
                                                    view(d_rcs, {times, count}, DType::f64),
                                                    ctx);
    require(cudaStreamEndCapture(stream, &graph) == cudaSuccess, "the device path syncs");
    ok(sampled, "sample_device");
    cudaGraphExec_t exec = nullptr;
    require(cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess, "instantiate");
    require(cudaGraphLaunch(exec, stream) == cudaSuccess, "launch");
    require(cudaStreamSynchronize(stream) == cudaSuccess, "sync");
    std::vector<double> measured(times * count);
    require(cudaMemcpy(measured.data(),
                       d_rcs,
                       measured.size() * sizeof(double),
                       cudaMemcpyDeviceToHost) == cudaSuccess,
            "download");
    double worst = 0;
    for (std::size_t t = 0; t < times; ++t)
      for (std::size_t i = 0; i < count; ++i) {
        const std::size_t row = t * count + i;
        const double area = area_of(targets[i].target_id);
        if (!area) {
          const bool exact = !targets[i].fluctuation_model || !targets[i].nominal_rcs_sqm;
          require(
              exact ? measured[row] == expected[row] : within_ulp(measured[row], expected[row], 2),
              "an unlisted device draw differs from the host");
          continue;
        }
        const double floor = 1e-9 * scene::forward_scatter_peak_sqm(area, wavelength[t]);
        const double error =
            std::fabs(measured[row] - expected[row]) / std::max(std::fabs(expected[row]), floor);
        worst = std::max(worst, error);
        require(error <= 1e-12, "a listed device draw differs from the host");
      }
    std::printf("model_device: worst listed relative difference %.2e\n", worst);
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
    for (void* pointer : {static_cast<void*>(d_tx),
                          static_cast<void*>(d_rx),
                          static_cast<void*>(d_wavelength),
                          static_cast<void*>(d_rcs),
                          static_cast<void*>(d_workspace)})
      cudaFree(pointer);
    return 0;
  }

  int params() {
    Models models;
    const auto refused = [&](const std::string& yaml, const std::string& expected) {
      ModelObject out{};
      std::string message;
      const Status status =
          models.create("curf.simulation.rcs.forward_scatter", yaml, out, message);
      if (is_ok(status)) destroy_model(out);
      require(!is_ok(status), "accepted: " + yaml);
      require(message.find(expected) != std::string::npos,
              "for " + yaml + " expected '" + expected + "', got '" + message + "'");
    };
    refused("{}", "$.targets: required field is missing");
    refused("targets: []", "$.targets: list length outside bounds");
    refused("targets: [{silhouette_area_m2: 1}]", "$.targets[0].id: required field is missing");
    refused("targets: [{id: -1, silhouette_area_m2: 1}]", "$.targets[0].id: value below minimum");
    refused("targets: [{id: 1.5, silhouette_area_m2: 1}]", "$.targets[0].id");
    refused("targets: [{id: 4, silhouette_area_m2: 1}, {id: 4, silhouette_area_m2: 2}]",
            "forward_scatter target ids must be unique");
    refused("targets: [{id: 1}]", "$.targets[0].silhouette_area_m2: required field is missing");
    refused("targets: [{id: 1, silhouette_area_m2: 0}]",
            "$.targets[0].silhouette_area_m2: value must be greater than the minimum");
    refused("targets: [{id: 1, silhouette_area_m2: -2}]",
            "$.targets[0].silhouette_area_m2: value below minimum");
    refused("targets: [{id: 1, silhouette_area_m2: .inf}]", "$.targets[0].silhouette_area_m2");
    refused("targets: [{id: 1, silhouette_area_m2: 1, radius_m: 2}]",
            "$.targets[0].radius_m: unknown YAML key");
    refused("targets: {'1': {silhouette_area_m2: 1}}", "$.targets");
    refused("targets: [{id: 1, silhouette_area_m2: 1}]\nbase: 2", "$.base: unknown YAML key");

    // A forward-scatter model needs its base before prepare.
    ModelObject lone{};
    std::string message;
    ok(models.create("curf.simulation.rcs.forward_scatter", kTargets, lone, message), message);
    const RunContext run{};
    const Status unbound = lone.object->prepare(run);
    destroy_model(lone);
    require(!is_ok(unbound) && std::string(unbound.message) == "forward_scatter has no base",
            "prepare without a base binding is refused");
    std::printf("params: refusals checked\n");
    return 0;
  }
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: %s law|model_host|model_device|params\n", argv[0]);
    return 2;
  }
  try {
    if (!std::strcmp(argv[1], "law")) return law();
    if (!std::strcmp(argv[1], "model_host")) return model_host();
    if (!std::strcmp(argv[1], "model_device")) return model_device();
    if (!std::strcmp(argv[1], "params")) return params();
  } catch (const std::exception& error) {
    std::fprintf(stderr, "FAIL: %s\n", error.what());
    return 1;
  }
  std::fprintf(stderr, "unknown check %s\n", argv[1]);
  return 2;
}
