// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// GPU checks of the sigma0 tables curf::terrain::Sigma0Tables
// (src/simulator/plugins/terrain/physics; terrain.physics.*):
//   download_layout        the host copy's layout and node values against the FP64 reference, and
//                          lookups at the nodes;
//   match_reference        device lookups at off-grid points against the FP64 emulation of the
//                          frozen interpolation (FP32 terms only) and against the exact model
//                          (the interpolation bound plus FP32 terms), every class, band and
//                          polarization; the canopy terms;
//   class_means            class means at X by quadrature over the class state distribution, with
//                          the frozen Delta, against R1 under T for HH and VV; water against R6;
//                          C band and the uncorrected excess reported;
//   closed_canopy          the closed-canopy slab from the device canopy terms and ground lookups;
//   coherent_reflectivity  the ground leg of the trunk-ground bounce against its closed form;
//   refusals               invalid table inputs, water outside its allowed incidence, soil outside
//                          the prior (roads exempt), invalid ids, back-facing and NaN incidence;
//   determinism            two builds on two streams and two block sizes give identical bits;
//   capture                the per-pulse lookup path (device_view and a lookup kernel) captures
//                          into a CUDA graph in global mode and replays bit-identically.
// Expected values come only from sigma0_reference.hpp and the files in references/. Argument: the
// check name. One GPU (the caller's CUDA_VISIBLE_DEVICES); about 20 MB of tables per build.

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <string>
#include <vector>

#include "check_log.hpp"
#include "host_numerics.hpp"
#include "physics/sigma0_tables.hpp"
#include "sigma0_reference.hpp"

namespace {

  namespace tp = curf::terrain;
  namespace ref = terrain_test::sigma0;
  using terrain_test::CheckLog;
  using terrain_test::format;

  // ---- The interface constants equal the frozen grid ----
  static_assert(tp::kBandCount == ref::kBands && tp::kPolCount == ref::kPols);
  static_assert(tp::kLandClassCount == ref::kClasses && tp::kTemplateCount == ref::kTemplates);
  static_assert(tp::kSurfaceCount == ref::kSurfaces);
  static_assert(tp::kIncidenceCount == ref::grid::kIncidenceCount);
  static_assert(tp::kMoistureCount == ref::grid::kMoistureCount);
  static_assert(tp::kRoughnessCount == ref::grid::kRoughnessCount);
  static_assert(static_cast<int>(tp::Band::x) == 0 && static_cast<int>(tp::Band::c) == 1);
  static_assert(static_cast<int>(tp::Pol::hh) == 0 && static_cast<int>(tp::Pol::vv) == 1);
  static_assert(static_cast<int>(tp::LandClass::bare_soil) == 0 &&
                static_cast<int>(tp::LandClass::road) == 7);
  static_assert(static_cast<int>(tp::LandClass::water) == 6);
  static_assert(static_cast<int>(tp::VegetationTemplate::broadleaf) == 0 &&
                static_cast<int>(tp::VegetationTemplate::hedgerow) == 3);

  // ---- Lookup queries ----

  enum What : int { kSigma0 = 0, kReflectivity = 1, kSigmaV = 2, kKappa = 3 };

  struct Query {
    int what = kSigma0;
    int id = 0;  // class or template id
    int band = 0;
    int pol = 0;
    float theta = 0.0f;
    float moisture = 0.0f;
    float rms = 0.0f;
  };

  __global__ void lookup_kernel(tp::TableView view, const Query* queries, int count, float* out) {
    for (int n = blockIdx.x * blockDim.x + threadIdx.x; n < count; n += gridDim.x * blockDim.x) {
      const Query q = queries[n];
      const tp::Band band = static_cast<tp::Band>(q.band);
      const tp::Pol pol = static_cast<tp::Pol>(q.pol);
      float value;
      if (q.what == kSigma0) {
        value = tp::sigma0(view,
                           static_cast<tp::LandClass>(q.id),
                           band,
                           pol,
                           q.theta,
                           q.moisture,
                           q.rms);
      } else if (q.what == kReflectivity) {
        value = tp::coherent_reflectivity(view, band, pol, q.theta, q.moisture, q.rms);
      } else {
        const tp::CanopyTerms terms =
            tp::canopy_terms(view, static_cast<tp::VegetationTemplate>(q.id), band, pol);
        value = q.what == kSigmaV ? terms.sigma_v_m2_per_m3 : terms.kappa_np_per_m;
      }
      out[n] = value;
    }
  }

  Query sigma0_query(ref::LandClass c,
                     ref::Band b,
                     ref::Pol p,
                     double theta,
                     double mv,
                     double rms) {
    return {kSigma0,
            static_cast<int>(c),
            static_cast<int>(b),
            static_cast<int>(p),
            static_cast<float>(theta),
            static_cast<float>(mv),
            static_cast<float>(rms)};
  }

  Query reflectivity_query(ref::Band b, ref::Pol p, double theta, double mv, double rms) {
    return {kReflectivity,
            0,
            static_cast<int>(b),
            static_cast<int>(p),
            static_cast<float>(theta),
            static_cast<float>(mv),
            static_cast<float>(rms)};
  }

  // ---- CUDA helpers ----

  bool cuda_ok(CheckLog& log, const std::string& what, cudaError_t error) {
    if (error == cudaSuccess) return true;
    log.is_true(what, false, cudaGetErrorString(error));
    return false;
  }

  class Stream {
   public:
    Stream() { cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking); }
    ~Stream() {
      if (stream_ != nullptr) cudaStreamDestroy(stream_);
    }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
    cudaStream_t get() const { return stream_; }

   private:
    cudaStream_t stream_ = nullptr;
  };

  template <typename T>
  class DeviceArray {
   public:
    explicit DeviceArray(std::size_t count) : count_(count) {
      if (count > 0) cudaMalloc(&data_, count * sizeof(T));
    }
    ~DeviceArray() {
      if (data_ != nullptr) cudaFree(data_);
    }
    DeviceArray(const DeviceArray&) = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;
    T* get() const { return data_; }
    std::size_t size() const { return count_; }

   private:
    T* data_ = nullptr;
    std::size_t count_ = 0;
  };

  // Builds the tables and waits for the build.
  bool build(CheckLog& log, tp::Sigma0Tables& tables, double wind_mps, cudaStream_t stream) {
    tp::TableSpec spec;
    spec.water_wind_mps = wind_mps;
    if (!log.status_ok("create (U10 " + format(wind_mps, 3) + " m/s)", tables.create(spec, stream)))
      return false;
    return cuda_ok(log, "build synchronize", cudaStreamSynchronize(stream));
  }

  // Runs the queries with the given block size; empty on a CUDA error.
  std::vector<float> run(CheckLog& log,
                         const tp::TableView& view,
                         const std::vector<Query>& queries,
                         cudaStream_t stream,
                         int block = 128) {
    const int count = static_cast<int>(queries.size());
    DeviceArray<Query> device_queries(queries.size());
    DeviceArray<float> device_out(queries.size());
    std::vector<float> out(queries.size(), std::numeric_limits<float>::quiet_NaN());
    if (!cuda_ok(log,
                 "upload queries",
                 cudaMemcpyAsync(device_queries.get(),
                                 queries.data(),
                                 queries.size() * sizeof(Query),
                                 cudaMemcpyHostToDevice,
                                 stream))) {
      return {};
    }
    const int grid = std::min(1024, (count + block - 1) / block);
    lookup_kernel<<<std::max(grid, 1), block, 0, stream>>>(view,
                                                           device_queries.get(),
                                                           count,
                                                           device_out.get());
    if (!cuda_ok(log, "lookup kernel", cudaGetLastError())) return {};
    if (!cuda_ok(log,
                 "download results",
                 cudaMemcpyAsync(out.data(),
                                 device_out.get(),
                                 out.size() * sizeof(float),
                                 cudaMemcpyDeviceToHost,
                                 stream))) {
      return {};
    }
    if (!cuda_ok(log, "lookup synchronize", cudaStreamSynchronize(stream))) return {};
    return out;
  }

  // ---- Aggregated comparisons ----

  // The worst ratio |measured - expected| / tolerance of a group, with the point that gave it.
  struct Worst {
    double ratio = 0.0;
    std::string where;
    int count = 0;
    int special_failures = 0;  // NaN or zero expectations not met
    std::string special_where;

    void add(double error, double tolerance, const std::string& at) {
      ++count;
      const double r =
          std::isnan(error) ? std::numeric_limits<double>::infinity() : error / tolerance;
      if (r > ratio || where.empty()) {
        ratio = std::max(ratio, r);
        where = at + " error " + format(error, 4) + " tolerance " + format(tolerance, 4);
      }
    }

    void special(bool met, const std::string& at) {
      ++count;
      if (!met) {
        ++special_failures;
        if (special_where.empty()) special_where = at;
      }
    }

    void report(CheckLog& log, const std::string& what) const {
      log.at_most(what + ": max error / tolerance over " + std::to_string(count) + " lookups (" +
                      where + ")",
                  ratio,
                  1.0);
      if (special_failures > 0 || !special_where.empty()) {
        log.is_true(what + ": NaN and zero lookups", special_failures == 0, special_where);
      }
    }
  };

  double db_of(float value) { return 10.0 * std::log10(static_cast<double>(value)); }

  std::string point(const Query& q) {
    return "theta " + format(ref::rad_to_deg(q.theta), 8) + " deg mv " + format(q.moisture, 6) +
           " s " + format(q.rms, 6);
  }

  // b1 (the frozen interpolation) and b2 (the exact model within the bound) for one sigma0 lookup.
  void compare_sigma0(ref::Nodes& nodes,
                      const ref::DeltaTable& delta,
                      const Query& q,
                      float measured,
                      double wind,
                      Worst& interpolation,
                      Worst& model) {
    const auto land_class = static_cast<ref::LandClass>(q.id);
    const auto band = static_cast<ref::Band>(q.band);
    const auto pol = static_cast<ref::Pol>(q.pol);
    const double theta = q.theta;
    const ref::Expected e = ref::interpolated_sigma0_db(nodes,
                                                        delta,
                                                        land_class,
                                                        band,
                                                        pol,
                                                        theta,
                                                        q.moisture,
                                                        q.rms,
                                                        wind);
    if (e.nan) {
      interpolation.special(std::isnan(measured),
                            point(q) + " expected NaN, measured " + format(measured));
      return;
    }
    if (e.zero) {
      interpolation.special(measured == 0.0f,
                            point(q) + " expected 0, measured " + format(measured));
      return;
    }
    const double measured_db = db_of(measured);
    interpolation.add(std::abs(measured_db - e.value), e.fp32_tolerance, point(q));
    const double magnitude_deg = ref::rad_to_deg(std::abs(theta));
    if (magnitude_deg < 1.0) return;  // b2 starts at 1 deg (the O92 p term is singular at nadir)
    const double exact =
        ref::to_db(ref::class_sigma0(delta, land_class, band, pol, theta, q.moisture, q.rms, wind));
    double bound;
    if (land_class == ref::LandClass::water) {
      bound = ref::water_interpolation_bound_db(band, pol, wind, std::abs(theta));
    } else {
      bound = ref::interpolation_bound_db(land_class,
                                          band,
                                          pol,
                                          ref::deg_to_rad(std::min(magnitude_deg, ref::kHoldDeg)),
                                          q.moisture,
                                          q.rms);
    }
    model.add(std::abs(measured_db - exact), bound + e.fp32_tolerance, point(q));
  }

  void compare_reflectivity(ref::Nodes& nodes,
                            const Query& q,
                            float measured,
                            Worst& interpolation,
                            Worst& model) {
    const auto band = static_cast<ref::Band>(q.band);
    const auto pol = static_cast<ref::Pol>(q.pol);
    const double theta = q.theta;
    const ref::Expected e =
        ref::interpolated_reflectivity(nodes, band, pol, theta, q.moisture, q.rms);
    if (e.nan) {
      interpolation.special(std::isnan(measured),
                            point(q) + " expected NaN, measured " + format(measured));
      return;
    }
    if (e.zero) {
      interpolation.special(measured == 0.0f,
                            point(q) + " expected 0, measured " + format(measured));
      return;
    }
    // Below FP32's normal range the value is noise; require it to be below 2e-30 there.
    if (e.value < 1e-30) {
      interpolation.special(measured >= 0.0f && measured < 2e-30f,
                            point(q) + " underflow, measured " + format(measured));
      return;
    }
    interpolation.add(std::abs(measured - e.value), e.fp32_tolerance, point(q));
    double theta_eff = 0.0;
    ref::effective_incidence(theta, theta_eff);
    const double exact = ref::coherent_reflectivity(band, pol, theta, q.moisture, q.rms);
    const double bound =
        ref::reflectivity_interpolation_bound(band, pol, theta_eff, q.moisture, q.rms);
    model.add(std::abs(measured - exact), bound + e.fp32_tolerance, point(q));
  }

  std::string tag(ref::Band band, ref::Pol pol) {
    return std::string(ref::band_name(band)) + " " + ref::pol_name(pol);
  }

  constexpr std::array<ref::LandClass, 8> kAllClasses{ref::LandClass::bare_soil,
                                                      ref::LandClass::grass,
                                                      ref::LandClass::crop,
                                                      ref::LandClass::shrub,
                                                      ref::LandClass::broadleaf_forest,
                                                      ref::LandClass::conifer_forest,
                                                      ref::LandClass::water,
                                                      ref::LandClass::road};

  double uniform(terrain_test::SplitMix64& random, double low, double high) {
    return low + (high - low) * random.uniform();
  }

  // ======================================================================================
  // download_layout (b)
  // ======================================================================================

  int download_layout() {
    CheckLog log("terrain.physics.download_layout");
    log.near_abs("TableSpec default U10",
                 tp::TableSpec{}.water_wind_mps,
                 ref::kWaterWindDefault_mps,
                 0.0);
    Stream stream;
    tp::Sigma0Tables tables;
    if (!build(log, tables, ref::kWaterWindDefault_mps, stream.get())) return log.finish();
    tp::HostTables host;
    if (!log.status_ok("download", tables.download(host))) return log.finish();
    namespace g = ref::grid;
    log.near_abs("water_wind_mps", host.water_wind_mps, 4.0, 0.0);
    log.equal("incidence_count", host.incidence_count, g::kIncidenceCount);
    log.equal("moisture_count", host.moisture_count, g::kMoistureCount);
    log.equal("roughness_count", host.roughness_count, g::kRoughnessCount);
    const std::size_t plane =
        static_cast<std::size_t>(g::kRoughnessCount) * g::kMoistureCount * g::kIncidenceCount;
    log.equal("surface_db size",
              static_cast<std::int64_t>(host.surface_db.size()),
              static_cast<std::int64_t>(ref::kSurfaces * ref::kBands * ref::kPols * plane));
    log.equal("water_db size",
              static_cast<std::int64_t>(host.water_db.size()),
              static_cast<std::int64_t>(ref::kBands * ref::kPols * g::kIncidenceCount));
    log.equal("soil_permittivity size",
              static_cast<std::int64_t>(host.soil_permittivity.size()),
              static_cast<std::int64_t>(ref::kBands * g::kMoistureCount * 2));
    log.equal("canopy size",
              static_cast<std::int64_t>(host.canopy.size()),
              static_cast<std::int64_t>(ref::kTemplates * ref::kBands * ref::kPols));
    if (log.failed()) return log.finish();

    ref::Nodes nodes;
    const ref::Handbook handbook;
    for (int surface = 0; surface < ref::kSurfaces; ++surface) {
      for (const ref::Band band : ref::kAllBands) {
        for (const ref::Pol pol : ref::kAllPols) {
          const std::vector<double>& expected =
              nodes.surface(static_cast<ref::Surface>(surface), band, pol);
          const std::size_t offset =
              ((static_cast<std::size_t>(surface) * ref::kBands + static_cast<int>(band)) *
                   ref::kPols +
               static_cast<int>(pol)) *
              plane;
          double worst = 0.0;
          for (std::size_t n = 0; n < plane; ++n) {
            const double error =
                std::abs(static_cast<double>(host.surface_db[offset + n]) - expected[n]);
            worst = std::isnan(error) ? std::numeric_limits<double>::infinity()
                                      : std::max(worst, error);
          }
          log.at_most(
              "surface " + std::to_string(surface) + " " + tag(band, pol) + ": max node error (dB)",
              worst,
              ref::kNodeBuildDb);
        }
      }
    }
    for (const ref::Band band : ref::kAllBands) {
      for (const ref::Pol pol : ref::kAllPols) {
        const std::vector<double>& expected = nodes.water(band, pol, 4.0);
        const std::size_t offset =
            (static_cast<std::size_t>(band) * ref::kPols + static_cast<int>(pol)) *
            g::kIncidenceCount;
        double worst = 0.0;
        bool nan_outside = true;
        for (int i = 0; i < g::kIncidenceCount; ++i) {
          const double measured = host.water_db[offset + static_cast<std::size_t>(i)];
          if (std::isnan(expected[static_cast<std::size_t>(i)])) {
            nan_outside = nan_outside && std::isnan(measured);
          } else {
            const double error = std::abs(measured - expected[static_cast<std::size_t>(i)]);
            worst = std::isnan(error) ? std::numeric_limits<double>::infinity()
                                      : std::max(worst, error);
          }
        }
        log.at_most("water " + tag(band, pol) + ": max node error in the allowed range (dB)",
                    worst,
                    ref::kNodeBuildDb);
        log.is_true("water " + tag(band, pol) + ": NaN nodes outside the allowed range",
                    nan_outside);
      }
      const std::vector<ref::Complex>& eps = nodes.permittivity(band);
      double worst = 0.0;
      for (int j = 0; j < g::kMoistureCount; ++j) {
        const std::size_t at = (static_cast<std::size_t>(band) * g::kMoistureCount + j) * 2;
        worst = std::max(
            worst,
            std::abs(host.soil_permittivity[at] - eps[static_cast<std::size_t>(j)].real()) /
                eps[static_cast<std::size_t>(j)].real());
        worst = std::max(
            worst,
            std::abs(host.soil_permittivity[at + 1] - eps[static_cast<std::size_t>(j)].imag()) /
                eps[static_cast<std::size_t>(j)].imag());
      }
      log.at_most(std::string(ref::band_name(band)) + ": permittivity nodes, max relative error",
                  worst,
                  std::ldexp(1.0, -20));
    }
    for (int t = 0; t < ref::kTemplates; ++t) {
      for (const ref::Band band : ref::kAllBands) {
        for (const ref::Pol pol : ref::kAllPols) {
          const ref::CanopyTerms expected =
              ref::canopy_terms(handbook, static_cast<ref::Template>(t), band, pol);
          const tp::CanopyTerms measured =
              host.canopy[(static_cast<std::size_t>(t) * ref::kBands + static_cast<int>(band)) *
                              ref::kPols +
                          static_cast<int>(pol)];
          const std::string at =
              std::string(ref::template_name(static_cast<ref::Template>(t))) + " " + tag(band, pol);
          log.near_rel(at + ": sigma_v",
                       measured.sigma_v_m2_per_m3,
                       expected.sigma_v_m2_per_m3,
                       std::ldexp(1.0, -20));
          log.near_rel(at + ": kappa",
                       measured.kappa_np_per_m,
                       expected.kappa_np_per_m,
                       std::ldexp(1.0, -20));
        }
      }
    }

    // Lookups at node coordinates, including the last nodes on every axis.
    const ref::DeltaTable delta;
    std::vector<Query> queries;
    terrain_test::SplitMix64 random(2026110611);
    const int first_prior_k = static_cast<int>(std::ceil(
        (std::log(ref::kRmsLow_m) - std::log(g::kRoughnessMin_m)) / g::kLogRoughnessStep - 1e-9));
    for (const ref::LandClass c : kAllClasses) {
      for (const ref::Band band : ref::kAllBands) {
        for (const ref::Pol pol : ref::kAllPols) {
          // Water: nodes strictly inside the allowed range (an edge node's float angle may round
          // to either side of the edge).
          const ref::DegreeRange allowed = ref::water_allowed(band, pol);
          const int water_low = static_cast<int>(std::lround(allowed.low_deg / 0.5)) + 1;
          const int water_high = static_cast<int>(std::lround(allowed.high_deg / 0.5)) - 1;
          for (int n = 0; n < 40; ++n) {
            int i = n == 0 ? g::kIncidenceCount - 1
                           : static_cast<int>(random.below(g::kIncidenceCount));
            if (c == ref::LandClass::water)
              i = water_low + static_cast<int>(random.below(water_high - water_low + 1));
            const int j =
                n == 1 ? g::kMoistureCount - 1 : static_cast<int>(random.below(g::kMoistureCount));
            const int k =
                n == 2 ? g::kRoughnessCount - 1
                       : first_prior_k +
                             static_cast<int>(random.below(g::kRoughnessCount - first_prior_k));
            queries.push_back(sigma0_query(c,
                                           band,
                                           pol,
                                           g::incidence_node(i),
                                           g::moisture_node(j),
                                           g::roughness_node(k)));
          }
        }
      }
    }
    const std::vector<float> measured = run(log, tables.device_view(), queries, stream.get());
    if (measured.empty()) return log.finish();
    Worst at_nodes;
    Worst unused;
    for (std::size_t n = 0; n < queries.size(); ++n)
      compare_sigma0(nodes, delta, queries[n], measured[n], 4.0, at_nodes, unused);
    at_nodes.report(log, "lookups at node coordinates against the frozen interpolation");
    return log.finish();
  }

  // ======================================================================================
  // match_reference (b)
  // ======================================================================================

  int match_reference() {
    CheckLog log("terrain.physics.match_reference");
    Stream stream;
    tp::Sigma0Tables tables;
    if (!build(log, tables, 4.0, stream.get())) return log.finish();
    ref::Nodes nodes;
    const ref::DeltaTable delta;
    const ref::Handbook handbook;
    terrain_test::SplitMix64 random(2026110612);
    std::vector<Query> queries;
    for (const ref::LandClass c : kAllClasses) {
      for (const ref::Band band : ref::kAllBands) {
        for (const ref::Pol pol : ref::kAllPols) {
          for (int n = 0; n < 96; ++n) {
            double theta;
            if (c == ref::LandClass::water) {
              const ref::DegreeRange allowed = ref::water_allowed(band, pol);
              theta =
                  ref::deg_to_rad(uniform(random, allowed.low_deg + 1e-3, allowed.high_deg - 1e-3));
            } else {
              theta = ref::deg_to_rad(n < 8 ? uniform(random, 89.05, 89.95)
                                            : uniform(random, 0.0, 89.0));
            }
            if (n % 7 == 3) theta = -theta;  // |theta| is used
            double mv = uniform(random, ref::kMoistureLow, ref::kMoistureHigh);
            double rms =
                std::exp(uniform(random, std::log(ref::kRmsLow_m), std::log(ref::kRmsHigh_m)));
            if (c == ref::LandClass::road ||
                c == ref::LandClass::water) {  // the soil inputs are ignored
              mv = uniform(random, 0.0, 0.5);
              rms = uniform(random, 0.0, 0.05);
            }
            queries.push_back(sigma0_query(c, band, pol, theta, mv, rms));
          }
        }
      }
    }
    for (int t = 0; t < ref::kTemplates; ++t) {
      for (const ref::Band band : ref::kAllBands) {
        for (const ref::Pol pol : ref::kAllPols) {
          for (const int what : {kSigmaV, kKappa}) {
            queries.push_back(
                {what, t, static_cast<int>(band), static_cast<int>(pol), 0.0f, 0.0f, 0.0f});
          }
        }
      }
    }
    const std::vector<float> measured = run(log, tables.device_view(), queries, stream.get());
    if (measured.empty()) return log.finish();
    std::map<std::string, std::pair<Worst, Worst>> groups;
    double worst_model_db = 0.0;
    std::string worst_model_where;
    for (std::size_t n = 0; n < queries.size(); ++n) {
      const Query& q = queries[n];
      const auto band = static_cast<ref::Band>(q.band);
      const auto pol = static_cast<ref::Pol>(q.pol);
      if (q.what == kSigma0) {
        const auto c = static_cast<ref::LandClass>(q.id);
        auto& group = groups[std::string(ref::class_name(c)) + " " + tag(band, pol)];
        compare_sigma0(nodes, delta, q, measured[n], 4.0, group.first, group.second);
        const double exact =
            ref::class_sigma0(delta, c, band, pol, q.theta, q.moisture, q.rms, 4.0);
        if (std::isfinite(exact) && exact > 0.0 && std::abs(ref::rad_to_deg(q.theta)) <= 80.0) {
          const double error = std::abs(db_of(measured[n]) - ref::to_db(exact));
          if (error > worst_model_db) {
            worst_model_db = error;
            worst_model_where =
                std::string(ref::class_name(c)) + " " + tag(band, pol) + " " + point(q);
          }
        }
      } else {
        const ref::CanopyTerms expected =
            ref::canopy_terms(handbook, static_cast<ref::Template>(q.id), band, pol);
        const double value =
            q.what == kSigmaV ? expected.sigma_v_m2_per_m3 : expected.kappa_np_per_m;
        log.near_rel(std::string(ref::template_name(static_cast<ref::Template>(q.id))) + " " +
                         tag(band, pol) + (q.what == kSigmaV ? ": sigma_v" : ": kappa"),
                     measured[n],
                     value,
                     std::ldexp(1.0, -20));
      }
    }
    for (const auto& [name, group] : groups) {
      group.first.report(log, name + ", frozen interpolation (b1)");
      group.second.report(log, name + ", model within the bound (b2)");
    }
    log.note("largest |lookup - model| at |theta| <= 80 deg: " + format(worst_model_db, 4) +
             " dB at " + worst_model_where + " (reported)");
    return log.finish();
  }

  // ======================================================================================
  // class_means (c)
  // ======================================================================================

  int class_means() {
    CheckLog log("terrain.physics.class_means");
    Stream stream;
    tp::Sigma0Tables tables;
    tp::Sigma0Tables tables_u6;
    if (!build(log, tables, 4.0, stream.get()) || !build(log, tables_u6, 6.0, stream.get()))
      return log.finish();
    const ref::DeltaTable delta;
    const ref::Handbook handbook;
    const std::array<ref::LandClass, 5> classes{ref::LandClass::bare_soil,
                                                ref::LandClass::grass,
                                                ref::LandClass::crop,
                                                ref::LandClass::shrub,
                                                ref::LandClass::road};
    struct Block {
      ref::LandClass land_class;
      ref::Band band;
      ref::Pol pol;
      double theta_deg;
      std::size_t first;
      std::vector<ref::SoilState> states;
    };
    std::vector<Block> blocks;
    std::vector<Query> queries;
    for (const ref::LandClass c : classes) {
      const std::vector<ref::SoilState> states = ref::class_states(c);
      for (const ref::Band band : ref::kAllBands) {
        for (const ref::Pol pol : ref::kAllPols) {
          for (int i = 0; i < 9; ++i) {
            const double theta_deg = 20.0 + 5.0 * i;
            blocks.push_back({c, band, pol, theta_deg, queries.size(), states});
            for (const ref::SoilState& s : states) {
              queries.push_back(
                  sigma0_query(c, band, pol, ref::deg_to_rad(theta_deg), s.moisture, s.rms_m));
            }
          }
        }
      }
    }
    const std::vector<float> measured = run(log, tables.device_view(), queries, stream.get());
    if (measured.empty()) return log.finish();
    std::map<std::string, std::vector<double>> c_band_report;
    std::map<std::string, std::vector<double>> x_means;
    for (const Block& b : blocks) {
      double mean = 0.0;
      double tolerance = 0.0;
      for (std::size_t n = 0; n < b.states.size(); ++n) {
        const Query& q = queries[b.first + n];
        mean += b.states[n].weight * db_of(measured[b.first + n]);
        const double moisture = q.moisture;
        const double rms = q.rms;
        const double bound =
            ref::interpolation_bound_db(b.land_class, b.band, b.pol, q.theta, moisture, rms);
        tolerance = std::max(tolerance,
                             bound + 2e-4);  // + the b1 FP32 terms (node build 1e-4, rest < 1e-4)
      }
      const std::string at = std::string(ref::class_name(b.land_class)) + " " + tag(b.band, b.pol) +
                             " " + format(b.theta_deg);
      // The reference mean at the same float-rounded states.
      double reference = 0.0;
      for (std::size_t n = 0; n < b.states.size(); ++n) {
        const Query& q = queries[b.first + n];
        reference += b.states[n].weight * ref::to_db(ref::class_sigma0(delta,
                                                                       b.land_class,
                                                                       b.band,
                                                                       b.pol,
                                                                       q.theta,
                                                                       q.moisture,
                                                                       q.rms,
                                                                       4.0));
      }
      log.near_abs(at + ": GPU class mean vs FP64 class mean", mean, reference, tolerance);
      if (b.band == ref::Band::c) {
        c_band_report[std::string(ref::class_name(b.land_class)) + " C " + ref::pol_name(b.pol)]
            .push_back(mean);
        continue;
      }
      x_means[std::string(ref::class_name(b.land_class)) + " " + ref::pol_name(b.pol)].push_back(
          mean);
      for (const ref::HandbookPoint& p : handbook.curve(ref::handbook_class(b.land_class), b.pol)) {
        if (p.theta_deg != b.theta_deg) continue;
        const double t = ref::kToleranceBaseDb + p.error_db;
        log.near_abs(
            at + ": class mean with Delta vs R1 " + ref::handbook_class(b.land_class) + " (T)",
            mean,
            p.sigma0_db,
            t);
        const double uncorrected = mean - delta.db(b.land_class, b.band, b.pol, b.theta_deg);
        log.note(at + ": uncorrected excess " + format(std::abs(uncorrected - p.sigma0_db) - t, 4) +
                 " dB (reported)");
      }
    }
    for (const auto& [name, values] : c_band_report) {
      std::string text;
      for (const double v : values) text += " " + format(v, 4);
      log.note(name + " 20..60 deg:" + text + " dB (reported, no gated reference)");
    }
    for (const ref::LandClass c : classes) {
      const auto& hh = x_means[std::string(ref::class_name(c)) + " HH"];
      const auto& vv = x_means[std::string(ref::class_name(c)) + " VV"];
      std::string text;
      for (std::size_t i = 0; i < hh.size() && i < vv.size(); ++i)
        text += " " + format(hh[i] - vv[i], 3);
      log.note(std::string(ref::class_name(c)) + " X HH - VV 20..60 deg:" + text +
               " dB (reported)");
    }
    // short_vegetation (reported): grass and shrub bracket R1 short_vegetation.
    for (const ref::Pol pol : ref::kAllPols) {
      int bracketed = 0;
      int total = 0;
      const auto& grass = x_means[std::string("grass ") + ref::pol_name(pol)];
      const auto& shrub = x_means[std::string("shrub ") + ref::pol_name(pol)];
      for (const ref::HandbookPoint& p : handbook.curve("short_vegetation", pol)) {
        const int i = static_cast<int>(std::lround((p.theta_deg - 20.0) / 5.0));
        if (i < 0 || i >= static_cast<int>(grass.size())) continue;
        ++total;
        bracketed += (std::min(grass[static_cast<std::size_t>(i)],
                               shrub[static_cast<std::size_t>(i)]) <= p.sigma0_db &&
                      p.sigma0_db <= std::max(grass[static_cast<std::size_t>(i)],
                                              shrub[static_cast<std::size_t>(i)]));
      }
      log.note(std::string("short_vegetation ") + ref::pol_name(pol) +
               ": bracketed by grass and shrub at " + std::to_string(bracketed) + "/" +
               std::to_string(total) + " angles (reported)");
    }

    // Water (R6): the closed forms at 4 and 6 m/s on the reference grid.
    for (const double wind : {4.0, 6.0}) {
      const tp::Sigma0Tables& t = wind == 4.0 ? tables : tables_u6;
      std::vector<Query> water;
      for (const ref::Band band : ref::kAllBands) {
        for (const ref::Pol pol : ref::kAllPols) {
          const double high = band == ref::Band::x ? 45.0 : pol == ref::Pol::hh ? 43.0 : 60.0;
          for (double theta = 20.0; theta <= high + 1e-9; theta += 5.0) {
            water.push_back(
                sigma0_query(ref::LandClass::water, band, pol, ref::deg_to_rad(theta), 0.2, 0.01));
          }
        }
      }
      const std::vector<float> values = run(log, t.device_view(), water, stream.get());
      if (values.empty()) return log.finish();
      for (std::size_t n = 0; n < water.size(); ++n) {
        const auto band = static_cast<ref::Band>(water[n].band);
        const auto pol = static_cast<ref::Pol>(water[n].pol);
        const double theta_deg = ref::rad_to_deg(water[n].theta);
        const double expected = ref::water_closed_form_db(band, pol, wind, theta_deg);
        const std::string at =
            "water " + tag(band, pol) + " U10 " + format(wind, 2) + " " + format(theta_deg, 4);
        log.near_abs(at + ": vs R6 (T)", db_of(values[n]), expected, ref::kToleranceBaseDb);
        log.near_abs(at + ": vs R6 (interpolation bound)",
                     db_of(values[n]),
                     expected,
                     ref::water_interpolation_bound_db(band, pol, wind, water[n].theta) + 2e-4);
      }
    }
    return log.finish();
  }

  // ======================================================================================
  // closed_canopy (d)
  // ======================================================================================

  int closed_canopy() {
    CheckLog log("terrain.physics.closed_canopy");
    Stream stream;
    tp::Sigma0Tables tables;
    if (!build(log, tables, 4.0, stream.get())) return log.finish();
    const ref::Handbook handbook;
    const ref::DeltaTable delta;
    std::vector<Query> queries;
    for (const ref::Template t : {ref::Template::broadleaf, ref::Template::conifer}) {
      const ref::LandClass ground_class = t == ref::Template::broadleaf
                                              ? ref::LandClass::broadleaf_forest
                                              : ref::LandClass::conifer_forest;
      for (const ref::Band band : ref::kAllBands) {
        for (const ref::Pol pol : ref::kAllPols) {
          queries.push_back({kSigmaV,
                             static_cast<int>(t),
                             static_cast<int>(band),
                             static_cast<int>(pol),
                             0.0f,
                             0.0f,
                             0.0f});
          queries.push_back({kKappa,
                             static_cast<int>(t),
                             static_cast<int>(band),
                             static_cast<int>(pol),
                             0.0f,
                             0.0f,
                             0.0f});
          for (int i = 0; i < 9; ++i) {
            queries.push_back(sigma0_query(ground_class,
                                           band,
                                           pol,
                                           ref::deg_to_rad(20.0 + 5.0 * i),
                                           ref::kNominalMoisture,
                                           ref::kNominalRms_m));
          }
        }
      }
    }
    const std::vector<float> measured = run(log, tables.device_view(), queries, stream.get());
    if (measured.empty()) return log.finish();
    std::size_t at = 0;
    for (const ref::Template t : {ref::Template::broadleaf, ref::Template::conifer}) {
      const ref::LandClass ground_class = t == ref::Template::broadleaf
                                              ? ref::LandClass::broadleaf_forest
                                              : ref::LandClass::conifer_forest;
      for (const ref::Band band : ref::kAllBands) {
        for (const ref::Pol pol : ref::kAllPols) {
          const bool gated = !(t == ref::Template::conifer && band == ref::Band::c);
          const ref::CanopyTerms device{measured[at], measured[at + 1]};
          const ref::CanopyTerms expected = ref::canopy_terms(handbook, t, band, pol);
          at += 2;
          double excess = -1e300;
          for (int i = 0; i < 9; ++i, ++at) {
            const double theta_deg = 20.0 + 5.0 * i;
            const double theta = ref::deg_to_rad(theta_deg);
            const Query& q = queries[at];
            const double slab =
                ref::to_db(ref::closed_canopy(device, ref::crown_depth_m(t), theta, measured[at]));
            const double ground =
                ref::class_sigma0(delta, ground_class, band, pol, q.theta, q.moisture, q.rms, 4.0);
            const double slab_reference =
                ref::to_db(ref::closed_canopy(expected, ref::crown_depth_m(t), theta, ground));
            // The slab is a positive mix of the ground and the volume term: its dB error is at most
            // the larger of the ground's (bound + FP32) and the canopy terms' (3 x 2^-20 relative).
            const double tolerance = std::max(
                ref::interpolation_bound_db(ground_class, band, pol, theta, q.moisture, q.rms) +
                    2e-4,
                ref::kDbPerNeper * 3.0 * std::ldexp(1.0, -20));
            const std::string label =
                std::string(ref::template_name(t)) + " " + tag(band, pol) + " " + format(theta_deg);
            log.near_abs(label + ": GPU slab vs FP64 slab", slab, slab_reference, tolerance);
            double reference = ref::kNaN;
            double error = 0.0;
            if (band == ref::Band::x) {
              for (const ref::HandbookPoint& p : handbook.curve("trees", pol)) {
                if (p.theta_deg == theta_deg) {
                  reference = p.sigma0_db;
                  error = p.error_db;
                }
              }
            } else {
              reference = ref::kR4GammaDb + ref::to_db(std::cos(theta));
              error = ref::r4_error_db(pol);
            }
            if (std::isnan(reference)) continue;
            if (gated) {
              log.near_abs(label + ": closed canopy vs " +
                               (band == ref::Band::x ? "R1 trees" : "R4") + " (T)",
                           slab,
                           reference,
                           ref::kToleranceBaseDb + error);
            }
            excess = std::max(excess, std::abs(slab - reference) - (ref::kToleranceBaseDb + error));
          }
          log.note(std::string(ref::template_name(t)) + " " + tag(band, pol) + ": max excess " +
                   format(excess, 4) + " dB" + (gated ? "" : " (reported only)"));
        }
      }
    }
    return log.finish();
  }

  // ======================================================================================
  // coherent_reflectivity (e)
  // ======================================================================================

  int coherent_reflectivity() {
    CheckLog log("terrain.physics.coherent_reflectivity");
    Stream stream;
    tp::Sigma0Tables tables;
    if (!build(log, tables, 4.0, stream.get())) return log.finish();
    ref::Nodes nodes;
    terrain_test::SplitMix64 random(2026110613);
    std::vector<Query> queries;
    for (const ref::Band band : ref::kAllBands) {
      for (const ref::Pol pol : ref::kAllPols) {
        for (int n = 0; n < 128; ++n) {
          const double theta =
              ref::deg_to_rad(n < 8 ? uniform(random, 89.05, 89.95) : uniform(random, 0.0, 89.0));
          const double mv = uniform(random, ref::kMoistureLow, ref::kMoistureHigh);
          const double rms =
              std::exp(uniform(random, std::log(ref::kRmsLow_m), std::log(ref::kRmsHigh_m)));
          queries.push_back(reflectivity_query(band, pol, n % 5 == 2 ? -theta : theta, mv, rms));
        }
        for (int i = 0; i < 9; ++i) {
          queries.push_back(reflectivity_query(band,
                                               pol,
                                               ref::deg_to_rad(20.0 + 5.0 * i),
                                               ref::kNominalMoisture,
                                               ref::kRmsLow_m));
        }
      }
    }
    const std::vector<float> measured = run(log, tables.device_view(), queries, stream.get());
    if (measured.empty()) return log.finish();
    std::map<std::string, std::pair<Worst, Worst>> groups;
    for (std::size_t n = 0; n < queries.size(); ++n) {
      const auto band = static_cast<ref::Band>(queries[n].band);
      const auto pol = static_cast<ref::Pol>(queries[n].pol);
      auto& group = groups[tag(band, pol)];
      compare_reflectivity(nodes, queries[n], measured[n], group.first, group.second);
    }
    for (const auto& [name, group] : groups) {
      group.first.report(log, name + ", frozen evaluation (b1)");
      group.second.report(log, name + ", closed form within the bound");
    }
    // Reported: the nominal-moisture, smoothest-soil values against the closed form.
    for (std::size_t n = 0; n < queries.size(); ++n) {
      if (queries[n].rms != static_cast<float>(ref::kRmsLow_m) ||
          queries[n].moisture != static_cast<float>(ref::kNominalMoisture))
        continue;
      const auto band = static_cast<ref::Band>(queries[n].band);
      const auto pol = static_cast<ref::Pol>(queries[n].pol);
      log.note(tag(band, pol) + " " + point(queries[n]) + ": Gamma " + format(measured[n], 6) +
               ", closed form " +
               format(ref::coherent_reflectivity(band,
                                                 pol,
                                                 queries[n].theta,
                                                 queries[n].moisture,
                                                 queries[n].rms),
                      6) +
               " (reported)");
    }
    return log.finish();
  }

  // ======================================================================================
  // refusals (f)
  // ======================================================================================

  int refusals() {
    CheckLog log("terrain.physics.refusals");
    Stream stream;
    {
      tp::Sigma0Tables empty;
      tp::HostTables host;
      log.status_code("download before create",
                      empty.download(host),
                      curf::StatusCode::invalid_argument);
    }
    const double inf = std::numeric_limits<double>::infinity();
    for (const double wind : {1.99, 20.01, -4.0, 0.0, ref::kNaN, inf}) {
      tp::Sigma0Tables tables;
      tp::TableSpec spec;
      spec.water_wind_mps = wind;
      log.status_code("create with U10 " + format(wind) + " m/s",
                      tables.create(spec, stream.get()),
                      curf::StatusCode::invalid_argument);
    }
    for (const double wind : {2.0, 20.0}) {
      tp::Sigma0Tables tables;
      tp::TableSpec spec;
      spec.water_wind_mps = wind;
      log.status_ok("create with U10 " + format(wind) + " m/s", tables.create(spec, stream.get()));
      cuda_ok(log, "synchronize", cudaStreamSynchronize(stream.get()));
    }
    struct BandCase {
      double frequency;
      bool ok;
      tp::Band band;
    };
    for (const BandCase& c : {BandCase{9.6e9, true, tp::Band::x},
                              BandCase{8.0e9, true, tp::Band::x},
                              BandCase{11.99e9, true, tp::Band::x},
                              BandCase{5.4e9, true, tp::Band::c},
                              BandCase{4.0e9, true, tp::Band::c},
                              BandCase{7.99e9, true, tp::Band::c},
                              BandCase{12.0e9, false, tp::Band::x},
                              BandCase{3.99e9, false, tp::Band::x},
                              BandCase{ref::kNaN, false, tp::Band::x},
                              BandCase{-9.6e9, false, tp::Band::x}}) {
      tp::Band band = tp::Band::x;
      const curf::Status status = tp::band_of(c.frequency, band);
      if (c.ok) {
        log.status_ok("band_of " + format(c.frequency), status);
        log.equal("band_of " + format(c.frequency) + " band",
                  static_cast<int>(band),
                  static_cast<int>(c.band));
      } else {
        log.status_code("band_of " + format(c.frequency),
                        status,
                        curf::StatusCode::invalid_argument);
      }
    }
    for (const ref::Band band : ref::kAllBands) {
      for (const ref::Pol pol : ref::kAllPols) {
        const tp::IncidenceRange range =
            tp::water_incidence_range(static_cast<tp::Band>(band), static_cast<tp::Pol>(pol));
        const ref::DegreeRange allowed = ref::water_allowed(band, pol);
        log.near_abs("water_incidence_range " + tag(band, pol) + " low",
                     range.low_rad,
                     ref::deg_to_rad(allowed.low_deg),
                     1e-12);
        log.near_abs("water_incidence_range " + tag(band, pol) + " high",
                     range.high_rad,
                     ref::deg_to_rad(allowed.high_deg),
                     1e-12);
      }
    }

    tp::Sigma0Tables tables;
    if (!build(log, tables, 4.0, stream.get())) return log.finish();
    struct Case {
      std::string what;
      Query query;
      int expect;  // 0: NaN, 1: zero, 2: finite positive, 3: equal to the previous case's lookup
    };
    std::vector<Case> cases;
    const auto add = [&](const std::string& what, const Query& q, int expect) {
      cases.push_back({what, q, expect});
    };
    for (const ref::Band band : ref::kAllBands) {
      for (const ref::Pol pol : ref::kAllPols) {
        const ref::DegreeRange allowed = ref::water_allowed(band, pol);
        const std::string w = "water " + tag(band, pol);
        add(w + " 0.01 deg below the allowed range",
            sigma0_query(ref::LandClass::water,
                         band,
                         pol,
                         ref::deg_to_rad(allowed.low_deg - 0.01),
                         0.2,
                         0.01),
            0);
        add(w + " 0.01 deg above the allowed range",
            sigma0_query(ref::LandClass::water,
                         band,
                         pol,
                         ref::deg_to_rad(allowed.high_deg + 0.01),
                         0.2,
                         0.01),
            0);
        add(w + " at the allowed low edge",
            sigma0_query(ref::LandClass::water,
                         band,
                         pol,
                         ref::deg_to_rad(allowed.low_deg + 1e-4),
                         0.2,
                         0.01),
            2);
        add(w + " at the allowed high edge",
            sigma0_query(ref::LandClass::water,
                         band,
                         pol,
                         ref::deg_to_rad(allowed.high_deg - 1e-4),
                         0.2,
                         0.01),
            2);
        add(w + " back-facing (100 deg)",
            sigma0_query(ref::LandClass::water, band, pol, ref::deg_to_rad(100.0), 0.2, 0.01),
            0);
        for (const ref::LandClass c : kAllClasses) {
          if (c == ref::LandClass::water) continue;
          const std::string at = std::string(ref::class_name(c)) + " " + tag(band, pol);
          const double theta = ref::deg_to_rad(40.0);
          const int soil_expect =
              c == ref::LandClass::road ? 3 : 0;  // roads ignore the soil inputs
          add(at + " nominal",
              sigma0_query(c, band, pol, theta, ref::kNominalMoisture, ref::kNominalRms_m),
              2);
          add(at + " mv 0.085",
              sigma0_query(c, band, pol, theta, 0.085, ref::kNominalRms_m),
              soil_expect);
          add(at + " mv 0.315",
              sigma0_query(c, band, pol, theta, 0.315, ref::kNominalRms_m),
              soil_expect);
          add(at + " s 0.24 cm",
              sigma0_query(c, band, pol, theta, ref::kNominalMoisture, 0.0024),
              soil_expect);
          add(at + " s 2.95 cm",
              sigma0_query(c, band, pol, theta, ref::kNominalMoisture, 0.0295),
              soil_expect);
          add(at + " road state s 0.151 cm (exempt only for roads)",
              sigma0_query(c, band, pol, theta, ref::kRoadMoisture, ref::kRoadRms_m),
              soil_expect);
          add(at + " prior edges (float)", sigma0_query(c, band, pol, theta, 0.09, 0.0025), 2);
          add(at + " prior edges (float), high", sigma0_query(c, band, pol, theta, 0.31, 0.029), 2);
          add(at + " NaN incidence",
              sigma0_query(c, band, pol, ref::kNaN, ref::kNominalMoisture, ref::kNominalRms_m),
              0);
          add(at + " NaN moisture",
              sigma0_query(c, band, pol, theta, ref::kNaN, ref::kNominalRms_m),
              c == ref::LandClass::road ? 2 : 0);
          add(at + " back-facing 90.5 deg",
              sigma0_query(c,
                           band,
                           pol,
                           ref::deg_to_rad(90.5),
                           ref::kNominalMoisture,
                           ref::kNominalRms_m),
              1);
          add(at + " 89 deg",
              sigma0_query(c,
                           band,
                           pol,
                           ref::deg_to_rad(89.0),
                           ref::kNominalMoisture,
                           ref::kNominalRms_m),
              2);
          add(at + " 89.7 deg equals 89 deg (hold)",
              sigma0_query(c,
                           band,
                           pol,
                           ref::deg_to_rad(89.7),
                           ref::kNominalMoisture,
                           ref::kNominalRms_m),
              3);
          add(at + " 35 deg",
              sigma0_query(c,
                           band,
                           pol,
                           ref::deg_to_rad(35.0),
                           ref::kNominalMoisture,
                           ref::kNominalRms_m),
              2);
          add(at + " -35 deg equals 35 deg",
              sigma0_query(c,
                           band,
                           pol,
                           ref::deg_to_rad(-35.0),
                           ref::kNominalMoisture,
                           ref::kNominalRms_m),
              3);
        }
        add("class id 8 " + tag(band, pol),
            {kSigma0, 8, static_cast<int>(band), static_cast<int>(pol), 0.7f, 0.2f, 0.01f},
            0);
        add("class id 255 " + tag(band, pol),
            {kSigma0, 255, static_cast<int>(band), static_cast<int>(pol), 0.7f, 0.2f, 0.01f},
            0);
        add("reflectivity nominal " + tag(band, pol),
            reflectivity_query(band, pol, 0.7, 0.2, 0.005),
            2);
        add("reflectivity mv 0.085 " + tag(band, pol),
            reflectivity_query(band, pol, 0.7, 0.085, 0.005),
            0);
        add("reflectivity s 0.24 cm " + tag(band, pol),
            reflectivity_query(band, pol, 0.7, 0.2, 0.0024),
            0);
        add("reflectivity NaN incidence " + tag(band, pol),
            reflectivity_query(band, pol, ref::kNaN, 0.2, 0.005),
            0);
        add("reflectivity back-facing " + tag(band, pol),
            reflectivity_query(band, pol, ref::deg_to_rad(91.0), 0.2, 0.005),
            1);
        add("canopy template 4 sigma_v " + tag(band, pol),
            {kSigmaV, 4, static_cast<int>(band), static_cast<int>(pol), 0, 0, 0},
            0);
        add("canopy template 4 kappa " + tag(band, pol),
            {kKappa, 4, static_cast<int>(band), static_cast<int>(pol), 0, 0, 0},
            0);
      }
    }
    std::vector<Query> queries;
    for (const Case& c : cases) queries.push_back(c.query);
    const std::vector<float> measured = run(log, tables.device_view(), queries, stream.get());
    if (measured.empty()) return log.finish();
    // "Equal to the previous" refers to the nominal (soil cases) or the 89 deg / 35 deg lookups.
    float nominal = 0.0f;
    float previous = 0.0f;
    for (std::size_t n = 0; n < cases.size(); ++n) {
      const float v = measured[n];
      const Case& c = cases[n];
      if (c.what.size() >= 7 && c.what.compare(c.what.size() - 7, 7, "nominal") == 0) nominal = v;
      switch (c.expect) {
        case 0:
          log.is_true(c.what + ": NaN", std::isnan(v), "measured " + format(v));
          break;
        case 1:
          log.is_true(c.what + ": exactly 0", v == 0.0f, "measured " + format(v));
          break;
        case 2:
          log.is_true(c.what + ": finite and positive",
                      std::isfinite(v) && v > 0.0f,
                      "measured " + format(v));
          break;
        default: {
          const bool hold_or_sign = c.what.find("equals") != std::string::npos;
          const float target = hold_or_sign ? previous : nominal;
          // The road's soil inputs are ignored: bitwise equal to its nominal lookup. Hold and sign
          // equal the lookup at 89 deg and +35 deg up to the float rounding of the input angle.
          if (hold_or_sign) {
            log.near_rel(c.what, v, target, 1e-5);
          } else {
            log.is_true(c.what + ": equal to the nominal lookup",
                        std::memcmp(&v, &target, sizeof(float)) == 0,
                        "measured " + format(v) + " nominal " + format(target));
          }
        }
      }
      previous = v;
    }
    return log.finish();
  }

  // ======================================================================================
  // determinism and capture (g)
  // ======================================================================================

  std::vector<Query> mixed_queries() {
    terrain_test::SplitMix64 random(2026110614);
    std::vector<Query> queries;
    for (int n = 0; n < 4096; ++n) {
      const auto band = static_cast<ref::Band>(random.below(2));
      const auto pol = static_cast<ref::Pol>(random.below(2));
      const double theta = ref::deg_to_rad(uniform(random, 0.0, 95.0));
      const double mv = uniform(random, 0.08, 0.32);
      const double rms = uniform(random, 0.002, 0.03);
      switch (n % 4) {
        case 0:
        case 1:
          queries.push_back(sigma0_query(static_cast<ref::LandClass>(random.below(8)),
                                         band,
                                         pol,
                                         theta,
                                         mv,
                                         rms));
          break;
        case 2:
          queries.push_back(reflectivity_query(band, pol, theta, mv, rms));
          break;
        default:
          queries.push_back({n % 8 == 3 ? kSigmaV : kKappa,
                             static_cast<int>(random.below(4)),
                             static_cast<int>(band),
                             static_cast<int>(pol),
                             0.0f,
                             0.0f,
                             0.0f});
      }
    }
    return queries;
  }

  int determinism() {
    CheckLog log("terrain.physics.determinism");
    Stream first_stream;
    Stream second_stream;
    tp::Sigma0Tables first;
    tp::Sigma0Tables second;
    if (!build(log, first, 4.0, first_stream.get()) ||
        !build(log, second, 4.0, second_stream.get()))
      return log.finish();
    tp::HostTables a;
    tp::HostTables b;
    if (!log.status_ok("download first", first.download(a)) ||
        !log.status_ok("download second", second.download(b))) {
      return log.finish();
    }
    terrain_test::same_bits(log, "surface_db", a.surface_db, b.surface_db);
    terrain_test::same_bits(log, "water_db", a.water_db, b.water_db);
    terrain_test::same_bits(log, "soil_permittivity", a.soil_permittivity, b.soil_permittivity);
    std::vector<float> canopy_a;
    std::vector<float> canopy_b;
    for (const auto& t : a.canopy)
      canopy_a.insert(canopy_a.end(), {t.sigma_v_m2_per_m3, t.kappa_np_per_m});
    for (const auto& t : b.canopy)
      canopy_b.insert(canopy_b.end(), {t.sigma_v_m2_per_m3, t.kappa_np_per_m});
    terrain_test::same_bits(log, "canopy", canopy_a, canopy_b);
    const std::vector<Query> queries = mixed_queries();
    const std::vector<float> r1 = run(log, first.device_view(), queries, first_stream.get(), 64);
    const std::vector<float> r2 = run(log, second.device_view(), queries, second_stream.get(), 256);
    const std::vector<float> r3 = run(log, first.device_view(), queries, second_stream.get(), 32);
    terrain_test::same_bits(log, "lookups: two builds, block 64 vs 256", r1, r2);
    terrain_test::same_bits(log, "lookups: block 64 vs 32", r1, r3);
    // A rebuild of the same object replaces the tables with identical ones.
    if (build(log, first, 6.0, first_stream.get()) && build(log, first, 4.0, first_stream.get())) {
      const std::vector<float> r4 = run(log, first.device_view(), queries, first_stream.get(), 64);
      terrain_test::same_bits(log, "lookups after a rebuild 6 -> 4 m/s", r1, r4);
    }
    return log.finish();
  }

  int capture() {
    CheckLog log("terrain.physics.capture");
    Stream stream;
    tp::Sigma0Tables tables;
    if (!build(log, tables, 4.0, stream.get())) return log.finish();
    const std::vector<Query> queries = mixed_queries();
    const std::vector<float> direct = run(log, tables.device_view(), queries, stream.get());
    if (direct.empty()) return log.finish();
    DeviceArray<Query> device_queries(queries.size());
    DeviceArray<float> device_out(queries.size());
    // Upload on the capturing stream: a synchronous cudaMemcpy from pageable memory may return
    // before its DMA completes, and the non-blocking stream would not wait for it.
    if (!cuda_ok(log,
                 "upload",
                 cudaMemcpyAsync(device_queries.get(),
                                 queries.data(),
                                 queries.size() * sizeof(Query),
                                 cudaMemcpyHostToDevice,
                                 stream.get())) ||
        !cuda_ok(log, "upload synchronize", cudaStreamSynchronize(stream.get()))) {
      return log.finish();
    }
    // The per-pulse path: obtain the view and launch lookups, under global-mode capture (any
    // synchronizing or host-blocking CUDA call inside it invalidates the capture).
    cudaGraph_t graph = nullptr;
    if (!cuda_ok(log,
                 "begin capture",
                 cudaStreamBeginCapture(stream.get(), cudaStreamCaptureModeGlobal))) {
      return log.finish();
    }
    const tp::TableView view = tables.device_view();
    const int count = static_cast<int>(queries.size());
    lookup_kernel<<<(count + 127) / 128, 128, 0, stream.get()>>>(view,
                                                                 device_queries.get(),
                                                                 count,
                                                                 device_out.get());
    const cudaError_t launch = cudaGetLastError();
    const cudaError_t end = cudaStreamEndCapture(stream.get(), &graph);
    if (!cuda_ok(log, "launch under capture", launch) || !cuda_ok(log, "end capture", end))
      return log.finish();
    std::size_t node_count = 0;
    cuda_ok(log, "graph nodes", cudaGraphGetNodes(graph, nullptr, &node_count));
    std::vector<cudaGraphNode_t> graph_nodes(node_count);
    cuda_ok(log, "graph nodes", cudaGraphGetNodes(graph, graph_nodes.data(), &node_count));
    bool kernels_only = true;
    for (const cudaGraphNode_t node : graph_nodes) {
      cudaGraphNodeType type;
      cudaGraphNodeGetType(node, &type);
      kernels_only = kernels_only && type == cudaGraphNodeTypeKernel;
    }
    log.is_true("captured graph holds only kernel nodes (" + std::to_string(node_count) + ")",
                kernels_only && node_count >= 1);
    cudaGraphExec_t exec = nullptr;
    if (cuda_ok(log, "instantiate", cudaGraphInstantiate(&exec, graph, 0))) {
      std::vector<float> replayed(queries.size());
      cuda_ok(log, "launch graph", cudaGraphLaunch(exec, stream.get()));
      cuda_ok(log, "synchronize", cudaStreamSynchronize(stream.get()));
      cuda_ok(log,
              "download",
              cudaMemcpy(replayed.data(),
                         device_out.get(),
                         replayed.size() * sizeof(float),
                         cudaMemcpyDeviceToHost));
      terrain_test::same_bits(log, "graph replay vs direct launch", replayed, direct);
      cudaGraphExecDestroy(exec);
    }
    cudaGraphDestroy(graph);
    return log.finish();
  }

}  // namespace

int main(int argc, char** argv) {
  const std::map<std::string, std::function<int()>> checks = {
      {"download_layout", download_layout},
      {"match_reference", match_reference},
      {"class_means", class_means},
      {"closed_canopy", closed_canopy},
      {"coherent_reflectivity", coherent_reflectivity},
      {"refusals", refusals},
      {"determinism", determinism},
      {"capture", capture},
  };
  if (argc != 2 || checks.count(argv[1]) == 0) {
    std::cerr << "usage: " << argv[0] << " <check>\n";
    return 2;
  }
  try {
    return checks.at(argv[1])();
  } catch (const std::exception& error) {
    std::cerr << argv[1] << ": exception: " << error.what() << '\n';
    return 1;
  }
}
