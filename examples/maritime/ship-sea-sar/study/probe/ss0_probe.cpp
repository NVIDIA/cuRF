// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Ship-sea study probe (study tooling, not plugin code): the existing complex_scene SBR solver
// on one joined scene of closed hulls and a frozen sea sheet, reporting each discovered face
// sequence by type. It calls only the public solver interface: SbrSolver::discover,
// use_candidates and the evaluation through SbrSolver::paths.
//
//   ss0_probe JOB_FILE
//
// The job file holds one directive per line (# starts a comment):
//   materials PATH            catalog JSON with entries "pec" and "sea_water"
//   frequency_hz F
//   max_bounces N
//   launch_nodes N | refinement_levels N | facet_seed_rays N | from_receiver 0|1
//   hull OBJ SHIP DX DY DZ [ROLL PITCH PX PY PZ]
//                             hull faces (material pec), ship id SHIP: rotated by
//                             Ry(PITCH) Rx(ROLL) (rad) about (PX, PY, PZ), then translated by
//                             (DX, DY, DZ). Each OBJ is read once per process
//   sea GRID                  sea sheet (material sea_water): int64 nx, ny; f64 x0, y0, spacing;
//                             f64 z[(ny + 1) (nx + 1)], x fastest; cells split on the
//                             (i, j)-(i + 1, j + 1) diagonal
//   anchors FILE | rows FILE  radar positions, f64 [n, 3], scene frame (= mesh frame)
//   polarizations hh [vv]
//   rectangle X0 X1 Y0 Y1     an extent rectangle for the evaluate split below (repeatable;
//                             the rectangles are numbered 0, 1, ... in order)
//   build                     joins the scene, builds the tracer, starts the solver
//   discover PREFIX           discovery at the anchors -> PREFIX.candidates.i32
//   discover_each PREFIX      one discovery per anchor (counts only, in PREFIX.json)
//   use FILE | union FILE     replace the candidates by / add the face sequences of FILE
//   evaluate PREFIX           every candidate at every row, per polarization
//   tiles MAX_TILE_M          PO tile count of the hull faces (report)
//   write_obj PATH            the joined mesh (run artifact)
//   save PATH | save_kept PATH  writes the current candidate set, save_kept without the
//                             sea-only sequences (counts on the log)
//   reset                     discards the scene; hull, sea and build may follow again
// Each step appends one JSON line to PREFIX.json (or to probe.jsonl for steps without one).
// evaluate writes, per polarization P:
//   PREFIX.P.energy.f64       per candidate: sum over rows of |S|^2
//   PREFIX.P.found.i32        per candidate: rows with a path
//   PREFIX.P.rowsum.c128      per row: the sum of S exp(-j 2 k R), R = |eq - radar|, for each
//                             path type, then for each rectangle the ship-sea and
//                             ship-sea-ship paths whose sea points all lie inside it
//   PREFIX.P.outsideI.f64     per candidate: sum of |S|^2 over the rows where a sea point lies
//                             outside rectangle I
//   PREFIX.P.seahit.f64       per candidate: first sea hit point (x, y) at the middle row, NaN if
//   none
// and PREFIX.types.u8 (path type per candidate) and PREFIX.candidates.i32.

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "mesh/materials.hpp"
#include "mesh/mesh.hpp"
#include "mesh/tiling.hpp"
#include "sbr/sbr.hpp"
#include "trace/tracer.hpp"

namespace cs = curf::complex_scene;

namespace {

  constexpr double kSpeedOfLight = 299792458.0;
  constexpr int kTypes = 5;  // ship-only, ship-ship, ship-sea, ship-sea-ship, sea-only
  const char* const kTypeNames[kTypes] = {"ship_only",
                                          "ship_ship",
                                          "ship_sea",
                                          "ship_sea_ship",
                                          "sea_only"};

  [[noreturn]] void fail(const std::string& message) {
    std::cerr << "ss0_probe: " << message << "\n";
    std::exit(1);
  }

  void check(const curf::Status& status, const std::string& what) {
    if (!curf::is_ok(status)) fail(what + ": " + status.message);
  }

  double seconds_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  }

  // Polls the device's used memory (total - free) every 2 ms; peak() is the largest since
  // reset(). The probe runs alone on its GPU.
  class MemoryMonitor {
   public:
    MemoryMonitor() : thread_([this] { loop(); }) {}
    ~MemoryMonitor() {
      stop_ = true;
      thread_.join();
    }
    void reset() { peak_ = used(); }
    std::size_t peak() {
      peak_ = std::max<std::size_t>(peak_, used());
      return peak_;
    }
    static std::size_t used() {
      std::size_t free_bytes = 0, total_bytes = 0;
      cudaMemGetInfo(&free_bytes, &total_bytes);
      return total_bytes - free_bytes;
    }

   private:
    void loop() {
      while (!stop_) {
        const std::size_t now = used();
        std::size_t seen = peak_.load();
        while (now > seen && !peak_.compare_exchange_weak(seen, now)) {
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
      }
    }
    std::atomic<bool> stop_{false};
    std::atomic<std::size_t> peak_{0};
    std::thread thread_;
  };

  std::vector<cs::Vec3> read_positions(const std::string& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) fail("cannot read " + path);
    const std::size_t bytes = static_cast<std::size_t>(file.tellg());
    file.seekg(0);
    std::vector<double> data(bytes / sizeof(double));
    file.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(bytes));
    std::vector<cs::Vec3> positions;
    for (std::size_t i = 0; i + 2 < data.size(); i += 3)
      positions.push_back({data[i], data[i + 1], data[i + 2]});
    return positions;
  }

  std::vector<cs::FaceSequence> read_sequences(const std::string& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) fail("cannot read " + path);
    const std::size_t bytes = static_cast<std::size_t>(file.tellg());
    file.seekg(0);
    std::vector<cs::FaceSequence> sequences(bytes / sizeof(cs::FaceSequence));
    file.read(reinterpret_cast<char*>(sequences.data()), static_cast<std::streamsize>(bytes));
    return sequences;
  }

  template <typename T>
  void write_array(const std::string& path, const std::vector<T>& values) {
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(values.data()),
               static_cast<std::streamsize>(values.size() * sizeof(T)));
    if (!file) fail("cannot write " + path);
  }

  struct Scene {
    cs::TriangleMesh mesh;
    std::vector<cs::Material> materials;
    std::vector<std::int16_t> owner;  // ship id per triangle, -1 for the sea
    std::size_t sea_triangles = 0;
    std::size_t hull_triangles = 0;
  };

  struct HullPose {
    cs::Vec3 offset{};
    double roll_rad = 0.0;
    double pitch_rad = 0.0;
    cs::Vec3 pivot{};
  };

  const cs::TriangleMesh& cached_obj(const std::string& path) {
    static std::map<std::string, cs::TriangleMesh> cache;
    auto found = cache.find(path);
    if (found != cache.end()) return found->second;
    cs::TriangleMesh mesh;
    check(cs::load_obj(path, mesh), "load_obj " + path);
    return cache.emplace(path, std::move(mesh)).first->second;
  }

  void add_hull(Scene& scene, const std::string& path, int ship, const HullPose& pose) {
    const cs::TriangleMesh& hull = cached_obj(path);
    const auto base = static_cast<std::uint32_t>(scene.mesh.vertices_m.size());
    // R = Ry(pitch) Rx(roll): positive roll puts starboard down, positive pitch the bow down.
    const double cr = std::cos(pose.roll_rad), sr = std::sin(pose.roll_rad);
    const double cp = std::cos(pose.pitch_rad), sp = std::sin(pose.pitch_rad);
    for (const cs::Vec3& vertex : hull.vertices_m) {
      const double x = vertex[0] - pose.pivot[0], y = vertex[1] - pose.pivot[1],
                   z = vertex[2] - pose.pivot[2];
      const double y1 = cr * y - sr * z, z1 = sr * y + cr * z;
      const double x2 = cp * x + sp * z1, z2 = -sp * x + cp * z1;
      scene.mesh.vertices_m.push_back({x2 + pose.pivot[0] + pose.offset[0],
                                       y1 + pose.pivot[1] + pose.offset[1],
                                       z2 + pose.pivot[2] + pose.offset[2]});
    }
    for (const auto& triangle : hull.triangles) {
      scene.mesh.triangles.push_back({triangle[0] + base, triangle[1] + base, triangle[2] + base});
      scene.mesh.material_ids.push_back(0);
      scene.owner.push_back(static_cast<std::int16_t>(ship));
    }
    scene.hull_triangles += hull.triangles.size();
  }

  void add_sea(Scene& scene, const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) fail("cannot read " + path);
    std::int64_t nx = 0, ny = 0;
    double x0 = 0, y0 = 0, spacing = 0;
    file.read(reinterpret_cast<char*>(&nx), 8);
    file.read(reinterpret_cast<char*>(&ny), 8);
    file.read(reinterpret_cast<char*>(&x0), 8);
    file.read(reinterpret_cast<char*>(&y0), 8);
    file.read(reinterpret_cast<char*>(&spacing), 8);
    std::vector<double> z(static_cast<std::size_t>((nx + 1) * (ny + 1)));
    file.read(reinterpret_cast<char*>(z.data()), static_cast<std::streamsize>(z.size() * 8));
    if (!file) fail("short sea grid " + path);
    const auto base = static_cast<std::uint32_t>(scene.mesh.vertices_m.size());
    for (std::int64_t j = 0; j <= ny; ++j)
      for (std::int64_t i = 0; i <= nx; ++i)
        scene.mesh.vertices_m.push_back(
            {x0 + spacing * double(i), y0 + spacing * double(j), z[std::size_t(j * (nx + 1) + i)]});
    auto index = [&](std::int64_t i, std::int64_t j) {
      return base + static_cast<std::uint32_t>(j * (nx + 1) + i);
    };
    for (std::int64_t j = 0; j < ny; ++j) {
      for (std::int64_t i = 0; i < nx; ++i) {
        scene.mesh.triangles.push_back({index(i, j), index(i + 1, j), index(i + 1, j + 1)});
        scene.mesh.triangles.push_back({index(i, j), index(i + 1, j + 1), index(i, j + 1)});
        for (int k = 0; k < 2; ++k) {
          scene.mesh.material_ids.push_back(1);
          scene.owner.push_back(-1);
        }
      }
    }
    scene.sea_triangles += static_cast<std::size_t>(2 * nx * ny);
  }

  int path_type(const Scene& scene, const cs::FaceSequence& sequence) {
    const int order = cs::sbr_math::sequence_order(sequence);
    bool any_sea = false, any_hull = false, sea_between_hulls = false;
    int first_ship = -2;
    bool several_ships = false;
    int last_hull = -1;
    bool sea_since_hull = false;
    for (int face = 0; face < order; ++face) {
      const int ship = scene.owner[std::size_t(sequence.faces[face])];
      if (ship < 0) {
        any_sea = true;
        if (last_hull >= 0) sea_since_hull = true;
      } else {
        any_hull = true;
        if (sea_since_hull) sea_between_hulls = true;
        if (first_ship == -2) first_ship = ship;
        if (ship != first_ship) several_ships = true;
        last_hull = face;
        sea_since_hull = false;
      }
    }
    if (!any_sea) return several_ships ? 1 : 0;
    if (!any_hull) return 4;
    return sea_between_hulls ? 3 : 2;
  }

  struct Job {
    std::string materials_path;
    double frequency_hz = 9.65e9;
    cs::SbrDiscoveryControls discovery{};
    std::vector<cs::Vec3> anchors, rows;
    std::vector<cs::Polarization> polarizations{cs::Polarization::hh};
    std::vector<std::array<double, 4>> rectangles;
  };

  std::string json_counts(const Scene& scene, const std::vector<cs::FaceSequence>& sequences) {
    std::size_t counts[kTypes] = {};
    for (const cs::FaceSequence& sequence : sequences) ++counts[path_type(scene, sequence)];
    std::ostringstream out;
    out << "{";
    for (int type = 0; type < kTypes; ++type)
      out << (type ? ", " : "") << "\"" << kTypeNames[type] << "\": " << counts[type];
    out << "}";
    return out.str();
  }

  cs::SbrGeometry geometry_at(const cs::Vec3& radar, double frequency_hz) {
    return cs::SbrGeometry{radar, radar, frequency_hz, {0.0, 0.0, 1.0}};
  }

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) fail("usage: ss0_probe JOB_FILE");
  std::ifstream job_file(argv[1]);
  if (!job_file) fail(std::string("cannot read ") + argv[1]);
  if (cudaFree(nullptr) != cudaSuccess) fail("no CUDA device");
  const std::size_t baseline_bytes = MemoryMonitor::used();
  MemoryMonitor monitor;

  Job job;
  Scene scene;
  // Rebuilt by each build: reset discards the scene, the solver and the tracer.
  std::unique_ptr<cs::Tracer> tracer;
  std::unique_ptr<cs::SbrSolver> solver_owner;
  bool built = false;
  auto log_json = [&](const std::string& prefix, const std::string& line) {
    std::ofstream out(prefix.empty() ? std::string("probe.jsonl") : prefix + ".json",
                      std::ios::app);
    out << line << "\n";
    std::cout << line << std::endl;
  };

  std::string line;
  while (std::getline(job_file, line)) {
    if (const std::size_t hash = line.find('#'); hash != std::string::npos) line.resize(hash);
    std::istringstream words(line);
    std::string directive;
    if (!(words >> directive)) continue;

    if (directive == "materials") {
      words >> job.materials_path;
    } else if (directive == "frequency_hz") {
      words >> job.frequency_hz;
    } else if (directive == "max_bounces") {
      words >> job.discovery.max_bounces;
    } else if (directive == "launch_nodes") {
      words >> job.discovery.launch_nodes;
    } else if (directive == "refinement_levels") {
      words >> job.discovery.refinement_levels;
    } else if (directive == "facet_seed_rays") {
      words >> job.discovery.facet_seed_rays;
    } else if (directive == "from_receiver") {
      int flag = 1;
      words >> flag;
      job.discovery.from_receiver = flag != 0;
    } else if (directive == "hull") {
      std::string path;
      int ship = 0;
      HullPose pose;
      words >> path >> ship >> pose.offset[0] >> pose.offset[1] >> pose.offset[2];
      if (words >> pose.roll_rad)
        words >> pose.pitch_rad >> pose.pivot[0] >> pose.pivot[1] >> pose.pivot[2];
      if (!scene.sea_triangles)
        add_hull(scene, path, ship, pose);
      else
        fail("hull faces must come before the sea");
    } else if (directive == "sea") {
      std::string path;
      words >> path;
      add_sea(scene, path);
    } else if (directive == "anchors") {
      std::string path;
      words >> path;
      job.anchors = read_positions(path);
    } else if (directive == "rows") {
      std::string path;
      words >> path;
      job.rows = read_positions(path);
    } else if (directive == "polarizations") {
      job.polarizations.clear();
      std::string name;
      while (words >> name)
        job.polarizations.push_back(name == "vv" ? cs::Polarization::vv : cs::Polarization::hh);
    } else if (directive == "rectangle") {
      std::array<double, 4> rectangle{};
      words >> rectangle[0] >> rectangle[1] >> rectangle[2] >> rectangle[3];
      job.rectangles.push_back(rectangle);
    } else if (directive == "build") {
      const auto start = std::chrono::steady_clock::now();
      scene.mesh.material_names = {"pec", "sea_water"};
      std::vector<cs::Material> table;
      check(cs::load_materials(job.materials_path, job.frequency_hz, table), "load_materials");
      for (const std::string& name : scene.mesh.material_names) {
        auto match = std::find_if(table.begin(), table.end(), [&](const cs::Material& m) {
          return m.name == name;
        });
        if (match == table.end()) fail("materials file has no entry " + name);
        scene.materials.push_back(*match);
      }
      std::size_t gas_bytes = 0;
      check(cs::Tracer::estimate_build_bytes(scene.mesh, gas_bytes), "estimate_build_bytes");
      monitor.reset();
      solver_owner.reset();
      tracer = std::make_unique<cs::Tracer>();
      solver_owner = std::make_unique<cs::SbrSolver>();
      check(tracer->build(scene.mesh), "tracer build");
      check(solver_owner->start(scene.mesh, scene.materials, false, *tracer), "solver start");
      built = true;
      std::ostringstream out;
      out.precision(17);
      out << "{\"step\": \"build\", \"hull_triangles\": " << scene.hull_triangles
          << ", \"sea_triangles\": " << scene.sea_triangles
          << ", \"vertices\": " << scene.mesh.vertices_m.size()
          << ", \"gas_estimate_bytes\": " << gas_bytes
          << ", \"peak_bytes\": " << monitor.peak() - baseline_bytes
          << ", \"context_bytes\": " << baseline_bytes << ", \"sea_eps\": ["
          << scene.materials[1].relative_permittivity.real() << ", "
          << scene.materials[1].relative_permittivity.imag() << "]"
          << ", \"hull_pec\": " << (scene.materials[0].perfect_conductor ? "true" : "false")
          << ", \"seconds\": " << seconds_since(start) << "}";
      log_json("", out.str());
    } else if (directive == "discover" || directive == "discover_each") {
      if (!built) fail("discover before build");
      std::string prefix;
      words >> prefix;
      std::vector<cs::SbrGeometry> anchors;
      for (const cs::Vec3& anchor : job.anchors)
        anchors.push_back(geometry_at(anchor, job.frequency_hz));
      std::ostringstream out;
      out.precision(17);
      if (directive == "discover") {
        monitor.reset();
        const auto start = std::chrono::steady_clock::now();
        cs::SbrDiscoveryReport report;
        const curf::Status status = solver_owner->discover(anchors, job.discovery, report);
        const double seconds = seconds_since(start);
        std::vector<cs::FaceSequence> sequences;
        if (status.code == curf::StatusCode::work_limit) {
          // A refused discovery (for example refinement beyond 2^26 rays) is a result.
          write_array(prefix + ".candidates.i32", sequences);
          out << "{\"step\": \"discover\", \"launch_nodes\": " << job.discovery.launch_nodes
              << ", \"refused\": \"" << status.message << "\", \"seconds\": " << seconds << "}";
          log_json(prefix, out.str());
          continue;
        }
        check(status, "discover");
        check(solver_owner->candidates(sequences), "candidates");
        write_array(prefix + ".candidates.i32", sequences);
        out << "{\"step\": \"discover\", \"launch_nodes\": " << job.discovery.launch_nodes
            << ", \"anchors\": " << anchors.size() << ", \"candidates\": " << report.candidates
            << ", \"types\": " << json_counts(scene, sequences)
            << ", \"grid_only\": " << report.transmitter_grid_only
            << ", \"seeds_only\": " << report.transmitter_seeds_only
            << ", \"grid_and_seeds\": " << report.transmitter_grid_and_seeds
            << ", \"receiver_only\": " << report.receiver_only << ", \"discovery_bytes_declared\": "
            << cs::SbrSolver::discovery_bytes(job.discovery,
                                              std::max<std::size_t>(report.candidates, 1))
            << ", \"peak_bytes\": " << monitor.peak() - baseline_bytes
            << ", \"seconds\": " << seconds << "}";
      } else {
        out << "{\"step\": \"discover_each\", \"per_anchor\": [";
        for (std::size_t a = 0; a < anchors.size(); ++a) {
          cs::SbrDiscoveryReport report;
          const curf::Status status =
              solver_owner->discover({anchors[a]}, job.discovery, report);
          if (status.code == curf::StatusCode::work_limit) {
            out << (a ? ", " : "") << "{\"refused\": \"" << status.message << "\"}";
            continue;
          }
          check(status, "discover one anchor");
          std::vector<cs::FaceSequence> sequences;
          check(solver_owner->candidates(sequences), "candidates");
          out << (a ? ", " : "") << "{\"candidates\": " << report.candidates
              << ", \"types\": " << json_counts(scene, sequences) << "}";
        }
        out << "]}";
      }
      log_json(prefix, out.str());
    } else if (directive == "use" || directive == "union") {
      std::string path;
      words >> path;
      std::vector<cs::FaceSequence> sequences = read_sequences(path);
      if (directive == "union") {
        std::vector<cs::FaceSequence> current;
        check(solver_owner->candidates(current), "candidates");
        sequences.insert(sequences.end(), current.begin(), current.end());
      }
      check(solver_owner->use_candidates(std::move(sequences)), "use_candidates");
    } else if (directive == "evaluate") {
      if (!built) fail("evaluate before build");
      std::string prefix;
      words >> prefix;
      std::vector<cs::FaceSequence> sequences;
      check(solver_owner->candidates(sequences), "candidates");
      write_array(prefix + ".candidates.i32", sequences);
      std::vector<std::uint8_t> types(sequences.size());
      for (std::size_t c = 0; c < sequences.size(); ++c)
        types[c] = static_cast<std::uint8_t>(path_type(scene, sequences[c]));
      write_array(prefix + ".types.u8", types);
      const double k = 2.0 * M_PI * job.frequency_hz / kSpeedOfLight;
      const std::size_t middle = job.rows.size() / 2;
      // Rows per paths() call: its slots and records hold rows x candidates entries.
      const std::size_t per_entry = sizeof(cs::SbrPathCarrier) + sizeof(cs::SbrPathRecord);
      const std::size_t chunk = std::max<std::size_t>(
          1,
          std::min<std::size_t>(
              job.rows.size(),
              (std::size_t{1} << 31) / std::max<std::size_t>(1, sequences.size() * per_entry)));
      std::ostringstream out;
      out.precision(17);
      out << "{\"step\": \"evaluate\", \"candidates\": " << sequences.size()
          << ", \"rows\": " << job.rows.size() << ", \"types\": " << json_counts(scene, sequences)
          << ", \"polarizations\": [";
      monitor.reset();
      for (std::size_t p = 0; p < job.polarizations.size(); ++p) {
        const auto start = std::chrono::steady_clock::now();
        const char* name = job.polarizations[p] == cs::Polarization::vv ? "vv" : "hh";
        cs::SbrEvaluationControls controls{};
        controls.polarization = job.polarizations[p];
        std::vector<double> energy(sequences.size(), 0.0);
        std::vector<std::int32_t> found(sequences.size(), 0);
        const std::size_t rectangle_count = job.rectangles.size();
        const std::size_t kColumns = kTypes + rectangle_count;
        std::vector<std::complex<double>> row_sums(job.rows.size() * kColumns);
        std::vector<std::vector<double>> outside(rectangle_count,
                                                 std::vector<double>(sequences.size(), 0.0));
        std::vector<double> sea_hits(2 * sequences.size(),
                                     std::numeric_limits<double>::quiet_NaN());
        std::size_t paths_found = 0;
        for (std::size_t first = 0; first < job.rows.size(); first += chunk) {
          std::vector<cs::SbrGeometry> geometries;
          for (std::size_t r = first; r < std::min(job.rows.size(), first + chunk); ++r)
            geometries.push_back(geometry_at(job.rows[r], job.frequency_hz));
          std::vector<std::vector<cs::SbrPath>> paths;
          check(solver_owner->paths(geometries, controls, paths), "evaluate");
          for (std::size_t g = 0; g < paths.size(); ++g) {
            const std::size_t row = first + g;
            const cs::Vec3& radar = job.rows[row];
            for (const cs::SbrPath& path : paths[g]) {
              ++paths_found;
              energy[path.candidate] += std::norm(path.amplitude);
              ++found[path.candidate];
              const double range = cs::norm(cs::difference(path.equivalent_point_m, radar));
              const std::complex<double> term =
                  path.amplitude * std::exp(std::complex<double>(0.0, -2.0 * k * range));
              row_sums[row * kColumns + types[path.candidate]] += term;
              const bool hull_sea = types[path.candidate] == 2 || types[path.candidate] == 3;
              for (std::size_t r = 0; r < rectangle_count; ++r) {
                const std::array<double, 4>& box = job.rectangles[r];
                bool inside = true;
                for (int face = 0; face < path.bounce_order; ++face) {
                  if (scene.owner[std::size_t(path.triangles[face])] >= 0) continue;
                  const cs::Vec3& hit = path.hit_points_m[face];
                  inside = inside && hit[0] >= box[0] && hit[0] <= box[1] && hit[1] >= box[2] &&
                           hit[1] <= box[3];
                }
                if (hull_sea && inside) row_sums[row * kColumns + kTypes + r] += term;
                if (!inside) outside[r][path.candidate] += std::norm(path.amplitude);
              }
              if (row == middle) {
                for (int face = 0; face < path.bounce_order; ++face) {
                  if (scene.owner[std::size_t(path.triangles[face])] < 0) {
                    sea_hits[2 * path.candidate] = path.hit_points_m[face][0];
                    sea_hits[2 * path.candidate + 1] = path.hit_points_m[face][1];
                    break;
                  }
                }
              }
            }
          }
        }
        const std::string stem = prefix + "." + name;
        write_array(stem + ".energy.f64", energy);
        write_array(stem + ".found.i32", found);
        write_array(stem + ".rowsum.c128", row_sums);
        write_array(stem + ".seahit.f64", sea_hits);
        for (std::size_t r = 0; r < rectangle_count; ++r)
          write_array(stem + ".outside" + std::to_string(r) + ".f64", outside[r]);
        out << (p ? ", " : "") << "{\"polarization\": \"" << name
            << "\", \"paths\": " << paths_found << ", \"seconds\": " << seconds_since(start) << "}";
      }
      out << "], \"rows_per_call\": " << chunk
          << ", \"peak_bytes\": " << monitor.peak() - baseline_bytes
          << ", \"evaluation_bytes_declared_16_rows\": "
          << cs::SbrSolver::evaluation_bytes(16,
                                             std::max<std::size_t>(sequences.size(), 1),
                                             job.discovery.max_bounces,
                                             cs::SbrEvaluationControls{})
          << "}";
      log_json(prefix, out.str());
    } else if (directive == "tiles") {
      double max_tile_m = 1.0;
      words >> max_tile_m;
      cs::TriangleMesh hulls = scene.mesh;
      hulls.triangles.resize(scene.hull_triangles);
      hulls.material_ids.resize(scene.hull_triangles);
      cs::TriangleMesh tiles;
      check(cs::tile_mesh(hulls, max_tile_m, std::size_t{1} << 32, tiles), "tile_mesh");
      std::ostringstream out;
      out << "{\"step\": \"tiles\", \"max_tile_m\": " << max_tile_m
          << ", \"hull_triangles\": " << scene.hull_triangles
          << ", \"tiles\": " << tiles.triangles.size() << "}";
      log_json("", out.str());
    } else if (directive == "save" || directive == "save_kept") {
      // The current candidate set (save_kept: without sea-only sequences) to PATH, with its
      // type counts on the log.
      std::string path;
      words >> path;
      std::vector<cs::FaceSequence> sequences;
      check(solver_owner->candidates(sequences), "candidates");
      if (directive == "save_kept")
        sequences.erase(
            std::remove_if(sequences.begin(),
                           sequences.end(),
                           [&](const cs::FaceSequence& s) { return path_type(scene, s) == 4; }),
            sequences.end());
      write_array(path, sequences);
      log_json("",
               "{\"step\": \"save\", \"candidates\": " + std::to_string(sequences.size()) +
                   ", \"types\": " + json_counts(scene, sequences) + "}");
    } else if (directive == "reset") {
      solver_owner.reset();
      tracer.reset();
      scene = Scene{};
      built = false;
    } else if (directive == "write_obj") {
      std::string path;
      words >> path;
      check(cs::write_obj(scene.mesh, path), "write_obj");
    } else {
      fail("unknown directive " + directive);
    }
  }
  return 0;
}
