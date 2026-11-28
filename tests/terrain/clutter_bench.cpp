// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The terrain clutter benchmark. Not a timing gate: it times curf.terrain.clutter's evaluate
// over an example case's aperture and writes the timings as JSON.
//
// usage: terrain_clutter_bench PLUGIN --case-dir DIR [--block-rows N] [--passes R]
//            [--warmup-blocks W] [--blocks all|K] [--components key=on|off,...] [--json FILE]
//            [--digest FILE] [--smoke]
//
// DIR holds surface.yaml, clutter.yaml and collection.txt (scripts/bench_case.py of the
// rural-scene SAR example). The surface and the clutter are made by the plug-in's registry; the
// timeline (fd_stepped), waveform and straight platform are the test models of
// mechanism_support.hpp, set to the case's collection. Every block has the SRP as its anchor.
//   - Prepare, once: steady-clock seconds of the surface prepare (generation) and of the
//     mechanism prepare, each followed by a device synchronization.
//   - Evaluate: a CUDA event pair on the bench stream around evaluate() of each block; the
//     blocks are uploaded before any timing and the sink is preallocated. A pass is every
//     selected block in order; its time is the sum of its block times, and its wall time the
//     steady-clock time of the whole pass loop (host overhead included). The first W blocks run
//     once as a warm-up, then R passes.
//   - Digest: an untimed pass after the timed ones; a device kernel reduces each TX row's
//     amplitude, position, velocity and labels to one 64-bit digest each
//     (clutter_bench_digest.hpp). --digest writes them in row order.
// --components overrides shadow, motion, canopy and trunk; --block-rows also sets the clutter's
// max_block_rows. --smoke writes a built-in case to DIR (a 64 m region on a 128 m flat preset,
// 4 blocks of 2 rows), runs 1 pass after 1 warm-up block, and checks the JSON fields and that
// two digest passes agree bitwise. One GPU, through the caller's CUDA_VISIBLE_DEVICES.

#include <cuda_runtime.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "clutter_bench_digest.hpp"
#include "mechanism_support.hpp"

namespace {

  using namespace terrain_test;
  using namespace terrain_test::mechanism;
  namespace bench = terrain_test::bench;
  namespace fs = std::filesystem;
  using Clock = std::chrono::steady_clock;

  constexpr char kName[] = "terrain_clutter_bench";
  // The example's device budget (src/simulator/config/common.yaml execution.device_budget_bytes).
  constexpr std::size_t kDeviceBudgetBytes = 16000000000;
  // The example's waveform duration (sar_case.py); fd_stepped reads only its bandwidth.
  constexpr double kPulseDuration_s = 1.0e-5;
  constexpr const char* kOverridableComponents[] = {"shadow", "motion", "canopy", "trunk"};

  // ---- Command line ----

  struct Options {
    std::string plugin;
    fs::path case_dir;
    std::optional<int> block_rows;
    int passes = 5;
    int warmup_blocks = 8;
    std::optional<int> blocks;  // empty: all
    std::map<std::string, bool> components;
    fs::path json;
    fs::path digest;
    bool smoke = false;
  };

  int usage() {
    std::fprintf(
        stderr,
        "usage: %s PLUGIN --case-dir DIR [--block-rows N] [--passes R] [--warmup-blocks W]\n"
        "    [--blocks all|K] [--components key=on|off,...] [--json FILE] [--digest FILE] "
        "[--smoke]\n",
        kName);
    return 2;
  }

  bool positive(std::string_view text, int& value) {
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    return error == std::errc() && end == text.data() + text.size() && value > 0;
  }

  bool parse_components(std::string_view text, std::map<std::string, bool>& out) {
    while (!text.empty()) {
      const std::size_t comma = text.find(',');
      const std::string_view item = text.substr(0, comma);
      const std::size_t equal = item.find('=');
      if (equal == std::string_view::npos) return false;
      const std::string key(item.substr(0, equal));
      const std::string_view value = item.substr(equal + 1);
      if (std::find(std::begin(kOverridableComponents), std::end(kOverridableComponents), key) ==
              std::end(kOverridableComponents) ||
          (value != "on" && value != "off"))
        return false;
      out[key] = value == "on";
      text = comma == std::string_view::npos ? std::string_view{} : text.substr(comma + 1);
    }
    return true;
  }

  bool parse_options(int argc, char** argv, Options& o) {
    if (argc < 2 || argv[1][0] == '-') return false;
    o.plugin = argv[1];
    std::optional<int> passes, warmup;
    for (int i = 2; i < argc; ++i) {
      const std::string_view flag = argv[i];
      if (flag == "--smoke") {
        o.smoke = true;
        continue;
      }
      if (i + 1 >= argc) return false;
      const std::string_view value = argv[++i];
      int number = 0;
      if (flag == "--case-dir") {
        o.case_dir = value;
      } else if (flag == "--block-rows" && positive(value, number)) {
        o.block_rows = number;
      } else if (flag == "--passes" && positive(value, number)) {
        passes = number;
      } else if (flag == "--warmup-blocks") {
        const auto [end, error] =
            std::from_chars(value.data(), value.data() + value.size(), number);
        if (error != std::errc() || end != value.data() + value.size() || number < 0) return false;
        warmup = number;
      } else if (flag == "--blocks" && value == "all") {
        o.blocks.reset();
      } else if (flag == "--blocks" && positive(value, number)) {
        o.blocks = number;
      } else if (flag == "--components") {
        if (!parse_components(value, o.components)) return false;
      } else if (flag == "--json") {
        o.json = value;
      } else if (flag == "--digest") {
        o.digest = value;
      } else {
        return false;
      }
    }
    // The smoke case: 1 pass after 1 warm-up block unless given.
    o.passes = passes.value_or(o.smoke ? 1 : 5);
    o.warmup_blocks = warmup.value_or(o.smoke ? 1 : 8);
    if (o.smoke && o.json.empty()) o.json = o.case_dir / "bench.json";
    return !o.case_dir.empty();
  }

  // ---- The case directory ----

  struct Collection {
    double carrier_hz = 0.0;
    double waveform_bandwidth_hz = 0.0;
    double altitude_m = 0.0;
    double speed_mps = 0.0;
    double track_y_m = 0.0;
    Vec3 platform_start_m;
    std::int64_t pulses = 0;
    double prf_hz = 0.0;
    int block_rows = 0;
  };

  bool read_text(CheckLog& log, const fs::path& path, std::string& text) {
    std::ifstream stream(path, std::ios::binary);
    std::ostringstream content;
    content << stream.rdbuf();
    text = content.str();
    return log.is_true("read " + path.string(), static_cast<bool>(stream) && !text.empty());
  }

  bool read_collection(CheckLog& log, const fs::path& path, Collection& c) {
    std::string text;
    if (!read_text(log, path, text)) return false;
    std::istringstream lines(text);
    std::set<std::string> seen;
    for (std::string line; std::getline(lines, line);) {
      std::istringstream words(line);
      std::string key;
      if (!(words >> key)) continue;
      bool read = false;
      if (key == "carrier_hz") read = static_cast<bool>(words >> c.carrier_hz);
      if (key == "waveform_bandwidth_hz")
        read = static_cast<bool>(words >> c.waveform_bandwidth_hz);
      if (key == "altitude_m") read = static_cast<bool>(words >> c.altitude_m);
      if (key == "speed_mps") read = static_cast<bool>(words >> c.speed_mps);
      if (key == "track_y_m") read = static_cast<bool>(words >> c.track_y_m);
      if (key == "platform_start_m")
        read = static_cast<bool>(words >> c.platform_start_m.x >> c.platform_start_m.y >>
                                 c.platform_start_m.z);
      if (key == "pulses") read = static_cast<bool>(words >> c.pulses);
      if (key == "prf_hz") read = static_cast<bool>(words >> c.prf_hz);
      if (key == "block_rows") read = static_cast<bool>(words >> c.block_rows);
      if (!log.is_true("collection.txt: read " + key, read)) return false;
      seen.insert(key);
    }
    return log.equal("collection.txt keys", static_cast<std::int64_t>(seen.size()), 9) &&
           log.is_true("collection.txt values",
                       c.pulses > 0 && c.prf_hz > 0.0 && c.block_rows > 0 && c.speed_mps > 0.0 &&
                           c.waveform_bandwidth_hz > 0.0) &&
           log.is_true("collection.txt platform start on the track",
                       c.platform_start_m.y == c.track_y_m && c.platform_start_m.z == c.altitude_m);
  }

  // The smoke case: a 64 m region on a 128 m flat preset, X band at 45 deg on the example's track
  // geometry (1 m resolution), 8 pulses in 4 blocks of 2 rows.
  bool write_smoke_case(CheckLog& log, const fs::path& directory) {
    std::error_code error;
    fs::create_directories(directory, error);
    const double pulses = 8.0;
    const double prf_hz = 500.0;
    const double speed_mps = 120.0;
    const double start_x = -0.5 * (pulses - 1.0) / prf_hz * speed_mps;
    const std::string surface =
        "seed: 5101\norigin_m: [-64.0, -64.0]\nextent_m: [128.0, 128.0]\nspacing_m: 0.5\npreset: "
        "flat_farmland\n";
    const std::string clutter =
        "seed: 5\nregion: {origin_m: [-32.0, -32.0], extent_m: [64.0, 64.0]}\ncanopy_layers: "
        "2\nwind_mps: 4.0\n"
        "max_block_rows: 2\n";
    const std::string collection =
        "carrier_hz 9650000000.0\nwaveform_bandwidth_hz " + json_number(1.1 * 149896229.0) +
        "\naltitude_m 6000.0\nspeed_mps 120.0\ntrack_y_m -6000.0\nplatform_start_m " +
        json_number(start_x) + " -6000.0 6000.0\npulses 8\nprf_hz 500.0\nblock_rows 2\n";
    return log.is_true("write the smoke case to " + directory.string(),
                       !error && write_text(directory / "surface.yaml", surface) &&
                           write_text(directory / "clutter.yaml", clutter) &&
                           write_text(directory / "collection.txt", collection));
  }

  // ---- The clutter params ----

  const curf::Params* member(const curf::Params& object, std::string_view name) {
    if (object.kind != curf::ParamKind::object) return nullptr;
    for (std::size_t i = 0; i < object.value.object.size; ++i) {
      const curf::ParamEntry& entry = object.value.object.data[i];
      if (std::string_view(entry.name.data, entry.name.size) == name) return &entry.value;
    }
    return nullptr;
  }

  bool number(const curf::Params* value, double& out) {
    if (value == nullptr) return false;
    if (value->kind == curf::ParamKind::real) out = value->value.real;
    if (value->kind == curf::ParamKind::integer) out = static_cast<double>(value->value.integer);
    return value->kind == curf::ParamKind::real || value->kind == curf::ParamKind::integer;
  }

  bool pair(const curf::Params* value, std::array<double, 2>& out) {
    return value != nullptr && value->kind == curf::ParamKind::list &&
           value->value.list.size == 2 && number(&value->value.list.data[0], out[0]) &&
           number(&value->value.list.data[1], out[1]);
  }

  struct ClutterParams {
    std::array<double, 2> origin_m{};
    std::array<double, 2> extent_m{};
    std::int64_t max_block_rows = 0;
    std::map<std::string, bool> components;  // as authored (absent keys are on)
  };

  // The clutter.yaml values the bench needs, read through the registered schema.
  bool read_clutter(CheckLog& log,
                    const curf::ParamSchema& schema,
                    const std::string& text,
                    ClutterParams& out) {
    curf::config::Document* document = nullptr;
    curf::config::Error error{};
    const curf::Status parsed =
        curf::config::parse_yaml(schema, {text.data(), text.size()}, document, error);
    if (!log.is_true("parse clutter.yaml",
                     curf::is_ok(parsed),
                     std::string(error.path) + " " + error.message))
      return false;
    const curf::Params& root = curf::config::params(*document);
    const curf::Params* region = member(root, "region");
    double rows = 0.0;
    bool ok = region != nullptr && pair(member(*region, "origin_m"), out.origin_m) &&
              pair(member(*region, "extent_m"), out.extent_m);
    if (number(member(root, "max_block_rows"), rows))
      out.max_block_rows = static_cast<std::int64_t>(rows);
    if (const curf::Params* components = member(root, "components");
        components != nullptr && components->kind == curf::ParamKind::object) {
      for (std::size_t i = 0; i < components->value.object.size; ++i) {
        const curf::ParamEntry& entry = components->value.object.data[i];
        ok = ok && entry.value.kind == curf::ParamKind::boolean;
        if (entry.value.kind == curf::ParamKind::boolean)
          out.components[std::string(entry.name.data, entry.name.size)] = entry.value.value.boolean;
      }
    }
    curf::config::destroy_document(document);
    return log.is_true("clutter.yaml has a region and boolean components", ok);
  }

  // The YAML text without the top-level key `key` (its line and its indented or "- " lines).
  std::string without_key(const std::string& text, const std::string& key) {
    std::istringstream lines(text);
    std::string out;
    bool skipping = false;
    for (std::string line; std::getline(lines, line);) {
      const bool continuation = line.empty() || line[0] == ' ' || line[0] == '\t' || line[0] == '-';
      if (skipping && continuation) continue;
      skipping = line.rfind(key + ":", 0) == 0;
      if (!skipping) out += line + "\n";
    }
    return out;
  }

  // clutter.yaml with the command line's block rows and component overrides.
  std::string clutter_text(std::string text, const Options& o, ClutterParams& params) {
    if (!text.empty() && text.back() != '\n') text += "\n";
    if (o.block_rows) {
      text = without_key(text, "max_block_rows") +
             "max_block_rows: " + std::to_string(*o.block_rows) + "\n";
      params.max_block_rows = *o.block_rows;
    }
    for (const char* key : {"ground", "canopy", "trunk", "shadow", "motion"})
      params.components.emplace(key, true);
    if (!o.components.empty()) {
      for (const auto& [key, on] : o.components) params.components[key] = on;
      std::string entries;
      for (const auto& [key, on] : params.components)
        entries += (entries.empty() ? "" : ", ") + key + ": " + (on ? "true" : "false");
      text = without_key(text, "components") + "components: {" + entries + "}\n";
    }
    return text;
  }

  // ---- Runtime ----

  class BenchRuntime {
   public:
    bool create(CheckLog& log) {
      curf::PoolOptions options;
      options.device = curf::Device::cuda;
      options.device_id = 0;
      options.budget_bytes = kDeviceBudgetBytes;
      if (!quiet_status_ok(log, "create the memory pool", curf::MemoryPool::create(options, pool_)))
        return false;
      counter_ = std::make_unique<ByteCountingAllocator>(&pool_);
      return stream_.create(log);
    }
    curf::RunContext run_context(const curf::SceneSnapshot* scene) {
      return {1, 0, counter_.get(), scene, nullptr};
    }
    curf::ExecCtx context() {
      return {stream_.get(), 0, counter_.get(), curf::TensorView{}, curf::RngKey{0, 0}, &limits_};
    }
    cudaStream_t stream() const { return stream_.get(); }
    std::int64_t bytes() const { return counter_->bytes(); }

   private:
    curf::MemoryPool pool_;
    std::unique_ptr<ByteCountingAllocator> counter_;
    CudaStream stream_;
    curf::WorkLimits limits_{std::numeric_limits<std::int64_t>::max(),
                             std::numeric_limits<std::int64_t>::max(),
                             std::numeric_limits<std::int64_t>::max()};
  };

  // Captures what the process writes to stderr (the SDK log) while it lives, then echoes it.
  class StderrCapture {
   public:
    StderrCapture() {
      std::fflush(stderr);
      file_ = std::tmpfile();
      saved_ = file_ != nullptr ? dup(2) : -1;
      if (saved_ >= 0) dup2(fileno(file_), 2);
    }
    StderrCapture(const StderrCapture&) = delete;
    StderrCapture& operator=(const StderrCapture&) = delete;
    ~StderrCapture() { finish(); }
    std::string finish() {
      if (saved_ < 0) return text_;
      std::fflush(stderr);
      dup2(saved_, 2);
      close(saved_);
      saved_ = -1;
      std::rewind(file_);
      char buffer[4096];
      for (std::size_t n; (n = std::fread(buffer, 1, sizeof(buffer), file_)) > 0;)
        text_.append(buffer, n);
      std::fclose(file_);
      std::fputs(text_.c_str(), stderr);
      return text_;
    }

   private:
    std::FILE* file_ = nullptr;
    int saved_ = -1;
    std::string text_;
  };

  // ---- Statistics ----

  struct Spread {
    double median = 0.0, min = 0.0, max = 0.0;
  };

  Spread spread_of(std::vector<double> values) {
    if (values.empty()) return {};
    std::sort(values.begin(), values.end());
    const std::size_t n = values.size();
    const double median = n % 2 == 1 ? values[n / 2] : 0.5 * (values[n / 2 - 1] + values[n / 2]);
    return {median, values.front(), values.back()};
  }

  std::string json_list(const std::vector<double>& values) {
    std::string text;
    for (const double v : values) text += (text.empty() ? "" : ", ") + json_number(v);
    return "[" + text + "]";
  }

  // ---- The benchmark ----

  // The knot of a row is floor((t + tau / 2) / tau), t the row's GPS time in whole ns
  // as the row-state kernel rounds the block's f64 time.
  std::int64_t knot_of(double t_s, std::int64_t interval_ns, std::int64_t row) {
    if (interval_ns <= 0) return row;  // every pulse is its own visibility instant
    const std::int64_t time_ns = kBlockEpochNs + std::llrint(t_s * 1e9);
    const std::int64_t shifted = time_ns + interval_ns / 2;
    return shifted / interval_ns - (shifted % interval_ns < 0 ? 1 : 0);
  }

  struct Digests {
    std::vector<std::uint64_t> values;  // [rows][kDigestArrays]
    std::vector<std::uint64_t> zeros;   // [rows]
    std::int64_t carriers_per_row = -1;
    bool consistent = true;  // every block submits the same carriers
  };

  class Bench {
   public:
    explicit Bench(const Options& options) : o_(options), log_(kName) {}
    Bench(const Bench&) = delete;
    Bench& operator=(const Bench&) = delete;
    ~Bench() {
      if (start_ != nullptr) cudaEventDestroy(start_);
      if (stop_ != nullptr) cudaEventDestroy(stop_);
    }

    int run() {
      if (o_.smoke && !write_smoke_case(log_, o_.case_dir)) return log_.finish();
      if (!setup() || !build_blocks() || !time_passes() || !digest_pass(digests_) || !report())
        return log_.finish();
      if (o_.smoke) smoke_checks();
      return log_.finish();
    }

   private:
    bool setup() {
      std::string surface_yaml, clutter_yaml;
      if (!read_collection(log_, o_.case_dir / "collection.txt", collection_) ||
          !read_text(log_, o_.case_dir / "surface.yaml", surface_yaml) ||
          !read_text(log_, o_.case_dir / "clutter.yaml", clutter_yaml))
        return false;
      plugin_path = o_.plugin;
      if (!plugin_.load(log_)) return false;
      const curf::ModelRegistration* clutter_registration = plugin_.registration(kClutterModelName);
      if (!log_.is_true(
              "the clutter registration has a schema",
              clutter_registration != nullptr && clutter_registration->schema != nullptr) ||
          !read_clutter(log_, *clutter_registration->schema, clutter_yaml, clutter_))
        return false;
      if (!o_.block_rows && !log_.equal("clutter max_block_rows equals the case's block rows",
                                        clutter_.max_block_rows,
                                        collection_.block_rows))
        return false;
      clutter_yaml = clutter_text(clutter_yaml, o_, clutter_);
      block_rows_ = o_.block_rows.value_or(collection_.block_rows);
      anchor_ = {clutter_.origin_m[0] + 0.5 * clutter_.extent_m[0],
                 clutter_.origin_m[1] + 0.5 * clutter_.extent_m[1],
                 0.0};

      if (!runtime_.create(log_)) return false;
      TimelineConfig timeline;
      timeline.domain = curf::Domain::fd_stepped;  // no window culling, no sample axis read
      timeline.carrier_hz = collection_.carrier_hz;
      timeline.axis0 = collection_.carrier_hz - 0.5 * collection_.waveform_bandwidth_hz;
      timeline.sample_count = 1025;
      timeline.axis_step = collection_.waveform_bandwidth_hz / 1024.0;
      timeline.planned_windows = collection_.pulses;
      timeline.pri_s = 1.0 / collection_.prf_hz;
      timeline_ = std::make_unique<TestTimeline>(timeline);
      waveform_ =
          std::make_unique<TestWaveform>(kPulseDuration_s, collection_.waveform_bandwidth_hz);
      platform_ = std::make_unique<TestPlatform>(collection_.platform_start_m,
                                                 Vec3{collection_.speed_mps, 0.0, 0.0});

      const CreateOutcome surface = plugin_.create(kSurfaceName, surface_yaml, surface_);
      if (!log_.is_true("create the surface", surface.created(), surface.detail())) return false;
      auto start = Clock::now();
      if (!quiet_status_ok(
              log_,
              "prepare the surface",
              surface_.handle.object->prepare(runtime_.run_context(&scene_.snapshot))) ||
          !cuda_ok(log_, "synchronize after the surface prepare", cudaDeviceSynchronize()))
        return false;
      prepare_surface_s_ = std::chrono::duration<double>(Clock::now() - start).count();

      const CreateOutcome made = plugin_.create(kClutterModelName, clutter_yaml, mechanism_);
      if (!log_.is_true("create the clutter", made.created(), made.detail() + "\n" + clutter_yaml))
        return false;
      scatter_ = dynamic_cast<curf::IScatteringMechanism*>(mechanism_.handle.object);
      auto* binder = dynamic_cast<curf::IModelBinder*>(mechanism_.handle.object);
      if (!log_.is_true("the clutter is an IScatteringMechanism and an IModelBinder",
                        scatter_ && binder))
        return false;
      const std::vector<curf::ModelBinding> slots{{kTerrainSlot, surface_.handle.object},
                                                  {kTimelineSlot, timeline_.get()},
                                                  {kWaveformSlot, waveform_.get()},
                                                  {kPlatformSlot, platform_.get()}};
      curf::ModelBindings bindings;
      bindings.data = slots.data();
      bindings.count = slots.size();
      if (!quiet_status_ok(log_, "bind the clutter", binder->bind(bindings)) ||
          !quiet_status_ok(log_, "clutter capacity", scatter_->capacity(capacity_)))
        return false;

      // The mechanism logs its patch spacing, carriers per row and visibility interval at prepare.
      const std::int64_t bytes_before = runtime_.bytes();
      std::string prepare_log;
      curf::Status prepared{curf::StatusCode::ok, "ok"};
      start = Clock::now();
      {
        StderrCapture capture;
        prepared = scatter_->prepare(runtime_.run_context(&scene_.snapshot));
        if (curf::is_ok(prepared)) prepared_sync_ = cudaDeviceSynchronize();
        prepare_mechanism_s_ = std::chrono::duration<double>(Clock::now() - start).count();
        prepare_log = capture.finish();
      }
      prepare_bytes_ = runtime_.bytes() - bytes_before;
      if (!quiet_status_ok(log_, "prepare the clutter", prepared) ||
          !cuda_ok(log_, "synchronize after the clutter prepare", prepared_sync_))
        return false;
      const std::regex line(
          R"(patch spacing ([0-9.eE+-]+) m, ([0-9]+) carriers per row, visibility interval (-?[0-9]+) ns)");
      std::smatch match;
      if (!log_.is_true("the clutter prepare log names the spacing and the visibility interval",
                        std::regex_search(prepare_log, match, line)))
        return false;
      patch_spacing_m_ = std::stod(match[1].str());
      logged_carriers_ = std::stoll(match[2].str());
      interval_ns_ = std::stoll(match[3].str());

      const curf::CollectionLookahead lookahead{{kBlockEpochNs},
                                                {kBlockEpochNs},
                                                nullptr,
                                                kCollectionId};
      return quiet_status_ok(
                 log_,
                 "prepare the collection",
                 scatter_->prepare_collection(scene_.snapshot, lookahead, runtime_.context())) &&
             sink_.size(log_,
                        block_rows_,
                        std::max<std::int64_t>(capacity_.carriers, 1),
                        std::max<std::int32_t>(capacity_.sub_batches, 1));
    }

    // The selected blocks of the aperture, uploaded once; knots and marches per carrier.
    bool build_blocks() {
      aperture_blocks_ = (collection_.pulses + block_rows_ - 1) / block_rows_;
      if (o_.blocks && !log_.is_true("--blocks K is at most the aperture's blocks",
                                     *o_.blocks <= aperture_blocks_))
        return false;
      const std::int64_t count = o_.blocks.value_or(aperture_blocks_);
      std::vector<double> times(static_cast<std::size_t>(collection_.pulses));
      for (std::size_t k = 0; k < times.size(); ++k)
        times[k] = static_cast<double>(k) / collection_.prf_hz;
      const std::vector<Row> rows =
          track_rows(*platform_, times, kTransmissionBase, collection_.carrier_hz);
      std::set<std::int64_t> knots;
      for (std::int64_t i = 0; i < count; ++i) {
        // K blocks evenly spread: block floor((2 i + 1) B / 2 K); all blocks when K = B.
        const std::int64_t b = o_.blocks ? (2 * i + 1) * aperture_blocks_ / (2 * count) : i;
        const std::int64_t first = b * block_rows_;
        const std::int64_t last = std::min<std::int64_t>(first + block_rows_, collection_.pulses);
        const std::vector<Row> part(rows.begin() + first, rows.begin() + last);
        auto block = std::make_unique<Block>();
        if (!block->build(log_, part, b, runtime_.stream(), anchor_)) return false;
        std::set<std::int64_t> block_knots;
        for (std::int64_t r = first; r < last; ++r)
          block_knots.insert(knot_of(times[r], interval_ns_, r));
        marches_per_carrier_ += static_cast<std::int64_t>(block_knots.size());
        knots.insert(block_knots.begin(), block_knots.end());
        pulses_ += last - first;
        first_row_.push_back(first);
        blocks_.push_back(std::move(block));
      }
      distinct_knots_ = static_cast<std::int64_t>(knots.size());
      return cuda_ok(log_, "create the timing events", cudaEventCreate(&start_)) &&
             cuda_ok(log_, "create the timing events", cudaEventCreate(&stop_));
    }

    // evaluate() of one block into the sink (no host work besides the call unless it fails).
    bool evaluate(std::size_t i) {
      sink_.submitted.clear();
      const curf::Status status =
          scatter_->evaluate(blocks_[i]->pulse(), scene_.snapshot, sink_, runtime_.context());
      return curf::is_ok(status) ||
             quiet_status_ok(
                 log_,
                 "evaluate block " + std::to_string(blocks_[i]->pulse().header.block_index),
                 status);
    }

    bool time_passes() {
      const std::size_t warmup = std::min<std::size_t>(o_.warmup_blocks, blocks_.size());
      for (std::size_t i = 0; i < warmup; ++i)
        if (!evaluate(i)) return false;
      if (!cuda_ok(log_, "synchronize the warm-up", cudaStreamSynchronize(runtime_.stream())))
        return false;
      warmup_blocks_ = static_cast<int>(warmup);
      for (int pass = 0; pass < o_.passes; ++pass) {
        double pass_ms = 0.0;
        const auto wall_start = Clock::now();
        for (std::size_t i = 0; i < blocks_.size(); ++i) {
          float ms = 0.0F;
          if (!cuda_ok(log_,
                       "record the start event",
                       cudaEventRecord(start_, runtime_.stream())) ||
              !evaluate(i) ||
              !cuda_ok(log_, "record the stop event", cudaEventRecord(stop_, runtime_.stream())) ||
              !cuda_ok(log_, "synchronize the block", cudaEventSynchronize(stop_)) ||
              !cuda_ok(log_, "read the block time", cudaEventElapsedTime(&ms, start_, stop_)))
            return false;
          block_ms_.push_back(ms);
          pass_ms += ms;
        }
        pass_wall_ms_.push_back(
            std::chrono::duration<double, std::milli>(Clock::now() - wall_start).count());
        pass_ms_.push_back(pass_ms);
      }
      return true;
    }

    // The untimed digest pass: every selected block, each sub-batch reduced on the device.
    bool digest_pass(Digests& out) {
      const std::size_t rows = static_cast<std::size_t>(collection_.pulses);
      if (digest_values_.count() == 0 &&
          (!digest_values_.allocate(log_, bench::kDigestArrays * rows) ||
           !digest_zeros_.allocate(log_, rows)))
        return false;
      const cudaStream_t stream = runtime_.stream();
      if (!cuda_ok(log_,
                   "clear the digests",
                   cudaMemsetAsync(digest_values_.data(),
                                   0,
                                   bench::kDigestArrays * rows * sizeof(std::uint64_t),
                                   stream)) ||
          !cuda_ok(log_,
                   "clear the digests",
                   cudaMemsetAsync(digest_zeros_.data(), 0, rows * sizeof(std::uint64_t), stream)))
        return false;
      out = {};
      for (std::size_t i = 0; i < blocks_.size(); ++i) {
        if (!evaluate(i)) return false;
        const std::int64_t row0 = first_row_[i];
        std::int64_t carriers = 0;
        for (const curf::CarrierBatchHeader& h : sink_.submitted) {
          const std::int32_t b = h.sub_batch;
          bench::DigestTile tile;
          tile.amplitude = reinterpret_cast<const std::uint32_t*>(sink_.amplitude(b));
          tile.position = reinterpret_cast<const std::uint32_t*>(sink_.position(b));
          tile.velocity = reinterpret_cast<const std::uint32_t*>(sink_.velocity(b));
          tile.instance = reinterpret_cast<const std::uint32_t*>(sink_.instance(b));
          tile.class_id = sink_.class_id(b);
          tile.bounce = sink_.bounce(b);
          tile.rows = h.n_tx;
          tile.carriers = h.n_carriers;
          tile.first_carrier = carriers;
          tile.digests = digest_values_.data() + bench::kDigestArrays * row0;
          tile.zero_rows = digest_zeros_.data() + row0;
          if (!cuda_ok(log_, "launch the digest", bench::launch_digest(tile, stream))) return false;
          carriers += h.n_carriers;
        }
        if (out.carriers_per_row >= 0 && carriers != out.carriers_per_row) out.consistent = false;
        out.carriers_per_row = carriers;
      }
      out.values.resize(bench::kDigestArrays * rows);
      out.zeros.resize(rows);
      return cuda_ok(log_,
                     "download the digests",
                     cudaMemcpyAsync(out.values.data(),
                                     digest_values_.data(),
                                     out.values.size() * sizeof(std::uint64_t),
                                     cudaMemcpyDeviceToHost,
                                     stream)) &&
             cuda_ok(log_,
                     "download the digests",
                     cudaMemcpyAsync(out.zeros.data(),
                                     digest_zeros_.data(),
                                     rows * sizeof(std::uint64_t),
                                     cudaMemcpyDeviceToHost,
                                     stream)) &&
             cuda_ok(log_, "synchronize the digest pass", cudaStreamSynchronize(stream)) &&
             log_.is_true("every block submits the same carriers", out.consistent);
    }

    std::string device_json() {
      cudaDeviceProp properties{};
      int driver = 0, runtime = 0;
      cudaGetDeviceProperties(&properties, 0);
      cudaDriverGetVersion(&driver);
      cudaRuntimeGetVersion(&runtime);
      char pci[32];
      std::snprintf(pci,
                    sizeof(pci),
                    "%08X:%02X:%02X.0",
                    properties.pciDomainID,
                    properties.pciBusID,
                    properties.pciDeviceID);
      return "{\"name\": " + json_string(properties.name) +
             ", \"pci_bus_id\": " + json_string(pci) +
             ", \"cuda_driver\": " + std::to_string(driver) +
             ", \"cuda_runtime\": " + std::to_string(runtime) + "}";
    }

    bool report() {
      const Spread pass = spread_of(pass_ms_);
      const Spread wall = spread_of(pass_wall_ms_);
      const Spread block = spread_of(block_ms_);
      const double carrier_rows =
          static_cast<double>(digests_.carriers_per_row) * static_cast<double>(pulses_);
      std::uint64_t zero_rows = 0;
      for (const std::int64_t first : first_row_)
        for (std::int64_t r = first;
             r < std::min<std::int64_t>(first + block_rows_, collection_.pulses);
             ++r)
          zero_rows += digests_.zeros[static_cast<std::size_t>(r)];
      zero_fraction_ = carrier_rows > 0.0 ? static_cast<double>(zero_rows) / carrier_rows : 0.0;
      const double ms_per_pulse = pass.median / static_cast<double>(pulses_);
      const double ns_per_carrier_row = carrier_rows > 0.0 ? pass.median * 1e6 / carrier_rows : 0.0;

      std::string components;
      for (const auto& [key, on] : clutter_.components)
        components +=
            (components.empty() ? "" : ", ") + json_string(key) + ": " + (on ? "true" : "false");
      const Collection& c = collection_;
      std::ostringstream json;
      json << "{\n"
           << "  \"tool\": \"terrain_clutter_bench\",\n"
           << "  \"plugin\": " << json_string(o_.plugin) << ",\n"
           << "  \"case_dir\": " << json_string(o_.case_dir.string()) << ",\n"
           << "  \"device\": " << device_json() << ",\n"
           << "  \"collection\": {\"carrier_hz\": " << json_number(c.carrier_hz)
           << ", \"waveform_bandwidth_hz\": " << json_number(c.waveform_bandwidth_hz)
           << ", \"altitude_m\": " << json_number(c.altitude_m)
           << ", \"speed_mps\": " << json_number(c.speed_mps)
           << ", \"track_y_m\": " << json_number(c.track_y_m) << ", \"platform_start_m\": ["
           << json_number(c.platform_start_m.x) << ", " << json_number(c.platform_start_m.y) << ", "
           << json_number(c.platform_start_m.z) << "], \"pulses\": " << c.pulses
           << ", \"prf_hz\": " << json_number(c.prf_hz) << ", \"block_rows\": " << c.block_rows
           << "},\n"
           << "  \"anchor_m\": [" << json_number(anchor_.x) << ", " << json_number(anchor_.y)
           << ", " << json_number(anchor_.z) << "],\n"
           << "  \"components\": {" << components << "},\n"
           << "  \"patch_spacing_m\": " << json_number(patch_spacing_m_) << ",\n"
           << "  \"visibility_interval_ns\": " << interval_ns_ << ",\n"
           << "  \"carriers_per_row\": " << digests_.carriers_per_row << ",\n"
           << "  \"carriers_per_row_logged\": " << logged_carriers_ << ",\n"
           << "  \"capacity_tile_carriers\": " << capacity_.carriers << ",\n"
           << "  \"sub_batches\": " << capacity_.sub_batches << ",\n"
           << "  \"capacity_per_row\": " << capacity_.carriers * capacity_.sub_batches << ",\n"
           << "  \"block_rows\": " << block_rows_ << ",\n"
           << "  \"aperture_blocks\": " << aperture_blocks_ << ",\n"
           << "  \"blocks\": " << blocks_.size() << ",\n"
           << "  \"pulses\": " << pulses_ << ",\n"
           << "  \"distinct_knots\": " << distinct_knots_ << ",\n"
           << "  \"marches_per_carrier\": " << marches_per_carrier_ << ",\n"
           << "  \"zero_carrier_rows\": " << zero_rows << ",\n"
           << "  \"zero_fraction\": " << json_number(zero_fraction_) << ",\n"
           << "  \"prepare_surface_s\": " << json_number(prepare_surface_s_) << ",\n"
           << "  \"prepare_mechanism_s\": " << json_number(prepare_mechanism_s_) << ",\n"
           << "  \"prepare_mechanism_bytes\": " << prepare_bytes_ << ",\n"
           << "  \"warmup_blocks\": " << warmup_blocks_ << ",\n"
           << "  \"passes\": " << o_.passes << ",\n"
           << "  \"pass_ms\": " << json_list(pass_ms_) << ",\n"
           << "  \"pass_wall_ms\": " << json_list(pass_wall_ms_) << ",\n"
           << "  \"pass_median_ms\": " << json_number(pass.median) << ",\n"
           << "  \"pass_min_ms\": " << json_number(pass.min) << ",\n"
           << "  \"pass_max_ms\": " << json_number(pass.max) << ",\n"
           << "  \"pass_spread\": "
           << json_number(pass.median > 0.0 ? (pass.max - pass.min) / pass.median : 0.0) << ",\n"
           << "  \"pass_wall_median_ms\": " << json_number(wall.median) << ",\n"
           << "  \"ms_per_pulse\": " << json_number(ms_per_pulse) << ",\n"
           << "  \"ns_per_carrier_row\": " << json_number(ns_per_carrier_row) << ",\n"
           << "  \"block_median_ms\": " << json_number(block.median) << ",\n"
           << "  \"block_min_ms\": " << json_number(block.min) << ",\n"
           << "  \"block_max_ms\": " << json_number(block.max) << "\n"
           << "}\n";
      if (!o_.json.empty() &&
          !log_.is_true("write " + o_.json.string(), write_text(o_.json, json.str())))
        return false;
      if (!o_.digest.empty() && !write_digests()) return false;

      std::printf(
          "%s: %s carriers/row %lld (capacity %lld in %d tiles) block_rows %d blocks %zu/%lld "
          "pulses %lld "
          "tau_ns %lld knots %lld marches/carrier %lld zero_fraction %.6f prepare surface %.3f s "
          "mechanism %.3f s "
          "pass median %.3f ms [%.3f, %.3f] wall %.3f ms ms/pulse %.6f ns/carrier-row %.6f block "
          "median %.3f ms "
          "[%.3f, %.3f]\n",
          kName,
          o_.case_dir.string().c_str(),
          static_cast<long long>(digests_.carriers_per_row),
          static_cast<long long>(capacity_.carriers * capacity_.sub_batches),
          capacity_.sub_batches,
          block_rows_,
          blocks_.size(),
          static_cast<long long>(aperture_blocks_),
          static_cast<long long>(pulses_),
          static_cast<long long>(interval_ns_),
          static_cast<long long>(distinct_knots_),
          static_cast<long long>(marches_per_carrier_),
          zero_fraction_,
          prepare_surface_s_,
          prepare_mechanism_s_,
          pass.median,
          pass.min,
          pass.max,
          wall.median,
          ms_per_pulse,
          ns_per_carrier_row,
          block.median,
          block.min,
          block.max);
      std::fflush(stdout);
      return true;
    }

    // One line per digested row: the pulse index and the amplitude, position, velocity and
    // label digests in hexadecimal.
    bool write_digests() {
      std::ofstream file(o_.digest, std::ios::trunc);
      file << "# row amplitude position velocity labels\n";
      char line[128];
      for (const std::int64_t first : first_row_) {
        for (std::int64_t r = first;
             r < std::min<std::int64_t>(first + block_rows_, collection_.pulses);
             ++r) {
          const std::uint64_t* d =
              &digests_.values[bench::kDigestArrays * static_cast<std::size_t>(r)];
          std::snprintf(line,
                        sizeof(line),
                        "%lld %016llx %016llx %016llx %016llx\n",
                        static_cast<long long>(r),
                        static_cast<unsigned long long>(d[0]),
                        static_cast<unsigned long long>(d[1]),
                        static_cast<unsigned long long>(d[2]),
                        static_cast<unsigned long long>(d[3]));
          file << line;
        }
      }
      return log_.is_true("write " + o_.digest.string(), static_cast<bool>(file));
    }

    // terrain.bench.smoke: the JSON fields, and two digest passes bitwise equal.
    void smoke_checks() {
      std::string text;
      Json json;
      std::string error;
      const bool parsed = read_text(log_, o_.json, text) && JsonReader(text).parse(json, error);
      if (log_.is_true("the bench JSON parses", parsed, error)) {
        for (const char* key : {"carriers_per_row",
                                "capacity_tile_carriers",
                                "sub_batches",
                                "capacity_per_row",
                                "block_rows",
                                "blocks",
                                "pulses",
                                "visibility_interval_ns",
                                "distinct_knots",
                                "marches_per_carrier",
                                "zero_fraction",
                                "prepare_surface_s",
                                "prepare_mechanism_s",
                                "pass_median_ms",
                                "pass_min_ms",
                                "pass_max_ms",
                                "pass_wall_median_ms",
                                "ms_per_pulse",
                                "ns_per_carrier_row",
                                "block_median_ms",
                                "block_min_ms",
                                "block_max_ms"}) {
          const Json* value = json.find(key);
          log_.is_true(std::string("JSON field ") + key,
                       value != nullptr && value->is(Json::Kind::number));
        }
        const Json* passes = json.find("pass_ms");
        log_.is_true("JSON field pass_ms holds every pass",
                     passes != nullptr && passes->is(Json::Kind::array) &&
                         passes->items.size() == static_cast<std::size_t>(o_.passes));
      }
      log_.equal("blocks", static_cast<std::int64_t>(blocks_.size()), 4);
      log_.equal("block rows", block_rows_, 2);
      log_.is_true("carriers per row",
                   digests_.carriers_per_row > 0 && digests_.carriers_per_row == logged_carriers_,
                   std::to_string(digests_.carriers_per_row) + " submitted, " +
                       std::to_string(logged_carriers_) + " logged");
      Digests again;
      if (digest_pass(again)) {
        same_bits(log_, "digests of two passes", again.values, digests_.values);
        same_bits(log_, "zero carrier-rows of two passes", again.zeros, digests_.zeros);
      }
    }

    const Options& o_;
    CheckLog log_;
    Collection collection_;
    ClutterParams clutter_;
    int block_rows_ = 0;
    Vec3 anchor_;

    // Declared in dependency order: the plug-in outlives its models, the bound models outlive the
    // clutter, and the runtime's pool outlives everything allocated from it.
    PluginModels plugin_;
    BenchRuntime runtime_;
    Scene scene_;
    std::unique_ptr<TestTimeline> timeline_;
    std::unique_ptr<TestWaveform> waveform_;
    std::unique_ptr<TestPlatform> platform_;
    CreatedModel surface_;
    CreatedModel mechanism_;
    curf::IScatteringMechanism* scatter_ = nullptr;
    curf::MechanismCapacity capacity_{};
    TestSink sink_;
    std::vector<std::unique_ptr<Block>> blocks_;
    std::vector<std::int64_t> first_row_;
    DeviceBuffer<unsigned long long> digest_values_;
    DeviceBuffer<unsigned long long> digest_zeros_;
    cudaEvent_t start_ = nullptr;
    cudaEvent_t stop_ = nullptr;

    double prepare_surface_s_ = 0.0;
    double prepare_mechanism_s_ = 0.0;
    cudaError_t prepared_sync_ = cudaSuccess;
    std::int64_t prepare_bytes_ = 0;
    double patch_spacing_m_ = 0.0;
    std::int64_t logged_carriers_ = 0;
    std::int64_t interval_ns_ = 0;
    std::int64_t aperture_blocks_ = 0;
    std::int64_t pulses_ = 0;
    std::int64_t distinct_knots_ = 0;
    std::int64_t marches_per_carrier_ = 0;
    int warmup_blocks_ = 0;
    std::vector<double> pass_ms_, pass_wall_ms_, block_ms_;
    Digests digests_;
    double zero_fraction_ = 0.0;
  };

}  // namespace

int main(int argc, char** argv) {
  Options options;
  if (!parse_options(argc, argv, options)) return usage();
  Bench tool(options);
  return tool.run();
}
