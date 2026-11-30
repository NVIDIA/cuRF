// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// dwell_bench: steady-state dwell timing of a simulation-only pipeline through a Session.
//
//   dwell_bench PIPELINE.yaml OUT.json [--warm N] [--no-consumer]
//               [--iq-bytes N] [--map STAGE.PORT [--map-bytes N] [--dump DIR]]
//               [--closed-loop N --period-ns NS --targets FILE [--scene NAME]
//                [--waveform NAME] [--seed N]] --plugin LIB ...
//
// Load, configure and prepare are timed separately and excluded from the dwell times.
// Each block (one dwell) is pushed, stepped and pulled with no sleeps. Its raw IQ output
// (receive.signal, [Ch, W, S] c64 on the device) is handed to a consumer object on its
// own CUDA stream: wait_ready, a device-to-device copy into the consumer's buffer (allocated
// when the first block arrives, or before the first push with --iq-bytes),
// record_use, then a CUDA event. The dwell times are the intervals between those
// events (GPU clock), after the first --warm dwells.
//
// CPI mode (--map, for example cfar.frame_out): the pipeline keeps its processing stages and
// the timeline is one CPI cut into blocks. The IQ path above is unchanged. The block that ends
// the CPI also publishes the map, a DetectionMapBlock; a second consumer stream waits for it,
// records a "map ready" event and copies every map tensor it carries into its own buffers.
// The CPI's time runs from the first push (an event recorded on the IQ consumer stream just
// before it, and the host clock) to that event. Exactly one map per run is required.
// --map-bytes allocates the consumer's map buffer before the first push, so that the copy
// times no allocation; without it the buffer is allocated when the map arrives.
//
// Every block also records an "IQ ready" event after its IQ wait_ready (iq_ready_s). The
// Session hands out a block only once all of its stages are complete, so these mark block
// completion, and the last block's IQ is ready together with its map. sweep.py derives the
// map delay after the last block's IQ from these per-block times and a simulation-only run.
//
// Closed-loop mode (--closed-loop N, with --map): one
// prepared Session runs --warm + N dwells, each one CPI. Dwell 0 is the prepared collection;
// before each later dwell the bench calls Session::rearm with
// - the start time: the previous dwell's epoch plus --period-ns;
// - the targets of --targets, moved to that start (below);
// - on odd dwells a new 13-chip code, P4 and Barker-13 in turn (even dwells keep the code).
// It then pushes the CPI's blocks and pulls the map from the last one, as in CPI mode, waits
// until the map copy and the IQ consumer are done, and computes the next dwell's targets on
// the host: each moves at constant velocity to the next start, then takes a seeded Gaussian
// step in position (2 m) and velocity (0.5 m/s) in x and y; a target outside the --targets
// range band turns back. The dwell time runs from an event recorded on the idle IQ consumer
// stream just before rearm to the map-ready event (GPU clock); the re-arm host time is the
// host time inside rearm. Only the dwells after the first --warm (at least 1) are reported
// in the summary; every dwell's figures are written.
//
// --targets FILE: "ANCHOR_NS COUNT MIN_RANGE_M MAX_RANGE_M", then COUNT rows of
// "ID MODEL X Y Z VX VY VZ RCS" (MODEL is the Swerling model 0..4): the scene's targets as
// configured, at its epoch ANCHOR_NS. --scene and --waveform name the point-scene and
// waveform models (default scene and waveform).
//
// --dump DIR (CPI and closed-loop modes, for sweep.py's verify plan): after each dwell, the
// map tensors are copied to the host and written unpadded, one after the other, to
// DIR/dwell-<k>.map, and DIR/dwells.json lists each dwell's epoch, targets and code. The
// dumps are not timed but sit between dwells, so a dumping run is not a timing run.
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <curf/contracts/validation.hpp>
#include <curf/core/tensor.hpp>
#include <curf/simulator/runtime/run_context.hpp>
#include <curf/simulator/runtime/session.hpp>
#include <fstream>
#include <limits>
#include <numbers>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace curf;
using Clock = std::chrono::steady_clock;

namespace {
  double seconds(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double>(b - a).count();
  }

  [[noreturn]] void die(const char* what,
                        const Status& status,
                        const config::Error* error = nullptr) {
    std::fprintf(stderr,
                 "dwell_bench: %s failed: %s%s%s%s\n",
                 what,
                 status.message ? status.message : "",
                 error ? " at " : "",
                 error ? error->path : "",
                 error ? (std::string(": ") + error->message).c_str() : "");
    std::exit(1);
  }

  [[noreturn]] void die(const std::string& what) {
    std::fprintf(stderr, "dwell_bench: %s\n", what.c_str());
    std::exit(1);
  }

  void check_cuda(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
      std::fprintf(stderr, "dwell_bench: %s: %s\n", what, cudaGetErrorString(e));
      std::exit(1);
    }
  }

  // A whole decimal byte or count; false for anything else (sign, suffix, overflow).
  bool parse_size(const char* text, std::size_t& out) {
    if (!text || *text < '0' || *text > '9') return false;
    errno = 0;
    char* end = nullptr;
    const unsigned long long value = std::strtoull(text, &end, 10);
    if (errno || *end || value > std::numeric_limits<std::size_t>::max()) return false;
    out = static_cast<std::size_t>(value);
    return true;
  }

  double median(std::vector<double> v) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    const std::size_t n = v.size();
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
  }

  // Linear interpolation between order statistics (NumPy's default percentile).
  double percentile(std::vector<double> v, double q) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    const double x = q / 100.0 * static_cast<double>(v.size() - 1);
    const std::size_t i = static_cast<std::size_t>(x);
    return i + 1 < v.size() ? v[i] + (x - static_cast<double>(i)) * (v[i + 1] - v[i]) : v.back();
  }

  double elapsed(cudaEvent_t from, cudaEvent_t to) {
    float value = 0;
    check_cuda(cudaEventElapsedTime(&value, from, to), "elapsed");
    return value * 1e-3;
  }

  std::string read(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    std::stringstream text;
    text << file.rdbuf();
    return text.str();
  }

  constexpr std::size_t kMapTensors = 4;
  std::size_t aligned(std::size_t bytes) { return (bytes + 255) / 256 * 256; }

  // The in-process consumer: the IQ stream and buffer, and in CPI mode the map's.
  struct Consumer {
    Stream* iq = nullptr;
    Stream* map = nullptr;
    std::size_t node = 0, port = 0, map_node = 0, map_port = 0;
    bool cpi_mode = false, copy = true, trace = false;
    void* sink = nullptr;
    std::size_t sink_bytes = 0;
    // Map tensors are copied into one buffer, each on a 256-byte boundary.
    void* map_sink = nullptr;
    std::size_t map_capacity = 0;
  };

  // The events one pass records: per block, and the map's.
  struct PassEvents {
    cudaEvent_t* iq_ready = nullptr;
    cudaEvent_t* done = nullptr;
    cudaEvent_t map_ready{}, map_done{};
  };

  // What one pass over the Session's blocks observed. Host times are from the pass's t0.
  struct Pass {
    std::size_t maps = 0, map_block = 0, map_bytes = 0, iq_bytes = 0, spins = 0;
    std::int64_t shape[3] = {0, 0, 0}, map_shape[3] = {0, 0, 0};
    std::array<std::size_t, kMapTensors> map_sizes{};  // bytes of each copied tensor
    double map_wall_s = 0, map_pulled_s = 0, step_host_s = 0, tnow = 0;
    std::int64_t map_epoch_ns = 0, map_block_index = 0;
    std::vector<double> pushed_s, pulled_s;
  };

  // Push every block of the current dwell, step, and hand each completed block to the
  // consumer, with no sleeps.
  Pass run_pass(Session& session, Consumer& c, const PassEvents& ev, Clock::time_point t0) {
    const std::size_t blocks = session.block_count();
    Pass pass;
    pass.pushed_s.assign(blocks, 0);
    pass.pulled_s.assign(blocks, 0);
    std::size_t next = 0, completed = 0;
    Status status{};
    while (completed < blocks) {
      while (next < blocks) {
        BlockHeader header{};
        status = session.block_at(next, header);
        if (!is_ok(status)) die("block_at", status);
        if (c.trace) std::fprintf(stderr, "push %zu\n", next);
        const StepResult r = session.push(header);
        if (c.trace) std::fprintf(stderr, "push %zu -> %d\n", next, int(r.state));
        if (r.state == StepState::accepted) {
          pass.pushed_s[next++] = seconds(t0, Clock::now());
        } else if (r.state == StepState::back_pressure)
          break;
        else
          die("push", r.status);
      }
      if (c.trace) std::fprintf(stderr, "step\n");
      const Clock::time_point t_step = Clock::now();
      const StepResult r = session.step();
      pass.step_host_s += seconds(t_step, Clock::now());
      if (c.trace) std::fprintf(stderr, "step -> %d\n", int(r.state));
      if (r.state == StepState::failed) die("step", r.status);
      bool progressed = false;
      for (;;) {
        CompletedBlock frame;
        status = session.pull(frame);
        if (c.trace && status.code != StatusCode::work_limit)
          std::fprintf(stderr, "pulled %zu\n", completed);
        if (status.code == StatusCode::work_limit) break;
        if (!is_ok(status)) die("pull", status);
        OutputLease lease;
        status = frame.output(c.node, c.port, lease);
        if (!is_ok(status)) die("output", status);
        const MessageView view = lease.view();
        if (!lease.valid() || view.data == nullptr || view.bytes < sizeof(SignalBlock)) {
          std::fprintf(stderr,
                       "dwell_bench: block %zu output invalid (valid %d, data %p, bytes %zu, "
                       "contract %u.%u)\n",
                       completed,
                       int(lease.valid()),
                       view.data,
                       view.bytes,
                       unsigned(view.contract.id),
                       unsigned(view.contract.major));
          std::exit(1);
        }
        const auto* signal = static_cast<const SignalBlock*>(view.data);
        const TensorView& t = signal->data;
        std::size_t bytes = 8;
        for (int d = 0; d < t.rank; ++d) bytes *= static_cast<std::size_t>(t.shape[d]);
        if (completed == 0) {
          for (int d = 0; d < 3 && d < t.rank; ++d) pass.shape[d] = t.shape[d];
          pass.iq_bytes = bytes;
          if (c.copy && !c.sink) {
            c.sink_bytes = bytes;
            check_cuda(cudaMalloc(&c.sink, bytes), "consumer buffer");
          }
        }
        if (c.copy && bytes > c.sink_bytes) {
          std::fprintf(stderr,
                       "dwell_bench: block %zu IQ needs %zu bytes, more than %zu\n",
                       completed,
                       bytes,
                       c.sink_bytes);
          std::exit(1);
        }
        status = lease.wait_ready(*c.iq);
        if (!is_ok(status)) die("wait_ready", status);
        check_cuda(cudaEventRecord(ev.iq_ready[completed], c.iq->handle()), "IQ ready event");
        if (c.copy)
          check_cuda(
              cudaMemcpyAsync(c.sink, t.data, bytes, cudaMemcpyDeviceToDevice, c.iq->handle()),
              "consumer copy");
        status = lease.record_use(*c.iq);
        if (!is_ok(status)) die("record_use", status);
        check_cuda(cudaEventRecord(ev.done[completed], c.iq->handle()), "done event");
        lease.reset();
        if (c.cpi_mode && frame.published(c.map_node, c.map_port)) {
          // The CPI's last block: lease the map, mark it ready, then copy every tensor.
          OutputLease map_lease;
          status = frame.output(c.map_node, c.map_port, map_lease);
          if (!is_ok(status)) die("map output", status);
          const MessageView map_view = map_lease.view();
          if (!map_lease.valid() || !map_view.data || map_view.bytes != sizeof(DetectionMapBlock) ||
              map_view.contract.id != kDetectionMapBlockId.id) {
            std::fprintf(stderr,
                         "dwell_bench: block %zu map output is not a DetectionMapBlock\n",
                         completed);
            std::exit(1);
          }
          if (pass.maps++) {
            std::fprintf(stderr,
                         "dwell_bench: a second map at block %zu; one CPI per dwell\n",
                         completed);
            std::exit(1);
          }
          pass.map_block = completed;
          const auto* block = static_cast<const DetectionMapBlock*>(map_view.data);
          const TensorView* tensors[kMapTensors] = {&block->rdmap,
                                                    &block->power,
                                                    &block->noise_estimate,
                                                    &block->rdmap_detects};
          pass.tnow = block->tnow;
          pass.map_epoch_ns = block->header.epoch.gps_ns;
          pass.map_block_index = block->header.block_index;
          status = map_lease.wait_ready(*c.map);
          if (!is_ok(status)) die("map wait_ready", status);
          check_cuda(cudaEventRecord(ev.map_ready, c.map->handle()), "map ready event");
          std::size_t needed = 0;
          for (std::size_t i = 0; i < kMapTensors; ++i) {
            const TensorView& m = *tensors[i];
            if (!m.data) continue;  // an RD envelope carries rdmap only
            pass.map_sizes[i] = dtype_size(m.dtype);
            for (int d = 0; d < m.rank; ++d)
              pass.map_sizes[i] *= static_cast<std::size_t>(m.shape[d]);
            pass.map_bytes += pass.map_sizes[i];
            needed += aligned(pass.map_sizes[i]);
          }
          for (int d = 0; d < 3 && d < block->rdmap.rank; ++d)
            pass.map_shape[d] = block->rdmap.shape[d];
          if (c.copy && !c.map_sink) {
            c.map_capacity = needed;
            check_cuda(cudaMalloc(&c.map_sink, c.map_capacity), "map consumer buffer");
          }
          if (c.copy && needed > c.map_capacity) {
            std::fprintf(stderr,
                         "dwell_bench: the map needs %zu bytes, more than --map-bytes %zu\n",
                         needed,
                         c.map_capacity);
            std::exit(1);
          }
          for (std::size_t i = 0, offset = 0; c.copy && i < kMapTensors; ++i) {
            if (!pass.map_sizes[i]) continue;
            check_cuda(cudaMemcpyAsync(static_cast<char*>(c.map_sink) + offset,
                                       tensors[i]->data,
                                       pass.map_sizes[i],
                                       cudaMemcpyDeviceToDevice,
                                       c.map->handle()),
                       "map consumer copy");
            offset += aligned(pass.map_sizes[i]);
          }
          status = map_lease.record_use(*c.map);
          if (!is_ok(status)) die("map record_use", status);
          check_cuda(cudaEventRecord(ev.map_done, c.map->handle()), "map done event");
          pass.map_pulled_s = seconds(t0, Clock::now());
          // The host's view of "map ready": nothing is left to push once the CPI has ended.
          check_cuda(cudaEventSynchronize(ev.map_ready), "map ready sync");
          pass.map_wall_s = seconds(t0, Clock::now());
          map_lease.reset();
        }
        frame.reset();
        pass.pulled_s[completed++] = seconds(t0, Clock::now());
        progressed = true;
      }
      if (!progressed) {
        ++pass.spins;
        std::this_thread::yield();
      }
    }
    return pass;
  }

  // The consumer's copy of the last map, unpadded, after its copy completed.
  void dump_map(const Consumer& c, const Pass& pass, const std::string& path) {
    std::vector<char> host;
    for (std::size_t i = 0, offset = 0; i < kMapTensors; ++i) {
      if (!pass.map_sizes[i]) continue;
      const std::size_t at = host.size();
      host.resize(at + pass.map_sizes[i]);
      check_cuda(cudaMemcpy(host.data() + at,
                            static_cast<const char*>(c.map_sink) + offset,
                            pass.map_sizes[i],
                            cudaMemcpyDeviceToHost),
                 "map dump copy");
      offset += aligned(pass.map_sizes[i]);
    }
    std::ofstream file(path, std::ios::binary);
    file.write(host.data(), static_cast<std::streamsize>(host.size()));
    if (!file) die("cannot write " + path);
  }

  // The scene's targets as configured (--targets) and the band they are kept in.
  struct Targets {
    std::int64_t anchor_ns = 0;
    double min_range_m = 0, max_range_m = 0;
    std::vector<PointTarget> rows;
  };

  Targets read_targets(const std::string& path) {
    std::istringstream text(read(path));
    Targets targets;
    std::size_t count = 0;
    if (!(text >> targets.anchor_ns >> count >> targets.min_range_m >> targets.max_range_m))
      die("--targets: bad header in " + path);
    for (std::size_t i = 0; i < count; ++i) {
      PointTarget target{};
      PointState& s = target.state;
      if (!(text >> target.target_id >> target.fluctuation_model >> s.position_m[0] >>
            s.position_m[1] >> s.position_m[2] >> s.velocity_m_per_s[0] >> s.velocity_m_per_s[1] >>
            s.velocity_m_per_s[2] >> s.effective_rcs_sqm))
        die("--targets: short target row in " + path);
      targets.rows.push_back(target);
    }
    return targets;
  }

  // The next dwell's targets: constant velocity over dt_s, then a Gaussian step in x and y
  // (a stand-in for a tracker's update). A target outside the range band, moving further
  // out of it, reverses its horizontal velocity.
  void advance(Targets& targets, double dt_s, std::mt19937_64& rng) {
    std::normal_distribution<double> position(0.0, 2.0), velocity(0.0, 0.5);
    for (PointTarget& target : targets.rows) {
      PointState& s = target.state;
      for (int i = 0; i < 3; ++i) s.position_m[i] += s.velocity_m_per_s[i] * dt_s;
      for (int i = 0; i < 2; ++i) {
        s.position_m[i] += position(rng);
        s.velocity_m_per_s[i] += velocity(rng);
      }
      const double r = std::hypot(s.position_m[0], s.position_m[1]);
      const double outward =
          s.position_m[0] * s.velocity_m_per_s[0] + s.position_m[1] * s.velocity_m_per_s[1];
      if ((r < targets.min_range_m && outward < 0) || (r > targets.max_range_m && outward > 0)) {
        s.velocity_m_per_s[0] = -s.velocity_m_per_s[0];
        s.velocity_m_per_s[1] = -s.velocity_m_per_s[1];
      }
    }
  }

  // The two 13-chip unit codes the closed loop alternates: P4 and Barker-13.
  std::vector<c128> p4_13() {
    std::vector<c128> chips;
    for (int j = 0; j < 13; ++j) {
      const double phase = std::numbers::pi * j * j / 13.0 - std::numbers::pi * j;
      chips.emplace_back(std::cos(phase), std::sin(phase));
    }
    return chips;
  }

  std::vector<c128> barker_13() {
    std::vector<c128> chips;
    for (const double sign : {1, 1, 1, 1, 1, -1, -1, 1, 1, -1, 1, -1, 1})
      chips.emplace_back(sign, 0.0);
    return chips;
  }

  // One dwell's settings for dwells.json, at round-trip precision.
  void write_dwell_settings(std::ostream& out,
                            std::size_t k,
                            const Pass& pass,
                            std::int64_t epoch_ns,
                            const Targets* targets,
                            const std::vector<c128>* code) {
    out << (k ? ",\n" : "") << "{\"dwell\":" << k << ",\"epoch_gps_ns\":" << epoch_ns
        << ",\"map_epoch_gps_ns\":" << pass.map_epoch_ns
        << ",\"map_block_index\":" << pass.map_block_index << ",\"tnow\":" << pass.tnow;
    if (targets) {
      out << ",\"anchor_gps_ns\":" << targets->anchor_ns << ",\"targets\":[";
      for (std::size_t i = 0; i < targets->rows.size(); ++i) {
        const PointTarget& t = targets->rows[i];
        const PointState& s = t.state;
        out << (i ? "," : "") << "[" << t.target_id << "," << t.fluctuation_model;
        for (double v : {s.position_m[0],
                         s.position_m[1],
                         s.position_m[2],
                         s.velocity_m_per_s[0],
                         s.velocity_m_per_s[1],
                         s.velocity_m_per_s[2],
                         s.effective_rcs_sqm})
          out << "," << v;
        out << "]";
      }
      out << "]";
    }
    out << ",\"code\":";
    if (!code) {
      out << "null";
    } else {
      out << "[";
      for (std::size_t i = 0; i < code->size(); ++i)
        out << (i ? "," : "") << "[" << (*code)[i].real() << "," << (*code)[i].imag() << "]";
      out << "]";
    }
    out << "}";
  }

  // Block 0's interval from the first push less the median of the later blocks' intervals,
  // the last (map) block left out; NaN for a CPI of two blocks or fewer.
  double first_block_excess(const std::vector<double>& ready_s) {
    if (ready_s.size() < 3) return std::numeric_limits<double>::quiet_NaN();
    std::vector<double> middle;
    for (std::size_t b = 1; b + 1 < ready_s.size(); ++b)
      middle.push_back(ready_s[b] - ready_s[b - 1]);
    return ready_s[0] - median(middle);
  }

  void write_array(std::ostream& out, const char* name, const std::vector<double>& v) {
    out << ",\"" << name << "\":[";
    for (std::size_t k = 0; k < v.size(); ++k) {
      out << (k ? "," : "");
      if (std::isfinite(v[k]))
        out << v[k];
      else
        out << "null";
    }
    out << "]";
  }
}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr,
                 "usage: dwell_bench PIPELINE.yaml OUT.json [--warm N] "
                 "[--no-consumer] [--iq-bytes N] [--map STAGE.PORT [--map-bytes N] [--dump DIR]] "
                 "[--closed-loop N --period-ns NS --targets FILE [--scene NAME] [--waveform NAME] "
                 "[--seed N]] --plugin LIB ...\n");
    return 2;
  }
  const std::string pipeline_path = argv[1];
  const std::string out_path = argv[2];
  std::vector<std::string> plugins;
  std::size_t warm = 2;
  bool consumer_copy = true;
  std::size_t map_capacity = 0, iq_capacity = 0;
  std::size_t closed_loop = 0, period_ns = 0, seed = 1;
  std::string map_endpoint, dump_dir, targets_path;
  std::string scene_model = "scene", waveform_model = "waveform";
  const auto count = [&](int& i, std::size_t& value, const char* what) {
    if (!parse_size(argv[++i], value)) {
      std::fprintf(stderr, "dwell_bench: %s\n", what);
      std::exit(2);
    }
  };
  for (int i = 3; i < argc; ++i) {
    const std::string a = argv[i];
    const bool has_value = i + 1 < argc;
    if (a == "--plugin" && has_value)
      plugins.emplace_back(argv[++i]);
    else if (a == "--warm" && has_value)
      count(i, warm, "--warm takes a count");
    else if (a == "--iq-bytes" && has_value)
      count(i, iq_capacity, "--iq-bytes takes a byte count");
    else if (a == "--no-consumer")
      consumer_copy = false;
    else if (a == "--map" && has_value)
      map_endpoint = argv[++i];
    else if (a == "--map-bytes" && has_value)
      count(i, map_capacity, "--map-bytes takes a byte count");
    else if (a == "--dump" && has_value)
      dump_dir = argv[++i];
    else if (a == "--closed-loop" && has_value)
      count(i, closed_loop, "--closed-loop takes a dwell count");
    else if (a == "--period-ns" && has_value)
      count(i, period_ns, "--period-ns takes a time in ns");
    else if (a == "--seed" && has_value)
      count(i, seed, "--seed takes a count");
    else if (a == "--targets" && has_value)
      targets_path = argv[++i];
    else if (a == "--scene" && has_value)
      scene_model = argv[++i];
    else if (a == "--waveform" && has_value)
      waveform_model = argv[++i];
    else {
      std::fprintf(stderr, "dwell_bench: unknown argument %s\n", a.c_str());
      return 2;
    }
  }
  const std::string yaml = read(pipeline_path);
  const bool cpi_mode = !map_endpoint.empty();
  const std::size_t dot = map_endpoint.find('.');
  if (cpi_mode && (dot == std::string::npos || dot == 0 || dot + 1 == map_endpoint.size())) {
    std::fprintf(stderr, "dwell_bench: --map takes STAGE.PORT\n");
    return 2;
  }
  if (!dump_dir.empty() && (!cpi_mode || !consumer_copy)) {
    std::fprintf(stderr, "dwell_bench: --dump needs --map and the consumer copy\n");
    return 2;
  }
  if (closed_loop &&
      (!cpi_mode || !consumer_copy || warm < 1 || !period_ns || targets_path.empty())) {
    std::fprintf(stderr,
                 "dwell_bench: --closed-loop needs --map, the consumer copy, --warm of at least 1,"
                 " --period-ns and --targets\n");
    return 2;
  }
  const std::string map_stage = map_endpoint.substr(0, dot),
                    map_port = map_endpoint.substr(dot + 1);
  Targets targets;
  if (closed_loop) targets = read_targets(targets_path);

  const Clock::time_point t_start = Clock::now();
  RunContextOwner context;          // outlives the session
  std::array<Stream, 2> consumers;  // IQ and map consumers; outlive the session
  Stream& consumer = consumers[0];
  Stream& map_consumer = consumers[1];
  Session session;
  config::Error error{};
  for (const std::string& p : plugins) {
    const Status s = session.load_plugin({p.c_str(), nullptr, false}, error);
    if (!is_ok(s)) die("load_plugin", s, &error);
  }
  const Clock::time_point t_loaded = Clock::now();
  std::fprintf(stderr, "dwell_bench: plugins loaded\n");
  Status status = session.configure_yaml({yaml.data(), yaml.size()}, nullptr, 0, error);
  if (!is_ok(status)) die("configure", status, &error);
  const Clock::time_point t_configured = Clock::now();
  std::fprintf(stderr, "dwell_bench: configured\n");

  status = Stream::create(0, consumer);
  if (!is_ok(status)) die("consumer stream", status);
  if (cpi_mode) {
    status = Stream::create(0, map_consumer);
    if (!is_ok(status)) die("map consumer stream", status);
  }
  status = session.set_consumer_streams({consumers.data(), cpi_mode ? 2u : 1u});
  if (!is_ok(status)) die("set_consumer_streams", status);

  // The run context as curf-run builds it: the first block's identity, a zero scene
  // frame, and clock 1 with phase reference 1 (phase 0) at the first block's epoch.
  BlockHeader first_block{};
  status = session.block_at(0, first_block);
  if (!is_ok(status)) die("block_at", status);
  const std::string context_yaml =
      "curf_run_context: {schema: 1}\nrun_id: " + std::to_string(first_block.run_id) +
      "\ndevice: 0\nscenario_id: " + std::to_string(first_block.scenario_id) +
      "\nscene_version: " + std::to_string(first_block.scene_version) +
      "\nframe: {crs: \"\", reference_anchor: [0, 0, 0], recenter_origin: [0, 0, 0]}\n"
      "clocks: [{id: 1, origin_gps_ns: " + std::to_string(first_block.epoch.gps_ns) +
      "}]\nphases: [{id: 1, clock_id: 1, origin_gps_ns: " + std::to_string(first_block.epoch.gps_ns) +
      ", phase_cycles: 0}]\n";
  status = RunContextOwner::from_yaml({context_yaml.data(), context_yaml.size()}, context, error);
  if (!is_ok(status)) die("run context", status, &error);
  RunContext run_context{};
  status = context.context(run_context);
  if (!is_ok(status)) die("run context view", status);
  status = session.prepare(run_context, context.owner(), error);
  if (!is_ok(status)) die("prepare", status, &error);
  check_cuda(cudaDeviceSynchronize(), "prepare sync");
  const Clock::time_point t_prepared = Clock::now();
  std::fprintf(stderr, "dwell_bench: prepared\n");
  PlanReport plan{};
  status = session.plan_report(plan);
  if (!is_ok(status)) die("plan_report", status);
  std::size_t free_bytes = 0, total_bytes = 0;
  check_cuda(cudaMemGetInfo(&free_bytes, &total_bytes), "memory info");
  const std::size_t used_after_prepare = total_bytes - free_bytes;

  Consumer c;
  c.iq = &consumer;
  c.map = &map_consumer;
  c.cpi_mode = cpi_mode;
  c.copy = consumer_copy;
  c.trace = std::getenv("DWELL_BENCH_TRACE") != nullptr;
  status = session.output_endpoint({"receive", 7}, {"signal", 6}, c.node, c.port);
  if (!is_ok(status)) die("output_endpoint receive.signal", status);
  if (cpi_mode) {
    status = session.output_endpoint({map_stage.data(), map_stage.size()},
                                     {map_port.data(), map_port.size()},
                                     c.map_node,
                                     c.map_port);
    if (!is_ok(status)) die("output_endpoint --map", status);
  }

  const std::size_t blocks = session.block_count();
  // Map consumer buffers: one per DetectionMapBlock tensor, carved from one allocation
  // made here (--map-bytes) or when the map arrives.
  if (cpi_mode && consumer_copy && map_capacity) {
    check_cuda(cudaMalloc(&c.map_sink, map_capacity), "map consumer buffer");
    c.map_capacity = map_capacity;
  }
  // The IQ consumer buffer: allocated here with --iq-bytes, so that no allocation falls
  // inside the timed loop, or else when the first block arrives (the dwell mode, whose
  // warm-up dwells absorb it).
  if (consumer_copy && iq_capacity) {
    check_cuda(cudaMalloc(&c.sink, iq_capacity), "consumer buffer");
    c.sink_bytes = iq_capacity;
  }
  const auto event = [] {
    cudaEvent_t e;
    check_cuda(cudaEventCreate(&e), "event");
    return e;
  };

  if (closed_loop) {
    // One prepared Session, `dwells` CPIs: dwell 0 as prepared, every later one re-armed.
    const std::size_t dwells = warm + closed_loop;
    std::vector<cudaEvent_t> iq_ready(dwells * blocks), done(dwells * blocks);
    std::vector<cudaEvent_t> rearm_event(dwells), push_event(dwells), map_ready(dwells),
        map_done(dwells);
    for (auto* list : {&iq_ready, &done, &rearm_event, &push_event, &map_ready, &map_done})
      for (cudaEvent_t& e : *list) e = event();
    const std::vector<c128> codes[2] = {p4_13(), barker_13()};
    const std::vector<c128>* code = nullptr;  // the code in effect; null: as configured
    std::vector<double> rearm_host_s(dwells, 0), dwell_wall_s(dwells, 0),
        map_copied_wall_s(dwells, 0), targets_host_s(dwells, 0), step_host_s(dwells, 0),
        spins(dwells, 0);
    std::vector<double> chips_replaced(dwells, 0);
    std::mt19937_64 rng(seed);
    std::ofstream settings;
    if (!dump_dir.empty()) {
      settings.open(dump_dir + "/dwells.json");
      settings.precision(17);
      settings << "[\n";
    }
    BlockHeader first{};
    status = session.block_at(0, first);
    if (!is_ok(status)) die("block_at", status);
    std::int64_t epoch_ns = first.epoch.gps_ns;
    const std::int64_t epoch0_ns = epoch_ns;
    Pass pass;
    Clock::time_point t_measured{};
    const Clock::time_point t_loop = Clock::now();
    for (std::size_t k = 0; k < dwells; ++k) {
      const PassEvents events{&iq_ready[k * blocks], &done[k * blocks], map_ready[k], map_done[k]};
      // Both consumer streams are idle here, so this event marks the re-arm call.
      const Clock::time_point t_dwell = Clock::now();
      if (k == warm) t_measured = t_dwell;
      check_cuda(cudaEventRecord(rearm_event[k], consumer.handle()), "re-arm event");
      if (k) {
        const std::int64_t start_ns = epoch_ns + static_cast<std::int64_t>(period_ns);
        const DwellTargets moved{{scene_model.data(), scene_model.size()},
                                 {targets.anchor_ns},
                                 {targets.rows.data(), targets.rows.size()}};
        const std::vector<c128>& chips = codes[(k / 2) % 2];
        const DwellChips replaced{{waveform_model.data(), waveform_model.size()},
                                  {chips.data(), chips.size()}};
        DwellUpdate update{};
        update.start = Epoch{start_ns};
        if (!targets.rows.empty()) update.targets = {&moved, 1};
        if (k % 2) update.chips = {&replaced, 1};
        const Clock::time_point t_rearm = Clock::now();
        status = session.rearm(update);
        rearm_host_s[k] = seconds(t_rearm, Clock::now());
        if (!is_ok(status)) die(("rearm for dwell " + std::to_string(k)).c_str(), status);
        if (k % 2) {
          code = &chips;
          chips_replaced[k] = 1;
        }
        status = session.block_at(0, first);
        if (!is_ok(status)) die("block_at", status);
        if (first.epoch.gps_ns != start_ns)
          die("the re-armed blocks do not start at the new epoch");
        epoch_ns = start_ns;
      }
      check_cuda(cudaEventRecord(push_event[k], consumer.handle()), "push event");
      pass = run_pass(session, c, events, t_dwell);
      if (pass.maps != 1 || pass.map_block + 1 != blocks)
        die("dwell " + std::to_string(k) + ": expected one map, on the last block");
      dwell_wall_s[k] = pass.map_wall_s;
      step_host_s[k] = pass.step_host_s;
      spins[k] = static_cast<double>(pass.spins);
      // The loop closes on the map: wait for its copy and for the IQ consumer.
      check_cuda(cudaEventSynchronize(map_done[k]), "map done sync");
      check_cuda(cudaStreamSynchronize(consumer.handle()), "consumer sync");
      map_copied_wall_s[k] = seconds(t_dwell, Clock::now());
      if (!dump_dir.empty()) {
        dump_map(c, pass, dump_dir + "/dwell-" + std::to_string(k) + ".map");
        write_dwell_settings(settings, k, pass, epoch_ns, &targets, code);
      }
      const Clock::time_point t_targets = Clock::now();
      const std::int64_t next_ns = epoch_ns + static_cast<std::int64_t>(period_ns);
      advance(targets, static_cast<double>(next_ns - targets.anchor_ns) * 1e-9, rng);
      targets.anchor_ns = next_ns;
      targets_host_s[k] = seconds(t_targets, Clock::now());
    }
    const Clock::time_point t_end = Clock::now();
    if (settings.is_open()) {
      settings << "\n]\n";
      settings.close();  // the process ends with _Exit, which runs no destructors
    }
    check_cuda(cudaMemGetInfo(&free_bytes, &total_bytes), "memory info");
    const std::size_t used_after_run = total_bytes - free_bytes;
    status = session.close();
    if (!is_ok(status) && status.code != StatusCode::work_limit) die("close", status);

    std::vector<double> dwell_gpu_s(dwells), push_to_map_s(dwells), map_copied_s(dwells),
        rearm_gpu_s(dwells), excess_s(dwells);
    for (std::size_t k = 0; k < dwells; ++k) {
      dwell_gpu_s[k] = elapsed(rearm_event[k], map_ready[k]);
      push_to_map_s[k] = elapsed(push_event[k], map_ready[k]);
      map_copied_s[k] = elapsed(rearm_event[k], map_done[k]);
      rearm_gpu_s[k] = elapsed(rearm_event[k], push_event[k]);
      std::vector<double> ready(blocks);
      for (std::size_t b = 0; b < blocks; ++b)
        ready[b] = elapsed(push_event[k], iq_ready[k * blocks + b]);
      excess_s[k] = first_block_excess(ready);
    }
    const auto measured = [&](const std::vector<double>& v) {
      return std::vector<double>(v.begin() + static_cast<std::ptrdiff_t>(warm), v.end());
    };
    const double loop_s = seconds(t_measured, t_end);
    std::ofstream out(out_path);
    out.precision(9);
    out << "{\"mode\":\"closed-loop\",\"blocks\":" << blocks << ",\"warm\":" << warm
        << ",\"dwells\":" << closed_loop << ",\"period_ns\":" << period_ns
        << ",\"epoch0_gps_ns\":" << epoch0_ns << ",\"targets\":" << targets.rows.size()
        << ",\"seed\":" << seed << ",\"shape\":[" << pass.shape[0] << "," << pass.shape[1] << ","
        << pass.shape[2] << "],\"iq_bytes_per_block\":" << pass.iq_bytes << ",\"map\":\""
        << map_endpoint << "\",\"map_shape\":[" << pass.map_shape[0] << "," << pass.map_shape[1]
        << "," << pass.map_shape[2] << "],\"map_bytes\":" << pass.map_bytes
        << ",\"load_s\":" << seconds(t_start, t_loaded)
        << ",\"configure_s\":" << seconds(t_loaded, t_configured)
        << ",\"prepare_s\":" << seconds(t_configured, t_prepared)
        << ",\"loop_wall_s\":" << seconds(t_loop, t_end) << ",\"measured_wall_s\":" << loop_s
        << ",\"dwell_rate_hz\":" << static_cast<double>(closed_loop) / loop_s
        << ",\"plan_device_required\":" << plan.device_required
        << ",\"plan_device_reserved\":" << plan.device_reserved
        << ",\"plan_device_budget\":" << plan.device_budget << ",\"plan_slots\":" << plan.slots
        << ",\"device_used_after_prepare\":" << used_after_prepare
        << ",\"device_used_after_run\":" << used_after_run;
    // Every dwell, warm-up included; index 0 is the prepared dwell (no re-arm).
    write_array(out, "rearm_host_s", rearm_host_s);
    write_array(out, "rearm_gpu_s", rearm_gpu_s);
    write_array(out, "chips_replaced", chips_replaced);
    write_array(out, "dwell_gpu_s", dwell_gpu_s);
    write_array(out, "dwell_wall_s", dwell_wall_s);
    write_array(out, "push_to_map_gpu_s", push_to_map_s);
    write_array(out, "map_copied_gpu_s", map_copied_s);
    write_array(out, "map_copied_wall_s", map_copied_wall_s);
    write_array(out, "first_block_excess_s", excess_s);
    write_array(out, "targets_host_s", targets_host_s);
    write_array(out, "step_host_s", step_host_s);
    write_array(out, "idle_spins", spins);
    out << "}\n";
    out.close();
    const std::vector<double> rearm = measured(rearm_host_s), dwell = measured(dwell_gpu_s);
    std::printf(
        "closed loop: %zu dwells after %zu warm-up: re-arm host %.3f ms median, %.3f p90,"
        " %.3f max; dwell %.3f ms median, %.3f p90 (first dwell %.3f); %.1f dwells/s\n",
        closed_loop,
        warm,
        median(rearm) * 1e3,
        percentile(rearm, 90) * 1e3,
        *std::max_element(rearm.begin(), rearm.end()) * 1e3,
        median(dwell) * 1e3,
        percentile(dwell, 90) * 1e3,
        dwell_gpu_s[0] * 1e3,
        static_cast<double>(closed_loop) / loop_s);
    // As in the other modes, teardown is skipped (see below).
    std::fflush(stdout);
    std::fflush(stderr);
    std::_Exit(0);
  }

  std::vector<cudaEvent_t> done(blocks), iq_ready(blocks);
  for (auto& e : done) e = event();
  for (auto& e : iq_ready) e = event();
  const PassEvents events{iq_ready.data(), done.data(), event(), event()};
  cudaEvent_t origin = event();

  const Clock::time_point t_loop = Clock::now();
  // The origin event marks the first push on the GPU clock: the consumer stream is idle.
  check_cuda(cudaEventRecord(origin, consumer.handle()), "origin");
  const Pass pass = run_pass(session, c, events, t_loop);
  check_cuda(cudaStreamSynchronize(consumer.handle()), "consumer sync");
  if (cpi_mode) check_cuda(cudaStreamSynchronize(map_consumer.handle()), "map consumer sync");
  const Clock::time_point t_end = Clock::now();
  if (cpi_mode && pass.maps != 1) {
    std::fprintf(stderr, "dwell_bench: %zu maps for %zu blocks; expected one\n", pass.maps, blocks);
    std::exit(1);
  }
  if (!dump_dir.empty()) {
    dump_map(c, pass, dump_dir + "/dwell-0.map");
    std::ofstream settings(dump_dir + "/dwells.json");
    settings.precision(17);
    settings << "[\n";
    BlockHeader first{};
    status = session.block_at(0, first);
    if (!is_ok(status)) die("block_at", status);
    write_dwell_settings(settings, 0, pass, first.epoch.gps_ns, nullptr, nullptr);
    settings << "\n]\n";
  }
  check_cuda(cudaMemGetInfo(&free_bytes, &total_bytes), "memory info");
  const std::size_t used_after_run = total_bytes - free_bytes;
  if (c.trace) std::fprintf(stderr, "synced; closing\n");
  status = session.close();
  if (c.trace) std::fprintf(stderr, "closed %d\n", int(status.code));
  if (!is_ok(status) && status.code != StatusCode::work_limit) die("close", status);

  std::vector<double> gpu_done_s(blocks);
  for (std::size_t k = 0; k < blocks; ++k) gpu_done_s[k] = elapsed(origin, done[k]);
  std::vector<double> intervals;
  for (std::size_t k = std::max<std::size_t>(warm, 1); k < blocks; ++k)
    intervals.push_back(gpu_done_s[k] - gpu_done_s[k - 1]);
  const double steady_mean = blocks > warm
                                 ? (gpu_done_s[blocks - 1] - gpu_done_s[warm - (warm > 0)]) /
                                       static_cast<double>(blocks - 1 - (warm - (warm > 0)))
                                 : 0;

  if (c.trace) std::fprintf(stderr, "writing\n");
  std::ofstream out(out_path);
  out.precision(9);
  out << "{\"blocks\":" << blocks << ",\"warm\":" << warm
      << ",\"consumer_copy\":" << (consumer_copy ? "true" : "false") << ",\"shape\":["
      << pass.shape[0] << "," << pass.shape[1] << "," << pass.shape[2] << "]"
      << ",\"iq_bytes_per_dwell\":" << pass.iq_bytes << ",\"load_s\":" << seconds(t_start, t_loaded)
      << ",\"configure_s\":" << seconds(t_loaded, t_configured)
      << ",\"prepare_s\":" << seconds(t_configured, t_prepared)
      << ",\"loop_wall_s\":" << seconds(t_loop, t_end) << ",\"first_dwell_s\":" << gpu_done_s[0]
      << ",\"steady_median_s\":" << median(intervals) << ",\"steady_mean_s\":" << steady_mean
      << ",\"steady_max_s\":"
      << (intervals.empty() ? 0 : *std::max_element(intervals.begin(), intervals.end()))
      << ",\"idle_spins\":" << pass.spins << ",\"step_host_s\":" << pass.step_host_s
      << ",\"plan_device_required\":" << plan.device_required
      << ",\"plan_device_reserved\":" << plan.device_reserved
      << ",\"plan_device_budget\":" << plan.device_budget << ",\"plan_slots\":" << plan.slots
      << ",\"device_used_after_prepare\":" << used_after_prepare
      << ",\"device_used_after_run\":" << used_after_run;
  double cpi_gpu_s = 0;
  if (cpi_mode) {
    cpi_gpu_s = elapsed(origin, events.map_ready);
    // One CPI: the run's whole timeline. The Session hands out a block once all of its
    // stages are complete, so the last block's IQ lease is ready with the map;
    // map_after_last_iq_s shows that, and sweep.py derives the map delay from the
    // per-block times of this run and of a simulation-only run instead.
    out << ",\"cpi\":{\"map\":\"" << map_endpoint << "\",\"map_block\":" << pass.map_block
        << ",\"map_shape\":[" << pass.map_shape[0] << "," << pass.map_shape[1] << ","
        << pass.map_shape[2] << "],\"map_bytes\":" << pass.map_bytes << ",\"gpu_s\":" << cpi_gpu_s
        << ",\"gpu_copied_s\":" << elapsed(origin, events.map_done)
        << ",\"wall_s\":" << pass.map_wall_s << ",\"map_pulled_s\":" << pass.map_pulled_s
        << ",\"map_after_last_iq_s\":" << elapsed(iq_ready[blocks - 1], events.map_ready) << "}";
  }
  std::vector<double> iq_ready_s(blocks);
  for (std::size_t k = 0; k < blocks; ++k) iq_ready_s[k] = elapsed(origin, iq_ready[k]);
  out << ",\"iq_ready_s\":[";
  for (std::size_t k = 0; k < blocks; ++k) out << (k ? "," : "") << iq_ready_s[k];
  out << "],\"gpu_done_s\":[";
  for (std::size_t k = 0; k < blocks; ++k) out << (k ? "," : "") << gpu_done_s[k];
  out << "],\"pulled_s\":[";
  for (std::size_t k = 0; k < blocks; ++k) out << (k ? "," : "") << pass.pulled_s[k];
  out << "]}\n";
  out.close();
  if (c.trace) std::fprintf(stderr, "written\n");
  std::printf("steady %.3f ms/dwell (median), first %.3f ms, prepare %.3f s, %zu dwells\n",
              median(intervals) * 1e3,
              gpu_done_s[0] * 1e3,
              seconds(t_configured, t_prepared),
              blocks);
  if (cpi_mode)
    std::printf("CPI map at block %zu: GPU %.3f ms, wall %.3f ms after the first push\n",
                pass.map_block,
                cpi_gpu_s * 1e3,
                pass.map_wall_s * 1e3);
  // Teardown is not measured. With 1000 point targets the SDK crashes during
  // Session/plug-in destruction after a clean close (exit 139 after main returns),
  // so the results are flushed and the process exits without destructors. The process
  // exit also frees the consumer buffers and events.
  std::fflush(stdout);
  std::fflush(stderr);
  std::_Exit(0);
}
