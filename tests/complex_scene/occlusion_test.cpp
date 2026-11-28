// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// GPU checks of the complex-scene mesh occlusion
// (<curf/simulation/complex_scene/mesh_occlusion.hpp>): known segments with exact outcomes,
// frames and anchor, a margin-filtered random set against an FP64 reference, chunking and
// determinism, the mesh checks and the error paths. The executable links only the tracer library,
// the contracts and cudart, and adds no complex_scene include directory
// (occlusion_header_test.cpp). The first argument names the check; ctest registers each as
// complex_scene.occlusion.<check>.

#include <cstring>
#include <functional>
#include <limits>

#include "occlusion_support.hpp"

namespace {

  using namespace occlusion_test;
  using curf::StatusCode;

  using Counts = std::array<std::uint64_t, 3>;  // masked, shadowed, undetermined

  constexpr double kExclusion_m = 1e-3;  // random set: edge and end distance
  constexpr double kExclusionCosine = 1e-3;
  constexpr std::size_t kRandomCount = 100003;
  constexpr std::size_t kChunkingCount = 10007;

  // A stream for one check, destroyed at the end.
  struct Stream {
    cudaStream_t handle = nullptr;
    Stream() { cudaStreamCreateWithFlags(&handle, cudaStreamNonBlocking); }
    ~Stream() { cudaStreamDestroy(handle); }
  };

  // The two known-segment meshes, posed with every scene origin offset by `offset`.
  struct Scene {
    TestMesh box_mesh = box();
    TestMesh tetra_mesh = tetra();
    explicit Scene(const Vec3& offset = {0, 0, 0}) {
      pose_box(box_mesh, offset);
      pose_tetra(tetra_mesh, offset);
    }
    std::vector<const curf::IRigidMesh*> meshes() const { return {&box_mesh, &tetra_mesh}; }
    std::vector<const TestMesh*> test_meshes() const { return {&box_mesh, &tetra_mesh}; }
  };

  cs::OcclusionSettings settings_for(std::int64_t segments,
                                     bool classes,
                                     std::int64_t chunk = std::int64_t{1} << 21) {
    cs::OcclusionSettings settings;
    settings.max_frames = 2;
    settings.max_segments = segments;
    settings.chunk_segments = chunk;
    settings.count_classes = classes;
    return settings;
  }

  // The last occlude's blocked flags, after the stream's work.
  std::vector<std::uint8_t> blocked_of(const cs::MeshOcclusion& occlusion,
                                       std::size_t count,
                                       cudaStream_t stream) {
    std::vector<std::uint8_t> out(count, 0xff);
    cudaStreamSynchronize(stream);
    if (count > 0) cudaMemcpy(out.data(), occlusion.blocked(), count, cudaMemcpyDeviceToHost);
    return out;
  }

  Counts counts_of(cs::MeshOcclusion& occlusion,
                   cudaStream_t stream,
                   Checks& check,
                   const std::string& what) {
    Counts counts{};
    check.ok(occlusion.class_counts(stream, counts[0], counts[1], counts[2]),
             what + " class_counts");
    return counts;
  }

  std::string text(const Counts& counts) {
    return "(" + std::to_string(counts[0]) + ", " + std::to_string(counts[1]) + ", " +
           std::to_string(counts[2]) + ")";
  }

  // Prepare, pose at kTimes and occlude every segment of `source`.
  struct Run {
    std::vector<std::uint8_t> blocked;
    Counts counts{};
  };

  Run run_once(Checks& check,
               const Scene& scene,
               const DeviceSegments& source,
               const cs::OcclusionSettings& settings,
               const std::string& what) {
    Stream stream;
    cs::MeshOcclusion occlusion;
    const auto meshes = scene.meshes();
    check.ok(occlusion.prepare(meshes, settings), what + " prepare");
    check.ok(occlusion.pose_frames({kEpochNs}, kTimes, 2, stream.handle), what + " pose_frames");
    check.ok(occlusion.occlude(source, source.size(), stream.handle), what + " occlude");
    Run run;
    run.blocked = blocked_of(occlusion, static_cast<std::size_t>(source.size()), stream.handle);
    run.counts = counts_of(occlusion, stream.handle, check, what);
    return run;
  }

  // ---- Known segments ----

  int known_segments() {
    Checks check("known_segments");
    const Scene scene;
    const std::vector<Segment> segments = known_segment_list();

    // The FP64 reference reproduces the frozen table with its margins.
    for (std::uint32_t frame = 0; frame < 2; ++frame) {
      const auto triangles = posed_triangles(scene.test_meshes(), kTimes[frame]);
      for (int k = 0; k < 9; ++k) {
        const Reference ref = reference(segment_ray(segments[9 * frame + k]), triangles, 2);
        const std::string name = "K" + std::to_string(k + 1) + " frame " + std::to_string(frame);
        check.expect(ref.blocked == (kKnownBlocked[frame][k] == 1), name + ": reference blocked");
        if (ref.blocked)
          check.expect(ref.masked == (kKnownClass[frame][k] == 0), name + ": reference class");
        check.expect(ref.edge_distance_m >= 0.1, name + ": edge margin");
        check.expect(ref.end_distance_m >= 0.1, name + ": end margin");
        check.expect(!ref.blocked || ref.smallest_cosine >= 0.577, name + ": cosine margin");
      }
    }

    // All 18 in one occlude, classes on.
    const DeviceSegments all(segments);
    Stream stream;
    cs::MeshOcclusion occlusion;
    const auto meshes = scene.meshes();
    check.ok(occlusion.prepare(meshes, settings_for(18, true)), "prepare");
    check.ok(occlusion.pose_frames({kEpochNs}, kTimes, 2, stream.handle), "pose_frames");
    check.ok(occlusion.occlude(all, 18, stream.handle), "occlude");
    const auto blocked = blocked_of(occlusion, 18, stream.handle);
    for (std::size_t i = 0; i < 18; ++i)
      check.expect(blocked[i] == kKnownBlocked[i / 9][i % 9],
                   "segment " + std::to_string(i) + " blocked " + std::to_string(blocked[i]));
    const Counts counts = counts_of(occlusion, stream.handle, check, "all");
    std::cout << "known_segments: all 18 counts " << text(counts) << "\n";
    check.expect(counts == Counts{2, 5, 0},
                 "all 18: counts " + text(counts) + ", expected (2, 5, 0)");

    // Each frame alone (posed again: counts run from the last pose_frames).
    const Counts expected[2] = {{1, 2, 0}, {1, 3, 0}};
    for (std::uint32_t frame = 0; frame < 2; ++frame) {
      const DeviceSegments one(
          std::vector<Segment>(segments.begin() + 9 * frame, segments.begin() + 9 * (frame + 1)));
      check.ok(occlusion.pose_frames({kEpochNs}, kTimes, 2, stream.handle), "pose_frames again");
      check.ok(occlusion.occlude(one, 9, stream.handle), "occlude one frame");
      const auto alone = blocked_of(occlusion, 9, stream.handle);
      for (int k = 0; k < 9; ++k)
        check.expect(alone[k] == kKnownBlocked[frame][k],
                     "frame " + std::to_string(frame) + " alone: K" + std::to_string(k + 1));
      const Counts frame_counts = counts_of(occlusion, stream.handle, check, "one frame");
      std::cout << "known_segments: frame " << frame << " counts " << text(frame_counts) << "\n";
      check.expect(frame_counts == expected[frame],
                   "frame " + std::to_string(frame) + " alone: counts " + text(frame_counts));
    }

    // Classes off: the same blocked, zero counts.
    const Run off = run_once(check, scene, all, settings_for(18, false), "classes off");
    check.expect(off.blocked == blocked, "classes off: blocked differs");
    check.expect(off.counts == Counts{0, 0, 0}, "classes off: counts " + text(off.counts));
    return check.finish();
  }

  // ---- Frames and anchor ----

  bool same_bits(const std::vector<double>& a, const double* b, std::size_t count) {
    return a.size() == count && std::memcmp(a.data(), b, count * sizeof(double)) == 0;
  }

  int frames_and_anchor() {
    Checks check("frames_and_anchor");
    const std::vector<Segment> segments = known_segment_list();
    const DeviceSegments source(segments);

    // 1. Anchor: every scene origin at A + c, frames relative to A.
    const Vec3 anchor{-4096.25, 8192.5, 64.0};
    const Scene plain;
    const Scene shifted(anchor);
    cs::OcclusionSettings settings = settings_for(18, true);
    const Run reference_run = run_once(check, plain, source, settings, "anchor 0");
    for (int axis = 0; axis < 3; ++axis) settings.anchor_m[axis] = anchor[axis];
    const Run anchored = run_once(check, shifted, source, settings, "anchor A");
    check.expect(anchored.blocked == reference_run.blocked, "anchor A: blocked differs");
    check.expect(anchored.counts == reference_run.counts, "anchor A: counts differ");

    // 2. Calls, and 3. re-posing with the times swapped.
    const Scene scene;
    Stream stream;
    cs::MeshOcclusion occlusion;
    const auto meshes = scene.meshes();
    check.ok(occlusion.prepare(meshes, settings_for(18, true)), "prepare");
    const auto check_calls = [&](std::size_t calls, const double* times, const std::string& what) {
      for (const TestMesh* mesh : scene.test_meshes()) {
        check.expect(mesh->calls().size() == calls, what + ": one mesh_poses call per mesh");
        if (mesh->calls().size() != calls) continue;
        const PoseCall& call = mesh->calls().back();
        check.expect(
            call.count == 2 && call.epoch_ns == kEpochNs && same_bits(call.times_s, times, 2),
            what + ": mesh_poses count, epoch and times");
      }
    };
    check.ok(occlusion.pose_frames({kEpochNs}, kTimes, 2, stream.handle), "pose_frames");
    check_calls(1, kTimes, "first pose_frames");
    check.ok(occlusion.occlude(source, 18, stream.handle), "occlude");
    const auto first = blocked_of(occlusion, 18, stream.handle);
    counts_of(occlusion, stream.handle, check, "first");

    const double swapped[2] = {kTimes[1], kTimes[0]};
    check.ok(occlusion.pose_frames({kEpochNs}, swapped, 2, stream.handle), "pose_frames swapped");
    check_calls(2, swapped, "second pose_frames");
    check.ok(occlusion.occlude(source, 18, stream.handle), "occlude swapped");
    const auto second = blocked_of(occlusion, 18, stream.handle);
    for (std::size_t i = 0; i < 18; ++i) {
      check.expect(first[i] == kKnownBlocked[i / 9][i % 9],
                   "first pose: segment " + std::to_string(i));
      check.expect(second[i] == kKnownBlocked[1 - i / 9][i % 9],
                   "swapped pose: segment " + std::to_string(i));
    }
    const Counts counts = counts_of(occlusion, stream.handle, check, "swapped");
    check.expect(counts == Counts{2, 5, 0}, "swapped: counts " + text(counts));
    return check.finish();
  }

  // ---- The margin-filtered random set: reference, chunking, determinism ----

  struct KeptSet {
    std::vector<Segment> segments;
    std::vector<std::uint8_t> blocked;  // FP64 reference
    Counts counts{};                    // reference masked, shadowed, 0
  };

  KeptSet kept_random_set(const Scene& scene) {
    const std::vector<Segment> all = random_segments(kRandomCount);
    const std::vector<PosedTriangle> triangles[2] = {
        posed_triangles(scene.test_meshes(), kTimes[0]),
        posed_triangles(scene.test_meshes(), kTimes[1])};
    KeptSet kept;
    std::size_t dropped = 0, blocked = 0;
    for (const Segment& segment : all) {
      const Reference ref = reference(segment_ray(segment), triangles[segment.frame], 2);
      if (ref.edge_distance_m < kExclusion_m || ref.end_distance_m < kExclusion_m ||
          (ref.blocked && ref.smallest_cosine < kExclusionCosine)) {
        ++dropped;
        continue;
      }
      kept.segments.push_back(segment);
      kept.blocked.push_back(ref.blocked ? 1 : 0);
      if (ref.blocked) {
        ++blocked;
        ++kept.counts[ref.masked ? 0 : 1];
      }
    }
    std::cout << "random set: N " << all.size() << ", dropped " << dropped << " ("
              << 100.0 * static_cast<double>(dropped) / static_cast<double>(all.size())
              << " %), kept " << kept.segments.size() << ", blocked " << blocked << ", reference "
              << text(kept.counts) << "\n";
    return kept;
  }

  int random_reference() {
    Checks check("random_reference");
    const Scene scene;
    const KeptSet kept = kept_random_set(scene);
    check.expect(kRandomCount - kept.segments.size() <= kRandomCount / 100,
                 "more than 1 % dropped");
    const DeviceSegments source(kept.segments);
    const auto count = static_cast<std::int64_t>(kept.segments.size());
    const Run run = run_once(check, scene, source, settings_for(count, true), "random");
    std::size_t mismatches = 0;
    for (std::size_t i = 0; i < kept.blocked.size(); ++i)
      mismatches += run.blocked[i] != kept.blocked[i];
    std::cout << "random_reference: " << mismatches << " blocked mismatches, counts "
              << text(run.counts) << "\n";
    check.expect(mismatches == 0, std::to_string(mismatches) + " blocked mismatches");
    check.expect(run.counts == kept.counts,
                 "counts " + text(run.counts) + ", reference " + text(kept.counts));
    return check.finish();
  }

  int chunking() {
    Checks check("chunking");
    const Scene scene;
    KeptSet kept = kept_random_set(scene);
    kept.segments.resize(std::min(kChunkingCount, kept.segments.size()));
    const auto count = static_cast<std::int64_t>(kept.segments.size());
    check.expect(count == static_cast<std::int64_t>(kChunkingCount),
                 "fewer kept segments than 10 007");
    DeviceSegments source(kept.segments);
    Run first_run;
    bool have_first = false;
    for (const std::int64_t chunk :
         {std::int64_t{7}, std::int64_t{1000}, std::int64_t{10007}, std::int64_t{1} << 21}) {
      const std::string name = "chunk " + std::to_string(chunk);
      std::vector<std::pair<std::int64_t, std::int64_t>> sequence;
      for (std::int64_t first = 0; first < count; first += chunk)
        sequence.push_back({first, std::min(chunk, count - first)});
      for (const bool classes : {true, false}) {
        source.clear_log();
        const Run run = run_once(check,
                                 scene,
                                 source,
                                 settings_for(count, classes, chunk),
                                 name + (classes ? " classes" : " no classes"));
        auto expected = sequence;
        if (classes) expected.insert(expected.end(), sequence.begin(), sequence.end());
        check.expect(source.log() == expected,
                     name + ": fill sequence (" + std::to_string(source.log().size()) + " calls, " +
                         std::to_string(expected.size()) + " expected)");
        if (!classes) continue;
        std::cout << "chunking: " << name << " counts " << text(run.counts) << ", fills "
                  << source.log().size() << "\n";
        if (!have_first) {
          first_run = run;
          have_first = true;
          continue;
        }
        check.expect(run.blocked == first_run.blocked, name + ": blocked differs from chunk 7");
        check.expect(run.counts == first_run.counts, name + ": counts differ from chunk 7");
      }
    }
    return check.finish();
  }

  int determinism() {
    Checks check("determinism");
    const Scene scene;
    const KeptSet kept = kept_random_set(scene);
    const DeviceSegments source(kept.segments);
    const auto count = static_cast<std::int64_t>(kept.segments.size());
    const auto meshes = scene.meshes();
    Stream stream;

    cs::MeshOcclusion occlusion;
    check.ok(occlusion.prepare(meshes, settings_for(count, true)), "prepare");
    check.ok(occlusion.pose_frames({kEpochNs}, kTimes, 2, stream.handle), "pose_frames");
    check.ok(occlusion.occlude(source, count, stream.handle), "occlude 1");
    const auto first = blocked_of(occlusion, kept.segments.size(), stream.handle);
    const Counts first_counts = counts_of(occlusion, stream.handle, check, "occlude 1");

    // A second occlude on the same frames: the counts add up since the last pose_frames.
    check.ok(occlusion.occlude(source, count, stream.handle), "occlude 2");
    check.expect(blocked_of(occlusion, kept.segments.size(), stream.handle) == first,
                 "second occlude: blocked differs");
    const Counts total = counts_of(occlusion, stream.handle, check, "occlude 2");
    check.expect(total == Counts{2 * first_counts[0], 2 * first_counts[1], 2 * first_counts[2]},
                 "second occlude: counts " + text(total) + " are not twice " + text(first_counts));

    // A fresh object.
    const Run fresh = run_once(check, scene, source, settings_for(count, true), "fresh");
    check.expect(fresh.blocked == first, "fresh object: blocked differs");
    check.expect(fresh.counts == first_counts, "fresh object: counts differ");

    // pose_frames again with the same times (refit).
    check.ok(occlusion.pose_frames({kEpochNs}, kTimes, 2, stream.handle), "pose_frames refit");
    check.ok(occlusion.occlude(source, count, stream.handle), "occlude refit");
    check.expect(blocked_of(occlusion, kept.segments.size(), stream.handle) == first,
                 "refit: blocked differs");
    const Counts refit = counts_of(occlusion, stream.handle, check, "refit");
    check.expect(refit == first_counts, "refit: counts " + text(refit));
    std::cout << "determinism: counts " << text(first_counts) << "\n";
    return check.finish();
  }

  // ---- Mesh checks and error paths ----

  bool same(const cs::MeshCheck& a, cs::MeshDefect defect, std::int64_t count) {
    return a.defect == defect && a.count == count;
  }

  int mesh_checks() {
    Checks check("mesh_checks");
    check.expect(cs::MeshOcclusion::available(), "available() is false");
    const TestMesh b = box(), t = tetra(), o = open_box(), bare_mesh = bare(), none = empty();
    check.expect(same(cs::MeshOcclusion::check_mesh(b), cs::MeshDefect::none, 0), "box");
    check.expect(same(cs::MeshOcclusion::check_mesh(t), cs::MeshDefect::none, 0), "tetra");
    check.expect(same(cs::MeshOcclusion::check_mesh(o), cs::MeshDefect::open_edges, 3), "open");
    check.expect(same(cs::MeshOcclusion::check_mesh(bare_mesh), cs::MeshDefect::no_triangles, 0),
                 "bare");
    check.expect(same(cs::MeshOcclusion::check_mesh(none), cs::MeshDefect::no_triangles, 0),
                 "no vertices");
    for (const curf::IRigidMesh* bad : {static_cast<const curf::IRigidMesh*>(&o),
                                        static_cast<const curf::IRigidMesh*>(&bare_mesh)}) {
      cs::MeshOcclusion occlusion;
      const std::vector<const curf::IRigidMesh*> meshes{&b, bad};
      check.status(occlusion.prepare(meshes, settings_for(1, true)),
                   StatusCode::invalid_argument,
                   "prepare with a refused mesh");
      check.expect(!occlusion.prepared(), "prepared() after a refused mesh");
    }
    return check.finish();
  }

  int error_paths() {
    Checks check("error_paths");
    Scene scene;
    const auto meshes = scene.meshes();
    const DeviceSegments source(known_segment_list());
    Stream stream;
    const auto refused = [&](const std::vector<const curf::IRigidMesh*>& list,
                             const cs::OcclusionSettings& settings,
                             const std::string& what) {
      cs::MeshOcclusion occlusion;
      check.status(occlusion.prepare(list, settings), StatusCode::invalid_argument, what);
      check.expect(!occlusion.prepared(), what + ": prepared()");
    };
    cs::OcclusionSettings settings = settings_for(18, true);
    refused({}, settings, "prepare: empty span");
    refused({&scene.box_mesh, nullptr}, settings, "prepare: null mesh");
    settings.max_frames = 0;
    refused(meshes, settings, "prepare: max_frames 0");
    settings = settings_for(0, true);
    refused(meshes, settings, "prepare: max_segments 0");
    settings = settings_for(18, true, 0);
    refused(meshes, settings, "prepare: chunk_segments 0");
    settings = settings_for(18, true);
    settings.anchor_m[1] = std::numeric_limits<double>::quiet_NaN();
    refused(meshes, settings, "prepare: NaN anchor");
    {
      cs::MeshOcclusion occlusion;
      check.ok(occlusion.prepare(meshes, settings_for(18, true)), "prepare");
      check.status(occlusion.prepare(meshes, settings_for(18, true)),
                   StatusCode::invalid_argument,
                   "prepare: second call");
      check.expect(occlusion.prepared() && occlusion.mesh_count() == 2, "first prepare kept");
    }

    // pose_frames.
    {
      cs::MeshOcclusion occlusion;
      check.status(occlusion.pose_frames({kEpochNs}, kTimes, 2, stream.handle),
                   StatusCode::invalid_argument,
                   "pose_frames before prepare");
      check.ok(occlusion.prepare(meshes, settings_for(18, true)), "prepare");
      check.status(occlusion.occlude(source, 18, stream.handle),
                   StatusCode::invalid_argument,
                   "occlude before pose_frames");
      check.status(occlusion.pose_frames({kEpochNs}, kTimes, -1, stream.handle),
                   StatusCode::invalid_argument,
                   "pose_frames: frames -1");
      check.status(occlusion.pose_frames({kEpochNs}, nullptr, 2, stream.handle),
                   StatusCode::invalid_argument,
                   "pose_frames: null times");
      const double three[3] = {kTimes[0], kTimes[1], kTimes[0]};
      check.status(occlusion.pose_frames({kEpochNs}, three, 3, stream.handle),
                   StatusCode::work_limit,
                   "pose_frames: frames > max_frames");
      const double unknown[2] = {kTimes[0], 0.3};
      check.status(occlusion.pose_frames({kEpochNs}, unknown, 2, stream.handle),
                   StatusCode::not_supported,
                   "pose_frames: unknown time");
      check.status(occlusion.occlude(source, 18, stream.handle),
                   StatusCode::invalid_argument,
                   "occlude after a failed pose_frames");
      check.ok(occlusion.pose_frames({kEpochNs}, nullptr, 0, stream.handle), "pose_frames: 0");
      check.status(occlusion.occlude(source, 18, stream.handle),
                   StatusCode::invalid_argument,
                   "occlude after pose_frames 0");

      // occlude.
      check.ok(occlusion.pose_frames({kEpochNs}, kTimes, 2, stream.handle), "pose_frames");
      check.status(occlusion.occlude(source, -1, stream.handle),
                   StatusCode::invalid_argument,
                   "occlude: count -1");
      check.status(occlusion.occlude(source, 19, stream.handle),
                   StatusCode::work_limit,
                   "occlude: count > max_segments");

      // The counts must be read before the next pose_frames.
      check.ok(occlusion.occlude(source, 18, stream.handle), "occlude");
      check.status(occlusion.pose_frames({kEpochNs}, kTimes, 2, stream.handle),
                   StatusCode::invalid_argument,
                   "pose_frames with unread counts");
      const Counts counts = counts_of(occlusion, stream.handle, check, "unread counts");
      check.expect(counts == Counts{2, 5, 0}, "unread counts: " + text(counts));
      check.ok(occlusion.pose_frames({kEpochNs}, kTimes, 2, stream.handle),
               "pose_frames after reading the counts");

      // After reset.
      cudaStreamSynchronize(stream.handle);
      occlusion.reset();
      check.expect(!occlusion.prepared(), "reset: prepared()");
      check.expect(occlusion.blocked() == nullptr, "reset: blocked()");
      check.status(occlusion.pose_frames({kEpochNs}, kTimes, 2, stream.handle),
                   StatusCode::invalid_argument,
                   "reset: pose_frames");
    }

    // A source failing at chunk 2 (chunks of 5): its status after exactly two fills.
    {
      const DeviceSegments failing(known_segment_list(), 2);
      cs::MeshOcclusion occlusion;
      check.ok(occlusion.prepare(meshes, settings_for(18, true, 5)), "prepare");
      check.ok(occlusion.pose_frames({kEpochNs}, kTimes, 2, stream.handle), "pose_frames");
      check.status(occlusion.occlude(failing, 18, stream.handle),
                   StatusCode::internal,
                   "occlude: failing source");
      check.expect(failing.log().size() == 2,
                   "failing source: " + std::to_string(failing.log().size()) + " fills");
      const Counts counts = counts_of(occlusion, stream.handle, check, "failing source");
      check.expect(counts == Counts{0, 0, 0}, "failing source: counts " + text(counts));
    }
    return check.finish();
  }

  // ---- The frame check and the frames x meshes refusal ----

  int frame_check() {
    Checks check("frame_check");
    const Scene scene;
    const auto meshes = scene.meshes();
    const std::vector<Segment> segments = known_segment_list();
    const DeviceSegments all(segments);
    Stream stream;

    // Without check_frames: the known-segment outcome, no frame errors (no counting kernel ran).
    {
      cs::MeshOcclusion occlusion;
      check.ok(occlusion.prepare(meshes, settings_for(18, true)), "off: prepare");
      check.ok(occlusion.pose_frames({kEpochNs}, kTimes, 2, stream.handle), "off: pose_frames");
      check.ok(occlusion.occlude(all, 18, stream.handle), "off: occlude");
      const auto blocked = blocked_of(occlusion, 18, stream.handle);
      for (std::size_t i = 0; i < 18; ++i)
        check.expect(
            blocked[i] == kKnownBlocked[i / 9][i % 9],
            "off: segment " + std::to_string(i) + " blocked " + std::to_string(blocked[i]));
      const Counts counts = counts_of(occlusion, stream.handle, check, "off");
      check.expect(counts == Counts{2, 5, 0},
                   "off: counts " + text(counts) + ", expected (2, 5, 0)");
      std::uint64_t errors = 99;
      check.ok(occlusion.frame_errors(stream.handle, errors), "off: frame_errors");
      check.expect(errors == 0, "off: frame errors " + std::to_string(errors));
    }

    // With check_frames, every index valid: the same blocked and counts, 0 errors.
    {
      cs::OcclusionSettings settings = settings_for(18, true);
      settings.check_frames = true;
      cs::MeshOcclusion occlusion;
      check.ok(occlusion.prepare(meshes, settings), "valid: prepare");
      check.ok(occlusion.pose_frames({kEpochNs}, kTimes, 2, stream.handle), "valid: pose_frames");
      check.ok(occlusion.occlude(all, 18, stream.handle), "valid: occlude");
      const auto blocked = blocked_of(occlusion, 18, stream.handle);
      for (std::size_t i = 0; i < 18; ++i)
        check.expect(
            blocked[i] == kKnownBlocked[i / 9][i % 9],
            "valid: segment " + std::to_string(i) + " blocked " + std::to_string(blocked[i]));
      const Counts counts = counts_of(occlusion, stream.handle, check, "valid");
      check.expect(counts == Counts{2, 5, 0}, "valid: counts " + text(counts));
      std::uint64_t errors = 99;
      check.ok(occlusion.frame_errors(stream.handle, errors), "valid: frame_errors");
      std::cout << "frame_check: every index valid, frame errors " << errors << "\n";
      check.expect(errors == 0, "valid: frame errors " + std::to_string(errors) + ", expected 0");
    }

    // With check_frames, 7 indices set to 2 while 2 frames are posed: exactly 7. Three frames are
    // posed first, so frame 2's structure exists and the trace of those segments stays defined.
    {
      std::vector<Segment> wrong = segments;
      for (const std::size_t index : {0, 2, 4, 9, 11, 13, 17}) wrong[index].frame = 2;
      const DeviceSegments source(wrong);
      cs::OcclusionSettings settings = settings_for(18, false);
      settings.max_frames = 3;
      settings.check_frames = true;
      cs::MeshOcclusion occlusion;
      const double three[3] = {kTimes[0], kTimes[1], kTimes[1]};
      check.ok(occlusion.prepare(meshes, settings), "wrong: prepare");
      check.ok(occlusion.pose_frames({kEpochNs}, three, 3, stream.handle), "wrong: pose 3 frames");
      check.ok(occlusion.pose_frames({kEpochNs}, kTimes, 2, stream.handle), "wrong: pose 2 frames");
      check.ok(occlusion.occlude(source, 18, stream.handle), "wrong: occlude");
      std::uint64_t errors = 0;
      check.ok(occlusion.frame_errors(stream.handle, errors), "wrong: frame_errors");
      std::cout << "frame_check: 7 indices at 2 of 2 posed frames, frame errors " << errors << "\n";
      check.expect(errors == 7, "wrong: frame errors " + std::to_string(errors) + ", expected 7");
      // Accumulated over occlude calls, cleared by pose_frames.
      check.ok(occlusion.occlude(source, 18, stream.handle), "wrong: occlude again");
      check.ok(occlusion.frame_errors(stream.handle, errors), "wrong: frame_errors again");
      check.expect(errors == 14, "wrong: two calls, frame errors " + std::to_string(errors));
      check.ok(occlusion.pose_frames({kEpochNs}, kTimes, 2, stream.handle), "wrong: pose again");
      check.ok(occlusion.frame_errors(stream.handle, errors), "wrong: frame_errors after pose");
      check.expect(errors == 0, "wrong: after pose_frames, frame errors " + std::to_string(errors));
    }

    // max_frames x meshes above 2^32 - 1: refused before anything is built.
    {
      cs::OcclusionSettings settings = settings_for(18, false);
      settings.max_frames = std::int64_t{1} << 31;
      cs::MeshOcclusion occlusion;
      check.status(occlusion.prepare(meshes, settings),
                   StatusCode::invalid_argument,
                   "prepare: max_frames 2^31 x 2 meshes");
      check.expect(!occlusion.prepared(), "refused prepare: prepared()");
    }
    return check.finish();
  }

}  // namespace

int main(int argc, char** argv) {
  const std::string check = argc > 1 ? argv[1] : "";
  const std::map<std::string, std::function<int()>> checks{
      {"known_segments", known_segments},
      {"frames_and_anchor", frames_and_anchor},
      {"random_reference", random_reference},
      {"chunking", chunking},
      {"determinism", determinism},
      {"mesh_checks", mesh_checks},
      {"error_paths", error_paths},
      {"frame_check", frame_check},
  };
  const auto found = checks.find(check);
  if (found == checks.end()) {
    std::cerr << "usage: curf_complex_scene_occlusion_test <check>\n";
    return 2;
  }
  return found->second();
}
