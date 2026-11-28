// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <iostream>
#include <limits>
#include <type_traits>
#include <vector>

#include "curf/coordinates/transform_device.hpp"
#include "curf/signal/sar_processing.hpp"
#include "tests/processing/sar_test_support.hpp"

namespace {
  using namespace curf_test;  // NOLINT(build/namespaces)
  namespace c = curf::coordinates;
  using V = std::array<double, 3>;

  /** @brief Exercise every precision pair/rank against host values, with noncompact component axes.
   */
  template <typename In, typename Out>
  void layouts(cudaStream_t stream) {
    const c::EcefEnuTransform transform(c::GeodeticAnchor{37, -122, 100});
    Buffer<In> source(32);
    Buffer<Out> destination(32);
    Buffer<std::uint32_t> flags(1);
    auto status = curf::make_tensor_descriptor(flags.data,
                                               std::array<std::int64_t, 0>{},
                                               DLDevice{kDLCUDAManaged, 0});
    for (int rank = 1; rank <= 8; ++rank) {
      std::vector<std::int64_t> shape(rank, 1), strides(rank, 16);
      const int row_stride = rank == 2 ? 1 : 16;
      if (rank > 1) strides[0] = row_stride;
      shape.back() = 3;
      strides.back() = 2;
      if (rank > 1) shape[0] = 2;
      for (int i = 0; i < 32; ++i) destination[i] = Out{123};
      for (int point = 0; point < (rank == 1 ? 1 : 2); ++point)
        for (int j = 0; j < 3; ++j)
          source[1 + point * row_stride + j * 2] =
              static_cast<In>(transform.c_record().origin_m[j] + .125 * (j + 1 + point));
      auto input = curf::make_tensor_descriptor(source.data,
                                                shape,
                                                strides,
                                                DLDevice{kDLCUDAManaged, 0},
                                                sizeof(In));
      auto output = curf::make_tensor_descriptor(destination.data,
                                                 shape,
                                                 strides,
                                                 DLDevice{kDLCUDAManaged, 0},
                                                 sizeof(Out));
      c::transform_positions<In, Out>(transform,
                                      input.dl_tensor(),
                                      output.dl_tensor(),
                                      status.dl_tensor(),
                                      c::TransformDirection::ecef_to_enu,
                                      stream);
      check(cudaStreamSynchronize(stream));
      require(flags[0] == 0, "Valid transform status");
      for (int point = 0; point < (rank == 1 ? 1 : 2); ++point) {
        const V in{static_cast<double>(source[1 + point * row_stride]),
                   static_cast<double>(source[3 + point * row_stride]),
                   static_cast<double>(source[5 + point * row_stride])};
        const auto expected = transform.position(in, c::TransformDirection::ecef_to_enu);
        for (int j = 0; j < 3; ++j)
          require(std::abs(static_cast<double>(destination[1 + point * row_stride + j * 2]) -
                           static_cast<double>(static_cast<Out>(expected[j]))) < 1e-7,
                  "Strided transform mismatch");
      }
      require(destination[0] == Out{123} && (rank == 2 || destination[2] == Out{123}),
              "Stride sentinels");
      // Both reverse direction and vector-only dispatch must preserve their distinct semantics.
      c::transform_vectors<In, Out>(transform,
                                    input.dl_tensor(),
                                    output.dl_tensor(),
                                    status.dl_tensor(),
                                    c::TransformDirection::enu_to_ecef,
                                    stream);
      check(cudaStreamSynchronize(stream));
      const V in{static_cast<double>(source[1]),
                 static_cast<double>(source[3]),
                 static_cast<double>(source[5])};
      const auto expected = transform.vector(in, c::TransformDirection::enu_to_ecef);
      for (int j = 0; j < 3; ++j)
        require(std::abs(static_cast<double>(destination[1 + j * 2]) -
                         static_cast<double>(static_cast<Out>(expected[j]))) < 1e-7,
                "Inverse vector mismatch");
      for (bool vector : {false, true}) {
        const auto direction =
            vector ? c::TransformDirection::ecef_to_enu : c::TransformDirection::enu_to_ecef;
        if (vector)
          c::transform_vectors<In, Out>(transform,
                                        input.dl_tensor(),
                                        output.dl_tensor(),
                                        status.dl_tensor(),
                                        direction,
                                        stream);
        else
          c::transform_positions<In, Out>(transform,
                                          input.dl_tensor(),
                                          output.dl_tensor(),
                                          status.dl_tensor(),
                                          direction,
                                          stream);
        check(cudaStreamSynchronize(stream));
        const auto wanted =
            vector ? transform.vector(in, direction) : transform.position(in, direction);
        for (int j = 0; j < 3; ++j)
          require(std::abs(static_cast<double>(destination[1 + j * 2]) -
                           static_cast<double>(static_cast<Out>(wanted[j]))) < 1e-7,
                  "Complete position/vector direction matrix");
      }
    }
  }

  /** @brief A point owns all component stores across nontrivial axes and a permuted output. */
  void batched_axes(cudaStream_t stream) {
    constexpr std::size_t points = 192;
    const std::array<std::int64_t, 8> shape{2, 3, 2, 2, 2, 2, 2, 3};
    std::array<std::int64_t, 8> strides{};
    strides[7] = 1;
    std::int64_t step = 3;
    for (int axis = 0; axis < 7; ++axis) {
      strides[axis] = step;
      step *= shape[axis];
    }
    const c::EcefEnuTransform t(c::GeodeticAnchor{37, -122, 100});
    Buffer<double> source(points * 3), destination(points * 3);
    Buffer<std::uint32_t> flags(1);
    for (std::size_t point = 0; point < points; ++point)
      for (int axis = 0; axis < 3; ++axis)
        source[point * 3 + axis] = t.c_record().origin_m[axis] + .125 * (point + axis);
    source[(points - 1) * 3] = std::numeric_limits<double>::quiet_NaN();
    std::fill_n(destination.data, points * 3, 123.0);
    auto in = curf::make_tensor_descriptor(source.data, shape, DLDevice{kDLCUDAManaged, 0});
    auto out =
        curf::make_tensor_descriptor(destination.data, shape, strides, DLDevice{kDLCUDAManaged, 0});
    auto status = vector_view(flags, 1);
    c::transform_positions<double, double>(t,
                                           in.dl_tensor(),
                                           out.dl_tensor(),
                                           status.dl_tensor(),
                                           c::TransformDirection::ecef_to_enu,
                                           stream);
    check(cudaStreamSynchronize(stream));
    require(flags[0] == CURF_TRANSFORM_STATUS_NONFINITE, "Batched failure status");
    for (std::size_t point = 0; point < points; ++point) {
      std::size_t remaining = point, offset = 0;
      for (int axis = 6; axis >= 0; --axis) {
        offset += (remaining % shape[axis]) * strides[axis];
        remaining /= shape[axis];
      }
      const auto expected =
          point == points - 1
              ? V{}
              : t.position({source[point * 3], source[point * 3 + 1], source[point * 3 + 2]},
                           c::TransformDirection::ecef_to_enu);
      for (int axis = 0; axis < 3; ++axis)
        require(std::abs(destination[offset + axis] - expected[axis]) < 2e-8,
                "Complete batched/permuted point coverage");
    }
  }

  /** @brief Captured controls outlive the host value; replay consumes current input payload. */
  void replay(cudaStream_t stream) {
    Buffer<double> source(3), destination(3);
    Buffer<std::uint32_t> flags(1);
    source[0] = 6378138;
    source[1] = 2;
    source[2] = 3;
    cudaGraph_t graph{}, clone{};
    {
      auto in = vector_view(source, 3), out = vector_view(destination, 3);
      auto status = vector_view(flags, 1);
      const c::EcefEnuTransform t(c::GeodeticAnchor{0, 0, 0});
      c::transform_positions<double, double>(t,
                                             in.dl_tensor(),
                                             out.dl_tensor(),
                                             status.dl_tensor(),
                                             c::TransformDirection::ecef_to_enu,
                                             stream);
      check(cudaStreamSynchronize(stream));
      destination[0] = 123;
      check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
      c::transform_positions<double, double>(t,
                                             in.dl_tensor(),
                                             out.dl_tensor(),
                                             status.dl_tensor(),
                                             c::TransformDirection::ecef_to_enu,
                                             stream);
      check(cudaStreamEndCapture(stream, &graph));
      require(destination[0] == 123, "Capture does not execute");
    }
    check(cudaGraphClone(&clone, graph));
    for (auto selected : {graph, clone}) {
      cudaGraphExec_t executable{};
      check(cudaGraphInstantiate(&executable, selected, 0));
      for (int i = 0; i < 3; ++i) {
        source[1] = 2 + i;
        flags[0] = 123;
        check(cudaGraphLaunch(executable, stream));
        check(cudaStreamSynchronize(stream));
        require(
            destination[0] == 2 + i && destination[1] == 3 && destination[2] == 1 && flags[0] == 0,
            "Replay reads current input after host transform destruction");
      }
      check(cudaGraphExecDestroy(executable));
    }
    check(cudaGraphDestroy(clone));
    check(cudaGraphDestroy(graph));
  }

  /** @brief Device data failures are distinct from synchronous descriptor/alias errors. */
  void failures(cudaStream_t stream) {
    const c::EcefEnuTransform t(c::GeodeticAnchor{0, 0, 0});
    Buffer<double> source(6);
    Buffer<float> destination(6);
    Buffer<std::uint32_t> flags(1);
    auto in = matrix(source, 2, 3, 3, 1), out = matrix(destination, 2, 3, 3, 1);
    auto status = vector_view(flags, 1);
    std::fill_n(destination.data, 6, 123.0F);
    source[0] = std::numeric_limits<double>::quiet_NaN();
    source[3] = 1e39;
    source[4] = 0;
    source[5] = 0;
    c::transform_positions<double, float>(t,
                                          in.dl_tensor(),
                                          out.dl_tensor(),
                                          status.dl_tensor(),
                                          c::TransformDirection::ecef_to_enu,
                                          stream);
    check(cudaStreamSynchronize(stream));
    require(flags[0] == 3, "Both nonfinite and narrowing overflow flags");
    for (int i = 0; i < 6; ++i) require(destination[i] == 0, "Whole failed triple is zero");
    flags[0] = 123;
    require(curf_transform_positions(&t.c_record(),
                                     &in.dl_tensor(),
                                     &in.dl_tensor(),
                                     &status.dl_tensor(),
                                     CURF_TRANSFORM_ECEF_TO_ENU,
                                     stream,
                                     nullptr) == CURF_ERROR_INVALID_ARGUMENT,
            "Reject alias before submission");
    require(flags[0] == 123, "Validation preserves status");
    auto invalid = in.dl_tensor();
    invalid.dtype.code = kDLInt;
    require(curf_transform_positions(&t.c_record(),
                                     &invalid,
                                     &out.dl_tensor(),
                                     &status.dl_tensor(),
                                     CURF_TRANSFORM_ECEF_TO_ENU,
                                     stream,
                                     nullptr) == CURF_ERROR_INVALID_ARGUMENT,
            "Reject unsupported dtype");
    require(curf_transform_positions(&t.c_record(),
                                     &in.dl_tensor(),
                                     &out.dl_tensor(),
                                     &status.dl_tensor(),
                                     0,
                                     stream,
                                     nullptr) == CURF_ERROR_INVALID_ARGUMENT,
            "Reject invalid direction");
    bool refused = false;
    try {
      c::transform_positions<float, float>(t,
                                           in.dl_tensor(),
                                           out.dl_tensor(),
                                           status.dl_tensor(),
                                           c::TransformDirection::ecef_to_enu,
                                           stream);
    } catch (const curf::Error&) {
      refused = true;
    }
    require(refused && flags[0] == 123, "C++ precision check precedes submission");
    const std::array<std::int64_t, 2> empty_shape{0, 3};
    auto empty_in = curf::make_tensor_descriptor(static_cast<double*>(nullptr),
                                                 empty_shape,
                                                 DLDevice{kDLCUDAManaged, 0});
    auto empty_out = curf::make_tensor_descriptor(static_cast<float*>(nullptr),
                                                  empty_shape,
                                                  DLDevice{kDLCUDAManaged, 0});
    c::transform_positions<double, float>(t,
                                          empty_in.dl_tensor(),
                                          empty_out.dl_tensor(),
                                          status.dl_tensor(),
                                          c::TransformDirection::ecef_to_enu,
                                          stream);
    check(cudaStreamSynchronize(stream));
    require(flags[0] == 0, "Empty collection clears status without point work");
  }

  /** @brief Every family pair shares the established rank/layout and precision contract. */
  template <typename In, typename Out>
  void cartesian_layouts(cudaStream_t stream) {
    const std::array<double, 9> axes{.36, .48, -.8, -.8, .6, 0, .48, .64, .6};
    const std::array<c::CartesianFrame, 4> frames{
        c::CartesianFrame::ecef(),
        c::CartesianFrame(c::CoordinateFrameType::enu, c::GeodeticAnchor{37, -122, 100}),
        c::CartesianFrame(c::CoordinateFrameType::ned, c::GeodeticAnchor{-13, 180, -100}),
        c::CartesianFrame(V{6378137.001, -500000, 1234567}, axes)};
    Buffer<In> source(32);
    Buffer<Out> destination(32);
    Buffer<std::uint32_t> flags(1);
    auto status = vector_view(flags, 1);
    for (const auto& from : frames)
      for (const auto& to : frames) {
        const c::CartesianTransform t(from, to);
        for (int rank = 1; rank <= 8; ++rank) {
          std::vector<std::int64_t> shape(rank, 1), strides(rank, 16);
          shape.back() = 3;
          strides.back() = 2;
          if (rank > 1) shape[0] = 2;
          for (int point = 0; point < (rank == 1 ? 1 : 2); ++point)
            for (int j = 0; j < 3; ++j)
              source[1 + point * 16 + j * 2] = static_cast<In>(.125 * (point + j + 1));
          auto in = curf::make_tensor_descriptor(source.data,
                                                 shape,
                                                 strides,
                                                 DLDevice{kDLCUDAManaged, 0},
                                                 sizeof(In));
          auto out = curf::make_tensor_descriptor(destination.data,
                                                  shape,
                                                  strides,
                                                  DLDevice{kDLCUDAManaged, 0},
                                                  sizeof(Out));
          for (bool vector : {false, true}) {
            std::fill_n(destination.data, 32, Out{123});
            if (vector)
              c::transform_vectors<In, Out>(t,
                                            in.dl_tensor(),
                                            out.dl_tensor(),
                                            status.dl_tensor(),
                                            stream);
            else
              c::transform_positions<In, Out>(t,
                                              in.dl_tensor(),
                                              out.dl_tensor(),
                                              status.dl_tensor(),
                                              stream);
            check(cudaStreamSynchronize(stream));
            require(flags[0] == 0, "Cartesian numerical status");
            for (int point = 0; point < (rank == 1 ? 1 : 2); ++point) {
              const V input{static_cast<double>(source[1 + point * 16]),
                            static_cast<double>(source[3 + point * 16]),
                            static_cast<double>(source[5 + point * 16])};
              const auto expected = vector ? t.vector(input) : t.position(input);
              for (int j = 0; j < 3; ++j) {
                const double wanted = static_cast<Out>(expected[j]);
                const double tolerance = std::is_same_v<Out, float>
                                             ? 2 * std::numeric_limits<float>::epsilon() *
                                                   std::max(1.0, std::abs(wanted))
                                             : 5e-9;
                require(std::abs(destination[1 + point * 16 + j * 2] - wanted) <= tolerance,
                        "Cartesian precision/layout matrix");
              }
            }
            require(destination[0] == Out{123} && destination[2] == Out{123},
                    "Cartesian sentinels");
          }
        }
      }
  }

  /** @brief Captured controls outlive both frame/transform records and descriptor metadata. */
  void cartesian_replay(cudaStream_t stream) {
    Buffer<double> source(3), destination(3);
    Buffer<std::uint32_t> flags(1);
    source[0] = 6378138;
    source[1] = 2;
    source[2] = 3;
    destination[0] = 123;
    cudaGraph_t graph{}, clone{};
    {
      const auto earth = c::CartesianFrame::ecef();
      const c::CartesianFrame ned(c::CoordinateFrameType::ned, c::GeodeticAnchor{0, 0, 0});
      const c::CartesianTransform t(earth, ned);
      auto in = vector_view(source, 3), out = vector_view(destination, 3);
      auto status = vector_view(flags, 1);
      check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
      c::transform_positions<double, double>(t,
                                             in.dl_tensor(),
                                             out.dl_tensor(),
                                             status.dl_tensor(),
                                             stream);
      check(cudaStreamEndCapture(stream, &graph));
    }
    require(destination[0] == 123, "Cartesian capture does not execute");
    check(cudaGraphClone(&clone, graph));
    for (auto selected : {graph, clone}) {
      cudaGraphExec_t executable{};
      check(cudaGraphInstantiate(&executable, selected, 0));
      for (int repeat = 0; repeat < 3; ++repeat) {
        source[2] = 3 + repeat;
        flags[0] = 123;
        check(cudaGraphLaunch(executable, stream));
        check(cudaStreamSynchronize(stream));
        require(destination[0] == 3 + repeat && destination[1] == 2 && destination[2] == -1 &&
                    flags[0] == 0,
                "Cartesian graph/clone changing payload");
      }
      check(cudaGraphExecDestroy(executable));
    }
    check(cudaGraphDestroy(clone));
    check(cudaGraphDestroy(graph));
  }

  /** @brief Generic transforms retain transactional submission and per-triple numerical failures.
   */
  void cartesian_failures(cudaStream_t stream) {
    const c::CartesianTransform t(
        c::CartesianFrame::ecef(),
        c::CartesianFrame(c::CoordinateFrameType::ned, c::GeodeticAnchor{0, 0, 0}));
    Buffer<double> source(6);
    Buffer<float> destination(6);
    Buffer<std::uint32_t> flags(1);
    auto in = matrix(source, 2, 3, 3, 1), out = matrix(destination, 2, 3, 3, 1);
    auto status = vector_view(flags, 1);
    source[0] = std::numeric_limits<double>::quiet_NaN();
    source[1] = source[2] = source[4] = source[5] = 0;
    source[3] = 1e39;
    std::fill_n(destination.data, 6, 123.0F);
    c::transform_positions<double, float>(t,
                                          in.dl_tensor(),
                                          out.dl_tensor(),
                                          status.dl_tensor(),
                                          stream);
    check(cudaStreamSynchronize(stream));
    require(flags[0] == 3, "Cartesian nonfinite/overflow status");
    for (int i = 0; i < 6; ++i) require(destination[i] == 0, "Cartesian whole-triple placeholder");
    flags[0] = 123;
    require(curf_cartesian_transform_positions(&t.c_record(),
                                               &in.dl_tensor(),
                                               &in.dl_tensor(),
                                               &status.dl_tensor(),
                                               stream,
                                               nullptr) == CURF_ERROR_INVALID_ARGUMENT &&
                flags[0] == 123,
            "Cartesian alias rejection preserves status");
    auto bad = in.dl_tensor();
    bad.dtype.code = kDLInt;
    require(curf_cartesian_transform_positions(&t.c_record(),
                                               &bad,
                                               &out.dl_tensor(),
                                               &status.dl_tensor(),
                                               stream,
                                               nullptr) == CURF_ERROR_INVALID_ARGUMENT,
            "Cartesian invalid dtype");
    bool refused = false;
    try {
      c::transform_positions<float, float>(t,
                                           in.dl_tensor(),
                                           out.dl_tensor(),
                                           status.dl_tensor(),
                                           stream);
    } catch (const curf::Error&) {
      refused = true;
    }
    require(refused && flags[0] == 123, "Cartesian explicit precision refusal");
    const std::array<std::int64_t, 2> shape{0, 3};
    auto empty_in = curf::make_tensor_descriptor(static_cast<double*>(nullptr),
                                                 shape,
                                                 DLDevice{kDLCUDAManaged, 0});
    auto empty_out = curf::make_tensor_descriptor(static_cast<float*>(nullptr),
                                                  shape,
                                                  DLDevice{kDLCUDAManaged, 0});
    c::transform_positions<double, float>(t,
                                          empty_in.dl_tensor(),
                                          empty_out.dl_tensor(),
                                          status.dl_tensor(),
                                          stream);
    check(cudaStreamSynchronize(stream));
    require(flags[0] == 0, "Cartesian empty collection");
  }

  /** @brief Independent long-double formation checks rotation/translation and curved points. */
  void formation(cudaStream_t stream) {
    constexpr int pulses = 3, bins = 33, pixels = 6;
    constexpr double frequency = 9.6e9;
    const c::EcefEnuTransform t(c::GeodeticAnchor{37, -122, 100});
    Buffer<double> ecef_positions(pulses * 3), ecef_references(pulses * 3), ecef_points(pixels * 3);
    Buffer<double> enu_positions(pulses * 3), enu_references(pulses * 3), enu_points(pixels * 3);
    Buffer<std::complex<float>> samples(pulses * bins), image(pixels);
    Buffer<std::uint32_t> flags(1);
    for (int pulse = 0; pulse < pulses; ++pulse) {
      const auto antenna =
          t.position({-12. + pulse * 12, -8000, 10000}, c::TransformDirection::enu_to_ecef);
      for (int j = 0; j < 3; ++j) {
        ecef_positions[pulse * 3 + j] = antenna[j];
        ecef_references[pulse * 3 + j] = t.c_record().origin_m[j];
      }
      for (int bin = 0; bin < bins; ++bin)
        samples[pulse * bins + bin] = {1 + .01F * bin, .02F * pulse - .005F * bin};
    }
    for (int pixel = 0; pixel < pixels; ++pixel) {
      const double east = (pixel % 3 - 1) * 4, north = (pixel / 3 - .5) * 4;
      // Nonzero sag deliberately prevents a tangent-plane-only test from passing unnoticed.
      const auto point = t.position({east, north, -(east * east + north * north) / 12700000},
                                    c::TransformDirection::enu_to_ecef);
      for (int j = 0; j < 3; ++j) ecef_points[pixel * 3 + j] = point[j];
    }
    auto ep = matrix(ecef_positions, pulses, 3, 3, 1),
         er = matrix(ecef_references, pulses, 3, 3, 1);
    auto lp = matrix(enu_positions, pulses, 3, 3, 1), lr = matrix(enu_references, pulses, 3, 3, 1);
    const std::array<std::int64_t, 3> shape{2, 3, 3};
    auto ex = curf::make_tensor_descriptor(ecef_points.data, shape, DLDevice{kDLCUDAManaged, 0});
    auto lx = curf::make_tensor_descriptor(enu_points.data, shape, DLDevice{kDLCUDAManaged, 0});
    auto status = vector_view(flags, 1);
    c::transform_positions<double, double>(t,
                                           ep.dl_tensor(),
                                           lp.dl_tensor(),
                                           status.dl_tensor(),
                                           c::TransformDirection::ecef_to_enu,
                                           stream);
    c::transform_positions<double, double>(t,
                                           er.dl_tensor(),
                                           lr.dl_tensor(),
                                           status.dl_tensor(),
                                           c::TransformDirection::ecef_to_enu,
                                           stream);
    c::transform_positions<double, double>(t,
                                           ex.dl_tensor(),
                                           lx.dl_tensor(),
                                           status.dl_tensor(),
                                           c::TransformDirection::ecef_to_enu,
                                           stream);
    check(cudaStreamSynchronize(stream));
    require(flags[0] == 0, "Formation coordinates transformed");
    auto profiles = matrix(samples, pulses, bins, bins, 1), out = matrix(image, 2, 3, 3, 1);
    const c::CoordinateFrame ecef(c::CoordinateFrameType::ecef, c::Ellipsoid::wgs84);
    std::array<Z, pixels> truth{};
    std::array<L, pixels> mass{};
    for (int pixel = 0; pixel < pixels; ++pixel)
      for (int pulse = 0; pulse < pulses; ++pulse) {
        L distance = 0, reference = 0;
        for (int j = 0; j < 3; ++j) {
          const L dx = static_cast<L>(ecef_positions[pulse * 3 + j]) - ecef_points[pixel * 3 + j];
          const L dr =
              static_cast<L>(ecef_positions[pulse * 3 + j]) - ecef_references[pulse * 3 + j];
          distance += dx * dx;
          reference += dr * dr;
        }
        const L delta = std::sqrt(distance) - std::sqrt(reference), index = delta + 16;
        require(index >= 0 && index < bins - 1, "Oracle profile support");
        const int low = static_cast<int>(std::floor(index));
        const L fraction = index - low;
        const Z value = ((1 - fraction) * wide(samples[pulse * bins + low]) +
                         fraction * wide(samples[pulse * bins + low + 1])) *
                        polar(4 * pi * frequency * delta / speed);
        truth[pixel] += value;
        mass[pixel] += std::abs(value);
      }
    std::array<Z, pixels> ecef_image{};
    using curf::signal::BackprojectionBackend;
    struct Route {
      bool local;
      BackprojectionBackend backend;
    };
    constexpr Route routes[]{{false, BackprojectionBackend::direct_fp64},
                             {true, BackprojectionBackend::direct_fp64},
                             {true, BackprojectionBackend::block_taylor_fast}};
    for (const auto& [local, backend] : routes) {
      const bool taylor = backend == BackprojectionBackend::block_taylor_fast;
      curf::signal::backproject<float, double>(profiles.dl_tensor(),
                                               local ? lp.dl_tensor() : ep.dl_tensor(),
                                               local ? lr.dl_tensor() : er.dl_tensor(),
                                               local ? lx.dl_tensor() : ex.dl_tensor(),
                                               local ? t.frame() : ecef,
                                               out.dl_tensor(),
                                               1,
                                               -16,
                                               frequency,
                                               backend,
                                               stream);
      check(cudaStreamSynchronize(stream));
      for (int pixel = 0; pixel < pixels; ++pixel) {
        require(
            std::abs(wide(image[pixel]) - truth[pixel]) / mass[pixel] < (taylor ? 5e-4L : 2e-5L),
            "ECEF/ENU physical formation budget");
        if (!local)
          ecef_image[pixel] = wide(image[pixel]);
        else if (!taylor)
          require(std::abs(wide(image[pixel]) - ecef_image[pixel]) / mass[pixel] < 2e-5L,
                  "Accurate ECEF and ENU formation agree");
      }
    }
  }
}  // namespace

int main() {
  try {
    Stream stream;
    layouts<float, float>(stream.value);
    layouts<float, double>(stream.value);
    layouts<double, float>(stream.value);
    layouts<double, double>(stream.value);
    cartesian_layouts<float, float>(stream.value);
    cartesian_layouts<float, double>(stream.value);
    cartesian_layouts<double, float>(stream.value);
    cartesian_layouts<double, double>(stream.value);
    cartesian_replay(stream.value);
    cartesian_failures(stream.value);
    batched_axes(stream.value);
    replay(stream.value);
    failures(stream.value);
    formation(stream.value);
    std::cout << "ECEF/ENU GPU layout, precision, numerical status and replay checks pass\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
