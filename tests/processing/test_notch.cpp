// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <limits>
#include <vector>

#include "curf/signal/notch.hpp"
#include "tests/processing/sar_test_support.hpp"

namespace {
  using namespace curf_test;  // NOLINT(build/namespaces)

  template <typename T>
  void numerical(int rank, int doppler, bool cyclic, bool centered, int direction, bool taper) {
    using namespace curf::signal;
    constexpr int ranges = 3;
    const int batches = rank == 2 ? 1 : 2, count = batches * doppler * ranges;
    Stream stream;
    Buffer<std::complex<T>> input(count + 2), output(count + 2);
    Buffer<T> velocities(2 * doppler + 2);
    Buffer<std::uint32_t> flags(batches);
    std::vector<std::int64_t> shape(rank, 1), strides(rank, 1);
    if (rank > 2) {
      shape[0] = batches;
      strides[0] = doppler * ranges;
    }
    shape[rank - 2] = doppler;
    shape[rank - 1] = ranges;
    strides[rank - 2] = 1;
    strides[rank - 1] = doppler;
    const auto in = curf::make_tensor_descriptor(input.data,
                                                 shape,
                                                 strides,
                                                 DLDevice{kDLCUDAManaged, 0},
                                                 sizeof(std::complex<T>));
    const auto out = curf::make_tensor_descriptor(output.data,
                                                  shape,
                                                  DLDevice{kDLCUDAManaged, 0},
                                                  sizeof(std::complex<T>));
    const auto axis = curf::make_tensor_descriptor(velocities.data,
                                                   std::array<std::int64_t, 1>{doppler},
                                                   std::array<std::int64_t, 1>{2},
                                                   DLDevice{kDLCUDAManaged, 0},
                                                   sizeof(T));
    const std::vector<std::int64_t> prefix(shape.begin(), shape.end() - 2);
    const auto status =
        curf::make_tensor_descriptor(flags.data, prefix, DLDevice{kDLCUDAManaged, 0});
    const auto ordering = centered ? SpectrumOrdering::centered : SpectrumOrdering::uncentered;
    const double center = taper ? 7.15 : .15, stop = taper ? .3 : 0, transition = taper ? 1.2 : 0;
    const auto requirements = velocity_notch_requirements<T>(in.dl_tensor(),
                                                             axis.dl_tensor(),
                                                             center,
                                                             stop,
                                                             transition,
                                                             cyclic,
                                                             ordering);
    require(requirements.output.shape == shape && requirements.validation_status &&
                requirements.validation_status->shape == prefix &&
                requirements.validation_status->storage_bytes == batches * sizeof(std::uint32_t),
            "Notch primary/per-item status sizing mismatch");
    cudaGraph_t graph{};
    cudaGraphExec_t executable{};
    check(cudaStreamBeginCapture(stream.value, cudaStreamCaptureModeThreadLocal));
    velocity_notch<T>(in.dl_tensor(),
                      axis.dl_tensor(),
                      out.dl_tensor(),
                      status.dl_tensor(),
                      center,
                      stop,
                      transition,
                      cyclic,
                      ordering,
                      stream.value);
    check(cudaStreamEndCapture(stream.value, &graph));
    check(cudaGraphInstantiate(&executable, graph, 0));
    for (int iteration = 0; iteration < 3; ++iteration) {
      std::vector<L> canonical(doppler), actual_axis(doppler);
      for (int j = 0; j < doppler; ++j) {
        const L coordinate = cyclic ? .5L * (j - doppler / 2) : .2L * j * j + .3L * j - 1;
        canonical[j] = static_cast<T>(direction * coordinate + .125L * iteration);
        const int storage = centered ? j : (j + (doppler + 1) / 2) % doppler;
        actual_axis[storage] = canonical[j];
        velocities[1 + 2 * storage] = static_cast<T>(canonical[j]);
      }
      for (int j = 0; j < count; ++j)
        input[j + 1] = {static_cast<T>(1 + .0625 * j), static_cast<T>(.25 - .03125 * j)};
      for (int j = 0; j < batches; ++j) flags[j] = UINT32_MAX;
      output[0] = output[count + 1] = {99, 0};
      if (iteration == 1) velocities[1] = std::numeric_limits<T>::quiet_NaN();
      check(cudaGraphLaunch(executable, stream.value));
      check(cudaStreamSynchronize(stream.value));
      for (int j = 0; j < batches; ++j)
        require(flags[j] == (iteration == 1 ? CURF_NOTCH_STATUS_NONFINITE_AXIS : 0),
                "Notch status failed invalid-to-valid replay refresh");
      int nearest = 0;
      L minimum = std::numeric_limits<L>::infinity();
      const L period = doppler * .5L;
      for (int j = 0; j < doppler; ++j) {
        L distance = std::abs(canonical[j] - center);
        if (cyclic && doppler > 1)
          distance = std::abs(std::remainder(canonical[j] - center, period));
        if (distance < minimum) {
          minimum = distance;
          nearest = centered ? j : (j + (doppler + 1) / 2) % doppler;
        }
      }
      for (int j = 0; j < count; ++j) {
        const int batch = j / (doppler * ranges), bin = (j / ranges) % doppler, range = j % ranges;
        L distance = std::abs(actual_axis[bin] - center);
        if (cyclic && doppler > 1)
          distance = std::abs(std::remainder(actual_axis[bin] - center, period));
        L gain = 1;
        if (iteration == 1 || bin == nearest || distance <= stop)
          gain = 0;
        else if (transition > 0 && distance < stop + transition)
          gain = .5L * (1 - std::cos(pi * (distance - stop) / transition));
        const Z expected = wide(input[1 + batch * doppler * ranges + bin + range * doppler]) *
                           static_cast<L>(static_cast<T>(gain));
        const L budget = std::is_same_v<T, float> ? 3e-6L : 4e-14L;
        require(std::abs(wide(output[j + 1]) - expected) < budget * (1 + std::abs(expected)),
                "Notch gain/distance/ordering/phase mismatch");
      }
      require(output[0] == std::complex<T>{99, 0} && output[count + 1] == std::complex<T>{99, 0},
              "Notch output guard changed");
    }
    check(cudaGraphExecDestroy(executable));
    check(cudaGraphDestroy(graph));
  }

  void wide_transition() {
    using namespace curf::signal;
    Stream stream;
    Buffer<std::complex<double>> input(2), output(2);
    Buffer<double> velocities(2);
    Buffer<std::uint32_t> flags(1);
    const auto in = matrix(input, 2, 1, 1, 1), out = matrix(output, 2, 1, 1, 1);
    const auto axis = vector_view(velocities, 2), status = vector_view(flags, 1);
    input[0] = {2, -4};
    input[1] = {2, -4};
    velocities[0] = 0;
    velocities[1] = 8e307;
    velocity_notch<double>(in.dl_tensor(),
                           axis.dl_tensor(),
                           out.dl_tensor(),
                           status.dl_tensor(),
                           0,
                           0,
                           1.6e308,
                           false,
                           SpectrumOrdering::centered,
                           stream.value);
    check(cudaStreamSynchronize(stream.value));
    require(flags[0] == 0 && output[0] == std::complex<double>{} &&
                std::abs(wide(output[1]) - Z{1, -2}) < 2e-15L,
            "Wide finite notch transition overflowed instead of producing half gain");
  }

  void invalid_axes() {
    using namespace curf::signal;
    Stream stream;
    Buffer<std::complex<float>> input(5), output(5);
    Buffer<float> velocities(5);
    Buffer<std::uint32_t> flags(1);
    const auto in = curf::make_tensor_descriptor(input.data,
                                                 std::array<std::int64_t, 2>{5, 1},
                                                 DLDevice{kDLCUDAManaged, 0});
    const auto out = curf::make_tensor_descriptor(output.data,
                                                  std::array<std::int64_t, 2>{5, 1},
                                                  DLDevice{kDLCUDAManaged, 0});
    const auto axis = vector_view(velocities, 5), status = vector_view(flags, 1);
    for (int kind = 0; kind < 3; ++kind) {
      for (int j = 0; j < 5; ++j) velocities[j] = j;
      if (kind == 0) velocities[2] = 3.5;
      if (kind == 1) velocities[2] = 1;
      if (kind == 2)
        for (int j = 0; j < 5; ++j) velocities[j] = 0;
      velocity_notch<float>(in.dl_tensor(),
                            axis.dl_tensor(),
                            out.dl_tensor(),
                            status.dl_tensor(),
                            stream.value);
      check(cudaStreamSynchronize(stream.value));
      const auto wanted = kind == 0 || kind == 1 ? CURF_NOTCH_STATUS_NONMONOTONIC_AXIS
                                                 : CURF_NOTCH_STATUS_INVALID_SPACING;
      require((flags[0] & wanted) != 0, "Invalid notch axis was not reported");
      for (int j = 0; j < 5; ++j)
        require(output[j] == std::complex<float>{}, "Invalid notch output not zero");
    }
    const float uneven[5]{-3, -2, -.5, 1, 3};
    for (int j = 0; j < 5; ++j) velocities[j] = uneven[j];
    velocity_notch<float>(in.dl_tensor(),
                          axis.dl_tensor(),
                          out.dl_tensor(),
                          status.dl_tensor(),
                          stream.value);
    check(cudaStreamSynchronize(stream.value));
    require(flags[0] == CURF_NOTCH_STATUS_NONUNIFORM_AXIS, "Cyclic nonuniform axis was admitted");
    require(curf_velocity_notch(&in.dl_tensor(),
                                &axis.dl_tensor(),
                                &in.dl_tensor(),
                                &status.dl_tensor(),
                                0,
                                0,
                                0,
                                1,
                                CURF_SPECTRUM_CENTERED,
                                stream.value,
                                nullptr) == CURF_ERROR_INVALID_ARGUMENT,
            "Notch admitted undocumented primary alias");
  }
  void generated_and_empty() {
    Stream stream;
    Buffer<std::complex<float>> input(8), output(8);
    Buffer<float> velocities(8);
    Buffer<std::uint32_t> flags(1);
    const auto in = curf::make_tensor_descriptor(input.data,
                                                 std::array<std::int64_t, 2>{8, 1},
                                                 DLDevice{kDLCUDAManaged, 0});
    const auto out = curf::make_tensor_descriptor(output.data,
                                                  std::array<std::int64_t, 2>{8, 1},
                                                  DLDevice{kDLCUDAManaged, 0});
    const auto axis = vector_view(velocities, 8), status = vector_view(flags, 1);
    for (int j = 0; j < 8; ++j) {
      velocities[j] = static_cast<float>((j - 4) * -.123456789);
      input[j] = {1, .5};
    }
    curf::signal::velocity_notch<float>(in.dl_tensor(),
                                        axis.dl_tensor(),
                                        out.dl_tensor(),
                                        status.dl_tensor(),
                                        stream.value);
    check(cudaStreamSynchronize(stream.value));
    require(flags[0] == 0 && output[4] == std::complex<float>{},
            "Rounded descending axis failed admission/default notch");
    auto empty_in = in.dl_tensor(), empty_out = out.dl_tensor();
    std::int64_t shape[2]{8, 0};
    empty_in.shape = empty_out.shape = shape;
    empty_in.data = empty_out.data = nullptr;
    flags[0] = UINT32_MAX;
    require(curf_velocity_notch(&empty_in,
                                &axis.dl_tensor(),
                                &empty_out,
                                &status.dl_tensor(),
                                0,
                                0,
                                0,
                                1,
                                CURF_SPECTRUM_CENTERED,
                                stream.value,
                                nullptr) == CURF_SUCCESS,
            "Empty-range notch failed");
    check(cudaStreamSynchronize(stream.value));
    require(flags[0] == 0, "Empty-range notch did not initialize status");
  }
}  // namespace

int main() {
  try {
    wide_transition();
    invalid_axes();
    generated_and_empty();
    for (int rank : {2, 4, 17})
      for (int doppler : {1, 7, 8})
        for (bool cyclic : {false, true})
          for (bool centered : {false, true})
            for (int direction : {-1, 1})
              for (bool taper : {false, true}) {
                numerical<float>(rank, doppler, cyclic, centered, direction, taper);
                numerical<double>(rank, doppler, cyclic, centered, direction, taper);
              }
    std::puts("Independent physical notch, ordering, per-item status and replay checks passed");
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
