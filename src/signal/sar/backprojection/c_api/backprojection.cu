// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <limits>
#include <stdexcept>

#include "common/processing/c_api_guard.hpp"
#include "common/processing/cuda_tensor.hpp"
#include "curf/error.hpp"
#include "curf/features.h"
#include "curf/signal/sar.h"
#include "signal/sar/backprojection/request.hpp"

namespace {
  struct MidpointSelection {
    curf_midpoint_options options;
    curf_backprojection_backend experimental = 0;
  };

  MidpointSelection fresh_selection(curf_backprojection_backend backend, cudaStream_t stream) {
#if CURF_HAS_EXPERIMENTAL_BACKPROJECTION
    if (curf::detail::is_experimental_backprojection(backend)) {
      curf::detail::reject_capture(stream);
      return {{}, backend};
    }
#else
    static_cast<void>(stream);
#endif
    return {curf::detail::midpoint_preset(backend)};
  }

  void effective_center(const DLTensor* profiles,
                        const DLTensor* positions,
                        const DLTensor* references,
                        const DLTensor* weights,
                        const curf_image_grid* grid,
                        const DLTensor* points,
                        const curf_coordinate_frame* frame,
                        const DLTensor* image,
                        double spacing,
                        double origin,
                        double frequency,
                        const MidpointSelection& selection,
                        cudaStream_t stream) {
    curf::detail::validate_midpoint_options(selection.options);
    if (!profiles || !positions || profiles->dtype.code != kDLComplex ||
        positions->dtype.code != kDLFloat) {
      throw std::invalid_argument("Backprojection requires complex samples and real geometry");
    }
    const auto submit = [&]<typename T, typename G>() {
      curf::detail::PointView view{};
      if (!grid && (frame || points)) {
        curf_error diagnostic = CURF_ERROR_INIT;
        const auto status = curf_coordinate_frame_validate(frame, &diagnostic);
        if (status != CURF_SUCCESS) throw curf::Error(status, diagnostic);
        view = curf::detail::point_view(points, sizeof(G) * 8);
      }
      const auto request = curf::detail::backprojection_request<T, G>(profiles,
                                                                      positions,
                                                                      references,
                                                                      weights,
                                                                      grid,
                                                                      image,
                                                                      spacing,
                                                                      origin,
                                                                      frequency,
                                                                      stream,
                                                                      false,
                                                                      view.data ? &view : nullptr);
#if CURF_HAS_EXPERIMENTAL_BACKPROJECTION
      if (selection.experimental) {
        curf::detail::launch_experimental_backprojection<T, G>(selection.experimental,
                                                               request,
                                                               stream);
        return;
      }
#endif
      const auto prepared = curf::detail::prepare_backprojection_profile<T, G>(selection.options,
                                                                               request,
                                                                               stream,
                                                                               weights != nullptr);
      curf::detail::launch_backprojection_profile<T, G>(selection.options,
                                                        request,
                                                        prepared,
                                                        stream);
    };
    if (profiles->dtype.bits == 64 && positions->dtype.bits == 32) {
      submit.template operator()<float, float>();
    } else if (profiles->dtype.bits == 64 && positions->dtype.bits == 64) {
      submit.template operator()<float, double>();
    } else if (profiles->dtype.bits == 128 && positions->dtype.bits == 64) {
      submit.template operator()<double, double>();
    } else {
      throw std::invalid_argument("Unsupported SAR sample/geometry precision pair");
    }
  }

  const curf_midpoint_options& checked_options(const curf_midpoint_options* options) {
    if (!options) throw std::invalid_argument("Midpoint formation options are required");
    return *options;
  }

  template <typename T>
  void explicit_tx_rx(const DLTensor* profiles,
                      const DLTensor* tx,
                      const DLTensor* rx,
                      const DLTensor* references,
                      const DLTensor* weights,
                      const curf_image_grid* grid,
                      const curf::detail::PointView* points,
                      const DLTensor* image,
                      double spacing,
                      double origin,
                      double frequency,
                      const curf_backprojection_config& config,
                      cudaStream_t stream) {
    const auto request = curf::detail::backprojection_request<T, double>(profiles,
                                                                         tx,
                                                                         references,
                                                                         weights,
                                                                         grid,
                                                                         image,
                                                                         spacing,
                                                                         origin,
                                                                         frequency,
                                                                         stream,
                                                                         false,
                                                                         points);
    const auto receiver = curf::detail::receiver_view(rx, request);
    curf::detail::validate_two_leg_request(config, request);
    curf::detail::launch_two_leg_backprojection<T>(config, request, receiver, stream);
  }
  void configured(const DLTensor* profiles,
                  const DLTensor* tx_or_center,
                  const DLTensor* rx,
                  const DLTensor* references,
                  const DLTensor* weights,
                  const curf_image_grid* grid,
                  const DLTensor* points,
                  const curf_coordinate_frame* frame,
                  const DLTensor* image,
                  double spacing,
                  double origin,
                  double frequency,
                  const curf_backprojection_config* config,
                  cudaStream_t stream) {
    if (!config) throw std::invalid_argument("Backprojection configuration is required");
    if (config->model == CURF_BACKPROJECTION_EFFECTIVE_CENTER) {
      if (rx || config->minimum_leg_range_m != 0) {
        throw std::invalid_argument(
            "Effective-centre formation takes one trajectory and no leg bound");
      }
      effective_center(profiles,
                       tx_or_center,
                       references,
                       weights,
                       grid,
                       points,
                       frame,
                       image,
                       spacing,
                       origin,
                       frequency,
                       fresh_selection(config->backend, stream),
                       stream);
      return;
    }
    if (config->model != CURF_BACKPROJECTION_EXPLICIT_TX_RX) {
      curf::detail::unsupported("Unknown backprojection propagation model");
    }
    if (config->backend != CURF_BACKPROJECTION_DIRECT_FP64 &&
        config->backend != CURF_BACKPROJECTION_BLOCK_TAYLOR_TWO_LEG_FP64) {
      curf::detail::unsupported("Backend does not support explicit Tx/Rx formation");
    }
    curf::detail::PointView view{};
    if (points || frame) {
      curf_error diagnostic = CURF_ERROR_INIT;
      const auto status = curf_coordinate_frame_validate(frame, &diagnostic);
      if (status != CURF_SUCCESS) throw curf::Error(status, diagnostic);
      view = curf::detail::point_view(points, 64);
    }
    const auto* explicit_points = view.data ? &view : nullptr;
    if (!profiles || profiles->dtype.code != kDLComplex) {
      throw std::invalid_argument("Tx/Rx formation requires complex samples");
    }
    if (profiles->dtype.bits == 64) {
      explicit_tx_rx<float>(profiles,
                            tx_or_center,
                            rx,
                            references,
                            weights,
                            grid,
                            explicit_points,
                            image,
                            spacing,
                            origin,
                            frequency,
                            *config,
                            stream);
    } else if (profiles->dtype.bits == 128) {
      explicit_tx_rx<double>(profiles,
                             tx_or_center,
                             rx,
                             references,
                             weights,
                             grid,
                             explicit_points,
                             image,
                             spacing,
                             origin,
                             frequency,
                             *config,
                             stream);
    } else {
      throw std::invalid_argument("Unsupported Tx/Rx sample precision");
    }
  }
}  // namespace

/// @brief Dispatch the three admitted sample/geometry pairs to the shared formation kernel.
extern "C" curf_status curf_backproject(const DLTensor* profiles,
                                        const DLTensor* positions,
                                        const DLTensor* references,
                                        const DLTensor* weights,
                                        const curf_image_grid* grid,
                                        const DLTensor* image,
                                        double spacing,
                                        double origin,
                                        double frequency,
                                        curf_backprojection_backend backend,
                                        cudaStream_t stream,
                                        curf_error* error) {
  return curf::detail::guard_call("curf_backproject", error, [=] {
    effective_center(profiles,
                     positions,
                     references,
                     weights,
                     grid,
                     nullptr,
                     nullptr,
                     image,
                     spacing,
                     origin,
                     frequency,
                     fresh_selection(backend, stream),
                     stream);
  });
}

extern "C" curf_status curf_backproject_configured(const DLTensor* profiles,
                                                   const DLTensor* tx_or_center,
                                                   const DLTensor* rx,
                                                   const DLTensor* references,
                                                   const DLTensor* weights,
                                                   const curf_image_grid* grid,
                                                   const DLTensor* image,
                                                   double spacing,
                                                   double origin,
                                                   double frequency,
                                                   const curf_backprojection_config* config,
                                                   cudaStream_t stream,
                                                   curf_error* error) {
  return curf::detail::guard_call("curf_backproject_configured", error, [=] {
    configured(profiles,
               tx_or_center,
               rx,
               references,
               weights,
               grid,
               nullptr,
               nullptr,
               image,
               spacing,
               origin,
               frequency,
               config,
               stream);
  });
}

extern "C" curf_status curf_backproject_points_configured(const DLTensor* profiles,
                                                          const DLTensor* tx_or_center,
                                                          const DLTensor* rx,
                                                          const DLTensor* references,
                                                          const DLTensor* weights,
                                                          const DLTensor* points,
                                                          const curf_coordinate_frame* frame,
                                                          const DLTensor* image,
                                                          double spacing,
                                                          double origin,
                                                          double frequency,
                                                          const curf_backprojection_config* config,
                                                          cudaStream_t stream,
                                                          curf_error* error) {
  return curf::detail::guard_call("curf_backproject_points_configured", error, [=] {
    if (!points || !frame) throw std::invalid_argument("Explicit points and frame are required");
    configured(profiles,
               tx_or_center,
               rx,
               references,
               weights,
               nullptr,
               points,
               frame,
               image,
               spacing,
               origin,
               frequency,
               config,
               stream);
  });
}

extern "C" curf_status curf_backproject_points(const DLTensor* profiles,
                                               const DLTensor* positions,
                                               const DLTensor* references,
                                               const DLTensor* weights,
                                               const DLTensor* points,
                                               const curf_coordinate_frame* frame,
                                               const DLTensor* image,
                                               double spacing,
                                               double origin,
                                               double frequency,
                                               curf_backprojection_backend backend,
                                               cudaStream_t stream,
                                               curf_error* error) {
  return curf::detail::guard_call("curf_backproject_points", error, [=] {
    effective_center(profiles,
                     positions,
                     references,
                     weights,
                     nullptr,
                     points,
                     frame,
                     image,
                     spacing,
                     origin,
                     frequency,
                     fresh_selection(backend, stream),
                     stream);
  });
}

extern "C" curf_status curf_backproject_with_midpoint_options(const DLTensor* profiles,
                                                              const DLTensor* positions,
                                                              const DLTensor* references,
                                                              const DLTensor* weights,
                                                              const curf_image_grid* grid,
                                                              const DLTensor* image,
                                                              double spacing,
                                                              double origin,
                                                              double frequency,
                                                              const curf_midpoint_options* options,
                                                              cudaStream_t stream,
                                                              curf_error* error) {
  return curf::detail::guard_call("curf_backproject_with_midpoint_options", error, [=] {
    effective_center(profiles,
                     positions,
                     references,
                     weights,
                     grid,
                     nullptr,
                     nullptr,
                     image,
                     spacing,
                     origin,
                     frequency,
                     {checked_options(options)},
                     stream);
  });
}

extern "C" curf_status curf_backproject_points_with_midpoint_options(
    const DLTensor* profiles,
    const DLTensor* positions,
    const DLTensor* references,
    const DLTensor* weights,
    const DLTensor* points,
    const curf_coordinate_frame* frame,
    const DLTensor* image,
    double spacing,
    double origin,
    double frequency,
    const curf_midpoint_options* options,
    cudaStream_t stream,
    curf_error* error) {
  return curf::detail::guard_call("curf_backproject_points_with_midpoint_options", error, [=] {
    effective_center(profiles,
                     positions,
                     references,
                     weights,
                     nullptr,
                     points,
                     frame,
                     image,
                     spacing,
                     origin,
                     frequency,
                     {checked_options(options)},
                     stream);
  });
}
