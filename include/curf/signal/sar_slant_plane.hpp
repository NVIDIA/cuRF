// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief C++ ownership wrapper for checked slant-plane setup.
 */
#ifndef CURF_INCLUDE_CURF_SIGNAL_SAR_SLANT_PLANE_HPP_
#define CURF_INCLUDE_CURF_SIGNAL_SAR_SLANT_PLANE_HPP_

#include <array>
#include <memory>

#include "curf/signal/sar_setup.hpp"
#include "curf/signal/sar_slant_plane.h"

namespace curf::signal {
  struct SpotlightPulseSupport {
    TensorInput tx_time_s, rx_time_s, fx_min_hz, fx_max_hz, tx_velocity_mps, rx_velocity_mps;
  };

  inline curf_sar_slant_plane_request make_slant_plane_request() {
    check_contract();
    curf_sar_slant_plane_request request{};
    curf_error error = CURF_ERROR_INIT;
    const curf_status status = curf_sar_slant_plane_request_default(&request, &error);
    if (status != CURF_SUCCESS) throw Error(status, error);
    return request;
  }

  /// @brief Own resolved setup values and the backing storage for view().
  class SlantPlaneSetup {
    struct Delete {
      void operator()(curf_sar_slant_plane_setup* value) const noexcept {
        curf_sar_slant_plane_destroy(&value);
      }
    };

   public:
    SlantPlaneSetup(const SarApertureInputs& input,
                    const SpotlightPulseSupport& support,
                    const curf_sar_slant_plane_request& request) {
      check_contract();
      const auto native = input.native();
      const curf_sar_spotlight_support fields{support.tx_time_s.get(),
                                              support.rx_time_s.get(),
                                              support.fx_min_hz.get(),
                                              support.fx_max_hz.get(),
                                              support.tx_velocity_mps.get(),
                                              support.rx_velocity_mps.get()};
      curf_sar_slant_plane_setup* setup = nullptr;
      curf_error error = CURF_ERROR_INIT;
      const auto status = curf_sar_slant_plane_resolve(&native, &fields, &request, &setup, &error);
      if (status != CURF_SUCCESS) throw Error(status, error);
      owner_.reset(setup);
    }

    curf_sar_slant_plane_view view() const {
      curf_sar_slant_plane_view result{};
      curf_error error = CURF_ERROR_INIT;
      const auto status = curf_sar_slant_plane_get(owner_.get(), &result, &error);
      if (status != CURF_SUCCESS) throw Error(status, error);
      return result;
    }

   private:
    std::unique_ptr<curf_sar_slant_plane_setup, Delete> owner_;
  };

  inline std::array<double, 2> project_to_image(const curf_sar_slant_plane_geometry& geometry,
                                                const std::array<double, 3>& point_m) {
    check_contract();
    std::array<double, 2> result{};
    curf_error error = CURF_ERROR_INIT;
    const auto status =
        curf_sar_slant_plane_to_image(&geometry, point_m.data(), result.data(), &error);
    if (status != CURF_SUCCESS) throw Error(status, error);
    return result;
  }

  inline std::array<double, 3> project_to_height(const curf_sar_slant_plane_geometry& geometry,
                                                 std::array<double, 2> pixel,
                                                 double height_m) {
    check_contract();
    std::array<double, 3> result{};
    curf_error error = CURF_ERROR_INIT;
    const auto status =
        curf_sar_slant_plane_to_height(&geometry, pixel.data(), height_m, result.data(), &error);
    if (status != CURF_SUCCESS) throw Error(status, error);
    return result;
  }
}  // namespace curf::signal
#endif  // CURF_INCLUDE_CURF_SIGNAL_SAR_SLANT_PLANE_HPP_
