// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_EXAMPLES_IMAGE_FORMATION_CPP_OUTPUT_HPP_
#define CURF_EXAMPLES_IMAGE_FORMATION_CPP_OUTPUT_HPP_

#include <algorithm>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <filesystem>  // NOLINT(build/c++17): standalone C++20 application.
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <string>

#include "collection.hpp"
#include "config.hpp"
#include "curf/coordinates/transform.hpp"
#include "curf/signal/sar_setup.hpp"

namespace image_formation {
  /// @brief Surface file-open, write and explicit-close failures at the application boundary.
  inline std::ofstream output_file(const std::filesystem::path& path) {
    std::ofstream output;
    output.exceptions(std::ios::failbit | std::ios::badbit);
    output.open(path, std::ios::binary | std::ios::trunc);
    return output;
  }

  /**
   * @brief Save the one final complex image, a 60 dB preview and its explicit geometry/diagnostics.
   * @details NPY v1 is little-endian complex64, C order. PGM is an un-georeferenced array preview.
   * Output files are overwritten. These application exports do not implement SICD or HDF5.
   */
  struct AutofocusOutput {
    const curf_uniform_pga_setup& mapping;
    const curf_sar_setup_limits& limits;
    const float* phase;
    int termination, accepted;
    double initial_sharpness, final_sharpness;
  };

  template <typename Complex>
  inline void save(const Config& config,
                   const ApertureMetadata& data,
                   const curf_wgs84_surface& surface,
                   const curf_sar_setup_diagnostics& diagnostics,
                   const curf::coordinates::EcefEnuTransform& transform,
                   const Complex* image,
                   const AutofocusOutput* autofocus = nullptr) {
    static_assert(std::endian::native == std::endian::little && sizeof(float) == 4);
    const auto pixels = static_cast<std::size_t>(config.image_rows() * config.image_columns());
    double peak = 0;
    for (std::size_t i = 0; i < pixels; ++i) {
      if (!std::isfinite(image[i].real()) || !std::isfinite(image[i].imag()))
        throw std::runtime_error("Nonfinite final image; no output files written");
      peak = std::max(peak, std::abs(std::complex<double>(image[i].real(), image[i].imag())));
    }
    if (peak == 0) throw std::runtime_error("Final image has no signal; no output files written");
    if (!config.output.parent_path().empty())
      std::filesystem::create_directories(config.output.parent_path());
    auto npy = output_file(config.output.string() + ".npy");
    std::string header = "{'descr': '<c8', 'fortran_order': False, 'shape': (" +
                         std::to_string(config.image_rows()) + ", " +
                         std::to_string(config.image_columns()) + "), }";
    header.append((64 - (10 + header.size() + 1) % 64) % 64, ' ');
    header += '\n';
    const char prefix[] = {'\x93',
                           'N',
                           'U',
                           'M',
                           'P',
                           'Y',
                           1,
                           0,
                           static_cast<char>(header.size() & 255),
                           static_cast<char>(header.size() >> 8)};
    npy.write(prefix, sizeof(prefix));
    npy.write(header.data(), static_cast<std::streamsize>(header.size()));
    // Serialize components explicitly: no assumed aliasing/layout between MatX and std::complex.
    for (std::size_t i = 0; i < pixels; ++i) {
      const float components[]{image[i].real(), image[i].imag()};
      npy.write(reinterpret_cast<const char*>(components), sizeof(components));
    }
    npy.close();

    auto preview = output_file(config.output.string() + ".pgm");
    preview << "P5\n" << config.image_columns() << ' ' << config.image_rows() << "\n255\n";
    for (std::size_t i = 0; i < pixels; ++i) {
      const double amplitude =
          std::abs(std::complex<double>(image[i].real(), image[i].imag())) / peak;
      const double db = 20 * std::log10(std::max(amplitude, 1e-3));
      preview.put(static_cast<char>(std::lround(255 * std::clamp((db + 60) / 60, 0.0, 1.0))));
    }
    preview.close();

    auto metadata = output_file(config.output.string() + ".json");
    metadata << std::setprecision(17)
             << "{\n  \"frame\": \"ECEF\",\n  \"surface\": \"WGS84 constant ellipsoidal height\",\n"
             << "  \"channel\": " << config.channel << ",\n  \"first_pulse\": " << data.first
             << ",\n  \"pulse_count\": " << data.pulses << ",\n  \"fft_length\": " << data.bins
             << ",\n  \"rows\": " << config.image_rows()
             << ",\n  \"columns\": " << config.image_columns()
             << ",\n  \"backend\": " << config.backend << ",\n  \"backend_id\": \""
             << backend_id(config.backend) << '\"';
    const auto array = [&](const char* name, const double* values) {
      metadata << ",\n  \"" << name << "\": [" << values[0] << ", " << values[1] << ", "
               << values[2] << ']';
    };
    array("processing_origin_ecef_m", transform.c_record().origin_m);
    const auto& anchor = transform.c_record().frame.anchor;
    metadata << ",\n  \"processing_frame\": \"ENU\",\n  \"processing_anchor\": ["
             << anchor.latitude_deg << ", " << anchor.longitude_deg << ", "
             << anchor.ellipsoid_height_m << ']';
    array("surface_center_m", surface.center_m);
    array("row_direction", surface.row_direction);
    array("column_direction", surface.column_direction);
    metadata << ",\n  \"ellipsoidal_height_m\": " << surface.height_m
             << ",\n  \"height_source\": \""
             << (config.height_m ? "explicit override" : "selected SRP") << "\""
             << ",\n  \"sampling\": \"centred local tangent chart projected along centre up\""
             << ",\n  \"propagation_model\": \""
             << (config.model == CURF_BACKPROJECTION_EXPLICIT_TX_RX ? "explicit_tx_rx"
                                                                       : "effective_center")
             << '\"' << ",\n  \"row_spacing_m\": " << surface.row_spacing_m
             << ",\n  \"column_spacing_m\": " << surface.column_spacing_m
             << ",\n  \"setup_refusal_flags\": " << diagnostics.refusal_flags
             << ",\n  \"common_axis_phase_bound_rad\": " << diagnostics.common_axis_phase_bound_rad
             << ",\n  \"combined_phase_bound_rad\": " << diagnostics.combined_phase_bound_rad;
    if (config.model == CURF_BACKPROJECTION_EFFECTIVE_CENTER) {
      metadata << ",\n  \"midpoint_phase_bound_rad\": " << diagnostics.midpoint_phase_bound_rad
               << ",\n  \"midpoint_range_bound_m\": " << diagnostics.midpoint_range_bound_m
               << ",\n  \"midpoint_bin_bound\": " << diagnostics.midpoint_bin_bound;
    }
    if (autofocus) {
      const auto& mapping = autofocus->mapping;
      const auto& limits = autofocus->limits;
      metadata << ",\n  \"pga_termination\": " << autofocus->termination
               << ",\n  \"pga_accepted_iterations\": " << autofocus->accepted
               << ",\n  \"pga_initial_sharpness\": " << autofocus->initial_sharpness
               << ",\n  \"pga_final_sharpness\": " << autofocus->final_sharpness
               << ",\n  \"uniform_model_error_samples\": " << diagnostics.trajectory_error_samples
               << ",\n  \"aperture_ratio\": " << diagnostics.aperture_ratio
               << ",\n  \"bearing_half_angle_rad\": " << diagnostics.bearing_half_angle_rad
               << ",\n  \"source_origin_m\": " << mapping.source_origin_m
               << ",\n  \"source_step_m\": " << mapping.source_step_m
               << ",\n  \"pulse_origin_m\": " << mapping.pulse_origin_m
               << ",\n  \"pulse_step_m\": " << mapping.pulse_step_m
               << ",\n  \"approximation_phase_limit_rad\": " << limits.approximation_phase_rad
               << ",\n  \"trajectory_limit_samples\": " << limits.trajectory_samples
               << ",\n  \"aperture_ratio_limit\": " << limits.aperture_ratio
               << ",\n  \"bearing_half_angle_limit_rad\": " << limits.bearing_half_angle_rad
               << ",\n  \"pulse_phase_error_rad\": [";
      for (std::int64_t p = 0; p < data.pulses; ++p) {
        if (!std::isfinite(autofocus->phase[p]))
          throw std::runtime_error("Nonfinite estimated phase");
        if (p) metadata << ", ";
        metadata << autofocus->phase[p];
      }
      metadata << ']';
    }
    metadata << "\n}\n";
    metadata.close();
  }
}  // namespace image_formation

#endif  // CURF_EXAMPLES_IMAGE_FORMATION_CPP_OUTPUT_HPP_
