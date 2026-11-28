// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Radar material table: complex relative permittivity per material at one frequency.
 *
 * The JSON follows tests/data/complex_scene/materials.json.
 */
#pragma once

#include <complex>
#include <cstdint>
#include <curf/core/status.hpp>
#include <optional>
#include <string>
#include <vector>

namespace curf::complex_scene {

  // The diffuse-scattering law of a material. effective_roughness is the model of
  // Degli-Esposti et al. (2007) with Sionna RT's definitions: a fraction S^2 of the power
  // a face reflects is scattered diffusely by a pattern f_s, and the specular part keeps
  // 1 - S^2 of it.
  enum class DiffuseLaw : std::uint8_t { effective_roughness };

  // Sionna RT's scattering patterns: lambertian (cos theta_s), directive (a lobe of
  // exponent alpha_r about the specular direction) and backscattering (lambda_r times
  // the directive lobe plus 1 - lambda_r times a lobe of exponent alpha_i about the
  // reversed incidence direction).
  enum class ScatteringPattern : std::uint8_t { lambertian, directive, backscattering };

  // The largest alpha exponent: the normalization's weights C(a, k) / 2^a stay normal
  // doubles for a <= 1000.
  inline constexpr int kMaxScatteringExponent = 1000;

  // The catalog fields scattering_coeff, scattering_pattern, exponent_alpha_r,
  // exponent_alpha_i, lambda_r and diffuse_law. A material without them does not scatter
  // diffusely (S = 0).
  struct DiffuseParameters {
    DiffuseLaw law = DiffuseLaw::effective_roughness;
    double scattering_coefficient = 0.0;  // S, in [0, 1]
    ScatteringPattern pattern = ScatteringPattern::lambertian;
    int alpha_r = 1;        // >= 1; directive and backscattering
    int alpha_i = 1;        // >= 1; backscattering
    double lambda_r = 1.0;  // in [0, 1]; backscattering
  };

  struct Material {
    std::string name;
    bool perfect_conductor = false;
    // At the frequency where it was evaluated; eps' - j eps'' (exp(+j omega t) convention).
    std::complex<double> relative_permittivity{1, 0};
    DiffuseParameters diffuse{};
  };

  // A material map's per-label "diffuse" object: each given field replaces the catalog
  // material's value for that label only.
  struct DiffuseOverride {
    std::optional<DiffuseLaw> law;
    std::optional<double> scattering_coefficient;
    std::optional<ScatteringPattern> pattern;
    std::optional<int> alpha_r;
    std::optional<int> alpha_i;
    std::optional<double> lambda_r;
  };

  // The given fields of override replace those of diffuse; then the result is checked.
  // Returns invalid_argument when it is not a valid DiffuseParameters.
  Status apply_diffuse_override(const DiffuseOverride& override_fields, DiffuseParameters& diffuse);

  // invalid_argument unless 0 <= S <= 1, 1 <= alpha_r, alpha_i <= kMaxScatteringExponent and
  // 0 <= lambda_r <= 1.
  Status validate_diffuse(const DiffuseParameters& diffuse);

  // Evaluates every entry at frequency_hz, in file order.
  //   ITU-R P.2040 (default, or "permittivity_model": "itu_r_p2040"): with f in GHz,
  //     eps' = a f^b, sigma = c f^d (S/m), eps'' = 17.98 sigma / f.
  //   "permittivity_model": "constant_complex": eps_real + j eps_imag as given (eps_imag
  //     <= 0). Its valid_frequency_ghz range is not enforced here.
  //   Perfect conductors are chosen by name or model only: entries named "pec" or
  //     "metal", or with "permittivity_model": "pec". Their permittivity is left at 1.
  //     Any other metal, such as car_metal (c = 1e7 S/m), is a lossy conductor through
  //     P.2040; its normal-incidence |reflection| is about 1 - 3.3e-4 at 10 GHz, which is
  //     physically correct.
  // Each coefficient may be a number or an object with a numeric "value".
  //   Diffuse fields (all optional): scattering_coeff (S, default 0), scattering_pattern
  //     ("lambertian" default, "directive", "backscattering"), exponent_alpha_r and
  //     exponent_alpha_i (integers in 1..kMaxScatteringExponent, default 1), lambda_r (default 1)
  //     and diffuse_law
  //     ("effective_roughness", the default). A string may also be an object with a
  //     string "value".
  // Returns io_error when the file cannot be read and invalid_argument for malformed JSON,
  // a missing coefficient, an invalid diffuse field, or a non-positive frequency.
  Status load_materials(const std::string& path,
                        double frequency_hz,
                        std::vector<Material>& materials);

  // One entry of a material map: an OBJ usemtl label and the catalog material it uses.
  // A null catalog_material marks the label's faces as omitted (for example a submerged
  // hull); catalog_material is then empty.
  struct MaterialMapEntry {
    std::string label;
    std::string catalog_material;
    bool omitted = false;
    // The entry's optional "diffuse" object, with the catalog's diffuse field names.
    std::optional<DiffuseOverride> diffuse;
  };

  // Reads {"material_map": {label: {"catalog_material": name | null, "diffuse": {...}},
  // ...}, ...} in file order. Other top-level keys and other fields of an entry are
  // ignored. Returns io_error when the file cannot be read and invalid_argument for
  // malformed JSON, a missing "material_map" object, an entry without a string or null
  // catalog_material, a "diffuse" object on an omitted label, or a "diffuse" object with
  // an unknown or invalid field.
  Status load_material_map(const std::string& path, std::vector<MaterialMapEntry>& entries);

}  // namespace curf::complex_scene
