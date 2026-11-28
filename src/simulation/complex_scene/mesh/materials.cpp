// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Material table loader: evaluates each JSON entry's permittivity model at one frequency.

#include "mesh/materials.hpp"

#include <cmath>
#include <curf_internal/json.hpp>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace curf::complex_scene {
  namespace {
    using internal::JsonValue;

    // ITU-R P.2040 eq. (9b): eps'' = 17.98 sigma / f_GHz.
    constexpr double kItuLossFactor = 17.98;

    // A coefficient is a number or an object whose "value" is a number.
    bool read_number(const JsonValue& entry, const char* name, double& value) {
      const JsonValue* field = entry.find(name);
      if (field != nullptr && field->kind == JsonValue::Kind::object) {
        field = field->find("value");
      }
      if (field == nullptr || field->kind != JsonValue::Kind::number) {
        return false;
      }
      value = field->number;
      return true;
    }

    // "permittivity_model" as a string or an object whose "value" is a string;
    // ITU-R P.2040 when absent.
    std::string permittivity_model(const JsonValue& entry) {
      const JsonValue* field = entry.find("permittivity_model");
      if (field != nullptr && field->kind == JsonValue::Kind::object) {
        field = field->find("value");
      }
      if (field == nullptr || field->kind != JsonValue::Kind::string) {
        return "itu_r_p2040";
      }
      return field->text;
    }

    // A string field, or an object whose "value" is a string. False when absent or of
    // another kind.
    bool read_text(const JsonValue& entry, const char* name, std::string& value) {
      const JsonValue* field = entry.find(name);
      if (field != nullptr && field->kind == JsonValue::Kind::object) {
        field = field->find("value");
      }
      if (field == nullptr || field->kind != JsonValue::Kind::string) {
        return false;
      }
      value = field->text;
      return true;
    }

    // The diffuse fields of a catalog entry or of a material map's "diffuse" object. A
    // field present with the wrong kind or value is refused; absent fields stay unset.
    Status read_diffuse_fields(const JsonValue& entry, DiffuseOverride& fields) {
      static constexpr const char* kNumericFields[] = {"scattering_coeff",
                                                       "exponent_alpha_r",
                                                       "exponent_alpha_i",
                                                       "lambda_r"};
      for (const char* name : kNumericFields) {
        if (entry.find(name) == nullptr) continue;
        double value = 0.0;
        if (!read_number(entry, name, value) || !std::isfinite(value)) {
          return invalid("material diffuse field: a numeric field must be a finite number");
        }
        const std::string field = name;
        if (field == "scattering_coeff") {
          fields.scattering_coefficient = value;
        } else if (field == "lambda_r") {
          fields.lambda_r = value;
        } else {
          if (value != std::floor(value) || value < 1.0 || value > kMaxScatteringExponent) {
            return invalid(
                "material diffuse field: exponent_alpha_r and exponent_alpha_i must be "
                "integers in 1..1000");
          }
          (field == "exponent_alpha_r" ? fields.alpha_r : fields.alpha_i) = static_cast<int>(value);
        }
      }
      if (entry.find("scattering_pattern") != nullptr) {
        std::string pattern;
        if (!read_text(entry, "scattering_pattern", pattern)) {
          return invalid("material diffuse field: scattering_pattern must be a string");
        }
        if (pattern == "lambertian") {
          fields.pattern = ScatteringPattern::lambertian;
        } else if (pattern == "directive") {
          fields.pattern = ScatteringPattern::directive;
        } else if (pattern == "backscattering") {
          fields.pattern = ScatteringPattern::backscattering;
        } else {
          return invalid(
              "material diffuse field: scattering_pattern must be lambertian, directive or "
              "backscattering");
        }
      }
      if (entry.find("diffuse_law") != nullptr) {
        std::string law;
        if (!read_text(entry, "diffuse_law", law) || law != "effective_roughness") {
          return invalid("material diffuse field: diffuse_law must be effective_roughness");
        }
        fields.law = DiffuseLaw::effective_roughness;
      }
      return success();
    }

    Status evaluate_material(const std::string& name,
                             const JsonValue& entry,
                             double frequency_ghz,
                             Material& material) {
      material.name = name;
      DiffuseOverride diffuse_fields;
      Status status = read_diffuse_fields(entry, diffuse_fields);
      if (is_ok(status)) status = apply_diffuse_override(diffuse_fields, material.diffuse);
      if (!is_ok(status)) return status;

      const std::string model = permittivity_model(entry);
      if (name == "pec" || name == "metal" || model == "pec") {
        material.perfect_conductor = true;
        return success();
      }

      if (model == "itu_r_p2040") {
        double a = 0.0;
        double b = 0.0;
        double c = 0.0;
        double d = 0.0;
        if (!read_number(entry, "a", a) || !read_number(entry, "b", b) ||
            !read_number(entry, "c", c) || !read_number(entry, "d", d)) {
          return failure(StatusCode::invalid_argument,
                         "load_materials: an ITU-R P.2040 entry needs numbers a, b, c and d");
        }
        const double real_part = a * std::pow(frequency_ghz, b);
        const double conductivity_s_per_m = c * std::pow(frequency_ghz, d);
        const double loss_part = kItuLossFactor * conductivity_s_per_m / frequency_ghz;
        // A lossy medium has a negative imaginary part under exp(+j omega t).
        material.relative_permittivity = {real_part, -loss_part};
        return success();
      }

      if (model == "constant_complex") {
        double real_part = 0.0;
        double imaginary_part = 0.0;
        if (!read_number(entry, "eps_real", real_part) ||
            !read_number(entry, "eps_imag", imaginary_part)) {
          return failure(StatusCode::invalid_argument,
                         "load_materials: a constant_complex entry needs eps_real and eps_imag");
        }
        if (!(real_part > 0.0) || imaginary_part > 0.0) {
          return failure(StatusCode::invalid_argument,
                         "load_materials: constant_complex needs eps_real > 0 and eps_imag <= 0");
        }
        material.relative_permittivity = {real_part, imaginary_part};
        return success();
      }

      return failure(StatusCode::invalid_argument,
                     "load_materials: unsupported permittivity_model");
    }

    // The whole file parsed as one JSON document.
    Status read_json_file(const std::string& path, JsonValue& root) {
      std::ifstream file(path);
      if (!file) {
        return failure(StatusCode::io_error, "material file: cannot open the file");
      }
      std::ostringstream contents;
      contents << file.rdbuf();
      if (file.bad()) {
        return failure(StatusCode::io_error, "material file: read error");
      }
      std::string error;
      if (!internal::parse_json(contents.str(), root, error, 256)) {
        return failure(StatusCode::invalid_argument, "parse_json: malformed JSON");
      }
      return success();
    }

  }  // namespace

  Status validate_diffuse(const DiffuseParameters& diffuse) {
    if (!(diffuse.scattering_coefficient >= 0.0 && diffuse.scattering_coefficient <= 1.0)) {
      return invalid("material diffuse field: scattering_coeff must be in [0, 1]");
    }
    if (diffuse.alpha_r < 1 || diffuse.alpha_i < 1 || diffuse.alpha_r > kMaxScatteringExponent ||
        diffuse.alpha_i > kMaxScatteringExponent) {
      return invalid(
          "material diffuse field: exponent_alpha_r and exponent_alpha_i must be integers in "
          "1..1000");
    }
    if (!(diffuse.lambda_r >= 0.0 && diffuse.lambda_r <= 1.0)) {
      return invalid("material diffuse field: lambda_r must be in [0, 1]");
    }
    return success();
  }

  Status apply_diffuse_override(const DiffuseOverride& override_fields,
                                DiffuseParameters& diffuse) {
    DiffuseParameters result = diffuse;
    if (override_fields.law) result.law = *override_fields.law;
    if (override_fields.scattering_coefficient)
      result.scattering_coefficient = *override_fields.scattering_coefficient;
    if (override_fields.pattern) result.pattern = *override_fields.pattern;
    if (override_fields.alpha_r) result.alpha_r = *override_fields.alpha_r;
    if (override_fields.alpha_i) result.alpha_i = *override_fields.alpha_i;
    if (override_fields.lambda_r) result.lambda_r = *override_fields.lambda_r;
    const Status status = validate_diffuse(result);
    if (is_ok(status)) diffuse = result;
    return status;
  }

  Status load_material_map(const std::string& path, std::vector<MaterialMapEntry>& entries) {
    entries.clear();
    JsonValue root;
    const Status parsed = read_json_file(path, root);
    if (!is_ok(parsed)) {
      return parsed;
    }
    const JsonValue* map = root.find("material_map");
    if (map == nullptr || map->kind != JsonValue::Kind::object) {
      return failure(StatusCode::invalid_argument,
                     "load_material_map: the file needs a \"material_map\" object");
    }

    std::vector<MaterialMapEntry> result;
    result.reserve(map->members.size());
    for (const auto& [label, value] : map->members) {
      const JsonValue* catalog = value.find("catalog_material");
      if (catalog == nullptr ||
          (catalog->kind != JsonValue::Kind::string && catalog->kind != JsonValue::Kind::null)) {
        return failure(StatusCode::invalid_argument,
                       "load_material_map: each entry needs a catalog_material name or null");
      }
      MaterialMapEntry entry;
      entry.label = label;
      entry.omitted = catalog->kind == JsonValue::Kind::null;
      if (!entry.omitted) entry.catalog_material = catalog->text;

      if (const JsonValue* diffuse = value.find("diffuse")) {
        if (entry.omitted) {
          return failure(StatusCode::invalid_argument,
                         "load_material_map: an omitted label cannot have a diffuse object");
        }
        if (diffuse->kind != JsonValue::Kind::object) {
          return failure(StatusCode::invalid_argument,
                         "load_material_map: diffuse must be an object");
        }
        static constexpr const char* kKnown[] = {"scattering_coeff",
                                                 "scattering_pattern",
                                                 "exponent_alpha_r",
                                                 "exponent_alpha_i",
                                                 "lambda_r",
                                                 "diffuse_law"};
        for (const auto& member : diffuse->members) {
          bool known = false;
          for (const char* candidate : kKnown) known = known || member.first == candidate;
          if (!known) {
            return failure(StatusCode::invalid_argument,
                           "load_material_map: unknown field in a diffuse object");
          }
        }
        DiffuseOverride fields;
        const Status status = read_diffuse_fields(*diffuse, fields);
        if (!is_ok(status)) return status;
        // The fields must form valid parameters on their own as well as over a catalog
        // entry; the merged values are checked again when the mesh model applies them.
        if (fields.scattering_coefficient &&
            !(*fields.scattering_coefficient >= 0.0 && *fields.scattering_coefficient <= 1.0)) {
          return invalid("material diffuse field: scattering_coeff must be in [0, 1]");
        }
        if (fields.lambda_r && !(*fields.lambda_r >= 0.0 && *fields.lambda_r <= 1.0)) {
          return invalid("material diffuse field: lambda_r must be in [0, 1]");
        }
        entry.diffuse = fields;
      }
      result.push_back(std::move(entry));
    }
    entries = std::move(result);
    return success();
  }

  Status load_materials(const std::string& path,
                        double frequency_hz,
                        std::vector<Material>& materials) {
    if (!(frequency_hz > 0.0) || !std::isfinite(frequency_hz)) {
      return failure(StatusCode::invalid_argument, "load_materials: frequency must be positive");
    }
    JsonValue root;
    const Status parsed = read_json_file(path, root);
    if (!is_ok(parsed)) {
      return parsed;
    }
    if (root.kind != JsonValue::Kind::object) {
      return failure(StatusCode::invalid_argument,
                     "load_materials: the file must hold an object keyed by material name");
    }

    const double frequency_ghz = frequency_hz / 1e9;
    std::vector<Material> evaluated;
    evaluated.reserve(root.members.size());
    for (const auto& [name, entry] : root.members) {
      if (entry.kind != JsonValue::Kind::object) {
        return failure(StatusCode::invalid_argument,
                       "load_materials: each material entry must be an object");
      }
      Material material;
      const Status status = evaluate_material(name, entry, frequency_ghz, material);
      if (!is_ok(status)) {
        return status;
      }
      evaluated.push_back(std::move(material));
    }
    materials = std::move(evaluated);
    return success();
  }

}  // namespace curf::complex_scene
