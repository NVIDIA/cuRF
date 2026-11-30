// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Host checks of the closed-form projections that the diagonal-carrier pipeline test
// (tests/physics_pipeline/test_diagonal_carriers.py) expects:
//   closed_form   r^T S t written out for H/H, V/V, slant 45/45, 45/135, RHC/RHC, H/V,
//                 RHC/45, LHC/45 and the
//                 scalar cases equals the contracts' expand_matrix + project, so the coefficient
//                 order [S_hh, S_vv] and the transpose (no conjugate) are those of the contract;
//   bsa_sign      the monostatic BSA basis is the antenna H/V basis with H negated on both legs,
//                 and that change leaves every case unchanged (make_bsa_basis).
// Arguments: the check name; ctest registers sea_clutter.projection.<check>. No GPU.

#include <array>
#include <cmath>
#include <complex>
#include <curf/contracts/data.hpp>
#include <curf/simulation/conventions.hpp>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <numbers>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {

  using Complex = std::complex<double>;

  // Agreement of two FP64 evaluations of the same three-factor sums: a few ulps of max|S|.
  constexpr double kAgreement = 1e-14;

  class CheckLog {
   public:
    explicit CheckLog(std::string name) : name_(std::move(name)) {}

    void near(const std::string& what, Complex measured, Complex expected, double tolerance) {
      const double error = std::abs(measured - expected);
      std::ostringstream line;
      line << std::setprecision(15) << name_ << ": " << what << ": measured " << measured
           << " expected " << expected << " error " << error << " tolerance " << tolerance
           << (error <= tolerance ? " ok" : " FAIL");
      std::cout << line.str() << '\n';
      failed_ = failed_ || !(error <= tolerance);
    }

    void is_true(const std::string& what, bool condition) {
      std::cout << name_ << ": " << what << (condition ? " ok" : " FAIL") << '\n';
      failed_ = failed_ || !condition;
    }

    int finish() const {
      std::cout << name_ << (failed_ ? ": FAILED" : ": passed") << '\n';
      return failed_ ? 1 : 0;
    }

   private:
    std::string name_;
    bool failed_ = false;
  };

  struct Jones {
    const char* name;
    Complex h, v;
  };

  const double kHalf = std::sqrt(0.5);
  const Jones kH{"H", 1.0, 0.0};
  const Jones kV{"V", 0.0, 1.0};
  const Jones kSlant45{"slant 45", std::cos(std::numbers::pi / 4), std::sin(std::numbers::pi / 4)};
  const Jones kSlant135{"slant 135",
                        std::cos(3 * std::numbers::pi / 4),
                        std::sin(3 * std::numbers::pi / 4)};
  // IEEE senses on the antenna pattern basis (outgoing direction): RHC = (H - jV)/sqrt2.
  const Jones kRhc{"RHC", kHalf, Complex(0.0, -kHalf)};
  const Jones kLhc{"LHC", kHalf, Complex(0.0, kHalf)};

  // The pipeline test's coefficients.
  const Complex kHh(0.8, -0.3);
  const Complex kVv(-0.4, 1.1);

  struct Case {
    const char* form;  // "diagonal" or "scalar"
    Jones tx, rx;
    Complex expected;  // written out by hand
  };

  std::vector<Case> cases() {
    return {
        {"diagonal", kH, kH, kHh},
        {"diagonal", kV, kV, kVv},
        {"diagonal", kSlant45, kSlant45, 0.5 * (kHh + kVv)},
        {"diagonal", kSlant45, kSlant135, 0.5 * (kVv - kHh)},
        {"diagonal", kRhc, kRhc, 0.5 * (kHh - kVv)},
        {"diagonal", kH, kV, 0.0},
        {"diagonal", kRhc, kSlant45, 0.5 * (kHh - Complex(0.0, 1.0) * kVv)},
        {"diagonal", kLhc, kSlant45, 0.5 * (kHh + Complex(0.0, 1.0) * kVv)},
        {"scalar", kH, kH, 1.0},
        {"scalar", kSlant45, kSlant45, 1.0},
        {"scalar", kRhc, kRhc, 0.0},
        {"scalar", kRhc, kLhc, 1.0},
    };
  }

  curf::c64 to_c64(Complex value) {
    return curf::c64(static_cast<float>(value.real()), static_cast<float>(value.imag()));
  }

  Complex from_c64(curf::c64 value) { return {value.real(), value.imag()}; }

  // r^T S t through the contracts, with the S coefficients as c64.
  bool contract_projection(const Case& c, Complex& out) {
    const bool diagonal = std::string(c.form) == "diagonal";
    const std::array<curf::c64, 2> coefficients{to_c64(diagonal ? kHh : 1.0), to_c64(kVv)};
    curf::ScatteringMatrix matrix{};
    if (!curf::is_ok(
            curf::expand_matrix(diagonal ? curf::AmpForm::diagonal : curf::AmpForm::scalar_identity,
                                coefficients.data(),
                                diagonal ? 2 : 1,
                                matrix))) {
      return false;
    }
    const curf::JonesVector tx{to_c64(c.tx.h), to_c64(c.tx.v)};
    const curf::JonesVector rx{to_c64(c.rx.h), to_c64(c.rx.v)};
    out = from_c64(curf::project(matrix, tx, rx));
    return true;
  }

  std::string label(const Case& c) {
    return std::string(c.form) + " " + c.tx.name + " TX, " + c.rx.name + " RX";
  }

  int closed_form() {
    CheckLog log("sea_clutter.projection.closed_form");
    for (const Case& c : cases()) {
      Complex measured;
      log.is_true(label(c) + ": expand_matrix and project succeed",
                  contract_projection(c, measured));
      // The contract works in c64; the hand-written value uses the float-rounded inputs' FP64
      // values, so the agreement is a c64 rounding of |S| times the two products.
      log.near(label(c) + ": contracts' r^T S t vs the closed form", measured, c.expected, 1e-6);
    }
    return log.finish();
  }

  // r^T S t in FP64 for the pattern-basis Jones vectors, with H negated on both legs or not.
  Complex direct(const Case& c, double h_sign) {
    const Complex th = h_sign * c.tx.h, tv = c.tx.v, rh = h_sign * c.rx.h, rv = c.rx.v;
    if (std::string(c.form) == "diagonal") {
      return kHh * rh * th + kVv * rv * tv;
    }
    return rh * th + rv * tv;
  }

  int bsa_sign() {
    CheckLog log("sea_clutter.projection.bsa_sign");
    // The pipeline geometry: the target on +x of a level radar, so the outward pattern
    // direction is d = +x and the look from the scatterer is -x. Pattern basis (interfaces.hpp
    // IAntennaPattern): H = normalize(z x d), V = d x H. BSA: make_bsa_basis(look, z).
    const curf::Vec3 d{1.0, 0.0, 0.0};
    const curf::Vec3 pattern_h{0.0, 1.0, 0.0};  // z x x = +y
    const curf::Vec3 pattern_v{0.0, 0.0, 1.0};  // x x y = +z
    curf::BsaBasis basis{};
    const bool made = curf::is_ok(curf::make_bsa_basis({-d.x, -d.y, -d.z}, {0.0, 0.0, 1.0}, basis));
    log.is_true("make_bsa_basis(look -x, vertical z) succeeds", made);
    if (made) {
      log.near("BSA H . pattern H", curf::dot(basis.h, pattern_h), -1.0, kAgreement);
      log.near("BSA V . pattern V", curf::dot(basis.v, pattern_v), 1.0, kAgreement);
    }
    for (const Case& c : cases()) {
      log.near(label(c) + ": r^T S t with H negated on both legs",
               direct(c, -1.0),
               direct(c, 1.0),
               kAgreement);
      log.near(label(c) + ": FP64 r^T S t vs the closed form",
               direct(c, 1.0),
               c.expected,
               kAgreement);
    }
    return log.finish();
  }

}  // namespace

int main(int argc, char** argv) {
  const std::string check = argc > 1 ? argv[1] : "";
  const std::map<std::string, std::function<int()>> checks{
      {"closed_form", closed_form},
      {"bsa_sign", bsa_sign},
  };
  const auto found = checks.find(check);
  if (found == checks.end()) {
    std::cerr << "usage: curf_sea_clutter_projection_test <check>\n";
    return 2;
  }
  return found->second();
}
