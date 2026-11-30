# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Study 1c: bare-soil backscatter candidates (O04, O92, IEM) and the soil permittivity (D85).

Every formula below is transcribed with its source; "read" means the page image or text layer of
the named document was read for this study (2026-11-06), "restated" means only a secondary source
or an open implementation was available.

Soil permittivity, D85 semi-empirical model
    M. C. Dobson, F. T. Ulaby, M. T. Hallikainen, M. A. El-Rayes, "Microwave dielectric behavior of
    wet soil - Part II: Dielectric mixing models", IEEE TGRS GE-23(1) 35-46, 1985 (D85). The
    journal copy and the DTIC report (ADA134651) refused download (HTTP 403). Restated forms used:
      eps'^alpha  = 1 + (rho_b/rho_s)(eps_s^alpha - 1) + mv^beta' eps'_fw^alpha - mv
      eps''       = [mv^beta'' eps''_fw^alpha]^(1/alpha) = mv^(beta''/alpha) eps''_fw
      alpha = 0.65, eps_s = (1.01 + 0.44 rho_s)^2 - 0.062, beta' = 1.2748 - 0.519 S - 0.152 C
        (restated: Zhang et al., ISPRS Arch. XLIII-B3-2022, 249-254, sec. 2.3, p. 250, citing D85)
      beta'' = 1.33797 - 0.603 S - 0.166 C, sigma_eff = -1.645 + 1.939 rho_b - 2.25622 S + 1.594 C
        (cross-check: Ulaby & Long 2014 (UL14) eq. 4.68 as coded in SENSE dielectric/dobson85.py
        gives beta2 = 2.06 - 0.928 S - 0.255 C = beta''/alpha to 3 digits, and the same sigma_eff)
      eps'_fw  = eps_winf + (eps_w0 - eps_winf)/(1 + (2 pi f tau_w)^2)
      eps''_fw = 2 pi f tau_w (eps_w0 - eps_winf)/(1 + (2 pi f tau_w)^2)
                 + sigma_eff/(2 pi eps_0 f) (rho_s - rho_b)/(rho_s mv)
      eps_winf = 4.9; eps_w0 = 88.045 - 0.4147 T + 6.295e-4 T^2 + 1.075e-5 T^3;
      2 pi tau_w = 1.1109e-10 - 3.824e-12 T + 6.938e-14 T^2 - 5.096e-16 T^3 (s)
        (Stogryn forms; SENSE dobson85.py `_debye`, citing UL14 eqs. 4.14-4.15; the ISPRS paper
        prints 0.4117 for the linear term of eps_w0 but its own value eps_w0 = 80.1488 at 20 C
        matches neither; 0.4147 gives 80.09. The difference is 0.07 % of eps_w0.)
    Soil (design choice, 1c): loam, sand S = 0.40, clay C = 0.20 (mass fractions),
    rho_b = 1.4 g/cm^3; rho_s = 2.66 g/cm^3 (D85 specific density); T = 20 C (design choice).
    D85 is fitted for 1.4-18 GHz, which covers both bands.

O92 (Oh, Sarabandi, Ulaby, IEEE TGRS 30(2) 370-381, 1992, doi 10.1109/36.134086; paywalled, not read)
    Restated in Choker et al., Water 9(1) 38, 2017 (C17), sec. 3.2, eqs. (2)-(4), p. 5 (read), and
    in SENSE surface/oh1992.py (citing UL14 sec. 10.5):
      p = sigma_hh/sigma_vv = [1 - (2 theta/pi)^(1/(3 Gamma0)) e^(-ks)]^2
      sigma_vv = 0.7 [1 - e^(-0.65 (ks)^1.8)] cos^3(theta) (Gamma_v + Gamma_h)/sqrt(p)  (SENSE only)
      q = sigma_hv/sigma_vv = 0.23 sqrt(Gamma0) (1 - e^(-ks))      (C17 eq. 3; reported only)
      Gamma0 = |(1 - sqrt(eps))/(1 + sqrt(eps))|^2 (C17 eq. 4); Gamma_v, Gamma_h Fresnel
      reflectivities at theta.
    Validity (restated; O92 not read): 0.1 <= ks <= 6.0, 2.6 <= kl <= 19.7, 0.09 <= mv <= 0.31,
      10-70 deg. These are the study design's values. Oh et al. (2002) (read, below) describe the
      O92 data set ("LCX POLARSCAT Data-1", p. 1350) without restating its range.

O04 (Y. Oh, IEEE TGRS 42(3) 596-601, 2004; paywalled, not read)
    p = 1 - (2 theta/pi)^(0.35 mv^-0.65) e^(-0.4 (ks)^1.4)
        read: Oh, Sarabandi, Ulaby, IEEE TGRS 40(6) 1348-1355, 2002 (O02), eq. (15), p. 1352,
        "a = 0.35, b = 0.65, c = 0.4 and d = 1.4" (theta/90 deg = 2 theta/pi); C17 eq. (6), p. 5
    sigma_hv = 0.11 mv^0.7 cos^2.2(theta) [1 - e^(-0.32 (ks)^1.8)]
        read: O02 eq. (12), p. 1351, "a = 0.11, b = 0.7, c = 2.2, d = 0.32, and e = 1.8"; C17 eq. (8)
    q = sigma_hv/sigma_vv = 0.095 (0.13 + sin 1.5 theta)^1.4 [1 - e^(-1.3 (ks)^0.9)]
        read: C17 eq. (9), p. 6 ("Oh [8] proposed a new equation for q that ignores L", [8] = O04);
        SENSE surface/oh2004.py identical
    sigma_vv = sigma_hv/q, sigma_hh = p sigma_vv.
    Validity: "0.13 <= kHrms <= 6.98, 4 <= mv (vol. %) <= 29.1, and 10 deg <= theta <= 70 deg"
        read: C17 p. 6. Consistent with O02 Table II, p. 1351 (95 % range of the data base:
        mv 0.040-0.291, ks 0.13-6.98, kl 1.67-22.12), the data base O04 refits.

IEM (Fung, Li, Chen, IEEE TGRS 30(2) 356-369, 1992 (F92); paywalled, not read)
    Read: C17 sec. 3.3, eqs. (10)-(11), (13)-(17), (20)-(21), pp. 6-7, citing F92 as [13]:
      validity (10): ks <= 3 and (ks cos theta)^2/sqrt(0.46 kl) exp{-sqrt(0.92 kl (1 - sin theta))}
        < 0.25
      sigma_pp = (k^2/2)|f_pp|^2 e^(-4 k^2 s^2 cos^2) sum_n (4 k^2 s^2 cos^2)^n/n! W^(n)(2k sin, 0)
               + (k^2/2) Re(f_pp* F_pp) e^(-3 k^2 s^2 cos^2) sum_n (2 k^2 s^2 cos^2)^n/n! W^(n)
               + (k^2/8)|F_pp|^2 e^(-2 k^2 s^2 cos^2) sum_n (k^2 s^2 cos^2)^n/n! W^(n)
        C17 prints the prefactors as k/2, k/2, k/8 and the middle power as (4 k^2 s^2 cos^2)^n.
        Both are misprints: W^(n) has units m^2, so a dimensionless sigma0 needs k^2, and the
        expansion of the F92 form sigma = (k^2/2) e^(-2 kz^2 s^2) sum s^(2n)/n! |I^n|^2 W^(n),
        I^n = (2 kz)^n f e^(-kz^2 s^2) + kz^n F/2, gives (2 kz^2 s^2)^n in the cross term. The
        small-ks limit is checked against the first-order small-perturbation model (spm_check).
      f_hh = -2 R_h/cos, f_vv = 2 R_v/cos                                          (13)
      F_hh = 2 sin^2/cos [4 R_h - (1 - 1/eps)(1 + R_h)^2]                           (16)
      F_vv = 2 sin^2/cos [(1 - eps cos^2/(eps - sin^2))(1 - R_v)^2 + (1 - 1/eps)(1 + R_v)^2]  (17)
        C17 eq. (16) as printed does not reduce to the SPM at small ks: the IEM-SPM difference at
        ks = 0.02, kl = 1 reaches -0.64 dB (D85 eps at 60 deg) and -1.8 dB (eps = 4, 60 deg),
        while eq. (17) agrees within 0.006 dB. The study therefore uses the standard backscatter
        form of the F92 complementary term with mu_r = 1 (Fung 1994 book; restated, not read):
          F_hh = -(2 sin^2/cos)(1 + R_h)^2 [(1 - 1/mu_r) + (mu_r eps - sin^2 - mu_r cos^2)/(mu_r^2 cos^2)]
               = -(2 sin^2/cos)(1 + R_h)^2 (eps - 1)/cos^2,
        which reproduces the SPM within 0.006 dB (spm_check). Recorded as an open question.
      W^(n)(a, b) = (1/2 pi) int rho^n e^(-i(ax + by)) dx dy                         (20)
        exponential rho = e^(-r/l):  W^(n)(K) = (l/n)^2 [1 + (K l/n)^2]^(-3/2)
        Gaussian rho = e^(-(r/l)^2): W^(n)(K) = (l^2/(2n)) exp(-K^2 l^2/(4n))   (closed forms of (20))
    Correlation function (1c): exponential for s < 1.5 cm, Gaussian for s >= 1.5 cm
      (B11 abstract; read restated in C17 p. 3: "at X-band for Hrms < 1.5 cm by using the exponential
      correlation function and for Hrms > 1.5 cm by using the Gaussian").
    I2EM (Fung & Chen, IEEE GRSL 1(2) 75-77, 2004; UL14 sec. 10-5) is not evaluated: FC04 and UL14
      were not accessible, so its published validity range could not be confirmed (open question).

SPM (check only): sigma_pp = 8 k^4 s^2 cos^4 |alpha_pp|^2 W^(1)(2k sin, 0),
    alpha_hh = R_h-type (eps - 1)/(cos + sqrt(eps - sin^2))^2,
    alpha_vv = (eps - 1)(sin^2 - eps (1 + sin^2))/(eps cos + sqrt(eps - sin^2))^2
    (Ulaby, Moore, Fung, Microwave Remote Sensing vol. II, 1982, sec. 12-4; standard form).
"""

from __future__ import annotations

import math

import numpy as np
from scipy.special import gammaln

EPS0_VACUUM = 8.8541878128e-12

SOIL_TEXTURE = {"sand": 0.40, "clay": 0.20, "rho_b": 1.4, "rho_s": 2.66, "temperature_c": 20.0}

VALIDITY = {
    "O04": {"ks": (0.13, 6.98), "mv": (0.04, 0.291), "theta_deg": (10.0, 70.0),
            "source": "C17 p. 6 (read); O02 Table II p. 1351 (read, 95 % data range)"},
    "O92": {"ks": (0.1, 6.0), "kl": (2.6, 19.7), "mv": (0.09, 0.31), "theta_deg": (10.0, 70.0),
            "source": "restated (study design); O92 not accessible"},
    "IEM": {"ks": (0.0, 3.0), "c17_eq10": 0.25,
            "source": "C17 eq. (10) p. 6 (read), citing F92"},
}


def dobson85_permittivity(mv, frequency_hz, texture=SOIL_TEXTURE):
    """Complex relative permittivity eps' + j eps'' (positive imaginary part) of the D85 soil."""
    mv = np.asarray(mv, float)
    s, c = texture["sand"], texture["clay"]
    rho_b, rho_s, t = texture["rho_b"], texture["rho_s"], texture["temperature_c"]
    alpha = 0.65
    eps_s = (1.01 + 0.44 * rho_s) ** 2 - 0.062
    beta1 = 1.2748 - 0.519 * s - 0.152 * c
    beta2 = 1.33797 - 0.603 * s - 0.166 * c
    sigma_eff = -1.645 + 1.939 * rho_b - 2.25622 * s + 1.594 * c
    eps_winf = 4.9
    eps_w0 = 88.045 - 0.4147 * t + 6.295e-4 * t**2 + 1.075e-5 * t**3
    two_pi_tau = 1.1109e-10 - 3.824e-12 * t + 6.938e-14 * t**2 - 5.096e-16 * t**3
    x = frequency_hz * two_pi_tau
    ew1 = eps_winf + (eps_w0 - eps_winf) / (1.0 + x**2)
    ew2 = x * (eps_w0 - eps_winf) / (1.0 + x**2) + sigma_eff / (
        2.0 * math.pi * EPS0_VACUUM * frequency_hz) * (rho_s - rho_b) / (rho_s * mv)
    e1 = (1.0 + rho_b / rho_s * (eps_s**alpha - 1.0) + mv**beta1 * ew1**alpha - mv) ** (1.0 / alpha)
    e2 = (mv**beta2 * ew2**alpha) ** (1.0 / alpha)
    return e1 + 1j * e2


def fresnel(eps, theta):
    """Fresnel reflection coefficients (R_v, R_h) for a half space, C17 eqs. (14)-(15), mu_r = 1."""
    eps = np.asarray(eps, complex)
    cos_t = np.cos(theta)
    root = np.sqrt(eps - np.sin(theta) ** 2)
    r_h = (cos_t - root) / (cos_t + root)
    r_v = (eps * cos_t - root) / (eps * cos_t + root)
    return r_v, r_h


def oh2004(mv, ks, theta):
    """O04: returns (sigma_hh, sigma_vv) linear."""
    p = 1.0 - (2.0 * theta / math.pi) ** (0.35 * mv ** (-0.65)) * np.exp(-0.4 * ks**1.4)
    q = 0.095 * (0.13 + np.sin(1.5 * theta)) ** 1.4 * (1.0 - np.exp(-1.3 * ks**0.9))
    sigma_hv = 0.11 * mv**0.7 * np.cos(theta) ** 2.2 * (1.0 - np.exp(-0.32 * ks**1.8))
    sigma_vv = sigma_hv / q
    return p * sigma_vv, sigma_vv


def oh1992(eps, ks, theta):
    """O92: returns (sigma_hh, sigma_vv) linear."""
    sqrt_eps = np.sqrt(eps)
    gamma0 = np.abs((1.0 - sqrt_eps) / (1.0 + sqrt_eps)) ** 2
    r_v, r_h = fresnel(eps, theta)
    p = (1.0 - (2.0 * theta / math.pi) ** (1.0 / (3.0 * gamma0)) * np.exp(-ks)) ** 2
    sigma_vv = 0.7 * (1.0 - np.exp(-0.65 * ks**1.8)) * np.cos(theta) ** 3 * (
        np.abs(r_v) ** 2 + np.abs(r_h) ** 2) / np.sqrt(p)
    return p * sigma_vv, sigma_vv


def _log_w(n, k_big, l, correlation):
    """log of W^(n)(K) for the 2-D isotropic exponential or Gaussian correlation (C17 eq. 20)."""
    if correlation == "exponential":
        return 2.0 * np.log(l / n) - 1.5 * np.log1p((k_big * l / n) ** 2)
    return np.log(l**2 / (2.0 * n)) - (k_big * l) ** 2 / (4.0 * n)


N_SERIES = 600  # terms of the IEM series; the largest kz s on the prior is 5.6, sum peak n ~ 125


def _series(x, log_w, n):
    """sum_n x^n/n! W^(n) computed in log space; x >= 0."""
    log_terms = n * np.log(np.maximum(x, 1e-300))[..., None] - gammaln(n + 1.0) + log_w
    peak = log_terms.max(axis=-1, keepdims=True)
    return np.exp(peak[..., 0]) * np.exp(log_terms - peak).sum(axis=-1)


def iem(eps, s_m, l_m, theta, k, correlation=None, reflection="theta"):
    """IEM single scattering (F92 as restated in C17). Returns (sigma_hh, sigma_vv) linear.

    eps, s_m, l_m broadcast together; theta is a scalar. correlation None applies the 1c rule
    (exponential for s < 1.5 cm, Gaussian otherwise) element-wise. reflection "theta" uses R(theta)
    everywhere (C17 eqs. 13-15, the evaluated candidate); "switch" is a reported variant only: R(0)
    where ks kl >= 1.2 sqrt(|eps|), the classical F92 rule for rough surfaces as widely restated
    (not read), which removes the Kirchhoff term's HH > VV at large ks.
    """
    eps, s_m, l_m = np.broadcast_arrays(np.asarray(eps, complex), np.asarray(s_m, float),
                                        np.asarray(l_m, float))
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    kz2s2 = (k * s_m * cos_t) ** 2
    k_big = 2.0 * k * sin_t
    n = np.arange(1, N_SERIES + 1, dtype=float)
    if correlation is None:
        use_exp = s_m < 0.015
        log_w = np.where(use_exp[..., None],
                         _log_w(n, k_big, l_m[..., None], "exponential"),
                         _log_w(n, k_big, l_m[..., None], "gaussian"))
    else:
        log_w = _log_w(n, k_big, l_m[..., None], correlation)
    s1 = _series(4.0 * kz2s2, log_w, n)
    s2 = _series(2.0 * kz2s2, log_w, n)
    s3 = _series(kz2s2, log_w, n)
    r_v, r_h = fresnel(eps, theta)
    if reflection == "switch":
        r0 = (1.0 - np.sqrt(eps)) / (1.0 + np.sqrt(eps))
        rough = (k * s_m) * (k * l_m) >= 1.2 * np.sqrt(np.abs(eps))
        r_v, r_h = np.where(rough, -r0, r_v), np.where(rough, r0, r_h)
    f_hh = -2.0 * r_h / cos_t
    f_vv = 2.0 * r_v / cos_t
    pre = 2.0 * sin_t**2 / cos_t
    # Not C17 eq. (16), which misses the SPM limit (module docstring); the F92 standard form.
    big_f_hh = -pre * (1.0 + r_h) ** 2 * (eps - 1.0) / cos_t**2
    big_f_vv = pre * ((1.0 - eps * cos_t**2 / (eps - sin_t**2)) * (1.0 - r_v) ** 2
                      + (1.0 - 1.0 / eps) * (1.0 + r_v) ** 2)
    out = []
    for f, big_f in ((f_hh, big_f_hh), (f_vv, big_f_vv)):
        sigma = (0.5 * k**2 * np.abs(f) ** 2 * np.exp(-4.0 * kz2s2) * s1
                 + 0.5 * k**2 * np.real(np.conj(f) * big_f) * np.exp(-3.0 * kz2s2) * s2
                 + 0.125 * k**2 * np.abs(big_f) ** 2 * np.exp(-2.0 * kz2s2) * s3)
        out.append(sigma)
    return out[0], out[1]


def spm(eps, s_m, l_m, theta, k, correlation):
    """First-order small-perturbation model (check of the IEM's small-ks limit)."""
    eps = np.asarray(eps, complex)
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    root = np.sqrt(eps - sin_t**2)
    a_hh = (eps - 1.0) / (cos_t + root) ** 2
    a_vv = (eps - 1.0) * (sin_t**2 - eps * (1.0 + sin_t**2)) / (eps * cos_t + root) ** 2
    w1 = np.exp(_log_w(1.0, 2.0 * k * sin_t, l_m, correlation))
    pre = 8.0 * k**4 * s_m**2 * cos_t**4 * w1
    return pre * np.abs(a_hh) ** 2, pre * np.abs(a_vv) ** 2


def spm_check(k, theta_deg=(20.0, 40.0, 60.0)):
    """Max |IEM - SPM| in dB at ks = 0.02, kl = 1 and 2, both correlation functions.

    SPM is the first-order term; for a Gaussian spectrum at large kl the higher orders dominate
    even at small ks, so the check uses kl <= 2 where the first order dominates.
    """
    eps = dobson85_permittivity(0.2, 9.65e9)
    s = 0.02 / k
    worst = 0.0
    for correlation in ("exponential", "gaussian"):
        for theta in np.radians(theta_deg):
            for l in (1.0 / k, 2.0 / k):
                i_hh, i_vv = iem(eps, s, l, theta, k, correlation)
                p_hh, p_vv = spm(eps, s, l, theta, k, correlation)
                worst = max(worst, abs(10 * np.log10(i_hh / p_hh)), abs(10 * np.log10(i_vv / p_vv)))
    return float(worst)


def iem_c17_eq10(ks, kl, theta):
    """C17 eq. (10) second condition, value to compare with 0.25."""
    return (ks * np.cos(theta)) ** 2 / np.sqrt(0.46 * kl) * np.exp(
        -np.sqrt(0.92 * kl * (1.0 - np.sin(theta))))


def model_sigma(model, band_k, frequency_hz, s_m, l_m, mv, theta):
    """(sigma_hh, sigma_vv) linear for model in {"O04", "O92", "IEM"} at one theta (rad)."""
    ks = band_k * np.asarray(s_m, float)
    if model == "O04":
        return oh2004(np.asarray(mv, float), ks, theta)
    eps = dobson85_permittivity(mv, frequency_hz)
    if model == "O92":
        return oh1992(eps, ks, theta)
    if model == "IEM":
        return iem(eps, s_m, l_m, theta, band_k)
    if model == "IEM_R0switch":
        return iem(eps, s_m, l_m, theta, band_k, reflection="switch")
    raise ValueError(model)
