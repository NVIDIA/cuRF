# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Diffuse scattering from materials, and the diffuse example.

A 40 x 40 m horizontal plate at the SRP, seen at 35 deg grazing from 3 km, imaged at
0.5 m (Hamming) in FD and TD. Image energy is calibrated by a 1 m^2 point reference at
the plate center through the same collection. The diffuse image of a single-material
scene is image(S, diffuse on) - sqrt(1 - S^2) image(S = 0): processing is linear, and
every face's PO scales by sqrt(1 - S^2).

The diffuse example (complex-scene-cpp/assets/diffuse-yard, README "Diffuse scattering")
runs its committed config and must match the concrete model of the plate checks.
"""

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import test_sar  # target placement, grid and readers of the SAR checks
from complex_scene_diffuse import (
    DIFFUSE_BACKSCATTERING,
    DIFFUSE_CARRIER_HZ,
    DIFFUSE_DENSE,
    DIFFUSE_DENSITY_PER_M2,
    DIFFUSE_GRID_N,
    DIFFUSE_INCIDENCE_RAD,
    DIFFUSE_INTERIOR_HALF_M,
    DIFFUSE_MAX_TILE_M,
    DIFFUSE_ON,
    DIFFUSE_PLATE_CELLS,
    DIFFUSE_PLATE_M,
    DIFFUSE_S,
    DIFFUSE_SBR_PATHS_PER_ROW,
    DIFFUSE_SHADOW_BAND_M,
    DIFFUSE_SRP_M,
    DIFFUSE_TX_PER_BLOCK,
    DIFFUSE_WALL_HEIGHT_M,
    DIFFUSE_WALL_WIDTH_M,
    DIFFUSE_YARD_CONCRETE_S,
    DIFFUSE_YARD_OPEN,
    EXAMPLE_CONFIG_DIRECTORY,
    diffuse_collection,
    diffuse_grid_triangles,
    diffuse_platform_positions_m,
    diffuse_scene_variant,
)
from complex_scene_scale import (
    METAL_CATALOG,
    declared_budgets,
    round_up,
    set_budgets,
    write_scale_json,
)
from complex_scene_variants import (
    MESH_ID,
    ROOT,
    VARIANT_DIRECTORY,
    apply_overrides,
    assert_refused,
    build_variant,
    midpoint_split_bound,
    point_scene_model,
    point_target,
    scattering_amplitude,
    set_solver,
    solver_params,
    work_limit_overrides,
    write_config,
    written_blocks,
    written_carrier_field,
)

DIFFUSE_SIGMA0_TOLERANCE_DB = 0.3
DIFFUSE_CV_TOLERANCE = 0.05
DIFFUSE_FD_TD_TOLERANCE_DB = 0.1
DIFFUSE_SHADOW_RATIO_DB = -40.0


# ---------------------------------------------------------------------------
# The diffuse models in closed form
# ---------------------------------------------------------------------------


def diffuse_lobe_normalization(alpha: int, theta_rad: float) -> float:
    """Sionna RT's F_alpha(theta_i), with explicit binomials."""
    total = 0.0
    for k in range(alpha + 1):
        integral = 2 * math.pi / (k + 1)
        if k % 2 == 1:
            integral *= math.cos(theta_rad) * sum(
                math.comb(2 * w, w) * math.sin(theta_rad) ** (2 * w) / 4**w
                for w in range((k - 1) // 2 + 1)
            )
        total += math.comb(alpha, k) * integral
    return total / 2**alpha


def diffuse_sigma0(
    pattern: str, reflectivity: float, theta_rad: float, s: float = DIFFUSE_S
) -> float:
    """Monostatic sigma0 = 4 pi S^2 |Gamma|^2 cos(theta_i) f_s(k_i, -k_i) (Sionna RT)."""
    cosine = math.cos(theta_rad)
    if pattern == "lambertian":
        return 4 * s * s * reflectivity * cosine * cosine
    a_r = DIFFUSE_BACKSCATTERING["exponent_alpha_r"]
    a_i = DIFFUSE_BACKSCATTERING["exponent_alpha_i"]
    lam = DIFFUSE_BACKSCATTERING["lambda_r"]
    pattern_value = (lam * cosine ** (2 * a_r) + (1 - lam)) / (
        lam * diffuse_lobe_normalization(a_r, theta_rad)
        + (1 - lam) * diffuse_lobe_normalization(a_i, theta_rad)
    )
    return 4 * math.pi * s * s * reflectivity * cosine * pattern_value


def diffuse_concrete_reflectivity(theta_rad: float) -> float:
    """|Gamma_h|^2 of the catalog's concrete (ITU-R P.2040) at 10 GHz."""
    entry = json.loads((ROOT / METAL_CATALOG).read_text())["concrete"]
    value = {
        key: entry[key]["value"] if isinstance(entry[key], dict) else entry[key] for key in "abcd"
    }
    f_ghz = DIFFUSE_CARRIER_HZ / 1e9
    eps = value["a"] * f_ghz ** value["b"] - 1j * 17.98 * value["c"] * f_ghz ** value["d"] / f_ghz
    cosine, sine = math.cos(theta_rad), math.sin(theta_rad)
    root = np.sqrt(eps - sine * sine)
    return float(abs((cosine - root) / (cosine + root)) ** 2)


# ---------------------------------------------------------------------------
# Scenes, cases and runs
# ---------------------------------------------------------------------------


def diffuse_write_obj(name: str, labeled: dict) -> str:
    """Write an OBJ of label -> triangles under the physics inputs; return its path."""
    lines = []
    count = 0
    for label, triangles in labeled.items():
        lines.append(f"usemtl {label}")
        for triangle in triangles:
            for vertex in triangle:
                lines.append("v {:.17g} {:.17g} {:.17g}".format(*vertex))
            lines.append(f"f {count + 1} {count + 2} {count + 3}")
            count += 3
    path = ROOT / VARIANT_DIRECTORY / "diffuse-inputs" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return str(path)


def diffuse_plate_triangles() -> list:
    """The plate in the mesh frame (origin at its center), normal +z."""
    half = DIFFUSE_PLATE_M / 2
    return diffuse_grid_triangles(
        (-half, -half, 0.0), (DIFFUSE_PLATE_M, 0, 0), (0, DIFFUSE_PLATE_M, 0), DIFFUSE_PLATE_CELLS
    )


def diffuse_wall_triangles(facing_radar: bool = False) -> list:
    """A wall DIFFUSE_WALL_HEIGHT_M high.

    By default it is on the plate's near edge with normal +y (away from the radar; it only
    shadows the near half). With facing_radar it is on the far edge with normal -y, so the
    plate in front of it and the wall form a dihedral for SBR.
    """
    half = DIFFUSE_WALL_WIDTH_M / 2
    if facing_radar:
        y = DIFFUSE_PLATE_M / 2 + 0.05
        return diffuse_grid_triangles(
            (-half, y, 0.0),
            (DIFFUSE_WALL_WIDTH_M, 0, 0),
            (0, 0, DIFFUSE_WALL_HEIGHT_M),
            DIFFUSE_PLATE_CELLS,
        )
    y = -DIFFUSE_PLATE_M / 2 - 0.05
    return diffuse_grid_triangles(
        (half, y, 0.0),
        (-DIFFUSE_WALL_WIDTH_M, 0, 0),
        (0, 0, DIFFUSE_WALL_HEIGHT_M),
        DIFFUSE_PLATE_CELLS,
    )


@dataclass(frozen=True)
class DiffuseCase:
    """One diffuse run: mesh, the plate's catalog material and diffuse settings."""

    name: str
    mode: str = "fd"  # "fd" or "td"
    catalog: str = "pec"  # the plate's catalog material: "pec" or "concrete"
    catalog_s: float = 0.0  # S in the catalog entry itself
    override: dict | None = None  # the material map's diffuse object for every label
    diffuse: dict | None = None  # the solver's diffuse block, or None
    wall: bool = False
    wall_facing: bool = False  # the wall faces the radar (a dihedral with the plate)
    method: str = "po"  # "po", or "sbr" (the wall then faces the radar)
    tx_per_block: int = DIFFUSE_TX_PER_BLOCK
    chunk_entries: int | None = None  # None leaves max_chunk_entries at its default

    def triangles(self) -> dict:
        """Label -> triangles of the case's mesh."""
        labeled = {"plate": diffuse_plate_triangles()}
        facing = self.wall_facing or self.method == "sbr"
        if self.wall or facing:
            labeled["wall"] = diffuse_wall_triangles(facing_radar=facing)
        return labeled

    def tile_bound(self) -> int:
        """An upper bound on the PO tiles after splitting at DIFFUSE_MAX_TILE_M."""
        triangles = [t for group in self.triangles().values() for t in group]
        return midpoint_split_bound(triangles, DIFFUSE_MAX_TILE_M)

    def area_m2(self) -> float:
        """The mesh area (m^2)."""
        wall = self.wall or self.wall_facing or self.method == "sbr"
        return DIFFUSE_PLATE_M**2 + (DIFFUSE_WALL_WIDTH_M * DIFFUSE_WALL_HEIGHT_M if wall else 0.0)

    def path_slots(self) -> int:
        """SBR path slots per row (0 for po)."""
        return DIFFUSE_SBR_PATHS_PER_ROW if self.method == "sbr" else 0

    def carrier_columns(self) -> int:
        """Tiles plus a bound on the diffuse points (2^m <= 2 A rho per tile, or 1)."""
        diffuse = 0
        if self.diffuse and self.diffuse.get("enabled"):
            density = self.diffuse.get("density_per_m2", DIFFUSE_DENSITY_PER_M2)
            diffuse = int(2 * self.area_m2() * density) + self.tile_bound()
        return self.tile_bound() + diffuse + self.path_slots()


def diffuse_on(pattern: str = "lambertian", s: float = DIFFUSE_S) -> dict:
    """A material-map diffuse override."""
    override = {"scattering_coeff": s, "scattering_pattern": pattern}
    if pattern == "backscattering":
        override.update(DIFFUSE_BACKSCATTERING)
    return override


def diffuse_variant(case: DiffuseCase) -> dict:
    """The diffuse collection with the case's OBJ scene in its scatter stage."""
    labeled = case.triangles()
    obj = diffuse_write_obj(f"{case.name}.obj", labeled)
    catalog_entries = json.loads((ROOT / METAL_CATALOG).read_text())
    plate_material = (
        {"permittivity_model": "pec"}
        if case.catalog == "pec"
        else dict(catalog_entries[case.catalog])
    )
    plate_material["scattering_coeff"] = case.catalog_s
    catalog = {"plate_material": plate_material}
    mapping = {}
    for label in labeled:
        entry = {"catalog_material": "plate_material"}
        if case.override is not None:
            entry["diffuse"] = dict(case.override)
        mapping[label] = entry
    mesh = {
        "obj": obj,
        "id": MESH_ID,
        "materials": write_scale_json(f"diffuse-{case.name}-catalog.json", catalog),
        "material_map": write_scale_json(
            f"diffuse-{case.name}-map.json", {"material_map": mapping}
        ),
        "material_frequency_hz": DIFFUSE_CARRIER_HZ,
    }
    solver = {
        "method": case.method,
        "polarization": "hh",
        "max_tile_m": DIFFUSE_MAX_TILE_M,
        "shadowing": True,
    }
    if case.method == "sbr":
        solver.update({"max_bounces": 2, "max_paths_per_row": case.path_slots()})
    if case.chunk_entries is not None:
        solver["max_chunk_entries"] = case.chunk_entries
    if case.diffuse is not None:
        solver["diffuse"] = dict(case.diffuse)
    return diffuse_scene_variant(
        case.mode,
        case.tx_per_block,
        mesh,
        solver,
        sum(len(group) for group in labeled.values()),
        case.tile_bound(),
        case.carrier_columns(),
        case.path_slots(),
        case.chunk_entries,
    )


def diffuse_point_reference(mode: str) -> dict:
    """The diffuse collection with one 1 m^2 point at the plate center."""
    config = diffuse_collection(mode)
    scene = config["models"][point_scene_model(config)]["params"]
    scene["targets"] = [point_target(DIFFUSE_SRP_M, (0.0, 0.0, 0.0), 1.0)]
    apply_overrides(config, work_limit_overrides(config, 1))
    budgets = declared_budgets(0, 1, DIFFUSE_TX_PER_BLOCK, 0, 0, False)
    budgets["device"] += round_up(
        DIFFUSE_GRID_N * DIFFUSE_GRID_N * (8 + 32) + (256 << 20), 256 << 20
    )
    set_budgets(config, budgets)
    return config


DIFFUSE_RUNS = {
    "fd-point": None,
    "td-point": None,
    "fd-base": DiffuseCase("fd-base"),
    "td-base": DiffuseCase("td-base", mode="td"),
    "fd-lambertian": DiffuseCase("fd-lambertian", override=diffuse_on(), diffuse=DIFFUSE_ON),
    "td-lambertian": DiffuseCase(
        "td-lambertian", mode="td", override=diffuse_on(), diffuse=DIFFUSE_ON
    ),
    "fd-backscattering": DiffuseCase(
        "fd-backscattering", override=diffuse_on("backscattering"), diffuse=DIFFUSE_ON
    ),
    "fd-lambertian-dense": DiffuseCase(
        "fd-lambertian-dense", override=diffuse_on(), diffuse=DIFFUSE_DENSE
    ),
    "fd-backscattering-dense": DiffuseCase(
        "fd-backscattering-dense", override=diffuse_on("backscattering"), diffuse=DIFFUSE_DENSE
    ),
    "fd-concrete-base": DiffuseCase("fd-concrete-base", catalog="concrete"),
    "fd-concrete": DiffuseCase(
        "fd-concrete", catalog="concrete", override=diffuse_on(), diffuse=DIFFUSE_ON
    ),
    "fd-shadow": DiffuseCase("fd-shadow", override=diffuse_on(), diffuse=DIFFUSE_ON, wall=True),
    "fd-shadow-base": DiffuseCase("fd-shadow-base", wall=True),
    "fd-enabled-s0": DiffuseCase("fd-enabled-s0", diffuse=DIFFUSE_ON),
    "fd-lambertian-chunk256": DiffuseCase(
        "fd-lambertian-chunk256", override=diffuse_on(), diffuse=DIFFUSE_ON, chunk_entries=256
    ),
    "fd-lambertian-tx4": DiffuseCase(
        "fd-lambertian-tx4", override=diffuse_on(), diffuse=DIFFUSE_ON, tx_per_block=4
    ),
    "fd-dihedral-po": DiffuseCase(
        "fd-dihedral-po", override=diffuse_on(), diffuse=DIFFUSE_ON, wall_facing=True
    ),
    "fd-dihedral-sbr": DiffuseCase(
        "fd-dihedral-sbr", override=diffuse_on(), diffuse=DIFFUSE_ON, method="sbr"
    ),
    "fd-catalog-s-disabled": DiffuseCase(
        "fd-catalog-s-disabled", catalog_s=DIFFUSE_S, diffuse={"enabled": False}
    ),
    "fd-catalog-s-absent": DiffuseCase("fd-catalog-s-absent", catalog_s=DIFFUSE_S),
}


@pytest.fixture(scope="module")
def diffuse_runs(run_pipeline):
    """Each diffuse run once per module; failures are remembered."""
    cache: dict[str, object] = {}

    def get(name: str):
        if name not in cache:
            try:
                case = DIFFUSE_RUNS[name]
                mode = name.split("-")[0]
                source = test_sar.FD if mode == "fd" else test_sar.TD
                config = diffuse_point_reference(mode) if case is None else diffuse_variant(case)
                path = write_config(config, f"diffuse-{name}", source)
                cache[name] = run_pipeline(path, f"diffuse-{name}")
            except pytest.fail.Exception as error:
                cache[name] = error
        result = cache[name]
        if isinstance(result, BaseException):
            pytest.fail(str(result), pytrace=False)
        return result

    return get


def diffuse_run_image(run) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(complex image [y, x], x, y) with x and y relative to the plate center (m)."""
    image = test_sar.Image(run)
    meta = json.loads(run.files("block-*-product-metadata.json")[-1].read_text())
    origin = np.array(meta["grid_origin_scene_m"], dtype=float)
    data = run.files("block-*-product-data.c64le")[0].name.split("-")[1]
    x = origin[0] + run.tensor(f"block-{data}-product-axis_x.f64le") - DIFFUSE_SRP_M[0]
    y = origin[1] + run.tensor(f"block-{data}-product-axis_y.f64le") - DIFFUSE_SRP_M[1]
    return image.values.astype(np.complex128), x, y


def diffuse_image(diffuse_runs, on: str, base: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """image(on) - sqrt(1 - S^2) image(base), and the axes."""
    values, x, y = diffuse_run_image(diffuse_runs(on))
    base_values, base_x, base_y = diffuse_run_image(diffuse_runs(base))
    assert np.array_equal(x, base_x) and np.array_equal(y, base_y)
    return values - math.sqrt(1 - DIFFUSE_S**2) * base_values, x, y


def diffuse_point_energy(diffuse_runs, mode: str) -> float:
    """Image energy of the 1 m^2 point reference."""
    values, _, _ = diffuse_run_image(diffuse_runs(f"{mode}-point"))
    return float(np.sum(np.abs(values) ** 2))


def diffuse_region(x, y, x_half: float, y_band: tuple[float, float]) -> np.ndarray:
    """Pixels with |x| <= x_half and y inside y_band."""
    xx, yy = np.meshgrid(x, y)
    return (np.abs(xx) <= x_half) & (yy >= y_band[0]) & (yy <= y_band[1])


def diffuse_mean_sigma0(diffuse_runs, mode: str, on: str, base: str) -> tuple[float, np.ndarray]:
    """Mean diffuse sigma0 over the plate interior, and the interior pixel intensities."""
    diffuse, x, y = diffuse_image(diffuse_runs, on, base)
    interior = diffuse_region(
        x, y, DIFFUSE_INTERIOR_HALF_M, (-DIFFUSE_INTERIOR_HALF_M, DIFFUSE_INTERIOR_HALF_M)
    )
    intensity = np.abs(diffuse[interior]) ** 2
    area_m2 = (2 * DIFFUSE_INTERIOR_HALF_M) ** 2
    return float(np.sum(intensity) / diffuse_point_energy(diffuse_runs, mode) / area_m2), intensity


def power_db(ratio: float) -> float:
    """A power ratio in dB."""
    return 10 * math.log10(ratio)


@pytest.mark.parametrize(
    "run, expected",
    [
        ("fd-lambertian", lambda: diffuse_sigma0("lambertian", 1.0, DIFFUSE_INCIDENCE_RAD)),
        ("fd-backscattering", lambda: diffuse_sigma0("backscattering", 1.0, DIFFUSE_INCIDENCE_RAD)),
        (
            "fd-concrete",
            lambda: diffuse_sigma0(
                "lambertian",
                diffuse_concrete_reflectivity(DIFFUSE_INCIDENCE_RAD),
                DIFFUSE_INCIDENCE_RAD,
            ),
        ),
    ],
    ids=["pec-lambertian", "pec-backscattering", "concrete-lambertian"],
)
def test_diffuse_plate_mean_sigma0_matches_the_model(diffuse_runs, run, expected):
    """Mean diffuse sigma0 over the plate interior against the model at the plate center."""
    base = "fd-concrete-base" if "concrete" in run else "fd-base"
    measured, _ = diffuse_mean_sigma0(diffuse_runs, "fd", run, base)
    model = expected()
    print(f"{run}: sigma0 {power_db(measured):.3f} dB, model {power_db(model):.3f} dB")
    assert abs(power_db(measured / model)) <= DIFFUSE_SIGMA0_TOLERANCE_DB


@pytest.mark.parametrize("run", ["fd-lambertian-dense", "fd-backscattering-dense"])
def test_diffuse_plate_speckle_is_exponential(diffuse_runs, run):
    """Single-look intensity of the interior pixels has a coefficient of variation of 1.

    The same plate at DIFFUSE_SPECKLE_DENSITY_PER_M2, where the speckle is fully developed.
    """
    _, intensity = diffuse_mean_sigma0(diffuse_runs, "fd", run, "fd-base")
    cv = float(np.std(intensity) / np.mean(intensity))
    print(f"{run}: coefficient of variation {cv:.4f} over {intensity.size} pixels")
    assert abs(cv - 1.0) <= DIFFUSE_CV_TOLERANCE


def test_diffuse_fd_and_td_mean_sigma0_agree(diffuse_runs):
    """The same diffuse plate in FD and TD: mean sigma0 within 0.1 dB."""
    fd, _ = diffuse_mean_sigma0(diffuse_runs, "fd", "fd-lambertian", "fd-base")
    td, _ = diffuse_mean_sigma0(diffuse_runs, "td", "td-lambertian", "td-base")
    print(f"FD {power_db(fd):.3f} dB, TD {power_db(td):.3f} dB")
    assert abs(power_db(fd / td)) <= DIFFUSE_FD_TD_TOLERANCE_DB


def test_shadowed_half_has_no_diffuse_energy(diffuse_runs):
    """A wall shadows the near half: its diffuse energy is <= -40 dB of the lit half's.

    Measured from the diffuse carriers: sum |a|^2 of the class 1
    carriers over each half's band, all rows of the first block. The image ratio over the
    same bands is printed for information; there, integrated Hamming sidelobes of the lit
    half set a floor near -42 dB that covers empty ground as well.
    """
    run = diffuse_runs("fd-shadow")
    block = written_blocks(run)[0]
    classes = written_carrier_field(run, block, "class_id")
    anchor_m = written_carrier_field(run, block, "anchor")
    position_m = written_carrier_field(run, block, "entry_pos") + anchor_m - DIFFUSE_SRP_M
    power = np.abs(scattering_amplitude(run, block)) ** 2
    diffuse = classes == 1
    x_m, y_m = position_m[..., 0], position_m[..., 1]
    inside = diffuse[np.newaxis, :] & (np.abs(x_m) <= DIFFUSE_INTERIOR_HALF_M)
    low, high = DIFFUSE_SHADOW_BAND_M
    lit = float(np.sum(power[inside & (y_m >= low) & (y_m <= high)]))
    shadowed = float(np.sum(power[inside & (y_m >= -high) & (y_m <= -low)]))
    ratio = power_db(shadowed / lit) if shadowed > 0 else -math.inf

    image, x, y = diffuse_image(diffuse_runs, "fd-shadow", "fd-shadow-base")
    lit_band = diffuse_region(x, y, DIFFUSE_INTERIOR_HALF_M, DIFFUSE_SHADOW_BAND_M)
    shadow_band = diffuse_region(x, y, DIFFUSE_INTERIOR_HALF_M, (-high, -low))
    image_ratio = power_db(
        float(np.sum(np.abs(image[shadow_band]) ** 2)) / float(np.sum(np.abs(image[lit_band]) ** 2))
    )
    print(
        f"carriers: shadowed / lit {ratio:.1f} dB (lit {lit:.1f} m^2); image {image_ratio:.1f} dB"
    )
    assert lit > 0 and ratio <= DIFFUSE_SHADOW_RATIO_DB


@pytest.mark.parametrize("run", ["fd-catalog-s-disabled", "fd-catalog-s-absent"])
def test_diffuse_off_is_bit_identical(diffuse_runs, run):
    """With diffuse off (disabled, or no block), a nonzero catalog S changes nothing."""
    base, other = diffuse_runs("fd-base"), diffuse_runs(run)
    for field in ("product-data.c64le", "signal-data.c64le"):
        expected, measured = base.blocks(field), other.blocks(field)
        assert len(expected) == len(measured) and expected
        for a, b in zip(expected, measured, strict=True):
            assert np.array_equal(a.view(np.uint8), b.view(np.uint8)), field


def test_diffuse_carriers_carry_the_diffuse_class(diffuse_runs):
    """Diffuse carriers follow the tiles with class 1; their power sums to sigma0 * A.

    Row 0 of the first block: the tiles (class 0), then the diffuse points (class 1). With
    a PEC plate and the lambertian pattern, sum |a|^2 over the points equals the model
    sigma0 at each tile's own incidence times the tile areas; at the plate center's
    incidence it is within 1 % for this plate.
    """
    run = diffuse_runs("fd-lambertian")
    block = written_blocks(run)[0]
    classes = written_carrier_field(run, block, "class_id")
    columns = classes.size
    row0 = scattering_amplitude(run, block)[0]
    tiles = int(np.sum(classes == 0))
    assert np.all(classes[:tiles] == 0) and np.all(classes[tiles:] == 1) and tiles < columns
    power = float(np.sum(np.abs(row0[tiles:]) ** 2))
    model = diffuse_sigma0("lambertian", 1.0, DIFFUSE_INCIDENCE_RAD) * DIFFUSE_PLATE_M**2
    print(f"diffuse points {columns - tiles}, sum |a|^2 {power:.2f} m^2, sigma0 A {model:.2f} m^2")
    assert abs(power / model - 1.0) <= 0.01


def diffuse_bitwise_equal(first, second, pattern: str) -> int:
    """Byte-compare every file matching pattern in two runs; return how many."""
    a, b = sorted(first.files(pattern)), sorted(second.files(pattern))
    assert len(a) == len(b) and a, pattern
    for x, y in zip(a, b, strict=True):
        assert x.name == y.name and x.read_bytes() == y.read_bytes(), x.name
    return len(a)


def test_diffuse_enabled_with_zero_s_is_bit_identical(diffuse_runs):
    """Diffuse enabled with S = 0 everywhere: no points, and every output equals the base."""
    base, run = diffuse_runs("fd-base"), diffuse_runs("fd-enabled-s0")
    files = sum(
        diffuse_bitwise_equal(base, run, pattern)
        for pattern in (
            "block-*-product-data.c64le",
            "block-*-signal-data.c64le",
            "block-*-carrier-*le",
        )
    )
    print(f"{files} files identical")


def test_diffuse_points_do_not_depend_on_chunking_or_blocks(diffuse_runs):
    """The diffuse carriers, and so the image, do not depend on chunking or rows per block.

    The draws are keyed on (seed, tile, point), never on a chunk index or a row.

    max_chunk_entries 256: every carrier file and the image are byte-identical. Four rows
    per block instead of eight: each row's amplitudes are identical and its positions agree
    within 1e-9 m (each block writes positions about its own anchor).
    """
    reference = diffuse_runs("fd-lambertian")
    chunked = diffuse_runs("fd-lambertian-chunk256")
    files = diffuse_bitwise_equal(reference, chunked, "block-*-carrier-*le")
    diffuse_bitwise_equal(reference, chunked, "block-*-product-data.c64le")

    def rows(run):
        amplitude, position = [], []
        for block in written_blocks(run):
            anchor_m = written_carrier_field(run, block, "anchor")
            amplitude.append(written_carrier_field(run, block, "amplitude"))
            position.append(written_carrier_field(run, block, "entry_pos") + anchor_m)
        return np.concatenate(amplitude), np.concatenate(position)

    eight, four = rows(reference), rows(diffuse_runs("fd-lambertian-tx4"))
    assert eight[0].shape == four[0].shape
    assert np.array_equal(eight[0].view(np.uint8), four[0].view(np.uint8))
    worst_m = float(np.max(np.abs(eight[1] - four[1])))
    print(
        f"chunking: {files} carrier files identical; "
        f"4 rows per block: positions within {worst_m:.2e} m"
    )
    assert worst_m <= 1e-9


def test_sbr_path_slots_follow_the_diffuse_points(diffuse_runs):
    """With method sbr, the path slots follow the tiles and the diffuse points.

    The columns are the tiles (class 0, order 1), the diffuse points (class 1, order 1),
    then the path slots (class 0; order >= 2 where used). The tiles and diffuse points are
    byte-identical to the same scene's po run.
    """
    po, sbr = diffuse_runs("fd-dihedral-po"), diffuse_runs("fd-dihedral-sbr")
    block = written_blocks(sbr)[0]
    classes = written_carrier_field(sbr, block, "class_id")
    orders = written_carrier_field(sbr, block, "bounce_order")
    po_classes = written_carrier_field(po, block, "class_id")
    tiles = int(np.argmax(po_classes == 1))
    points = int(np.sum(po_classes == 1))
    assert tiles > 0 and points > 0 and po_classes.size == tiles + points
    assert np.all(classes[:tiles] == 0) and np.all(orders[:tiles] == 1)
    assert np.all(classes[tiles : tiles + points] == 1) and np.all(
        orders[tiles : tiles + points] == 1
    )
    slots = slice(tiles + points, None)
    amplitude = written_carrier_field(sbr, block, "amplitude")
    used = np.any(amplitude[:, slots] != 0, axis=tuple(range(2, amplitude.ndim)))
    used = np.any(used, axis=0)
    assert np.all(classes[slots] == 0)
    assert np.any(used) and np.all(orders[slots][used] >= 2)
    for field in ("amplitude", "entry_pos"):
        a = written_carrier_field(sbr, block, field)[:, : tiles + points]
        b = written_carrier_field(po, block, field)
        assert np.array_equal(a, b), field
    print(
        f"tiles {tiles}, diffuse points {points}, "
        f"slots used {int(np.sum(used))} of {classes.size - tiles - points}"
    )


DIFFUSE_REFUSALS = {
    "diffuse-with-points": r"diffuse|unknown|not allowed|po and sbr",
    "density-zero": "density_per_m2",
    "catalog-s-above-one": r"scattering_coeff must be in \[0, 1\]",
    "override-unknown-field": "material_map",
}


def diffuse_refusal_variant(name: str) -> dict:
    """The diffuse config with one invalid diffuse setting, by DIFFUSE_REFUSALS name."""
    if name == "diffuse-with-points":
        variant = build_variant(
            diffuse_collection("fd"), [point_target(DIFFUSE_SRP_M, (0, 0, 0), 1.0)]
        )
        set_solver(variant, {**solver_params(variant), "diffuse": {"enabled": True}})
        return variant
    if name == "density-zero":
        return diffuse_variant(
            DiffuseCase(
                "refuse-density",
                override=diffuse_on(),
                diffuse={"enabled": True, "density_per_m2": 0.0},
            )
        )
    if name == "catalog-s-above-one":
        return diffuse_variant(DiffuseCase("refuse-catalog", catalog_s=1.5, diffuse=DIFFUSE_ON))
    if name == "override-unknown-field":
        return diffuse_variant(
            DiffuseCase("refuse-override", override={"roughness": 1.0}, diffuse=DIFFUSE_ON)
        )
    raise ValueError(name)


@pytest.mark.parametrize("name", list(DIFFUSE_REFUSALS))
def test_complex_stage_refuses_invalid_diffuse(run_refused, name):
    """Invalid diffuse settings are refused, not run."""
    config = write_config(diffuse_refusal_variant(name), f"diffuse-refuse-{name}", test_sar.FD)
    code, diagnostics, run = run_refused(config, f"diffuse-refuse-{name}")
    print(f"{name}: exit {code}: {diagnostics.strip()[-300:]}")
    assert_refused(code, diagnostics, run, DIFFUSE_REFUSALS[name])


# ---------------------------------------------------------------------------
# The diffuse example (complex-scene-cpp/assets/diffuse-yard)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def diffuse_yard_runs(run_pipeline):
    """The committed diffuse example, on and off, each once per module."""
    runs = {}

    def get(name: str):
        if name not in runs:
            path = Path(EXAMPLE_CONFIG_DIRECTORY) / name
            runs[name] = run_pipeline(str(path), f"example-{path.stem}")
        return runs[name]

    return get


def test_diffuse_example_runs_and_matches_the_concrete_model(diffuse_yard_runs, diffuse_runs):
    """The committed example runs as written, with diffuse points only when diffuse is on.

    With diffuse off there are no class-1 carriers. With diffuse on, the power of the
    diffuse points on the lit open yard (first pulse) is concrete's lambertian sigma0 from
    the example catalog (S 0.2) times the yard area, within DIFFUSE_SIGMA0_TOLERANCE_DB. The
    carriers are measured, not the image: the containers' sidelobes would bias an image
    measure of the yard.
    """
    on = diffuse_yard_runs("diffuse-yard-fd-sbr.yaml")
    off = diffuse_yard_runs("diffuse-yard-fd-sbr-off.yaml")
    assert not np.any(written_carrier_field(off, written_blocks(off)[0], "class_id") == 1)
    block = written_blocks(on)[0]
    classes = written_carrier_field(on, block, "class_id")
    amplitude = scattering_amplitude(on, block)[0]
    position = (
        written_carrier_field(on, block, "entry_pos") + written_carrier_field(on, block, "anchor")
    )[0]
    local = position - DIFFUSE_SRP_M
    (x0, x1), (y0, y1) = DIFFUSE_YARD_OPEN
    yard = (
        (classes == 1)
        & (np.abs(local[:, 2]) < 1e-3)
        & (local[:, 0] >= x0)
        & (local[:, 0] <= x1)
        & (local[:, 1] >= y0)
        & (local[:, 1] <= y1)
    )
    area_m2 = (x1 - x0) * (y1 - y0)
    measured = float(np.sum(np.abs(amplitude[yard]) ** 2)) / area_m2
    to_radar = diffuse_platform_positions_m()[0] - (DIFFUSE_SRP_M + [0.0, (y0 + y1) / 2, 0.0])
    incidence = math.acos(to_radar[2] / float(np.linalg.norm(to_radar)))
    model = diffuse_sigma0(
        "lambertian", diffuse_concrete_reflectivity(incidence), incidence, DIFFUSE_YARD_CONCRETE_S
    )
    values, x, y = diffuse_run_image(on)
    xx, yy = np.meshgrid(x, y)
    region = (xx >= x0) & (xx <= x1) & (yy >= y0) & (yy <= y1)
    point_energy = diffuse_point_energy(diffuse_runs, "fd")
    image = float(np.sum(np.abs(values[region]) ** 2)) / point_energy / area_m2
    print(
        f"open yard: {int(np.sum(yard))} points, sigma0 {power_db(measured):.3f} dB, "
        f"model {power_db(model):.3f} dB; image {power_db(image):.2f} dB"
    )
    assert abs(power_db(measured / model)) <= DIFFUSE_SIGMA0_TOLERANCE_DB
