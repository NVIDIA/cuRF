# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the actual installed SDK from copied consumers outside its source tree."""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from verify_matx_sdk import verify_matx_sdk, verify_native_matx_sdk


def run(arguments, env, *, expect_failure=False):
    """Run a qualification command and enforce its expected exit status."""
    result = subprocess.run(arguments, env=env, capture_output=True, text=True, check=False)
    print(result.stdout, end="", flush=True)
    print(result.stderr, end="", flush=True)
    if (result.returncode != 0) != expect_failure:
        raise RuntimeError(f"Unexpected exit {result.returncode}: {arguments}")
    return result.stdout + result.stderr


def verify_contract(prefix, datadir, source):
    """Verify the installed C fingerprint, capabilities and required notices."""
    include = prefix / "include"
    manifest = (prefix / datadir / "curf/contract-manifest.txt").read_text()
    digest_line, payload = manifest.split("\n", 1)
    digest = digest_line.removeprefix("digest=")
    assert hashlib.sha256(payload.encode()).hexdigest() == digest
    rows = payload.splitlines()
    assert rows[0] == "curf-c-contract-v1"
    revision = int(rows[1].removeprefix("semantic_revision="))
    headers = dict(row.split(":", 1) for row in rows[2:])
    assert list(headers) == sorted(headers)
    assert set(headers) == {str(path.relative_to(include)) for path in include.rglob("*.h")}
    for name, expected in headers.items():
        contents = (include / name).read_bytes().replace(b"\r\n", b"\n")
        if name == "curf/contract.h":
            assert f'#define CURF_CONTRACT_DIGEST "{digest}"'.encode() in contents
            assert f"#define CURF_CONTRACT_SEMANTIC_REVISION {revision}".encode() in contents
            contents, count = re.subn(
                rb'(#define CURF_CONTRACT_DIGEST ")[0-9a-f]{64}(\")',
                lambda match: match[1] + b"0" * 64 + match[2],
                contents,
            )
            assert count == 1
        assert hashlib.sha256(contents).hexdigest() == expected, name
    assert headers["dlpack/dlpack.h"] == (
        "62052bef24bd69bb7b52e95428f9e99bd7951783850c36c5f2a41e71fd63c2fc"
    )
    info = json.loads((prefix / datadir / "curf/build-info.json").read_text())
    assert info["contract_digest"] == digest
    assert info["semantic_revision"] == revision
    capabilities = info["capabilities"]
    assert capabilities[:3] == ["core", "bootstrap", "simulation"]
    assert capabilities[3:] == [name for name in ("cphd", "sicd") if name in capabilities]
    assert info["numerical_backend"] == "MatX / CUDA / cuFFT" and info["library_cuda_kernels"]
    assert info["processing_profile"] == [
        "window-generation",
        "axis-window-phase",
        "pga-autofocus",
        "uniform-phase-transfer",
        "sar-range-compression",
        "regular-grid-backprojection",
        "fixed-grid-accumulation",
        "fixed-grid-explicit-tx-rx-accumulation",
        "explicit-point-backprojection",
        "retained-geometry-transitions",
        "tile-placement",
        "coordinate-lattices",
        "fmcw-complex-conditioning",
        "conventional-pulse-compression",
        "prepared-pulse-compression-requirements",
        "prepared-pulse-compression",
        "weighted-pulse-compression",
        "pulsed-physical-axes",
        "fmcw-counted-channel-gains",
        "windowed-spectrum",
        "fmcw-range-doppler",
        "fmcw-reference-chirp",
        "fmcw-physical-axes",
        "clutter-suppression",
        "velocity-notch",
        "power-reduction",
        "tdm-layout-and-compensation",
        "virtual-channel-assembly",
        "snapshot-gather",
        "array-geometry-and-steering",
        "spatial-covariance-and-conditioning",
        "hermitian-eigensystem",
        "eft-source-counting",
        "beamforming-bartlett-and-mvdr",
        "music-root-music-and-esprit",
        "angle-selection-and-rank-one-residual",
        "cfar-calibration",
        "cfar-thresholds-sparse-cascade",
        "detection-peaks-compaction",
        "detection-counted-lookup-expansion",
        "dbscan-group-reductions",
        "packed-iq-decode",
    ]
    assert info["capture_profile"] == [
        "closed-form-windows",
        "sar-warmed-fixed-signature-v1",
        "fmcw-warmed-fixed-signature-v1",
        "pulse-compression-warmed-fixed-signature-v1",
        "weighted-pulse-compression-warmed-fixed-signature-v1",
        "tdm-inline-schedules-and-prepared-assembly",
        "generic-and-prepared-tdm-snapshot-gather",
        "inline-steering-and-conditioning",
        "covariance-and-eft",
        "beamforming-and-bartlett-spectra",
        "supplied-eigenpair-music-with-caller-spectrum",
        "list-selection-and-supplied-response-residual",
        "detection-warmed-fixed-capacity-v1",
    ]
    assert info["backprojection_backends"] == [
        "direct_fp64",
        "direct_mixed",
        "direct_fp64_phase_lut",
        "direct_mixed_phase_lut",
        "direct_fp32",
        "direct_fp32_phase_lut",
        "direct_compensated_phase_lut",
        "block_taylor_fast",
    ]
    assert info["explicit_tx_rx_backprojection_backends"] == [
        "direct_fp64",
        "block_taylor_two_leg_fp64",
    ]
    features = (include / "curf/features.h").read_text()
    experimental = "#define CURF_HAS_EXPERIMENTAL_BACKPROJECTION 1" in features
    assert info["experimental_backprojection_backends"] == (
        [
            "block_taylor_expanded_fused",
            "block_taylor_expanded_fused_phase_lut_vectorized",
        ]
        if experimental
        else []
    )
    backend = info["private_backend"]
    assert backend["matx_version"] == "1.1.0"
    assert backend["cccl_version"] == "3.3.4"
    assert backend["index_bits"] == 64
    for name in ("matx", "thrust", "cub", "cuda"):
        assert not (include / name).exists(), name
    notices = prefix / datadir / "curf/licenses/backend"
    assert (notices / "backprojection/MATX_LICENSE").is_file()
    assert len(list(notices.glob("*-LICENSE"))) == 6
    dsp_license = prefix / datadir / "licenses/cuRF/dsp/LICENSE"
    assert dsp_license.read_bytes() == (prefix / datadir / "curf/LICENSE").read_bytes()
    assert (dsp_license.parent / "privatekernels.cuh").is_file()
    docs = prefix / datadir / "curf/docs"
    for name in (
        "reference/core/sar.md",
        "reference/core/backprojection.md",
        "reference/core/detection.md",
        "explanation/simulation/validation.md",
    ):
        assert (docs / name).is_file(), name
    # Maintainer notes stay in the repository outside the site allowlist.
    for name in ("validation", "internal", "planning", "style-guide.md"):
        assert not (docs / name).exists(), docs / name
    subprocess.run(
        [
            sys.executable,
            str(Path(source) / "tools/check_processing_docs.py"),
            "--root",
            str(prefix / datadir / "curf"),
            "--links-only",
            "--published",
        ],
        check=True,
    )
    return digest


def verify_detection_sdk(args, prefix, work, env):
    """Exercise the focused F4 entry points via installed component targets."""
    metadata = json.loads((prefix / args.datadir / "curf/build-info.json").read_text())
    client = Path(args.source) / "tests/installed_processing"
    build = work / "detection-consumers"
    run(
        [
            args.cmake,
            "-S",
            str(client),
            "-B",
            str(build),
            f"-DCMAKE_PREFIX_PATH={prefix}",
            f"-DCMAKE_CUDA_ARCHITECTURES={metadata['configured_cuda_architectures']}",
            f"-DMatX_DIR={args.matx_package}",
            f"-DCCCL_DIR={args.cccl_package}",
            "-DCURF_TEST_DETECTION_CUDA_HOST=ON",
            "-DCURF_TEST_DETECTION_MATX=ON",
        ],
        env,
    )
    run(
        [
            args.cmake,
            "--build",
            str(build),
            "--parallel",
            "4",
            "--target",
            "installed_detection_c",
            "installed_detection_cpp",
            "installed_detection_cuda",
            "installed_detection_matx",
        ],
        env,
    )
    run(
        [
            args.ctest,
            "--test-dir",
            str(build),
            "-R",
            r"^installed[.]detection_",
            "--output-on-failure",
        ],
        env,
    )


def verify_processing_examples(args, prefix, work, env):
    """Build and run the installed examples without discovering optional components."""
    examples = prefix / args.datadir / "curf/examples/core"
    expected_outputs = {
        "pulse-doppler": "Range 149.90 m, Doppler -187.50 Hz, radial velocity +2.81 m/s",
        "fmcw-range-doppler": "Range 7.49 m, Doppler -3750.00 Hz, radial velocity +7.30 m/s",
    }
    for name, expected in expected_outputs.items():
        consumer = work / f"example-source-{name}"
        shutil.copytree(examples / name, consumer)
        build = work / f"example-{name}"
        run(
            [
                args.cmake,
                "-S",
                str(consumer),
                "-B",
                str(build),
                f"-DCMAKE_PREFIX_PATH={prefix}",
                "-DCMAKE_DISABLE_FIND_PACKAGE_MatX=ON",
                "-DCMAKE_DISABLE_FIND_PACKAGE_CCCL=ON",
                "-DCMAKE_DISABLE_FIND_PACKAGE_tinyxml2=ON",
                "-DCMAKE_DISABLE_FIND_PACKAGE_holoscan=ON",
                "-DCMAKE_DISABLE_FIND_PACKAGE_HDF5=ON",
            ],
            env,
        )
        run([args.cmake, "--build", str(build)], env)
        output = run([str(build / name.replace("-", "_"))], env)
        assert output.strip() == expected, (name, output)


def main():
    """Run the verify installed sdk qualification."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("build", "source", "cmake", "ctest", "libdir", "datadir"):
        parser.add_argument(f"--{name}", required=True)
    for name in ("matx-package", "cccl-package"):
        parser.add_argument("--" + name, default="")
    args = parser.parse_args()
    build = Path(args.build).resolve()
    source = Path(args.source).resolve()
    work = Path(os.environ.get("CURF_SDK_TEST_ROOT", build)) / "sdk-validation"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)

    env = os.environ.copy()
    for name in (
        "CMAKE_PREFIX_PATH",
        "CMAKE_MODULE_PATH",
        "PYTHONPATH",
        "LD_LIBRARY_PATH",
        "LIBRARY_PATH",
        "CPATH",
        "CPLUS_INCLUDE_PATH",
        "C_INCLUDE_PATH",
    ):
        env.pop(name, None)
    original = work / "original-prefix"
    relocated = work / "relocated-prefix"
    run([args.cmake, "--install", str(build), "--prefix", str(original)], env)
    original.rename(relocated)
    assert not original.exists()
    digest = verify_contract(relocated, args.datadir, args.source)
    verify_matx_sdk(args, relocated, work, env)
    verify_native_matx_sdk(args, relocated, work, env)
    verify_detection_sdk(args, relocated, work, env)
    verify_processing_examples(args, relocated, work, env)

    installed_libdir = relocated / args.libdir
    build_info = json.loads((relocated / args.datadir / "curf/build-info.json").read_text())
    library = (installed_libdir / "libcurf_core.so").resolve(strict=True)
    assert library.name == f"libcurf_core.so.{build_info['version']}"
    assert (installed_libdir / "libcurf_common.so.1").is_file()
    assert not list(installed_libdir.glob("libcurf_processing.so*"))
    symbols = run(["nm", "--dynamic", "--defined-only", "--format=posix", str(library)], env)
    assert {row.split()[0] for row in symbols.splitlines()} == {
        "curf_contract_digest",
        "curf_apply_channel_gains",
        "curf_apply_channel_gains_counted",
        "curf_conjugate",
        "curf_dechirp",
        "curf_doppler_fft",
        "curf_doppler_fft_requirements",
        "curf_pulse_compress",
        "curf_pulse_compress_requirements",
        "curf_pulse_compress_weighted",
        "curf_pulse_compress_weighted_requirements",
        "curf_prepared_pulse_compression_create_weighted",
        "curf_prepared_pulse_compression_create",
        "curf_prepared_pulse_compression_requirements",
        "curf_prepared_pulse_compression_run",
        "curf_prepared_pulse_compression_wait_for_graph_retirement",
        "curf_prepared_pulse_compression_close",
        "curf_prepared_pulse_compression_destroy",
        "curf_generate_pulsed_range_axis",
        "curf_generate_pulsed_range_axis_requirements",
        "curf_generate_doppler_frequency_axis",
        "curf_generate_doppler_frequency_axis_requirements",
        "curf_generate_fmcw_range_axis",
        "curf_generate_fmcw_range_axis_requirements",
        "curf_generate_reference_chirp",
        "curf_generate_reference_chirp_host",
        "curf_generate_reference_chirp_requirements",
        "curf_generate_velocity_axis",
        "curf_generate_velocity_axis_requirements",
        "curf_cfar_plan",
        "curf_cfar_prepare",
        "curf_cfar_import",
        "curf_cfar_get",
        "curf_cfar_destroy",
        "curf_cfar_requirements_query",
        "curf_cfar",
        "curf_cfar_with_threshold",
        "curf_cfar_calibrated",
        "curf_cfar_cascade",
        "curf_cfar_cascade_calibrated",
        "curf_local_maxima",
        "curf_local_maxima_requirements",
        "curf_compact_detections",
        "curf_compact_detections_requirements",
        "curf_lookup_detection_coordinates",
        "curf_expand_detection_results",
        "curf_gather_detection_results",
        "curf_gather_detection_requirements",
        "curf_gather_parent_requirements",
        "curf_detection_mapping_requirements",
        "curf_expand_detection_requirements",
        "curf_dbscan",
        "curf_dbscan_ex",
        "curf_compact_detections_scan_workspace_size",
        "curf_compact_detections_scan_with_workspace",
        "curf_dbscan_workspace_size",
        "curf_dbscan_with_workspace",
        "curf_dbscan_requirements_query",
        "curf_group_reduce",
        "curf_group_requirements_query",
        "curf_decode_packed_iq",
        "curf_decode_packed_iq_requirements",
        "curf_power",
        "curf_power_requirements",
        "curf_range_fft",
        "curf_range_fft_requirements",
        "curf_suppress_clutter",
        "curf_suppress_clutter_requirements",
        "curf_velocity_notch",
        "curf_velocity_notch_requirements",
        "curf_windowed_spectrum",
        "curf_windowed_spectrum_requirements",
        "curf_correlate_ddm_codes",
        "curf_correlate_ddm_codes_requirements",
        "curf_demultiplex_ddm_bands",
        "curf_demultiplex_ddm_bands_requirements",
        "curf_fold_ddm_power",
        "curf_fold_ddm_power_requirements",
        "curf_gather_ddm_snapshots",
        "curf_gather_ddm_snapshots_prepared",
        "curf_gather_ddm_snapshots_prepared_requirements",
        "curf_gather_ddm_snapshots_requirements",
        "curf_generate_zadoff_chu_codes",
        "curf_deinterleave_tdm",
        "curf_deinterleave_tdm_requirements",
        "curf_interleave_tdm",
        "curf_interleave_tdm_requirements",
        "curf_compensate_tdm",
        "curf_compensate_tdm_requirements",
        "curf_gather_snapshots",
        "curf_gather_snapshots_requirements",
        "curf_gather_indexed_snapshots",
        "curf_gather_indexed_snapshots_requirements",
        "curf_gather_tdm_snapshots",
        "curf_gather_tdm_snapshots_requirements",
        "curf_virtual_channel_assembly_create",
        "curf_tdm_virtual_channel_assembly_create",
        "curf_tdm_virtual_channel_assembly_destroy",
        "curf_tdm_virtual_channel_assembly_as_virtual",
        "curf_virtual_channel_assembly_destroy",
        "curf_virtual_channel_assembly_geometry",
        "curf_assemble_virtual_prepared",
        "curf_assemble_virtual",
        "curf_assemble_virtual_requirements",
        "curf_virtual_array",
        "curf_assemble_virtual_prepared_requirements",
        "curf_gather_tdm_snapshots_with_geometry",
        "curf_gather_tdm_snapshots_with_geometry_requirements",
        "curf_uniform_linear",
        "curf_uniform_rectangular",
        "curf_center_array",
        "curf_select_uniform_subarray",
        "curf_classify_aperture",
        "curf_validate_array_shift",
        "curf_angles_to_direction",
        "curf_angle_convention_validate",
        "curf_direction_to_angles",
        "curf_scan_directions",
        "curf_angles_to_directions",
        "curf_directions_to_angles",
        "curf_steering_vectors",
        "curf_steering_vectors_requirements",
        "curf_beamform",
        "curf_bartlett_spectrum_from_snapshots",
        "curf_bartlett_spectrum_from_covariance",
        "curf_mvdr_from_covariance",
        "curf_mvdr_from_snapshots",
        "curf_prepared_mvdr_create",
        "curf_prepared_mvdr_destroy",
        "curf_mvdr_prepared",
        "curf_beamform_requirements",
        "curf_bartlett_spectrum_from_snapshots_requirements",
        "curf_bartlett_spectrum_from_covariance_requirements",
        "curf_mvdr_from_covariance_requirements",
        "curf_mvdr_from_snapshots_requirements",
        "curf_mvdr_prepared_requirements",
        "curf_estimate_bartlett_from_snapshots",
        "curf_estimate_bartlett_from_snapshots_requirements",
        "curf_estimate_bartlett_grid_from_snapshots",
        "curf_estimate_bartlett_grid_from_snapshots_requirements",
        "curf_estimate_bartlett_from_covariance",
        "curf_estimate_bartlett_from_covariance_requirements",
        "curf_estimate_bartlett_grid_from_covariance",
        "curf_estimate_bartlett_grid_from_covariance_requirements",
        "curf_estimate_mvdr_from_snapshots",
        "curf_estimate_mvdr_from_snapshots_requirements",
        "curf_estimate_mvdr_grid_from_snapshots",
        "curf_estimate_mvdr_grid_from_snapshots_requirements",
        "curf_estimate_mvdr_from_covariance",
        "curf_estimate_mvdr_from_covariance_requirements",
        "curf_estimate_mvdr_grid_from_covariance",
        "curf_estimate_mvdr_grid_from_covariance_requirements",
        "curf_estimate_mvdr_prepared",
        "curf_estimate_mvdr_prepared_requirements",
        "curf_estimate_mvdr_grid_prepared",
        "curf_estimate_mvdr_grid_prepared_requirements",
        "curf_covariance",
        "curf_estimate_music_from_eigendecomposition",
        "curf_estimate_music_from_covariance",
        "curf_estimate_music_from_snapshots",
        "curf_rank_one_residual_from_angles",
        "curf_select_list_angles_requirements",
        "curf_select_grid_angles_requirements",
        "curf_estimate_root_music_from_eigendecomposition_requirements",
        "curf_estimate_root_music_from_covariance_requirements",
        "curf_estimate_root_music_from_snapshots_requirements",
        "curf_estimate_esprit_from_eigendecomposition_requirements",
        "curf_estimate_esprit_from_covariance_requirements",
        "curf_estimate_esprit_from_snapshots_requirements",
        "curf_estimate_esprit_explicit_from_eigendecomposition_requirements",
        "curf_estimate_esprit_explicit_from_covariance_requirements",
        "curf_estimate_esprit_explicit_from_snapshots_requirements",
        "curf_estimate_esprit_dual_explicit_from_eigendecomposition_requirements",
        "curf_estimate_esprit_dual_explicit_from_covariance_requirements",
        "curf_estimate_esprit_dual_explicit_from_snapshots_requirements",
        "curf_estimate_music_from_eigendecomposition_requirements",
        "curf_estimate_music_from_covariance_requirements",
        "curf_estimate_music_from_snapshots_requirements",
        "curf_rank_one_residual_from_angles_requirements",
        "curf_music_spectrum_from_eigendecomposition",
        "curf_music_spectrum_from_eigendecomposition_requirements",
        "curf_music_spectrum_from_covariance",
        "curf_music_spectrum_from_covariance_requirements",
        "curf_music_spectrum_from_snapshots",
        "curf_music_spectrum_from_snapshots_requirements",
        "curf_rank_one_residual",
        "curf_rank_one_residual_requirements",
        "curf_select_list_angles",
        "curf_select_grid_angles",
        "curf_estimate_root_music_from_eigendecomposition",
        "curf_estimate_root_music_from_covariance",
        "curf_estimate_root_music_from_snapshots",
        "curf_estimate_esprit_from_eigendecomposition",
        "curf_estimate_esprit_from_covariance",
        "curf_estimate_esprit_from_snapshots",
        "curf_estimate_esprit_explicit_from_eigendecomposition",
        "curf_estimate_esprit_explicit_from_covariance",
        "curf_estimate_esprit_explicit_from_snapshots",
        "curf_estimate_esprit_dual_explicit_from_eigendecomposition",
        "curf_estimate_esprit_dual_explicit_from_covariance",
        "curf_estimate_esprit_dual_explicit_from_snapshots",
        "curf_covariance_requirements",
        "curf_covariance_eigendecompose",
        "curf_covariance_eigendecompose_requirements",
        "curf_estimate_num_sources_eft",
        "curf_estimate_num_sources_eft_uniform",
        "curf_estimate_num_sources_eft_requirements",
        "curf_spatial_smoothing",
        "curf_spatial_smoothing_requirements",
        "curf_forward_backward_average",
        "curf_forward_backward_average_requirements",
        "curf_diagonal_load_absolute",
        "curf_diagonal_load_absolute_requirements",
        "curf_diagonal_load_relative",
        "curf_diagonal_load_relative_requirements",
        "curf_ecef_enu_from_anchor",
        "curf_ecef_enu_from_ecef",
        "curf_ecef_enu_transform_validate",
        "curf_cartesian_frame_from_anchor",
        "curf_cartesian_frame_from_ecef",
        "curf_cartesian_frame_from_axes",
        "curf_cartesian_frame_validate",
        "curf_cartesian_transform_create",
        "curf_cartesian_transform_validate",
        "curf_cartesian_transform_inverse",
        "curf_cartesian_transform_compose",
        "curf_cartesian_transform_position",
        "curf_cartesian_transform_vector",
        "curf_cartesian_transform_positions",
        "curf_cartesian_transform_vectors",
        "curf_transform_position",
        "curf_transform_vector",
        "curf_transform_positions",
        "curf_transform_vectors",
        "curf_derive_wgs84_surface",
        "curf_wgs84_surface_validate",
        "curf_generate_wgs84_surface_points",
        "curf_sar_image_request_default",
        "curf_prepare_midpoint_sar_aperture",
        "curf_derive_uniform_pga_setup",
        "curf_assess_sar_setup",
        "curf_assess_affine_backprojection",
        "curf_derive_sar_image_setup",
        "curf_derive_sar_product_setup",
        "curf_sar_slant_plane_request_default",
        "curf_sar_slant_plane_resolve",
        "curf_sar_slant_plane_get",
        "curf_sar_slant_plane_destroy",
        "curf_sar_slant_plane_to_image",
        "curf_sar_slant_plane_to_height",
        "curf_sar_mask_fx",
        "curf_sar_center_spatial_carrier",
        "curf_sar_product_request_default",
        "curf_frame_epoch_validate",
        "curf_geodetic_anchor_validate",
        "curf_coordinate_frame_validate",
        "curf_image_grid_validate",
        "curf_tile_offset_compute",
        "curf_polar_auxiliary_grid_validate",
        "curf_derive_pga_auxiliary_grid",
        "curf_generate_grid_points",
        "curf_generate_polar_points",
        "curf_sample_points_requirements",
        "curf_tensor_init",
        "curf_tensor_init_compact",
        "curf_window_spec_validate",
        "curf_generate_window",
        "curf_map_pga_phase",
        "curf_pga_autofocus",
        "curf_pga_autofocus_requirements",
        "curf_apply_window",
        "curf_apply_phase",
        "curf_normalize_window",
        "curf_normalize_window_requirements",
        "curf_generate_window_host",
        "curf_derive_sar_range_sampling",
        "curf_sar_range_compress_requirements",
        "curf_backproject_requirements",
        "curf_backproject_points_requirements",
        "curf_sar_range_compress",
        "curf_backproject",
        "curf_backproject_points",
        "curf_backproject_configured",
        "curf_backproject_points_configured",
        "curf_backproject_with_midpoint_options",
        "curf_backproject_points_with_midpoint_options",
        "curf_backprojection_accumulator_create",
        "curf_backprojection_accumulator_wait_for_graph_retirement",
        "curf_backprojection_accumulator_close",
        "curf_backprojection_accumulator_defer_close",
        "curf_backprojection_accumulator_add",
        "curf_backprojection_accumulator_subtract",
        "curf_backprojection_accumulator_copy_image",
        "curf_backprojection_accumulator_reset",
        "curf_backprojection_accumulator_get_grid",
        "curf_backprojection_accumulator_create_points",
        "curf_backprojection_accumulator_create_with_midpoint_options",
        "curf_backprojection_accumulator_create_points_with_midpoint_options",
        "curf_backprojection_accumulator_get_midpoint_options",
        "curf_backprojection_accumulator_get_info",
        "curf_backprojection_accumulator_create_configured",
        "curf_backprojection_accumulator_create_points_configured",
        "curf_backprojection_accumulator_image_requirements",
        "curf_backprojection_accumulator_replace_grid",
        "curf_backprojection_accumulator_replace_points",
        "curf_backprojection_accumulator_scroll_rows",
    }
    dynamic = run(["readelf", "--dynamic", str(library)], env)
    assert re.search(r"\(SONAME\).*\[libcurf_core\.so\.1\]", dynamic)
    assert str(build) not in dynamic and str(source) not in dynamic
    assert "$ORIGIN" in dynamic and "NODELETE" in dynamic
    assert not any(name in dynamic.lower() for name in ("holoscan", "matx", "hdf5", "tinyxml"))
    dependencies = run(["ldd", str(library)], env)
    assert "not found" not in dependencies.lower()
    (sar,) = (
        Path(line.split(" => ", 1)[1].rsplit(" (", 1)[0])
        for line in dependencies.splitlines()
        if line.lstrip().startswith("libcurf_sar.so.")
    )
    assert sar.parent == sar.resolve(strict=True).parent == installed_libdir, sar
    external_dependencies = dependencies.replace(f"{installed_libdir}/", "")
    assert str(source) not in external_dependencies and str(build) not in external_dependencies

    consumers = work / "consumer-source"
    shutil.copytree(source / "tests/processing/consumers", consumers)
    consumer_build = work / "consumer-build"
    common = [
        f"-DCMAKE_PREFIX_PATH={relocated}",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DCMAKE_DISABLE_FIND_PACKAGE_holoscan=ON",
        "-DCMAKE_DISABLE_FIND_PACKAGE_MatX=ON",
        "-DCMAKE_DISABLE_FIND_PACKAGE_CCCL=ON",
        "-DCMAKE_DISABLE_FIND_PACKAGE_tinyxml2=ON",
        "-DCMAKE_DISABLE_FIND_PACKAGE_HDF5=ON",
    ]
    run([args.cmake, "-S", str(consumers), "-B", str(consumer_build), *common], env)
    run([args.cmake, "--build", str(consumer_build), "--parallel", "2"], env)
    run([args.ctest, "--test-dir", str(consumer_build), "--output-on-failure"], env)

    images = []
    for name in ("curf_sar_c", "curf_sar_cpp", "curf_sar_cuda"):
        output = run([str(consumer_build / name)], env)
        pixels = [
            tuple(float(value) for value in line.split()[2:])
            for line in output.splitlines()
            if line.startswith("pixel ")
        ]
        assert len(pixels) == 9 and all(len(pixel) == 2 for pixel in pixels), name
        images.append(pixels)
    assert images[0] == images[1] == images[2], "Installed C/C++/CUDA SAR images differ"

    tensor_source = work / "tensor-source"
    tensor_source.mkdir(parents=True)
    shutil.copyfile(source / "tests/processing/test_tensor.c", tensor_source / "test_tensor.c")
    (tensor_source / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.30.4)\n"
        "project(TensorConsumer LANGUAGES C)\n"
        "find_package(cuRF CONFIG REQUIRED COMPONENTS core)\n"
        "add_executable(tensor_consumer test_tensor.c)\n"
        "set_target_properties(tensor_consumer PROPERTIES "
        "C_STANDARD 11 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF)\n"
        "target_compile_options(tensor_consumer PRIVATE -Wall -Wextra -Werror -pedantic-errors)\n"
        "target_link_libraries(tensor_consumer PRIVATE cuRF::curf)\n"
        "enable_testing()\nadd_test(NAME tensor_exports COMMAND tensor_consumer)\n"
    )
    tensor_build = work / "tensor-build"
    run([args.cmake, "-S", str(tensor_source), "-B", str(tensor_build), *common], env)
    run([args.cmake, "--build", str(tensor_build), "--parallel", "2"], env)
    run([args.ctest, "--test-dir", str(tensor_build), "--output-on-failure"], env)

    cpp_source = work / "tensor-cpp-source"
    cpp_source.mkdir(parents=True)
    shutil.copyfile(
        source / "tests/processing/test_tensor_cpp.cpp", cpp_source / "test_tensor_cpp.cpp"
    )
    (cpp_source / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.30.4)\n"
        "project(TensorCppConsumer LANGUAGES CXX)\n"
        "find_package(cuRF CONFIG REQUIRED COMPONENTS core)\n"
        "add_executable(tensor_cpp_consumer test_tensor_cpp.cpp)\n"
        "target_compile_features(tensor_cpp_consumer PRIVATE cxx_std_20)\n"
        "set_target_properties(tensor_cpp_consumer PROPERTIES CXX_EXTENSIONS OFF)\n"
        "target_compile_options(tensor_cpp_consumer PRIVATE -Wall -Wextra -Werror "
        "-pedantic-errors)\n"
        "target_link_libraries(tensor_cpp_consumer PRIVATE cuRF::curf)\n"
        "if(CURF_EXPECT_MISMATCH)\n"
        "target_compile_definitions(tensor_cpp_consumer PRIVATE CURF_EXPECT_MISMATCH=1)\n"
        "endif()\n"
        "enable_testing()\nadd_test(NAME tensor_cpp COMMAND tensor_cpp_consumer)\n"
    )
    cpp_build = work / "tensor-cpp-build"
    run([args.cmake, "-S", str(cpp_source), "-B", str(cpp_build), *common], env)
    run([args.cmake, "--build", str(cpp_build), "--parallel", "2"], env)
    run([args.ctest, "--test-dir", str(cpp_build), "--output-on-failure"], env)

    epoch_source = work / "epoch-source"
    epoch_source.mkdir(parents=True)
    for name in ("test_epoch.c", "test_epoch_cpp.cpp"):
        shutil.copyfile(source / "tests/processing" / name, epoch_source / name)
    shutil.copyfile(build / "gregorian-calendar-fixtures.txt", epoch_source / "calendar.txt")
    (epoch_source / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.30.4)\n"
        "project(EpochConsumers LANGUAGES C CXX)\n"
        "find_package(cuRF CONFIG REQUIRED COMPONENTS core)\n"
        "add_executable(epoch_c test_epoch.c)\n"
        "set_target_properties(epoch_c PROPERTIES "
        "C_STANDARD 11 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF)\n"
        "add_executable(epoch_cpp test_epoch_cpp.cpp)\n"
        "target_compile_features(epoch_cpp PRIVATE cxx_std_20)\n"
        "set_target_properties(epoch_cpp PROPERTIES CXX_EXTENSIONS OFF)\n"
        "foreach(target IN ITEMS epoch_c epoch_cpp)\n"
        "target_compile_options(${target} PRIVATE -Wall -Wextra -Werror -pedantic-errors)\n"
        "target_link_libraries(${target} PRIVATE cuRF::curf)\n"
        "endforeach()\n"
        "enable_testing()\n"
        "if(CURF_EXPECT_MISMATCH)\n"
        "target_compile_definitions(epoch_cpp PRIVATE CURF_EXPECT_MISMATCH=1)\n"
        "else()\nadd_test(NAME epoch_c COMMAND epoch_c)\nendif()\n"
        "add_test(NAME epoch_cpp COMMAND epoch_cpp ${CMAKE_CURRENT_SOURCE_DIR}/calendar.txt)\n"
    )
    epoch_build = work / "epoch-build"
    run([args.cmake, "-S", str(epoch_source), "-B", str(epoch_build), *common], env)
    run([args.cmake, "--build", str(epoch_build), "--parallel", "2"], env)
    run([args.ctest, "--test-dir", str(epoch_build), "--output-on-failure"], env)

    anchor_source = work / "anchor-source"
    (anchor_source / "tests/processing").mkdir(parents=True)
    for name in ("test_anchor.c", "test_anchor_cpp.cpp", "anchor_cases.h"):
        shutil.copyfile(
            source / "tests/processing" / name,
            anchor_source / "tests/processing" / name,
        )
    (anchor_source / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.30.4)\n"
        "project(AnchorConsumers LANGUAGES C CXX)\n"
        "find_package(cuRF CONFIG REQUIRED COMPONENTS core)\n"
        "add_executable(anchor_c tests/processing/test_anchor.c)\n"
        "set_target_properties(anchor_c PROPERTIES "
        "C_STANDARD 11 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF)\n"
        "add_executable(anchor_cpp tests/processing/test_anchor_cpp.cpp)\n"
        "target_compile_features(anchor_cpp PRIVATE cxx_std_20)\n"
        "set_target_properties(anchor_cpp PROPERTIES CXX_EXTENSIONS OFF)\n"
        "foreach(target IN ITEMS anchor_c anchor_cpp)\n"
        "target_compile_options(${target} PRIVATE -Wall -Wextra -Werror -pedantic-errors)\n"
        "target_include_directories(${target} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})\n"
        "target_link_libraries(${target} PRIVATE cuRF::curf)\n"
        "endforeach()\n"
        "enable_testing()\n"
        "if(CURF_EXPECT_MISMATCH)\n"
        "target_compile_definitions(anchor_cpp PRIVATE CURF_EXPECT_MISMATCH=1)\n"
        "else()\nadd_test(NAME anchor_c COMMAND anchor_c)\nendif()\n"
        "add_test(NAME anchor_cpp COMMAND anchor_cpp)\n"
    )
    anchor_build = work / "anchor-build"
    run([args.cmake, "-S", str(anchor_source), "-B", str(anchor_build), *common], env)
    run([args.cmake, "--build", str(anchor_build), "--parallel", "2"], env)
    run([args.ctest, "--test-dir", str(anchor_build), "--output-on-failure"], env)

    coordinate_source = work / "coordinate-source"
    coordinate_source.mkdir(parents=True)
    for name in ("test_coordinates.c", "test_coordinates.cpp"):
        shutil.copyfile(source / "tests/processing" / name, coordinate_source / name)
    (coordinate_source / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.30.4)\n"
        "project(CoordinateConsumer LANGUAGES C CXX)\n"
        "find_package(cuRF CONFIG REQUIRED COMPONENTS core)\n"
        "add_executable(coordinates test_coordinates.c test_coordinates.cpp)\n"
        "target_compile_features(coordinates PRIVATE cxx_std_20)\n"
        "set_target_properties(coordinates PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON "
        "C_EXTENSIONS OFF CXX_EXTENSIONS OFF)\n"
        "target_link_libraries(coordinates PRIVATE cuRF::curf)\n"
        "if(CURF_EXPECT_MISMATCH)\n"
        "target_compile_definitions(coordinates PRIVATE CURF_EXPECT_MISMATCH=1)\nendif()\n"
        "enable_testing()\nadd_test(NAME coordinates COMMAND coordinates)\n"
    )
    coordinate_build = work / "coordinate-build"
    run([args.cmake, "-S", str(coordinate_source), "-B", str(coordinate_build), *common], env)
    run([args.cmake, "--build", str(coordinate_build), "--parallel", "2"], env)
    run([args.ctest, "--test-dir", str(coordinate_build), "--output-on-failure"], env)

    sar_source = work / "sar-source"
    (sar_source / "tests/processing").mkdir(parents=True)
    for name in (
        "test_sar.cpp",
        "test_sar_qualification.cpp",
        "test_backprojection_backends.cpp",
        "test_accumulator.cpp",
        "test_accumulator.c",
        "test_placement.cpp",
        "test_capture.cpp",
        "test_capture.c",
        "test_phase_mapping.cpp",
        "test_phase_mapping.c",
        "test_sar_setup.cpp",
        "test_sar_setup.c",
        "test_surface.cpp",
        "test_lattice.cpp",
        "test_lattice.c",
        "test_autofocus.cpp",
        "test_autofocus.c",
        "test_conditioning.cpp",
        "test_conditioning.c",
    ):
        shutil.copyfile(source / "tests/processing" / name, sar_source / name)
    for name in (
        "sar_test_support.hpp",
        "stream_gate.hpp",
        "stream_gate.cu",
        "window_reference.hpp",
        "backprojection_c_driver.h",
        "backprojection_c_driver.c",
    ):
        shutil.copyfile(
            source / "tests/processing" / name,
            sar_source / "tests/processing" / name,
        )
    (sar_source / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.30.4)\n"
        "project(SarConsumer LANGUAGES C CXX CUDA)\n"
        "find_package(cuRF CONFIG REQUIRED COMPONENTS core)\n"
        "add_library(test_gate OBJECT tests/processing/stream_gate.cu)\n"
        "target_compile_features(test_gate PRIVATE cuda_std_20)\n"
        "target_include_directories(test_gate PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})\n"
        "set_target_properties(test_gate PROPERTIES CUDA_RUNTIME_LIBRARY Shared)\n"
        "add_executable(sar test_sar.cpp)\n"
        "target_compile_features(sar PRIVATE cxx_std_20)\n"
        "target_include_directories(sar PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})\n"
        "set_target_properties(sar PROPERTIES CXX_EXTENSIONS OFF)\n"
        "target_compile_options(sar PRIVATE -Wall -Wextra -Werror -pedantic-errors)\n"
        "target_link_libraries(sar PRIVATE cuRF::curf CUDA::cudart)\n"
        "add_executable(qualification test_sar_qualification.cpp)\n"
        "target_compile_features(qualification PRIVATE cxx_std_20)\n"
        "target_include_directories(qualification PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})\n"
        "target_link_libraries(qualification PRIVATE cuRF::curf CUDA::cudart "
        "CUDA::cuda_driver)\n"
        "configure_file(test_backprojection_backends.cpp backends.cu COPYONLY)\n"
        "foreach(language IN ITEMS cpp cu)\n"
        "if(language STREQUAL cpp)\n"
        "set(backend_source test_backprojection_backends.cpp)\n"
        "else()\nset(backend_source ${CMAKE_CURRENT_BINARY_DIR}/backends.cu)\nendif()\n"
        "add_executable(backends_${language} ${backend_source} "
        "tests/processing/backprojection_c_driver.c)\n"
        "target_compile_features(backends_${language} PRIVATE cxx_std_20 cuda_std_20)\n"
        "set_target_properties(backends_${language} PROPERTIES C_STANDARD 11 "
        "C_STANDARD_REQUIRED ON C_EXTENSIONS OFF CXX_EXTENSIONS OFF CUDA_RUNTIME_LIBRARY Shared)\n"
        "target_include_directories(backends_${language} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})\n"
        "target_link_libraries(backends_${language} PRIVATE cuRF::curf CUDA::cudart)\n"
        "endforeach()\n"
        "add_executable(placement test_placement.cpp)\n"
        "target_compile_features(placement PRIVATE cxx_std_20)\n"
        "target_link_libraries(placement PRIVATE cuRF::curf)\n"
        "enable_testing()\nadd_test(NAME placement COMMAND placement)\n"
        "foreach(family IN ITEMS accumulator conditioning autofocus lattice phase_mapping "
        "capture sar_setup)\n"
        "add_executable(${family}_c test_${family}.c)\n"
        "set_target_properties(${family}_c PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON "
        "C_EXTENSIONS OFF)\n"
        "target_compile_options(${family}_c PRIVATE -Wall -Wextra -Werror -pedantic-errors)\n"
        "target_link_libraries(${family}_c PRIVATE cuRF::curf CUDA::cudart m)\n"
        "add_test(NAME ${family}_c COMMAND ${family}_c)\n"
        "if(family STREQUAL capture)\n"
        "add_test(NAME capture_c_tx_rx COMMAND capture_c explicit_tx_rx)\nendif()\n"
        "configure_file(test_${family}.cpp ${family}.cu COPYONLY)\n"
        "foreach(language IN ITEMS cpp cu)\n"
        "if(language STREQUAL cpp)\nset(family_source test_${family}.cpp)\n"
        "else()\nset(family_source ${CMAKE_CURRENT_BINARY_DIR}/${family}.cu)\nendif()\n"
        "add_executable(${family}_${language} ${family_source})\n"
        "if(family STREQUAL accumulator OR family STREQUAL capture)\n"
        "target_sources(${family}_${language} PRIVATE $<TARGET_OBJECTS:test_gate>)\nendif()\n"
        "target_compile_features(${family}_${language} PRIVATE cxx_std_20 cuda_std_20)\n"
        "target_include_directories(${family}_${language} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})\n"
        "target_link_libraries(${family}_${language} PRIVATE cuRF::curf CUDA::cudart "
        "CUDA::cuda_driver)\n"
        "if(language STREQUAL cpp)\n"
        "add_test(NAME ${family}_${language} COMMAND ${family}_${language})\n"
        "set_tests_properties(${family}_${language} PROPERTIES TIMEOUT 180)\n"
        "elseif(family STREQUAL capture)\nadd_test(NAME capture_cu COMMAND capture_cu)\n"
        "set_tests_properties(capture_cu PROPERTIES TIMEOUT 180)\nendif()\n"
        "endforeach()\nendforeach()\n"
        "configure_file(test_surface.cpp surface.cu COPYONLY)\n"
        "foreach(language IN ITEMS cpp cu)\n"
        "if(language STREQUAL cpp)\nset(surface_source test_surface.cpp)\n"
        "else()\nset(surface_source ${CMAKE_CURRENT_BINARY_DIR}/surface.cu)\nendif()\n"
        "add_executable(surface_${language} ${surface_source})\n"
        "target_compile_features(surface_${language} PRIVATE cxx_std_20 cuda_std_20)\n"
        "target_include_directories(surface_${language} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})\n"
        "target_link_libraries(surface_${language} PRIVATE cuRF::curf CUDA::cudart)\n"
        "if(language STREQUAL cpp)\nadd_test(NAME surface_cpp COMMAND surface_cpp)\nendif()\n"
        "endforeach()\n"
        "add_test(NAME sar_numerics COMMAND sar)\n"
        "add_test(NAME sar_qualification COMMAND qualification)\n"
        "add_test(NAME backends_cpp COMMAND backends_cpp)\n"
    )
    sar_build = work / "sar-build"
    run([args.cmake, "-S", str(sar_source), "-B", str(sar_build), *common], env)
    run([args.cmake, "--build", str(sar_build), "--parallel", "2"], env)
    run([args.ctest, "--test-dir", str(sar_build), "--output-on-failure"], env)

    headers = work / "header-source"
    shutil.copytree(source / "tests/processing/headers", headers)
    header_build = work / "header-build"
    run(
        [
            args.cmake,
            "-S",
            str(headers),
            "-B",
            str(header_build),
            f"-DCURF_INCLUDE_ROOT={relocated / 'include'}",
        ],
        env,
    )
    run([args.cmake, "--build", str(header_build), "--parallel", "2"], env)

    # Distinguish an unknown component from a native component missing its dependencies.
    rejected_components = {
        "processing": "Required cuRF component unavailable: processing.",
        "common": "CMAKE_DISABLE_FIND_PACKAGE_CCCL",
    }
    for component in ("sicd", "cphd"):
        if component not in build_info["capabilities"]:
            rejected_components[f"core {component}"] = (
                f"Required cuRF component unavailable: {component}."
            )
            assert not list(installed_libdir.glob(f"libcurf_{component}.so*"))
    for components, expected in rejected_components.items():
        missing = work / f"missing-{components.replace(' ', '-')}"
        missing.mkdir()
        (missing / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.30.4)\n"
            "project(MissingComponent LANGUAGES CXX)\n"
            f"find_package(cuRF CONFIG REQUIRED COMPONENTS {components})\n"
        )
        failure = run(
            [args.cmake, "-S", str(missing), "-B", str(missing / "build"), *common],
            env,
            expect_failure=True,
        )
        assert expected in " ".join(failure.split())

    mismatched = work / "mismatched-prefix"
    shutil.copytree(relocated, mismatched, symlinks=True)
    contract = mismatched / "include/curf/contract.h"
    contract.write_text(contract.read_text().replace(digest, "0" * 64))
    mismatch_source = work / "mismatch-source"
    shutil.copytree(source / "tests/processing/installed_mismatch", mismatch_source)
    mismatch_build = work / "mismatch-build"
    run(
        [
            args.cmake,
            "-S",
            str(mismatch_source),
            "-B",
            str(mismatch_build),
            f"-DCMAKE_PREFIX_PATH={mismatched}",
        ],
        env,
    )
    run([args.cmake, "--build", str(mismatch_build), "--parallel", "2"], env)
    run([args.ctest, "--test-dir", str(mismatch_build), "--output-on-failure"], env)
    mismatch_cpp_build = work / "mismatch-cpp-build"
    run(
        [
            args.cmake,
            "-S",
            str(cpp_source),
            "-B",
            str(mismatch_cpp_build),
            f"-DCMAKE_PREFIX_PATH={mismatched}",
            "-DCURF_EXPECT_MISMATCH=ON",
        ],
        env,
    )
    run([args.cmake, "--build", str(mismatch_cpp_build), "--parallel", "2"], env)
    run([args.ctest, "--test-dir", str(mismatch_cpp_build), "--output-on-failure"], env)
    mismatch_epoch_build = work / "mismatch-epoch-build"
    run(
        [
            args.cmake,
            "-S",
            str(epoch_source),
            "-B",
            str(mismatch_epoch_build),
            f"-DCMAKE_PREFIX_PATH={mismatched}",
            "-DCURF_EXPECT_MISMATCH=ON",
        ],
        env,
    )
    run([args.cmake, "--build", str(mismatch_epoch_build), "--parallel", "2"], env)
    run([args.ctest, "--test-dir", str(mismatch_epoch_build), "--output-on-failure"], env)
    mismatch_anchor_build = work / "mismatch-anchor-build"
    run(
        [
            args.cmake,
            "-S",
            str(anchor_source),
            "-B",
            str(mismatch_anchor_build),
            f"-DCMAKE_PREFIX_PATH={mismatched}",
            "-DCURF_EXPECT_MISMATCH=ON",
        ],
        env,
    )
    run([args.cmake, "--build", str(mismatch_anchor_build), "--parallel", "2"], env)
    run([args.ctest, "--test-dir", str(mismatch_anchor_build), "--output-on-failure"], env)
    mismatch_coordinate_build = work / "mismatch-coordinate-build"
    run(
        [
            args.cmake,
            "-S",
            str(coordinate_source),
            "-B",
            str(mismatch_coordinate_build),
            f"-DCMAKE_PREFIX_PATH={mismatched}",
            "-DCURF_EXPECT_MISMATCH=ON",
        ],
        env,
    )
    run([args.cmake, "--build", str(mismatch_coordinate_build), "--parallel", "2"], env)
    run([args.ctest, "--test-dir", str(mismatch_coordinate_build), "--output-on-failure"], env)
    print(
        "Installed SDK: relocation, C/C++/CUDA, headers, exports, capabilities and mismatch "
        "checks passed."
    )


if __name__ == "__main__":
    main()
