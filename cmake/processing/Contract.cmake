# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

function(curf_generate_contract)
    set(CURF_CONTRACT_DIGEST "0000000000000000000000000000000000000000000000000000000000000000")
    file(READ "${CMAKE_CURRENT_SOURCE_DIR}/cmake/processing/contract.h.in" _template)
    string(CONFIGURE "${_template}" _zero_contract @ONLY)
    set(_headers curf/abi.h curf/constants.h curf/contract.h
        curf/coordinates/transform.h curf/coordinates/transform_device.h curf/coordinates/anchor.h curf/coordinates/epoch.h curf/coordinates/frame.h curf/coordinates/surface.h curf/coordinates/grid.h curf/coordinates/placement.h curf/coordinates/polar.h curf/coordinates/lattice.h
        curf/curf.h curf/error.h curf/export.h
        curf/signal/phase_mapping.h curf/signal/autofocus.h curf/signal/conditioning.h curf/signal/notch.h curf/signal/tdm.h curf/signal/ddm.h curf/signal/snapshot.h curf/signal/virtual_array.h curf/coordinates/virtual_array.h curf/signal/accumulator.h curf/signal/sar_setup.h curf/signal/sar_slant_plane.h curf/signal/sar.h curf/signal/window.h curf/signal/fft.h curf/signal/spectral.h curf/signal/pulse_compression.h curf/signal/reference_chirp.h curf/coordinates/fmcw_axes.h curf/coordinates/pulsed_axes.h
        curf/coordinates/angles_device.h curf/coordinates/array_geometry.h curf/signal/steering.h curf/signal/covariance.h curf/signal/eigensystem.h curf/signal/beamforming.h curf/signal/angle_selection.h curf/signal/subspace.h
        curf/signal/cfar.h curf/signal/sparse.h curf/signal/grouping.h curf/io/packed_iq.h
        curf/features.h curf/precision.h curf/requirements.h curf/tensor.h
        curf/version.h dlpack/dlpack.h)
    if(CURF_BUILD_CPHD)
        list(APPEND _headers curf/io/cphd.h curf/io/cphd_metadata.h curf/io/cphd_device.h curf/io/cphd_writer.h)
    endif()
    if(CURF_BUILD_SICD)
        list(APPEND _headers curf/io/sicd.h curf/io/sicd_metadata.h
            curf/io/sicd_device.h curf/io/sicd_writer.h curf/io/sicd_slant_plane.h)
    endif()
    list(SORT _headers)
    set(_manifest "curf-c-contract-v1\nsemantic_revision=${CURF_SEMANTIC_REVISION}\n")
    foreach(_header IN LISTS _headers)
        set(_path "${CMAKE_CURRENT_SOURCE_DIR}/include/${_header}")
        if(NOT EXISTS "${_path}")
            set(_path "${CMAKE_CURRENT_BINARY_DIR}/include/${_header}")
        endif()
        if(_header STREQUAL "dlpack/dlpack.h")
            set(_path "${CMAKE_CURRENT_SOURCE_DIR}/third_party/dlpack/include/${_header}")
        endif()
        if(_header STREQUAL "curf/contract.h")
            set(_contents "${_zero_contract}")
        else()
            set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_path}")
            file(READ "${_path}" _contents)
        endif()
        string(REPLACE "\r\n" "\n" _contents "${_contents}")
        string(SHA256 _digest "${_contents}")
        string(APPEND _manifest "${_header}:${_digest}\n")
    endforeach()
    string(SHA256 CURF_CONTRACT_DIGEST "${_manifest}")
    configure_file(cmake/processing/contract.h.in include/curf/contract.h @ONLY)
    file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/contract-manifest.txt" CONTENT
        "digest=${CURF_CONTRACT_DIGEST}\n${_manifest}")
    set(CURF_CONTRACT_DIGEST "${CURF_CONTRACT_DIGEST}" PARENT_SCOPE)
endfunction()
