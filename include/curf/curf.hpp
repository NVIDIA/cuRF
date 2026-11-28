// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief C++ umbrella for checked header-only cuRF conveniences.
 */

#ifndef CURF_INCLUDE_CURF_CURF_HPP_
#define CURF_INCLUDE_CURF_CURF_HPP_

#include "curf/abi.hpp"
#include "curf/constants.hpp"
#include "curf/coordinates/anchor.hpp"
#include "curf/coordinates/angles_device.hpp"
#include "curf/coordinates/array_geometry.hpp"
#include "curf/coordinates/fmcw_axes.hpp"
#include "curf/coordinates/frame.hpp"
#include "curf/coordinates/frame_epoch.hpp"
#include "curf/coordinates/image_grid.hpp"
#include "curf/coordinates/lattice.hpp"
#include "curf/coordinates/placement.hpp"
#include "curf/coordinates/polar.hpp"
#include "curf/coordinates/pulsed_axes.hpp"
#include "curf/coordinates/virtual_array.hpp"
#include "curf/curf.h"
#include "curf/error.hpp"
#include "curf/io/packed_iq.hpp"
#include "curf/requirements.hpp"
#include "curf/signal/accumulator.hpp"
#include "curf/signal/angle_selection.hpp"
#include "curf/signal/autofocus.hpp"
#include "curf/signal/beamforming.hpp"
#include "curf/signal/cfar.hpp"
#include "curf/signal/conditioning.hpp"
#include "curf/signal/covariance.hpp"
#include "curf/signal/ddm.hpp"
#include "curf/signal/eigensystem.hpp"
#include "curf/signal/grouping.hpp"
#include "curf/signal/notch.hpp"
#include "curf/signal/phase_mapping.hpp"
#include "curf/signal/pulse_compression.hpp"
#include "curf/signal/reference_chirp.hpp"
#include "curf/signal/sar_processing.hpp"
#include "curf/signal/sar_slant_plane.hpp"
#include "curf/signal/snapshot.hpp"
#include "curf/signal/sparse.hpp"
#include "curf/signal/spectral.hpp"
#include "curf/signal/steering.hpp"
#include "curf/signal/subspace.hpp"
#include "curf/signal/tdm.hpp"
#include "curf/signal/virtual_array.hpp"
#include "curf/signal/window.hpp"
#include "curf/tensor.hpp"

#endif  // CURF_INCLUDE_CURF_CURF_HPP_
