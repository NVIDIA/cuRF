// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief C umbrella for the implemented cuRF processing and metadata surface.
 */

#ifndef CURF_INCLUDE_CURF_CURF_H_
#define CURF_INCLUDE_CURF_CURF_H_

#include "curf/abi.h"
#include "curf/constants.h"
#include "curf/coordinates/anchor.h"
#include "curf/coordinates/angles_device.h"
#include "curf/coordinates/array_geometry.h"
#include "curf/coordinates/epoch.h"
#include "curf/coordinates/fmcw_axes.h"
#include "curf/coordinates/frame.h"
#include "curf/coordinates/grid.h"
#include "curf/coordinates/lattice.h"
#include "curf/coordinates/placement.h"
#include "curf/coordinates/polar.h"
#include "curf/coordinates/pulsed_axes.h"
#include "curf/coordinates/virtual_array.h"
#include "curf/error.h"
#include "curf/features.h"
#include "curf/io/packed_iq.h"
#include "curf/precision.h"
#include "curf/requirements.h"
#include "curf/signal/accumulator.h"
#include "curf/signal/angle_selection.h"
#include "curf/signal/autofocus.h"
#include "curf/signal/beamforming.h"
#include "curf/signal/cfar.h"
#include "curf/signal/conditioning.h"
#include "curf/signal/covariance.h"
#include "curf/signal/ddm.h"
#include "curf/signal/eigensystem.h"
#include "curf/signal/grouping.h"
#include "curf/signal/notch.h"
#include "curf/signal/phase_mapping.h"
#include "curf/signal/pulse_compression.h"
#include "curf/signal/reference_chirp.h"
#include "curf/signal/sar.h"
#include "curf/signal/sar_slant_plane.h"
#include "curf/signal/snapshot.h"
#include "curf/signal/sparse.h"
#include "curf/signal/spectral.h"
#include "curf/signal/steering.h"
#include "curf/signal/subspace.h"
#include "curf/signal/tdm.h"
#include "curf/signal/virtual_array.h"
#include "curf/signal/window.h"
#include "curf/tensor.h"
#include "curf/version.h"

#endif  // CURF_INCLUDE_CURF_CURF_H_
