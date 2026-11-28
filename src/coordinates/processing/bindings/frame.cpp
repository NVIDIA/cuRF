// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "curf/coordinates/frame.h"

#include "common/processing/diagnostics.hpp"

/// @brief Validate frame selectors and only the optional metadata marked present.
extern "C" curf_status curf_coordinate_frame_validate(const curf_coordinate_frame* frame,
                                                      curf_error* error) {
  constexpr auto operation = "curf_coordinate_frame_validate";
  const char* reason = nullptr;
  if (frame == nullptr)
    reason = "Coordinate frame is null";
  else if (frame->frame_type < CURF_COORDINATE_FRAME_ECEF ||
           frame->frame_type > CURF_COORDINATE_FRAME_SCENE_LOCAL)
    reason = "Unknown coordinate frame type";
  else if (frame->ellipsoid != CURF_ELLIPSOID_WGS84)
    reason = "Unknown reference ellipsoid";
  else if (frame->flags & ~(CURF_COORDINATE_FRAME_HAS_ANCHOR | CURF_COORDINATE_FRAME_HAS_EPOCH))
    reason = "Unknown frame flags";
  if (reason) {
    curf::detail::write_error(error, CURF_ERROR_DOMAIN_NONE, 0, operation, reason);
    return CURF_ERROR_INVALID_ARGUMENT;
  }
  curf_status status = CURF_SUCCESS;
  if (frame->flags & CURF_COORDINATE_FRAME_HAS_ANCHOR)
    status = curf_geodetic_anchor_validate(&frame->anchor, error);
  if (status == CURF_SUCCESS && (frame->flags & CURF_COORDINATE_FRAME_HAS_EPOCH))
    status = curf_frame_epoch_validate(&frame->epoch, error);
  if (status != CURF_SUCCESS) {
    if (error) curf::detail::copy_error_text(error->operation, operation);
    return status;
  }
  curf::detail::clear_error(error);
  return CURF_SUCCESS;
}
