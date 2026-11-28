// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief Allocation-free WGS84 ECEF/ENU transform values and host operations.
 */
#ifndef CURF_INCLUDE_CURF_COORDINATES_TRANSFORM_H_
#define CURF_INCLUDE_CURF_COORDINATES_TRANSFORM_H_
#include <stdint.h>

#include "curf/coordinates/frame.h"
#include "curf/error.h"
#include "curf/export.h"

/** @brief An anchored ENU relationship, not a datum or epoch transformation.
 * @details Construct using the functions below. The frame must be WGS84 ENU with an anchor;
 * optional epoch metadata is retained without interpretation. Rotation rows are east/north/up.
 * Origins are within +/-100 km ellipsoidal height; transformed points have no local-radius limit.
 * No resources are owned. Public records must be validated after external modification.
 */
typedef struct curf_ecef_enu_transform {
  curf_coordinate_frame frame;  ///< Anchored ENU frame, including optional epoch metadata.
  double origin_m[3];           ///< ECEF origin in metres.
  double rotation[9];           ///< Row-major orthonormal ENU-from-ECEF rotation.
} curf_ecef_enu_transform;

typedef uint32_t curf_transform_direction;
#define CURF_TRANSFORM_ECEF_TO_ENU UINT32_C(1)
#define CURF_TRANSFORM_ENU_TO_ECEF UINT32_C(2)

/** @brief A complete rigid frame, unlike the descriptive CoordinateFrame metadata.
 * @details rotation rows are local unit axes expressed in ECEF; origin_m is ECEF metres.
 * ECEF uses zero origin and identity rotation. ENU/NED carry a validated geodetic anchor.
 * Scene-local origins are unrestricted finite ECEF points; no anchor is inferred.
 * Bases must be right-handed and orthonormal within 1e-12; no repair is performed.
 * Epochs label supplied coordinates only. Callers ensure compatible datums and instants.
 */
typedef struct curf_cartesian_frame {
  curf_coordinate_frame frame;  ///< Family and active optional metadata.
  double origin_m[3];           ///< ECEF location of this frame's origin, metres.
  double rotation[9];           ///< Row-major frame-from-ECEF basis.
} curf_cartesian_frame;

/** @brief Allocation-free source/destination relationship with conditioned cached controls.
 * @details Construct with the factories; external modifications require validation.
 * Positions evaluate rotation*(input-input_origin_m)+output_origin_m in double.
 * Vectors use only rotation. This record owns no CUDA or payload resources.
 */
typedef struct curf_cartesian_transform {
  curf_cartesian_frame source;       ///< Fully defined source frame.
  curf_cartesian_frame destination;  ///< Fully defined destination frame.
  double rotation[9];                ///< Destination-from-source rotation.
  double input_origin_m[3];          ///< Input pivot, in source metres.
  double output_origin_m[3];         ///< Corresponding destination pivot, metres.
} curf_cartesian_transform;

#ifdef __cplusplus
extern "C" {
#endif
/** @brief Construct standard ECEF, ENU or NED; synchronous host-only, no allocation.
 * @details ECEF requires a null anchor. ENU/NED require an anchor in the existing +/-100 km
 * height domain. Unknown families fail. Optional epoch is copied without conversion.
 * @param[out] output Disjoint caller record, unchanged on failure.
 * @param[in] family ECEF, ENU or NED selector.
 * @param[in] anchor Required for ENU/NED; null for ECEF.
 * @param[in] epoch Optional structural epoch label.
 * @param[out] error Optional disjoint diagnostic.
 */
CURF_API curf_status curf_cartesian_frame_from_anchor(curf_cartesian_frame* output,
                                                      curf_coordinate_frame_type family,
                                                      const curf_geodetic_anchor* anchor,
                                                      const curf_frame_epoch* epoch,
                                                      curf_error* error);
/** @brief Construct ENU/NED at an ECEF origin; axial origins use longitude zero.
 * @param[out] output Disjoint caller record, unchanged on failure.
 * @param[in] family ENU or NED selector.
 * @param[in] origin_m Finite ECEF triple in the existing near-surface domain.
 * @param[in] epoch Optional structural epoch label.
 * @param[out] error Optional disjoint diagnostic.
 */
CURF_API curf_status curf_cartesian_frame_from_ecef(curf_cartesian_frame* output,
                                                    curf_coordinate_frame_type family,
                                                    const double origin_m[3],
                                                    const curf_frame_epoch* epoch,
                                                    curf_error* error);
/** @brief Construct a scene-local frame from ECEF origin and explicit orthonormal axes.
 * @param[out] output Disjoint caller record, unchanged on failure.
 * @param[in] origin_m Finite ECEF origin triple in metres; no geodetic height restriction.
 * @param[in] axes Nine finite row-major frame-from-ECEF unit-axis components.
 * @param[in] epoch Optional structural epoch label.
 * @param[out] error Optional disjoint diagnostic.
 */
CURF_API curf_status curf_cartesian_frame_from_axes(curf_cartesian_frame* output,
                                                    const double origin_m[3],
                                                    const double axes[9],
                                                    const curf_frame_epoch* epoch,
                                                    curf_error* error);
/** @brief Validate active metadata, basis handedness and standard-frame consistency. */
CURF_API curf_status curf_cartesian_frame_validate(const curf_cartesian_frame* frame,
                                                   curf_error* error);
/** @brief Construct source-to-destination controls; caller ensures common datum and instant.
 * @param[out] output Disjoint caller record, unchanged on failure.
 * @param[in] source Complete source frame.
 * @param[in] destination Complete destination frame.
 * @param[out] error Optional disjoint diagnostic.
 */
CURF_API curf_status curf_cartesian_transform_create(curf_cartesian_transform* output,
                                                     const curf_cartesian_frame* source,
                                                     const curf_cartesian_frame* destination,
                                                     curf_error* error);
/** @brief Validate both frame definitions and exact agreement with recomputed cached controls. */
CURF_API curf_status curf_cartesian_transform_validate(const curf_cartesian_transform* transform,
                                                       curf_error* error);
/** @brief Reverse a relationship; disjoint output is unchanged on failure. */
CURF_API curf_status curf_cartesian_transform_inverse(curf_cartesian_transform* output,
                                                      const curf_cartesian_transform* transform,
                                                      curf_error* error);
/** @brief Compose first then second, requiring identical intermediate numerical definitions.
 * @details Intermediate family, ellipsoid, origin and axes must match exactly. Epoch labels
 * are not physical-equivalence evidence and are not compared. Disjoint output is unchanged
 * on failure. Controls are recomputed from the outer frames to avoid chained roundoff.
 */
CURF_API curf_status curf_cartesian_transform_compose(curf_cartesian_transform* output,
                                                      const curf_cartesian_transform* first,
                                                      const curf_cartesian_transform* second,
                                                      curf_error* error);
/** @brief Transform a host position in double; no allocation, CUDA or synchronization.
 * @details Input/output may alias. Output is disjoint from transform/error, preserved on
 * validation or numerical failure. C callers check the contract before record access.
 */
CURF_API curf_status curf_cartesian_transform_position(const curf_cartesian_transform* transform,
                                                       const double input[3],
                                                       double output[3],
                                                       curf_error* error);
/** @brief Rotate a host vector, without translation; other rules match positions. */
CURF_API curf_status curf_cartesian_transform_vector(const curf_cartesian_transform* transform,
                                                     const double input[3],
                                                     double output[3],
                                                     curf_error* error);

/** @brief Construct from a geodetic anchor; synchronous host-only, no CUDA or allocation.
 * @param[out] output Disjoint caller record, unchanged on failure.
 * @param[in] anchor WGS84 latitude/longitude degrees and ellipsoidal height metres.
 * At poles, longitude fixes east/north orientation. Angles are not normalized.
 * @param[in] epoch Optional structural epoch, copied without time/datum conversion.
 * @param[out] error Optional disjoint diagnostic, cleared on success.
 */
CURF_API curf_status curf_ecef_enu_from_anchor(curf_ecef_enu_transform* output,
                                               const curf_geodetic_anchor* anchor,
                                               const curf_frame_epoch* epoch,
                                               curf_error* error);
/** @brief Construct from an ECEF origin; exact axial origins use longitude zero.
 * @param[out] output Disjoint caller record, unchanged on failure.
 * @param[in] origin_m Finite ECEF triple in the supported near-surface height domain.
 * @param[in] epoch Optional structural epoch, copied without conversion.
 * @param[out] error Optional disjoint diagnostic.
 */
CURF_API curf_status curf_ecef_enu_from_ecef(curf_ecef_enu_transform* output,
                                             const double origin_m[3],
                                             const curf_frame_epoch* epoch,
                                             curf_error* error);
/** @brief Validate frame, origin and rotation consistency; no CUDA or allocation. */
CURF_API curf_status curf_ecef_enu_transform_validate(const curf_ecef_enu_transform* transform,
                                                      curf_error* error);
/** @brief Transform one finite host position; subtract origin before rotation, inverse adds it.
 * @details All arithmetic and storage are double. Host validation failure preserves output.
 * No payload transfer, CUDA call, datum change or epoch conversion. Input/output may alias;
 * output must be disjoint from transform and diagnostic. C callers check the contract first.
 * @param[in] transform Validated anchored transform.
 * @param[in] input Three Cartesian position components in metres.
 * @param[out] output Three transformed components, unchanged on failure.
 * @param[in] direction ECEF_TO_ENU or ENU_TO_ECEF.
 * @param[out] error Optional disjoint diagnostic.
 */
CURF_API curf_status curf_transform_position(const curf_ecef_enu_transform* transform,
                                             const double input[3],
                                             double output[3],
                                             curf_transform_direction direction,
                                             curf_error* error);
/** @brief Transform one finite host vector/displacement, rotating without translating.
 * @details Arguments, aliasing and failure behavior match curf_transform_position.
 * @param[in] transform Validated anchored transform.
 * @param[in] input Three vector components, in unchanged units.
 * @param[out] output Three rotated components, unchanged on failure.
 * @param[in] direction ECEF_TO_ENU or ENU_TO_ECEF.
 * @param[out] error Optional disjoint diagnostic.
 */
CURF_API curf_status curf_transform_vector(const curf_ecef_enu_transform* transform,
                                           const double input[3],
                                           double output[3],
                                           curf_transform_direction direction,
                                           curf_error* error);
#ifdef __cplusplus
}
#endif
#endif  // CURF_INCLUDE_CURF_COORDINATES_TRANSFORM_H_
