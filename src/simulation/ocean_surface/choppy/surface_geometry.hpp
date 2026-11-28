// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Orientation of the choppy surface r(a) = (a + c D(a), z(a)) at one label a, from
 * the gradients of the height z and of D there (c is the choppiness).
 */
#pragma once

#include <math.h>

#include "sampling/host_device.hpp"

namespace curf::ocean_surface {

  // Gradients at a label; D before the choppiness factor.
  struct LabelGradients {
    double height_x;         // d z / da1 (d eta / da1 for a linear surface)
    double height_y;         // d z / da2
    double displacement_xx;  // d Dx / da1
    double displacement_yy;  // d Dy / da2
    double displacement_xy;  // d Dx / da2 = d Dy / da1
  };

  struct SurfaceOrientation {
    double normal[3];  // unit, n_z >= 0
    double slope[2];   // dz/dx of the Eulerian surface, -n_x / n_z
    double jacobian;   // det(I + c dD/da); <= 0 where the surface folds
  };

  // n = dr/da1 x dr/da2 with dr/da1 = (1 + c Dxx, c Dxy, z_x) and
  // dr/da2 = (c Dxy, 1 + c Dyy, z_y), so n_z = J; it is flipped upward where J < 0.
  // The slope is grad(z) (I + c dD/da)^-1, which equals -n_x / n_z; it is infinite
  // where J = 0. With c = 0 the slope is grad(z) exactly and J = 1.
  CURF_OCEAN_HD inline SurfaceOrientation surface_orientation(double choppiness,
                                                              const LabelGradients& gradients) {
    const double stretch_x = 1.0 + choppiness * gradients.displacement_xx;
    const double stretch_y = 1.0 + choppiness * gradients.displacement_yy;
    const double shear = choppiness * gradients.displacement_xy;
    const double jacobian = stretch_x * stretch_y - shear * shear;
    const double normal_x = shear * gradients.height_y - stretch_y * gradients.height_x;
    const double normal_y = shear * gradients.height_x - stretch_x * gradients.height_y;

    SurfaceOrientation orientation{};
    const double length = ::sqrt(normal_x * normal_x + normal_y * normal_y + jacobian * jacobian);
    const double upward_scale = (jacobian < 0.0 ? -1.0 : 1.0) / length;
    orientation.normal[0] = normal_x * upward_scale;
    orientation.normal[1] = normal_y * upward_scale;
    orientation.normal[2] = jacobian * upward_scale;
    orientation.slope[0] = -normal_x / jacobian;
    orientation.slope[1] = -normal_y / jacobian;
    orientation.jacobian = jacobian;
    return orientation;
  }

}  // namespace curf::ocean_surface
