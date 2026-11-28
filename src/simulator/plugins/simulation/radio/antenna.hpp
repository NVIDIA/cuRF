// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Declares the built-in antenna model (isotropic, analytic, polarized, table).
 *
 * Only the antenna's own sources include this header: stages and other models
 * reach antennas through IAntennaPattern::field().
 */
#pragma once

#include <vector>

#include "common/model_support.hpp"
#include "radio/antenna_field.hpp"

namespace curf::scene::detail {
  // Antenna pattern model. `gain` is a power ratio; profile.peak is voltage.
  // The pattern frame is rotated into the body frame by pattern_to_body.
  class Antenna final : public IAntennaPattern, public IAntennaTable, public CollectionIndependent {
   public:
    explicit Antenna(const Params&,
                     bool analytic = false,
                     bool polarized = false,
                     bool table = false);
    ModelInfo info() const noexcept override;
    std::uint32_t capabilities() const noexcept override;
    Status prepare(const RunContext&) noexcept override;
    WorkspaceRequirements workspace_requirements(std::int32_t) const noexcept override;

    // Evaluate body-frame H/V fields (sqrt(power gain)) for f64[T,C,3]
    // body-frame directions into c64[T,C,2]; one kernel per call. These
    // patterns depend on neither the frequency nor the beam.
    Status field(const TensorView& directions,
                 const TensorView& frequency,
                 const TensorView& beam,
                 TensorView out,
                 const ExecCtx&) const noexcept override;

    // IAntennaTable: the grid of a table configured with node counts only.
    Status load_table(const AntennaTableGrid& grid) noexcept override;

   private:
    double gain_ = 1;
    double reference_frequency_hz_ = 0;
    AntennaProfile profile_{};
    // Host copy of a table's axes and H/V grids in the device layout of
    // AntennaProfile::table_axes and table_field; empty without a table.
    std::vector<double> table_axes_;
    std::vector<c64> table_field_;
    const bool table_type_ = false;
    // A table configured with azimuth_count and elevation_count takes its grid
    // through load_table; table_loaded_ says whether a grid is present.
    bool table_counts_ = false;
    bool table_loaded_ = false;
    bool prepared_ = false;
  };
}  // namespace curf::scene::detail
