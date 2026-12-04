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

#include <string>
#include <vector>

#include "common/model_support.hpp"
#include "radio/antenna_field.hpp"

namespace curf::scene::detail {
  // Antenna pattern model. `gain` is a power ratio; profile.peak is voltage.
  // The pattern frame is rotated into the body frame by pattern_to_body, the
  // one parameter a re-arm can replace in place (IParamUpdate).
  class Antenna final : public IAntennaPattern,
                        public IAntennaTable,
                        public IParamUpdate,
                        public CollectionIndependent,
                        public IParamUpdateModel {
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

    // IParamUpdate: parameters that the type accepts and that differ from the
    // current ones only in pattern_to_body; any other difference is refused
    // with not_supported. A table keeps its grid: the check compares the
    // table's source (its node counts, its table_path string or its inline
    // grid, value by value) without building a grid or reading the file, so
    // neither call allocates in proportion to the table.
    Status check_params(const Params& params) const noexcept override;
    Status replace_params(const Params& params) noexcept override;
    std::uint64_t params_revision() const noexcept override { return revision_; }

   private:
    // Whether `other` equals this antenna apart from its mounting (no table).
    bool same_but_mounting(const Antenna& other) const noexcept;
    // Whether the table parameters `params` equal this table antenna's apart from the
    // mounting, which goes to `mounted`; throws ParamError for what construction refuses.
    bool same_table_but_mounting(const Params& params, AntennaProfile& mounted) const;
    // Whether the inline grid of `params` equals the stored axes and fields.
    bool same_inline_grid(const Params& params) const;
    // This antenna's profile with the mounting of `params`, when check_params accepts them.
    Status mounted_profile(const Params& params, AntennaProfile& out) const noexcept;

    double gain_ = 1;
    double reference_frequency_hz_ = 0;
    AntennaProfile profile_{};
    // Host copy of a table's axes and H/V grids in the device layout of
    // AntennaProfile::table_axes and table_field; empty without a table.
    std::vector<double> table_axes_;
    std::vector<c64> table_field_;
    const bool table_type_ = false;
    // The factory's type flags, with which a re-arm's candidate is constructed.
    const bool analytic_type_ = false, polarized_type_ = false;
    // A table configured with azimuth_count and elevation_count takes its grid
    // through load_table; table_loaded_ says whether a grid is present.
    bool table_counts_ = false;
    bool table_loaded_ = false;
    // A table read from table_path: the path as configured (the file is read once).
    bool table_file_ = false;
    std::string table_path_;
    bool prepared_ = false;
    std::uint64_t revision_ = 0;  // replace_params calls that succeeded
  };
}  // namespace curf::scene::detail
