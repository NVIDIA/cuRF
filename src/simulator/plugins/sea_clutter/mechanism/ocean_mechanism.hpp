// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief curf.sea_clutter.ocean: the sea-clutter scattering mechanism. It samples the bound
 * sea (IEnvironmentModel, slot "sea") on a grid of moving patches, on a global grid of knot times
 * cached across blocks and interpolated to each pulse (or at every pulse with
 * sea_time_step_s 0), and writes diagonal
 * [S_hh, S_vv] carriers per TX row: Bragg toward, Bragg away and specular per patch (carrier
 * 3 p + j), then a zero-padded pool of breakers sorted by patch. The sigma0 comes from the
 * calibrated tables (physics/sigma0_tables.hpp); speckle, hydrodynamic modulation and the Bragg
 * phase are per-patch device state advanced in pulse order. evaluate() never touches the host
 * after prepare, so it can be captured in a CUDA graph. The mechanism declares no workspace:
 * the PD and SAR scatter stages do not plan one, so prepare allocates the scratch of a block of up
 * to max_block_rows TX rows with the persistent state.
 */
#pragma once

#include <cstdint>
#include <curf/core/status.hpp>
#include <curf/simulation/interfaces.hpp>
#include <curf/simulator/config/schema.hpp>
#include <curf/simulator/stage.hpp>

#include "hulls/hull_masks.hpp"
#include "mechanism/patch_kernels.hpp"
#include "physics/sigma0_tables.hpp"

namespace curf::sea_clutter {
  // max_block_rows by default, and its largest accepted value.
  inline constexpr std::int64_t kDefaultMaxBlockRows = 16;
  inline constexpr std::int64_t kMaxBlockRowsLimit = std::int64_t{1} << 20;

  // sea_time_step_s. The step divides one breaker slot (1 s), so slot starts are knots;
  // the derived default is at most 50 ms.
  inline constexpr std::int64_t kSecond_ns = 1000000000;
  inline constexpr std::int64_t kDefaultTimeStepCap_ns = 50000000;
  inline constexpr std::int64_t kDerivedTimeStep = -1;  // OceanSettings::time_step_ns: derive it

  // The a-priori bound on the knot step (docs/explanation/simulation/physics/sea-clutter.md): the
  // 4-knot Lagrange cubic errs by at most (3/128) dt^4 max|x''''|. For a sea band-limited at cut_k
  // (deep water, omega_c^2 = g cut_k) the LOS position's fourth time derivative has the deviation
  // sigma_4 <= g^2 cut_k sigma_s, sigma_s^2 the resolved slope variance; times 4 for the harmonics
  // to 2 omega_c that sampling at fixed points and the second order add, and 6 sigma for the
  // maximum. The LOS error (9/16) g^2 cut_k sigma_s dt^4 <= wavelength / 100 gives
  //   dt_bound = (4 wavelength / (225 g^2 cut_k sigma_s))^(1/4), s; infinite when sigma_s = 0.
  double sea_time_step_bound_s(double wavelength_m,
                               double cut_k_rad_m,
                               double slope_variance) noexcept;

  // The default step, ns: the largest divisor of 1 s (2^a 5^b ns) at most
  // min(dt_bound, 50 ms); at least 1 ns.
  std::int64_t default_sea_time_step_ns(double wavelength_m,
                                        double cut_k_rad_m,
                                        double slope_variance) noexcept;

  // The fields the bound sea must provide.
  inline constexpr std::uint32_t kRequiredSeaFields =
      kEnvElevation | kEnvSlope | kEnvOrbitalVelocity | kEnvWindVelocity | kEnvDisplacement |
      kEnvJacobian | kEnvVelocityDivergence;

  // Registry identity. Reuse waits for the block to retire: evaluate advances per-patch state in
  // pulse order, so blocks must run in order on one stream.
  inline constexpr ModelInfo kOceanMechanismInfo{"curf.sea_clutter.ocean",
                                                 "IScatteringMechanism",
                                                 1,
                                                 1,  // IScatteringMechanism 1.1; no truth
                                                 kMechanismProvidesPathCorrection,
                                                 ReusePolicy::block_retired};

  // The validated parameters of one mechanism.
  struct OceanSettings {
    std::uint64_t seed = 0;
    double origin_m[2] = {0.0, 0.0};  // scene frame: the region's lower corner
    double extent_m[2] = {0.0, 0.0};
    double spacing_m = 0.0;
    double frequency_hz = 0.0;
    bool bragg = true;
    bool specular = true;
    bool breaking = true;
    bool modulation = true;
    bool speckle = true;
    std::int64_t pool_capacity = -1;                     // breaker_pool_capacity; -1 derives it
    std::int64_t max_block_rows = kDefaultMaxBlockRows;  // TX rows per block (no look-back)
    // sea_time_step_s in ns: kDerivedTimeStep derives it at prepare, 0 samples the sea at
    // every row and slot start (exact), > 0 divides 1 s.
    std::int64_t time_step_ns = kDerivedTimeStep;
    bool diagnostics = false;  // one record per block
  };

  // The mechanism's model slots: the sea, and the optional hulls.
  inline constexpr std::uint32_t kSeaSlot = 0;
  inline constexpr std::uint32_t kHullsSlot = 1;

  // The patch grid and the carriers per TX row.
  struct OceanLayout {
    std::int32_t nx = 0;
    std::int32_t ny = 0;
    std::int64_t patches = 0;
    std::int32_t pool = 0;
    std::int64_t carriers = 0;
  };

  const ParamSchema& ocean_mechanism_schema() noexcept;

  // The registered factory: invalid_argument for a frequency outside C [4, 8) or X [8, 12) GHz,
  // a nonpositive extent or spacing, or a spacing below 0.5 m (pi / spacing above the 2 pi join).
  Status create_ocean_mechanism(const Params& params, IModel*& out) noexcept;

  class OceanMechanism final : public IScatteringMechanism, public IModelBinder {
   public:
    OceanMechanism(const OceanSettings& settings, const OceanLayout& layout) noexcept;
    ~OceanMechanism() override;
    OceanMechanism(const OceanMechanism&) = delete;
    OceanMechanism& operator=(const OceanMechanism&) = delete;

    ModelInfo info() const noexcept override;

    // Binds the sea (an IEnvironmentModel with kRequiredSeaFields) and the optional hulls
    // (closed curf.complex_scene.mesh models, HullMasks).
    Status bind(const ModelBindings& bindings) noexcept override;

    // 3 carriers per patch plus the breaker pool, one diagonal sub-batch.
    Status capacity(MechanismCapacity& out) const noexcept override;

    // Reads the sea's wind and band moments, builds the sigma0 tables and the unresolved-band
    // statistics, sets the knot step, allocates the per-patch state, the knot cache and
    // the scratch of one block of max_block_rows TX rows, and reserves the sea's sampling (one
    // knot of every patch; with exact sampling each row and, with breaking, each breaker slot
    // start of such a block), on a private stream it then waits for.
    Status prepare(const RunContext& run) noexcept override;

    // workspace_requirements keeps IModel's default, none: the scratch comes from prepare.

    // invalid_argument before prepare; otherwise records the collection's start (prepare reserved
    // the sampling). Stepped-frequency SAR references the current's path correction to it.
    Status prepare_collection(const SceneSnapshot& scene,
                              const CollectionLookahead& lookahead,
                              const ExecCtx& ctx) noexcept override;

    // With hulls, each block first poses them at its TX times on the host and marks the hidden
    // patch-rows on the device (HullMasks); a hidden patch-row's carriers get amplitude 0.
    // With diagnostics, one log record per block (a stream wait with hulls).
    // Uses the scratch from prepare; ctx.workspace is ignored. invalid_argument before prepare or
    // for a TX row whose carrier differs from frequency_hz by more than 1%; work_limit for a block
    // of more than max_block_rows TX rows; not_supported for a block with look-back rows.
    // The sub-batch carries the block anchor, its positions relative to it.
    Status evaluate(const PulseBlock& pulse,
                    const SceneSnapshot& scene,
                    ICarrierSink& sink,
                    const ExecCtx& ctx) const noexcept override;

    OceanLayout layout() const noexcept { return layout_; }

    // Device u64[4], cumulative since prepare: breakers dropped by overflow, patch-pulse
    // evaluations with J <= 0, with J < 0.05, and all patch-pulse evaluations.
    const unsigned long long* diagnostics_device() const noexcept;

    // The sea's knot step in use, ns: 0 for exact sampling, -1 before prepare.
    std::int64_t sea_time_step_ns() const noexcept { return time_step_ns_; }

   private:
    struct DeviceState;
    struct KnotCache;

    void release() noexcept;
    PatchGrid patch_grid() const noexcept;
    Status log_diagnostics(std::int32_t rows, cudaStream_t stream) const noexcept;
    // The fields of every row and slot start of the block from the knots, sampling the
    // missing ones; host bookkeeping and launches only.
    Status interpolate_block(const PulseBlock& pulse,
                             std::int32_t rows,
                             std::int32_t slots,
                             const BlockScratch& scratch,
                             const ExecCtx& ctx) const noexcept;

    OceanSettings settings_;
    OceanLayout layout_{};
    double anchor_m_[3] = {0.0, 0.0, 0.0};  // the sea sampling anchor (region center), scene frame
    IEnvironmentModel* sea_ = nullptr;
    mutable HullMasks hulls_;  // evaluate poses them per block
    bool prepared_ = false;
    // The lookahead's collection start (GPS ns); 0 until a lookahead gives one.
    std::int64_t collection_start_ns_ = 0;

    // Set by prepare.
    Sigma0Tables tables_;
    void* storage_ = nullptr;  // the persistent state, then the block scratch
    void* scratch_ = nullptr;  // inside storage_: one block of max_block_rows rows
    DeviceState* device_ = nullptr;
    KnotCache* knots_ = nullptr;      // time-decimated sampling only; evaluate updates its host map
    std::int64_t time_step_ns_ = -1;  // in use after prepare
    // The sea's sample fields: kSampleFields and the optional fields the sea provides.
    std::uint32_t sample_fields_ = kSampleFields;
    SampleColumns columns_{};
    ElasticityAxisReport elasticity_axis_{1, true, 0.0};  // the tables' axis, for diagnostics
    double wind_direction_rad_ = 0.0;
    double breaking_fraction_ = 0.0;
    double breaker_speed_mps_ = 0.0;
    double resolved_slope_variance_ = 0.0;  // along the wind, [0, pi / spacing)
    double long_wave_frequency_sq_ = 0.0;   // Omega^2 of the resolved band, rad^2/s^2
    double unresolved_velocity_variance_[3] = {0.0, 0.0, 0.0};  // along, across, vertical
  };
}  // namespace curf::sea_clutter
