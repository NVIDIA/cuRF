// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/** @file
 * @brief Checked C++ FMCW DDM processing for centered Doppler spectra.
 */
#ifndef CURF_SIGNAL_DDM_HPP_
#define CURF_SIGNAL_DDM_HPP_

#include <concepts>
#include <optional>
#include <variant>

#include "curf/signal/ddm.h"
#include "curf/signal/snapshot.hpp"
#include "curf/signal/window.hpp"

namespace curf::signal {
  class DdmBandSpec {
   public:
    explicit DdmBandSpec(std::span<const double> offsets, std::int64_t guard_bins = 0)
        : offsets_(offsets.begin(), offsets.end()), guard_bins_(guard_bins) {
      if (offsets_.empty() || guard_bins_ < 0)
        throw std::invalid_argument("DDM requires offsets and nonnegative guard bins");
      for (const double offset : offsets_)
        if (!(offset >= 0 && offset < 1))
          throw std::invalid_argument("DDM offsets must be finite and in [0, 1)");
    }
    static DdmBandSpec uniform(std::size_t transmitters, std::int64_t guard_bins = 0) {
      if (!transmitters) throw std::invalid_argument("DDM needs at least one transmitter");
      std::vector<double> offsets(transmitters);
      for (std::size_t tx = 0; tx < transmitters; ++tx)
        offsets[tx] = static_cast<double>(tx) / static_cast<double>(transmitters);
      return DdmBandSpec(offsets, guard_bins);
    }
    std::span<const double> offsets() const noexcept { return offsets_; }
    std::int64_t guard_bins() const noexcept { return guard_bins_; }
    curf_ddm_band_spec c_bands() const noexcept {
      return {offsets_.data(), offsets_.size(), guard_bins_};
    }

   private:
    std::vector<double> offsets_;
    std::int64_t guard_bins_;
  };

  struct DdmBandRequirements {
    TensorRequirements output;
    std::int64_t band_extent, centered_axis_start;
  };

  struct PowerFoldRequirements {
    DdmBandRequirements bands;
    std::int64_t nominal_looks;
  };

  struct DdmSnapshotRequirements {
    SnapshotRequirements snapshots;
    std::int64_t band_extent, centered_axis_start;
  };

  namespace ddm_detail {
    inline const DLTensor* optional_tensor(const std::optional<TensorInput>& input) {
      return input ? &input->tensor() : nullptr;
    }

    template <typename Call>
    void submit(Call call) {
      check_contract();
      curf_error error = CURF_ERROR_INIT;
      const auto status = call(&error);
      if (status != CURF_SUCCESS) throw Error(status, error);
    }
  }  // namespace ddm_detail

  template <typename T>
  void generate_zadoff_chu_codes(std::span<const std::int64_t> roots,
                                 const TensorOutput& output,
                                 cudaStream_t stream = cudaStreamPerThread) {
    detail::check_complex_type<T>(output.tensor());
    ddm_detail::submit([&](curf_error* error) {
      return curf_generate_zadoff_chu_codes(roots.data(),
                                            roots.size(),
                                            &output.tensor(),
                                            stream,
                                            error);
    });
  }

  template <typename T, typename Host>
    requires std::same_as<Host, host_execution>
  void generate_zadoff_chu_codes(std::span<const std::int64_t> roots,
                                 const TensorOutput& output,
                                 Host) {
    if (output.tensor().device.device_type != kDLCPU &&
        output.tensor().device.device_type != kDLCUDAHost)
      throw std::invalid_argument("Host Zadoff-Chu generation requires host storage");
    generate_zadoff_chu_codes<T>(roots, output, nullptr);
  }

  template <typename T>
  void demultiplex_ddm_bands(const TensorInput& input,
                             const TensorOutput& output,
                             const DdmBandSpec& bands,
                             int doppler_axis,
                             int tx_axis,
                             std::optional<TensorInput> initial_codes = {},
                             cudaStream_t stream = cudaStreamPerThread) {
    snapshot_detail::execute<T>(input, output.tensor(), [&](curf_error* error) {
      return curf_demultiplex_ddm_bands(&input.tensor(),
                                        ddm_detail::optional_tensor(initial_codes),
                                        &output.tensor(),
                                        bands.c_bands(),
                                        doppler_axis,
                                        tx_axis,
                                        stream,
                                        error);
    });
  }

  template <typename T>
  void demultiplex_ddm_bands(const TensorInput& input,
                             const TensorInput& initial_codes,
                             const TensorOutput& output,
                             const DdmBandSpec& bands,
                             int doppler_axis,
                             int tx_axis,
                             cudaStream_t stream = cudaStreamPerThread) {
    demultiplex_ddm_bands<T>(input, output, bands, doppler_axis, tx_axis, initial_codes, stream);
  }

  template <typename T>
  void demultiplex_ddm_bands(const TensorInput& input,
                             const TensorOutput& output,
                             const DdmBandSpec& bands,
                             int doppler_axis,
                             int tx_axis,
                             cudaStream_t stream) {
    demultiplex_ddm_bands<T>(input, output, bands, doppler_axis, tx_axis, {}, stream);
  }

  template <typename T>
  DdmBandRequirements demultiplex_ddm_bands_requirements(const TensorInput& input,
                                                         const DdmBandSpec& bands,
                                                         int doppler_axis,
                                                         int tx_axis) {
    check_contract();
    detail::check_complex_type<T>(input.tensor());
    curf_ddm_band_requirements meta{};
    auto output = curf::detail::generated_query([&](curf_tensor_requirements* item,
                                                    std::int64_t* shape,
                                                    std::uint64_t capacity,
                                                    curf_error* error) {
      const auto status = curf_demultiplex_ddm_bands_requirements(&input.tensor(),
                                                                  bands.c_bands(),
                                                                  doppler_axis,
                                                                  tx_axis,
                                                                  &meta,
                                                                  shape,
                                                                  capacity,
                                                                  error);
      *item = meta.output;
      return status;
    });
    return {std::move(output), meta.band_extent, meta.centered_axis_start};
  }

  template <typename T>
  void fold_ddm_power(const TensorInput& input,
                      const TensorOutput& output,
                      const DdmBandSpec& bands,
                      int receiver_axis,
                      int doppler_axis,
                      cudaStream_t stream = cudaStreamPerThread) {
    detail::check_complex_type<T>(input.tensor());
    detail::check_real_type<T>(output.tensor());
    ddm_detail::submit([&](curf_error* error) {
      return curf_fold_ddm_power(&input.tensor(),
                                 &output.tensor(),
                                 bands.c_bands(),
                                 receiver_axis,
                                 doppler_axis,
                                 stream,
                                 error);
    });
  }

  template <typename T>
  PowerFoldRequirements fold_ddm_power_requirements(const TensorInput& input,
                                                    const DdmBandSpec& bands,
                                                    int receiver_axis,
                                                    int doppler_axis) {
    check_contract();
    detail::check_complex_type<T>(input.tensor());
    curf_ddm_power_requirements meta{};
    auto output = curf::detail::generated_query([&](curf_tensor_requirements* item,
                                                    std::int64_t* shape,
                                                    std::uint64_t capacity,
                                                    curf_error* error) {
      const auto status = curf_fold_ddm_power_requirements(&input.tensor(),
                                                           bands.c_bands(),
                                                           receiver_axis,
                                                           doppler_axis,
                                                           &meta,
                                                           shape,
                                                           capacity,
                                                           error);
      *item = meta.bands.output;
      return status;
    });
    return {{std::move(output), meta.bands.band_extent, meta.bands.centered_axis_start},
            meta.nominal_looks};
  }

  template <typename T>
  void correlate_ddm_codes(const TensorInput& input,
                           const TensorInput& codes,
                           const TensorOutput& output,
                           int doppler_axis,
                           int tx_axis,
                           cudaStream_t stream = cudaStreamPerThread) {
    snapshot_detail::execute<T>(input, output.tensor(), [&](curf_error* error) {
      return curf_correlate_ddm_codes(&input.tensor(),
                                      &codes.tensor(),
                                      &output.tensor(),
                                      doppler_axis,
                                      tx_axis,
                                      stream,
                                      error);
    });
  }

  template <typename T>
  TensorRequirements correlate_ddm_codes_requirements(const TensorInput& input,
                                                      const TensorInput& codes,
                                                      int doppler_axis,
                                                      int tx_axis) {
    check_contract();
    detail::check_complex_type<T>(input.tensor());
    return curf::detail::generated_query([&](curf_tensor_requirements* item,
                                             std::int64_t* shape,
                                             std::uint64_t capacity,
                                             curf_error* error) {
      return curf_correlate_ddm_codes_requirements(&input.tensor(),
                                                   &codes.tensor(),
                                                   doppler_axis,
                                                   tx_axis,
                                                   item,
                                                   shape,
                                                   capacity,
                                                   error);
    });
  }

  // The ambiguity choice is mandatory even when every row uses fold zero.
  using DdmFold = std::variant<PrincipalInterval, TensorInput>;

  template <typename T, typename Geometry = VirtualGeometry>
    requires(std::is_same_v<Geometry, VirtualGeometry> ||
             std::is_same_v<Geometry, VirtualChannelAssembly>)
  void gather_ddm_snapshots(const TensorInput& input,
                            const TensorInput& indices,
                            DdmFold fold,
                            const DdmBandSpec& bands,
                            const Geometry& geometry,
                            const TensorOutput& samples,
                            const TensorOutput& validity,
                            const TensorOutput& validation_status,
                            SnapshotOptions options = {},
                            std::optional<TensorInput> initial_codes = {},
                            std::optional<TensorInput> valid_rows = {},
                            cudaStream_t stream = cudaStreamPerThread) {
    const auto* folds = std::get_if<TensorInput>(&fold);
    snapshot_detail::execute<T>(input, samples.tensor(), [&](curf_error* error) {
      const auto execute = [&](auto call, auto geometry_value) {
        return call(&input.tensor(),
                    &indices.tensor(),
                    folds ? &folds->tensor() : nullptr,
                    ddm_detail::optional_tensor(initial_codes),
                    ddm_detail::optional_tensor(valid_rows),
                    &samples.tensor(),
                    &validity.tensor(),
                    &validation_status.tensor(),
                    bands.c_bands(),
                    geometry_value,
                    folds ? 0 : CURF_ASSUME_PRINCIPAL_INTERVAL,
                    options.c_options(),
                    stream,
                    error);
      };
      if constexpr (std::is_same_v<Geometry, VirtualChannelAssembly>)
        return execute(curf_gather_ddm_snapshots_prepared, geometry.get());
      else
        return execute(curf_gather_ddm_snapshots, geometry.c_geometry());
    });
  }

  template <typename T, typename Geometry = VirtualGeometry>
    requires(std::is_same_v<Geometry, VirtualGeometry> ||
             std::is_same_v<Geometry, VirtualChannelAssembly>)
  DdmSnapshotRequirements gather_ddm_snapshots_requirements(
      const TensorInput& input,
      const TensorInput& indices,
      DdmFold fold,
      const DdmBandSpec& bands,
      const Geometry& geometry,
      SnapshotOptions options = {},
      std::optional<TensorInput> initial_codes = {},
      std::optional<TensorInput> valid_rows = {}) {
    const auto* folds = std::get_if<TensorInput>(&fold);
    curf_ddm_snapshot_requirements meta{};
    auto outputs = snapshot_detail::size<T>(
        input,
        [&](curf_snapshot_requirements* items,
            std::int64_t* shape,
            std::uint64_t capacity,
            curf_error* error) {
          const auto query = [&](auto call, auto geometry_value) {
            return call(&input.tensor(),
                        &indices.tensor(),
                        folds ? &folds->tensor() : nullptr,
                        ddm_detail::optional_tensor(initial_codes),
                        ddm_detail::optional_tensor(valid_rows),
                        bands.c_bands(),
                        geometry_value,
                        folds ? 0 : CURF_ASSUME_PRINCIPAL_INTERVAL,
                        options.c_options(),
                        &meta,
                        shape,
                        capacity,
                        error);
          };
          const auto status = [&] {
            if constexpr (std::is_same_v<Geometry, VirtualChannelAssembly>)
              return query(curf_gather_ddm_snapshots_prepared_requirements, geometry.get());
            else
              return query(curf_gather_ddm_snapshots_requirements, geometry.c_geometry());
          }();
          *items = meta.snapshots;
          return status;
        });
    return {std::move(outputs), meta.band_extent, meta.centered_axis_start};
  }
}  // namespace curf::signal
#endif
