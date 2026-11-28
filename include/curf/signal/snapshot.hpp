// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/** @file
 * @brief Checked C++ snapshot gathering.
 */
#ifndef CURF_SIGNAL_SNAPSHOT_HPP_
#define CURF_SIGNAL_SNAPSHOT_HPP_
#include <type_traits>

#include "curf/signal/snapshot.h"
#include "curf/signal/virtual_array.hpp"

namespace curf::signal {
  enum class SnapshotBoundary : std::uint32_t {
    wrap = CURF_SNAPSHOT_WRAP,
    mask = CURF_SNAPSHOT_MASK,
    shift = CURF_SNAPSHOT_SHIFT
  };

  struct SnapshotOptions {
    std::int64_t doppler_half_width = 0;
    std::int64_t range_half_width = 0;
    SnapshotBoundary doppler_boundary = SnapshotBoundary::wrap;
    SnapshotBoundary range_boundary = SnapshotBoundary::shift;

    curf_snapshot_options c_options() const noexcept {
      return {doppler_half_width,
              range_half_width,
              static_cast<std::uint32_t>(doppler_boundary),
              static_cast<std::uint32_t>(range_boundary)};
    }
  };

  struct SnapshotRequirements {
    TensorRequirements samples, validity, validation_status;
  };

  namespace snapshot_detail {
    template <typename Query>
    SnapshotRequirements requirements(Query query) {
      curf_snapshot_requirements record{};
      curf_error error = CURF_ERROR_INIT;
      auto status = query(&record, nullptr, 0, &error);
      if (status != CURF_SUCCESS) throw Error(status, error);
      std::vector<std::int64_t> shape(static_cast<std::size_t>(record.samples.ndim) +
                                      record.validity.ndim + record.validation_status.ndim);
      status = query(&record, shape.data(), shape.size(), &error);
      if (status != CURF_SUCCESS) throw Error(status, error);
      auto first = shape.begin();
      const auto read = [&first](const curf_tensor_requirements& item) {
        const auto last = first + item.ndim;
        TensorRequirements result{item.dtype,
                                  {first, last},
                                  item.minimum_alignment,
                                  item.storage_bytes};
        first = last;
        return result;
      };
      return {read(record.samples), read(record.validity), read(record.validation_status)};
    }
    template <typename T, typename Call>
    void execute(const TensorInput& input, const DLTensor& samples, Call call) {
      check_contract();
      detail::check_complex_type<T>(input.tensor());
      detail::check_complex_type<T>(samples);
      curf_error error = CURF_ERROR_INIT;
      const curf_status status = call(&error);
      if (status != CURF_SUCCESS) throw Error(status, error);
    }

    template <typename T, typename Query>
    SnapshotRequirements size(const TensorInput& input, Query query) {
      check_contract();
      detail::check_complex_type<T>(input.tensor());
      return requirements(query);
    }

    struct Outputs {
      const DLTensor* samples;
      const DLTensor* validity;
      const DLTensor* status;
    };

    template <typename Target>
    concept TdmTarget =
        std::is_same_v<Target, TdmGeometry> || std::is_same_v<Target, TdmVirtualChannelAssembly>;

    template <typename T, auto Call>
    void gather(const TensorInput& input,
                const TensorInput& indices,
                const DLTensor* count,
                Outputs outputs,
                SnapshotOptions options,
                cudaStream_t stream) {
      execute<T>(input, *outputs.samples, [&](curf_error* error) {
        return Call(&input.tensor(),
                    &indices.tensor(),
                    count,
                    outputs.samples,
                    outputs.validity,
                    outputs.status,
                    options.c_options(),
                    stream,
                    error);
      });
    }

    template <typename T, auto Query>
    SnapshotRequirements gather_requirements(const TensorInput& input,
                                             const TensorInput& indices,
                                             const DLTensor* count,
                                             SnapshotOptions options) {
      return size<T>(input,
                     [&](curf_snapshot_requirements* result,
                         std::int64_t* shape,
                         std::uint64_t capacity,
                         curf_error* error) {
                       return Query(&input.tensor(),
                                    &indices.tensor(),
                                    count,
                                    result,
                                    shape,
                                    capacity,
                                    options.c_options(),
                                    error);
                     });
    }

    template <typename T, typename Assembly>
    void tdm(const TensorInput& input,
             const TensorInput& indices,
             const DLTensor* folds,
             const DLTensor* count,
             const Assembly& assembly,
             Outputs outputs,
             SpectrumOrdering ordering,
             SnapshotOptions options,
             cudaStream_t stream) {
      const std::uint32_t principal = folds ? 0 : CURF_ASSUME_PRINCIPAL_INTERVAL;
      const auto c_order = static_cast<curf_spectrum_ordering>(ordering);
      execute<T>(input, *outputs.samples, [&](curf_error* error) {
        if constexpr (std::is_same_v<Assembly, TdmGeometry>)
          return curf_gather_tdm_snapshots_with_geometry(&input.tensor(),
                                                         &indices.tensor(),
                                                         folds,
                                                         count,
                                                         outputs.samples,
                                                         outputs.validity,
                                                         outputs.status,
                                                         assembly.c_geometry(),
                                                         principal,
                                                         c_order,
                                                         options.c_options(),
                                                         stream,
                                                         error);
        else
          return curf_gather_tdm_snapshots(&input.tensor(),
                                           &indices.tensor(),
                                           folds,
                                           count,
                                           assembly.get(),
                                           outputs.samples,
                                           outputs.validity,
                                           outputs.status,
                                           principal,
                                           c_order,
                                           options.c_options(),
                                           stream,
                                           error);
      });
    }

    template <typename T, typename Assembly>
    SnapshotRequirements tdm_requirements(const TensorInput& input,
                                          const TensorInput& indices,
                                          const DLTensor* folds,
                                          const DLTensor* count,
                                          const Assembly& assembly,
                                          SpectrumOrdering ordering,
                                          SnapshotOptions options) {
      const std::uint32_t principal = folds ? 0 : CURF_ASSUME_PRINCIPAL_INTERVAL;
      const auto c_order = static_cast<curf_spectrum_ordering>(ordering);
      return size<T>(input,
                     [&](curf_snapshot_requirements* result,
                         std::int64_t* shape,
                         std::uint64_t capacity,
                         curf_error* error) {
                       if constexpr (std::is_same_v<Assembly, TdmGeometry>)
                         return curf_gather_tdm_snapshots_with_geometry_requirements(
                             &input.tensor(),
                             &indices.tensor(),
                             folds,
                             count,
                             result,
                             shape,
                             capacity,
                             assembly.c_geometry(),
                             principal,
                             c_order,
                             options.c_options(),
                             error);
                       else
                         return curf_gather_tdm_snapshots_requirements(&input.tensor(),
                                                                       &indices.tensor(),
                                                                       folds,
                                                                       count,
                                                                       assembly.get(),
                                                                       result,
                                                                       shape,
                                                                       capacity,
                                                                       principal,
                                                                       c_order,
                                                                       options.c_options(),
                                                                       error);
                     });
    }
  }  // namespace snapshot_detail

  template <typename T>
  SnapshotRequirements gather_snapshots_requirements(const TensorInput& input,
                                                     const TensorInput& indices,
                                                     const SnapshotOptions& options = {}) {
    return snapshot_detail::gather_requirements<T, curf_gather_snapshots_requirements>(input,
                                                                                       indices,
                                                                                       nullptr,
                                                                                       options);
  }

  template <typename T>
  SnapshotRequirements gather_snapshots_requirements(const TensorInput& input,
                                                     const TensorInput& indices,
                                                     const TensorInput& valid_rows,
                                                     const SnapshotOptions& options = {}) {
    return snapshot_detail::gather_requirements<T, curf_gather_snapshots_requirements>(
        input,
        indices,
        &valid_rows.tensor(),
        options);
  }

  template <typename T>
  void gather_snapshots(const TensorInput& input,
                        const TensorInput& indices,
                        const TensorOutput& samples,
                        const TensorOutput& validity,
                        const TensorOutput& status,
                        const SnapshotOptions& options = {},
                        cudaStream_t stream = cudaStreamPerThread) {
    snapshot_detail::gather<T, curf_gather_snapshots>(
        input,
        indices,
        nullptr,
        {&samples.tensor(), &validity.tensor(), &status.tensor()},
        options,
        stream);
  }

  template <typename T>
  void gather_snapshots(const TensorInput& input,
                        const TensorInput& indices,
                        const TensorInput& valid_rows,
                        const TensorOutput& samples,
                        const TensorOutput& validity,
                        const TensorOutput& status,
                        const SnapshotOptions& options = {},
                        cudaStream_t stream = cudaStreamPerThread) {
    snapshot_detail::gather<T, curf_gather_snapshots>(
        input,
        indices,
        &valid_rows.tensor(),
        {&samples.tensor(), &validity.tensor(), &status.tensor()},
        options,
        stream);
  }

  template <typename T>
  SnapshotRequirements gather_indexed_snapshots_requirements(const TensorInput& input,
                                                             const TensorInput& indices,
                                                             const SnapshotOptions& options = {}) {
    return snapshot_detail::gather_requirements<T, curf_gather_indexed_snapshots_requirements>(
        input,
        indices,
        nullptr,
        options);
  }

  template <typename T>
  SnapshotRequirements gather_indexed_snapshots_requirements(const TensorInput& input,
                                                             const TensorInput& indices,
                                                             const TensorInput& valid_rows,
                                                             const SnapshotOptions& options = {}) {
    return snapshot_detail::gather_requirements<T, curf_gather_indexed_snapshots_requirements>(
        input,
        indices,
        &valid_rows.tensor(),
        options);
  }

  template <typename T>
  void gather_indexed_snapshots(const TensorInput& input,
                                const TensorInput& indices,
                                const TensorOutput& samples,
                                const TensorOutput& validity,
                                const TensorOutput& status,
                                const SnapshotOptions& options = {},
                                cudaStream_t stream = cudaStreamPerThread) {
    snapshot_detail::gather<T, curf_gather_indexed_snapshots>(
        input,
        indices,
        nullptr,
        {&samples.tensor(), &validity.tensor(), &status.tensor()},
        options,
        stream);
  }

  template <typename T>
  void gather_indexed_snapshots(const TensorInput& input,
                                const TensorInput& indices,
                                const TensorInput& valid_rows,
                                const TensorOutput& samples,
                                const TensorOutput& validity,
                                const TensorOutput& status,
                                const SnapshotOptions& options = {},
                                cudaStream_t stream = cudaStreamPerThread) {
    snapshot_detail::gather<T, curf_gather_indexed_snapshots>(
        input,
        indices,
        &valid_rows.tensor(),
        {&samples.tensor(), &validity.tensor(), &status.tensor()},
        options,
        stream);
  }

  template <typename T, snapshot_detail::TdmTarget Target>
  SnapshotRequirements gather_tdm_snapshots_requirements(
      const TensorInput& input,
      const TensorInput& indices,
      const TensorInput& folds,
      const TensorInput& valid_rows,
      const Target& target,
      SpectrumOrdering ordering = SpectrumOrdering::centered,
      const SnapshotOptions& options = {}) {
    return snapshot_detail::tdm_requirements<T>(input,
                                                indices,
                                                &folds.tensor(),
                                                &valid_rows.tensor(),
                                                target,
                                                ordering,
                                                options);
  }

  template <typename T, snapshot_detail::TdmTarget Target>
  SnapshotRequirements gather_tdm_snapshots_requirements(
      const TensorInput& input,
      const TensorInput& indices,
      const TensorInput& folds,
      const Target& target,
      SpectrumOrdering ordering = SpectrumOrdering::centered,
      const SnapshotOptions& options = {}) {
    return snapshot_detail::tdm_requirements<T>(input,
                                                indices,
                                                &folds.tensor(),
                                                nullptr,
                                                target,
                                                ordering,
                                                options);
  }

  template <typename T, snapshot_detail::TdmTarget Target>
  SnapshotRequirements gather_tdm_snapshots_requirements(
      const TensorInput& input,
      const TensorInput& indices,
      PrincipalInterval,
      const TensorInput& valid_rows,
      const Target& target,
      SpectrumOrdering ordering = SpectrumOrdering::centered,
      const SnapshotOptions& options = {}) {
    return snapshot_detail::tdm_requirements<T>(input,
                                                indices,
                                                nullptr,
                                                &valid_rows.tensor(),
                                                target,
                                                ordering,
                                                options);
  }

  template <typename T, snapshot_detail::TdmTarget Target>
  SnapshotRequirements gather_tdm_snapshots_requirements(
      const TensorInput& input,
      const TensorInput& indices,
      PrincipalInterval,
      const Target& target,
      SpectrumOrdering ordering = SpectrumOrdering::centered,
      const SnapshotOptions& options = {}) {
    return snapshot_detail::tdm_requirements<T>(input,
                                                indices,
                                                nullptr,
                                                nullptr,
                                                target,
                                                ordering,
                                                options);
  }

  template <typename T, snapshot_detail::TdmTarget Target>
  void gather_tdm_snapshots(const TensorInput& input,
                            const TensorInput& indices,
                            const TensorInput& folds,
                            const TensorInput& valid_rows,
                            const Target& target,
                            const TensorOutput& samples,
                            const TensorOutput& validity,
                            const TensorOutput& status,
                            SpectrumOrdering ordering = SpectrumOrdering::centered,
                            const SnapshotOptions& options = {},
                            cudaStream_t stream = cudaStreamPerThread) {
    snapshot_detail::tdm<T>(input,
                            indices,
                            &folds.tensor(),
                            &valid_rows.tensor(),
                            target,
                            {&samples.tensor(), &validity.tensor(), &status.tensor()},
                            ordering,
                            options,
                            stream);
  }

  template <typename T, snapshot_detail::TdmTarget Target>
  void gather_tdm_snapshots(const TensorInput& input,
                            const TensorInput& indices,
                            const TensorInput& folds,
                            const Target& target,
                            const TensorOutput& samples,
                            const TensorOutput& validity,
                            const TensorOutput& status,
                            SpectrumOrdering ordering = SpectrumOrdering::centered,
                            const SnapshotOptions& options = {},
                            cudaStream_t stream = cudaStreamPerThread) {
    snapshot_detail::tdm<T>(input,
                            indices,
                            &folds.tensor(),
                            nullptr,
                            target,
                            {&samples.tensor(), &validity.tensor(), &status.tensor()},
                            ordering,
                            options,
                            stream);
  }

  template <typename T, snapshot_detail::TdmTarget Target>
  void gather_tdm_snapshots(const TensorInput& input,
                            const TensorInput& indices,
                            PrincipalInterval,
                            const TensorInput& valid_rows,
                            const Target& target,
                            const TensorOutput& samples,
                            const TensorOutput& validity,
                            const TensorOutput& status,
                            SpectrumOrdering ordering = SpectrumOrdering::centered,
                            const SnapshotOptions& options = {},
                            cudaStream_t stream = cudaStreamPerThread) {
    snapshot_detail::tdm<T>(input,
                            indices,
                            nullptr,
                            &valid_rows.tensor(),
                            target,
                            {&samples.tensor(), &validity.tensor(), &status.tensor()},
                            ordering,
                            options,
                            stream);
  }

  template <typename T, snapshot_detail::TdmTarget Target>
  void gather_tdm_snapshots(const TensorInput& input,
                            const TensorInput& indices,
                            PrincipalInterval,
                            const Target& target,
                            const TensorOutput& samples,
                            const TensorOutput& validity,
                            const TensorOutput& status,
                            SpectrumOrdering ordering = SpectrumOrdering::centered,
                            const SnapshotOptions& options = {},
                            cudaStream_t stream = cudaStreamPerThread) {
    snapshot_detail::tdm<T>(input,
                            indices,
                            nullptr,
                            nullptr,
                            target,
                            {&samples.tensor(), &validity.tensor(), &status.tensor()},
                            ordering,
                            options,
                            stream);
  }

}  // namespace curf::signal

#endif  // CURF_SIGNAL_SNAPSHOT_HPP_
