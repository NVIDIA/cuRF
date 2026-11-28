// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "subspace_internal.cuh"

namespace curf::detail::subspace {
  namespace {
    struct Music {
      Input input;
      RuntimeLayout steering, validity;
      Shape shape;
      Index directions;
    };

    Music music_shape(Source source,
                      const DLTensor* primary,
                      const DLTensor* vectors,
                      const DLTensor* mask,
                      const DLTensor* steering,
                      const DLTensor* validity,
                      const DLTensor* rows,
                      int32_t scalar,
                      const DLTensor* counts,
                      bool execution) {
      auto input = describe(source, primary, vectors, mask, rows, scalar, counts, execution);
      auto manifold = layout(steering, kDLComplex, input.bits * 2, execution);
      if (manifold.shape.size() != 2 || manifold.shape[1] != input.channels)
        throw std::invalid_argument("Steering must have shape (Q,C)");
      const auto directions = manifold.shape.front();
      const Shape valid_shape{directions};
      auto valid = validity ? role(validity, valid_shape, kDLUInt, 8, execution) : RuntimeLayout{};
      auto shape = with(input.batch.items, {directions});
      return {std::move(input),
              std::move(manifold),
              std::move(valid),
              std::move(shape),
              directions};
    }

    template <class T>
    __global__ void music_kernel(const __grid_constant__ Models model,
                                 const __grid_constant__ Eigenvectors<T> vectors,
                                 const __grid_constant__ RuntimeIndex steering,
                                 const __grid_constant__ RuntimeIndex valid,
                                 const __grid_constant__ RuntimeIndex output,
                                 Index q) {
      const Index c = model.channels;
      for (Index i = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x; i < model.items * q;
           i += static_cast<Index>(gridDim.x) * blockDim.x) {
        const Index item = i / q, direction = i % q;
        T value{};
        if (load<uint32_t>(model.status, item) == 0) {
          const auto d = source_count(model, item);
          if (d > 0 && (!valid.data || load<uint8_t>(valid, direction))) {
            T denominator{}, energy{};
            for (Index j = 0; j < c; ++j)
              energy += cuda::std::norm(load<Complex<T>>(steering, direction * c + j));
            for (Index k = 0; k < c - d; ++k) {
              Complex<T> projection{};
              for (Index j = 0; j < c; ++j)
                projection += cuda::std::conj(vectors.at(item, j, k)) *
                              load<Complex<T>>(steering, direction * c + j);
              denominator += cuda::std::norm(projection);
            }
            if (isfinite(denominator) && isfinite(energy) && energy > T{}) {
              const auto eps = cuda::std::numeric_limits<T>::epsilon();
              const T floor = fmax(eps * eps * energy, cuda::std::numeric_limits<T>::min());
              value = T{1} / fmax(floor, denominator);
            }
          }
        }
        store(output, i, value);
      }
    }

    void execute_music(Source source,
                       const DLTensor* primary,
                       const DLTensor* vectors,
                       const DLTensor* mask,
                       const DLTensor* steering,
                       const DLTensor* validity,
                       const DLTensor* active,
                       int32_t scalar,
                       const DLTensor* counts,
                       const DLTensor* spectrum,
                       const DLTensor* status,
                       const DLTensor* row_status,
                       cudaStream_t stream) {
      check_stream_context(stream);
      if (source != Source::eigenpairs) reject_capture(stream);
      const auto m = music_shape(source,
                                 primary,
                                 vectors,
                                 mask,
                                 steering,
                                 validity,
                                 active,
                                 scalar,
                                 counts,
                                 true);
      const auto& in = m.input;
      const auto out = role(spectrum, m.shape, kDLFloat, in.bits, true);
      const auto flags = role(status, in.batch.items, kDLUInt, 32, true);
      const auto rows_out = row_output(in.batch, active, row_status);
      const std::array writable{out.region, flags.region, rows_out.region};
      const std::array borrowed{in.primary.region,
                                in.vectors.region,
                                in.mask.region,
                                in.counts.region,
                                in.batch.rows.region,
                                m.steering.region,
                                m.validity.region};
      check_spatial_metadata(writable, borrowed);
      validate_rows(in.batch, rows_out, stream);
      if (!in.batch.count) return;
      const Models model{runtime_index(in.batch.rows),
                         runtime_index(in.counts),
                         runtime_index(flags),
                         in.batch.count,
                         in.batch.capacity,
                         in.channels,
                         scalar};
      initialize(model, stream);
      const auto submit = [&]<class T>() {
        with_eigenvectors<T>(source,
                             in,
                             model,
                             primary,
                             active,
                             row_status,
                             stream,
                             [&](const Eigenvectors<T>& eigen, const RuntimeIndex&) {
                               if (!out.count) return;
                               music_kernel<T><<<blocks(out.count), threads, 0, stream>>>(
                                   model,
                                   eigen,
                                   runtime_index(m.steering),
                                   runtime_index(m.validity),
                                   runtime_index(out),
                                   m.directions);
                               cuda_check(cudaGetLastError());
                             });
      };
      if (in.bits == 32)
        submit.template operator()<float>();
      else
        submit.template operator()<double>();
    }

    void execute_music_angles(Source source,
                              const DLTensor* input,
                              const DLTensor* vectors,
                              const DLTensor* mask,
                              const DLTensor* steering,
                              const DLTensor* directions,
                              const DLTensor* validity,
                              const DLTensor* rows,
                              int32_t scalar,
                              const DLTensor* sources,
                              const DLTensor* spectrum,
                              const DLTensor* angles,
                              const DLTensor* written,
                              const DLTensor* overflow,
                              const DLTensor* status,
                              const DLTensor* row_status,
                              double separation,
                              uint8_t partial,
                              curf_angle_convention convention,
                              cudaStream_t stream) {
      if (!std::isfinite(separation) || separation < 0 || separation > 3.14159265358979323846 ||
          partial > CURF_ANGLE_SELECTION_TOP_RESULTS)
        throw std::invalid_argument("Invalid combined MUSIC angle controls");
      (void)angle_frame(convention);
      check_stream_context(stream);
      if (!spectrum) reject_capture(stream);
      const auto m = music_shape(source,
                                 input,
                                 vectors,
                                 mask,
                                 steering,
                                 validity,
                                 rows,
                                 scalar,
                                 sources,
                                 true);
      const auto& in = m.input;
      const auto d = role(directions, Shape{m.directions, 3}, kDLFloat, in.bits, true);
      const auto a =
          angle_outputs(in.batch, in.bits, rows, angles, written, overflow, status, row_status);
      const auto p = spectrum ? role(spectrum, m.shape, kDLFloat, in.bits, true) : RuntimeLayout{};
      const std::array writable{p.region,
                                a.angles.region,
                                a.written.region,
                                a.overflow.region,
                                a.status.region,
                                a.row_status.region};
      const std::array borrowed{d.region,
                                in.primary.region,
                                in.vectors.region,
                                in.mask.region,
                                in.counts.region,
                                in.batch.rows.region,
                                m.steering.region,
                                m.validity.region};
      check_spatial_metadata(writable, borrowed);
      auto shape = m.shape;
      std::optional<AsyncMemory> workspace;
      DLTensor scratch{nullptr,
                       {kDLCUDA, input->device.device_id},
                       static_cast<int>(shape.size()),
                       {kDLFloat, static_cast<uint8_t>(in.bits), 1},
                       shape.data(),
                       nullptr,
                       0};
      if (!spectrum) {
        if (in.batch.count && m.directions) {
          workspace.emplace(bytes({in.batch.count, m.directions}, in.bits / 8),
                            current_device_pool(),
                            stream);
          scratch.data = workspace->data;
        }
        spectrum = &scratch;
      }
      execute_music(source,
                    input,
                    vectors,
                    mask,
                    steering,
                    validity,
                    rows,
                    scalar,
                    sources,
                    spectrum,
                    status,
                    row_status,
                    stream);
      execute_selection(spectrum,
                        directions,
                        {},
                        {},
                        validity,
                        rows,
                        scalar,
                        sources,
                        angles,
                        written,
                        overflow,
                        status,
                        row_status,
                        separation,
                        partial,
                        convention,
                        0,
                        stream,
                        SelectionOrigin::music);
      if (workspace) workspace->release();
    }

  }  // namespace
}  // namespace curf::detail::subspace

using namespace curf::detail;
using namespace curf::detail::subspace;

extern "C" curf_status curf_music_spectrum_from_eigendecomposition(
    const DLTensor* eigenvalues,
    const DLTensor* eigenvectors,
    const DLTensor* steering,
    const DLTensor* direction_validity,
    const DLTensor* valid_rows,
    int32_t num_sources,
    const DLTensor* source_counts,
    const DLTensor* spectrum,
    const DLTensor* status,
    const DLTensor* row_count_status,
    cudaStream_t stream,
    curf_error* error) {
  return guard_call("curf_music_spectrum_from_eigendecomposition", error, [&] {
    execute_music(Source::eigenpairs,
                  eigenvalues,
                  eigenvectors,
                  nullptr,
                  steering,
                  direction_validity,
                  valid_rows,
                  num_sources,
                  source_counts,
                  spectrum,
                  status,
                  row_count_status,
                  stream);
  });
}

extern "C" curf_status curf_music_spectrum_from_eigendecomposition_requirements(
    const DLTensor* eigenvalues,
    const DLTensor* eigenvectors,
    const DLTensor* steering,
    const DLTensor* direction_validity,
    const DLTensor* valid_rows,
    int32_t num_sources,
    const DLTensor* source_counts,
    curf_subspace_requirements* result,
    int64_t* shapes,
    uint64_t shape_capacity,
    curf_error* error) {
  return guard_call("curf_music_spectrum_from_eigendecomposition_requirements", error, [&] {
    const auto m = music_shape(Source::eigenpairs,
                               eigenvalues,
                               eigenvectors,
                               nullptr,
                               steering,
                               direction_validity,
                               valid_rows,
                               num_sources,
                               source_counts,
                               false);
    simple_requirements(m.input.batch,
                        m.shape,
                        m.input.bits,
                        valid_rows != nullptr,
                        {eigenvalues,
                         eigenvectors,
                         nullptr,
                         steering,
                         direction_validity,
                         valid_rows,
                         source_counts},
                        result,
                        shapes,
                        shape_capacity);
  });
}

extern "C" curf_status curf_music_spectrum_from_covariance(const DLTensor* covariance,
                                                           const DLTensor* steering,
                                                           const DLTensor* direction_validity,
                                                           const DLTensor* valid_rows,
                                                           int32_t num_sources,
                                                           const DLTensor* source_counts,
                                                           const DLTensor* spectrum,
                                                           const DLTensor* status,
                                                           const DLTensor* row_count_status,
                                                           cudaStream_t stream,
                                                           curf_error* error) {
  return guard_call("curf_music_spectrum_from_covariance", error, [&] {
    execute_music(Source::covariance,
                  covariance,
                  nullptr,
                  nullptr,
                  steering,
                  direction_validity,
                  valid_rows,
                  num_sources,
                  source_counts,
                  spectrum,
                  status,
                  row_count_status,
                  stream);
  });
}

extern "C" curf_status curf_music_spectrum_from_covariance_requirements(
    const DLTensor* covariance,
    const DLTensor* steering,
    const DLTensor* direction_validity,
    const DLTensor* valid_rows,
    int32_t num_sources,
    const DLTensor* source_counts,
    curf_subspace_requirements* result,
    int64_t* shapes,
    uint64_t shape_capacity,
    curf_error* error) {
  return guard_call("curf_music_spectrum_from_covariance_requirements", error, [&] {
    const auto m = music_shape(Source::covariance,
                               covariance,
                               nullptr,
                               nullptr,
                               steering,
                               direction_validity,
                               valid_rows,
                               num_sources,
                               source_counts,
                               false);
    simple_requirements(
        m.input.batch,
        m.shape,
        m.input.bits,
        valid_rows != nullptr,
        {covariance, nullptr, nullptr, steering, direction_validity, valid_rows, source_counts},
        result,
        shapes,
        shape_capacity);
  });
}

extern "C" curf_status curf_music_spectrum_from_snapshots(const DLTensor* snapshots,
                                                          const DLTensor* look_mask,
                                                          const DLTensor* steering,
                                                          const DLTensor* direction_validity,
                                                          const DLTensor* valid_rows,
                                                          int32_t num_sources,
                                                          const DLTensor* source_counts,
                                                          const DLTensor* spectrum,
                                                          const DLTensor* status,
                                                          const DLTensor* row_count_status,
                                                          cudaStream_t stream,
                                                          curf_error* error) {
  return guard_call("curf_music_spectrum_from_snapshots", error, [&] {
    execute_music(Source::snapshots,
                  snapshots,
                  nullptr,
                  look_mask,
                  steering,
                  direction_validity,
                  valid_rows,
                  num_sources,
                  source_counts,
                  spectrum,
                  status,
                  row_count_status,
                  stream);
  });
}

extern "C" curf_status curf_music_spectrum_from_snapshots_requirements(
    const DLTensor* snapshots,
    const DLTensor* look_mask,
    const DLTensor* steering,
    const DLTensor* direction_validity,
    const DLTensor* valid_rows,
    int32_t num_sources,
    const DLTensor* source_counts,
    curf_subspace_requirements* result,
    int64_t* shapes,
    uint64_t shape_capacity,
    curf_error* error) {
  return guard_call("curf_music_spectrum_from_snapshots_requirements", error, [&] {
    const auto m = music_shape(Source::snapshots,
                               snapshots,
                               nullptr,
                               look_mask,
                               steering,
                               direction_validity,
                               valid_rows,
                               num_sources,
                               source_counts,
                               false);
    simple_requirements(
        m.input.batch,
        m.shape,
        m.input.bits,
        valid_rows != nullptr,
        {snapshots, nullptr, look_mask, steering, direction_validity, valid_rows, source_counts},
        result,
        shapes,
        shape_capacity);
  });
}

extern "C" curf_status curf_estimate_music_from_eigendecomposition(
    const DLTensor* eigenvalues,
    const DLTensor* eigenvectors,
    const DLTensor* steering,
    const DLTensor* directions,
    const DLTensor* direction_validity,
    const DLTensor* valid_rows,
    int32_t num_sources,
    const DLTensor* source_counts,
    const DLTensor* spectrum,
    const DLTensor* angles,
    const DLTensor* written_count,
    const DLTensor* overflow,
    const DLTensor* status,
    const DLTensor* row_count_status,
    double minimum_separation_rad,
    uint8_t partial_results,
    curf_angle_convention convention,
    cudaStream_t stream,
    curf_error* error) {
  return guard_call("curf_estimate_music_from_eigendecomposition", error, [&] {
    execute_music_angles(Source::eigenpairs,
                         eigenvalues,
                         eigenvectors,
                         nullptr,
                         steering,
                         directions,
                         direction_validity,
                         valid_rows,
                         num_sources,
                         source_counts,
                         spectrum,
                         angles,
                         written_count,
                         overflow,
                         status,
                         row_count_status,
                         minimum_separation_rad,
                         partial_results,
                         convention,
                         stream);
  });
}

extern "C" curf_status curf_estimate_music_from_covariance(const DLTensor* covariance,
                                                           const DLTensor* steering,
                                                           const DLTensor* directions,
                                                           const DLTensor* direction_validity,
                                                           const DLTensor* valid_rows,
                                                           int32_t num_sources,
                                                           const DLTensor* source_counts,
                                                           const DLTensor* spectrum,
                                                           const DLTensor* angles,
                                                           const DLTensor* written_count,
                                                           const DLTensor* overflow,
                                                           const DLTensor* status,
                                                           const DLTensor* row_count_status,
                                                           double minimum_separation_rad,
                                                           uint8_t partial_results,
                                                           curf_angle_convention convention,
                                                           cudaStream_t stream,
                                                           curf_error* error) {
  return guard_call("curf_estimate_music_from_covariance", error, [&] {
    execute_music_angles(Source::covariance,
                         covariance,
                         nullptr,
                         nullptr,
                         steering,
                         directions,
                         direction_validity,
                         valid_rows,
                         num_sources,
                         source_counts,
                         spectrum,
                         angles,
                         written_count,
                         overflow,
                         status,
                         row_count_status,
                         minimum_separation_rad,
                         partial_results,
                         convention,
                         stream);
  });
}

extern "C" curf_status curf_estimate_music_from_snapshots(const DLTensor* snapshots,
                                                          const DLTensor* look_mask,
                                                          const DLTensor* steering,
                                                          const DLTensor* directions,
                                                          const DLTensor* direction_validity,
                                                          const DLTensor* valid_rows,
                                                          int32_t num_sources,
                                                          const DLTensor* source_counts,
                                                          const DLTensor* spectrum,
                                                          const DLTensor* angles,
                                                          const DLTensor* written_count,
                                                          const DLTensor* overflow,
                                                          const DLTensor* status,
                                                          const DLTensor* row_count_status,
                                                          double minimum_separation_rad,
                                                          uint8_t partial_results,
                                                          curf_angle_convention convention,
                                                          cudaStream_t stream,
                                                          curf_error* error) {
  return guard_call("curf_estimate_music_from_snapshots", error, [&] {
    execute_music_angles(Source::snapshots,
                         snapshots,
                         nullptr,
                         look_mask,
                         steering,
                         directions,
                         direction_validity,
                         valid_rows,
                         num_sources,
                         source_counts,
                         spectrum,
                         angles,
                         written_count,
                         overflow,
                         status,
                         row_count_status,
                         minimum_separation_rad,
                         partial_results,
                         convention,
                         stream);
  });
}

extern "C" curf_status curf_estimate_music_from_eigendecomposition_requirements(
    const DLTensor* eigenvalues,
    const DLTensor* eigenvectors,
    const DLTensor* steering,
    const DLTensor* directions,
    const DLTensor* direction_validity,
    const DLTensor* valid_rows,
    int32_t num_sources,
    const DLTensor* source_counts,
    double minimum_separation_rad,
    uint8_t partial_results,
    curf_angle_convention convention,
    int64_t angle_capacity,
    curf_tensor_requirements* spectrum_result,
    curf_angle_selection_requirements* result,
    int64_t* shapes,
    uint64_t shape_capacity,
    curf_error* error) {
  return guard_call("curf_estimate_music_from_eigendecomposition_requirements", error, [&] {
    validate_selection_controls(minimum_separation_rad, partial_results, convention, 0);
    const auto m = music_shape(Source::eigenpairs,
                               eigenvalues,
                               eigenvectors,
                               nullptr,
                               steering,
                               direction_validity,
                               valid_rows,
                               num_sources,
                               source_counts,
                               false);
    (void)role(directions, Shape{m.directions, 3}, kDLFloat, m.input.bits, false);
    angle_requirements(m.input.batch,
                       m.input.bits,
                       valid_rows != nullptr,
                       {eigenvalues,
                        eigenvectors,
                        steering,
                        directions,
                        direction_validity,
                        valid_rows,
                        source_counts},
                       angle_capacity,
                       result,
                       shapes,
                       shape_capacity,
                       spectrum_result,
                       &m.shape);
  });
}

extern "C" curf_status curf_estimate_music_from_covariance_requirements(
    const DLTensor* covariance,
    const DLTensor* steering,
    const DLTensor* directions,
    const DLTensor* direction_validity,
    const DLTensor* valid_rows,
    int32_t num_sources,
    const DLTensor* source_counts,
    double minimum_separation_rad,
    uint8_t partial_results,
    curf_angle_convention convention,
    int64_t angle_capacity,
    curf_tensor_requirements* spectrum_result,
    curf_angle_selection_requirements* result,
    int64_t* shapes,
    uint64_t shape_capacity,
    curf_error* error) {
  return guard_call("curf_estimate_music_from_covariance_requirements", error, [&] {
    validate_selection_controls(minimum_separation_rad, partial_results, convention, 0);
    const auto m = music_shape(Source::covariance,
                               covariance,
                               nullptr,
                               nullptr,
                               steering,
                               direction_validity,
                               valid_rows,
                               num_sources,
                               source_counts,
                               false);
    (void)role(directions, Shape{m.directions, 3}, kDLFloat, m.input.bits, false);
    angle_requirements(
        m.input.batch,
        m.input.bits,
        valid_rows != nullptr,
        {covariance, steering, directions, direction_validity, valid_rows, source_counts},
        angle_capacity,
        result,
        shapes,
        shape_capacity,
        spectrum_result,
        &m.shape);
  });
}

extern "C" curf_status curf_estimate_music_from_snapshots_requirements(
    const DLTensor* snapshots,
    const DLTensor* look_mask,
    const DLTensor* steering,
    const DLTensor* directions,
    const DLTensor* direction_validity,
    const DLTensor* valid_rows,
    int32_t num_sources,
    const DLTensor* source_counts,
    double minimum_separation_rad,
    uint8_t partial_results,
    curf_angle_convention convention,
    int64_t angle_capacity,
    curf_tensor_requirements* spectrum_result,
    curf_angle_selection_requirements* result,
    int64_t* shapes,
    uint64_t shape_capacity,
    curf_error* error) {
  return guard_call("curf_estimate_music_from_snapshots_requirements", error, [&] {
    validate_selection_controls(minimum_separation_rad, partial_results, convention, 0);
    const auto m = music_shape(Source::snapshots,
                               snapshots,
                               nullptr,
                               look_mask,
                               steering,
                               direction_validity,
                               valid_rows,
                               num_sources,
                               source_counts,
                               false);
    (void)role(directions, Shape{m.directions, 3}, kDLFloat, m.input.bits, false);
    angle_requirements(
        m.input.batch,
        m.input.bits,
        valid_rows != nullptr,
        {snapshots, look_mask, steering, directions, direction_validity, valid_rows, source_counts},
        angle_capacity,
        result,
        shapes,
        shape_capacity,
        spectrum_result,
        &m.shape);
  });
}
