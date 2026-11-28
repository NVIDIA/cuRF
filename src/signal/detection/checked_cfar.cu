// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cmath>
#include <limits>
#include <type_traits>

#include "cfar_calibration.cuh"
#include "cfar_training.cuh"
#include "common/processing/c_api_guard.hpp"
#include "selection.cuh"

namespace curf::detail::detection {
  namespace {
    struct PowerGrid {
      RuntimeLayout power;
      Grid layout;
      int axis;
    };

    void move_axis(RuntimeLayout& layout, int axis, int dimensions) {
      if (dimensions == 2) return;
      std::rotate(layout.shape.begin() + axis, layout.shape.begin() + axis + 1, layout.shape.end());
      if (!layout.strides.empty())
        std::rotate(layout.strides.begin() + axis,
                    layout.strides.begin() + axis + 1,
                    layout.strides.end());
    }

    PowerGrid power_grid(const DLTensor* power, int dimensions, int axis, bool execution) {
      const int bits = real_bits(power);
      auto input = runtime_layout(power, kDLFloat, bits, execution);
      if (dimensions == 1 && axis < 0) axis += power->ndim;
      if ((dimensions != 1 && dimensions != 2) ||
          input.shape.size() < static_cast<std::size_t>(dimensions) ||
          (dimensions == 2 ? axis != -1 : axis < 0 || axis >= power->ndim))
        throw std::invalid_argument("CFAR dimensionality or test axis does not match input");
      move_axis(input, axis, dimensions);
      auto layout = grid(input.shape, dimensions);
      return {std::move(input), std::move(layout), axis};
    }

    struct Coefficients {
      Stencil stencil;
      const double* alpha;
    };

    void check_extents(const curf_cfar_stencil& stencil, const Shape& extents) {
      for (std::size_t axis = 0; axis < extents.size(); ++axis)
        if (stencil.extent[axis] != extents[axis])
          throw std::invalid_argument("CFAR input extent disagrees with calibration");
    }

    Coefficients coefficients(const curf_cfar_calibration* resource) {
      if (!resource) throw std::invalid_argument("CFAR calibration is required");
      CUcontext current = nullptr;
      driver_check(driver::context_current(&current));
      if (resource->context != current)
        throw std::invalid_argument("CFAR calibration belongs to a different CUDA context");
      return {resource->stencil, resource->device_coefficients};
    }

    struct TestLocation {
      std::int64_t base, row_stride, column_stride;
      int row, column;
    };

    template <typename T>
    struct Result {
      T threshold, noise, margin;
      std::uint32_t status;
      bool detected;
    };

    template <typename T>
    __device__ Result<T> invalid(std::uint32_t status) {
      const T nan = static_cast<T>(CUDART_NAN);
      return {nan, nan, nan, status, false};
    }

    template <typename T>
    __device__ Result<T> compare(T cut, T threshold, T noise) {
      const bool detected = cut > threshold;
      const T margin = threshold > 0 ? cut / threshold : detected ? static_cast<T>(CUDART_INF) : 0;
      return {threshold, noise, margin, 0, detected};
    }

    struct ThresholdSource {
      RuntimeIndex map;
      double scalar;
    };

    template <typename T>
    __device__ Result<T> test_supplied(const ThresholdSource& source, std::int64_t index, T cut) {
      if (!isfinite(cut) || cut < 0) return invalid<T>(CURF_CFAR_INVALID_POWER);
      const T threshold =
          source.map.data ? read<T>(source.map, index) : static_cast<T>(source.scalar);
      if (!isfinite(threshold) || threshold < 0) return invalid<T>(CURF_CFAR_INVALID_THRESHOLD);
      return compare(cut, threshold, static_cast<T>(CUDART_NAN));
    }

    template <typename T, int OsCapacity>
    __device__ Result<T> test(const RuntimeIndex& values,
                              const Coefficients& calibration,
                              const TestLocation& location,
                              T cut) {
      if (!isfinite(cut) || cut < 0) return invalid<T>(CURF_CFAR_INVALID_POWER);
      const auto& stencil = calibration.stencil;
      const auto& spec = stencil.spec;
      const bool circular = spec.boundary == CURF_CFAR_CIRCULAR;
      const int y_extent = static_cast<int>(spec.extent[0]);
      const int x_extent = spec.dimensions == 1 ? 1 : static_cast<int>(spec.extent[1]);
      const int y = location.row;
      const int x = location.column;
      const TrainingRing ring{
          training_axis(y, y_extent, static_cast<int>(spec.guard[0]), stencil.half(0), circular),
          training_axis(x, x_extent, static_cast<int>(spec.guard[1]), stencil.half(1))};
      const auto sample = [&](int row, int column) {
        return read<T>(values,
                       location.base + row * location.row_stride + column * location.column_stride);
      };
      int count = 0;
      double local = 0;
      if (spec.method == CURF_CFAR_CA) {
        const CaTraining training = ca_training<true>(ring, sample);
        if (!training.valid) return invalid<T>(CURF_CFAR_INVALID_POWER);
        count = training.count;
        local = training.power;
      } else {
        T samples[OsCapacity ? OsCapacity : 1];
        int side_counts[4]{};
        double side_means[4]{};
        const bool valid = visit_training(ring, [&](int row, int column, int dy, int dx) {
          const T value = sample(row, column);
          if (!isfinite(value) || value < 0) return false;
          if constexpr (OsCapacity > 0) {
            samples[count++] = value;
          } else {
            if (dy) {
              const int side = dy > 0;
              update_mean(value, side_means[side], side_counts[side]);
            }
            if (dx) {
              const int side = 2 + (dx > 0);
              update_mean(value, side_means[side], side_counts[side]);
            }
            ++count;
          }
          return true;
        });
        if (!valid) return invalid<T>(CURF_CFAR_INVALID_POWER);
        if (count) {
          if constexpr (OsCapacity > 0)
            local = order_statistic(samples, count, min(static_cast<int>(spec.os_rank), count - 1));
          else
            local = goso_statistic(side_means, side_counts, spec.method == CURF_CFAR_GO);
        }
      }
      if (!count) return invalid<T>(CURF_CFAR_NO_REFERENCES);

      const double alpha = calibration.alpha[stencil.index(y, x, count)];
      const T threshold = static_cast<T>(alpha * local);
      const T noise = static_cast<T>(local);
      if (!isfinite(threshold) || (threshold == 0 && local > 0))
        return invalid<T>(CURF_CFAR_UNREPRESENTABLE);
      return compare(cut, threshold, noise);
    }

    template <typename T, int OsCapacity>
    __device__ Result<T> evaluate(const RuntimeIndex& values,
                                  const Coefficients& calibration,
                                  const TestLocation& location,
                                  T cut) {
      if constexpr (OsCapacity > 0) {
        if (calibration.stencil.spec.method == CURF_CFAR_OS)
          return test<T, OsCapacity>(values, calibration, location, cut);
      }
      return test<T, 0>(values, calibration, location, cut);
    }

    struct Evaluation {
      RuntimeIndex power, thresholds, noise, margin, cell_status, status;
      Coefficients first, second;
      std::uint8_t* mask;
      std::int64_t cells, count, columns;
      int dimensions;
    };

    template <typename T, bool Cascade, int OsCapacity, typename Threshold>
    __global__ void evaluate_grid(Evaluation op, Threshold supplied) {
      for (std::int64_t index = blockIdx.x * blockDim.x + threadIdx.x; index < op.count;
           index += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const auto cell = index % op.cells;
        const auto item = index / op.cells;
        const auto base = item * op.cells;
        const T cut = read<T>(op.power, index);
        const int row = static_cast<int>(cell / op.columns);
        const int column = static_cast<int>(cell % op.columns);
        Result<T> first;
        // A directional pass treats its active coordinate as the first stencil axis.
        if constexpr (Cascade)
          first = evaluate<T, OsCapacity>(op.power,
                                          op.first,
                                          {base + row * op.columns, 1, 0, column, 0},
                                          cut);
        else if constexpr (std::is_same_v<Threshold, ThresholdSource>)
          first = test_supplied(supplied, index, cut);
        else
          first =
              evaluate<T, OsCapacity>(op.power, op.first, {base, op.columns, 1, row, column}, cut);

        bool detected = first.detected;
        std::uint32_t status = first.status;
        if constexpr (Cascade) {
          if (detected) {
            const auto second = evaluate<T, OsCapacity>(op.power,
                                                        op.second,
                                                        {base + column, op.columns, 0, row, 0},
                                                        cut);
            status |= second.status;
            detected = second.detected;
          }
        } else {
          if (op.thresholds.data) write<T>(op.thresholds, index, first.threshold);
          if (op.noise.data) write<T>(op.noise, index, first.noise);
          if (op.margin.data) write<T>(op.margin, index, first.margin);
          if (op.cell_status.data) write<std::uint32_t>(op.cell_status, index, status);
        }
        if (op.mask) op.mask[index] = detected;
        if (op.status.data) flag(op.status, item, status);
      }
    }

    struct SparseDiagnostics {
      RuntimeIndex coordinates, count, outputs[4];
      std::int64_t rows, capacity;
    };

    template <typename T, bool Cascade, int OsCapacity, typename Threshold>
    __global__ void selected_diagnostics(Evaluation op,
                                         SparseDiagnostics sparse,
                                         Threshold supplied) {
      for (std::int64_t index = blockIdx.x * blockDim.x + threadIdx.x; index < sparse.rows;
           index += gridDim.x * blockDim.x) {
        const std::int64_t item = index / sparse.capacity;
        T values[4]{static_cast<T>(CUDART_NAN),
                    static_cast<T>(CUDART_NAN),
                    static_cast<T>(CUDART_NAN),
                    static_cast<T>(CUDART_NAN)};
        if (index % sparse.capacity < read<std::int64_t>(sparse.count, item)) {
          const std::int64_t base = item * op.cells;
          const int dims = op.dimensions;
          const std::int64_t row = read<std::int64_t>(sparse.coordinates, index * dims);
          const std::int64_t column =
              dims == 2 ? read<std::int64_t>(sparse.coordinates, index * dims + 1) : 0;
          const std::int64_t cell = base + row * op.columns + column;
          // Supplied thresholds support 64-bit extents. Only the calibrated
          // stencil positions can be narrowed, after host extent validation.
          if constexpr (Cascade) {
            const auto& [range_thresholds, range_noise, doppler_thresholds, doppler_noise] =
                sparse.outputs;
            auto& [range_threshold, range_statistic, doppler_threshold, doppler_statistic] = values;
            const T cut = read<T>(op.power, cell);
            if (range_thresholds.data || range_noise.data) {
              const auto term = evaluate<T, OsCapacity>(
                  op.power,
                  op.first,
                  {base + row * op.columns, 1, 0, static_cast<int>(column), 0},
                  cut);
              range_threshold = term.threshold;
              range_statistic = term.noise;
            }
            if (doppler_thresholds.data || doppler_noise.data) {
              const auto term =
                  evaluate<T, OsCapacity>(op.power,
                                          op.second,
                                          {base + column, op.columns, 0, static_cast<int>(row), 0},
                                          cut);
              doppler_threshold = term.threshold;
              doppler_statistic = term.noise;
            }
          } else {
            const auto& [thresholds, noise, margin, unused] = sparse.outputs;
            auto& [selected_threshold, selected_noise, selected_margin, unused_value] = values;
            const bool recompute = (thresholds.data && !op.thresholds.data) ||
                                   (noise.data && !op.noise.data) ||
                                   (margin.data && !op.margin.data);
            Result<T> term{};
            if (recompute) {
              const T cut = read<T>(op.power, cell);
              if constexpr (std::is_same_v<Threshold, ThresholdSource>)
                term = test_supplied(supplied, cell, cut);
              else
                term = evaluate<T, OsCapacity>(
                    op.power,
                    op.first,
                    {base, op.columns, 1, static_cast<int>(row), static_cast<int>(column)},
                    cut);
            }
            if (thresholds.data)
              selected_threshold =
                  op.thresholds.data ? read<T>(op.thresholds, cell) : term.threshold;
            if (noise.data) selected_noise = op.noise.data ? read<T>(op.noise, cell) : term.noise;
            if (margin.data)
              selected_margin = op.margin.data ? read<T>(op.margin, cell) : term.margin;
          }
        }
        for (int i = 0; i < 4; ++i)
          if (sparse.outputs[i].data) write<T>(sparse.outputs[i], index, values[i]);
      }
    }

    int os_references(const Coefficients& coefficients) {
      return coefficients.stencil.spec.method == CURF_CFAR_OS
                 ? std::max(1, coefficients.stencil.maximum_references)
                 : 0;
    }

    template <typename Launch>
    void dispatch_evaluation(int bits,
                             bool cascade,
                             int os_capacity,
                             const ThresholdSource* supplied,
                             Launch launch) {
      if (supplied) {
        if (bits == 32)
          launch.template operator()<float, false, 0>(*supplied);
        else
          launch.template operator()<double, false, 0>(*supplied);
        return;
      }
      const auto precision = [&]<typename T, bool Cascade>() {
        if (!os_capacity)
          launch.template operator()<T, Cascade, 0>(nullptr);
        else if (os_capacity <= 32)
          launch.template operator()<T, Cascade, 32>(nullptr);
        else if (os_capacity <= 128)
          launch.template operator()<T, Cascade, 128>(nullptr);
        else
          launch.template operator()<T, Cascade, max_os_references>(nullptr);
      };
      if (bits == 32 && cascade)
        precision.template operator()<float, true>();
      else if (bits == 32)
        precision.template operator()<float, false>();
      else if (cascade)
        precision.template operator()<double, true>();
      else
        precision.template operator()<double, false>();
    }

    struct DenseOutputs {
      const DLTensor* threshold = nullptr;
      const DLTensor* noise = nullptr;
      const DLTensor* margin = nullptr;
      const DLTensor* cell_status = nullptr;
    };

    struct SparseOutputs {
      const DLTensor* coordinates = nullptr;
      const DLTensor* written = nullptr;
      const DLTensor* overflow = nullptr;
      const DLTensor* diagnostics[4]{};
    };

    struct SuppliedThreshold {
      const DLTensor* map;
      double scalar;
      int dimensions;
    };

    // Validate every borrowed output before launching any kernels.
    void run(const DLTensor* power,
             const curf_cfar_calibration* first,
             const curf_cfar_calibration* second,
             int axis,
             DenseOutputs dense,
             const SparseOutputs& sparse_outputs,
             const DLTensor* status,
             const std::int64_t* peak_radii,
             std::uint32_t ordering,
             std::uint32_t partial,
             cudaStream_t stream,
             bool validate_only = false,
             const SuppliedThreshold* supplied = nullptr) {
      const auto [thresholds, noise, margin, cell_status] = dense;
      const auto& [coords, written_count, overflow, diagnostics] = sparse_outputs;
      const auto& [sparse_thresholds, sparse_noise, third_diagnostic, fourth_diagnostic] =
          diagnostics;
      if (!first && !supplied) throw std::invalid_argument("CFAR calibration is required");
      const bool cascade = second != nullptr;
      if (cascade && (first->stencil.spec.dimensions != 1 || second->stencil.spec.dimensions != 1 ||
                      first->info.independent_looks != second->info.independent_looks))
        throw std::invalid_argument("Cascade requires compatible 1D power models");
      const int dimensions = supplied  ? supplied->dimensions
                             : cascade ? 2
                                       : first->stencil.spec.dimensions;
      const int bits = real_bits(power);
      auto grid_input = power_grid(power, dimensions, axis, true);
      const auto& layout = grid_input.layout;
      const auto count = grid_input.power.count;
      const Shape input_shape(power->shape, power->shape + power->ndim);
      RuntimeLayout threshold_input;
      if (supplied) {
        if (supplied->map) {
          threshold_input = role(supplied->map, kDLFloat, bits, input_shape);
          move_axis(threshold_input, grid_input.axis, dimensions);
        } else {
          const double value = supplied->scalar;
          if (!std::isfinite(value) || value < 0 ||
              (bits == 32 && (value > std::numeric_limits<float>::max() ||
                              (value > 0 && static_cast<float>(value) == 0))))
            throw std::invalid_argument(
                "CFAR scalar threshold must be finite, nonnegative and representable in the power "
                "dtype");
        }
      }
      auto threshold_output = optional(thresholds, kDLFloat, bits, input_shape);
      auto noise_output = optional(noise, kDLFloat, bits, input_shape);
      auto margin_output = optional(margin, kDLFloat, bits, input_shape);
      auto cell_output = optional(cell_status, kDLUInt, 32, input_shape);
      auto status_output = optional(status, kDLUInt, 32, layout.batch);
      for (auto* dense : {&threshold_output, &noise_output, &margin_output, &cell_output})
        if (!dense->shape.empty()) move_axis(*dense, grid_input.axis, dimensions);

      Coordinates sparse{};
      RuntimeLayout sparse_arrays[4];
      Neighborhood peak_window;
      check_selection(ordering, partial);
      if (coords) {
        sparse = coordinates(layout, coords, written_count, overflow, status);
        check_ranked_selection(layout, sparse, ordering);
        sparse_arrays[0] = optional(sparse_thresholds, kDLFloat, bits, sparse.rows);
        sparse_arrays[1] = optional(sparse_noise, kDLFloat, bits, sparse.rows);
        sparse_arrays[2] = optional(third_diagnostic, kDLFloat, bits, sparse.rows);
        sparse_arrays[3] = optional(fourth_diagnostic, kDLFloat, bits, sparse.rows);
        if (peak_radii) {
          const std::int32_t trailing = static_cast<std::int32_t>(layout.batch.size());
          const std::int32_t axes[]{trailing, trailing + 1};
          peak_window = neighborhood(grid_input.power.shape, axes, peak_radii, dimensions);
        }
      } else if (written_count || overflow || sparse_thresholds || sparse_noise ||
                 third_diagnostic || fourth_diagnostic || peak_radii ||
                 (!thresholds && !noise && !margin && !cell_status && !status)) {
        throw std::invalid_argument("CFAR output roles are incomplete");
      }

      disjoint({&grid_input.power, &threshold_input},
               {&threshold_output,
                &noise_output,
                &margin_output,
                &cell_output,
                &status_output,
                &sparse.coordinates,
                &sparse.count,
                &sparse.overflow,
                &sparse_arrays[0],
                &sparse_arrays[1],
                &sparse_arrays[2],
                &sparse_arrays[3]});
      if (first)
        check_extents(first->stencil.spec, cascade ? Shape{layout.extents[1]} : layout.extents);
      if (cascade) check_extents(second->stencil.spec, {layout.extents[0]});
      if (validate_only) return;
      check_stream_context(stream);
      const auto alpha = first ? coefficients(first) : Coefficients{};
      const auto beta = cascade ? coefficients(second) : Coefficients{};
      const ThresholdSource source{runtime_index(threshold_input), supplied ? supplied->scalar : 0};

      Scratch mask(coords ? count : 0, stream);
      Scratch peak_mask(peak_radii ? count : 0, stream);
      Evaluation args{runtime_index(grid_input.power),
                      runtime_index(threshold_output),
                      runtime_index(noise_output),
                      runtime_index(margin_output),
                      runtime_index(cell_output),
                      runtime_index(status_output),
                      alpha,
                      beta,
                      mask.as<std::uint8_t>(),
                      layout.cells,
                      count,
                      dimensions == 1 ? 1 : layout.extents[1],
                      dimensions};
      const int os_capacity = std::max(os_references(alpha), os_references(beta));
      initialize_status(args.status, layout.items, stream);
      if (count) {
        dispatch_evaluation(bits,
                            cascade,
                            os_capacity,
                            supplied ? &source : nullptr,
                            [&]<typename T, bool Cascade, int Capacity>(auto threshold) {
                              evaluate_grid<T, Cascade, Capacity>
                                  <<<blocks(count), threads, 0, stream>>>(args, threshold);
                            });
        cuda_check(cudaGetLastError());
      }
      if (coords) {
        auto selected = linear(mask.as<std::uint8_t>(), count);
        if (peak_radii && count) {
          const auto peaks_view = linear(peak_mask.as<std::uint8_t>(), count);
          peaks(bits, args.power, selected, peaks_view, count, peak_window, stream);
          selected = peaks_view;
        }
        compact(bits, selected, args.power, layout, sparse, ordering, partial, stream);
        SparseDiagnostics diagnostic{runtime_index(sparse.coordinates),
                                     runtime_index(sparse.count),
                                     {},
                                     elements(sparse.rows),
                                     sparse.capacity};
        bool requested = false;
        for (int i = 0; i < 4; ++i) {
          diagnostic.outputs[i] = runtime_index(sparse_arrays[i]);
          requested |= diagnostic.outputs[i].data != nullptr;
        }
        if (requested && diagnostic.rows) {
          dispatch_evaluation(
              bits,
              cascade,
              os_capacity,
              supplied ? &source : nullptr,
              [&]<typename T, bool Cascade, int Capacity>(auto threshold) {
                selected_diagnostics<T, Cascade, Capacity>
                    <<<blocks(diagnostic.rows), threads, 0, stream>>>(args, diagnostic, threshold);
              });
          cuda_check(cudaGetLastError());
        }
      }
      peak_mask.close();
      mask.close();
    }
  }  // namespace
}  // namespace curf::detail::detection

using namespace curf::detail;
using namespace curf::detail::detection;

extern "C" curf_status curf_cfar_requirements_query(const DLTensor* power,
                                                    std::uint32_t dimensions,
                                                    std::int32_t axis,
                                                    std::int64_t capacity,
                                                    curf_cfar_requirements* output,
                                                    std::int64_t* shapes,
                                                    std::uint64_t shape_capacity,
                                                    curf_error* error) {
  return guard_call("curf_cfar_requirements_query", error, [&] {
    const auto input = power_grid(power, dimensions, axis, false);
    const Shape dense(power->shape, power->shape + power->ndim);
    Shape rows = input.layout.batch;
    rows.push_back(capacity);
    Shape coords = rows;
    coords.push_back(dimensions);
    const curf_cfar_requirements result{requirement(dense, kDLFloat, power->dtype.bits),
                                        requirement(dense, kDLUInt, 32),
                                        requirement(coords, kDLInt, 64),
                                        requirement(input.layout.batch, kDLInt, 64),
                                        requirement(input.layout.batch, kDLUInt, 8),
                                        requirement(input.layout.batch, kDLUInt, 32),
                                        requirement(rows, kDLFloat, power->dtype.bits)};
    publish_shapes(output,
                   sizeof(result),
                   power,
                   {&dense, &coords, &input.layout.batch, &rows},
                   shapes,
                   shape_capacity);
    *output = result;
  });
}

extern "C" curf_status curf_cfar(const DLTensor* power,
                                 const curf_cfar_calibration* calibration,
                                 std::int32_t axis,
                                 const DLTensor* thresholds,
                                 const DLTensor* noise,
                                 const DLTensor* margin,
                                 const DLTensor* cell_status,
                                 const DLTensor* coordinates,
                                 const DLTensor* written_count,
                                 const DLTensor* overflow,
                                 const DLTensor* status,
                                 const DLTensor* sparse_thresholds,
                                 const DLTensor* sparse_noise,
                                 const DLTensor* sparse_margin,
                                 const std::int64_t* peak_radii,
                                 std::uint32_t ordering,
                                 std::uint32_t partial,
                                 cudaStream_t stream,
                                 curf_error* error) {
  return guard_call("curf_cfar", error, [&] {
    run(power,
        calibration,
        nullptr,
        axis,
        {thresholds, noise, margin, cell_status},
        {coordinates,
         written_count,
         overflow,
         {sparse_thresholds, sparse_noise, sparse_margin, nullptr}},
        status,
        peak_radii,
        ordering,
        partial,
        stream);
  });
}

extern "C" curf_status curf_cfar_with_threshold(const DLTensor* power,
                                                double scalar_threshold,
                                                const DLTensor* threshold_map,
                                                std::uint32_t dimensions,
                                                std::int32_t axis,
                                                const DLTensor* thresholds,
                                                const DLTensor* margin,
                                                const DLTensor* cell_status,
                                                const DLTensor* coordinates,
                                                const DLTensor* written_count,
                                                const DLTensor* overflow,
                                                const DLTensor* status,
                                                const DLTensor* sparse_thresholds,
                                                const DLTensor* sparse_margin,
                                                const std::int64_t* peak_radii,
                                                std::uint32_t ordering,
                                                std::uint32_t partial,
                                                cudaStream_t stream,
                                                curf_error* error) {
  return guard_call("curf_cfar_with_threshold", error, [&] {
    if (dimensions != 1 && dimensions != 2)
      throw std::invalid_argument("CFAR test dimensionality must be 1 or 2");
    const SuppliedThreshold supplied{threshold_map, scalar_threshold, static_cast<int>(dimensions)};
    run(power,
        nullptr,
        nullptr,
        axis,
        {thresholds, nullptr, margin, cell_status},
        {coordinates,
         written_count,
         overflow,
         {sparse_thresholds, nullptr, sparse_margin, nullptr}},
        status,
        peak_radii,
        ordering,
        partial,
        stream,
        false,
        &supplied);
  });
}

extern "C" curf_status curf_cfar_calibrated(const DLTensor* power,
                                            const curf_cfar_stencil* stencil,
                                            std::int64_t looks,
                                            double pfa,
                                            double relative_error,
                                            double confidence,
                                            std::uint64_t trials,
                                            std::uint64_t seed,
                                            std::int32_t axis,
                                            const DLTensor* thresholds,
                                            const DLTensor* noise,
                                            const DLTensor* margin,
                                            const DLTensor* cell_status,
                                            const DLTensor* coordinates,
                                            const DLTensor* written_count,
                                            const DLTensor* overflow,
                                            const DLTensor* status,
                                            const DLTensor* sparse_thresholds,
                                            const DLTensor* sparse_noise,
                                            const DLTensor* sparse_margin,
                                            const std::int64_t* peak_radii,
                                            std::uint32_t ordering,
                                            std::uint32_t partial,
                                            cudaStream_t stream,
                                            curf_error* error) {
  const auto valid = guard_call("curf_cfar_calibrated", error, [&] {
    if (!stencil) throw std::invalid_argument("CFAR stencil is required");
    curf_cfar_calibration description{};
    description.stencil.spec = *stencil;
    run(power,
        &description,
        nullptr,
        axis,
        {thresholds, noise, margin, cell_status},
        {coordinates,
         written_count,
         overflow,
         {sparse_thresholds, sparse_noise, sparse_margin, nullptr}},
        status,
        peak_radii,
        ordering,
        partial,
        stream,
        true);
  });
  if (valid != CURF_SUCCESS) return valid;
  curf_cfar_calibration* calibration = nullptr;
  curf_status result = curf_cfar_prepare(stencil,
                                         looks,
                                         pfa,
                                         relative_error,
                                         confidence,
                                         trials,
                                         seed,
                                         stream,
                                         &calibration,
                                         error);
  if (result != CURF_SUCCESS) return result;
  result = guard_call("curf_cfar_calibrated", error, [&] {
    try {
      run(power,
          calibration,
          nullptr,
          axis,
          {thresholds, noise, margin, cell_status},
          {coordinates,
           written_count,
           overflow,
           {sparse_thresholds, sparse_noise, sparse_margin, nullptr}},
          status,
          peak_radii,
          ordering,
          partial,
          stream);
    } catch (...) {
      static_cast<void>(cudaStreamSynchronize(stream));
      throw;
    }
    cuda_check(cudaStreamSynchronize(stream));
  });
  const curf_status cleanup =
      curf_cfar_destroy(calibration, result == CURF_SUCCESS ? error : nullptr);
  return result == CURF_SUCCESS ? cleanup : result;
}

extern "C" curf_status curf_cfar_cascade(const DLTensor* power,
                                         const curf_cfar_calibration* range,
                                         const curf_cfar_calibration* doppler,
                                         const DLTensor* coordinates,
                                         const DLTensor* written_count,
                                         const DLTensor* overflow,
                                         const DLTensor* status,
                                         const DLTensor* range_thresholds,
                                         const DLTensor* range_noise,
                                         const DLTensor* doppler_thresholds,
                                         const DLTensor* doppler_noise,
                                         const std::int64_t* peak_radii,
                                         std::uint32_t ordering,
                                         std::uint32_t partial,
                                         cudaStream_t stream,
                                         curf_error* error) {
  return guard_call("curf_cfar_cascade", error, [&] {
    if (!doppler || !coordinates)
      throw std::invalid_argument("Cascade calibration and outputs are required");
    run(power,
        range,
        doppler,
        -1,
        {},
        {coordinates,
         written_count,
         overflow,
         {range_thresholds, range_noise, doppler_thresholds, doppler_noise}},
        status,
        peak_radii,
        ordering,
        partial,
        stream);
  });
}

extern "C" curf_status curf_cfar_cascade_calibrated(const DLTensor* power,
                                                    const curf_cfar_stencil* range,
                                                    const curf_cfar_stencil* doppler,
                                                    std::int64_t looks,
                                                    double range_pfa,
                                                    double doppler_pfa,
                                                    double relative_error,
                                                    double confidence,
                                                    std::uint64_t trials,
                                                    std::uint64_t seed,
                                                    const DLTensor* coordinates,
                                                    const DLTensor* written_count,
                                                    const DLTensor* overflow,
                                                    const DLTensor* status,
                                                    const DLTensor* range_thresholds,
                                                    const DLTensor* range_noise,
                                                    const DLTensor* doppler_thresholds,
                                                    const DLTensor* doppler_noise,
                                                    const std::int64_t* peak_radii,
                                                    std::uint32_t ordering,
                                                    std::uint32_t partial,
                                                    cudaStream_t stream,
                                                    curf_error* error) {
  const auto valid = guard_call("curf_cfar_cascade_calibrated", error, [&] {
    if (!range || !doppler || !coordinates)
      throw std::invalid_argument("Cascade stencils and outputs are required");
    curf_cfar_calibration range_spec{}, doppler_spec{};
    range_spec.stencil.spec = *range;
    doppler_spec.stencil.spec = *doppler;
    run(power,
        &range_spec,
        &doppler_spec,
        -1,
        {},
        {coordinates,
         written_count,
         overflow,
         {range_thresholds, range_noise, doppler_thresholds, doppler_noise}},
        status,
        peak_radii,
        ordering,
        partial,
        stream,
        true);
    curf_cfar_calibration_info plan{};
    curf_error diagnostic = CURF_ERROR_INIT;
    const auto planned = curf_cfar_plan(doppler,
                                        looks,
                                        doppler_pfa,
                                        relative_error,
                                        confidence,
                                        trials,
                                        seed ^ CURF_CFAR_DOPPLER_SEED_XOR,
                                        &plan,
                                        &diagnostic);
    if (planned != CURF_SUCCESS) throw curf::Error(planned, diagnostic);
  });
  if (valid != CURF_SUCCESS) return valid;

  curf_cfar_calibration* range_calibration = nullptr;
  curf_cfar_calibration* doppler_calibration = nullptr;
  auto result = curf_cfar_prepare(range,
                                  looks,
                                  range_pfa,
                                  relative_error,
                                  confidence,
                                  trials,
                                  seed,
                                  stream,
                                  &range_calibration,
                                  error);
  if (result != CURF_SUCCESS) return result;
  result = curf_cfar_prepare(doppler,
                             looks,
                             doppler_pfa,
                             relative_error,
                             confidence,
                             trials,
                             seed ^ CURF_CFAR_DOPPLER_SEED_XOR,
                             stream,
                             &doppler_calibration,
                             error);
  if (result == CURF_SUCCESS) {
    result = curf_cfar_cascade(power,
                               range_calibration,
                               doppler_calibration,
                               coordinates,
                               written_count,
                               overflow,
                               status,
                               range_thresholds,
                               range_noise,
                               doppler_thresholds,
                               doppler_noise,
                               peak_radii,
                               ordering,
                               partial,
                               stream,
                               error);
    if (result == CURF_SUCCESS)
      result = guard_call("curf_cfar_cascade_calibrated", error, [&] {
        cuda_check(cudaStreamSynchronize(stream));
      });
    else
      static_cast<void>(cudaStreamSynchronize(stream));
  }
  const auto doppler_cleanup =
      curf_cfar_destroy(doppler_calibration, result == CURF_SUCCESS ? error : nullptr);
  if (result == CURF_SUCCESS) result = doppler_cleanup;
  const auto range_cleanup =
      curf_cfar_destroy(range_calibration, result == CURF_SUCCESS ? error : nullptr);
  return result == CURF_SUCCESS ? range_cleanup : result;
}
