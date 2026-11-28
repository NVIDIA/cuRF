// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cuda/std/complex>
#include <cuda/std/limits>
#include <optional>

#include "array_math.hpp"
#include "common/processing/c_api_guard.hpp"
#include "common/processing/cuda_layout.hpp"
#include "common/processing/requirements.hpp"
#include "common/processing/resources.hpp"
#include "curf/signal/eigensystem.h"
#include "curf/signal/subspace.h"
#include "spatial_common.cuh"

namespace curf::detail::subspace {
  using Index = std::int64_t;
  using Shape = std::vector<Index>;
  using spatial::active_item;
  using spatial::blocks;
  using spatial::load;
  using spatial::store;
  using spatial::threads;
  constexpr int maximum_rank = kMaximumProcessingRank;
  enum class Source { snapshots, covariance, eigenpairs };

  inline RuntimeLayout layout(const DLTensor* tensor, int code, int bits, bool execution) {
    if (!tensor || tensor->ndim < 1 || tensor->ndim > maximum_rank)
      throw std::invalid_argument("Invalid subspace tensor rank");
    return runtime_layout(tensor, code, bits, execution);
  }

  inline RuntimeLayout role(const DLTensor* tensor,
                            std::span<const Index> shape,
                            int code,
                            int bits,
                            bool execution,
                            bool allow_length_one = false) {
    if (!tensor) throw std::invalid_argument("Required subspace tensor is missing");
    if (tensor->ndim > maximum_rank) throw std::invalid_argument("Invalid subspace tensor rank");
    return spatial::tensor_role(tensor, shape, code, bits, execution, allow_length_one);
  }

  using spatial::append_tensor_metadata;

  inline int component_bits(const DLTensor* tensor, bool complex) {
    if (!tensor || tensor->dtype.code != (complex ? kDLComplex : kDLFloat) ||
        (tensor->dtype.bits != (complex ? 64 : 32) && tensor->dtype.bits != (complex ? 128 : 64)))
      throw std::invalid_argument("Expected matching single or double precision tensors");
    return tensor->dtype.bits / (complex ? 2 : 1);
  }

  inline Shape with(Shape shape, std::initializer_list<Index> trailing) {
    shape.insert(shape.end(), trailing);
    return shape;
  }

  inline Index elements(std::span<const Index> shape) {
    const auto result = compact_storage_bytes(shape, 1);
    if (result > INT64_MAX) throw std::invalid_argument("Subspace tensor size overflows");
    return static_cast<Index>(result);
  }

  struct Batch {
    Shape items, collections;
    RuntimeLayout rows;
    Index count, capacity;
  };

  inline Batch batch(Shape shape, const DLTensor* active, bool execution) {
    Batch b{shape, std::move(shape), {}, 0, 0};
    b.count = elements(b.items);
    if (active) {
      if (b.collections.empty()) throw std::invalid_argument("Row counts require a row axis");
      b.capacity = b.collections.back();
      b.collections.pop_back();
      b.rows = role(active, b.collections, kDLInt, 64, execution, true);
    }
    return b;
  }

  inline RuntimeLayout row_output(const Batch& b, const DLTensor* active, const DLTensor* output) {
    if (bool(active) != bool(output))
      throw std::invalid_argument("Row counts and their status must be supplied together");
    return output ? role(output, b.collections, kDLUInt, 32, true, true) : RuntimeLayout{};
  }

  inline void validate_rows(const Batch& b, const RuntimeLayout& output, cudaStream_t stream) {
    spatial::validate_row_counts(b.rows, output, b.capacity, stream);
  }

  struct Requirement {
    DLDataType type;
    std::span<const Index> shape;
  };

  inline void publish(std::span<const Requirement> required,
                      curf_tensor_requirements* out,
                      std::uint64_t out_capacity,
                      Index* shapes,
                      std::uint64_t shape_capacity,
                      std::span<const MetadataRegion> borrowed) {
    std::size_t rank = 0;
    for (const auto& role : required) rank += role.shape.size();
    if (!out || out_capacity < required.size() || (shapes ? shape_capacity < rank : shape_capacity))
      throw std::invalid_argument("Invalid requirements destination or capacity");
    const std::array writable{metadata_region_for(std::span(out, required.size())),
                              metadata_region_for(std::span(shapes, shapes ? rank : 0))};
    check_spatial_metadata(writable, borrowed);
    std::vector<curf_tensor_requirements> records;
    for (const auto& req : required)
      records.push_back(spatial::compact_requirement(req.shape, req.type));
    if (shapes)
      for (const auto& req : required)
        shapes = std::copy(req.shape.begin(), req.shape.end(), shapes);
    std::copy(records.begin(), records.end(), out);
  }

  inline std::size_t bytes(std::initializer_list<Index> shape, std::size_t element) {
    const auto value = compact_storage_bytes(shape, element);
    if (value > INT64_MAX) throw std::invalid_argument("Subspace scratch size overflows");
    return value;
  }

  template <class T>
  using Complex = cuda::std::complex<T>;

  template <class T>
  __device__ bool finite(Complex<T> z) {
    return isfinite(z.real()) && isfinite(z.imag());
  }

  struct Input {
    Batch batch;
    RuntimeLayout primary, vectors, mask, counts;
    Index channels, looks;
    int bits;
  };

  inline Input describe(Source source,
                        const DLTensor* primary,
                        const DLTensor* vectors,
                        const DLTensor* mask,
                        const DLTensor* rows,
                        int32_t scalar,
                        const DLTensor* counts,
                        bool execution) {
    const bool eig = source == Source::eigenpairs;
    const int bits = component_bits(primary, !eig);
    auto data = layout(primary, eig ? kDLFloat : kDLComplex, eig ? bits : 2 * bits, execution);
    const std::size_t trailing = eig ? 1 : 2;
    if (data.shape.size() < trailing)
      throw std::invalid_argument("Subspace input rank is too small");
    const auto channels = data.shape[data.shape.size() - trailing];
    const auto looks = source == Source::snapshots ? data.shape.back() : 0;
    if (channels <= 0 || (source == Source::covariance && data.shape.back() != channels) ||
        (source == Source::snapshots && looks <= 0))
      throw std::invalid_argument("Invalid covariance or snapshot payload shape");
    if (!counts && (scalar < 0 || scalar >= channels))
      throw std::invalid_argument("Scalar source count must be smaller than channel count");
    auto b = batch({data.shape.begin(), data.shape.end() - trailing}, rows, execution);
    auto e =
        eig ? role(vectors, with(b.items, {channels, channels}), kDLComplex, 2 * bits, execution)
            : RuntimeLayout{};
    auto m = mask ? role(mask,
                         with(b.items, {looks}),
                         mask->dtype.code == kDLBool ? kDLBool : kDLUInt,
                         8,
                         execution)
                  : RuntimeLayout{};
    auto d = counts ? role(counts, b.items, kDLInt, 32, execution) : RuntimeLayout{};
    return {std::move(b),
            std::move(data),
            std::move(e),
            std::move(m),
            std::move(d),
            channels,
            looks,
            bits};
  }

  struct Models {
    RuntimeIndex rows, counts, status;
    Index items, capacity, channels;
    int32_t scalar;
  };

  __device__ inline int32_t source_count(const Models& model, Index i) {
    return model.counts.data ? load<int32_t>(model.counts, i) : model.scalar;
  }

  __global__ inline void initialize(const __grid_constant__ Models model) {
    for (Index i = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x; i < model.items;
         i += static_cast<Index>(gridDim.x) * blockDim.x) {
      uint32_t status = CURF_SUBSPACE_INACTIVE_ROW;
      if (active_item(model.rows, i, model.capacity)) {
        const auto d = source_count(model, i);
        status = d < 0 || d >= model.channels ? CURF_SUBSPACE_INVALID_SOURCE_COUNT
                                              : CURF_SUBSPACE_SUCCESS;
      }
      store(model.status, i, status);
    }
  }

  inline void initialize(const Models& model, cudaStream_t stream) {
    initialize<<<blocks(model.items), threads, 0, stream>>>(model);
    cuda_check(cudaGetLastError());
  }

  template <class T>
  __global__ inline void pack(const __grid_constant__ Models model,
                              const __grid_constant__ RuntimeIndex covariance,
                              const Index* looks,
                              Complex<T>* packed) {
    const Index c = model.channels;
    for (Index i = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x; i < model.items;
         i += static_cast<Index>(gridDim.x) * blockDim.x) {
      const auto status = load<uint32_t>(model.status, i);
      bool usable = status == 0 && source_count(model, i) > 0;
      if (usable && looks && looks[i] == 0) {
        store(model.status, i, CURF_SUBSPACE_NO_VALID_LOOKS);
        usable = false;
      }
      for (Index r = 0; r < c; ++r)
        for (Index k = 0; k < c; ++k)
          packed[(i * c + k) * c + r] = usable ? load<Complex<T>>(covariance, (i * c + r) * c + k)
                                               : Complex<T>{r == k ? T{1} : T{}, T{}};
    }
  }

  template <class T>
  inline void solve_hermitian(Index c,
                              Index items,
                              Complex<T>* matrix,
                              Complex<T>* vectors,
                              T* values,
                              uint32_t* info,
                              cudaStream_t stream) {
    constexpr uint8_t bits = 8 * sizeof(T);
    int device = 0;
    cuda_check(cudaGetDevice(&device));
    const DLDevice kind{kDLCUDA, device};
    std::array matrix_shape{items, c, c}, matrix_strides{c * c, Index{1}, c};
    std::array value_shape{items, c};
    std::array status_shape{items};
    const DLTensor a{matrix,
                     kind,
                     3,
                     {kDLComplex, 2 * bits, 1},
                     matrix_shape.data(),
                     matrix_strides.data(),
                     0};
    const DLTensor v{vectors,
                     kind,
                     3,
                     {kDLComplex, 2 * bits, 1},
                     matrix_shape.data(),
                     matrix_strides.data(),
                     0};
    const DLTensor w{values, kind, 2, {kDLFloat, bits, 1}, value_shape.data(), nullptr, 0};
    const DLTensor f{info, kind, 1, {kDLUInt, 32, 1}, status_shape.data(), nullptr, 0};
    curf_error error = CURF_ERROR_INIT;
    const auto result =
        curf_covariance_eigendecompose(&a, nullptr, &w, &v, &f, nullptr, stream, &error);
    if (result != CURF_SUCCESS) throw Error(result, error);
  }

  __global__ inline void eigensystem_outcomes(const __grid_constant__ Models model,
                                              const uint32_t* info) {
    for (Index item = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x; item < model.items;
         item += static_cast<Index>(gridDim.x) * blockDim.x) {
      if (info[item] == CURF_EIGENSYSTEM_SUCCESS || load<uint32_t>(model.status, item)) continue;
      store(model.status,
            item,
            info[item] == CURF_EIGENSYSTEM_INVALID_MATRIX ? CURF_SUBSPACE_INVALID_DATA
                                                          : CURF_SUBSPACE_NO_SOLUTION);
    }
  }

  template <class T>
  struct Eigenvectors {
    RuntimeIndex supplied, supplied_values;
    const Complex<T>* packed;
    const T* values;
    Index channels;
    __device__ Complex<T> at(Index item, Index row, Index column) const {
      if (packed) return packed[(item * channels + column) * channels + row];
      return load<Complex<T>>(supplied, (item * channels + row) * channels + column);
    }
    __device__ T value(Index item, Index column) const {
      return values ? values[item * channels + column]
                    : load<T>(supplied_values, item * channels + column);
    }
  };

  template <class T>
  __global__ inline void require_gap(const __grid_constant__ Models model,
                                     const __grid_constant__ Eigenvectors<T> eigen) {
    for (Index item = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x; item < model.items;
         item += static_cast<Index>(gridDim.x) * blockDim.x) {
      if (load<uint32_t>(model.status, item)) continue;
      const auto d = source_count(model, item);
      if (d <= 0) continue;
      const auto c = eigen.channels;
      const T upper = eigen.value(item, c - d), lower = eigen.value(item, c - d - 1);
      const T scale = fmax(abs(eigen.value(item, c - 1)), abs(eigen.value(item, 0)));
      if (!(upper - lower > 64 * cuda::std::numeric_limits<T>::epsilon() * scale))
        store(model.status, item, CURF_SUBSPACE_NO_SOLUTION);
    }
  }

  template <class T>
  __global__ inline void check_eigenpairs(const __grid_constant__ Models model,
                                          const __grid_constant__ Eigenvectors<T> eigen) {
    for (Index item = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x; item < model.items;
         item += static_cast<Index>(gridDim.x) * blockDim.x) {
      if (load<uint32_t>(model.status, item) || source_count(model, item) == 0) continue;
      T previous = -cuda::std::numeric_limits<T>::infinity();
      bool valid = true;
      for (Index c = 0; c < eigen.channels && valid; ++c) {
        const T value = eigen.value(item, c);
        valid &= isfinite(value) && value >= previous;
        previous = value;
        for (Index r = 0; r < eigen.channels; ++r) valid &= finite(eigen.at(item, r, c));
      }
      if (!valid) store(model.status, item, CURF_SUBSPACE_INVALID_DATA);
    }
  }

  __global__ inline void select_looks(const __grid_constant__ Models model,
                                      const __grid_constant__ RuntimeIndex mask,
                                      uint8_t* selected,
                                      Index looks) {
    for (Index i = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < model.items * looks;
         i += static_cast<Index>(gridDim.x) * blockDim.x) {
      const Index item = i / looks;
      // Failed or empty models never reach the caller's mask or snapshot payload.
      selected[i] = load<uint32_t>(model.status, item) == 0 && source_count(model, item) > 0 &&
                    (!mask.data || load<uint8_t>(mask, i));
    }
  }

  template <class T, class Submit>
  inline void with_eigenvectors(Source source,
                                const Input& input,
                                const Models& model,
                                const DLTensor* primary,
                                const DLTensor* rows,
                                const DLTensor* row_status,
                                cudaStream_t stream,
                                Submit submit) {
    if (!model.counts.data && model.scalar == 0) {
      submit(Eigenvectors<T>{{}, {}, nullptr, nullptr, input.channels}, RuntimeIndex{});
      return;
    }
    if (source == Source::eigenpairs) {
      const Eigenvectors<T> eigen{runtime_index(input.vectors),
                                  runtime_index(input.primary),
                                  nullptr,
                                  nullptr,
                                  input.channels};
      check_eigenpairs<T><<<blocks(model.items), threads, 0, stream>>>(model, eigen);
      cuda_check(cudaGetLastError());
      require_gap<T><<<blocks(model.items), threads, 0, stream>>>(model, eigen);
      cuda_check(cudaGetLastError());
      submit(eigen, RuntimeIndex{});
      return;
    }
    const auto c = input.channels, items = input.batch.count;
    const cudaMemPool_t memory_pool = current_device_pool();
    AsyncMemory matrices(bytes({items, c, c}, sizeof(Complex<T>)), memory_pool, stream);
    AsyncMemory vectors(bytes({items, c, c}, sizeof(Complex<T>)), memory_pool, stream);
    AsyncMemory values(bytes({items, c}, sizeof(T)), memory_pool, stream);
    AsyncMemory info(bytes({items}, sizeof(uint32_t)), memory_pool, stream);
    const auto launch = [&](const RuntimeLayout& covariance, const Index* looks) {
      auto* packed = static_cast<Complex<T>*>(matrices.data);
      auto* basis = static_cast<Complex<T>*>(vectors.data);
      auto* lambda = static_cast<T*>(values.data);
      auto* solver_info = static_cast<uint32_t*>(info.data);
      pack<T>
          <<<blocks(items), threads, 0, stream>>>(model, runtime_index(covariance), looks, packed);
      cuda_check(cudaGetLastError());
      solve_hermitian(c, items, packed, basis, lambda, solver_info, stream);
      eigensystem_outcomes<<<blocks(items), threads, 0, stream>>>(model, solver_info);
      cuda_check(cudaGetLastError());
      const Eigenvectors<T> eigen{{}, {}, basis, lambda, c};
      require_gap<T><<<blocks(items), threads, 0, stream>>>(model, eigen);
      cuda_check(cudaGetLastError());
      submit(eigen, runtime_index(covariance));
    };
    if (source == Source::covariance) {
      launch(input.primary, nullptr);
    } else {
      AsyncMemory covariance(bytes({items, c, c}, sizeof(Complex<T>)), memory_pool, stream);
      AsyncMemory looks(bytes({items}, sizeof(Index)), memory_pool, stream);
      auto shape = with(input.batch.items, {c, c});
      auto item_shape = input.batch.items;
      const DLTensor r{covariance.data,
                       {kDLCUDA, primary->device.device_id},
                       static_cast<int>(shape.size()),
                       primary->dtype,
                       shape.data(),
                       nullptr,
                       0};
      const DLTensor n{looks.data,
                       {kDLCUDA, primary->device.device_id},
                       static_cast<int>(item_shape.size()),
                       {kDLInt, 64, 1},
                       item_shape.data(),
                       nullptr,
                       0};
      curf_error error = CURF_ERROR_INIT;
      if (!input.mask.data && !model.counts.data) {
        const auto status =
            curf_covariance(primary, nullptr, rows, &r, &n, row_status, stream, &error);
        if (status != CURF_SUCCESS) throw Error(status, error);
      } else {
        const auto look_work = static_cast<Index>(bytes({items, input.looks}, 1));
        AsyncMemory filtered(look_work, memory_pool, stream);
        select_looks<<<blocks(look_work), threads, 0, stream>>>(
            model,
            runtime_index(input.mask),
            static_cast<uint8_t*>(filtered.data),
            input.looks);
        cuda_check(cudaGetLastError());
        auto mask_shape = with(input.batch.items, {input.looks});
        const DLTensor usable{filtered.data,
                              {kDLCUDA, primary->device.device_id},
                              static_cast<int>(mask_shape.size()),
                              {kDLUInt, 8, 1},
                              mask_shape.data(),
                              nullptr,
                              0};
        const auto status =
            curf_covariance(primary, &usable, rows, &r, &n, row_status, stream, &error);
        filtered.release();
        if (status != CURF_SUCCESS) throw Error(status, error);
      }
      launch(layout(&r, kDLComplex, 2 * input.bits, true), static_cast<const Index*>(looks.data));
      covariance.release();
      looks.release();
    }
    matrices.release();
    vectors.release();
    values.release();
    info.release();
  }

  inline void simple_requirements(const Batch& b,
                                  const Shape& shape,
                                  int bits,
                                  bool counted,
                                  std::initializer_list<const DLTensor*> inputs,
                                  curf_subspace_requirements* result,
                                  Index* shapes,
                                  uint64_t capacity) {
    if (!result) throw std::invalid_argument("Missing subspace requirements result");
    std::vector<MetadataRegion> metadata{metadata_region_for(std::span(result, 1))};
    for (const auto* input : inputs) append_tensor_metadata(metadata, input);
    const std::array required{Requirement{{kDLFloat, static_cast<uint8_t>(bits), 1}, shape},
                              Requirement{{kDLUInt, 32, 1}, b.items},
                              Requirement{{kDLUInt, 32, 1}, b.collections}};
    const std::array writable{metadata.front()};
    check_spatial_metadata(writable, std::span(metadata).subspan(1));
    std::array<curf_tensor_requirements, 3> records{};
    publish(std::span(required).first(counted ? 3 : 2),
            records.data(),
            records.size(),
            shapes,
            capacity,
            metadata);
    *result = {records[0],
               records[1],
               records[2],
               counted ? CURF_REQUIREMENTS_HAS_VALIDATION_STATUS : 0};
  }

  template <class T>
  __device__ inline Complex<T> steering_sample(const curf_array_position* p,
                                               Index i,
                                               double wavenumber,
                                               curf_direction d) {
    const double phase =
        wavenumber * ((p[i].x - p[0].x) * d.x + (p[i].y - p[0].y) * d.y + (p[i].z - p[0].z) * d.z);
    return {static_cast<T>(cos(phase)), static_cast<T>(sin(phase))};
  }

  struct AngleOutputs {
    RuntimeLayout angles, written, overflow, status, row_status;
    Index capacity;
  };

  inline AngleOutputs angle_outputs(const Batch& batch,
                                    int bits,
                                    const DLTensor* active,
                                    const DLTensor* angles,
                                    const DLTensor* written,
                                    const DLTensor* overflow,
                                    const DLTensor* status,
                                    const DLTensor* row_status) {
    if (!angles || angles->ndim < 2 || angles->ndim > maximum_rank || !angles->shape)
      throw std::invalid_argument("Invalid angle destination");
    const auto capacity = angles->shape[angles->ndim - 2];
    return {role(angles, with(batch.items, {capacity, 2}), kDLFloat, bits, true),
            role(written, batch.items, kDLInt, 64, true),
            role(overflow, batch.items, kDLUInt, 8, true),
            role(status, batch.items, kDLUInt, 32, true),
            row_output(batch, active, row_status),
            capacity};
  }

  struct AngleResult {
    RuntimeIndex angles, written, overflow;
    Index capacity;
    bool top_results;
  };

  template <class T>
  __device__ inline void clear_angles(const AngleResult& v, Index i) {
    for (Index a = 0; a < v.capacity * 2; ++a)
      store(v.angles, i * v.capacity * 2 + a, cuda::std::numeric_limits<T>::quiet_NaN());
  }

  template <class T>
  __device__ inline void finish_angles(const AngleResult& v,
                                       const RuntimeIndex& status,
                                       Index item,
                                       Index written,
                                       bool overflow,
                                       uint32_t outcome) {
    if (outcome == CURF_SUBSPACE_INCOMPLETE && !v.top_results) {
      clear_angles<T>(v, item);
      written = 0;
    }
    store<Index>(v.written, item, written);
    store<uint8_t>(v.overflow, item, overflow);
    store(status, item, outcome);
  }

  inline void angle_requirements(const Batch& b,
                                 int bits,
                                 bool counted,
                                 std::initializer_list<const DLTensor*> inputs,
                                 Index angle_capacity,
                                 curf_angle_selection_requirements* result,
                                 Index* shapes,
                                 uint64_t shape_capacity,
                                 curf_tensor_requirements* spectrum = nullptr,
                                 const Shape* spectrum_shape = nullptr,
                                 std::initializer_list<MetadataRegion> host_inputs = {}) {
    if (!result || angle_capacity < 0)
      throw std::invalid_argument("Invalid bounded angle requirements destination");
    const auto shape = with(b.items, {angle_capacity, 2});
    std::vector<Requirement> required{{{kDLFloat, static_cast<uint8_t>(bits), 1}, shape},
                                      {{kDLInt, 64, 1}, b.items},
                                      {{kDLUInt, 8, 1}, b.items},
                                      {{kDLUInt, 32, 1}, b.items}};
    if (counted) required.push_back({{kDLUInt, 32, 1}, b.collections});
    if (spectrum) required.push_back({{kDLFloat, static_cast<uint8_t>(bits), 1}, *spectrum_shape});
    std::vector<MetadataRegion> metadata{metadata_region_for(std::span(result, 1))};
    if (spectrum) metadata.push_back(metadata_region_for(std::span(spectrum, 1)));
    const auto writable = metadata.size();
    for (const auto* input : inputs) append_tensor_metadata(metadata, input);
    metadata.insert(metadata.end(), host_inputs.begin(), host_inputs.end());
    check_spatial_metadata(std::span(metadata).first(writable),
                           std::span(metadata).subspan(writable));
    std::array<curf_tensor_requirements, 6> records{};
    publish(required, records.data(), records.size(), shapes, shape_capacity, metadata);
    *result = {records[0],
               records[1],
               records[2],
               records[3],
               counted ? records[4] : curf_tensor_requirements{},
               counted ? CURF_REQUIREMENTS_HAS_VALIDATION_STATUS : 0};
    if (spectrum) *spectrum = records[required.size() - 1];
  }

  inline void validate_selection_controls(double minimum_separation,
                                          uint8_t partial,
                                          curf_angle_convention convention,
                                          uint8_t refine) {
    if (!std::isfinite(minimum_separation) || minimum_separation < 0 ||
        minimum_separation > 3.14159265358979323846 || partial > CURF_ANGLE_SELECTION_TOP_RESULTS ||
        refine > 1)
      throw std::invalid_argument("Invalid angle selection controls");
    (void)angle_frame(convention);
  }

  void validate_grid_axes(std::span<const double> azimuth,
                          std::span<const double> elevation,
                          curf_angle_convention convention,
                          uint8_t refine);

  struct Grid {
    const curf_direction* directions;
    Index azimuths, elevations;
    double azimuth_start, elevation_start, azimuth_step, elevation_step;
    bool refine;
  };

  Grid stage_grid(std::span<const double> azimuth,
                  std::span<const double> elevation,
                  curf_angle_convention convention,
                  uint8_t refine,
                  Index q,
                  bool has_items,
                  cudaStream_t stream,
                  std::optional<AsyncMemory>& workspace);

  struct SelectionInputs {
    const RuntimeLayout &spectrum, &directions, &validity, &direction_status, &counts;
    Index count;
    int32_t requested;
    bool item_validity;
  };

  enum class SelectionOrigin { standalone, music };

  void launch_selection(const Batch& batch,
                        const AngleOutputs& output,
                        const SelectionInputs& input,
                        Grid grid,
                        int bits,
                        double separation,
                        uint8_t partial,
                        curf_angle_convention convention,
                        SelectionOrigin origin,
                        cudaStream_t stream);

  void execute_selection(const DLTensor* spectrum,
                         const DLTensor* directions,
                         std::span<const double> azimuth,
                         std::span<const double> elevation,
                         const DLTensor* validity,
                         const DLTensor* active,
                         int32_t scalar,
                         const DLTensor* counts,
                         const DLTensor* angles,
                         const DLTensor* written,
                         const DLTensor* overflow,
                         const DLTensor* status,
                         const DLTensor* row_status,
                         double min_sep,
                         uint8_t partial,
                         curf_angle_convention convention,
                         uint8_t refine,
                         cudaStream_t stream,
                         SelectionOrigin origin = SelectionOrigin::standalone);
}  // namespace curf::detail::subspace
