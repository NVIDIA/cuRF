// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <bit>
#include <climits>
#include <cmath>

#include "common/processing/cuda_layout.hpp"
#include "common/processing/requirements.hpp"
#include "curf/error.hpp"
#include "signal/pulse_doppler/pulse_compression_internal.hpp"

namespace curf::detail {
  namespace {
    std::int64_t smooth_length(std::int64_t minimum) {
      static const auto lengths = [] {
        std::vector<std::int64_t> values{1};
        for (const int prime : {2, 3, 5, 7}) {
          const auto count = values.size();
          for (std::size_t i = 0; i < count; ++i)
            for (auto n = values[i] * prime; n <= INT_MAX; n *= prime) values.push_back(n);
        }
        std::sort(values.begin(), values.end());
        return values;
      }();
      const auto next = std::lower_bound(lengths.begin(), lengths.end(), minimum);
      return next == lengths.end() ? minimum : *next;
    }

    // Map a compact output row to the corresponding compact source row under broadcasting.
    RuntimeIndex broadcast_rows(const std::vector<std::int64_t>& target,
                                const std::vector<std::int64_t>& source,
                                std::int64_t rows) {
      RuntimeLayout map;
      map.count = rows;
      map.shape = target;
      map.strides.resize(target.size());
      std::int64_t stride = 1;
      for (std::size_t i = target.size(); rows && i > 0; --i) {
        map.strides[i - 1] = source[i - 1] == 1 ? 0 : stride;
        stride *= source[i - 1];
      }
      return runtime_index(map);
    }

    std::vector<std::int64_t> batch_shape(const RuntimeLayout& layout, int axis) {
      auto batch = layout.shape;
      batch.erase(batch.begin() + axis);
      return batch;
    }

    std::int64_t batch_count(const std::vector<std::int64_t>& batch) {
      if (std::ranges::find(batch, 0) != batch.end()) return 0;
      std::int64_t count = 1;
      for (const auto extent : batch) {
        if (count > INT_MAX / extent)
          throw std::invalid_argument("Compression FFT batch exceeds INT_MAX");
        count *= extent;
      }
      return count;
    }

    std::int64_t trailing(const RuntimeLayout& layout, int axis) {
      std::int64_t count = 1;
      if (layout.count)
        for (std::size_t i = axis + 1; i < layout.shape.size(); ++i) count *= layout.shape[i];
      return count;
    }

    CompressionShape compression_geometry(RuntimeLayout input,
                                          RuntimeLayout reference,
                                          int axis,
                                          curf_compression_output mode,
                                          curf_compression_normalization normalization,
                                          std::int64_t taps,
                                          std::vector<std::int64_t> status,
                                          std::int64_t references,
                                          std::int64_t reference_trailing,
                                          std::int64_t first) {
      if (mode < CURF_COMPRESSION_INPUT_LENGTH || mode > CURF_COMPRESSION_VALID ||
          normalization < CURF_COMPRESSION_NONE || normalization > CURF_COMPRESSION_UNIT_PEAK)
        throw std::invalid_argument("Compression output mode or normalization is invalid");
      const auto samples = input.shape[axis];
      if (samples < 1 || samples > INT_MAX || taps < 1 || taps > INT_MAX ||
          (mode == CURF_COMPRESSION_VALID && samples < taps))
        throw std::invalid_argument("Unsupported compression sample or reference extent");

      // Circular wrap in valid mode lands before the first retained convolution sample.
      const auto full = samples + taps - 1;
      const auto length = smooth_length(mode == CURF_COMPRESSION_VALID ? samples : full);
      const auto bins = mode == CURF_COMPRESSION_FULL    ? full
                        : mode == CURF_COMPRESSION_VALID ? samples - taps + 1
                                                         : samples;
      const auto rows = input.count / samples;
      if (length > INT_MAX || rows > INT_MAX || references > INT_MAX)
        throw std::invalid_argument("Compression FFT length or batch exceeds INT_MAX");
      auto output = input.shape;
      output[axis] = bins;
      const auto input_trailing = trailing(input, axis);
      const auto reference_rows =
          references > 1 ? broadcast_rows(batch_shape(input, axis), status, rows) : RuntimeIndex{};
      const auto first_lag = mode == CURF_COMPRESSION_FULL    ? first
                             : mode == CURF_COMPRESSION_VALID ? first + taps - 1
                                                              : 0;
      return {std::move(input),
              std::move(reference),
              reference_rows,
              std::move(output),
              std::move(status),
              samples,
              taps,
              bins,
              length,
              rows,
              references,
              input_trailing,
              reference_trailing,
              first_lag - first,
              first_lag};
    }
  }  // namespace

  RuntimeLayout reference_status_layout(const DLTensor* tensor) {
    if (!tensor || tensor->ndim != 0) return runtime_layout(tensor, kDLUInt, 32);
    const auto scalar = device_scalar(tensor, kDLUInt, 32);
    return {scalar.data, 1, {}, {}, scalar.region};
  }

  CompressionShape compression_shape(const DLTensor* input,
                                     const DLTensor* reference,
                                     int axis,
                                     curf_compression_output mode,
                                     curf_compression_normalization normalization,
                                     bool execution) {
    if (!input || (input->dtype.bits != 64 && input->dtype.bits != 128))
      throw std::invalid_argument("Compression requires complex float32 or float64 samples");
    auto in = runtime_layout(input, kDLComplex, input->dtype.bits, execution);
    auto ref = runtime_layout(reference, kDLComplex, input->dtype.bits, execution);
    if (axis < 0) axis += input->ndim;
    if (axis < 0 || axis >= input->ndim) throw std::invalid_argument("Compression axis is invalid");
    if (reference->ndim != 1 && reference->ndim != input->ndim)
      throw std::invalid_argument("Compression reference must be rank one or match input rank");
    const int ref_axis = reference->ndim == 1 ? 0 : axis;
    const auto taps = ref.shape[ref_axis];
    if (taps < 1) throw std::invalid_argument("Compression reference is empty along its axis");
    auto status = batch_shape(ref, ref_axis);
    if (reference->ndim != 1)
      for (int dim = 0; dim < input->ndim; ++dim)
        if (dim != axis && ref.shape[dim] != 1 && ref.shape[dim] != in.shape[dim])
          throw std::invalid_argument("Compression reference cannot broadcast over input");
    const auto references = ref.count / taps;
    const auto reference_trailing = trailing(ref, ref_axis);
    return compression_geometry(std::move(in),
                                std::move(ref),
                                axis,
                                mode,
                                normalization,
                                taps,
                                std::move(status),
                                references,
                                reference_trailing,
                                1 - taps);
  }

  WeightedShape weighted_shape(const DLTensor* input,
                               const DLTensor* reference,
                               const curf_pulse_weighting* spec,
                               int axis,
                               curf_compression_output mode,
                               curf_compression_normalization normalization,
                               bool execution,
                               bool input_metadata) {
    if (!input || !reference || !spec || (input->dtype.bits != 64 && input->dtype.bits != 128))
      throw std::invalid_argument("Weighted compression requires input, reference and design");
    if (axis < 0) axis += input->ndim;
    if (axis < 0 || axis >= input->ndim || (!!spec->window == !!spec->weights))
      throw std::invalid_argument("Specify one weighting source and a valid fast-time axis");
    auto in = runtime_layout(input, kDLComplex, input->dtype.bits, execution && !input_metadata);
    auto ref = runtime_layout(reference, kDLComplex, input->dtype.bits, execution);
    RuntimeLayout weights;
    if (spec->weights)
      weights = runtime_layout(spec->weights, kDLFloat, input->dtype.bits / 2, execution);
    if ((reference->ndim != 1 && reference->ndim != input->ndim) ||
        (spec->weights && spec->weights->ndim != 1 && spec->weights->ndim != input->ndim))
      throw std::invalid_argument("Weighted compression requires rank-one or same-rank operands");
    const int ref_axis = reference->ndim == 1 ? 0 : axis;
    const int weight_axis = !spec->weights || spec->weights->ndim == 1 ? 0 : axis;
    const auto m = ref.shape[ref_axis];
    const auto l = spec->tap_count;
    if (m < 1 || l < m || l > INT_MAX)
      throw std::invalid_argument("Weighted tap count must cover the nonempty reference");

    std::int64_t grid = 0, first_bin = 0, band_bins = 0;
    if (spec->weights) {
      grid = weights.shape[weight_axis];
      if (spec->ordering != CURF_SPECTRUM_CENTERED && spec->ordering != CURF_SPECTRUM_UNCENTERED)
        throw std::invalid_argument("Invalid supplied spectrum ordering");
    } else {
      const double rate = spec->sample_rate_hz, lo = spec->band_start_hz, hi = spec->band_end_hz;
      if (!std::isfinite(rate) || rate <= 0 || !std::isfinite(lo) || !std::isfinite(hi) ||
          lo < -rate / 2 || hi > rate / 2 || !(lo < hi))
        throw std::invalid_argument("Expected an ordered nonwrapping band within Nyquist");
      curf_error error = CURF_ERROR_INIT;
      const auto result = curf_window_spec_validate(spec->window, &error);
      if (result != CURF_SUCCESS) throw Error(result, error);
      const double low = lo / rate;
      const double high = hi / rate;
      // The grid and band endpoints use the same binary64 arithmetic on both SDK hosts.
      const double normalized_width = (hi - lo) / rate;
      const auto required = std::max(static_cast<double>(8 * l), std::ceil(256 / normalized_width));
      if (required > INT_MAX)
        throw std::invalid_argument("Generated filter design grid exceeds FFT range");
      grid = std::bit_ceil(static_cast<std::uint64_t>(required));
      first_bin = std::max(-grid / 2, static_cast<std::int64_t>(std::ceil(low * grid)));
      const auto last =
          std::min((grid - 1) / 2, static_cast<std::int64_t>(std::floor(high * grid)));
      band_bins = last - first_bin + 1;
    }
    if (grid < l || grid > INT_MAX || (spec->window && band_bins < 1))
      throw std::invalid_argument("Filter design grid cannot represent the retained support");

    const bool shared = reference->ndim == 1 && (!spec->weights || spec->weights->ndim == 1);
    std::vector<std::int64_t> combined, ref_batch, weight_batch;
    for (int dim = 0; dim < input->ndim; ++dim) {
      if (dim == axis) continue;
      const auto r = reference->ndim == 1 ? 1 : ref.shape[dim];
      const auto w = !spec->weights || spec->weights->ndim == 1 ? 1 : weights.shape[dim];
      if ((r != 1 && r != in.shape[dim]) || (w != 1 && w != in.shape[dim]))
        throw std::invalid_argument("Reference or weights cannot broadcast over input");
      combined.push_back(r == 1 ? w : r);
      ref_batch.push_back(r);
      weight_batch.push_back(w);
    }
    const auto references = batch_count(combined);
    const auto first = 1 - m - (l - m) / 2;
    const auto ref_map = broadcast_rows(combined, ref_batch, references);
    const auto weight_map = broadcast_rows(combined, weight_batch, references);
    const auto ref_stride = trailing(ref, ref_axis);
    const auto weight_stride = trailing(weights, weight_axis);
    auto geometry = compression_geometry(std::move(in),
                                         std::move(ref),
                                         axis,
                                         mode,
                                         normalization,
                                         l,
                                         shared ? std::vector<std::int64_t>{} : std::move(combined),
                                         references,
                                         ref_stride,
                                         first);
    return {std::move(geometry),
            std::move(weights),
            ref_map,
            weight_map,
            m,
            ref_stride,
            weight_stride,
            grid,
            first,
            first_bin,
            band_bins,
            spec->window,
            spec->ordering == CURF_SPECTRUM_CENTERED};
  }

  void validate_destinations(const CompressionShape& shape,
                             const RuntimeLayout& input,
                             const RuntimeLayout& out,
                             const RuntimeLayout& status) {
    const bool scalar_view =
        shape.status.empty() && status.shape.size() == 1 && status.shape.front() == 1;
    if (out.shape != shape.output || (status.shape != shape.status && !scalar_view))
      throw std::invalid_argument("Compression output or status shape differs");
    for (const auto region : {input.region, shape.reference.region, out.region})
      if (metadata_regions_overlap(region, status.region))
        throw std::invalid_argument("Compression status overlaps numerical storage");
    if (metadata_regions_overlap(input.region, out.region) ||
        metadata_regions_overlap(shape.reference.region, out.region))
      throw std::invalid_argument("Compression output overlaps input or reference");
  }

  void publish_compression_requirements(const CompressionShape& shape,
                                        std::uint8_t bits,
                                        curf_weighted_compression_requirements* output,
                                        std::int64_t* output_shape,
                                        std::uint64_t output_capacity,
                                        std::int64_t* status_shape,
                                        std::uint64_t status_capacity,
                                        std::span<const MetadataRegion> borrowed) {
    if (!output) throw std::invalid_argument("Compression requirements record is required");
    const auto record_region = metadata_region_for(std::span(output, 1));
    const auto output_region =
        output_shape ? metadata_region_for(std::span(output_shape, shape.output.size()))
                     : MetadataRegion{0, 0, true};
    const auto status_region =
        status_shape ? metadata_region_for(std::span(status_shape, shape.status.size()))
                     : MetadataRegion{0, 0, true};
    require_disjoint_metadata(record_region, output_region);
    require_disjoint_metadata(record_region, status_region);
    require_disjoint_metadata(output_region, status_region);
    for (const auto region : borrowed) require_disjoint_metadata(record_region, region);
    const auto bytes = bits / 8;
    curf_weighted_compression_requirements record{};
    record.first_lag = shape.first_lag;
    record.tensors.flags = CURF_REQUIREMENTS_HAS_VALIDATION_STATUS;
    const auto values = prepare_tensor_requirements({kDLComplex, bits, 1},
                                                    shape.output,
                                                    bytes,
                                                    bytes,
                                                    &record.tensors.output,
                                                    output_shape,
                                                    output_capacity,
                                                    borrowed);
    const auto flags = prepare_tensor_requirements({kDLUInt, 32, 1},
                                                   shape.status,
                                                   4,
                                                   4,
                                                   &record.tensors.validation_status,
                                                   status_shape,
                                                   status_capacity,
                                                   borrowed);
    values.publish();
    flags.publish();
    *output = record;
  }
}  // namespace curf::detail
