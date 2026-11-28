// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <fstream>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

#include "common/processing/layout_span.hpp"
#include "common/processing/metadata_regions.hpp"
#include "common/processing/payload_addresses.hpp"

namespace {

  void require(bool condition, const char* message) {
    if (!condition) {
      throw std::runtime_error(message);
    }
  }

  void check_mismatched_axes() {
    const std::array<std::int64_t, 1> shape{0};
    bool rejected = false;
    try {
      static_cast<void>(curf::detail::analyze_layout_span(shape, {}, 4));
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    require(rejected, "Mismatched axes were accepted for an empty tensor");
  }

  void check_metadata_ranges() {
    using curf::detail::make_metadata_region;
    using curf::detail::metadata_regions_overlap;
    std::size_t comparisons = 0;
    for (const std::uintptr_t first : {0, 1, 7, 15}) {
      for (const std::uintptr_t bytes : {0, 1, 2, 17}) {
        const auto left = make_metadata_region(first, bytes);
        const auto left_mask = ((std::uint64_t{1} << bytes) - 1) << first;
        for (const std::uintptr_t other_first : {0, 1, 7, 15}) {
          for (const std::uintptr_t other_bytes : {0, 1, 2, 17}) {
            const auto right = make_metadata_region(other_first, other_bytes);
            const auto right_mask = ((std::uint64_t{1} << other_bytes) - 1) << other_first;
            require(metadata_regions_overlap(left, right) == ((left_mask & right_mask) != 0),
                    "Metadata overlap disagreed with enumerated occupied bytes");
            ++comparisons;
          }
        }
      }
    }
    constexpr auto maximum = std::numeric_limits<std::uintptr_t>::max();
    const auto last_byte = make_metadata_region(maximum, 1);
    require(last_byte.last == maximum && !last_byte.empty &&
                !metadata_regions_overlap(last_byte, make_metadata_region(0, maximum)) &&
                !metadata_regions_overlap(last_byte, make_metadata_region(maximum, 0)) &&
                metadata_regions_overlap(last_byte, make_metadata_region(1, maximum)),
            "Metadata ranges at uintptr_t limits were incorrect");
    bool rejected = false;
    try {
      static_cast<void>(make_metadata_region(maximum, 2));
    } catch (const std::out_of_range&) {
      rejected = true;
    }
    require(rejected, "Metadata address wraparound was accepted");
    rejected = false;
    try {
      static_cast<void>(curf::detail::metadata_array_bytes(maximum, 2));
    } catch (const std::out_of_range&) {
      rejected = true;
    }
    require(rejected && curf::detail::metadata_array_bytes(maximum, 1) == maximum &&
                curf::detail::metadata_array_bytes(maximum, 0) == 0,
            "Metadata byte-size multiplication was not checked");

    // Roles: descriptor, borrowed shape, borrowed strides, generated strides.
    const std::array regions{make_metadata_region(0, 8),
                             make_metadata_region(16, 8),
                             make_metadata_region(32, 8),
                             make_metadata_region(48, 8)};
    constexpr std::array<std::array<std::size_t, 2>, 5> forbidden_pairs{
        {{0, 1}, {0, 2}, {0, 3}, {3, 1}, {3, 2}}};
    for (const auto& pair : forbidden_pairs) {
      auto overlapping = regions;
      overlapping[pair[0]] = make_metadata_region(overlapping[pair[1]].first + 1, 4);
      rejected = false;
      try {
        curf::detail::validate_initializer_metadata_regions(overlapping[0],
                                                            overlapping[1],
                                                            overlapping[2],
                                                            overlapping[3]);
      } catch (const std::invalid_argument&) {
        rejected = true;
      }
      require(rejected, "A forbidden metadata role overlap was accepted");
    }
    curf::detail::validate_initializer_metadata_regions(regions[0],
                                                        regions[1],
                                                        regions[2],
                                                        regions[3]);
    curf::detail::validate_initializer_metadata_regions(regions[0],
                                                        regions[1],
                                                        regions[1],
                                                        make_metadata_region(0, 0));
    std::cout << comparisons << " metadata-region comparisons and boundary/role checks passed\n";
  }

  void check_compact_aliases() {
    for (const std::size_t output_start : {0u, 1u, 2u, 3u, 4u}) {
      std::array<std::int64_t, 8> storage{99, 99, 2, 0, 3, 99, 99, 99};
      const auto original = storage;
      const std::span<const std::int64_t> shape(storage.data() + 2, 3);
      const std::span<std::int64_t> output(storage.data() + output_start, 3);
      bool rejected = false;
      try {
        curf::detail::make_compact_strides(shape, output);
      } catch (const std::invalid_argument&) {
        rejected = true;
      }
      require(rejected && storage == original,
              "Overlapping compact metadata was not rejected without mutation");
    }
    std::array<std::int64_t, 8> adjacent{99, 99, 2, 0, 3, 99, 99, 99};
    curf::detail::make_compact_strides(std::span<const std::int64_t>(adjacent).subspan(2, 3),
                                       std::span(adjacent).subspan(5, 3));
    require(adjacent == std::array<std::int64_t, 8>{99, 99, 2, 0, 3, 3, 3, 1},
            "Adjacent nonoverlapping metadata was rejected or corrupted");
    // Empty regions share an address but touch no bytes.
    curf::detail::make_compact_strides(std::span<const std::int64_t>(adjacent).first(0),
                                       std::span(adjacent).first(0));
  }

  void check_fixtures(const char* path) {
    std::ifstream input(path);
    std::size_t count = 0;
    require(static_cast<bool>(input >> count) && count > 0, "Missing layout-span fixtures");
    std::array<std::size_t, 3> outcomes{};
    for (std::size_t case_index = 0; case_index < count; ++case_index) {
      int expected = -1;
      std::size_t rank = 0;
      std::uint64_t element_bytes = 0;
      require(static_cast<bool>(input >> expected >> rank >> element_bytes) && rank <= 64,
              "Malformed layout-span fixture header");
      std::vector<std::int64_t> shape(rank);
      std::vector<std::int64_t> strides(rank);
      for (auto& extent : shape) {
        require(static_cast<bool>(input >> extent), "Missing shape fixture");
      }
      for (auto& stride : strides) {
        require(static_cast<bool>(input >> stride), "Missing stride fixture");
      }
      std::uint64_t before = 0;
      std::uint64_t after = 0;
      require(static_cast<bool>(input >> before >> after), "Missing span oracle result");
      int observed = 0;
      curf::detail::LayoutSpan result{};
      try {
        result = curf::detail::analyze_layout_span(shape, strides, element_bytes);
      } catch (const std::invalid_argument&) {
        observed = 1;
      } catch (const std::out_of_range&) {
        observed = 2;
      }
      if (observed != expected ||
          (observed == 0 &&
           (result.before != before || result.after != after || result.empty != (after == 0)))) {
        std::cerr << "Layout-span fixture " << case_index << " failed: expected " << expected
                  << " [" << before << ", " << after << "], observed " << observed << " ["
                  << result.before << ", " << result.after << "]\n";
        throw std::runtime_error("Layout span disagreed with independent address enumeration");
      }
      ++outcomes[static_cast<std::size_t>(observed)];
    }
    input >> std::ws;
    require(input.eof(), "Unexpected trailing layout fixture data");
    require(outcomes[0] > 0 && outcomes[1] > 0 && outcomes[2] > 0,
            "Layout fixtures did not cover every result class");
    std::cout << count << " layout-span cases passed (valid/invalid/overflow: " << outcomes[0]
              << '/' << outcomes[1] << '/' << outcomes[2] << ")\n";
  }

  void check_compact_fixtures(const char* path) {
    std::ifstream input(path);
    std::size_t count = 0;
    require(static_cast<bool>(input >> count) && count > 0, "Missing compact-stride fixtures");
    std::array<std::size_t, 3> outcomes{};
    constexpr std::int64_t sentinel = -241;
    for (std::size_t case_index = 0; case_index < count; ++case_index) {
      int expected = -1;
      std::size_t rank = 0;
      require(static_cast<bool>(input >> expected >> rank) && rank <= 64,
              "Malformed compact-stride fixture header");
      std::vector<std::int64_t> shape(rank);
      std::vector<std::int64_t> expected_strides(rank);
      for (auto& extent : shape) {
        require(static_cast<bool>(input >> extent), "Missing compact shape fixture");
      }
      for (auto& stride : expected_strides) {
        require(static_cast<bool>(input >> stride), "Missing compact oracle result");
      }
      const auto original_shape = shape;
      // One prefix guard and two trailing values; one trailing value is unused capacity.
      std::vector<std::int64_t> output(rank + 3, sentinel);
      const std::span<std::int64_t> storage(output.data() + 1, rank + 1);
      int observed = 0;
      try {
        curf::detail::make_compact_strides(shape, storage);
      } catch (const std::invalid_argument&) {
        observed = 1;
      } catch (const std::out_of_range&) {
        observed = 2;
      }
      require(observed == expected, "Compact stride result class disagreed with oracle");
      require(shape == original_shape, "Compact generation mutated borrowed shape");
      for (std::size_t axis = 0; axis < rank; ++axis) {
        require(storage[axis] == (observed == 0 ? expected_strides[axis] : sentinel),
                "Compact stride value or failure preservation disagreed with oracle");
      }
      require(
          output.front() == sentinel && output[rank + 1] == sentinel && output.back() == sentinel,
          "Compact generation changed guards or unused capacity");
      ++outcomes[static_cast<std::size_t>(observed)];
    }
    input >> std::ws;
    require(input.eof(), "Unexpected trailing compact fixture data");
    require(outcomes[0] > 0 && outcomes[1] > 0 && outcomes[2] > 0,
            "Compact fixtures did not cover every result class");
    const std::array<std::int64_t, 3> shape{2, 3, 4};
    std::array<std::int64_t, 3> output{sentinel, sentinel, sentinel};
    bool rejected = false;
    try {
      curf::detail::make_compact_strides(shape, std::span(output).first(2));
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    require(rejected && output == std::array<std::int64_t, 3>{sentinel, sentinel, sentinel},
            "Insufficient compact storage changed outputs");
    curf::detail::make_compact_strides(shape, output);
    require(output == std::array<std::int64_t, 3>{12, 4, 1},
            "Compact output buffer could not be reused after failure");
    std::cout << count << " compact-stride cases passed (valid/invalid/overflow: " << outcomes[0]
              << '/' << outcomes[1] << '/' << outcomes[2] << ")\n";
  }

  void check_payload_fixtures(const char* path) {
    std::ifstream input(path);
    std::size_t count = 0;
    require(static_cast<bool>(input >> count) && count > 0, "Missing payload-address fixtures");
    std::array<std::size_t, 3> outcomes{};
    for (std::size_t case_index = 0; case_index < count; ++case_index) {
      int expected = -1;
      std::uintptr_t data = 0;
      std::uint64_t offset = 0;
      bool empty = false;
      std::uint64_t before = 0;
      std::uint64_t after = 0;
      std::uintptr_t normalized_data = 0;
      std::uint64_t normalized_offset = 0;
      std::uintptr_t lower = 0;
      std::uintptr_t upper = 0;
      require(static_cast<bool>(input >> expected >> data >> offset >> empty >> before >> after >>
                                normalized_data >> normalized_offset >> lower >> upper),
              "Malformed payload-address fixture");
      int observed = 0;
      curf::detail::PayloadAddresses result{};
      try {
        result = curf::detail::check_payload_addresses(data, offset, {empty, before, after});
      } catch (const std::invalid_argument&) {
        observed = 1;
      } catch (const std::out_of_range&) {
        observed = 2;
      }
      if (observed != expected ||
          (observed == 0 &&
           (result.data != normalized_data || result.byte_offset != normalized_offset ||
            result.reachable.first != lower || result.reachable.last != upper ||
            result.reachable.empty != empty))) {
        std::cerr << "Payload-address fixture " << case_index << " failed\n";
        throw std::runtime_error("Payload addresses disagreed with integer oracle");
      }
      ++outcomes[static_cast<std::size_t>(observed)];
    }
    input >> std::ws;
    require(input.eof(), "Unexpected trailing payload fixture data");
    require(outcomes[0] > 0 && outcomes[1] > 0 && outcomes[2] > 0,
            "Payload fixtures did not cover every result class");
    std::cout << count << " payload-address cases passed (valid/invalid/overflow: " << outcomes[0]
              << '/' << outcomes[1] << '/' << outcomes[2] << ")\n";
  }

}  // namespace

int main(int argc, char** argv) {
  try {
    require(argc == 4, "Expected layout-span, compact-stride and payload-address fixture paths");
    check_mismatched_axes();
    check_metadata_ranges();
    check_compact_aliases();
    check_fixtures(argv[1]);
    check_compact_fixtures(argv[2]);
    check_payload_fixtures(argv[3]);
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}
