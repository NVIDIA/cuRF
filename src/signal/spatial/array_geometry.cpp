// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <array>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>

#include "array_math.hpp"
#include "common/processing/c_api_guard.hpp"
#include "common/processing/metadata_regions.hpp"
#include "common/processing/position_groups.hpp"

namespace curf::detail {
  namespace {
    using Position = curf_array_position;
    using Index = std::int64_t;
    using Cell = std::pair<Index, Index>;

    constexpr double kAngleTolerance = 32 * std::numeric_limits<double>::epsilon();

    bool finite(Position p) {
      return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z);
    }

    Position subtract(Position a, Position b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
    Position scale(Position a, double k) { return {k * a.x, k * a.y, k * a.z}; }
    double length(Position a) { return std::hypot(a.x, a.y, a.z); }

    double coordinate(Position p, int axis) { return std::array{p.x, p.y, p.z}[axis]; }

    Position step(int axis, double spacing) {
      std::array<double, 3> value{};
      value[axis] = spacing;
      return {value[0], value[1], value[2]};
    }

    void check_size(std::uint64_t n, std::size_t width) {
      if (n > static_cast<std::uint64_t>(PTRDIFF_MAX) / width)
        throw std::invalid_argument("Host array size overflows");
    }

    void check_wavelength(double wavelength) {
      if (!(wavelength > 0) || !std::isfinite(wavelength))
        throw std::invalid_argument("Wavelength must be finite and positive");
    }

    std::span<const Position> positions(curf_array_view array) {
      return {array.positions, array.channels};
    }

    double tolerance(curf_array_view array) {
      double span = array.wavelength_m;
      for (int dim = 0; dim < 3; ++dim) {
        const auto less = [dim](Position a, Position b) {
          return coordinate(a, dim) < coordinate(b, dim);
        };
        const auto [lo, hi] =
            std::minmax_element(positions(array).begin(), positions(array).end(), less);
        span = std::max(span, coordinate(*hi, dim) - coordinate(*lo, dim));
      }
      if (!std::isfinite(span)) throw std::invalid_argument("Aperture span overflows");
      return 1e-6 * span;
    }

    std::vector<Index> original_indices(std::size_t n) {
      std::vector<Index> result(n);
      std::iota(result.begin(), result.end(), Index{0});
      return result;
    }

    std::vector<Index> checked_indices(curf_array_view array,
                                       const Index* indices,
                                       std::uint64_t count) {
      if (!indices || !count || count > array.channels)
        throw std::invalid_argument("Invalid channel selection");
      std::vector<Index> sorted(indices, indices + count);
      std::sort(sorted.begin(), sorted.end());
      if (sorted.front() < 0 || static_cast<std::uint64_t>(sorted.back()) >= array.channels ||
          std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end())
        throw std::invalid_argument("Channel selection is out of range or contains duplicates");
      return {indices, indices + count};
    }

    Aperture classify_line(curf_array_view array, double tol) {
      const auto input = positions(array);
      const Position origin = input.front();
      const auto farthest =
          std::max_element(input.begin(), input.end(), [origin](Position a, Position b) {
            return length(subtract(a, origin)) < length(subtract(b, origin));
          });
      const Position delta = subtract(*farthest, origin);
      const double extent = length(delta);
      if (!(extent > tol) || !std::isfinite(extent)) return {};
      auto axis = scale(delta, 1 / extent);
      const double significant =
          std::abs(axis.x) > 1e-12 ? axis.x : (std::abs(axis.y) > 1e-12 ? axis.y : axis.z);
      if (significant < 0) axis = scale(axis, -1);
      const auto projection = [&](Index i) {
        const auto p = subtract(input[i], origin);
        return p.x * axis.x + p.y * axis.y + p.z * axis.z;
      };
      auto order = original_indices(input.size());
      std::sort(order.begin(), order.end(), [&](Index a, Index b) {
        return projection(a) < projection(b);
      });
      const Position first = input[order.front()];
      const auto pitch = scale(subtract(input[order.back()], first), 1.0 / (input.size() - 1));
      if (!(length(pitch) > tol)) return {};
      for (std::size_t i = 0; i < order.size(); ++i)
        if (!(length(subtract(subtract(input[order[i]], first), scale(pitch, i))) <= tol))
          return {};
      return {{CURF_APERTURE_ULA, array.channels, 1, pitch, {}, 0}, std::move(order)};
    }

    struct Lattice {
      std::map<Cell, Index> cells;
      Position first_step{}, second_step{};
    };

    double lattice_gcd(double a, double b, double tol) {
      for (int iteration = 0; b > tol && iteration < 128; ++iteration) {
        const double remainder = std::fmod(a, b);
        if (remainder <= tol || b - remainder <= tol) return b;
        a = b;
        b = remainder;
      }
      return a;
    }

    Lattice cartesian(curf_array_view array, double tol) {
      std::array<int, 2> axes{};
      std::array<double, 2> base{}, pitch{};
      std::size_t dimensions = 0;
      for (int axis = 0; axis < 3; ++axis) {
        std::vector<double> coordinates;
        coordinates.reserve(array.channels);
        for (const auto p : positions(array)) coordinates.push_back(coordinate(p, axis));
        std::sort(coordinates.begin(), coordinates.end());
        const double low = coordinates.front();
        if (coordinates.back() - low <= tol) continue;
        if (dimensions == axes.size()) return {};
        double last = low, gap = 0;
        for (const double value : coordinates) {
          if (value - last <= tol) continue;
          gap = gap == 0 ? value - last : lattice_gcd(gap, value - last, tol);
          last = value;
        }
        if (!(gap > tol)) return {};
        axes[dimensions] = axis;
        base[dimensions] = low;
        pitch[dimensions++] = gap;
      }
      if (!dimensions) return {};
      Lattice result{{}, step(axes[0], pitch[0]), step(axes[1], pitch[1])};
      for (std::size_t i = 0; i < array.channels; ++i) {
        std::array<Index, 2> cell{};
        for (std::size_t d = 0; d < dimensions; ++d) {
          const double delta = coordinate(array.positions[i], axes[d]) - base[d];
          const double location = std::round(delta / pitch[d]);
          if (!(location >= 0 && location < 0x1p62) || std::abs(location * pitch[d] - delta) > tol)
            return {};
          cell[d] = static_cast<Index>(location);
        }
        if (!result.cells.emplace(Cell{cell[0], cell[1]}, static_cast<Index>(i)).second) return {};
      }
      return result;
    }

    struct Rectangle {
      Index first, second, height, width;
    };

    Rectangle largest_rectangle(const Lattice& lattice) {
      std::map<Index, std::vector<Index>> rows;
      for (const auto& entry : lattice.cells) rows[entry.first.first].push_back(entry.first.second);
      Rectangle best{};
      std::map<Index, Index> previous;
      Index prior_row = -2;
      for (const auto& [row, columns] : rows) {
        if (row != prior_row + 1) previous.clear();
        std::map<Index, Index> heights;
        std::vector<std::pair<Index, Index>> stack;
        const auto close_bars = [&](Index column, Index height) {
          Index start = column;
          while (!stack.empty() && stack.back().second > height) {
            const auto [first, old_height] = stack.back();
            stack.pop_back();
            const Rectangle candidate{row - old_height + 1, first, old_height, column - first};
            const Index area = candidate.height * candidate.width;
            const Index best_area = best.height * best.width;
            if (area > best_area ||
                (area == best_area &&
                 (candidate.height > best.height ||
                  (candidate.height == best.height &&
                   Cell{candidate.first, candidate.second} < Cell{best.first, best.second}))))
              best = candidate;
            start = first;
          }
          if (height && (stack.empty() || stack.back().second < height))
            stack.emplace_back(start, height);
        };
        Index prior_column = columns.front() - 1;
        for (const auto column : columns) {
          if (column != prior_column + 1) close_bars(prior_column + 1, 0);
          const auto old = previous.find(column);
          const Index height = old == previous.end() ? 1 : old->second + 1;
          heights.emplace(column, height);
          close_bars(column, height);
          prior_column = column;
        }
        close_bars(prior_column + 1, 0);
        previous = std::move(heights);
        prior_row = row;
      }
      return best;
    }

    std::vector<Index> channels_in(const Lattice& lattice, Rectangle rectangle) {
      std::vector<Index> result;
      for (Index b = 0; b < rectangle.width; ++b)
        for (Index a = 0; a < rectangle.height; ++a)
          result.push_back(lattice.cells.at({rectangle.first + a, rectangle.second + b}));
      return result;
    }

    template <typename T>
    std::span<T> output_view(T* output, std::uint64_t capacity, std::uint64_t needed) {
      if ((output && capacity < needed) || (!output && capacity))
        throw std::invalid_argument("Host output capacity is invalid");
      return {output, output ? needed : 0};
    }

    void publish_positions(std::span<const Position> input,
                           Position* output,
                           std::uint64_t capacity,
                           std::uint64_t* count,
                           std::span<const Position> source = {}) {
      if (!count) throw std::invalid_argument("Host result count is required");
      const auto dest = output_view(output, capacity, input.size());
      const std::array writable{metadata_region_for(dest),
                                metadata_region_for(std::span(count, 1))};
      const std::array borrowed{metadata_region_for(source)};
      check_spatial_metadata(writable, borrowed);
      if (output) std::copy(input.begin(), input.end(), dest.begin());
      *count = input.size();
    }

    curf_direction signed_axis(int32_t code) {
      if (!code || code < -3 || code > 3) throw std::invalid_argument("Invalid signed axis");
      const auto p = step(std::abs(code) - 1, code < 0 ? -1. : 1.);
      return {p.x, p.y, p.z};
    }
    using AxisIds = std::vector<std::size_t>;

    struct ProjectedAxis {
      std::vector<double> coordinates;
      AxisIds ids;
    };

    ProjectedAxis project_axis(curf_array_view array, int axis, double tol) {
      auto channels = original_indices(array.channels);
      std::sort(channels.begin(), channels.end(), [&](Index a, Index b) {
        return std::pair{coordinate(array.positions[a], axis), a} <
               std::pair{coordinate(array.positions[b], axis), b};
      });
      ProjectedAxis result{{}, AxisIds(array.channels)};
      for (const auto channel : channels) {
        const double value = coordinate(array.positions[channel], axis);
        if (result.coordinates.empty() || value - result.coordinates.back() > tol)
          result.coordinates.push_back(value);
        result.ids[channel] = result.coordinates.size() - 1;
      }
      return result;
    }

    template <typename Ids>
    auto find_coordinate(const Ids& ids,
                         std::span<const double> coordinates,
                         double target,
                         double tol) {
      const auto next =
          std::lower_bound(ids.begin(), ids.end(), target, [&](std::size_t id, double value) {
            return coordinates[id] < value;
          });
      auto match = ids.end();
      if (next != ids.end() && coordinates[*next] - target <= tol) match = next;
      if (next != ids.begin()) {
        const auto earlier = std::prev(next);
        const double delta = target - coordinates[*earlier];
        if (delta <= tol && (match == ids.end() || delta <= coordinates[*match] - target))
          match = earlier;
      }
      return match;
    }

    struct SubarrayCandidate {
      curf_array_view array;
      const std::vector<Index>& original;
      std::vector<Index> channels;
      bool planar = false;
      std::size_t minimum;

      std::size_t threshold() const { return std::max(minimum, channels.size()); }

      bool consider(std::vector<Index> candidate, bool is_planar) {
        const auto count = candidate.size();
        if (count < threshold()) return true;
        if (count == channels.size()) {
          if (planar && !is_planar) return true;
          if (planar == is_planar) {
            const auto origin = [&](Index i) {
              const Position p = array.positions[i];
              return std::array{p.x, p.y, p.z};
            };
            if (origin(candidate.front()) > origin(channels.front())) return true;
            if (origin(candidate.front()) == origin(channels.front()) &&
                !std::lexicographical_compare(
                    candidate.begin(),
                    candidate.end(),
                    channels.begin(),
                    channels.end(),
                    [&](Index a, Index b) { return original[a] < original[b]; }))
              return true;
          }
        }
        // Axis clustering can admit points that exceed the tolerance of the
        // selected aperture itself. Use the public classification criteria.
        std::vector<Position> positions;
        positions.reserve(count);
        for (const auto channel : candidate) positions.push_back(array.positions[channel]);
        const auto aperture = classify_array({positions.data(), count, array.wavelength_m});
        const auto kind = is_planar ? CURF_APERTURE_URA : CURF_APERTURE_ULA;
        if (aperture.description.kind != kind || aperture.channels != original_indices(count))
          return false;
        planar = is_planar;
        channels = std::move(candidate);
        return true;
      }
    };

    // Visit each arithmetic progression that can reach the current minimum.
    // Try shorter prefixes when the longest one fails aperture classification.
    template <typename Minimum, typename Visit>
    void progressions(const AxisIds& ids,
                      std::span<const double> coordinates,
                      double tol,
                      Minimum minimum,
                      Visit visit) {
      AxisIds run;
      for (std::size_t first = 0; first + 1 < ids.size(); ++first) {
        if (ids.size() - first < minimum()) break;
        const double origin = coordinates[ids[first]];
        for (std::size_t second = first + 1; second < ids.size(); ++second) {
          const double pitch = coordinates[ids[second]] - origin;
          if (ids.size() - second + 1 < minimum() ||
              pitch * (minimum() - 1) > coordinates[ids.back()] - origin + tol)
            break;
          run.assign({ids[first], ids[second]});
          for (;;) {
            const double target = std::fma(pitch, static_cast<double>(run.size()), origin);
            const auto next = find_coordinate(ids, coordinates, target, tol);
            if (next == ids.end() || *next <= run.back()) break;
            run.push_back(*next);
          }
          while (run.size() >= minimum() && !visit(run)) run.pop_back();
        }
      }
    }

    using Plane = std::map<std::size_t, std::map<std::size_t, Index>>;

    void search_plane(const Plane& plane,
                      const ProjectedAxis& rows,
                      const ProjectedAxis& columns,
                      double tol,
                      SubarrayCandidate& best) {
      AxisIds row_ids;
      for (const auto& [row, cells] : plane) {
        row_ids.push_back(row);
        if (cells.size() < best.threshold()) continue;
        AxisIds col_ids;
        for (const auto& cell : cells) col_ids.push_back(cell.first);
        progressions(
            col_ids,
            columns.coordinates,
            tol,
            [&] { return std::max<std::size_t>(2, best.threshold()); },
            [&](const AxisIds& run) {
              std::vector<Index> result;
              for (const auto col : run) result.push_back(cells.at(col));
              return best.consider(std::move(result), false);
            });
      }
      if (row_ids.size() < 2) return;

      // Intersect columns along each candidate row progression. A missing row
      // terminates that pitch. Each surviving column must occur on every row.
      AxisIds common, intersection, active;
      for (std::size_t start = 0; start + 1 < row_ids.size(); ++start) {
        const auto first = row_ids[start];
        const auto& first_cells = plane.at(first);
        const std::size_t width_bound = first_cells.size();
        if (row_ids.size() - start < 1 + (best.threshold() - 1) / width_bound) continue;
        const double origin = rows.coordinates[first];
        for (std::size_t successor = start + 1; successor < row_ids.size(); ++successor) {
          const double pitch = rows.coordinates[row_ids[successor]] - origin;
          const std::size_t min_rows =
              std::max<std::size_t>(2, 1 + (best.threshold() - 1) / width_bound);
          if (row_ids.size() - successor + 1 < min_rows ||
              pitch * (min_rows - 1) > rows.coordinates[row_ids.back()] - origin + tol)
            break;
          common.clear();
          for (const auto& cell : first_cells) common.push_back(cell.first);
          active.assign(1, first);
          auto next = row_ids.cbegin() + successor;

          while (next != row_ids.end() && *next > active.back()) {
            const auto& cells = plane.at(*next);
            intersection.clear();
            for (const auto col : common)
              if (cells.contains(col)) intersection.push_back(col);
            common.swap(intersection);
            if (common.empty()) break;
            active.push_back(*next);
            const std::size_t height = active.size();
            const std::size_t max_height = height + (row_ids.end() - next - 1);
            if (max_height < 1 + (best.threshold() - 1) / common.size()) break;

            if (common.size() >= 2 && height * common.size() >= best.threshold()) {
              progressions(
                  common,
                  columns.coordinates,
                  tol,
                  [&] { return std::max<std::size_t>(2, 1 + (best.threshold() - 1) / height); },
                  [&](const AxisIds& run) {
                    std::vector<Index> result;
                    result.reserve(height * run.size());
                    for (const auto col : run)
                      for (const auto row : active) result.push_back(plane.at(row).at(col));
                    return best.consider(std::move(result), true);
                  });
            }
            if (height >= best.threshold()) {
              for (const auto col : common) {
                std::vector<Index> result;
                result.reserve(height);
                for (const auto row : active) result.push_back(plane.at(row).at(col));
                best.consider(std::move(result), false);
              }
            }
            const double target = std::fma(pitch, static_cast<double>(height), origin);
            next = find_coordinate(row_ids, rows.coordinates, target, tol);
          }
        }
      }
    }

    std::vector<Index> automatic_subarray(curf_array_view array, std::size_t minimum) {
      position_groups::RepresentativeGrid grid;
      std::vector<Position> unique;
      std::vector<Index> original;
      for (std::size_t i = 0; i < array.channels; ++i) {
        const std::size_t size = unique.size();
        if (grid.find_or_insert(array.positions[i], unique) == size)
          original.push_back(static_cast<Index>(i));
      }
      const curf_array_view distinct{unique.data(), unique.size(), array.wavelength_m};
      const double tol = tolerance(distinct);
      auto aperture = classify_array(distinct);
      if (aperture.channels.empty() && unique.size() >= 2) {
        SubarrayCandidate best{distinct, original, {}, false, minimum};
        const auto lattice = cartesian(distinct, tol);
        const auto rectangle = largest_rectangle(lattice);
        best.consider(channels_in(lattice, rectangle), rectangle.height > 1 && rectangle.width > 1);
        const std::array axes{project_axis(distinct, 0, tol),
                              project_axis(distinct, 1, tol),
                              project_axis(distinct, 2, tol)};
        for (int normal = 0; normal < 3; ++normal) {
          const int u = normal == 0 ? 1 : 0;
          const int v = normal == 2 ? 1 : 2;
          std::map<std::size_t, Plane> planes;
          for (std::size_t i = 0; i < unique.size(); ++i)
            planes[axes[normal].ids[i]][axes[u].ids[i]].try_emplace(axes[v].ids[i],
                                                                    static_cast<Index>(i));
          for (const auto& item : planes) {
            const auto& plane = item.second;
            std::size_t count = 0;
            for (const auto& row : plane) count += row.second.size();
            if (count >= std::max<std::size_t>(best.threshold(), 2))
              search_plane(plane, axes[u], axes[v], tol, best);
          }
        }
        aperture.channels = std::move(best.channels);
      }
      for (auto& channel : aperture.channels) channel = original[channel];
      return aperture.channels;
    }

  }  // namespace

  void validate_array(curf_array_view array) {
    check_wavelength(array.wavelength_m);
    check_size(array.channels, sizeof(Position));
    if (!array.channels || !array.positions ||
        !std::all_of(positions(array).begin(), positions(array).end(), finite))
      throw std::invalid_argument("Array positions must be nonempty and finite");
  }

  Aperture classify_array(curf_array_view array) {
    validate_array(array);
    const double tol = tolerance(array);
    auto line = classify_line(array, tol);
    if (line.description.kind) return line;
    const auto lattice = cartesian(array, tol);
    if (lattice.cells.empty()) return {};
    const auto [last_row, last_col] = lattice.cells.rbegin()->first;
    if (!last_row || !last_col || last_row >= static_cast<Index>(array.channels) ||
        last_col >= static_cast<Index>(array.channels) ||
        (array.channels % (last_row + 1) ||
         array.channels / (last_row + 1) != static_cast<uint64_t>(last_col + 1)))
      return {};
    std::vector<Index> order;
    order.reserve(array.channels);
    for (Index b = 0; b <= last_col; ++b)
      for (Index a = 0; a <= last_row; ++a) {
        const auto cell = lattice.cells.find({a, b});
        if (cell == lattice.cells.end()) return {};
        order.push_back(cell->second);
      }
    return {{CURF_APERTURE_URA,
             static_cast<std::uint64_t>(last_row + 1),
             static_cast<std::uint64_t>(last_col + 1),
             lattice.first_step,
             lattice.second_step,
             0},
            std::move(order)};
  }

  AngleFrame angle_frame(curf_angle_convention c) {
    constexpr curf_direction x{1, 0, 0}, y{0, 1, 0}, z{0, 0, 1};
    switch (c.preset) {
      case CURF_ANGLE_RADAR_BORESIGHT:
      case CURF_ANGLE_ROS_REP103:
      case CURF_ANGLE_ISO8855_FLU:
        return {x, y, z, false, false};
      case CURF_ANGLE_AEROSPACE_NED:
      case CURF_ANGLE_GEODETIC_NED:
        return {x, {0, -1, 0}, {0, 0, -1}, false, false};
      case CURF_ANGLE_PHYSICS_SPHERICAL:
        return {x, y, z, true, false};
      case CURF_ANGLE_GEODETIC_ENU:
        return {y, x, z, false, false};
      case CURF_ANGLE_DIRECTION_COSINE:
        return {x, y, z, false, true};
      case CURF_ANGLE_CUSTOM: {
        const auto a = signed_axis(c.boresight_axis), b = signed_axis(c.azimuth_axis),
                   up = signed_axis(c.elevation_axis);
        if (c.zenith > 1 || direction_dot(a, b) || direction_dot(a, up) || direction_dot(b, up))
          throw std::invalid_argument("Custom angle axes must be distinct and orthogonal");
        return {a, b, up, c.zenith != 0, false};
      }
      default:
        throw std::invalid_argument("Unknown angle convention");
    }
  }
}  // namespace curf::detail

using namespace curf::detail;

extern "C" curf_status curf_uniform_linear(uint64_t channels,
                                           double spacing,
                                           curf_direction axis,
                                           Position origin,
                                           double wavelength,
                                           Position* output,
                                           uint64_t capacity,
                                           uint64_t* count,
                                           curf_error* error) {
  return guard_call("curf_uniform_linear", error, [&] {
    check_wavelength(wavelength);
    check_size(channels, sizeof(Position));
    if (!channels || !(spacing > 0) || !std::isfinite(spacing) || !finite(origin) ||
        !unit_direction(axis, 32 * std::numeric_limits<double>::epsilon()))
      throw std::invalid_argument("Invalid linear array parameters");
    std::vector<Position> result(channels);
    for (std::size_t i = 0; i < result.size(); ++i) {
      const double d = static_cast<double>(i) * spacing;
      result[i] = {origin.x + d * axis.x, origin.y + d * axis.y, origin.z + d * axis.z};
      if (!finite(result[i])) throw std::invalid_argument("Linear array position overflows");
    }
    publish_positions(result, output, capacity, count);
  });
}

extern "C" curf_status curf_uniform_rectangular(uint64_t ny,
                                                uint64_t nz,
                                                double dy,
                                                double dz,
                                                Position origin,
                                                double wavelength,
                                                Position* output,
                                                uint64_t capacity,
                                                uint64_t* count,
                                                curf_error* error) {
  return guard_call("curf_uniform_rectangular", error, [&] {
    check_wavelength(wavelength);
    if (!ny || !nz || ny > UINT64_MAX / nz || !(dy > 0) || !(dz > 0) || !std::isfinite(dy) ||
        !std::isfinite(dz) || !finite(origin))
      throw std::invalid_argument("Invalid rectangular array parameters");
    check_size(ny * nz, sizeof(Position));
    std::vector<Position> result(ny * nz);
    for (std::size_t z = 0; z < nz; ++z)
      for (std::size_t y = 0; y < ny; ++y) {
        auto& p = result[z * ny + y];
        p = {origin.x, origin.y + y * dy, origin.z + z * dz};
        if (!finite(p)) throw std::invalid_argument("Rectangular array position overflows");
      }
    publish_positions(result, output, capacity, count);
  });
}

extern "C" curf_status curf_center_array(curf_array_view array,
                                         Position* output,
                                         uint64_t capacity,
                                         uint64_t* count,
                                         curf_error* error) {
  return guard_call("curf_center_array", error, [&] {
    validate_array(array);
    const auto input = positions(array);
    std::array<long double, 3> center{};
    for (const auto p : input) {
      center[0] += static_cast<long double>(p.x) / input.size();
      center[1] += static_cast<long double>(p.y) / input.size();
      center[2] += static_cast<long double>(p.z) / input.size();
    }
    const Position origin{static_cast<double>(center[0]),
                          static_cast<double>(center[1]),
                          static_cast<double>(center[2])};
    std::vector<Position> result;
    result.reserve(input.size());
    for (const auto p : input) {
      result.push_back(subtract(p, origin));
      if (!finite(result.back())) throw std::invalid_argument("Centered array position overflows");
    }
    publish_positions(result, output, capacity, count, input);
  });
}

extern "C" curf_status curf_select_uniform_subarray(curf_array_view array,
                                                    const int64_t* indices,
                                                    uint64_t index_count,
                                                    uint64_t minimum,
                                                    int64_t* selected,
                                                    Position* output,
                                                    uint64_t capacity,
                                                    uint64_t* count,
                                                    curf_error* error) {
  return guard_call("curf_select_uniform_subarray", error, [&] {
    validate_array(array);
    if (!count || minimum < 2 || minimum > array.channels || (!indices && index_count))
      throw std::invalid_argument("Invalid subarray selection controls");
    std::vector<Index> result;
    if (indices) {
      const auto source = checked_indices(array, indices, index_count);
      std::vector<Position> subset;
      subset.reserve(source.size());
      for (const auto channel : source) subset.push_back(array.positions[channel]);
      const auto aperture = classify_array({subset.data(), subset.size(), array.wavelength_m});
      for (const auto channel : aperture.channels) result.push_back(source[channel]);
    } else {
      result = automatic_subarray(array, minimum);
    }
    if (result.size() < minimum) throw std::invalid_argument("No qualifying uniform subarray");
    if (!selected && !output && capacity)
      throw std::invalid_argument("Subarray output capacity is invalid");
    const auto dest_indices = output_view(selected, selected ? capacity : 0, result.size());
    const auto dest_positions = output_view(output, output ? capacity : 0, result.size());
    const std::array writable{metadata_region_for(dest_indices),
                              metadata_region_for(dest_positions),
                              metadata_region_for(std::span(count, 1))};
    const std::array borrowed{metadata_region_for(positions(array)),
                              metadata_region_for(std::span(indices, index_count))};
    check_spatial_metadata(writable, borrowed);
    if (selected) std::copy(result.begin(), result.end(), dest_indices.begin());
    if (output)
      for (std::size_t i = 0; i < result.size(); ++i) output[i] = array.positions[result[i]];
    *count = result.size();
  });
}

extern "C" curf_status curf_classify_aperture(curf_array_view array,
                                              curf_aperture* output,
                                              curf_error* error) {
  return guard_call("curf_classify_aperture", error, [&] {
    if (!output) throw std::invalid_argument("Aperture result is required");
    const auto aperture = classify_array(array);
    const std::array writable{metadata_region_for(std::span(output, 1))};
    const std::array borrowed{metadata_region_for(positions(array))};
    check_spatial_metadata(writable, borrowed);
    *output = aperture.description;
    if (output->kind != CURF_APERTURE_IRREGULAR) {
      output->canonical_order = 1;
      for (std::size_t i = 0; i < aperture.channels.size(); ++i)
        if (aperture.channels[i] != static_cast<Index>(i)) {
          output->canonical_order = 0;
          break;
        }
    }
  });
}

extern "C" curf_status curf_validate_array_shift(curf_array_view array,
                                                 const int64_t* reference,
                                                 const int64_t* shifted,
                                                 uint64_t pairs,
                                                 Position* output,
                                                 curf_error* error) {
  return guard_call("curf_validate_array_shift", error, [&] {
    validate_array(array);
    if (!output) throw std::invalid_argument("Shift result is required");
    const auto first = checked_indices(array, reference, pairs);
    const auto second = checked_indices(array, shifted, pairs);
    const auto delta = [&](std::size_t i) {
      return subtract(array.positions[second[i]], array.positions[first[i]]);
    };
    const auto shift = delta(0);
    const double tol = tolerance(array);
    if (!finite(shift) || !(length(shift) > tol))
      throw std::invalid_argument("Subarray shift must be finite and nonzero");
    for (std::size_t i = 1; i < pairs; ++i)
      if (!(length(subtract(delta(i), shift)) <= tol))
        throw std::invalid_argument("Correspondence does not preserve a common translation");
    const std::array writable{metadata_region_for(std::span(output, 1))};
    const std::array borrowed{metadata_region_for(positions(array)),
                              metadata_region_for(std::span(reference, pairs)),
                              metadata_region_for(std::span(shifted, pairs))};
    check_spatial_metadata(writable, borrowed);
    *output = shift;
  });
}

extern "C" curf_status curf_angle_convention_validate(curf_angle_convention convention,
                                                      curf_error* error) {
  return guard_call("curf_angle_convention_validate", error, [&] {
    (void)angle_frame(convention);
  });
}

extern "C" curf_status curf_angles_to_direction(double a,
                                                double b,
                                                curf_angle_convention convention,
                                                curf_direction* output,
                                                curf_error* error) {
  return guard_call("curf_angles_to_direction", error, [&] {
    curf_direction result{};
    if (!output || !to_direction(angle_frame(convention), a, b, kAngleTolerance, result))
      throw std::invalid_argument("Invalid angle or direction destination");
    *output = result;
  });
}

extern "C" curf_status curf_direction_to_angles(curf_direction direction,
                                                curf_angle_convention convention,
                                                double* a,
                                                double* b,
                                                curf_error* error) {
  return guard_call("curf_direction_to_angles", error, [&] {
    double first = 0, second = 0;
    if (!a || !b ||
        !from_direction(angle_frame(convention), direction, kAngleTolerance, first, second))
      throw std::invalid_argument("Invalid direction or angle destination");
    const std::array writable{metadata_region_for(std::span(a, 1)),
                              metadata_region_for(std::span(b, 1))};
    check_spatial_metadata(writable);
    *a = first;
    *b = second;
  });
}

extern "C" curf_status curf_scan_directions(const double* azimuth,
                                            uint64_t naz,
                                            const double* elevation,
                                            uint64_t nel,
                                            curf_angle_convention convention,
                                            curf_direction* directions,
                                            uint8_t* validity,
                                            uint64_t capacity,
                                            uint64_t* count,
                                            curf_error* error) {
  return guard_call("curf_scan_directions", error, [&] {
    if (!count || (!azimuth && naz) || (!elevation && nel) || (nel && naz > UINT64_MAX / nel))
      throw std::invalid_argument("Invalid scan axes or destination");
    check_size(naz, sizeof(double));
    check_size(nel, sizeof(double));
    const uint64_t size = naz * nel;
    check_size(size, sizeof(curf_direction));
    const auto frame = angle_frame(convention);
    const auto az = std::span(azimuth, naz), el = std::span(elevation, nel);
    for (const double value : az)
      if (!std::isfinite(value) || (frame.cosine && value * value > 1 + kAngleTolerance))
        throw std::invalid_argument("Invalid scan azimuth coordinate");
    for (const double value : el) {
      constexpr double half_pi = 1.57079632679489661923;
      if (!std::isfinite(value) ||
          (frame.cosine ? value * value > 1 + kAngleTolerance
                        : std::abs(frame.polar ? half_pi - value : value) > half_pi))
        throw std::invalid_argument("Invalid scan elevation coordinate");
    }
    if (!directions && !validity && capacity)
      throw std::invalid_argument("Scan output capacity is invalid");
    const auto out = output_view(directions, directions ? capacity : 0, size);
    const auto mask = output_view(validity, validity ? capacity : 0, size);
    const std::array writable{metadata_region_for(out),
                              metadata_region_for(mask),
                              metadata_region_for(std::span(count, 1))};
    const std::array borrowed{metadata_region_for(az), metadata_region_for(el)};
    check_spatial_metadata(writable, borrowed);
    if (directions || validity)
      for (std::size_t i = 0; i < naz; ++i)
        for (std::size_t j = 0; j < nel; ++j) {
          curf_direction result{};
          const bool valid = to_direction(frame, az[i], el[j], kAngleTolerance, result);
          if (directions) out[i * nel + j] = result;
          if (validity) mask[i * nel + j] = valid;
        }
    *count = size;
  });
}
