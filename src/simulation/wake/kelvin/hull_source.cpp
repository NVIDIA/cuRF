// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Exact slices of a hull mesh and the thin-ship source built from them:
 * a horizontal slice gives the half-breadth Y(x) of one row as (max y - min y) / 2 over the
 * slice segments that cover x; its jumps are sources at their exact x, and the rest is
 * panelized. Vertical slices give the section areas of the transom report. The underwater
 * volume, for the block coefficient, is the divergence theorem over the triangles clipped at
 * z = 0.
 */
#include "kelvin/hull_source.hpp"

#include <algorithm>
#include <cmath>
#include <curf/core/constants.hpp>
#include <limits>
#include <stdexcept>

namespace curf::wake::kelvin {
  namespace {
    constexpr double kInfinity = std::numeric_limits<double>::infinity();
    // A jump smaller than this share of the beam is part of the continuous half-breadth.
    constexpr double kJumpShareOfBeam = 1e-4;
    // Half-breadths on both sides of a slice vertex are read this share of L away from it.
    constexpr double kJumpProbeShareOfLength = 1e-6;
    // The waterline is the slice just below z = 0, at this share of the draft.
    constexpr double kWaterlineDepthShare = 1e-4;
    // The transom section is read this share of L forward of the aftmost waterline point.
    constexpr double kTransomProbeShareOfLength = 1e-7;
    constexpr int kValidityRows = 64;
    constexpr int kSectionStations = 401;
    // The relative agreement of the mesh volume with the section-area volume.
    constexpr double kVolumeAgreement = 0.02;
    // Edges steeper than this are bluff: outside any slenderness measure.
    constexpr double kBluffSlope = 1.0;
    constexpr double kTransomAreaRatio = 0.05;
  }  // namespace

  // Segments of one planar slice, as (u, y) endpoints with u the coordinate along the slice
  // (x for a horizontal slice, z for a vertical one), bucketed along u.
  class HullSlicer::Slice {
   public:
    struct Segment {
      double u0, y0, u1, y1;
    };

    void add(const Segment& segment) { segments_.push_back(segment); }

    void index() {
      if (segments_.empty()) return;
      u_low_ = kInfinity;
      u_high_ = -kInfinity;
      for (const Segment& segment : segments_) {
        u_low_ = std::min({u_low_, segment.u0, segment.u1});
        u_high_ = std::max({u_high_, segment.u0, segment.u1});
      }
      const std::size_t buckets = std::max<std::size_t>(1, segments_.size());
      bucket_ = std::max((u_high_ - u_low_) / static_cast<double>(buckets), 1e-300);
      offsets_.assign(buckets + 1, 0);
      const auto range = [&](const Segment& segment, std::size_t& first, std::size_t& last) {
        first = bucket_of(std::min(segment.u0, segment.u1));
        last = bucket_of(std::max(segment.u0, segment.u1));
      };
      for (const Segment& segment : segments_) {
        std::size_t first = 0, last = 0;
        range(segment, first, last);
        for (std::size_t bucket = first; bucket <= last; ++bucket) ++offsets_[bucket + 1];
      }
      for (std::size_t bucket = 0; bucket < buckets; ++bucket)
        offsets_[bucket + 1] += offsets_[bucket];
      members_.resize(offsets_.back());
      std::vector<std::size_t> fill(offsets_.begin(), offsets_.end() - 1);
      for (std::size_t index = 0; index < segments_.size(); ++index) {
        std::size_t first = 0, last = 0;
        range(segments_[index], first, last);
        for (std::size_t bucket = first; bucket <= last; ++bucket)
          members_[fill[bucket]++] = static_cast<std::int32_t>(index);
      }
    }

    [[nodiscard]] bool empty() const { return segments_.empty(); }

    // (max y - min y) / 2 over the segments that cover u; 0 where none does. A flat segment
    // (constant u, such as a deck or a transverse edge cut in its own plane) counts only
    // with `with_flat`.
    [[nodiscard]] double half_breadth(double u, bool with_flat = true) const {
      if (segments_.empty() || u < u_low_ || u > u_high_) return 0.0;
      const std::size_t bucket = bucket_of(u);
      double low = kInfinity, high = -kInfinity;
      for (std::size_t member = offsets_[bucket]; member < offsets_[bucket + 1]; ++member) {
        const Segment& segment = segments_[static_cast<std::size_t>(members_[member])];
        const double u_min = std::min(segment.u0, segment.u1);
        const double u_max = std::max(segment.u0, segment.u1);
        if (u < u_min || u > u_max) continue;
        if (segment.u0 == segment.u1) {
          if (!with_flat) continue;
          low = std::min({low, segment.y0, segment.y1});
          high = std::max({high, segment.y0, segment.y1});
          continue;
        }
        const double y =
            segment.y0 + (u - segment.u0) * (segment.y1 - segment.y0) / (segment.u1 - segment.u0);
        low = std::min(low, y);
        high = std::max(high, y);
      }
      return high >= low ? 0.5 * (high - low) : 0.0;
    }

    // The sorted, distinct u of every segment endpoint.
    [[nodiscard]] std::vector<double> breaks() const {
      std::vector<double> out;
      out.reserve(2 * segments_.size());
      for (const Segment& segment : segments_) {
        out.push_back(segment.u0);
        out.push_back(segment.u1);
      }
      std::sort(out.begin(), out.end());
      out.erase(std::unique(out.begin(), out.end()), out.end());
      return out;
    }

   private:
    [[nodiscard]] std::size_t bucket_of(double u) const {
      const double position = (u - u_low_) / bucket_;
      const std::size_t last = offsets_.size() - 2;
      if (!(position > 0.0)) return 0;
      return std::min(last, static_cast<std::size_t>(position));
    }

    std::vector<Segment> segments_;
    double u_low_ = 0.0, u_high_ = 0.0, bucket_ = 1.0;
    std::vector<std::size_t> offsets_;
    std::vector<std::int32_t> members_;
  };

  namespace {
    // CSR buckets of triangles over [low, low + count * width) by their [min, max] along one axis.
    template <typename Range>
    void bucket_triangles(std::size_t triangle_count,
                          double low,
                          double width,
                          std::size_t buckets,
                          Range range,
                          std::vector<std::int32_t>& offsets,
                          std::vector<std::int32_t>& members) {
      const auto bucket_of = [&](double value) {
        const double position = (value - low) / width;
        if (!(position > 0.0)) return std::size_t{0};
        return std::min(buckets - 1, static_cast<std::size_t>(position));
      };
      offsets.assign(buckets + 1, 0);
      for (std::size_t index = 0; index < triangle_count; ++index) {
        double first = 0.0, last = 0.0;
        range(index, first, last);
        for (std::size_t bucket = bucket_of(first); bucket <= bucket_of(last); ++bucket)
          ++offsets[bucket + 1];
      }
      for (std::size_t bucket = 0; bucket < buckets; ++bucket)
        offsets[bucket + 1] += offsets[bucket];
      members.resize(static_cast<std::size_t>(offsets.back()));
      std::vector<std::int32_t> fill(offsets.begin(), offsets.end() - 1);
      for (std::size_t index = 0; index < triangle_count; ++index) {
        double first = 0.0, last = 0.0;
        range(index, first, last);
        for (std::size_t bucket = bucket_of(first); bucket <= bucket_of(last); ++bucket)
          members[static_cast<std::size_t>(fill[bucket]++)] = static_cast<std::int32_t>(index);
      }
    }

    // The two points where a triangle meets the plane coordinate[axis] = level, as the
    // (along, across) coordinates of the slice; a vertex on the plane counts as above it.
    bool cut_triangle(const double (&vertex)[3][3],
                      int axis,
                      double level,
                      int along,
                      int across,
                      double (&points)[2][2]) {
      int found = 0;
      for (int edge = 0; edge < 3 && found < 2; ++edge) {
        const double* a = vertex[edge];
        const double* b = vertex[(edge + 1) % 3];
        const double da = a[axis] - level, db = b[axis] - level;
        if ((da >= 0.0) == (db >= 0.0)) continue;
        const double t = da / (da - db);
        points[found][0] = a[along] + t * (b[along] - a[along]);
        points[found][1] = a[across] + t * (b[across] - a[across]);
        ++found;
      }
      return found == 2;
    }
  }  // namespace

  HullSlicer::HullSlicer(const IRigidMesh& mesh) {
    const std::int64_t vertex_count = mesh.mesh_vertex_count();
    const std::int64_t triangle_count = mesh.mesh_triangle_count();
    const double* vertices = mesh.mesh_vertices_m();
    const std::uint32_t* indices = mesh.mesh_triangles();
    if (vertex_count <= 0 || triangle_count <= 0 || vertices == nullptr || indices == nullptr)
      throw std::invalid_argument("the hull mesh has no triangles");

    x_low_ = kInfinity;
    x_high_ = -kInfinity;
    z_low_ = kInfinity;
    for (std::int64_t triangle = 0; triangle < triangle_count; ++triangle) {
      Triangle row{};
      for (int corner = 0; corner < 3; ++corner) {
        const std::uint32_t index = indices[3 * triangle + corner];
        if (static_cast<std::int64_t>(index) >= vertex_count)
          throw std::invalid_argument("the hull mesh has a vertex index out of range");
        for (int axis = 0; axis < 3; ++axis) row.vertex[corner][axis] = vertices[3 * index + axis];
      }
      for (int axis = 0; axis < 3; ++axis) {
        row.low[axis] = std::min({row.vertex[0][axis], row.vertex[1][axis], row.vertex[2][axis]});
        row.high[axis] = std::max({row.vertex[0][axis], row.vertex[1][axis], row.vertex[2][axis]});
      }
      if (!(row.low[2] < 0.0)) continue;
      triangles_.push_back(row);
      z_low_ = std::min(z_low_, row.low[2]);
      x_low_ = std::min(x_low_, row.low[0]);
      x_high_ = std::max(x_high_, row.high[0]);
    }
    if (triangles_.empty()) throw std::invalid_argument("the hull mesh has nothing below z = 0");

    const std::size_t buckets = std::max<std::size_t>(1, triangles_.size() / 8);
    z_bucket_m_ = std::max(-z_low_ / static_cast<double>(buckets), 1e-300);
    x_bucket_m_ = std::max((x_high_ - x_low_) / static_cast<double>(buckets), 1e-300);
    bucket_triangles(
        triangles_.size(),
        z_low_,
        z_bucket_m_,
        buckets,
        [&](std::size_t index, double& first, double& last) {
          first = triangles_[index].low[2];
          last = std::min(0.0, triangles_[index].high[2]);
        },
        z_offsets_,
        z_members_);
    bucket_triangles(
        triangles_.size(),
        x_low_,
        x_bucket_m_,
        buckets,
        [&](std::size_t index, double& first, double& last) {
          first = triangles_[index].low[0];
          last = triangles_[index].high[0];
        },
        x_offsets_,
        x_members_);
  }

  HullSlicer::Slice HullSlicer::horizontal_slice(double z_m) const {
    Slice slice;
    const std::size_t buckets = z_offsets_.size() - 1;
    const double position = (z_m - z_low_) / z_bucket_m_;
    if (position >= 0.0 && z_m <= 0.0) {
      const std::size_t bucket = std::min(buckets - 1, static_cast<std::size_t>(position));
      for (std::int32_t member = z_offsets_[bucket]; member < z_offsets_[bucket + 1]; ++member) {
        const Triangle& triangle = triangles_[static_cast<std::size_t>(z_members_[member])];
        if (z_m < triangle.low[2] || z_m > triangle.high[2]) continue;
        double points[2][2];
        if (cut_triangle(triangle.vertex, 2, z_m, 0, 1, points))
          slice.add({points[0][0], points[0][1], points[1][0], points[1][1]});
      }
    }
    slice.index();
    return slice;
  }

  HullSlicer::Slice HullSlicer::vertical_slice(double x_m) const {
    Slice slice;
    const std::size_t buckets = x_offsets_.size() - 1;
    const double position = (x_m - x_low_) / x_bucket_m_;
    if (position >= 0.0 && x_m <= x_high_) {
      const std::size_t bucket = std::min(buckets - 1, static_cast<std::size_t>(position));
      for (std::int32_t member = x_offsets_[bucket]; member < x_offsets_[bucket + 1]; ++member) {
        const Triangle& triangle = triangles_[static_cast<std::size_t>(x_members_[member])];
        if (x_m < triangle.low[0] || x_m > triangle.high[0]) continue;
        double points[2][2];
        if (cut_triangle(triangle.vertex, 0, x_m, 2, 1, points))
          slice.add({points[0][0], points[0][1], points[1][0], points[1][1]});
      }
    }
    slice.index();
    return slice;
  }

  std::vector<double> HullSlicer::half_breadths(double z_m, const std::vector<double>& x_m) const {
    const Slice slice = horizontal_slice(z_m);
    std::vector<double> out(x_m.size());
    for (std::size_t index = 0; index < x_m.size(); ++index)
      out[index] = slice.half_breadth(x_m[index]);
    return out;
  }

  void HullSlicer::section(double x_m,
                           double& area_m2,
                           double& half_beam_m,
                           double& deepest_z_m) const {
    // Y(z) of a polygonal section is linear between its vertex heights, so the midpoint rule
    // over those intervals is exact; flat segments (a deck or step cut in its own plane) have
    // no area and are left out of the breadth.
    const Slice slice = vertical_slice(x_m);
    area_m2 = 0.0;
    half_beam_m = 0.0;
    deepest_z_m = 0.0;
    std::vector<double> heights;
    for (const double z : slice.breaks())
      if (z < 0.0) heights.push_back(z);
    if (heights.empty()) return;
    heights.push_back(0.0);
    deepest_z_m = heights.front();
    for (std::size_t index = 0; index < heights.size(); ++index) {
      half_beam_m = std::max(half_beam_m, slice.half_breadth(heights[index], false));
      if (index == 0) continue;
      const double middle = 0.5 * (heights[index] + heights[index - 1]);
      area_m2 += 2.0 * (heights[index] - heights[index - 1]) * slice.half_breadth(middle, false);
    }
  }

  double HullSlicer::underwater_volume_m3() const {
    // V = closed-surface integral of z n_z dA. The waterplane cap at z = 0 adds nothing, so
    // the sum runs over the triangles' parts below z = 0; on each planar piece the integrand
    // is linear, so the centroid's z times the signed plan area is exact. The absolute value
    // allows either consistent orientation.
    double volume = 0.0;
    for (const Triangle& triangle : triangles_) {
      double polygon[4][3];
      int count = 0;
      for (int corner = 0; corner < 3; ++corner) {
        const double* a = triangle.vertex[corner];
        const double* b = triangle.vertex[(corner + 1) % 3];
        if (a[2] <= 0.0) {
          for (int axis = 0; axis < 3; ++axis) polygon[count][axis] = a[axis];
          ++count;
        }
        if ((a[2] <= 0.0) != (b[2] <= 0.0)) {
          const double t = a[2] / (a[2] - b[2]);
          polygon[count][0] = a[0] + t * (b[0] - a[0]);
          polygon[count][1] = a[1] + t * (b[1] - a[1]);
          polygon[count][2] = 0.0;
          ++count;
        }
      }
      for (int corner = 1; corner + 1 < count; ++corner) {
        const double* p0 = polygon[0];
        const double* p1 = polygon[corner];
        const double* p2 = polygon[corner + 1];
        const double plan_area =
            0.5 * ((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1]));
        volume += (p0[2] + p1[2] + p2[2]) / 3.0 * plan_area;
      }
    }
    return std::abs(volume);
  }

  HullGeometry HullSlicer::geometry() const {
    HullGeometry geometry;
    geometry.x_min_m = x_low_;
    geometry.x_max_m = x_high_;
    geometry.draft_m = -z_low_;
    const double span_m = x_high_ - x_low_;

    // The waterline: the slice at z = 0, taken from below (a vertex on the plane is above).
    const Slice waterline = horizontal_slice(0.0);
    const std::vector<double> waterline_x = waterline.breaks();
    if (!waterline_x.empty()) {
      geometry.length_m = waterline_x.back() - waterline_x.front();
      for (const double x : waterline_x)
        geometry.beam_m = std::max(geometry.beam_m, 2.0 * waterline.half_breadth(x, false));
    }
    const double probe_m = kJumpProbeShareOfLength * span_m;
    const double jump_floor_m = kJumpShareOfBeam * geometry.beam_m;

    // Validity statistics over 64 rows at the mid-depths of [-T, 0], steps excluded.
    double slope_squared_length = 0.0, slope_length = 0.0, bluff = 0.0, variation = 0.0;
    for (int row = 0; row < kValidityRows; ++row) {
      const double z = -(row + 0.5) * geometry.draft_m / kValidityRows;
      const Slice slice = horizontal_slice(z);
      const std::vector<double> x = slice.breaks();
      if (x.size() < 2) continue;
      std::vector<double> ahead(x.size()), behind(x.size());
      for (std::size_t index = 0; index < x.size(); ++index) {
        ahead[index] = slice.half_breadth(x[index] + probe_m);
        behind[index] = slice.half_breadth(x[index] - probe_m);
        const double jump = std::abs(ahead[index] - behind[index]);
        if (jump >= jump_floor_m) {
          bluff += jump;
          variation += jump;
        }
      }
      for (std::size_t index = 0; index + 1 < x.size(); ++index) {
        const double width = x[index + 1] - x[index];
        if (!(ahead[index] > 0.0 || behind[index + 1] > 0.0) || !(width > 0.0)) continue;
        const double slope = (behind[index + 1] - ahead[index]) / width;
        variation += std::abs(slope) * width;
        if (std::abs(slope) <= kBluffSlope) {
          slope_squared_length += slope * slope * width;
          slope_length += width;
          geometry.max_slope = std::max(geometry.max_slope, std::abs(slope));
        } else {
          bluff += std::abs(slope) * width;
        }
      }
    }
    geometry.rms_slope = slope_length > 0.0 ? std::sqrt(slope_squared_length / slope_length) : 0.0;
    geometry.bluff_share = variation > 0.0 ? bluff / variation : 0.0;

    // The transom: the section just forward of the aftmost waterline point, against the
    // largest section.
    const Slice near_waterline = horizontal_slice(-kWaterlineDepthShare * geometry.draft_m);
    const std::vector<double> near_x = near_waterline.breaks();
    geometry.transom_x_m = near_x.empty() ? x_low_ : near_x.front();
    double half_beam = 0.0, deepest_z = 0.0;
    section(geometry.transom_x_m + kTransomProbeShareOfLength * span_m,
            geometry.transom_area_m2,
            half_beam,
            deepest_z);
    geometry.transom_beam_m = 2.0 * half_beam;
    geometry.transom_draft_m = -deepest_z;
    double largest_area = 0.0, section_volume_m3 = 0.0;
    const double station_m = span_m / (kSectionStations - 1);
    for (int station = 0; station < kSectionStations; ++station) {
      double area = 0.0, unused_half_beam = 0.0, unused_depth = 0.0;
      section(x_low_ + station_m * station, area, unused_half_beam, unused_depth);
      largest_area = std::max(largest_area, area);
      const bool end = station == 0 || station == kSectionStations - 1;
      section_volume_m3 += (end ? 0.5 : 1.0) * station_m * area;
    }

    // C_B from the exact mesh volume, unless it disagrees with the orientation-free volume of
    // the section areas (a double-sided, mixed-winding or overlapping-shell mesh): then from
    // the sections.
    const double mesh_volume_m3 = underwater_volume_m3();
    geometry.volume_from_sections =
        std::abs(mesh_volume_m3 - section_volume_m3) > kVolumeAgreement * section_volume_m3;
    const double volume_m3 = geometry.volume_from_sections ? section_volume_m3 : mesh_volume_m3;
    const double box_m3 = geometry.length_m * geometry.beam_m * geometry.draft_m;
    geometry.block_coefficient = box_m3 > 0.0 ? volume_m3 / box_m3 : 0.0;
    geometry.transom_area_ratio =
        largest_area > 0.0 ? geometry.transom_area_m2 / largest_area : 0.0;
    geometry.has_transom = geometry.transom_area_ratio >= kTransomAreaRatio;
    return geometry;
  }

  HullSource HullSlicer::source(const HullGeometry& geometry, int nx, int nz) const {
    HullSource source;
    source.nx = nx;
    source.nz = nz;
    source.x_min_m = geometry.x_min_m;
    const double span_m = geometry.x_max_m - geometry.x_min_m;
    source.dx_m = span_m / nx;
    source.dz_m = geometry.draft_m / nz;
    const int slices = 2 * nz + 1;
    source.strength.assign(static_cast<std::size_t>(nx) * static_cast<std::size_t>(slices), 0.0);
    source.moment.assign(source.strength.size(), 0.0);
    const double probe_m = kJumpProbeShareOfLength * span_m;
    const double jump_floor_m = kJumpShareOfBeam * geometry.beam_m;

    // Slice by slice: the jumps at their exact x, then the continuous part Yc = Y minus the
    // jumps behind x, which is piecewise linear between the slice's vertices.
    struct RowJump {
      double x_m, jump_m;
    };
    std::vector<std::vector<RowJump>> row_jumps(static_cast<std::size_t>(nz));
    const std::size_t edge_count = static_cast<std::size_t>(nx) + 1;
    std::vector<double> edge_value(edge_count), points;
    for (int slice_index = 0; slice_index < slices; ++slice_index) {
      const double z = -0.5 * source.dz_m * slice_index;
      const bool center = slice_index % 2 == 1;
      source.slice_depth_m.push_back(z);
      source.slice_weight_m.push_back(
          source.dz_m *
          (center ? 4.0 / 6.0
                  : (slice_index == 0 || slice_index == slices - 1 ? 1.0 / 6.0 : 2.0 / 6.0)));
      // The bottom slice is read just inside the draft, where a flat bottom still has breadth.
      const Slice slice = horizontal_slice(slice_index == slices - 1 ? z * (1.0 - 1e-9) : z);
      std::vector<RowJump> jumps;
      const std::vector<double> breaks = slice.breaks();
      for (const double x : breaks) {
        const double jump = slice.half_breadth(x + probe_m) - slice.half_breadth(x - probe_m);
        if (std::abs(jump) > jump_floor_m) jumps.push_back({x, jump});
      }
      if (center) row_jumps[static_cast<std::size_t>(slice_index / 2)] = jumps;
      // A point on a jump is read just past it, where the jump is already removed.
      const auto continuous = [&](double x) {
        for (const RowJump& jump : jumps)
          if (std::abs(x - jump.x_m) < probe_m) x += 2.0 * probe_m;
        double value = slice.half_breadth(x, false);
        for (const RowJump& jump : jumps)
          if (jump.x_m <= x) value -= jump.jump_m;
        return value;
      };
      for (std::size_t edge = 0; edge < edge_count; ++edge)
        edge_value[edge] = continuous(geometry.x_min_m + source.dx_m * static_cast<double>(edge));

      // Per panel: the change of Yc and its first moment (h/2)(Yc_a + Yc_b) - int Yc dx, the
      // integral exact by the trapezoid rule over the panel's vertices.
      const std::size_t offset =
          static_cast<std::size_t>(slice_index) * static_cast<std::size_t>(nx);
      std::size_t next_break = 0;
      for (std::size_t panel = 0; panel + 1 < edge_count; ++panel) {
        const double low = geometry.x_min_m + source.dx_m * static_cast<double>(panel);
        const double high = geometry.x_min_m + source.dx_m * static_cast<double>(panel + 1);
        points.clear();
        points.push_back(low);
        while (next_break < breaks.size() && breaks[next_break] <= low) ++next_break;
        for (std::size_t index = next_break; index < breaks.size() && breaks[index] < high;
             ++index) {
          const double x = breaks[index];
          bool on_jump = false;
          for (const RowJump& jump : jumps) on_jump = on_jump || std::abs(x - jump.x_m) < probe_m;
          if (on_jump) {
            if (x - 2.0 * probe_m > low) points.push_back(x - 2.0 * probe_m);
            if (x + 2.0 * probe_m < high) points.push_back(x + 2.0 * probe_m);
          } else {
            points.push_back(x);
          }
        }
        points.push_back(high);
        double area = 0.0, previous = edge_value[panel];
        for (std::size_t index = 1; index < points.size(); ++index) {
          const double value =
              index + 1 == points.size() ? edge_value[panel + 1] : continuous(points[index]);
          area += 0.5 * (points[index] - points[index - 1]) * (value + previous);
          previous = value;
        }
        const double change = edge_value[panel + 1] - edge_value[panel];
        const double moment =
            0.5 * source.dx_m * (edge_value[panel + 1] + edge_value[panel]) - area;
        source.strength[offset + panel] = change / (2.0 * kPi);
        source.moment[offset + panel] = moment / (2.0 * kPi);
      }
    }

    // Jumps at the same x (within the probe) and of one sign on consecutive rows form a sheet;
    // its profile runs through the rows and is extended linearly to its band ends, without
    // changing sign (the top row's band ends at z = 0).
    struct Group {
      double x_m;
      int last_row;
      std::vector<int> rows;
      std::vector<double> jumps;
    };
    std::vector<Group> groups;
    for (int row = 0; row < nz; ++row) {
      for (const RowJump& jump : row_jumps[static_cast<std::size_t>(row)]) {
        bool joined = false;
        for (Group& group : groups) {
          if (group.last_row == row - 1 && std::abs(group.x_m - jump.x_m) < probe_m &&
              (group.jumps.back() > 0.0) == (jump.jump_m > 0.0)) {
            group.rows.push_back(row);
            group.jumps.push_back(jump.jump_m);
            group.last_row = row;
            joined = true;
            break;
          }
        }
        if (!joined) groups.push_back({jump.x_m, row, {row}, {jump.jump_m}});
      }
    }
    for (const Group& group : groups) {
      SourceSheet sheet;
      sheet.x_m = group.x_m;
      sheet.aft_facing = group.jumps.front() > 0.0;
      sheet.rows = static_cast<int>(group.rows.size());
      const std::size_t count = group.rows.size();
      std::vector<double> z(count);
      for (std::size_t index = 0; index < count; ++index)
        z[index] = -(group.rows[index] + 0.5) * source.dz_m;
      const double top_z = z.front() + 0.5 * source.dz_m, bottom_z = z.back() - 0.5 * source.dz_m;
      double top = group.jumps.front(), bottom = group.jumps.back();
      if (count >= 2) {
        top = group.jumps[0] + (group.jumps[0] - group.jumps[1]) / (z[0] - z[1]) * (top_z - z[0]);
        bottom = group.jumps[count - 1] + (group.jumps[count - 1] - group.jumps[count - 2]) /
                                              (z[count - 1] - z[count - 2]) *
                                              (bottom_z - z[count - 1]);
      }
      if ((top > 0.0) != (group.jumps.front() > 0.0)) top = 0.0;
      if ((bottom > 0.0) != (group.jumps.back() > 0.0)) bottom = 0.0;
      sheet.depth_m.push_back(bottom_z);
      sheet.jump_m.push_back(bottom);
      for (std::size_t index = count; index-- > 0;) {
        sheet.depth_m.push_back(z[index]);
        sheet.jump_m.push_back(group.jumps[index]);
      }
      sheet.depth_m.push_back(top_z);
      sheet.jump_m.push_back(top);
      source.jump_rows += sheet.rows;
      source.sheets.push_back(std::move(sheet));
    }
    std::sort(source.sheets.begin(),
              source.sheets.end(),
              [](const SourceSheet& a, const SourceSheet& b) { return a.x_m < b.x_m; });
    return source;
  }

}  // namespace curf::wake::kelvin
