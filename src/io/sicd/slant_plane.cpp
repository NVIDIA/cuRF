// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <numbers>
#include <string>
#include <string_view>
#include <vector>

#include "common/processing/c_api_guard.hpp"
#include "curf/io/sicd_metadata.hpp"
#include "curf/io/sicd_slant_plane.h"
#include "curf/signal/sar_slant_plane.h"
#include "signal/sar/slant/projection.hpp"
#include "signal/sar/slant/trajectory.hpp"

namespace {
  using namespace curf;            // NOLINT(build/namespaces)
  using namespace curf::io::sicd;  // NOLINT(build/namespaces)
  namespace slant_metadata_detail {
    using namespace std::chrono;  // NOLINT(build/namespaces)

    sys_seconds parse_timestamp(std::string_view value, bool compact) {
      const auto invalid = [] {
        throw std::invalid_argument("Invalid CPHD/SICD publication timestamp");
      };
      const auto number = [&](std::size_t first, std::size_t width) {
        int result = 0;
        for (char digit : value.substr(first, width)) {
          if (digit < '0' || digit > '9') invalid();
          result = result * 10 + digit - '0';
        }
        return result;
      };
      if (compact ? value.size() != 14
                  : (value.size() < 20 || value[4] != '-' || value[7] != '-' || value[10] != 'T' ||
                     value[13] != ':' || value[16] != ':'))
        invalid();
      const year_month_day date =
          year(number(0, 4)) / number(compact ? 4 : 5, 2) / number(compact ? 6 : 8, 2);
      const int hour = number(compact ? 8 : 11, 2);
      const int minute = number(compact ? 10 : 14, 2);
      const int second = number(compact ? 12 : 17, 2);
      if (!date.ok() || int(date.year()) == 0 || hour >= 24 || minute >= 60 || second >= 60)
        invalid();
      sys_seconds time = sys_days(date) + hours(hour) + minutes(minute) + seconds(second);
      if (compact) return time;

      std::size_t zone = 19;
      if (value[zone] == '.') {
        const std::size_t start = ++zone;
        while (zone < value.size() && value[zone] >= '0' && value[zone] <= '9') ++zone;
        if (zone == start) invalid();
      }
      const std::string_view suffix = value.substr(zone);
      if (suffix == "Z") return time;
      if (suffix.size() != 6 || (suffix.front() != '+' && suffix.front() != '-') ||
          suffix[3] != ':')
        invalid();
      const int zone_hours = number(zone + 1, 2);
      const int zone_minutes = number(zone + 4, 2);
      if (zone_hours > 14 || zone_minutes >= 60 || (zone_hours == 14 && zone_minutes != 0))
        invalid();
      const minutes offset = hours(zone_hours) + minutes(zone_minutes);
      return suffix.front() == '+' ? time - offset : time + offset;
    }

    std::string nitf_timestamp(sys_seconds time) {
      const sys_days day = floor<days>(time);
      const year_month_day date(day);
      const hh_mm_ss elapsed(time - day);
      if (int(date.year()) < 1 || int(date.year()) > 9999)
        throw std::invalid_argument("Timestamp exceeds the NITF year range");
      char text[15];
      const int length = std::snprintf(text,
                                       sizeof(text),
                                       "%04d%02u%02u%02d%02d%02d",
                                       int(date.year()),
                                       unsigned(date.month()),
                                       unsigned(date.day()),
                                       static_cast<int>(elapsed.hours().count()),
                                       static_cast<int>(elapsed.minutes().count()),
                                       static_cast<int>(elapsed.seconds().count()));
      if (length != 14) throw std::invalid_argument("Cannot represent the NITF timestamp");
      return {text, 14};
    }

    template <typename T>
    std::string number(T value) {
      char text[64];
      const auto result = std::to_chars(text, text + sizeof(text), value);
      if (result.ec != std::errc{}) throw std::invalid_argument("Invalid SICD number");
      return {text, result.ptr};
    }

    inline void xyz(ProductMetadata& metadata, std::uint64_t node, Vec3 v) {
      metadata.add_element(node, "X", number(v.x));
      metadata.add_element(node, "Y", number(v.y));
      metadata.add_element(node, "Z", number(v.z));
    }

    inline void frequency(ProductMetadata& metadata,
                          std::uint64_t node,
                          double minimum,
                          double maximum,
                          std::string_view suffix) {
      if (!(minimum > 0 && maximum >= minimum && std::isfinite(maximum)))
        throw std::invalid_argument("Invalid SICD frequency band");
      metadata.add_element(node, "Min" + std::string(suffix), number(minimum));
      metadata.add_element(node, "Max" + std::string(suffix), number(maximum));
    }

    inline void dimension(ProductMetadata& m,
                          std::uint64_t node,
                          Vec3 step,
                          const curf_sar_slant_plane_spectrum& s) {
      using namespace signal::projection_detail;  // NOLINT(build/namespaces)
      const double spacing = norm(step);
      if (!(s.upper > s.lower && s.lower >= -0.5 / spacing && s.upper <= 0.5 / spacing &&
            s.impulse_response_width_m > 0 && std::isfinite(s.impulse_response_width_m) &&
            std::isfinite(s.center)))
        throw std::invalid_argument("SICD spectral support exceeds the grid Nyquist interval");
      xyz(m, m.add_element(node, "UVectECF"), unit(step));
      m.add_element(node, "SS", number(spacing));
      m.add_element(node, "ImpRespWid", number(s.impulse_response_width_m));
      m.add_element(node, "Sgn", "-1");
      m.add_element(node, "ImpRespBW", number(s.upper - s.lower));
      m.add_element(node, "KCtr", number(s.center));
      m.add_element(node, "DeltaK1", number(s.lower));
      m.add_element(node, "DeltaK2", number(s.upper));
    }
  }  // namespace slant_metadata_detail

  /// @brief Build a SICD 1.3.0 slant-plane product. Pixels must use the declared carrier centring.
  /// @details The SCP is at floor(rows/2), floor(columns/2). Corners preserve range and
  /// range rate at the specified WGS84 height. No radiometric or autofocus claims are added.
  ProductMetadata author(const curf_sar_slant_plane_geometry& product,
                         const curf_sicd_slant_plane_collection& source,
                         const curf_sicd_slant_plane_provenance& provenance) {
    using namespace signal::projection_detail;  // NOLINT(build/namespaces)
    using namespace slant_metadata_detail;      // NOLINT(build/namespaces)
    const auto text = [](curf_sicd_string field) {
      if (!field.data || !field.size || field.size > std::string{}.max_size())
        throw std::invalid_argument("Missing or invalid SICD slant-plane provenance string");
      return std::string(field.data, static_cast<std::size_t>(field.size));
    };
    const coordinates::ImageGrid grid(product.ecef_grid);
    const signal::SarTrajectory trajectory = signal::published_trajectory(product.arp);
    if (grid.frame().c_record().frame_type != CURF_COORDINATE_FRAME_ECEF ||
        !(std::isfinite(source.duration_s) && product.processed_start_s >= 0 &&
          product.processed_start_s < product.processed_end_s &&
          product.processed_end_s <= source.duration_s &&
          product.center_time_s >= product.processed_start_s &&
          product.center_time_s <= product.processed_end_s &&
          product.processed_min_hz >= source.collected_min_hz &&
          product.processed_max_hz <= source.collected_max_hz))
      throw std::invalid_argument("Invalid SICD slant-plane collection or frame");

    const std::int64_t sr = grid.rows() / 2, sc = grid.columns() / 2;
    const Vec3 scp = vec(grid.position(sr, sc));
    const Vec3 arp = trajectory.evaluate(product.center_time_s);
    const Vec3 velocity = trajectory.evaluate(product.center_time_s, 1);
    const signal::MonostaticProjection projection{arp, velocity};
    const coordinates::EcefEnuTransform local(array(scp));
    const auto llh = local.frame().anchor().value();
    const Vec3 up = vec(local.vector({0, 0, 1}, coordinates::TransformDirection::enu_to_ecef));
    const Vec3 los = unit(subtract(scp, arp));
    const Vec3 vel = unit(velocity);
    const auto orientation = slant_orientation(scp, arp, velocity);
    const Vec3 normal = orientation.normal;
    const double upward = dot(up, normal);
    if (!(upward > 1e-10))
      throw std::invalid_argument("SICD slant-plane layover direction is singular");
    const double corner_height =
        provenance.corner_height_m ? *provenance.corner_height_m : product.reference_height_m;
    const Vec3 row_direction = unit(vec(grid.row_step_m()));
    const Vec3 column_direction = unit(vec(grid.column_step_m()));
    if (dot(row_direction, los) < 1 - 1e-10 ||
        dot(column_direction, cross(normal, los)) < 1 - 1e-10)
      throw std::invalid_argument("SICD grid must use the resolved slant-plane axes");

    ProductMetadata m;
    const std::uint64_t root = m.add_element(CURF_SICD_ROOT, "SICD");
    m.add_attribute(root, "xmlns", "urn:SICD:1.3.0");
    const std::uint64_t collection = m.add_element(root, "CollectionInfo");
    m.add_element(collection, "CollectorName", text(source.collector));
    m.add_element(collection, "CoreName", text(source.core_name));
    m.add_element(collection, "CollectType", "MONOSTATIC");
    m.add_element(m.add_element(collection, "RadarMode"), "ModeType", "SPOTLIGHT");
    m.add_element(collection, "Classification", text(source.classification));

    const std::uint64_t image = m.add_element(root, "ImageData");
    m.add_element(image, "PixelType", "RE32F_IM32F");
    m.add_element(image, "NumRows", number(grid.rows()));
    m.add_element(image, "NumCols", number(grid.columns()));
    m.add_element(image, "FirstRow", "0");
    m.add_element(image, "FirstCol", "0");
    const std::uint64_t full = m.add_element(image, "FullImage");
    m.add_element(full, "NumRows", number(grid.rows()));
    m.add_element(full, "NumCols", number(grid.columns()));
    const std::uint64_t pixel = m.add_element(image, "SCPPixel");
    m.add_element(pixel, "Row", number(sr));
    m.add_element(pixel, "Col", number(sc));

    const std::uint64_t geo = m.add_element(root, "GeoData");
    m.add_element(geo, "EarthModel", "WGS_84");
    const std::uint64_t scene = m.add_element(geo, "SCP");
    xyz(m, m.add_element(scene, "ECF"), scp);
    const std::uint64_t geographic = m.add_element(scene, "LLH");
    m.add_element(geographic, "Lat", number(llh.latitude_deg));
    m.add_element(geographic, "Lon", number(llh.longitude_deg));
    m.add_element(geographic, "HAE", number(llh.ellipsoid_height_m));
    const std::uint64_t corners = m.add_element(geo, "ImageCorners");
    const std::array<std::string_view, 4> labels{"1:FRFC", "2:FRLC", "3:LRLC", "4:LRFC"};
    for (std::size_t i = 0; i < labels.size(); ++i) {
      const Vec3 plane = vec(
          grid.position(i < 2 ? 0 : grid.rows() - 1, i == 0 || i == 3 ? 0 : grid.columns() - 1));
      const coordinates::EcefEnuTransform point(projection.to_height(plane, scp, corner_height));
      const auto corner = point.frame().anchor().value();
      const std::uint64_t node = m.add_element(corners, "ICP");
      m.add_attribute(node, "index", std::string(labels[i]));
      m.add_element(node, "Lat", number(corner.latitude_deg));
      m.add_element(node, "Lon", number(corner.longitude_deg));
    }

    const std::uint64_t sampling = m.add_element(root, "Grid");
    m.add_element(sampling, "ImagePlane", "SLANT");
    m.add_element(sampling, "Type", "PLANE");
    const std::uint64_t time = m.add_element(sampling, "TimeCOAPoly");
    m.add_attribute(time, "order1", "0");
    m.add_attribute(time, "order2", "0");
    const std::uint64_t time_coef = m.add_element(time, "Coef", number(product.center_time_s));
    m.add_attribute(time_coef, "exponent1", "0");
    m.add_attribute(time_coef, "exponent2", "0");
    dimension(m, m.add_element(sampling, "Row"), vec(grid.row_step_m()), product.row);
    dimension(m, m.add_element(sampling, "Col"), vec(grid.column_step_m()), product.column);

    const std::uint64_t timeline = m.add_element(root, "Timeline");
    m.add_element(timeline, "CollectStart", text(source.collect_start));
    m.add_element(timeline, "CollectDuration", number(source.duration_s));
    const std::uint64_t poly = m.add_element(m.add_element(root, "Position"), "ARPPoly");
    const auto& coefficients = trajectory.coefficients;
    for (int axis = 0; axis < 3; ++axis) {
      const std::uint64_t node = m.add_element(poly, std::string(1, "XYZ"[axis]));
      m.add_attribute(node, "order1", number(trajectory.order));
      for (int i = 0; i <= trajectory.order; ++i) {
        const std::uint64_t coef =
            m.add_element(node, "Coef", number(array(coefficients[i])[axis]));
        m.add_attribute(coef, "exponent1", number(i));
      }
    }

    const std::uint64_t radar = m.add_element(root, "RadarCollection");
    frequency(m,
              m.add_element(radar, "TxFrequency"),
              source.collected_min_hz,
              source.collected_max_hz,
              "");
    m.add_element(radar, "TxPolarization", text(source.tx_polarization));
    const std::string polarization =
        text(source.tx_polarization) == "UNKNOWN" || text(source.rx_polarization) == "UNKNOWN"
            ? "UNKNOWN"
            : text(source.tx_polarization) + ":" + text(source.rx_polarization);
    const std::uint64_t channels = m.add_element(radar, "RcvChannels");
    m.add_attribute(channels, "size", "1");
    const std::uint64_t channel = m.add_element(channels, "ChanParameters");
    m.add_attribute(channel, "index", "1");
    m.add_element(channel, "TxRcvPolarization", polarization);
    const std::uint64_t formation = m.add_element(root, "ImageFormation");
    const std::uint64_t channel_proc = m.add_element(formation, "RcvChanProc");
    m.add_element(channel_proc, "NumChanProc", "1");
    m.add_element(channel_proc, "ChanIndex", "1");
    m.add_element(formation, "TxRcvPolarizationProc", polarization);
    m.add_element(formation, "TStartProc", number(product.processed_start_s));
    m.add_element(formation, "TEndProc", number(product.processed_end_s));
    frequency(m,
              m.add_element(formation, "TxFrequencyProc"),
              product.processed_min_hz,
              product.processed_max_hz,
              "Proc");
    m.add_element(formation, "ImageFormAlgo", "OTHER");
    for (const char* flag : {"STBeamComp", "ImageBeamComp", "AzAutofocus", "RgAutofocus"})
      m.add_element(formation, flag, "NO");
    const std::uint64_t processing = m.add_element(formation, "Processing");
    m.add_element(processing, "Type", text(provenance.processing));
    m.add_element(processing, "Applied", "true");

    const auto angle = [](double cosine) {
      return std::acos(std::clamp(cosine, -1., 1.)) * 180 / std::numbers::pi;
    };
    const auto azimuth = [&](Vec3 direction) {
      const auto enu = local.vector(array(direction), coordinates::TransformDirection::ecef_to_enu);
      const double degrees = std::atan2(enu[0], enu[1]) * 180 / std::numbers::pi;
      if (std::abs(degrees) < 1e-10) return 0.;
      return degrees < 0 ? degrees + 360 : degrees;
    };
    const Vec3 ground = unit(subtract(scale(los, -1), scale(up, -dot(los, up))));
    const double graze = angle(dot(scale(los, -1), ground));
    const std::uint64_t coa = m.add_element(root, "SCPCOA");
    m.add_element(coa, "SCPTime", number(product.center_time_s));
    xyz(m, m.add_element(coa, "ARPPos"), arp);
    xyz(m, m.add_element(coa, "ARPVel"), velocity);
    xyz(m, m.add_element(coa, "ARPAcc"), trajectory.evaluate(product.center_time_s, 2));
    m.add_element(coa, "SideOfTrack", orientation.left ? "L" : "R");
    m.add_element(coa, "SlantRange", number(norm(subtract(arp, scp))));
    m.add_element(coa,
                  "GroundRange",
                  number(norm(scp) * std::acos(std::clamp(dot(unit(arp), unit(scp)), -1., 1.))));
    m.add_element(coa, "DopplerConeAng", number(angle(dot(vel, los))));
    m.add_element(coa, "GrazeAng", number(graze));
    m.add_element(coa, "IncidenceAng", number(90 - graze));
    m.add_element(coa, "TwistAng", number(angle(dot(cross(up, ground), normal)) - 90));
    m.add_element(coa, "SlopeAng", number(angle(dot(up, normal))));
    m.add_element(coa, "AzimAng", number(azimuth(ground)));
    m.add_element(coa, "LayoverAng", number(azimuth(subtract(up, scale(normal, 1 / upward)))));

    m.add_file_field("OSTAID", text(provenance.nitf_station));
    m.add_file_field(
        "FDT",
        nitf_timestamp(
            provenance.nitf_file_timestamp.size
                ? parse_timestamp(text(provenance.nitf_file_timestamp), true)
                : std::chrono::floor<std::chrono::seconds>(std::chrono::system_clock::now())));
    m.add_file_field("FSCLAS", text(provenance.nitf_classification));
    m.add_image_field("IDATIM", nitf_timestamp(parse_timestamp(text(source.collect_start), false)));
    m.add_image_field("ISCLAS", text(provenance.nitf_classification));
    m.add_des_field("DESCLAS", text(provenance.nitf_classification));
    return m;
  }
}  // namespace

extern "C" curf_status curf_sicd_metadata_create_slant_plane(
    const curf_sar_slant_plane_geometry* geometry,
    const curf_sicd_slant_plane_collection* collection,
    const curf_sicd_slant_plane_provenance* provenance,
    curf_sicd_metadata** out,
    curf_error* error) {
  return curf::detail::guard_call("curf_sicd_metadata_create_slant_plane", error, [&] {
    if (!geometry || !collection || !provenance || !out)
      throw std::invalid_argument("Missing SICD slant-plane argument");
    const auto authoring = author(*geometry, *collection, *provenance);
    std::vector<curf_sicd_entry> entries;
    entries.reserve(authoring.entries.size());
    for (const auto& item : authoring.entries) {
      entries.push_back({item.parent,
                         item.kind,
                         {item.name.data(), item.name.size()},
                         {item.value.data(), item.value.size()}});
    }
    curf_error detail = CURF_ERROR_INIT;
    const auto status = curf_sicd_metadata_create(entries.data(), entries.size(), out, &detail);
    if (status != CURF_SUCCESS) throw curf::Error(status, detail);
  });
}
