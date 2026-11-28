// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "io/sicd/product_metadata.hpp"

#include <tinyxml2.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace curf::io::sicd::detail {
  namespace {
    constexpr std::size_t entry_limit = 1'000'000;
    constexpr std::size_t metadata_limit = 16 * 1024 * 1024;
    constexpr std::array corner_indices{"1:FRFC", "2:FRLC", "3:LRLC", "4:LRFC"};

    std::string_view local(std::string_view name) {
      const auto colon = name.find(':');
      return colon == name.npos ? name : name.substr(colon + 1);
    }

    template <typename T>
    auto* optional_child(T& parent, std::string_view name) {
      auto* current = parent.FirstChildElement();
      for (; current; current = current->NextSiblingElement())
        if (local(current->Name()) == name) break;
      return current;
    }

    template <typename T>
    auto* child(T& parent, std::string_view name) {
      if (auto* result = optional_child(parent, name)) return result;
      throw std::invalid_argument("Missing SICD element " + std::string(name));
    }

    std::string checked_string(curf_sicd_string value) {
      if (value.size > metadata_limit || (value.size && !value.data))
        throw std::invalid_argument("Invalid bounded SICD metadata string");
      std::string result(value.data ? value.data : "", value.size);
      if (result.find('\0') != result.npos)
        throw std::invalid_argument("Embedded SICD metadata NUL");
      return result;
    }

    curf_sicd_string view(const std::string& value) { return {value.data(), value.size()}; }

    void push(Metadata& metadata, Entry entry) {
      if (metadata.entries.size() == entry_limit)
        throw std::invalid_argument("SICD metadata exceeds the entry limit");
      metadata.entries.push_back(std::move(entry));
    }

    void flatten(Metadata& metadata, const tinyxml2::XMLNode& element, std::uint64_t parent) {
      if (const auto* tag = element.ToElement()) {
        const auto index = metadata.entries.size();
        push(metadata, {parent, CURF_SICD_ELEMENT, tag->Name(), {}});
        for (const auto* attr = tag->FirstAttribute(); attr; attr = attr->Next()) {
          push(metadata, {index, CURF_SICD_ATTRIBUTE, attr->Name(), attr->Value()});
        }
        for (const auto* node = tag->FirstChild(); node; node = node->NextSibling())
          flatten(metadata, *node, index);
      } else if (element.ToText()) {
        push(metadata, {parent, CURF_SICD_TEXT, {}, element.Value()});
      } else if (element.ToComment()) {
        push(metadata, {parent, CURF_SICD_COMMENT, {}, element.Value()});
      }
    }

    void flatten_fields(Metadata& metadata,
                        const HeaderFields& fields,
                        curf_sicd_metadata_kind kind) {
      for (const auto& [name, value] : fields) push(metadata, {CURF_SICD_ROOT, kind, name, value});
    }

    void bind_views(Metadata& metadata) {
      metadata.views.reserve(metadata.entries.size());
      for (const auto& entry : metadata.entries)
        metadata.views.push_back({entry.parent, entry.kind, view(entry.name), view(entry.value)});
    }

    std::string serialize(const tinyxml2::XMLDocument& doc) {
      tinyxml2::XMLPrinter printer(nullptr, true);
      doc.Print(&printer);
      if (printer.CStrSize() <= 1 ||
          static_cast<std::size_t>(printer.CStrSize() - 1) > metadata_limit)
        throw std::invalid_argument("SICD metadata serialization exceeds the byte limit");
      return {printer.CStr(), static_cast<std::size_t>(printer.CStrSize() - 1)};
    }

    std::string_view namespace_uri(const tinyxml2::XMLElement& root) {
      const std::string_view name(root.Name());
      const auto colon = name.find(':');
      const auto key =
          colon == name.npos ? std::string("xmlns") : "xmlns:" + std::string(name.substr(0, colon));
      const auto* uri = root.Attribute(key.c_str());
      if (!uri) throw std::invalid_argument("Missing SICD root namespace");
      return uri;
    }

    std::array<curf_sicd_corner, 4> image_corners(const tinyxml2::XMLElement& root) {
      const auto* container = child(*child(root, "GeoData"), "ImageCorners");
      std::array<curf_sicd_corner, 4> corners{};
      std::size_t index = 0;
      for (const auto* item = container->FirstChildElement(); item;
           item = item->NextSiblingElement()) {
        if (index == corners.size() || local(item->Name()) != "ICP" ||
            !item->Attribute("index", corner_indices[index]) ||
            child(*item, "Lat")->QueryDoubleText(&corners[index].latitude_deg) !=
                tinyxml2::XML_SUCCESS ||
            child(*item, "Lon")->QueryDoubleText(&corners[index].longitude_deg) !=
                tinyxml2::XML_SUCCESS)
          throw std::invalid_argument("Invalid SICD ImageCorners");
        ++index;
      }
      if (index != corners.size()) throw std::invalid_argument("SICD requires four ImageCorners");
      return corners;
    }

    void validate_corner(curf_sicd_corner corner) {
      if (!std::isfinite(corner.latitude_deg) || !std::isfinite(corner.longitude_deg) ||
          std::abs(corner.latitude_deg) > 90.0 || std::abs(corner.longitude_deg) > 180.0)
        throw std::invalid_argument("SICD corner latitude or longitude is out of range");
    }

    void dms(std::ostream& out, double coordinate, int degree_width, char plus, char minus) {
      const std::int64_t seconds = std::llround(std::abs(coordinate) * 3600.0);
      out << std::setfill('0') << std::setw(degree_width) << (seconds / 3600) << std::setw(2)
          << ((seconds / 60) % 60) << std::setw(2) << (seconds % 60)
          << (std::signbit(coordinate) ? minus : plus);
    }

    void derive_fields(NitfFields& fields, const tinyxml2::XMLElement& root) {
      const auto ns = namespace_uri(root);
      fields.des["DESSHTN"] = ns;
      if (ns == "urn:SICD:1.3.0") {
        fields.des["DESSHSV"] = "1.3.0";
        fields.des["DESSHSD"] = "2021-11-30T00:00:00Z";
      } else if (ns == "urn:SICD:1.4.0") {
        fields.des["DESSHSV"] = "1.4.0";
        fields.des["DESSHSD"] = "2023-10-26T00:00:00Z";
      } else {
        throw UnsupportedNitf("Unsupported SICD namespace");
      }
      fields.des["DESSHSI"] = "SICD Volume 1 Design & Implementation Description Document";
      auto& identifier = fields.image["IID1"];
      if (identifier.empty()) identifier = "SICD000";
      std::ostringstream geo;
      std::ostringstream polygon;
      geo.imbue(std::locale::classic());
      polygon.imbue(std::locale::classic());
      const auto corners = image_corners(root);
      for (const auto& corner : corners) {
        validate_corner(corner);
        dms(geo, corner.latitude_deg, 2, 'N', 'S');
        dms(geo, corner.longitude_deg, 3, 'E', 'W');
      }
      for (std::size_t i = 0; i <= corners.size(); ++i) {
        const auto& corner = corners[i % corners.size()];
        polygon << std::showpos << std::internal << std::fixed << std::setprecision(8)
                << std::setfill('0') << std::setw(12) << corner.latitude_deg << std::setw(13)
                << corner.longitude_deg;
      }
      fields.image["IGEOLO"] = geo.str();
      fields.des["DESSHLPG"] = polygon.str();
    }

    Metadata from_document(const tinyxml2::XMLDocument& doc, NitfFields fields) {
      const auto* root = doc.RootElement();
      if (!root) throw std::invalid_argument("SICD metadata has no document root");
      derive_fields(fields, *root);
      const auto* image = child(*root, "ImageData");
      std::uint64_t rows = 0;
      std::uint64_t columns = 0;
      if (child(*image, "NumRows")->QueryUnsigned64Text(&rows) != tinyxml2::XML_SUCCESS ||
          child(*image, "NumCols")->QueryUnsigned64Text(&columns) != tinyxml2::XML_SUCCESS)
        throw std::invalid_argument("Invalid SICD image dimensions");
      NitfProduct product{ImageLayout(rows, columns), 0, serialize(doc), std::move(fields)};
      const MetadataInfo info = inspect_metadata(product);
      static_cast<void>(make_nitf_headers(product.layout, product.fields, product.xml.size()));
      return import_metadata({std::move(product), info});
    }

    void append_tree_entry(tinyxml2::XMLDocument& doc,
                           tinyxml2::XMLElement* parent,
                           const Entry& entry,
                           tinyxml2::XMLElement*& result) {
      if (entry.kind == CURF_SICD_ELEMENT && !entry.name.empty() && entry.value.empty()) {
        if (!parent && doc.RootElement()) throw std::invalid_argument("Multiple SICD roots");
        result = doc.NewElement(entry.name.c_str());
        if (parent)
          parent->InsertEndChild(result);
        else
          doc.InsertEndChild(result);
      } else if (entry.kind == CURF_SICD_ATTRIBUTE && parent && !entry.name.empty() &&
                 !parent->FindAttribute(entry.name.c_str())) {
        parent->SetAttribute(entry.name.c_str(), entry.value.c_str());
      } else if (parent && entry.kind == CURF_SICD_TEXT && entry.name.empty()) {
        parent->InsertEndChild(doc.NewText(entry.value.c_str()));
      } else if (parent && entry.kind == CURF_SICD_COMMENT && entry.name.empty() &&
                 entry.value.find("--") == entry.value.npos) {
        parent->InsertEndChild(doc.NewComment(entry.value.c_str()));
      } else {
        throw std::invalid_argument("Invalid SICD metadata entry");
      }
    }
    struct Vertex {
      std::int64_t row, column;
    };

    Vertex vertex(const tinyxml2::XMLElement& element) {
      Vertex result{};
      if (child(element, "Row")->QueryInt64Text(&result.row) != tinyxml2::XML_SUCCESS ||
          child(element, "Col")->QueryInt64Text(&result.column) != tinyxml2::XML_SUCCESS)
        throw std::invalid_argument("Invalid SICD ValidData vertex");
      return result;
    }

    void translate_valid_data(tinyxml2::XMLElement& image,
                              const tinyxml2::XMLElement& geo,
                              curf_sicd_window window) {
      auto* valid = optional_child(image, "ValidData");
      if (!valid) {
        if (optional_child(geo, "ValidData"))
          throw UnsupportedNitf("Cannot crop a geographic polygon without pixel vertices");
        return;
      }
      const std::int64_t y_end = window.row + window.rows - 1;
      const std::int64_t x_end = window.column + window.columns - 1;
      std::vector<Vertex> points;
      for (const auto* node = valid->FirstChildElement(); node; node = node->NextSiblingElement())
        points.push_back(vertex(*node));
      if (points.size() < 3) throw std::invalid_argument("Too few SICD ValidData vertices");
      const bool contained = std::all_of(points.begin(), points.end(), [&](Vertex point) {
        return point.row >= window.row && point.row <= y_end && point.column >= window.column &&
               point.column <= x_end;
      });
      if (!contained) {
        if (points.size() != 4 || optional_child(geo, "ValidData"))
          throw UnsupportedNitf("The SICD valid polygon cannot be clipped exactly");
        const auto ys = std::minmax_element(points.begin(), points.end(), [](Vertex a, Vertex b) {
          return a.row < b.row;
        });
        const auto xs = std::minmax_element(points.begin(), points.end(), [](Vertex a, Vertex b) {
          return a.column < b.column;
        });
        const std::int64_t y_min = ys.first->row;
        const std::int64_t y_max = ys.second->row;
        const std::int64_t x_min = xs.first->column;
        const std::int64_t x_max = xs.second->column;
        unsigned mask = 0;
        for (std::size_t i = 0; i < points.size(); ++i) {
          const Vertex point = points[i];
          const Vertex next = points[(i + 1) % points.size()];
          if ((point.row != y_min && point.row != y_max) ||
              (point.column != x_min && point.column != x_max) ||
              ((point.row == next.row) == (point.column == next.column)))
            throw UnsupportedNitf("The SICD valid polygon is not an axis-aligned rectangle");
          mask |= 1u << ((point.row == y_min ? 0 : 2) + (point.column == x_min ? 0 : 1));
        }
        if (mask != 15 || std::max(y_min, window.row) >= std::min(y_max, y_end) ||
            std::max(x_min, window.column) >= std::min(x_max, x_end))
          throw UnsupportedNitf("The SICD crop has no nondegenerate valid polygon");
        for (auto& point : points) {
          point.row = std::clamp(point.row, window.row, y_end);
          point.column = std::clamp(point.column, window.column, x_end);
        }
      }
      std::size_t index = 0;
      for (auto* node = valid->FirstChildElement(); node; node = node->NextSiblingElement()) {
        child(*node, "Row")->SetText(points[index].row - window.row);
        child(*node, "Col")->SetText(points[index].column - window.column);
        ++index;
      }
    }
  }  // namespace

  Metadata import_metadata(Product product) {
    Metadata result{std::move(product.container.xml),
                    std::move(product.container.fields),
                    product.info,
                    {},
                    {}};
    tinyxml2::XMLDocument doc;
    if (doc.Parse(result.xml.data(), result.xml.size()) != tinyxml2::XML_SUCCESS ||
        !doc.RootElement())
      throw std::invalid_argument("Cannot import SICD XML");
    flatten(result, *doc.RootElement(), CURF_SICD_ROOT);
    flatten_fields(result, result.fields.file, CURF_SICD_FILE_FIELD);
    flatten_fields(result, result.fields.image, CURF_SICD_IMAGE_FIELD);
    flatten_fields(result, result.fields.des, CURF_SICD_DES_FIELD);
    bind_views(result);
    return result;
  }

  Metadata create_metadata(const curf_sicd_entry* entries, std::uint64_t count) {
    if (!entries || count == 0 || count > entry_limit)
      throw std::invalid_argument("Invalid SICD metadata entry table");
    tinyxml2::XMLDocument doc;
    NitfFields fields;
    std::vector<tinyxml2::XMLElement*> parents(count);
    std::vector<unsigned> depth(count);
    std::uint64_t string_bytes = 0;
    for (std::uint64_t i = 0; i < count; ++i) {
      const auto& raw = entries[i];
      if (raw.name.size > metadata_limit - string_bytes)
        throw std::invalid_argument("SICD metadata exceeds the byte limit");
      string_bytes += raw.name.size;
      if (raw.value.size > metadata_limit - string_bytes)
        throw std::invalid_argument("SICD metadata exceeds the byte limit");
      string_bytes += raw.value.size;
      const Entry entry{raw.parent, raw.kind, checked_string(raw.name), checked_string(raw.value)};
      if (entry.kind >= CURF_SICD_FILE_FIELD && entry.kind <= CURF_SICD_DES_FIELD) {
        auto& scope = entry.kind == CURF_SICD_FILE_FIELD    ? fields.file
                      : entry.kind == CURF_SICD_IMAGE_FIELD ? fields.image
                                                            : fields.des;
        if (entry.parent != CURF_SICD_ROOT || entry.name.empty() ||
            !scope.emplace(entry.name, entry.value).second)
          throw std::invalid_argument("Invalid or duplicate SICD NITF field");
        continue;
      }
      tinyxml2::XMLElement* parent = nullptr;
      if (entry.parent != CURF_SICD_ROOT) {
        if (entry.parent >= i || !parents[entry.parent] || depth[entry.parent] >= 128)
          throw std::invalid_argument("Invalid SICD metadata ancestor");
        parent = parents[entry.parent];
        depth[i] = depth[entry.parent] + 1;
      }
      append_tree_entry(doc, parent, entry, parents[i]);
    }
    return from_document(doc, std::move(fields));
  }
  Metadata crop_metadata(const Metadata& metadata,
                         curf_sicd_window window,
                         const std::array<curf_sicd_corner, 4>& corners) {
    if (window.row < 0 || window.column < 0 || window.rows <= 0 || window.columns <= 0)
      throw std::invalid_argument("SICD crop requires a positive stored-image window");
    const Window bounds{static_cast<std::uint64_t>(window.row),
                        static_cast<std::uint64_t>(window.column),
                        static_cast<std::uint64_t>(window.rows),
                        static_cast<std::uint64_t>(window.columns)};
    bounds.validate(ImageLayout(metadata.info.rows, metadata.info.columns));
    tinyxml2::XMLDocument doc;
    if (doc.Parse(metadata.xml.data(), metadata.xml.size()) != tinyxml2::XML_SUCCESS)
      throw std::invalid_argument("SICD crop source XML failed validation");
    auto& root = *doc.RootElement();
    auto& image = *child(root, "ImageData");
    auto& geo = *child(root, "GeoData");
    translate_valid_data(image, geo, window);
    child(image, "FirstRow")->SetText(metadata.info.first_row + bounds.row);
    child(image, "FirstCol")->SetText(metadata.info.first_column + bounds.column);
    child(image, "NumRows")->SetText(bounds.rows);
    child(image, "NumCols")->SetText(bounds.columns);
    std::size_t index = 0;
    for (auto* item = child(geo, "ImageCorners")->FirstChildElement(); item;
         item = item->NextSiblingElement()) {
      if (index == corners.size()) throw std::invalid_argument("Invalid SICD ImageCorners");
      validate_corner(corners[index]);
      child(*item, "Lat")->SetText(corners[index].latitude_deg);
      child(*item, "Lon")->SetText(corners[index].longitude_deg);
      ++index;
    }
    return from_document(doc, metadata.fields);
  }
}  // namespace curf::io::sicd::detail
