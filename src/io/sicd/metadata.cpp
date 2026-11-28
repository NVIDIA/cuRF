// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "io/sicd/metadata.hpp"

#include <tinyxml2.h>

#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <set>
#include <string>
#include <string_view>
#include <utility>

namespace curf::io::sicd::detail {
  namespace {
    using Element = tinyxml2::XMLElement;
    constexpr std::string_view namespace_1_3 = "urn:SICD:1.3.0";
    constexpr std::string_view namespace_1_4 = "urn:SICD:1.4.0";

    std::string_view trim(std::string_view value) {
      const auto start = value.find_first_not_of(" \t\r\n");
      if (start == value.npos) return {};
      return value.substr(start, value.find_last_not_of(" \t\r\n") - start + 1);
    }

    [[noreturn]] void invalid(std::string_view name) {
      throw std::runtime_error("Missing or malformed SICD metadata field " + std::string(name));
    }

    std::pair<std::string_view, std::string_view> qualified(const Element& element) {
      const std::string_view name(element.Name());
      const auto colon = name.find(':');
      const bool prefixed = colon != name.npos;
      const auto local = prefixed ? name.substr(colon + 1) : name;
      const std::string key = prefixed ? "xmlns:" + std::string(name.substr(0, colon)) : "xmlns";
      for (const auto* scope = &element; scope; scope = scope->Parent()->ToElement()) {
        if (const auto* binding = scope->Attribute(key.c_str())) return {local, binding};
      }
      return {local, {}};
    }

    const Element* child(const Element& parent, std::string_view name) {
      const auto parent_namespace = qualified(parent).second;
      const Element* found = nullptr;
      for (const auto* element = parent.FirstChildElement(); element;
           element = element->NextSiblingElement()) {
        const auto [local, ns] = qualified(*element);
        if (ns != parent_namespace)
          throw UnsupportedNitf("Unsupported namespace in the SICD metadata tree");
        if (local != name) continue;
        if (found) invalid(name);
        found = element;
      }
      return found;
    }

    const Element& required(const Element& parent, std::string_view name) {
      if (const auto* result = child(parent, name)) return *result;
      invalid(name);
    }

    void require_fields(const Element& parent, std::initializer_list<std::string_view> names) {
      for (const auto name : names) required(parent, name);
    }

    std::string text(const Element& element) {
      std::string content;
      for (const auto* part = element.FirstChild(); part; part = part->NextSibling()) {
        if (part->ToText())
          content += part->Value();
        else if (!part->ToComment())
          invalid(element.Name());
      }
      const auto value = trim(content);
      if (value.empty()) invalid(element.Name());
      return std::string(value);
    }

    template <typename T>
    T number(std::string_view value, std::string_view name) {
      if (!value.empty() && value.front() == '+') {
        value.remove_prefix(1);
        if (!value.empty() && value.front() == '-') invalid(name);
      }
      if (value.empty() || value.front() == '+') invalid(name);
      T result{};
      const auto parsed = std::from_chars(value.data(), value.data() + value.size(), result);
      if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size()) invalid(name);
      return result;
    }

    template <typename T>
    T number(const Element& parent, std::string_view name) {
      return number<T>(text(required(parent, name)), name);
    }

    std::array<double, 3> xyz(const Element& parent) {
      const std::array result{number<double>(parent, "X"),
                              number<double>(parent, "Y"),
                              number<double>(parent, "Z")};
      for (const auto component : result)
        if (!std::isfinite(component)) invalid(parent.Name());
      return result;
    }

    GridAxis axis(const Element& grid, std::string_view name) {
      const auto& element = required(grid, name);
      require_fields(element, {"ImpRespWid", "Sgn", "ImpRespBW", "KCtr", "DeltaK1", "DeltaK2"});
      const auto sign = number<int>(element, "Sgn");
      if (sign != -1 && sign != 1) invalid("Grid axis Sgn");
      const auto direction = xyz(required(element, "UVectECF"));
      const double norm = std::hypot(direction[0], direction[1], direction[2]);
      const auto spacing = number<double>(element, "SS");
      if (!std::isfinite(spacing) || spacing <= 0.0 || std::abs(norm - 1.0) > 1e-6) invalid(name);
      return {direction, spacing};
    }

    std::uint64_t index(const Element& element) {
      const auto* value = element.Attribute("index");
      if (!value) invalid(element.Name());
      const auto result = number<std::uint64_t>(value, element.Name());
      if (result == 0) invalid(element.Name());
      return result;
    }

    void check_sequence(const Element& container, const std::set<std::uint64_t>& indices) {
      const auto* size = container.Attribute("size");
      if (!size || indices.empty() ||
          number<std::uint64_t>(size, container.Name()) != indices.size() ||
          *indices.rbegin() != indices.size())
        invalid(container.Name());
    }

    void check_coa_core(const Element& coa) {
      require_fields(coa,
                     {"SideOfTrack",
                      "SlantRange",
                      "GroundRange",
                      "DopplerConeAng",
                      "GrazeAng",
                      "IncidenceAng"});
    }

    void check_error_statistics(const Element& root, bool bistatic) {
      const auto* stats = child(root, "ErrorStatistics");
      if (!stats) return;
      const std::array<std::string_view, 3> forbidden =
          bistatic ? std::array<std::string_view, 3>{"CompositeSCP",
                                                     "Components",
                                                     "AdjustableParameterOffsets"}
                   : std::array<std::string_view, 3>{"BistaticCompositeSCP",
                                                     "BistaticComponents",
                                                     "BistaticAdjustableParameterOffsets"};
      for (const auto name : forbidden)
        if (child(*stats, name)) invalid(name);
    }

    void check_bistatic_channels(const Element& root, const Element& position) {
      const auto& receive = required(position, "RcvAPC");
      std::set<std::uint64_t> apc_indices;
      for (const auto* apc = receive.FirstChildElement(); apc; apc = apc->NextSiblingElement()) {
        if (qualified(*apc).first != "RcvAPCPoly" || !apc_indices.insert(index(*apc)).second)
          invalid("Position/RcvAPC");
      }
      check_sequence(receive, apc_indices);

      const auto& channels = required(required(root, "RadarCollection"), "RcvChannels");
      std::set<std::uint64_t> channel_indices;
      for (const auto* channel = channels.FirstChildElement(); channel;
           channel = channel->NextSiblingElement()) {
        if (qualified(*channel).first != "ChanParameters" ||
            !channel_indices.insert(index(*channel)).second ||
            !apc_indices.contains(number<std::uint64_t>(*channel, "RcvAPCIndex")))
          invalid("RadarCollection/RcvChannels");
      }

      check_sequence(channels, channel_indices);
      const auto& processed = required(required(root, "ImageFormation"), "RcvChanProc");
      std::set<std::uint64_t> processed_indices;
      for (const auto* field = processed.FirstChildElement(); field;
           field = field->NextSiblingElement()) {
        if (qualified(*field).first != "ChanIndex") continue;
        const auto value = number<std::uint64_t>(text(*field), "ChanIndex");
        if (!channel_indices.contains(value) || !processed_indices.insert(value).second)
          invalid("ImageFormation/RcvChanProc/ChanIndex");
      }
      if (processed_indices.empty() ||
          processed_indices.size() != number<std::uint64_t>(processed, "NumChanProc"))
        invalid("ImageFormation/RcvChanProc/NumChanProc");
    }

    Profile product_profile(const Element& root, std::string_view ns) {
      const auto& collection = required(root, "CollectionInfo");
      require_fields(collection, {"CollectorName", "CoreName", "RadarMode", "Classification"});
      const auto* type = child(collection, "CollectType");
      const auto collect = type ? text(*type) : std::string("MONOSTATIC");
      const auto& position = required(root, "Position");
      const auto& coa = required(root, "SCPCOA");
      require_fields(coa,
                     {"SCPTime",
                      "ARPPos",
                      "ARPVel",
                      "ARPAcc",
                      "TwistAng",
                      "SlopeAng",
                      "AzimAng",
                      "LayoverAng"});
      check_coa_core(coa);
      check_error_statistics(root, collect == "BISTATIC");
      const auto* platform_geometry = child(coa, "Bistatic");
      if (collect == "BISTATIC") {
        if (ns != namespace_1_4) throw UnsupportedNitf("Bistatic SICD requires version 1.4.0");
        if (!platform_geometry) invalid("SCPCOA/Bistatic");
        require_fields(*platform_geometry, {"BistaticAng", "BistaticAngRate"});
        for (const auto* const name : {"TxPlatform", "RcvPlatform"}) {
          const Element& platform = required(*platform_geometry, name);
          check_coa_core(platform);
          require_fields(platform, {"Time", "Pos", "Vel", "Acc", "AzimAng"});
        }
        required(collection, "IlluminatorName");
        require_fields(position, {"ARPPoly", "GRPPoly", "TxAPCPoly"});
        if (const auto* antenna = child(root, "Antenna"); antenna && child(*antenna, "TwoWay"))
          invalid("Antenna/TwoWay in a bistatic collection");
        check_bistatic_channels(root, position);
        return Profile::bistatic_1_4;
      }
      if (collect != "MONOSTATIC" || platform_geometry) invalid("CollectionInfo/CollectType");
      required(position, "ARPPoly");
      return ns == namespace_1_3 ? Profile::monostatic_1_3 : Profile::monostatic_1_4;
    }

    GridType grid_type(const Element& grid) {
      const auto name = text(required(grid, "Type"));
      if (name == "RGAZIM") return GridType::rgazim;
      if (name == "RGZERO") return GridType::rgzero;
      if (name == "XRGYCR") return GridType::xrgycr;
      if (name == "XCTYAT") return GridType::xctyat;
      if (name == "PLANE") return GridType::plane;
      invalid("Grid/Type");
    }

    ImagePlane plane(const Element& grid) {
      const auto name = text(required(grid, "ImagePlane"));
      if (name == "OTHER") return ImagePlane::other;
      if (name == "GROUND") return ImagePlane::ground;
      if (name == "SLANT") return ImagePlane::slant;
      invalid("Grid/ImagePlane");
    }

    void check_tree(const Element& element,
                    std::string_view ns,
                    unsigned depth,
                    std::size_t& entries) {
      if (depth > 128) invalid("XML depth");
      if (qualified(element).second != ns)
        throw UnsupportedNitf("Unsupported namespace in the SICD metadata tree");
      for (const auto* attribute = element.FirstAttribute(); attribute;
           attribute = attribute->Next())
        ++entries;
      for (const auto* node = element.FirstChild(); node; node = node->NextSibling()) {
        if (++entries > 1'000'000) invalid("XML entry count");
        if (const auto* child = node->ToElement()) {
          check_tree(*child, ns, depth + 1, entries);
        } else if (!node->ToText() && !node->ToComment()) {
          invalid("XML node");
        }
      }
      if (entries > 1'000'000) invalid("XML entry count");
    }

    void check_document(const tinyxml2::XMLDocument& document) {
      for (const auto* node = document.FirstChild(); node; node = node->NextSibling()) {
        if (node->ToUnknown() || (node->ToElement() && node != document.RootElement()))
          invalid("XML document envelope");
      }
    }
  }  // namespace

  MetadataInfo inspect_metadata(const NitfProduct& product) {
    tinyxml2::XMLDocument document;
    if (product.xml.find('\0') != std::string::npos ||
        document.Parse(product.xml.data(), product.xml.size()) != tinyxml2::XML_SUCCESS ||
        !document.RootElement())
      invalid("XML document");
    check_document(document);
    const auto& root = *document.RootElement();
    const auto [name, ns] = qualified(root);
    if (name != "SICD" || (ns != namespace_1_3 && ns != namespace_1_4))
      throw UnsupportedNitf("Unsupported SICD XML root or namespace");
    std::size_t entries = 1;
    check_tree(root, ns, 1, entries);
    const auto target = product.fields.des.find("DESSHTN");
    if (target == product.fields.des.end() || target->second != ns) invalid("DESSHTN");
    const auto version = product.fields.des.find("DESSHSV");
    const std::string_view expected_version = ns == namespace_1_3 ? "1.3.0" : "1.4.0";
    if (version == product.fields.des.end() || version->second != expected_version)
      invalid("DESSHSV");
    const Profile profile = product_profile(root, ns);
    require_fields(required(root, "Timeline"), {"CollectStart", "CollectDuration"});
    require_fields(required(root, "RadarCollection"),
                   {"TxFrequency", "TxPolarization", "RcvChannels"});
    require_fields(required(root, "ImageFormation"),
                   {"RcvChanProc",
                    "TxRcvPolarizationProc",
                    "TStartProc",
                    "TEndProc",
                    "TxFrequencyProc",
                    "ImageFormAlgo",
                    "STBeamComp",
                    "ImageBeamComp",
                    "AzAutofocus",
                    "RgAutofocus"});
    const auto& image = required(root, "ImageData");
    if (text(required(image, "PixelType")) != "RE32F_IM32F")
      throw UnsupportedNitf("Unsupported SICD XML pixel type");
    const auto first_row = number<std::uint64_t>(image, "FirstRow");
    const auto first_column = number<std::uint64_t>(image, "FirstCol");
    const auto rows = number<std::uint64_t>(image, "NumRows");
    const auto columns = number<std::uint64_t>(image, "NumCols");
    const auto& full = required(image, "FullImage");
    const auto full_rows = number<std::uint64_t>(full, "NumRows");
    const auto full_columns = number<std::uint64_t>(full, "NumCols");
    if (rows != product.layout.rows || columns != product.layout.columns || first_row > full_rows ||
        rows > full_rows - first_row || first_column > full_columns ||
        columns > full_columns - first_column || full_rows > INT64_MAX || full_columns > INT64_MAX)
      invalid("ImageData extent");

    const auto& scp_pixel = required(image, "SCPPixel");
    const auto scp_row = number<std::uint64_t>(scp_pixel, "Row");
    const auto scp_column = number<std::uint64_t>(scp_pixel, "Col");
    if (scp_row >= full_rows || scp_column >= full_columns) invalid("ImageData/SCPPixel");
    const auto& geo = required(root, "GeoData");
    require_fields(geo, {"EarthModel", "ImageCorners"});
    const auto& scp = required(geo, "SCP");
    required(scp, "LLH");
    const auto& grid = required(root, "Grid");
    required(grid, "TimeCOAPoly");
    if (number<int>(required(grid, "Row"), "Sgn") != number<int>(required(grid, "Col"), "Sgn"))
      invalid("Grid axis signs differ");
    return {profile,
            grid_type(grid),
            plane(grid),
            first_row,
            first_column,
            rows,
            columns,
            full_rows,
            full_columns,
            scp_row,
            scp_column,
            xyz(required(scp, "ECF")),
            axis(grid, "Row"),
            axis(grid, "Col")};
  }

  Product read_product(int fd) {
    auto container = read_nitf(fd);
    const MetadataInfo info = inspect_metadata(container);
    return {std::move(container), info};
  }
}  // namespace curf::io::sicd::detail
