// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "io/sicd/nitf.hpp"

#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <cstddef>
#include <string>
#include <system_error>
#include <utility>

namespace curf::io::sicd::detail {
  namespace {
    struct Field {
      std::string_view name;
      std::size_t width;
    };

    constexpr std::size_t file_prefix_size = 360;
    constexpr std::uint64_t max_xml_size = 16 * 1024 * 1024;
    constexpr std::string_view signature = "NITF02.10";

    constexpr std::array file_identity{Field{"OSTAID", 10}, Field{"FDT", 14}, Field{"FTITLE", 80}};
    constexpr std::array image_identity{Field{"IID1", 10},
                                        Field{"IDATIM", 14},
                                        Field{"TGTID", 17},
                                        Field{"IID2", 80}};
    constexpr std::array security{Field{"CLAS", 1},
                                  Field{"CLSY", 2},
                                  Field{"CODE", 11},
                                  Field{"CTLH", 2},
                                  Field{"REL", 20},
                                  Field{"DCTP", 2},
                                  Field{"DCDT", 8},
                                  Field{"DCXM", 4},
                                  Field{"DG", 1},
                                  Field{"DGDT", 8},
                                  Field{"CLTX", 43},
                                  Field{"CATP", 1},
                                  Field{"CAUT", 40},
                                  Field{"CRSN", 1},
                                  Field{"SRDT", 8},
                                  Field{"CTLN", 15}};
    constexpr std::array des_text{Field{"DESSHDT", 20},
                                  Field{"DESSHRP", 40},
                                  Field{"DESSHSI", 60},
                                  Field{"DESSHSV", 10},
                                  Field{"DESSHSD", 20},
                                  Field{"DESSHTN", 120},
                                  Field{"DESSHLPG", 125},
                                  Field{"DESSHLPT", 25},
                                  Field{"DESSHLI", 20},
                                  Field{"DESSHLIN", 120},
                                  Field{"DESSHABS", 200}};

    [[noreturn]] void malformed(std::string_view message) {
      throw std::runtime_error(std::string(message));
    }

    std::uint64_t decimal(std::string_view value) {
      std::uint64_t result = 0;
      const auto parsed = std::from_chars(value.data(), value.data() + value.size(), result);
      if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size())
        malformed("Invalid decimal NITF field");
      return result;
    }

    std::string decimal(std::uint64_t value, std::size_t width) {
      const auto digits = std::to_string(value);
      if (digits.size() > width) throw std::invalid_argument("NITF decimal field overflow");
      return std::string(width - digits.size(), '0') + digits;
    }

    std::string_view trimmed(std::string_view value) {
      const auto last = value.find_last_not_of(' ');
      return last == std::string_view::npos ? std::string_view{} : value.substr(0, last + 1);
    }

    class Cursor {
     public:
      explicit Cursor(std::string_view remaining) : remaining_(remaining) {}

      std::string_view take(std::size_t width) {
        if (width > remaining_.size()) malformed("Truncated NITF header");
        const auto value = remaining_.substr(0, width);
        remaining_.remove_prefix(width);
        return value;
      }

      std::uint64_t number(std::size_t width) { return decimal(take(width)); }

      void require(std::string_view expected) {
        if (take(expected.size()) != expected) malformed("Unexpected NITF header marker");
      }

      void profile(std::string_view expected, std::string_view message) {
        if (take(expected.size()) != expected) throw UnsupportedNitf(std::string(message));
      }

      void end() const {
        if (!remaining_.empty()) malformed("NITF header length disagrees with its fields");
      }

     private:
      std::string_view remaining_;
    };

    void read_field(Cursor& cursor,
                    HeaderFields& fields,
                    Field field,
                    std::string_view prefix = {}) {
      const auto name = std::string(prefix) + std::string(field.name);
      fields.emplace(name, trimmed(cursor.take(field.width)));
    }

    template <std::size_t N>
    void read_fields(Cursor& cursor,
                     HeaderFields& fields,
                     const std::array<Field, N>& specs,
                     std::string_view prefix = {}) {
      for (const auto& field : specs) read_field(cursor, fields, field, prefix);
    }

    std::string_view get(const HeaderFields& fields, std::string_view name) {
      const auto found = fields.find(name);
      return found == fields.end() ? std::string_view{} : std::string_view(found->second);
    }

    void append_field(std::string& out,
                      const HeaderFields& fields,
                      Field field,
                      std::string_view prefix = {}) {
      const auto name = std::string(prefix) + std::string(field.name);
      const auto value = get(fields, name);
      if (value.size() > field.width || value.find('\0') != std::string_view::npos)
        throw std::invalid_argument("Invalid NITF field " + name);
      out.append(value);
      out.append(field.width - value.size(), ' ');
    }

    template <std::size_t N>
    void append_fields(std::string& out,
                       const HeaderFields& fields,
                       const std::array<Field, N>& specs,
                       std::string_view prefix = {}) {
      for (const auto& field : specs) append_field(out, fields, field, prefix);
    }

    std::uint64_t file_size(int fd) {
      struct stat info {};
      if (::fstat(fd, &info) == -1)
        throw std::system_error(errno, std::generic_category(), "stat NITF");
      if (!S_ISREG(info.st_mode) || info.st_size < 0) malformed("NITF requires a regular file");
      return static_cast<std::uint64_t>(info.st_size);
    }

    std::string read_exact(int fd, std::uint64_t offset, std::size_t size) {
      std::string result(size, '\0');
      std::size_t done = 0;
      while (done < result.size()) {
        const ssize_t count = ::pread(fd,
                                      result.data() + done,
                                      result.size() - done,
                                      static_cast<off_t>(offset + done));
        if (count == -1 && errno == EINTR) continue;
        if (count == -1) throw std::system_error(errno, std::generic_category(), "read NITF");
        if (count == 0) malformed("Truncated NITF file");
        done += static_cast<std::size_t>(count);
      }
      return result;
    }

    struct SegmentLengths {
      std::uint64_t complexity;
      std::uint64_t file_header;
      std::uint64_t image_header;
      std::uint64_t image;
      std::uint64_t des_header;
      std::uint64_t xml;
    };

    SegmentLengths read_file(int fd, std::uint64_t size, HeaderFields& fields) {
      const auto prefix = read_exact(fd, 0, file_prefix_size);
      Cursor cursor(prefix);
      cursor.profile(signature, "Expected a NITF 2.1 container");
      const std::uint64_t complexity = cursor.number(2);
      cursor.require("BF01");
      read_fields(cursor, fields, file_identity);
      read_fields(cursor, fields, security, "FS");
      cursor.take(10);  // Copy number and number of copies.
      cursor.profile("0", "Encrypted NITF containers are unsupported");
      cursor.take(3);  // Binary background color.
      read_field(cursor, fields, {"ONAME", 24});
      read_field(cursor, fields, {"OPHONE", 18});
      if (cursor.number(12) != size) malformed("NITF file length does not match FL");
      const std::uint64_t header = cursor.number(6);
      cursor.end();
      if (header < prefix.size() || header > size) malformed("Invalid NITF HL");

      const auto table =
          read_exact(fd, prefix.size(), static_cast<std::size_t>(header) - prefix.size());
      Cursor segments(table);
      segments.profile("001", "SICD requires one NITF image segment");
      const std::uint64_t image_header = segments.number(6);
      const auto image = segments.number(10);
      segments.profile("000000000", "Additional NITF graphic or text segments are unsupported");
      segments.profile("001", "SICD requires one XML Data Extension Segment");
      const std::uint64_t des_header = segments.number(4);
      const auto xml = segments.number(9);
      segments.profile("0000000000000", "NITF reserved segments and file TREs are unsupported");
      segments.end();

      if (header + image_header + image + des_header + xml != size)
        malformed("NITF segment lengths do not span the file");
      if (xml == 0) malformed("Empty SICD XML Data Extension Segment");
      if (xml > max_xml_size) throw UnsupportedNitf("SICD XML exceeds the profile limit");
      return {complexity, header, image_header, image, des_header, xml};
    }

    bool unpadded(std::uint64_t block, std::uint64_t extent) {
      return extent <= max_explicit_block_size ? block == extent : block == 0;
    }

    ImageLayout read_image(std::string_view header, std::uint64_t bytes, HeaderFields& fields) {
      Cursor cursor(header);
      cursor.require("IM");
      read_fields(cursor, fields, image_identity);
      read_fields(cursor, fields, security, "IS");
      cursor.profile("0", "Encrypted SICD image segments are unsupported");
      read_field(cursor, fields, {"ISORCE", 42});
      const std::uint64_t rows = cursor.number(8);
      const std::uint64_t columns = cursor.number(8);
      if (rows == 0 || columns == 0) malformed("SICD has an empty image segment");
      if (rows > max_segment_bytes / pixel_bytes / columns)
        throw UnsupportedNitf("SICD image exceeds the single-segment limit");
      const ImageLayout layout(rows, columns);
      cursor.profile(
          "R  "
          "NODISPLY"
          "SAR     "
          "32"
          "R",
          "Expected a SICD complex-float32 image");
      cursor.profile("G", "Expected geographic SICD image corners");
      read_field(cursor, fields, {"IGEOLO", 60});
      const std::uint64_t comments = cursor.number(1);
      for (std::uint64_t index = 1; index <= comments; ++index) {
        const auto name = "ICOM" + std::to_string(index);
        read_field(cursor, fields, {name, 80});
      }
      cursor.profile("NC2", "Expected uncompressed SICD with two bands");
      for (const char band : {'I', 'Q'}) {
        cursor.profile("  ", "SICD display band labels are unsupported");
        if (trimmed(cursor.take(6)) != std::string_view(&band, 1))
          throw UnsupportedNitf("Expected SICD I then Q band descriptors");
        cursor.profile("N   0", "SICD band filters and LUTs are unsupported");
      }
      cursor.require("0");
      cursor.profile("P00010001", "Expected one pixel-interleaved SICD image block");
      const std::uint64_t width = cursor.number(4);
      const std::uint64_t height = cursor.number(4);
      if (!unpadded(width, columns) || !unpadded(height, rows))
        throw UnsupportedNitf("Padded SICD image blocks are unsupported");
      cursor.profile("32", "Expected 32 stored bits per SICD component");
      cursor.require("0010000000000000");  // IDLVL, IALVL and ILOC
      cursor.require("1.0 ");
      cursor.profile("0000000000", "SICD image TREs are unsupported");
      cursor.end();
      if (bytes != layout.bytes()) malformed("NITF image length differs from the pixel extent");
      return layout;
    }

    void read_des(std::string_view header, HeaderFields& fields) {
      Cursor cursor(header);
      cursor.require("DE");
      cursor.profile("XML_DATA_CONTENT         01", "Expected an XML_DATA_CONTENT DES");
      read_fields(cursor, fields, security, "DES");
      cursor.profile("0773", "Expected the full SICD XML DES subheader");
      const std::uint64_t checksum = cursor.number(5);
      if (checksum != 99999 && checksum > 65535) malformed("Invalid XML DES checksum");
      cursor.profile("XML     ", "Expected an XML SICD DES");
      read_fields(cursor, fields, des_text);
      cursor.end();
    }

    std::string make_image(ImageLayout layout, const HeaderFields& fields) {
      std::string header = "IM";
      append_fields(header, fields, image_identity);
      append_fields(header, fields, security, "IS");
      header += '0';
      append_field(header, fields, {"ISORCE", 42});
      header += decimal(layout.rows, 8) + decimal(layout.columns, 8);
      header +=
          "R  "
          "NODISPLY"
          "SAR     "
          "32"
          "R"
          "G";
      append_field(header, fields, {"IGEOLO", 60});

      std::string comments;
      std::size_t count = 0;
      for (std::size_t index = 1; index <= 9; ++index) {
        const auto name = "ICOM" + std::to_string(index);
        if (!fields.contains(name)) continue;
        if (index != ++count)
          throw std::invalid_argument("NITF image comments must be consecutive");
        append_field(comments, fields, {name, 80});
      }
      header += decimal(count, 1) + comments;
      header +=
          "NC2"            // Uncompressed, two bands.
          "  I     N   0"  // In-phase, no filter or lookup table.
          "  Q     N   0"  // Quadrature, no filter or lookup table.
          "0P00010001";    // Pixel interleave, one block.
      header += decimal(layout.block_width(), 4) + decimal(layout.block_height(), 4);
      header +=
          "32"
          "0010000000000000"
          "1.0 "
          "0000000000";
      return header;
    }

    std::string make_des(const HeaderFields& fields) {
      std::string header = "DEXML_DATA_CONTENT         01";
      append_fields(header, fields, security, "DES");
      header += "077399999XML     ";
      append_fields(header, fields, des_text);
      return header;
    }
    template <std::size_t N>
    bool known(std::string_view name, const std::array<Field, N>& specs) {
      return std::any_of(specs.begin(), specs.end(), [name](const Field& spec) {
        return name == spec.name;
      });
    }

    bool security_field(std::string_view name, std::string_view prefix) {
      return name.starts_with(prefix) && known(name.substr(prefix.size()), security);
    }

    void validate_fields(const NitfFields& fields) {
      for (const auto& [name, value] : fields.file) {
        if (!known(name, file_identity) && !security_field(name, "FS") && name != "ONAME" &&
            name != "OPHONE")
          throw UnsupportedNitf("Unsupported NITF file field " + name);
      }
      for (const auto& [name, value] : fields.image) {
        const bool comment = name.size() == 5 && name.starts_with("ICOM") && name.back() >= '1' &&
                             name.back() <= '9';
        if (!known(name, image_identity) && !security_field(name, "IS") && name != "ISORCE" &&
            name != "IGEOLO" && !comment)
          throw UnsupportedNitf("Unsupported NITF image field " + name);
      }
      for (const auto& [name, value] : fields.des)
        if (!known(name, des_text) && !security_field(name, "DES"))
          throw UnsupportedNitf("Unsupported NITF DES field " + name);

      const auto printable = [](std::string_view value, bool utf8) {
        return std::all_of(value.begin(), value.end(), [utf8](unsigned char byte) {
          return byte >= 0x20 && byte != 0x7f && (utf8 || byte < 0x7f);
        });
      };
      for (const auto& [name, value] : fields.file)
        if (!printable(value, false)) throw std::invalid_argument("Invalid NITF text " + name);
      for (const auto& [name, value] : fields.image)
        if (!printable(value, false)) throw std::invalid_argument("Invalid NITF text " + name);
      for (const auto& [name, value] : fields.des) {
        const bool utf8 = name == "DESSHRP" || name == "DESSHSI" || name == "DESSHABS";
        if (!printable(value, utf8)) throw std::invalid_argument("Invalid NITF text " + name);
      }
      const auto date_time = [](std::string_view date) {
        return date.size() == 14 && date.find_first_not_of("0123456789") == date.npos;
      };
      if (trimmed(get(fields.file, "OSTAID")).empty() || !date_time(get(fields.file, "FDT")) ||
          !date_time(get(fields.image, "IDATIM")) || !get(fields.image, "IID1").starts_with("SICD"))
        throw std::invalid_argument("Missing or invalid NITF product identifier or time");

      constexpr std::string_view classifications = "URCST";
      const auto level = [classifications](const HeaderFields& scope, std::string_view name) {
        const auto field = get(scope, name);
        const auto rank = classifications.find(field);
        if (field.size() != 1 || rank == classifications.npos)
          throw std::invalid_argument("Missing or invalid NITF security classification");
        return rank;
      };
      const std::size_t file_rank = level(fields.file, "FSCLAS");
      if (file_rank < level(fields.image, "ISCLAS") || file_rank < level(fields.des, "DESCLAS"))
        throw std::invalid_argument("NITF file classification is below a segment classification");
    }
  }  // namespace

  NitfProduct read_nitf(int fd) {
    NitfFields fields;
    const SegmentLengths lengths = read_file(fd, file_size(fd), fields.file);
    const auto image = read_exact(fd, lengths.file_header, lengths.image_header);
    const ImageLayout layout = read_image(image, lengths.image, fields.image);
    if ((!layout.block_width() || !layout.block_height()) && lengths.complexity != 9)
      malformed("A zero-sized NITF block field requires CLEVEL 09");
    const std::uint64_t image_offset = lengths.file_header + lengths.image_header;
    const std::uint64_t des_offset = image_offset + lengths.image;
    read_des(read_exact(fd, des_offset, lengths.des_header), fields.des);
    try {
      validate_fields(fields);
    } catch (const std::invalid_argument& error) {
      malformed(error.what());
    }
    auto xml = read_exact(fd, des_offset + lengths.des_header, lengths.xml);
    return {layout, image_offset, std::move(xml), std::move(fields)};
  }

  NitfHeaders make_nitf_headers(ImageLayout layout,
                                const NitfFields& fields,
                                std::uint64_t xml_size) {
    if (xml_size == 0 || xml_size > max_xml_size)
      throw std::invalid_argument("SICD XML size exceeds the profile");
    validate_fields(fields);
    auto image = make_image(layout, fields.image);
    auto des = make_des(fields.des);
    const std::string table = "001" + decimal(image.size(), 6) + decimal(layout.bytes(), 10) +
                              "000000000001" + decimal(des.size(), 4) + decimal(xml_size, 9) +
                              "0000000000000";
    const std::size_t header_size = file_prefix_size + table.size();

    // Complexity level 9 is required for the zero block-size sentinel.
    std::string file(signature);
    file += layout.block_width() && layout.block_height() ? "07BF01" : "09BF01";
    append_fields(file, fields.file, file_identity);
    append_fields(file, fields.file, security, "FS");
    file += "00000000000";
    file.append(3, '\0');
    append_field(file, fields.file, {"ONAME", 24});
    append_field(file, fields.file, {"OPHONE", 18});
    file += decimal(header_size + image.size() + layout.bytes() + des.size() + xml_size, 12);
    file += decimal(header_size, 6) + table;
    return {std::move(file), std::move(image), std::move(des)};
  }
}  // namespace curf::io::sicd::detail
