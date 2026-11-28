// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The JSON reader and writer: recursive descent over RFC 8259 text, numbers through
 * std::from_chars and std::to_chars (locale-independent and exact).
 */
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <curf_internal/json.hpp>
#include <system_error>

namespace curf::internal {
  namespace {
    class Reader {
     public:
      Reader(std::string_view source, int max_depth) : source_(source), max_depth_(max_depth) {}

      bool document(JsonValue& value, std::string& error) {
        if (!parse_value(value, 0, error)) return false;
        skip_space();
        if (position_ != source_.size()) return fail("trailing text", error);
        return true;
      }

     private:
      bool fail(const char* what, std::string& error) const {
        error = std::string(what) + " at offset " + std::to_string(position_);
        return false;
      }

      void skip_space() {
        while (position_ < source_.size() &&
               (source_[position_] == ' ' || source_[position_] == '\n' ||
                source_[position_] == '\r' || source_[position_] == '\t'))
          ++position_;
      }

      bool next_is(char character) {
        skip_space();
        return position_ < source_.size() && source_[position_] == character;
      }

      bool literal(std::string_view word) {
        if (source_.substr(position_, word.size()) != word) return false;
        position_ += word.size();
        return true;
      }

      bool parse_hex4(std::uint32_t& code_unit) {
        if (position_ + 4 > source_.size()) return false;
        const char* first = source_.data() + position_;
        const std::from_chars_result parsed = std::from_chars(first, first + 4, code_unit, 16);
        if (parsed.ec != std::errc{} || parsed.ptr != first + 4) return false;
        position_ += 4;
        return true;
      }

      static void append_utf8(std::string& out, std::uint32_t code_point) {
        if (code_point < 0x80) {
          out.push_back(static_cast<char>(code_point));
        } else if (code_point < 0x800) {
          out.push_back(static_cast<char>(0xC0 | (code_point >> 6)));
          out.push_back(static_cast<char>(0x80 | (code_point & 0x3F)));
        } else if (code_point < 0x10000) {
          out.push_back(static_cast<char>(0xE0 | (code_point >> 12)));
          out.push_back(static_cast<char>(0x80 | ((code_point >> 6) & 0x3F)));
          out.push_back(static_cast<char>(0x80 | (code_point & 0x3F)));
        } else {
          out.push_back(static_cast<char>(0xF0 | (code_point >> 18)));
          out.push_back(static_cast<char>(0x80 | ((code_point >> 12) & 0x3F)));
          out.push_back(static_cast<char>(0x80 | ((code_point >> 6) & 0x3F)));
          out.push_back(static_cast<char>(0x80 | (code_point & 0x3F)));
        }
      }

      // The escape after a backslash, appended to `out` as UTF-8.
      bool parse_escape(std::string& out, std::string& error) {
        if (position_ >= source_.size()) return fail("unterminated string", error);
        const char escaped = source_[position_++];
        switch (escaped) {
          case '"':
          case '\\':
          case '/':
            out.push_back(escaped);
            return true;
          case 'b':
            out.push_back('\b');
            return true;
          case 'f':
            out.push_back('\f');
            return true;
          case 'n':
            out.push_back('\n');
            return true;
          case 'r':
            out.push_back('\r');
            return true;
          case 't':
            out.push_back('\t');
            return true;
          case 'u':
            break;
          default:
            return fail("unknown escape", error);
        }
        std::uint32_t code_point = 0;
        if (!parse_hex4(code_point)) return fail("bad \\u escape", error);
        // A high surrogate must pair with a following \u low surrogate.
        if (code_point >= 0xD800 && code_point < 0xDC00) {
          std::uint32_t low = 0;
          if (!literal("\\u") || !parse_hex4(low) || low < 0xDC00 || low >= 0xE000)
            return fail("unpaired surrogate", error);
          code_point = 0x10000 + ((code_point - 0xD800) << 10) + (low - 0xDC00);
        } else if (code_point >= 0xDC00 && code_point < 0xE000) {
          return fail("unpaired surrogate", error);
        }
        append_utf8(out, code_point);
        return true;
      }

      bool parse_string(std::string& out, std::string& error) {
        if (!next_is('"')) return fail("expected a string", error);
        ++position_;
        out.clear();
        while (position_ < source_.size()) {
          const char character = source_[position_++];
          if (character == '"') return true;
          if (static_cast<unsigned char>(character) < 0x20)
            return fail("control character in a string", error);
          if (character != '\\') {
            out.push_back(character);
          } else if (!parse_escape(out, error)) {
            return false;
          }
        }
        return fail("unterminated string", error);
      }

      // Whether the next character, without skipping space, is one of `characters`.
      [[nodiscard]] bool next_char_in(std::string_view characters) const {
        return position_ < source_.size() &&
               characters.find(source_[position_]) != std::string_view::npos;
      }

      bool digits() {
        const std::size_t first = position_;
        while (position_ < source_.size() && source_[position_] >= '0' && source_[position_] <= '9')
          ++position_;
        return position_ > first;
      }

      // JSON grammar: -?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?
      bool parse_number(JsonValue& value, std::string& error) {
        const std::size_t start = position_;
        if (position_ < source_.size() && source_[position_] == '-') ++position_;
        if (position_ < source_.size() && source_[position_] == '0') {
          ++position_;
        } else if (!digits()) {
          return fail("expected a value", error);
        }
        if (position_ < source_.size() && source_[position_] == '.') {
          ++position_;
          if (!digits()) return fail("bad number", error);
        }
        if (next_char_in("eE")) {
          ++position_;
          if (next_char_in("+-")) ++position_;
          if (!digits()) return fail("bad number", error);
        }
        const std::string_view literal_text = source_.substr(start, position_ - start);
        const char* last = literal_text.data() + literal_text.size();
        const std::from_chars_result parsed =
            std::from_chars(literal_text.data(), last, value.number);
        if (parsed.ec != std::errc{} || parsed.ptr != last || !std::isfinite(value.number))
          return fail("bad number", error);
        value.kind = JsonValue::Kind::number;
        value.text = std::string(literal_text);
        return true;
      }

      bool parse_value(JsonValue& value, int depth, std::string& error) {
        if (depth > max_depth_) return fail("nesting too deep", error);
        skip_space();
        if (position_ >= source_.size()) return fail("unexpected end", error);
        const char first = source_[position_];
        if (first == '{') {
          ++position_;
          value.kind = JsonValue::Kind::object;
          if (next_is('}')) {
            ++position_;
            return true;
          }
          while (true) {
            std::string key;
            if (!parse_string(key, error)) return false;
            if (!next_is(':')) return fail("expected ':'", error);
            ++position_;
            JsonValue member;
            if (!parse_value(member, depth + 1, error)) return false;
            value.members.push_back(JsonMember{std::move(key), std::move(member)});
            if (next_is(',')) {
              ++position_;
              continue;
            }
            if (next_is('}')) {
              ++position_;
              return true;
            }
            return fail("expected ',' or '}'", error);
          }
        }
        if (first == '[') {
          ++position_;
          value.kind = JsonValue::Kind::array;
          if (next_is(']')) {
            ++position_;
            return true;
          }
          while (true) {
            JsonValue item;
            if (!parse_value(item, depth + 1, error)) return false;
            value.items.push_back(std::move(item));
            if (next_is(',')) {
              ++position_;
              continue;
            }
            if (next_is(']')) {
              ++position_;
              return true;
            }
            return fail("expected ',' or ']'", error);
          }
        }
        if (first == '"') {
          value.kind = JsonValue::Kind::string;
          return parse_string(value.text, error);
        }
        if (literal("true")) {
          value = JsonValue::of_bool(true);
          return true;
        }
        if (literal("false")) {
          value = JsonValue::of_bool(false);
          return true;
        }
        if (literal("null")) {
          value.kind = JsonValue::Kind::null;
          return true;
        }
        return parse_number(value, error);
      }

      std::string_view source_;
      int max_depth_;
      std::size_t position_ = 0;
    };

    void write_string(std::string_view text, std::string& out) {
      out.push_back('"');
      for (const char character : text) {
        switch (character) {
          case '"':
            out += "\\\"";
            break;
          case '\\':
            out += "\\\\";
            break;
          case '\n':
            out += "\\n";
            break;
          case '\t':
            out += "\\t";
            break;
          case '\r':
            out += "\\r";
            break;
          default:
            if (static_cast<unsigned char>(character) < 0x20) {
              const char hex[] = "0123456789abcdef";
              out += "\\u00";
              out.push_back(hex[(character >> 4) & 0xf]);
              out.push_back(hex[character & 0xf]);
            } else {
              out.push_back(character);
            }
        }
      }
      out.push_back('"');
    }

    bool scalar(const JsonValue& value) {
      return !value.is(JsonValue::Kind::array) && !value.is(JsonValue::Kind::object);
    }

    void write_value(const JsonValue& value, int indent, std::string& out) {
      const std::string inner(static_cast<std::size_t>(indent + 2), ' ');
      const std::string outer(static_cast<std::size_t>(indent), ' ');
      switch (value.kind) {
        case JsonValue::Kind::null:
          out += "null";
          return;
        case JsonValue::Kind::boolean:
          out += value.boolean ? "true" : "false";
          return;
        case JsonValue::Kind::number:
          out += value.text;
          return;
        case JsonValue::Kind::string:
          write_string(value.text, out);
          return;
        case JsonValue::Kind::array: {
          bool flat = true;
          for (const JsonValue& item : value.items) flat = flat && scalar(item);
          out.push_back('[');
          for (std::size_t i = 0; i < value.items.size(); ++i) {
            out += i == 0 ? "" : ",";
            out += flat ? (i == 0 ? "" : " ") : "\n" + inner;
            write_value(value.items[i], indent + 2, out);
          }
          if (!flat && !value.items.empty()) out += "\n" + outer;
          out.push_back(']');
          return;
        }
        case JsonValue::Kind::object:
          out.push_back('{');
          for (std::size_t i = 0; i < value.members.size(); ++i) {
            out += i == 0 ? "\n" : ",\n";
            out += inner;
            write_string(value.members[i].first, out);
            out += ": ";
            write_value(value.members[i].second, indent + 2, out);
          }
          if (!value.members.empty()) out += "\n" + outer;
          out.push_back('}');
          return;
      }
    }

    template <class Number>
    std::string number_text(Number value) {
      char buffer[64];
      const std::to_chars_result written = std::to_chars(buffer, buffer + sizeof(buffer), value);
      return {buffer, written.ptr};
    }
  }  // namespace

  const JsonValue* JsonValue::find(std::string_view key) const noexcept {
    if (kind != Kind::object) return nullptr;
    for (const auto& member : members)
      if (member.first == key) return &member.second;
    return nullptr;
  }

  bool JsonValue::as_u64(std::uint64_t& value) const noexcept {
    if (kind != Kind::number || text.empty()) return false;
    const std::from_chars_result parsed =
        std::from_chars(text.data(), text.data() + text.size(), value);
    return parsed.ec == std::errc{} && parsed.ptr == text.data() + text.size();
  }

  JsonValue JsonValue::of_bool(bool value) {
    JsonValue result;
    result.kind = Kind::boolean;
    result.boolean = value;
    return result;
  }

  JsonValue JsonValue::of_double(double value) {
    JsonValue result;
    result.kind = Kind::number;
    result.number = value;
    result.text = number_text(value);
    return result;
  }

  JsonValue JsonValue::of_u64(std::uint64_t value) {
    JsonValue result;
    result.kind = Kind::number;
    result.number = static_cast<double>(value);
    result.text = number_text(value);
    return result;
  }

  JsonValue JsonValue::of_i64(std::int64_t value) {
    JsonValue result;
    result.kind = Kind::number;
    result.number = static_cast<double>(value);
    result.text = number_text(value);
    return result;
  }

  JsonValue JsonValue::of_string(std::string_view value) {
    JsonValue result;
    result.kind = Kind::string;
    result.text = std::string(value);
    return result;
  }

  JsonValue JsonValue::array() {
    JsonValue result;
    result.kind = Kind::array;
    return result;
  }

  JsonValue JsonValue::object() {
    JsonValue result;
    result.kind = Kind::object;
    return result;
  }

  JsonValue& JsonValue::push(JsonValue item) {
    items.push_back(std::move(item));
    return *this;
  }

  JsonValue& JsonValue::add(std::string key, JsonValue value) {
    members.push_back(JsonMember{std::move(key), std::move(value)});
    return *this;
  }

  bool parse_json(std::string_view source, JsonValue& value, std::string& error, int max_depth) {
    value = JsonValue{};
    return Reader(source, max_depth).document(value, error);
  }

  std::string write_json(const JsonValue& value) {
    std::string out;
    write_value(value, 0, out);
    out.push_back('\n');
    return out;
  }

  std::string json_number(double value) {
    if (!std::isfinite(value)) return "null";
    char text[32];
    std::snprintf(text, sizeof(text), "%.17g", value);
    return text;
  }
}  // namespace curf::internal
