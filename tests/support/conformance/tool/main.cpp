// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief curf-conformance: command-line front end of the conformance kit.
 *
 * Loads subject and provider plug-ins into separate registries, runs
 * curf::testing::run and writes the JSON report. Exit 0 means complete,
 * 1 failed or pending evidence, 2 an argument, load or report error.
 */
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <curf/testing/conformance.hpp>
#include <exception>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace curf;
using namespace curf::testing;

namespace {
  struct Request {
    std::string path, hash;
    bool provider;
  };

  struct Arguments {
    std::vector<Request> requests;
    std::string type, case_name, report = "-";
    std::uint64_t timeout_ms = 10000;
    bool list_types = false, list_checks = false, help = false;
  };

  struct BadArguments : std::exception {
    const char* message;
    explicit BadArguments(const char* text) : message(text) {}
    [[nodiscard]] const char* what() const noexcept override { return message; }
  };

  void require(bool value, const char* message) {
    if (!value) throw BadArguments(message);
  }

  Arguments parse(int argc, char** argv) {
    Arguments result;
    bool have_type = false, have_case = false, have_report = false, have_timeout = false,
         have_device = false;
    bool can_hash = false;  // --sha256 may follow only a plug-in path.
    for (int i = 1; i < argc; ++i) {
      const std::string_view option = argv[i];
      const auto next_value = [&]() -> std::string {
        require(i + 1 < argc && (std::strncmp(argv[i + 1], "--", 2) != 0), "option has no value");
        return argv[++i];
      };

      if (option == "--plugin" || option == "--provider") {
        std::string path = next_value();
        require(!path.empty() && path.front() == '/', "plugin and provider paths must be absolute");
        require(result.requests.size() < 64, "too many plugin requests");
        result.requests.push_back({std::move(path), {}, option == "--provider"});
        can_hash = true;
        continue;
      }

      if (option == "--sha256") {
        require(can_hash && !result.requests.empty() && result.requests.back().hash.empty(),
                "--sha256 must follow one plugin or provider path exactly once");
        std::string hash = next_value();
        require(hash.size() == 64 &&
                    hash.find_first_not_of("0123456789abcdefABCDEF") == std::string::npos,
                "SHA-256 must contain 64 hexadecimal digits");
        result.requests.back().hash = std::move(hash);
        can_hash = false;
        continue;
      }

      can_hash = false;
      if (option == "--type") {
        require(!have_type, "duplicate --type");
        result.type = next_value();
        have_type = true;
      } else if (option == "--case") {
        require(!have_case, "duplicate --case");
        result.case_name = next_value();
        have_case = true;
      } else if (option == "--report") {
        require(!have_report, "duplicate --report");
        result.report = next_value();
        have_report = true;
      } else if (option == "--timeout-ms") {
        require(!have_timeout, "duplicate --timeout-ms");
        const std::string text = next_value();
        auto [end, error] =
            std::from_chars(text.data(), text.data() + text.size(), result.timeout_ms);
        require(error == std::errc{} && end == text.data() + text.size() && result.timeout_ms > 0 &&
                    result.timeout_ms <= 60000,
                "timeout must be an integer in [1,60000]");
        have_timeout = true;
      } else if (option == "--device") {
        require(!have_device && next_value() == "0", "only logical device 0 is accepted");
        have_device = true;
      } else if (option == "--list-types") {
        require(!result.list_types && !result.list_checks, "duplicate or conflicting list mode");
        result.list_types = true;
      } else if (option == "--list-checks") {
        require(!result.list_checks && !result.list_types, "duplicate or conflicting list mode");
        result.list_checks = true;
      } else if (option == "--help") {
        require(argc == 2, "--help must appear alone");
        result.help = true;
      } else
        throw BadArguments("unknown option or positional argument");
    }

    require(!result.type.empty() || !have_type, "type name is empty");
    require(!result.case_name.empty() || !have_case, "case name is empty");
    require(!result.report.empty(), "report path is empty");
    require(!(result.list_types || result.list_checks) || (!have_type && !have_case),
            "selectors are not valid with list mode");
    if (!result.help && !result.list_checks) {
      bool candidate = false;
      for (const Request& request : result.requests) candidate |= !request.provider;
      require(candidate, "at least one --plugin subject is required");
    }
    return result;
  }

  // JSON string literal with quotes, backslashes and control bytes escaped.
  std::string quote(const char* value) {
    std::string output = "\"";
    if (value)
      for (const auto* character = reinterpret_cast<const unsigned char*>(value); *character;
           ++character) {
        if (*character == '"' || *character == '\\') {
          output += '\\';
          output += static_cast<char>(*character);
        } else if (*character < 32) {
          char escaped[7]{};
          std::snprintf(escaped, sizeof(escaped), "\\u%04x", *character);
          output += escaped;
        } else
          output += static_cast<char>(*character);
      }
    return output + '"';
  }

  struct Row {
    std::string type, case_name, area, check, state, code, rule, reason, variant, provenance;
    bool applicable;
    double measured, expected;
    std::int64_t block_index, semantic_id;
  };

  struct Rows {
    std::vector<Row> values;
    static Status append(void* state, const ReportRow& row) noexcept {
      try {
        static_cast<Rows*>(state)->values.push_back(
            {row.type_name,
             row.case_name,
             check_name(row.area),
             row.check_name,
             state_name(row.state),
             status_name(row.status_code),
             row.rule ? row.rule : "",
             row.reason ? row.reason : "",
             row.variant_name ? row.variant_name : "",
             row.reference_provenance ? row.reference_provenance : "",
             row.applicable,
             row.measured,
             row.expected,
             row.block_index,
             row.semantic_id});
        return success();
      } catch (...) {
        return failure(StatusCode::out_of_memory, "report row copy failed");
      }
    }
  };

  // JSON has no non-finite numbers, so those are written as strings.
  void append_number(std::string& output, double value) {
    if (!std::isfinite(value)) {
      output += quote(std::isnan(value) ? "nan" : value > 0 ? "+inf" : "-inf");
      return;
    }
    char buffer[64]{};
    std::snprintf(buffer, sizeof(buffer), "%.17g", value);
    output += buffer;
  }

  void append_types(std::string& output,
                    Registry& registry,
                    const Arguments& args,
                    bool providers) {
    output += '[';
    for (std::size_t i = 0; i < registry.size(); ++i) {
      RegisteredType type{};
      const Status status = registry.at(i, type);
      if (!is_ok(status)) throw BadArguments(status.message);
      if (i) output += ',';
      output += "{\"name\":" + quote(type.name) +
                ",\"kind\":" + quote(type.kind == RegisteredKind::stage ? "stage" : "model");
      if (!providers)
        output += ",\"selected\":" +
                  std::string(args.type.empty() || args.type == type.name ? "true" : "false");
      output += '}';
    }
    output += ']';
  }

  void append_provenance(std::string& output, PluginLoader& loader, bool provider, bool& first) {
    for (std::size_t i = 0; i < loader.size(); ++i) {
      PluginProvenance item{};
      const Status status = loader.provenance(i, item);
      if (!is_ok(status)) throw BadArguments(status.message);
      if (!first) output += ',';
      first = false;
      output += "{\"role\":" + quote(provider ? "provider" : "subject") +
                ",\"path\":" + quote(item.resolved_path) + ",\"sha256\":" + quote(item.sha256) +
                ",\"name\":" + quote(item.manifest->name) + '}';
    }
  }

  // path "-" writes to stdout.
  void write_report(const std::string& path, const std::string& text) {
    FILE* file = path == "-" ? stdout : std::fopen(path.c_str(), "wb");
    require(file != nullptr, "cannot open report path");
    const bool complete =
        std::fwrite(text.data(), 1, text.size(), file) == text.size() && std::fflush(file) == 0;
    const int closed = file == stdout ? 0 : std::fclose(file);
    require(complete && closed == 0, "report write failed");
  }

  int execute(const Arguments& args) {
    if (args.help) {
      std::puts(
          "curf-conformance [--plugin ABSOLUTE_PATH [--sha256 HEX]]...\n"
          "                    [--provider ABSOLUTE_PATH [--sha256 HEX]]...\n"
          "                    [--type NAME] [--case NAME]\n"
          "                    [--list-types | --list-checks]\n"
          "                    [--report PATH|-] [--timeout-ms 1..60000] [--device 0]\n"
          "Exit 0: complete or list/help; 1: failed/required pending; 2: "
          "arguments/load/provider/report error.");
      return 0;
    }

    if (args.list_checks) {
      std::string output = R"({"schema_version":1,"checks":[)";
      for (std::size_t i = 0; i < kCheckCount; ++i) {
        if (i) output += ',';
        output += quote(check_name(static_cast<CheckId>(i)));
      }
      write_report(args.report, output + "]}\n");
      return 0;
    }

    Registry candidates, providers;
    PluginLoader candidate_loader(candidates), provider_loader(providers);
    for (const Request& request : args.requests) {
      PluginError detail;
      const Status status = (request.provider ? provider_loader : candidate_loader)
                                .load({request.path.c_str(),
                                       request.hash.empty() ? nullptr : request.hash.c_str(),
                                       false},
                                      detail);
      if (!is_ok(status)) {
        std::fprintf(stderr, "%s: %s: %s\n", request.path.c_str(), status.message, detail.message);
        return 2;
      }
    }

    std::string output =
        "{\"schema_version\":1,\"scope\":\"runtime-infrastructure\","
        "\"allocator_scope\":\"ExecCtx and legacy setup IAllocator calls; prepared setup uses "
        "separate actual pool snapshots; hidden allocations are not observed\",\"plugins\":[";
    bool first = true;
    append_provenance(output, candidate_loader, false, first);
    append_provenance(output, provider_loader, true, first);
    output += "],\"candidate_types\":";
    append_types(output, candidates, args, false);
    output += ",\"provider_types\":";
    append_types(output, providers, args, true);
    if (args.list_types) {
      write_report(args.report, output + "}\n");
      return 0;
    }

    Rows rows;
    ReportTotals totals;
    RunOptions options;
    options.type_name = args.type.empty() ? nullptr : args.type.c_str();
    options.case_name = args.case_name.empty() ? nullptr : args.case_name.c_str();
    options.timeout_ms = args.timeout_ms;
    const Status status = run(candidates, providers, options, {&rows, Rows::append}, totals);
    if (!is_ok(status)) {
      std::fprintf(stderr, "conformance: %s: %s\n", status_name(status.code), status.message);
      return 2;
    }

    output += ",\"rows\":[";
    for (std::size_t i = 0; i < rows.values.size(); ++i) {
      const Row& row = rows.values[i];
      if (i) output += ',';
      output += "{\"type\":" + quote(row.type.c_str()) +
                ",\"case\":" + quote(row.case_name.c_str()) +
                ",\"area\":" + quote(row.area.c_str()) + ",\"check\":" + quote(row.check.c_str()) +
                ",\"state\":" + quote(row.state.c_str()) +
                ",\"applicable\":" + (row.applicable ? "true" : "false") +
                ",\"variant\":" + quote(row.variant.c_str()) +
                ",\"block_index\":" + std::to_string(row.block_index) +
                ",\"reference_provenance\":" + quote(row.provenance.c_str()) +
                ",\"semantic_id\":" + std::to_string(row.semantic_id) +
                ",\"status_code\":" + quote(row.code.c_str()) + ",\"measured\":";
      append_number(output, row.measured);
      output += ",\"expected\":";
      append_number(output, row.expected);
      output +=
          ",\"rule\":" + quote(row.rule.c_str()) + ",\"reason\":" + quote(row.reason.c_str()) + '}';
    }
    output += R"(],"totals":{"passed":)" + std::to_string(totals.passed) +
              ",\"failed\":" + std::to_string(totals.failed) +
              ",\"pending\":" + std::to_string(totals.pending) +
              ",\"required_pending\":" + std::to_string(totals.required_pending) +
              "},\"complete\":" + (totals.complete ? "true" : "false") + "}\n";
    write_report(args.report, output);
    return totals.complete ? 0 : 1;
  }
}  // namespace

int main(int argc, char** argv) {
  try {
    return execute(parse(argc, argv));
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 2;
  } catch (...) {
    std::fputs("conformance setup failed\n", stderr);
    return 2;
  }
}
