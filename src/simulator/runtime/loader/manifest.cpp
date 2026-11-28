// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Plug-in ABI compatibility. plugin_host_info() describes this SDK build;
// validate_plugin_manifest() accepts a plug-in only when its ABI, SDK
// configuration, toolchain majors and CUDA architectures match that build.
#include <cuda_runtime_api.h>

#include <array>
#include <charconv>
#include <cstdio>
#include <cstring>
#include <curf/sdk/build_config.hpp>
#include <curf/simulator/runtime/plugin.hpp>
#include <string_view>

namespace curf {
  namespace {
    Status mismatch(PluginError& error, const char* text) noexcept {
      std::snprintf(error.message, sizeof(error.message), "%s", text);
      return failure(StatusCode::not_supported,
                     "plug-in manifest is incompatible; see PluginError");
    }

    // Nonempty and NUL-terminated within the array.
    template <std::size_t N>
    bool terminated(const char (&text)[N]) noexcept {
      return std::memchr(text, 0, N) && text[0];
    }

    bool strings_valid(const struct curf_plugin_manifest& manifest) noexcept {
      return terminated(manifest.name) && terminated(manifest.version) &&
             terminated(manifest.sdk_version) && terminated(manifest.sdk_config_id) &&
             terminated(manifest.sdk_revision) && terminated(manifest.build_id) &&
             terminated(manifest.cuda_toolkit_version) && terminated(manifest.matx_version) &&
             terminated(manifest.cccl_version) && terminated(manifest.compiler_id) &&
             terminated(manifest.compiler_version) && terminated(manifest.cuda_architectures);
    }

    bool hex64(const char* text) noexcept {
      if (std::strlen(text) != 64) return false;
      for (unsigned i = 0; i < 64; ++i)
        if ((text[i] < '0' || text[i] > '9') && (text[i] < 'a' || text[i] > 'f') &&
            (text[i] < 'A' || text[i] > 'F'))
          return false;
      return true;
    }

    // Parse "major.minor.patch" (three decimal numbers) and return the major.
    bool version_major(const char* text, unsigned& major) noexcept {
      std::string_view value(text);
      std::size_t begin = 0;
      for (unsigned part = 0; part < 3; ++part) {
        const std::size_t end = value.find('.', begin);
        if ((part < 2 && end == std::string_view::npos) ||
            (part == 2 && end != std::string_view::npos))
          return false;
        const std::size_t stop = end == std::string_view::npos ? value.size() : end;
        unsigned number = 0;
        std::from_chars_result result =
            std::from_chars(value.data() + begin, value.data() + stop, number);
        if (result.ec != std::errc{} || result.ptr != value.data() + stop || begin == stop)
          return false;
        if (part == 0) major = number;
        begin = stop + 1;
      }
      return true;
    }

    // CUDA architectures from a CMake list such as "80;90-real;90-virtual".
    // `kinds` is a bit set: 1 = real (SASS) code, 2 = virtual (PTX) code.
    struct Architectures {
      struct Code {
        unsigned number;
        unsigned kinds;
      };
      std::array<Code, 64> values{};
      std::size_t count{};
    };

    // Rejects an architecture below 80 or a repeated code kind.
    bool architectures(const char* text, Architectures& out) noexcept {
      std::string_view value(text);
      std::size_t begin = 0;
      while (begin < value.size()) {
        const std::size_t end = value.find(';', begin);
        const std::size_t stop = end == std::string_view::npos ? value.size() : end;
        const std::string_view token = value.substr(begin, stop - begin);
        const std::size_t suffix_begin = token.find('-');
        const std::string_view digits = token.substr(0, suffix_begin);
        unsigned kinds = 3;  // An unsuffixed CMake target emits real code and PTX.
        if (suffix_begin != std::string_view::npos) {
          const std::string_view suffix = token.substr(suffix_begin);
          if (suffix == "-real")
            kinds = 1;
          else if (suffix == "-virtual")
            kinds = 2;
          else
            return false;
        }

        unsigned number = 0;
        std::from_chars_result result =
            std::from_chars(digits.data(), digits.data() + digits.size(), number);
        if (digits.empty() || result.ec != std::errc{} ||
            result.ptr != digits.data() + digits.size() || number < 80)
          return false;

        bool merged = false;
        for (std::size_t i = 0; i < out.count; ++i) {
          if (out.values[i].number != number) continue;
          if (out.values[i].kinds & kinds) return false;
          out.values[i].kinds |= kinds;
          merged = true;
          break;
        }
        if (!merged) {
          if (out.count == out.values.size()) return false;
          out.values[out.count++] = {number, kinds};
        }
        if (stop == value.size()) return true;
        begin = stop + 1;
      }
      return false;
    }

    template <std::size_t N>
    void copy(char (&target)[N], const char* source) noexcept {
      std::snprintf(target, N, "%s", source);
    }
  }  // namespace

  curf_host_info plugin_host_info() noexcept {
    curf_host_info host{};
    host.struct_size = sizeof(host);
    struct curf_plugin_manifest& sdk = host.sdk;
    sdk.struct_size = sizeof(sdk);
    sdk.abi_major = CURF_PLUGIN_ABI_MAJOR;
    sdk.abi_minor = CURF_PLUGIN_ABI_MINOR;
    sdk.cuda_runtime_version = CUDART_VERSION;
    sdk.libstdcxx_abi = CURF_SDK_LIBSTDCXX_ABI;
    sdk.matx_index_bits = CURF_SDK_MATX_INDEX_BITS;
    copy(sdk.name, "curf.sdk");
    copy(sdk.version, CURF_SDK_VERSION);
    copy(sdk.sdk_version, CURF_SDK_VERSION);
    copy(sdk.sdk_config_id, CURF_SDK_CONFIG_ID);
    copy(sdk.sdk_revision, CURF_SDK_SOURCE_REVISION);
    copy(sdk.build_id, CURF_SDK_CONFIG_ID);
    copy(sdk.cuda_toolkit_version, CURF_SDK_CUDA_VERSION);
    copy(sdk.matx_version, CURF_SDK_MATX_VERSION);
    copy(sdk.cccl_version, CURF_SDK_CCCL_VERSION);
    copy(sdk.compiler_id, CURF_SDK_COMPILER_ID);
    copy(sdk.compiler_version, CURF_SDK_COMPILER_VERSION);
    copy(sdk.cuda_architectures, CURF_SDK_CUDA_ARCHITECTURES);
    return host;
  }

  Status validate_plugin_manifest(const struct curf_plugin_manifest& plugin,
                                  const curf_host_info& host,
                                  PluginError& error) noexcept {
    error = {};

    // Structure and text.
    if (plugin.struct_size != sizeof(plugin) || host.struct_size != sizeof(host) ||
        host.sdk.struct_size != sizeof(host.sdk))
      return mismatch(error, "manifest or host structure size differs");
    if (plugin.reserved || host.reserved || host.sdk.reserved)
      return mismatch(error, "manifest reserved fields are nonzero");
    if (!strings_valid(plugin) || !strings_valid(host.sdk))
      return mismatch(error, "manifest text is empty or lacks bounded NUL termination");

    // ABI and exact SDK build.
    if (plugin.abi_major != host.sdk.abi_major) return mismatch(error, "plug-in ABI major differs");
    if (plugin.abi_minor > host.sdk.abi_minor)
      return mismatch(error, "plug-in needs a newer ABI minor");
    if (plugin.feature_flags & ~host.supported_features)
      return mismatch(error, "plug-in has unsupported feature flags");
    if (std::strcmp(plugin.sdk_version, host.sdk.sdk_version) != 0)
      return mismatch(error, "SDK version differs");
    if (!hex64(plugin.sdk_config_id) ||
        std::strcmp(plugin.sdk_config_id, host.sdk.sdk_config_id) != 0)
      return mismatch(error, "SDK configuration build ID differs");
    if (std::strcmp(plugin.sdk_revision, host.sdk.sdk_revision) != 0)
      return mismatch(error, "SDK source revision differs");
    if (!hex64(plugin.build_id))
      return mismatch(error, "plug-in build ID is not a SHA-256 configuration ID");

    // Toolchain. CUDART_VERSION is major * 1000 + minor * 10.
    unsigned major = 0, host_major = 0;
    if (!version_major(plugin.version, major))
      return mismatch(error, "plug-in version is not numeric major.minor.patch");
    if (!version_major(plugin.cuda_toolkit_version, major) ||
        !version_major(host.sdk.cuda_toolkit_version, host_major) || major != host_major)
      return mismatch(error, "CUDA toolkit major differs or its version is invalid");
    if (!plugin.cuda_runtime_version ||
        plugin.cuda_runtime_version / 1000 != host.sdk.cuda_runtime_version / 1000 ||
        plugin.cuda_runtime_version / 1000 != major)
      return mismatch(error, "CUDA runtime major differs");
    if (std::strcmp(plugin.matx_version, host.sdk.matx_version) != 0)
      return mismatch(error, "MatX version differs");
    if (std::strcmp(plugin.cccl_version, host.sdk.cccl_version) != 0)
      return mismatch(error, "CCCL version differs");
    if (std::strcmp(plugin.compiler_id, host.sdk.compiler_id) != 0)
      return mismatch(error, "compiler family differs");
    if (!version_major(plugin.compiler_version, major) ||
        !version_major(host.sdk.compiler_version, host_major) || major != host_major)
      return mismatch(error, "compiler major differs or its version is invalid");
    if (plugin.libstdcxx_abi != host.sdk.libstdcxx_abi)
      return mismatch(error, "libstdc++ ABI differs");
    if (plugin.matx_index_bits != host.sdk.matx_index_bits)
      return mismatch(error, "MatX index width differs");

    // Every SDK architecture and code kind must also be in the plug-in.
    Architectures required, provided;
    if (!architectures(host.sdk.cuda_architectures, required) ||
        !architectures(plugin.cuda_architectures, provided))
      return mismatch(error, "CUDA architecture list is invalid");
    for (std::size_t i = 0; i < required.count; ++i) {
      bool found = false;
      for (std::size_t j = 0; j < provided.count; ++j)
        found |= required.values[i].number == provided.values[j].number &&
                 (provided.values[j].kinds & required.values[i].kinds) == required.values[i].kinds;
      if (!found) return mismatch(error, "plug-in lacks a required SDK CUDA architecture");
    }

    for (const char* name = plugin.name; *name; ++name)
      if ((*name < 'a' || *name > 'z') && (*name < 'A' || *name > 'Z') &&
          (*name < '0' || *name > '9') && *name != '.' && *name != '_' && *name != '+' &&
          *name != '-')
        return mismatch(error, "plug-in name has invalid characters");
    return success();
  }
}  // namespace curf
