// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Declares the plug-in ABI and the loader that opens, verifies and
 * registers plug-in libraries.
 *
 * A plug-in shared library exports curf_plugin_manifest and
 * curf_plugin_register with C linkage; the first half of this header is
 * valid C.
 */
#pragma once

#include <stdint.h>

#if defined(__cplusplus)
namespace curf {
  class Registry;
}
/** The registry a plug-in registers into, opaque to C callers. */
typedef curf::Registry curf_registry;
extern "C" {
#else
struct curf_registry;
typedef struct curf_registry curf_registry;
#endif

/** Plug-in ABI major version; the loader rejects a plug-in built against another major. */
#define CURF_PLUGIN_ABI_MAJOR 2
/** Plug-in ABI minor version. */
#define CURF_PLUGIN_ABI_MINOR 0
/** Exports a plug-in's C entry points from its shared library. */
#if defined(_WIN32)
#define CURF_PLUGIN_ENTRY __declspec(dllexport)
#else
#define CURF_PLUGIN_ENTRY __attribute__((visibility("default")))
#endif

/**
 * Build identity of a plug-in, or of the SDK in curf_host_info. All strings
 * are nonempty and NUL-terminated within their array. Reserved fields are
 * zero. struct_size is sizeof(struct curf_plugin_manifest).
 */
struct curf_plugin_manifest {
  uint32_t struct_size;
  uint16_t abi_major;             ///< CURF_PLUGIN_ABI_MAJOR; must equal the SDK's
  uint16_t abi_minor;             ///< CURF_PLUGIN_ABI_MINOR; at most the SDK's
  uint64_t feature_flags;         ///< features the plug-in needs; each bit must be supported
  uint32_t cuda_runtime_version;  ///< CUDART_VERSION, major * 1000 + minor * 10
  uint32_t libstdcxx_abi;         ///< libstdc++ dual-ABI setting, 1 for the C++11 ABI
  uint32_t matx_index_bits;       ///< MatX index width in bits
  uint32_t reserved;
  char name[128];                 ///< characters A-Z a-z 0-9 . _ + -
  char version[32];               ///< numeric major.minor.patch
  char sdk_version[32];           ///< version of the SDK built against
  char sdk_config_id[65];         ///< 64 hex digits: the SDK build configuration's SHA-256 ID
  char sdk_revision[41];          ///< source revision of the SDK built against
  char build_id[65];              ///< 64 hex digits: this build configuration's SHA-256 ID
  char cuda_toolkit_version[32];  ///< its major must equal the SDK's
  char matx_version[32];
  char cccl_version[32];
  char compiler_id[32];       ///< CMake C++ compiler ID, such as "GNU"
  char compiler_version[32];  ///< its major must equal the SDK's
  /** CMake CUDA architecture list such as "80;90-real"; a plug-in covers every SDK entry. */
  char cuda_architectures[128];
};

/**
 * The loading SDK's identity and supported feature flags, passed to registration. This SDK
 * defines no feature flags, so supported_features is zero and the loader refuses a plug-in whose
 * manifest sets any feature_flags bit.
 */
struct curf_host_info {
  uint32_t struct_size;
  uint32_t reserved;
  uint64_t supported_features;
  struct curf_plugin_manifest sdk;  ///< the SDK's own build identity
};

/** Type of curf_plugin_manifest. */
typedef const struct curf_plugin_manifest* (*curf_manifest_function)(void);
/**
 * Type of curf_plugin_register and of built-in registration callbacks.
 * Returns zero on success.
 */
typedef int (*curf_register_function)(curf_registry* registry, const struct curf_host_info* host);

/**
 * Plug-in entry point: the plug-in's build identity, in storage that lives as
 * long as the library. The loader calls it before curf_plugin_register.
 */
CURF_PLUGIN_ENTRY const struct curf_plugin_manifest* curf_plugin_manifest(void);
/**
 * Plug-in entry point: add the plug-in's types with Registry::add_model and
 * add_stage. Called once, inside one registry transaction, after the manifest
 * is accepted. Returns zero on success; a nonzero result or any failed add
 * rolls the plug-in's additions back.
 */
CURF_PLUGIN_ENTRY int curf_plugin_register(curf_registry* registry,
                                           const struct curf_host_info* host);

#if defined(__cplusplus)
}

#include <cstddef>
#include <curf/core/status.hpp>

#if defined(_WIN32)
#if defined(CURF_RUNTIME_BUILD)
#define CURF_RUNTIME_EXPORT __declspec(dllexport)
#else
#define CURF_RUNTIME_EXPORT __declspec(dllimport)
#endif
#else
#define CURF_RUNTIME_EXPORT __attribute__((visibility("default")))
#endif

namespace curf {
  /** Error detail belongs to the caller; Status messages use static storage. */
  struct PluginError {
    char message[512]{};
  };

  /** Where a loaded plug-in came from: resolved path, SHA-256 and manifest copy. */
  struct PluginProvenance {
    const char* resolved_path;
    const char* sha256;
    const struct curf_plugin_manifest* manifest;
  };

  /** Search directories and limits for PluginLoader. */
  struct LoaderOptions {
    /** Absolute directory or null. The loader does not infer a current directory. */
    const char* installed_directory = nullptr;
    bool use_environment_path = false;           ///< Search CURF_PLUGIN_PATH before it.
    std::size_t maximum_libraries = 64;          ///< most plug-in libraries loaded at once
    std::size_t maximum_file_bytes = 268435456;  ///< largest plug-in file accepted
  };

  /** One plug-in to load. The strings are borrowed for the load call. */
  struct PluginRequest {
    /** Absolute path, or a basename resolved in the explicit authorized directories. */
    const char* path;
    const char* sha256 = nullptr;  ///< null, or exactly 64 lowercase/uppercase hex digits
    bool allow_override = false;   ///< May replace already registered type names.
  };

  /** This SDK build's identity, as passed to registration callbacks. */
  CURF_RUNTIME_EXPORT curf_host_info plugin_host_info() noexcept;
  /**
   * Check that `plugin` can run in the `host` build: structure sizes, zero
   * reserved fields, terminated strings, ABI major (equal) and minor (not
   * newer), feature flags, SDK version, configuration ID and revision, CUDA
   * toolkit and runtime majors, MatX and CCCL versions, compiler family and
   * major, libstdc++ ABI, MatX index width, and every SDK CUDA architecture.
   * Any mismatch returns not_supported with the reason in `error`.
   */
  CURF_RUNTIME_EXPORT Status validate_plugin_manifest(const struct curf_plugin_manifest& plugin,
                                                      const curf_host_info& host,
                                                      PluginError& error) noexcept;

  /**
   * Opens, verifies and registers plug-in libraries into a borrowed Registry,
   * which must outlive the loader. Linux only. Setup calls require external
   * serialization. Libraries and sealed file descriptors remain loaded for
   * process lifetime, including registration failures.
   */
  class CURF_RUNTIME_EXPORT PluginLoader {
   public:
    /** Creates a loader that registers into `registry` under `options`. */
    explicit PluginLoader(Registry& registry, const LoaderOptions& options = {}) noexcept;
    ~PluginLoader();
    PluginLoader(const PluginLoader&) = delete;
    PluginLoader& operator=(const PluginLoader&) = delete;

    /**
     * Load one plug-in. An absolute path is opened without following
     * symlinks; a basename is searched in CURF_PLUGIN_PATH (when enabled)
     * and then installed_directory, stopping at the first existing file. The
     * loader snapshots the file, checks the SHA-256 pin, its dependencies and
     * the manifest, and runs curf_plugin_register as one registry
     * transaction. Refusals, with detail in `detail`:
     * - invalid_argument: an empty, relative or dot path, a malformed pin or
     *   a pin that differs, a world-writable or foreign-owned file or
     *   directory, a missing or foreign entry point, or a registration
     *   failure (the registry's status is returned).
     * - not_supported: an incompatible manifest (validate_plugin_manifest) or
     *   a private dependency the sealed snapshot cannot resolve.
     * - work_limit: maximum_libraries or maximum_file_bytes exceeded.
     * - io_error: a file not found or unreadable, or dlopen failure.
     */
    Status load(const PluginRequest& request, PluginError& detail) noexcept;
    /** Number of successfully loaded plug-ins. */
    std::size_t size() const noexcept;
    /**
     * Provenance of loaded plug-in `index`; invalid_argument out of range.
     * Borrowed provenance stays valid until this loader is destroyed. Output
     * is unchanged on failure. No unload operation is provided.
     */
    Status provenance(std::size_t index, PluginProvenance& out) const noexcept;

   private:
    struct Impl;
    Impl* impl_ = nullptr;
    Registry* registry_;
    LoaderOptions options_;
  };
}  // namespace curf
#endif
