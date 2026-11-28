// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Native plug-in loader (Linux). A plug-in file is opened without following
// symlinks, copied into a sealed memfd while its SHA-256 is computed, checked
// for safe dependency resolution, then dlopen'ed from that snapshot. The
// manifest is validated before the plug-in's types are added to the Registry.
// Loaded libraries are never unloaded.
#include <dlfcn.h>
#include <elf.h>
#include <fcntl.h>
#include <link.h>
#include <linux/memfd.h>
#include <openssl/evp.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <array>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <curf/simulator/runtime/registry.hpp>
#include <memory>
#include <new>
#include <string>
#include <string_view>
#include <vector>

namespace curf {
  namespace {
    constexpr std::size_t kMaximumProcessLibraries = 128;

    struct PermanentLibrary {
      int descriptor = -1;
      void* module = nullptr;
    };

    // Process-lifetime records: there is deliberately no unload path, so
    // these trivial globals are never destroyed.
    std::array<PermanentLibrary, kMaximumProcessLibraries> permanent_libraries{};
    std::size_t permanent_count = 0;

    // Closes the file descriptor unless take() hands it off.
    struct Descriptor {
      int value = -1;

      Descriptor() = default;
      explicit Descriptor(int descriptor) : value(descriptor) {}
      ~Descriptor() {
        if (value >= 0) ::close(value);
      }
      Descriptor(const Descriptor&) = delete;
      Descriptor& operator=(const Descriptor&) = delete;

      int take() noexcept {
        const int result = value;
        value = -1;
        return result;
      }
    };

    struct Mapping {
      void* data = MAP_FAILED;
      std::size_t size = 0;
      ~Mapping() {
        if (data != MAP_FAILED) ::munmap(data, size);
      }
    };

    struct Digest {
      EVP_MD_CTX* value = EVP_MD_CTX_new();
      ~Digest() { EVP_MD_CTX_free(value); }
    };

    Status error(PluginError& detail, StatusCode code, const char* message) noexcept {
      std::snprintf(detail.message, sizeof(detail.message), "%s", message);
      return failure(code, "plug-in load failed; see PluginError");
    }

    // Report `operation` with the current errno text.
    Status system_error(PluginError& detail, const char* operation) noexcept {
      const int saved = errno;
      std::snprintf(detail.message,
                    sizeof(detail.message),
                    "%s: %s",
                    operation,
                    std::strerror(saved));
      return failure(StatusCode::io_error, "plug-in file operation failed; see PluginError");
    }

    bool bounded_text(const char* value, std::size_t maximum = 4096) noexcept {
      return (value != nullptr) && (value[0] != 0) && ::strnlen(value, maximum + 1) <= maximum;
    }

    // An absolute path with no empty, "." or ".." component.
    bool absolute_path(std::string_view path) noexcept {
      if (path.empty() || path.front() != '/' || path.size() > 4096) return false;
      if (path == "/") return true;
      std::size_t begin = 1;
      while (begin < path.size()) {
        const std::size_t end = path.find('/', begin);
        const std::string_view component =
            path.substr(begin, end == std::string_view::npos ? path.size() - begin : end - begin);
        if (component.empty() || component == "." || component == "..") return false;
        if (end == std::string_view::npos) return true;
        begin = end + 1;
      }
      return false;
    }

    Status check_directory(int descriptor, PluginError& detail) noexcept {
      struct stat identity {};
      if (::fstat(descriptor, &identity)) return system_error(detail, "fstat source directory");
      if (!S_ISDIR(identity.st_mode))
        return error(detail,
                     StatusCode::invalid_argument,
                     "source path component is not a directory");
      if (identity.st_mode & S_IWOTH)
        return error(detail, StatusCode::invalid_argument, "source directory is world-writable");
      return success();
    }

    // Open an absolute path one component at a time with O_NOFOLLOW, so no
    // symlink is followed and no directory on the way is world-writable. The
    // file must be a regular file owned by the effective user. `missing`
    // reports ENOENT so a search can move on to the next directory.
    Status open_source(const std::string& path,
                       Descriptor& file,
                       struct stat& identity,
                       PluginError& detail,
                       bool* missing = nullptr) {
      if (missing) *missing = false;
      Descriptor directory(::open("/", O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW));
      if (directory.value < 0) return system_error(detail, "open root directory");
      Status status = check_directory(directory.value, detail);
      if (!is_ok(status)) return status;

      std::size_t begin = 1;
      while (true) {
        const std::size_t end = path.find('/', begin);
        const std::string component =
            path.substr(begin, end == std::string::npos ? path.size() - begin : end - begin);
        const bool last = end == std::string::npos;
        const int descriptor =
            ::openat(directory.value,
                     component.c_str(),
                     O_RDONLY | O_CLOEXEC | O_NOFOLLOW | (last ? O_NONBLOCK : O_DIRECTORY));
        if (descriptor < 0) {
          if (missing) *missing = errno == ENOENT;
          if (errno == ENOENT) {
            std::snprintf(detail.message,
                          sizeof(detail.message),
                          "plug-in path does not exist: %s",
                          path.c_str());
            return failure(StatusCode::io_error, "plug-in file operation failed; see PluginError");
          }
          return system_error(detail, "open source component; symlinks are not permitted");
        }
        if (last) {
          file.value = descriptor;
          break;
        }
        ::close(directory.value);
        directory.value = descriptor;
        status = check_directory(directory.value, detail);
        if (!is_ok(status)) return status;
        begin = end + 1;
      }

      if (::fstat(file.value, &identity)) return system_error(detail, "fstat plug-in file");
      if (!S_ISREG(identity.st_mode))
        return error(detail, StatusCode::invalid_argument, "plug-in source is not a regular file");
      if (identity.st_mode & S_IWOTH)
        return error(detail, StatusCode::invalid_argument, "plug-in file is world-writable");
      if (identity.st_uid != ::geteuid())
        return error(detail, StatusCode::invalid_argument, "plug-in file belongs to another user");
      return success();
    }

    bool same_identity(const struct stat& left, const struct stat& right) noexcept {
      return left.st_dev == right.st_dev && left.st_ino == right.st_ino &&
             left.st_size == right.st_size && left.st_mode == right.st_mode &&
             left.st_uid == right.st_uid && left.st_gid == right.st_gid &&
             left.st_nlink == right.st_nlink && left.st_mtim.tv_sec == right.st_mtim.tv_sec &&
             left.st_mtim.tv_nsec == right.st_mtim.tv_nsec &&
             left.st_ctim.tv_sec == right.st_ctim.tv_sec &&
             left.st_ctim.tv_nsec == right.st_ctim.tv_nsec;
    }

    // Copy `source` into a new sealed memfd and write its lowercase hex
    // SHA-256 to `hash`. The hash then covers exactly the bytes dlopen loads,
    // and a source that changes during the copy is rejected.
    Status snapshot(int source,
                    const struct stat& before,
                    Descriptor& target,
                    char (&hash)[65],
                    PluginError& detail) noexcept {
      target.value = static_cast<int>(
          ::syscall(SYS_memfd_create, "curf-native-plugin", MFD_CLOEXEC | MFD_ALLOW_SEALING));
      if (target.value < 0) return system_error(detail, "memfd_create sealed snapshot");
      Digest digest;
      if (!digest.value)
        return error(detail, StatusCode::out_of_memory, "SHA-256 context allocation failed");
      if (EVP_DigestInit_ex(digest.value, EVP_sha256(), nullptr) != 1)
        return error(detail, StatusCode::internal, "SHA-256 initialization failed");

      std::array<unsigned char, 65536> bytes{};
      off_t remaining = before.st_size;
      while (remaining > 0) {
        const auto requested = static_cast<std::size_t>(remaining < static_cast<off_t>(bytes.size())
                                                            ? remaining
                                                            : static_cast<off_t>(bytes.size()));
        ssize_t read_count;
        do {
          read_count = ::read(source, bytes.data(), requested);
        } while (read_count < 0 && errno == EINTR);
        if (read_count < 0) return system_error(detail, "read plug-in source");
        if (!read_count)
          return error(detail,
                       StatusCode::io_error,
                       "plug-in source was truncated during its snapshot");

        std::size_t written = 0;
        while (written < static_cast<std::size_t>(read_count)) {
          ssize_t write_count;
          do {
            write_count = ::write(target.value,
                                  bytes.data() + written,
                                  static_cast<std::size_t>(read_count) - written);
          } while (write_count < 0 && errno == EINTR);
          if (write_count < 0) return system_error(detail, "write plug-in snapshot");
          if (!write_count)
            return error(detail, StatusCode::io_error, "plug-in snapshot write made no progress");
          written += static_cast<std::size_t>(write_count);
        }
        if (EVP_DigestUpdate(digest.value, bytes.data(), static_cast<std::size_t>(read_count)) != 1)
          return error(detail, StatusCode::internal, "SHA-256 update failed");
        remaining -= read_count;
      }

      struct stat after {};
      if (::fstat(source, &after)) return system_error(detail, "fstat source after snapshot");
      if (!same_identity(before, after))
        return error(detail,
                     StatusCode::io_error,
                     "plug-in source identity changed during its snapshot");
      if (::fcntl(target.value,
                  F_ADD_SEALS,
                  F_SEAL_WRITE | F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_SEAL))
        return system_error(detail, "seal plug-in snapshot");

      std::array<unsigned char, 32> digest_bytes{};
      unsigned digest_size = 0;
      if (EVP_DigestFinal_ex(digest.value, digest_bytes.data(), &digest_size) != 1 ||
          digest_size != digest_bytes.size())
        return error(detail, StatusCode::internal, "SHA-256 finalization failed");
      constexpr char digits[] = "0123456789abcdef";
      for (std::size_t i = 0; i < digest_bytes.size(); ++i) {
        hash[2 * i] = digits[digest_bytes[i] >> 4];
        hash[2 * i + 1] = digits[digest_bytes[i] & 15];
      }
      hash[64] = 0;
      return success();
    }

    bool hash_valid(const char* hash) noexcept {
      if (!hash || ::strnlen(hash, 65) != 64) return false;
      for (unsigned i = 0; i < 64; ++i)
        if ((hash[i] < '0' || hash[i] > '9') && (hash[i] < 'a' || hash[i] > 'f') &&
            (hash[i] < 'A' || hash[i] > 'F'))
          return false;
      return true;
    }

    // Case-insensitive compare of a valid pin against a lowercase hash.
    bool hash_matches(const char* requested, const char* actual) noexcept {
      for (unsigned i = 0; i < 64; ++i) {
        char digit = requested[i];
        if (digit >= 'A' && digit <= 'F') digit = static_cast<char>(digit - 'A' + 'a');
        if (digit != actual[i]) return false;
      }
      return true;
    }

    // [offset, offset + count) lies inside a buffer of `size` bytes.
    bool in_bounds(std::uint64_t offset, std::uint64_t count, std::size_t size) noexcept {
      return offset <= size && count <= size - offset;
    }

    // Check that dlopen can resolve every DT_NEEDED dependency of the sealed
    // ELF snapshot without searching relative to it. The snapshot is opened as
    // /proc/self/fd/N, so $ORIGIN or a relative RUNPATH would resolve against
    // /proc rather than the plug-in's directory. A dependency is accepted
    // when it is already loaded, is an absolute path, or exists as a regular
    // file in an absolute RUNPATH (or RPATH) directory.
    Status dependency_policy(int descriptor, std::size_t size, PluginError& detail) {
      Mapping mapping{::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, descriptor, 0), size};
      if (mapping.data == MAP_FAILED) return system_error(detail, "map sealed ELF snapshot");
      const auto* bytes = static_cast<const unsigned char*>(mapping.data);

      // ELF header and program headers.
      Elf64_Ehdr header{};
      if (size < sizeof(header))
        return error(detail,
                     StatusCode::invalid_argument,
                     "plug-in source is not an ELF shared library");
      std::memcpy(&header, bytes, sizeof(header));
#if defined(__x86_64__)
      constexpr int machine = EM_X86_64;
#elif defined(__aarch64__)
      constexpr int machine = EM_AARCH64;
#else
#error "The native loader supports Linux x86_64 and aarch64 only."
#endif
      if (std::memcmp(header.e_ident, ELFMAG, SELFMAG) != 0 ||
          header.e_ident[EI_CLASS] != ELFCLASS64 || header.e_ident[EI_DATA] != ELFDATA2LSB ||
          header.e_type != ET_DYN || header.e_machine != machine ||
          header.e_phentsize != sizeof(Elf64_Phdr) || !header.e_phnum || header.e_phnum > 256 ||
          !in_bounds(header.e_phoff,
                     static_cast<std::uint64_t>(header.e_phnum) * sizeof(Elf64_Phdr),
                     size))
        return error(detail,
                     StatusCode::invalid_argument,
                     "plug-in ELF format, machine or program headers are unsupported");
      std::array<Elf64_Phdr, 256> programs{};
      std::memcpy(programs.data(), bytes + header.e_phoff, header.e_phnum * sizeof(Elf64_Phdr));

      // Dynamic table: dependencies, string table and search path.
      const Elf64_Phdr* dynamic = nullptr;
      for (unsigned i = 0; i < header.e_phnum; ++i)
        if (programs[i].p_type == PT_DYNAMIC) dynamic = &programs[i];
      if (!dynamic || !in_bounds(dynamic->p_offset, dynamic->p_filesz, size) ||
          dynamic->p_filesz % sizeof(Elf64_Dyn) || dynamic->p_filesz / sizeof(Elf64_Dyn) > 4096)
        return error(detail, StatusCode::invalid_argument, "plug-in ELF dynamic table is invalid");
      std::vector<Elf64_Xword> needed;
      Elf64_Addr string_address = 0;
      Elf64_Xword string_size = 0;
      Elf64_Xword runpath = 0, rpath = 0;
      bool has_runpath = false, has_rpath = false, terminated = false;
      for (std::size_t i = 0; i < dynamic->p_filesz / sizeof(Elf64_Dyn); ++i) {
        Elf64_Dyn item{};
        std::memcpy(&item, bytes + dynamic->p_offset + i * sizeof(item), sizeof(item));
        if (item.d_tag == DT_NULL) {
          terminated = true;
          break;
        }
        if (item.d_tag == DT_STRTAB) string_address = item.d_un.d_ptr;
        if (item.d_tag == DT_STRSZ) string_size = item.d_un.d_val;
        if (item.d_tag == DT_NEEDED) needed.push_back(item.d_un.d_val);
        if (item.d_tag == DT_RUNPATH) {
          runpath = item.d_un.d_val;
          has_runpath = true;
        }
        if (item.d_tag == DT_RPATH) {
          rpath = item.d_un.d_val;
          has_rpath = true;
        }
      }

      // DT_STRTAB is a virtual address; map it to a file offset through the
      // PT_LOAD segment that contains it.
      const char* strings = nullptr;
      for (unsigned i = 0; i < header.e_phnum; ++i) {
        const Elf64_Phdr& item = programs[i];
        if (item.p_type == PT_LOAD && string_address >= item.p_vaddr &&
            string_address - item.p_vaddr <= item.p_filesz &&
            string_size <= item.p_filesz - (string_address - item.p_vaddr) &&
            in_bounds(item.p_offset, item.p_filesz, size))
          strings = reinterpret_cast<const char*>(bytes + item.p_offset +
                                                  (string_address - item.p_vaddr));
      }
      if (!terminated || !strings || !string_size)
        return error(detail, StatusCode::invalid_argument, "plug-in ELF string table is invalid");
      auto string_at = [&](Elf64_Xword offset) -> const char* {
        return offset < string_size && std::memchr(strings + offset,
                                                   0,
                                                   static_cast<std::size_t>(string_size - offset))
                   ? strings + offset
                   : nullptr;
      };

      // The dynamic loader ignores DT_RPATH when DT_RUNPATH is present.
      const char* search = has_runpath ? string_at(runpath)
                           : has_rpath ? string_at(rpath)
                                       : nullptr;
      if ((has_runpath || has_rpath) && !search)
        return error(detail, StatusCode::invalid_argument, "plug-in ELF RUNPATH is invalid");
      bool relative_search = false;
      std::vector<std::string> absolute_search;
      if (search) {
        std::string_view paths(search);
        std::size_t begin = 0;
        do {
          const std::size_t end = paths.find(':', begin);
          const std::string_view path =
              paths.substr(begin,
                           end == std::string_view::npos ? paths.size() - begin : end - begin);
          if (!absolute_path(path) || path.find('$') != std::string_view::npos)
            relative_search = true;
          else
            absolute_search.emplace_back(path);
          if (end == std::string_view::npos) break;
          begin = end + 1;
        } while (true);
      }

      for (Elf64_Xword offset : needed) {
        const char* dependency = string_at(offset);
        if (!dependency || !dependency[0])
          return error(detail,
                       StatusCode::invalid_argument,
                       "plug-in ELF dependency name is invalid");
        if (std::strchr(dependency, '/') && !absolute_path(dependency))
          return error(detail,
                       StatusCode::not_supported,
                       "relative DT_NEEDED paths are unsupported for sealed plug-ins");
        void* loaded = ::dlopen(dependency, RTLD_NOW | RTLD_LOCAL | RTLD_NOLOAD);
        if (loaded) {
          // Balance the NOLOAD reference; the existing owner keeps it loaded.
          ::dlclose(loaded);
          continue;
        }
        if (std::strchr(dependency, '/')) continue;  // An absolute DT_NEEDED path.
        if (relative_search)
          return error(detail,
                       StatusCode::not_supported,
                       "unresolved private dependency uses relative or $ORIGIN RUNPATH; use an "
                       "absolute RUNPATH or load it before the plug-in");
        bool authorized = false;
        for (const std::string& directory : absolute_search) {
          const std::string candidate =
              directory == "/" ? directory + dependency : directory + '/' + dependency;
          struct stat identity {};
          if (::stat(candidate.c_str(), &identity) == 0 && S_ISREG(identity.st_mode)) {
            authorized = true;
            break;
          }
        }
        if (!authorized)
          return error(
              detail,
              StatusCode::not_supported,
              "unresolved bare private dependency has no existing absolute RUNPATH candidate; "
              "use an absolute DT_NEEDED path or load it before the plug-in");
      }
      return success();
    }

    // Find and open the requested plug-in file. An absolute path is used as
    // given; a basename is searched in CURF_PLUGIN_PATH (when enabled) and
    // then the installed directory.
    Status resolve_source(const PluginRequest& request,
                          const LoaderOptions& options,
                          std::string& resolved,
                          Descriptor& source,
                          struct stat& identity,
                          PluginError& detail) {
      if (request.path[0] == '/') {
        if (!absolute_path(request.path) || std::string_view(request.path) == "/")
          return error(
              detail,
              StatusCode::invalid_argument,
              "explicit plug-in path must be an absolute file path without dot components");
        resolved = request.path;
        return open_source(resolved, source, identity, detail);
      }

      if (std::strchr(request.path, '/') || !std::strcmp(request.path, ".") ||
          !std::strcmp(request.path, ".."))
        return error(detail,
                     StatusCode::invalid_argument,
                     "relative plug-in paths are unsupported; supply a basename or absolute path");
      std::vector<std::string> directories;
      if (options.use_environment_path) {
        const char* environment = std::getenv("CURF_PLUGIN_PATH");
        if (environment) {
          if (!bounded_text(environment, 65536))
            return error(detail,
                         StatusCode::invalid_argument,
                         "CURF_PLUGIN_PATH is empty or exceeds its byte limit");
          std::string_view paths(environment);
          std::size_t begin = 0;
          do {
            const std::size_t end = paths.find(':', begin);
            const std::string_view path =
                paths.substr(begin,
                             end == std::string_view::npos ? paths.size() - begin : end - begin);
            if (!absolute_path(path))
              return error(detail,
                           StatusCode::invalid_argument,
                           "CURF_PLUGIN_PATH contains an empty, relative or dot directory");
            if (directories.size() == 64)
              return error(detail,
                           StatusCode::work_limit,
                           "plug-in search directory count exceeds 64");
            directories.emplace_back(path);
            if (end == std::string_view::npos) break;
            begin = end + 1;
          } while (true);
        }
      }
      if (options.installed_directory) {
        if (!bounded_text(options.installed_directory) ||
            !absolute_path(options.installed_directory))
          return error(detail,
                       StatusCode::invalid_argument,
                       "installed plug-in directory must be absolute without dot components");
        directories.emplace_back(options.installed_directory);
      }

      for (const std::string& directory : directories) {
        resolved = directory == "/" ? directory + request.path : directory + '/' + request.path;
        bool missing = false;
        const Status status = open_source(resolved, source, identity, detail, &missing);
        if (is_ok(status)) return status;
        // Do not bypass a permissions, symlink or format failure by trying a later path.
        if (!missing) return status;
      }
      return error(detail,
                   StatusCode::io_error,
                   "plug-in basename was not found in an explicitly authorized search directory");
    }

    struct ProvenanceRecord {
      std::string path;
      std::string hash;
      struct curf_plugin_manifest manifest;
    };
  }  // namespace

  struct PluginLoader::Impl {
    std::vector<std::unique_ptr<ProvenanceRecord>> records;
  };

  PluginLoader::PluginLoader(Registry& registry, const LoaderOptions& options) noexcept
      : registry_(&registry), options_(options) {}

  PluginLoader::~PluginLoader() { delete impl_; }

  std::size_t PluginLoader::size() const noexcept { return impl_ ? impl_->records.size() : 0; }

  Status PluginLoader::provenance(std::size_t index, PluginProvenance& out) const noexcept {
    if (!impl_ || index >= impl_->records.size())
      return failure(StatusCode::invalid_argument, "plug-in provenance index is out of range");
    const ProvenanceRecord& item = *impl_->records[index];
    out = {item.path.c_str(), item.hash.c_str(), &item.manifest};
    return success();
  }

  Status PluginLoader::load(const PluginRequest& request, PluginError& detail) noexcept {
    detail = {};
    try {
      if (!bounded_text(request.path))
        return error(detail,
                     StatusCode::invalid_argument,
                     "plug-in request path is empty or exceeds 4096 bytes");
      if (request.sha256 && !hash_valid(request.sha256))
        return error(detail,
                     StatusCode::invalid_argument,
                     "SHA-256 pin must have exactly 64 hexadecimal digits");
      if (size() >= options_.maximum_libraries || permanent_count >= permanent_libraries.size())
        return error(detail,
                     StatusCode::work_limit,
                     "plug-in library count exceeds its setup limit");

      // Open, snapshot and vet the file.
      std::string resolved;
      Descriptor source;
      struct stat identity {};
      Status status = resolve_source(request, options_, resolved, source, identity, detail);
      if (!is_ok(status)) return status;
      if (identity.st_size <= 0 ||
          static_cast<std::uintmax_t>(identity.st_size) > options_.maximum_file_bytes)
        return error(detail,
                     StatusCode::work_limit,
                     "plug-in file size exceeds its setup limit or is zero");
      Descriptor copy;
      char hash[65]{};
      status = snapshot(source.value, identity, copy, hash, detail);
      if (!is_ok(status)) return status;
      if (request.sha256 && !hash_matches(request.sha256, hash))
        return error(detail,
                     StatusCode::invalid_argument,
                     "SHA-256 pin differs from the sealed loaded-byte snapshot");
      status = dependency_policy(copy.value, static_cast<std::size_t>(identity.st_size), detail);
      if (!is_ok(status)) return status;

      // Allocate everything the success path needs before dlopen, after which
      // the library can never be unloaded.
      if (!impl_) impl_ = new Impl;
      impl_->records.reserve(impl_->records.size() + 1);
      auto provenance = std::make_unique<ProvenanceRecord>();
      provenance->path = resolved;
      provenance->hash = hash;

      char snapshot_path[64]{};
      std::snprintf(snapshot_path, sizeof(snapshot_path), "/proc/self/fd/%d", copy.value);
      void* module = ::dlopen(snapshot_path, RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE);
      if (!module) {
        const char* problem = ::dlerror();
        std::snprintf(detail.message,
                      sizeof(detail.message),
                      "dlopen sealed snapshot; private dependencies need an absolute RUNPATH or "
                      "prior loading: %s",
                      problem ? problem : "unknown error");
        return failure(StatusCode::io_error, "plug-in native load failed; see PluginError");
      }
      // Keep the exact descriptor name and module alive before any plug-in call.
      permanent_libraries[permanent_count++] = {copy.take(), module};
      struct link_map* loaded_map = nullptr;
      if (::dlinfo(module, RTLD_DI_LINKMAP, reinterpret_cast<void*>(&loaded_map)) || !loaded_map ||
          !loaded_map->l_name || std::strcmp(loaded_map->l_name, snapshot_path) != 0)
        return error(detail,
                     StatusCode::internal,
                     "loaded module identity differs from its sealed descriptor path");

      // Both entry points must be defined by the snapshot itself, not by an
      // already loaded library that dlsym would also search.
      ::dlerror();
      auto manifest_function =
          reinterpret_cast<curf_manifest_function>(::dlsym(module, "curf_plugin_manifest"));
      if (::dlerror() || !manifest_function)
        return error(detail,
                     StatusCode::invalid_argument,
                     "plug-in manifest entry point is missing");
      Dl_info manifest_origin{};
      void* manifest_map = nullptr;
      if (!::dladdr1(reinterpret_cast<void*>(manifest_function),
                     &manifest_origin,
                     &manifest_map,
                     RTLD_DL_LINKMAP) ||
          manifest_map != loaded_map)
        return error(detail,
                     StatusCode::invalid_argument,
                     "plug-in manifest entry point is not defined by the sealed root module");
      ::dlerror();
      auto register_function =
          reinterpret_cast<curf_register_function>(::dlsym(module, "curf_plugin_register"));
      if (::dlerror() || !register_function)
        return error(detail,
                     StatusCode::invalid_argument,
                     "plug-in registration entry point is missing");
      Dl_info registration_origin{};
      void* registration_map = nullptr;
      if (!::dladdr1(reinterpret_cast<void*>(register_function),
                     &registration_origin,
                     &registration_map,
                     RTLD_DL_LINKMAP) ||
          registration_map != loaded_map)
        return error(detail,
                     StatusCode::invalid_argument,
                     "plug-in registration entry point is not defined by the sealed root module");

      // Both entry points are checked before either is called. The library's
      // static initializers have already run; plug-ins are trusted code.
      const struct curf_plugin_manifest* manifest = manifest_function();
      if (!manifest)
        return error(detail,
                     StatusCode::invalid_argument,
                     "plug-in manifest entry point returned null");
      // Read the declared size before copying the complete fixed-size structure.
      if (manifest->struct_size != sizeof(provenance->manifest))
        return error(detail, StatusCode::not_supported, "manifest structure size differs");
      std::memcpy(&provenance->manifest, manifest, sizeof(provenance->manifest));
      const curf_host_info host = plugin_host_info();
      status = validate_plugin_manifest(provenance->manifest, host, detail);
      if (!is_ok(status)) return status;
      status = registry_->register_plugin(register_function, host, request.allow_override);
      if (!is_ok(status)) {
        std::snprintf(detail.message,
                      sizeof(detail.message),
                      "registration rolled back: %s",
                      status.message);
        return status;
      }
      impl_->records.push_back(std::move(provenance));
      return success();
    } catch (const std::bad_alloc&) {
      return error(detail, StatusCode::out_of_memory, "plug-in setup allocation failed");
    } catch (...) {
      return error(detail,
                   StatusCode::internal,
                   "plug-in setup or native entry point threw an exception");
    }
  }
}  // namespace curf
