// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Fixed-capacity registry that maps RNG namespace names to their hash IDs.
 */
#include <array>
#include <cstring>
#include <curf/core/rng.hpp>
#include <curf/core/status.hpp>
#include <new>
#include <utility>

namespace curf::rng {
  struct NamespaceRegistry::Impl {
    struct Record {
      std::uint64_t hash = 0;
      std::size_t bytes = 0;
      std::array<char, kMaxNamespaceBytes> name{};
    };
    std::unique_ptr<Record[]> records;
    std::size_t capacity = 0;
    std::size_t size = 0;
  };

  NamespaceRegistry::NamespaceRegistry() noexcept = default;
  NamespaceRegistry::~NamespaceRegistry() = default;
  NamespaceRegistry::NamespaceRegistry(NamespaceRegistry&&) noexcept = default;
  NamespaceRegistry& NamespaceRegistry::operator=(NamespaceRegistry&&) noexcept = default;

  Status NamespaceRegistry::create(std::size_t capacity, NamespaceRegistry& output) noexcept {
    if (capacity > kMaxNamespaces)
      return failure(StatusCode::work_limit, "RNG namespace capacity exceeds 4096 entries");

    try {
      NamespaceRegistry value;
      value.impl_ = std::make_unique<Impl>();
      if (capacity != 0) value.impl_->records = std::make_unique<Impl::Record[]>(capacity);
      value.impl_->capacity = capacity;
      output = std::move(value);
      return success();
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "RNG namespace registry allocation failed");
    } catch (...) {
      return failure(StatusCode::internal, "RNG namespace registry construction failed");
    }
  }

  Status NamespaceRegistry::register_namespace(const char* name,
                                               std::size_t bytes,
                                               std::uint64_t& namespace_id) noexcept {
    if (!impl_) return failure(StatusCode::invalid_argument, "RNG namespace registry is empty");
    if (!name || bytes == 0 || bytes > kMaxNamespaceBytes)
      return failure(StatusCode::invalid_argument, "RNG namespace must have 1 to 255 bytes");
    if (std::memchr(name, '\0', bytes) != nullptr)
      return failure(StatusCode::invalid_argument, "RNG namespace has an embedded NUL byte");

    // Equal hashes are rejected even for different names, so an ID names one namespace.
    const std::uint64_t hash = namespace_hash(name, bytes);
    for (std::size_t i = 0; i < impl_->size; ++i) {
      const Impl::Record& record = impl_->records[i];
      if (record.hash != hash) continue;
      if (record.bytes == bytes && std::memcmp(record.name.data(), name, bytes) == 0)
        return failure(StatusCode::invalid_argument, "RNG namespace is already declared");
      return failure(StatusCode::invalid_argument, "RNG namespace hash collision");
    }
    if (impl_->size == impl_->capacity)
      return failure(StatusCode::work_limit, "RNG namespace registry capacity is exhausted");

    Impl::Record& record = impl_->records[impl_->size];
    record.hash = hash;
    record.bytes = bytes;
    std::memcpy(record.name.data(), name, bytes);
    ++impl_->size;
    namespace_id = hash;
    return success();
  }

  std::size_t NamespaceRegistry::size() const noexcept { return impl_ ? impl_->size : 0; }

  std::size_t NamespaceRegistry::capacity() const noexcept { return impl_ ? impl_->capacity : 0; }
}  // namespace curf::rng
