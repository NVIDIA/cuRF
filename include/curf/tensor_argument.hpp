// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief Framework-independent borrowed tensor arguments with lazy producer exports.
 */
#ifndef CURF_INCLUDE_CURF_TENSOR_ARGUMENT_HPP_
#define CURF_INCLUDE_CURF_TENSOR_ARGUMENT_HPP_

#include <dlpack/dlpack.h>

#include <cstddef>
#include <cstring>
#include <memory>
#include <type_traits>
#include <utility>

#include "curf/abi.hpp"
#include "curf/error.hpp"

namespace curf::detail {
  /** @brief Producer registration is opt-in and independent of individual processing operations. */
  template <class T>
  struct TensorInterop {
    static constexpr bool enabled = false;
    static constexpr bool writable = false;
  };

  /** @brief Report adapter failures without allocating a formatted diagnostic message. */
  [[noreturn]] inline void tensor_argument_error(const char* message) {
    curf_error error = CURF_ERROR_INIT;
    std::memcpy(error.operation, "tensor argument", sizeof("tensor argument"));
    std::size_t i = 0;
    while (message[i] && i + 1 < sizeof(error.message)) {
      error.message[i] = message[i];
      ++i;
    }
    throw Error(CURF_ERROR_INVALID_ARGUMENT, error);
  }

  /** @brief Own producer metadata/reference only; completion and payload lifetime stay external. */
  class TensorExport {
   public:
    TensorExport() noexcept = default;
    TensorExport(TensorExport&&) noexcept = default;
    TensorExport& operator=(TensorExport&&) noexcept = default;
    TensorExport(const TensorExport&) = delete;
    TensorExport& operator=(const TensorExport&) = delete;
    ~TensorExport() = default;

    /** @brief Adopt an actual producer export; inspect the version before flags or tensor layout.
     */
    static TensorExport adopt(DLManagedTensorVersioned* value) {
      TensorExport result;
      result.owner_.reset(value);
      if (!value || value->version.major != DLPACK_MAJOR_VERSION)
        tensor_argument_error("Unsupported DLPack export major version");
      return result;
    }

    /** @brief Borrow the producer's descriptor, enforcing read-only flags for writable roles. */
    const DLTensor* get(bool writable) const {
      if (!owner_) return nullptr;
      if (writable && (owner_->flags & DLPACK_FLAG_BITMASK_READ_ONLY))
        tensor_argument_error("Read-only tensor cannot be used as an output");
      return &owner_->dl_tensor;
    }

    /** @brief Describe an owned one-element export as a scalar, retaining its producer deleter. */
    void describe_scalar() { owner_->dl_tensor.ndim = 0; }

   private:
    struct Release {
      void operator()(DLManagedTensorVersioned* value) const noexcept { value->deleter(value); }
    };

    std::unique_ptr<DLManagedTensorVersioned, Release> owner_;
  };

  /**
   * @brief Lazily borrow a descriptor or own its producer export for one tensor argument.
   * @details Construction records addresses only. get()/tensor() check compatibility before
   * producer access. A named argument may retain an export across calls: do not reshape/rebind its
   * producer, and retain the producer object until first access. Payloads survive GPU completion
   * and graph retirement independently of this metadata owner. Not safe for concurrent first use.
   */
  template <bool Writable>
  class TensorArgument {
   public:
    /** @brief An absent optional argument; required tensor() access rejects it. */
    TensorArgument() noexcept = default;

    /// @brief Preserve explicit nullptr semantics without accessing metadata.
    TensorArgument(std::nullptr_t) noexcept {}  // NOLINT(runtime/explicit)

    /// @brief Borrow an existing descriptor without inspecting its fields.
    TensorArgument(const DLTensor& tensor) noexcept  // NOLINT(runtime/explicit)
        : borrowed_(&tensor) {}

    /// @brief Borrow nullable descriptor storage; payload constness is independent of metadata.
    TensorArgument(const DLTensor* tensor) noexcept  // NOLINT(runtime/explicit)
        : borrowed_(tensor) {}

    TensorArgument(DLTensor&&) = delete;        // NOLINT(runtime/explicit)
    TensorArgument(const DLTensor&&) = delete;  // NOLINT(runtime/explicit)

    /** @brief Bind a named registered producer; defer export and layout access until checked use.
     */
    template <class Tensor>
      requires(TensorInterop<std::remove_cv_t<Tensor>>::enabled &&
               (!Writable || TensorInterop<std::remove_cv_t<Tensor>>::writable))
    TensorArgument(Tensor& tensor) noexcept  // NOLINT(runtime/explicit)
        : producer_(&tensor), export_(&export_producer<Tensor>) {}

    /** @brief Bind an optional named producer without reading it or constructing an export. */
    template <class Tensor>
      requires(TensorInterop<std::remove_cv_t<Tensor>>::enabled &&
               (!Writable || TensorInterop<std::remove_cv_t<Tensor>>::writable))
    TensorArgument(Tensor* tensor) noexcept  // NOLINT(runtime/explicit)
        : producer_(tensor), export_(tensor ? &export_producer<Tensor> : nullptr) {}

    /// @brief Transfer lazy binding/export; the moved-from argument becomes absent.
    TensorArgument(TensorArgument&& other) noexcept
        : borrowed_(std::exchange(other.borrowed_, nullptr)),
          producer_(std::exchange(other.producer_, nullptr)),
          export_(std::exchange(other.export_, nullptr)),
          owner_(std::move(other.owner_)) {}

    /// @brief Release old export metadata and transfer the binding without waiting for CUDA.
    TensorArgument& operator=(TensorArgument&& other) noexcept {
      if (this != &other) {
        borrowed_ = std::exchange(other.borrowed_, nullptr);
        producer_ = std::exchange(other.producer_, nullptr);
        export_ = std::exchange(other.export_, nullptr);
        owner_ = std::move(other.owner_);
      }
      return *this;
    }

    /// @brief Copy a lazy binding or share an already materialized immutable export reference.
    TensorArgument(const TensorArgument&) = default;
    TensorArgument& operator=(const TensorArgument&) = default;
    ~TensorArgument() = default;

    /** @brief Resolve nullable metadata after compatibility validation; never copy sample data. */
    const DLTensor* get() const {
      check_contract();
      if (export_) {
        // Publish only a complete compatible export; a failed first attempt remains retryable.
        if (!owner_) owner_ = std::make_shared<TensorExport>(export_(producer_));
        return owner_->get(Writable);
      }
      return borrowed_;
    }

    /** @brief Resolve a required tensor or report INVALID_ARGUMENT for a null/moved-from value. */
    const DLTensor& tensor() const {
      const auto* value = get();
      if (!value) tensor_argument_error("Required tensor is null");
      return *value;
    }

   private:
    template <class Tensor>
    static TensorExport export_producer(const void* producer) {
      return TensorInterop<std::remove_cv_t<Tensor>>::export_tensor(
          *static_cast<const Tensor*>(producer));
    }

    const DLTensor* borrowed_ = nullptr;
    const void* producer_ = nullptr;
    TensorExport (*export_)(const void*) = nullptr;
    mutable std::shared_ptr<TensorExport> owner_;
  };
}  // namespace curf::detail

namespace curf {
  /** @brief Borrow an input tensor; optional producer metadata is owned, payload storage is not. */
  using TensorInput = detail::TensorArgument<false>;
  /** @brief Bind writable payload storage; reject element-const/read-only producer exports. */
  using TensorOutput = detail::TensorArgument<true>;
}  // namespace curf
#endif  // CURF_INCLUDE_CURF_TENSOR_ARGUMENT_HPP_
