// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_SRC_DETAIL_COMMON_RESOURCES_HPP_
#define CURF_SRC_DETAIL_COMMON_RESOURCES_HPP_

#include <cublasLt.h>
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cufft.h>
#include <cusolverDn.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <curf_internal/prepared_fft.hpp>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <thread>
#include <utility>
#include <vector>

#include "common/processing/capture.hpp"
#include "common/processing/completion.hpp"
#include "common/processing/cuda_tensor.hpp"
#include "curf/error.hpp"
#include "curf/signal/window.h"

namespace curf::detail {

  /// @brief Translate cuFFT failures with their native codes and allocation-failure distinction.
  inline void cufft_check(cufftResult code,
                          const char* message = "Private cuFFT operation failed") {
    if (code == CUFFT_SUCCESS) {
      return;
    }
    curf_error error = CURF_ERROR_INIT;
    write_error(&error,
                CURF_ERROR_DOMAIN_CUFFT,
                code,
                {},
                message ? message : "Private cuFFT operation failed");
    throw Error(code == CUFFT_ALLOC_FAILED ? CURF_ERROR_OUT_OF_MEMORY : CURF_ERROR_BACKEND, error);
  }

  /// @brief Identify a packed FFT signature within its owning CUDA-context resource set.
  struct PlanKey {
    // The containing resource set already identifies the CUDA context/device. Compact complex
    // plans support both input/output aliasing modes; those pointers are bound only at execution.
    int length, batch;
    cufftType type;
    bool operator==(const PlanKey&) const = default;
  };

  /// @brief Own a cuFFT plan plus the completion dependency guarding its reuse/destruction.
  struct PlanEntry {
    PlanKey key;
    PreparedFftPlan plan;
    std::size_t work_bytes{};
    Completion done;
    CaptureReference capture;
    bool prepared = false;
    cudaStream_t owner{};
    std::thread::id thread;

    /// @brief Prepare a checked compact cuFFT resource.
    explicit PlanEntry(PlanKey value);

    /// @brief Submit an unnormalized complex transform with explicit storage and stream binding.
    void execute(void* samples, void* workspace, int direction, cudaStream_t stream);

    /// @brief Submit between distinct compact allocations, or execute exactly in place.
    void execute_to(void* input, void* output, void* workspace, int direction, cudaStream_t stream);

    ~PlanEntry();
  };

  using WindowKey = std::array<std::uint64_t, 9>;

  /// @brief Key coefficient preparation using only active family controls and precision.
  inline WindowKey window_key(const curf_window_spec* source, std::int64_t n, int bits) {
    const curf_window_spec defaults = CURF_WINDOW_DEFAULTS;
    const auto& spec = source ? *source : defaults;
    // Ignore inactive fields so uninitialized optional metadata is never inspected.
    const bool beta = spec.type == CURF_WINDOW_KAISER && spec.has_kaiser_beta;
    const bool attenuation = (spec.type == CURF_WINDOW_KAISER && !beta) ||
                             spec.type == CURF_WINDOW_CHEBYSHEV || spec.type == CURF_WINDOW_TAYLOR;
    return {static_cast<std::uint64_t>(n),
            static_cast<std::uint64_t>(bits),
            spec.type,
            spec.normalization,
            static_cast<std::uint64_t>(beta),
            attenuation ? std::bit_cast<std::uint64_t>(spec.sidelobe_attenuation_db) : 0,
            beta ? std::bit_cast<std::uint64_t>(spec.kaiser_beta) : 0,
            spec.type == CURF_WINDOW_TAYLOR ? static_cast<std::uint64_t>(spec.taylor_nbar) : 0,
            spec.type == CURF_WINDOW_TUKEY ? std::bit_cast<std::uint64_t>(spec.tukey_alpha) : 0};
  }

  /// @brief Retain device coefficients and pinned transfer staging through their last use.
  struct WindowEntry {
    WindowKey key;
    void* device = nullptr;
    void* host = nullptr;
    std::size_t bytes;
    Completion done;
    bool uploaded = false;

    WindowEntry(WindowKey value, std::size_t size) : key(value), bytes(size) {}

    ~WindowEntry() {
      // The cache drains device use before releasing pinned transfer storage.
      if (done.ready_nothrow()) {
        if (device) {
          static_cast<void>(cudaFree(device));
        }
        if (host) {
          static_cast<void>(cudaFreeHost(host));
        }
      }
    }
  };

  /// @brief Translate a cuBLASLt failure into the checked API diagnostic.
  inline void cublaslt_check(cublasStatus_t status) {
    if (status == CUBLAS_STATUS_SUCCESS) return;
    curf_error error = CURF_ERROR_INIT;
    write_error(&error, CURF_ERROR_DOMAIN_CUBLAS, status, {}, cublasLtGetStatusString(status));
    throw Error(
        status == CUBLAS_STATUS_ALLOC_FAILED ? CURF_ERROR_OUT_OF_MEMORY : CURF_ERROR_BACKEND,
        error);
  }

  inline void solver_check(cusolverStatus_t code) {
    if (code != CUSOLVER_STATUS_SUCCESS) {
      curf_error error = CURF_ERROR_INIT;
      write_error(&error,
                  CURF_ERROR_DOMAIN_CUSOLVER,
                  code,
                  {},
                  "Private cuSOLVER operation failed");
      throw Error(
          code == CUSOLVER_STATUS_ALLOC_FAILED ? CURF_ERROR_OUT_OF_MEMORY : CURF_ERROR_BACKEND,
          error);
    }
  }

  /// @brief Group eager resources and graph-retained plans under one context and submission lock.
  class DeviceResources {
   public:
    /// @brief Initialize host bookkeeping; create GPU resources later under the context lock.
    DeviceResources(int ordinal, CUcontext current, unsigned long long id)  // NOLINT(runtime/int)
        : device(ordinal), context(current), identity(id) {
      plans.reserve(16);
      windows.reserve(16);
    }

    /// @brief Lazily create the context pool outside the global registry lock.
    void prepare(bool capturing = false) {
      if (pool) return;
      if (capturing) unsupported("Warm the context scratch pool eagerly before capture");
      cudaMemPoolProps props{};
      props.allocType = cudaMemAllocationTypePinned;
      props.location.type = cudaMemLocationTypeDevice;
      props.location.id = device;
      cudaMemPool_t prepared{};
      cuda_check(cudaMemPoolCreate(&prepared, &props));
      std::uint64_t retained = 256ULL << 20;
      const auto status =
          cudaMemPoolSetAttribute(prepared, cudaMemPoolAttrReleaseThreshold, &retained);
      if (status != cudaSuccess) {
        static_cast<void>(cudaMemPoolDestroy(prepared));
        cuda_check(status);
      }
      pool = prepared;
    }

    /// @brief Lazily acquire the context's shared eager cuBLASLt handle.
    cublasLtHandle_t blas() {
      const std::lock_guard lock(mutex);
      if (!blas_handle) {
        cublasLtHandle_t handle = nullptr;
        cublaslt_check(cublasLtCreate(&handle));
        blas_handle = handle;
      }
      return blas_handle;
    }

    /// @brief Acquire the mutable stream binding exclusively until solver submission completes.
    struct SolverLease {
      std::unique_lock<std::mutex> lock;
      cusolverDnHandle_t handle;
      cusolverDnParams_t parameters;
    };

    SolverLease cusolver(cudaStream_t stream) {
      std::unique_lock lock(solver_mutex);
      if (!solver_handle) solver_check(cusolverDnCreate(&solver_handle));
      if (!solver_parameters) solver_check(cusolverDnCreateParams(&solver_parameters));
      solver_check(cusolverDnSetStream(solver_handle, stream));
      return {std::move(lock), solver_handle, solver_parameters};
    }

    // Context lifetime is a caller precondition; retire numerical resources in that context.
    ~DeviceResources() {
      // Check liveness and identity before pushing. A destroyed context may
      // still have an opaque address, and pushing it can invalidate the stack.
      unsigned long long current_id = 0;  // NOLINT(runtime/int)
      if (driver::context_id(context, &current_id) != CUDA_SUCCESS || current_id != identity ||
          driver::context_push(context) != CUDA_SUCCESS)
        return;
      if (solver_parameters) static_cast<void>(cusolverDnDestroyParams(solver_parameters));
      if (solver_handle) static_cast<void>(cusolverDnDestroy(solver_handle));
      if (blas_handle) static_cast<void>(cublasLtDestroy(blas_handle));
      for (auto& entry : plans) {
        entry->done.drain();
      }
      for (auto& entry : windows) {
        entry->done.drain();
      }
      plans.clear();
      windows.clear();
      if (pool) static_cast<void>(cudaMemPoolDestroy(pool));
      CUcontext popped = nullptr;
      static_cast<void>(driver::context_pop(&popped));
    }

    /// @brief Reuse ordered plans and evict only completed entries; retention targets do not cap
    /// admission.
    PlanEntry& plan(PlanKey key,
                    cudaStream_t stream,
                    const CaptureInfo& recording = {},
                    const PlanEntry* preserve = nullptr) {
      if (recording.active()) {
        for (auto& entry : plans) {
          if (entry->key == key && !entry->done.poisoned &&
              (entry->capture.belongs_to(recording) ||
               (!entry->capture.live() && entry->prepared && entry->done.ordered_on(stream)))) {
            std::size_t retained = 0;
            for (const auto& other : plans) retained += other->capture.live();
            if (!entry->capture.live() && retained >= 16)
              unsupported("The initial capture profile retains at most sixteen FFT plan lanes");
            entry->capture.retain(recording);
            return *entry;
          }
        }
        unsupported("Warm and complete this FFT signature eagerly before capture");
      }
      PlanEntry* pending = nullptr;
      for (auto& entry : plans) {
        entry->done.recover_on(stream);
        if (entry->key == key && !entry->capture.live() && !entry->done.poisoned) {
          if (entry->done.ready() ||
              (entry->owner == stream &&
               (stream != cudaStreamPerThread || entry->thread == std::this_thread::get_id()))) {
            entry->done.wait(stream);
            entry->owner = stream;
            entry->thread = std::this_thread::get_id();
            return *entry;
          }
          pending = entry.get();
        }
      }

      // Prefer completed eviction. Pending work may exceed the completed-entry retention target.
      if (plans.size() >= 16) {
        for (auto i = plans.begin(); i != plans.end(); ++i) {
          if (i->get() != preserve && !(*i)->capture.live() && (*i)->done.ready()) {
            plans.erase(i);
            break;
          }
        }
      }
      if (plans.size() >= 16) {
        if (pending) {
          pending->done.wait(stream);
          pending->owner = stream;
          pending->thread = std::this_thread::get_id();
          return *pending;
        }
        // Pending signatures remain alive until completion. The retention target
        // must not become an artificial admission limit for queued work.
      }
      auto entry = std::make_unique<PlanEntry>(key);
      entry->owner = stream;
      entry->thread = std::this_thread::get_id();
      plans.push_back(std::move(entry));
      return *plans.back();
    }

    /// @brief Reuse coefficients or retain a new upload until transfer and numerical use complete.
    template <typename T, typename Generator>
    WindowEntry& window(WindowKey key, cudaStream_t stream, Generator generate) {
      for (auto& entry : windows) {
        entry->done.recover_on(stream);
        if (entry->key == key && entry->uploaded && !entry->done.poisoned) {
          entry->done.wait(stream);
          return *entry;
        }
      }
      const auto bytes = key[0] * sizeof(T);
      while (windows.size() >= 16 || window_bytes + bytes > (64ULL << 20)) {
        bool erased = false;
        for (auto i = windows.begin(); i != windows.end(); ++i) {
          if ((*i)->done.ready()) {
            auto& entry = **i;
            cuda_check(cudaFreeAsync(entry.device, stream));
            entry.device = nullptr;
            window_bytes -= entry.bytes;
            windows.erase(i);
            erased = true;
            break;
          }
        }
        if (!erased)
          break;  // Retain pending staging; retire it only after the transfer and use complete.
      }
      const auto values = generate();
      // Reserve host bookkeeping before the first asynchronous transfer can need retirement.
      windows.reserve(windows.size() + 1);
      auto entry = std::make_unique<WindowEntry>(key, bytes);
      cuda_check(cudaHostAlloc(&entry->host, bytes, cudaHostAllocDefault));
      std::copy(values->begin(), values->end(), static_cast<T*>(entry->host));
      cuda_check(cudaMallocFromPoolAsync(&entry->device, bytes, pool, stream));
      try {
        cuda_check(
            cudaMemcpyAsync(entry->device, entry->host, bytes, cudaMemcpyHostToDevice, stream));
        entry->uploaded = true;
        entry->done.record(stream);
      } catch (...) {
        entry->done.record_nothrow(stream);
        windows.push_back(std::move(entry));
        window_bytes += bytes;
        throw;
      }
      windows.push_back(std::move(entry));
      window_bytes += bytes;
      return *windows.back();
    }

    int device;
    CUcontext context;
    std::mutex mutex;
    cudaMemPool_t pool{};

   private:
    unsigned long long identity;  // NOLINT(runtime/int)
    std::mutex solver_mutex;
    cusolverDnHandle_t solver_handle = nullptr;
    cusolverDnParams_t solver_parameters = nullptr;
    cublasLtHandle_t blas_handle = nullptr;
    std::vector<std::unique_ptr<PlanEntry>> plans;
    std::vector<std::unique_ptr<WindowEntry>> windows;
    std::size_t window_bytes = 0;
  };

  /// @brief Locate stable context resource sets using a short registry lock, never planning under
  /// it.
  struct Cache {
    std::mutex mutex;
    std::map<unsigned long long, std::unique_ptr<DeviceResources>> contexts;  // NOLINT(runtime/int)

    /// @brief Find/create resources by unique driver context identity rather than device ordinal
    /// alone.
    DeviceResources& device() {
      int ordinal = 0;
      cuda_check(cudaGetDevice(&ordinal));
      CUcontext context = nullptr;
      driver_check(driver::context_current(&context));
      unsigned long long identity = 0;  // NOLINT(runtime/int)
      driver_check(driver::context_id(context, &identity));
      std::lock_guard lock(mutex);
      auto& entry = contexts[identity];
      if (!entry) entry = std::make_unique<DeviceResources>(ordinal, context, identity);
      return *entry;
    }
  };

  /// @brief Return the process cache; associated CUDA contexts must outlive its teardown.
  inline Cache& resource_cache() {
    static Cache value;
    return value;
  }

  // The active device's CUDA-selected pool for stream-ordered scratch.
  inline cudaMemPool_t current_device_pool() {
    int device = -1;
    cuda_check(cudaGetDevice(&device));
    cudaMemPool_t pool = nullptr;
    cuda_check(cudaDeviceGetMemPool(&pool, device));
    return pool;
  }

  /// @brief Release temporary device storage in stream order, including during host unwinding.
  struct AsyncMemory {
    void* data = nullptr;
    cudaStream_t stream;

    AsyncMemory(std::size_t size, cudaMemPool_t pool, cudaStream_t value) : stream(value) {
      cuda_check(cudaMallocFromPoolAsync(&data, size, pool, stream));
    }

    AsyncMemory(const AsyncMemory&) = delete;
    AsyncMemory& operator=(const AsyncMemory&) = delete;

    ~AsyncMemory() {
      if (data) {
        static_cast<void>(cudaFreeAsync(data, stream));
      }
    }

    void release() {
      // A failed free has uncertain ownership; never submit a second free while unwinding.
      void* released = std::exchange(data, nullptr);
      cuda_check(cudaFreeAsync(released, stream));
    }
  };

  /// @brief Record resource dependencies on successful submission and partial-failure unwinding.
  struct ResourceUse {
    Completion* plan = nullptr;
    Completion* window = nullptr;
    cudaStream_t stream;
    bool capturing = false;

    ~ResourceUse() {
      if (capturing) return;
      if (plan) {
        plan->record_nothrow(stream);
      }
      if (window) {
        window->record_nothrow(stream);
      }
    }

    /// @brief Commit successful-use events and leave only uncommitted guards active.
    void finish() {
      if (capturing) {
        plan = nullptr;
        window = nullptr;
        return;
      }
      if (plan) {
        plan->record(stream);
        plan = nullptr;
      }
      if (window) {
        window->record(stream);
        window = nullptr;
      }
    }
  };
}  // namespace curf::detail
#endif  // CURF_SRC_DETAIL_COMMON_RESOURCES_HPP_
