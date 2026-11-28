// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/** @file
 * @brief Checked C++ virtual channel assembly.
 */
#ifndef CURF_SIGNAL_VIRTUAL_ARRAY_HPP_
#define CURF_SIGNAL_VIRTUAL_ARRAY_HPP_
#include <memory>

#include "curf/coordinates/virtual_array.hpp"
#include "curf/detail/generated_requirements.hpp"
#include "curf/signal/tdm.hpp"
#include "curf/signal/virtual_array.h"

namespace curf::signal {
  /** Borrows positions and the schedule. Preparation copies the required data. */
  class TdmGeometry {
   public:
    TdmGeometry(VirtualGeometry array, const TxSchedule& schedule)
        : array_(array), schedule_(schedule) {
      if (schedule.firing_order().size() != array.tx.size())
        throw std::invalid_argument("TX schedule disagrees with geometry");
    }

    TdmGeometry(std::span<const coordinates::Position> tx,
                std::span<const coordinates::Position> rx,
                const TxSchedule& schedule,
                AssemblyPolicy policy = AssemblyPolicy::omitted)
        : TdmGeometry(VirtualGeometry{tx, rx, policy}, schedule) {}

    curf_tdm_geometry c_geometry() const noexcept {
      return {array_.c_geometry(), schedule_.c_schedule()};
    }

   private:
    VirtualGeometry array_;
    const TxSchedule& schedule_;
  };

  class TdmVirtualChannelAssembly;

  class VirtualChannelAssembly {
   public:
    explicit VirtualChannelAssembly(const VirtualGeometry& geometry,
                                    cudaStream_t stream = cudaStreamPerThread) {
      check_contract();
      curf_virtual_channel_assembly* result = nullptr;
      curf_error error = CURF_ERROR_INIT;
      const auto status =
          curf_virtual_channel_assembly_create(geometry.c_geometry(), stream, &result, &error);
      if (status != CURF_SUCCESS) throw Error(status, error);
      handle_.reset(result);
    }

    const curf_virtual_channel_assembly* get() const noexcept {
      return scheduled_ ? curf_tdm_virtual_channel_assembly_as_virtual(scheduled_.get())
                        : handle_.get();
    }

    coordinates::ArrayGeometry array_geometry(double wavelength) const {
      check_contract();
      curf_error error = CURF_ERROR_INIT;
      std::uint64_t channels = 0;
      auto status =
          curf_virtual_channel_assembly_geometry(get(), wavelength, nullptr, 0, &channels, &error);
      if (status != CURF_SUCCESS) throw Error(status, error);
      coordinates::ArrayGeometry result{std::vector<coordinates::Position>(channels), wavelength};
      status = curf_virtual_channel_assembly_geometry(get(),
                                                      wavelength,
                                                      result.positions.data(),
                                                      channels,
                                                      &channels,
                                                      &error);
      if (status != CURF_SUCCESS) throw Error(status, error);
      return result;
    }

    template <typename T>
    TensorRequirements requirements(const TensorInput& input, int tx_axis, int rx_axis) const {
      check_contract();
      detail::check_complex_type<T>(input.tensor());
      return curf::detail::generated_query([&](curf_tensor_requirements* record,
                                               std::int64_t* shape,
                                               std::uint64_t capacity,
                                               curf_error* error) {
        return curf_assemble_virtual_prepared_requirements(&input.tensor(),
                                                           get(),
                                                           record,
                                                           shape,
                                                           capacity,
                                                           tx_axis,
                                                           rx_axis,
                                                           error);
      });
    }

    template <typename T>
    void execute(const TensorInput& input,
                 const TensorOutput& output,
                 int tx_axis,
                 int rx_axis,
                 cudaStream_t stream = cudaStreamPerThread) const {
      check_contract();
      detail::check_complex_type<T>(input.tensor());
      detail::check_complex_type<T>(output.tensor());
      curf_error error = CURF_ERROR_INIT;
      const auto status = curf_assemble_virtual_prepared(&input.tensor(),
                                                         get(),
                                                         &output.tensor(),
                                                         tx_axis,
                                                         rx_axis,
                                                         stream,
                                                         &error);
      if (status != CURF_SUCCESS) throw Error(status, error);
    }

   private:
    friend class TdmVirtualChannelAssembly;

    VirtualChannelAssembly(const TdmGeometry& geometry, cudaStream_t stream) {
      check_contract();
      curf_tdm_virtual_channel_assembly* result = nullptr;
      curf_error error = CURF_ERROR_INIT;
      const auto status =
          curf_tdm_virtual_channel_assembly_create(geometry.c_geometry(), stream, &result, &error);
      if (status != CURF_SUCCESS) throw Error(status, error);
      scheduled_.reset(result);
    }

    std::unique_ptr<curf_tdm_virtual_channel_assembly,
                    decltype(&curf_tdm_virtual_channel_assembly_destroy)>
        scheduled_{nullptr, curf_tdm_virtual_channel_assembly_destroy};

    std::unique_ptr<curf_virtual_channel_assembly, decltype(&curf_virtual_channel_assembly_destroy)>
        handle_{nullptr, curf_virtual_channel_assembly_destroy};
  };

  class TdmVirtualChannelAssembly {
   public:
    explicit TdmVirtualChannelAssembly(const TdmGeometry& geometry,
                                       cudaStream_t stream = cudaStreamPerThread)
        : assembly_(geometry, stream) {}

    const curf_tdm_virtual_channel_assembly* get() const noexcept {
      return assembly_.scheduled_.get();
    }

    const VirtualChannelAssembly& as_virtual() const& noexcept { return assembly_; }
    operator const VirtualChannelAssembly&() const& noexcept { return assembly_; }
    const VirtualChannelAssembly& as_virtual() const&& = delete;
    operator const VirtualChannelAssembly&() const&& = delete;

    coordinates::ArrayGeometry array_geometry(double wavelength) const {
      return assembly_.array_geometry(wavelength);
    }

    template <typename T>
    TensorRequirements requirements(const TensorInput& input, int tx_axis, int rx_axis) const {
      return assembly_.requirements<T>(input, tx_axis, rx_axis);
    }

    template <typename T>
    void execute(const TensorInput& input,
                 const TensorOutput& output,
                 int tx_axis,
                 int rx_axis,
                 cudaStream_t stream = cudaStreamPerThread) const {
      assembly_.execute<T>(input, output, tx_axis, rx_axis, stream);
    }

   private:
    VirtualChannelAssembly assembly_;
  };

  template <typename T>
  TensorRequirements assemble_virtual_requirements(const TensorInput& input,
                                                   const VirtualChannelAssembly& assembly,
                                                   int tx_axis,
                                                   int rx_axis) {
    return assembly.requirements<T>(input, tx_axis, rx_axis);
  }

  template <typename T>
  void assemble_virtual(const TensorInput& input,
                        const VirtualChannelAssembly& assembly,
                        const TensorOutput& output,
                        int tx_axis,
                        int rx_axis,
                        cudaStream_t stream = cudaStreamPerThread) {
    assembly.execute<T>(input, output, tx_axis, rx_axis, stream);
  }

  template <typename T>
  TensorRequirements assemble_virtual_requirements(const TensorInput& input,
                                                   const VirtualGeometry& geometry,
                                                   int tx_axis,
                                                   int rx_axis) {
    check_contract();
    detail::check_complex_type<T>(input.tensor());
    return curf::detail::generated_query([&](curf_tensor_requirements* record,
                                             std::int64_t* shape,
                                             std::uint64_t capacity,
                                             curf_error* error) {
      return curf_assemble_virtual_requirements(&input.tensor(),
                                                geometry.c_geometry(),
                                                record,
                                                shape,
                                                capacity,
                                                tx_axis,
                                                rx_axis,
                                                error);
    });
  }

  template <typename T>
  void assemble_virtual(const TensorInput& input,
                        const VirtualGeometry& geometry,
                        const TensorOutput& output,
                        int tx_axis,
                        int rx_axis,
                        cudaStream_t stream = cudaStreamPerThread) {
    check_contract();
    detail::check_complex_type<T>(input.tensor());
    detail::check_complex_type<T>(output.tensor());
    curf_error error = CURF_ERROR_INIT;
    const auto status = curf_assemble_virtual(&input.tensor(),
                                              geometry.c_geometry(),
                                              &output.tensor(),
                                              tx_axis,
                                              rx_axis,
                                              stream,
                                              &error);
    if (status != CURF_SUCCESS) throw Error(status, error);
  }
}  // namespace curf::signal

#endif  // CURF_SIGNAL_VIRTUAL_ARRAY_HPP_
