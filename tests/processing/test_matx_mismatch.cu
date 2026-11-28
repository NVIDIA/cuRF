// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <sys/mman.h>
#include <unistd.h>

#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <utility>

#include "curf/interop/matx.hpp"
#include "curf/signal/conditioning.hpp"
#include "curf/signal/sar_setup.hpp"

/** @brief Interpose the processing bootstrap to require rejection before protected producer use. */
extern "C" const char* curf_contract_digest(void) { return "incompatible development contract"; }

namespace {
  template <class F>
  void refuses(F&& function) {
    try {
      function();
    } catch (const std::runtime_error& error) {
      if (std::string_view(error.what()).starts_with("cuRF C contract mismatch")) return;
      throw;
    }
    throw std::runtime_error("Incompatible producer access was accepted");
  }
}  // namespace

/** @brief Binding protected descriptors/tensors is inert; first access must bootstrap first. */
int main() {
  const auto bytes = static_cast<std::size_t>(sysconf(_SC_PAGESIZE));
  void* page = mmap(nullptr, bytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (page == MAP_FAILED) return 1;
  int result = 0;
  try {
    using Tensor = decltype(matx::make_tensor<float>({8}));
    auto& tensor = *static_cast<Tensor*>(page);
    auto& descriptor = *static_cast<DLTensor*>(page);
    const curf::TensorInput native(tensor), borrowed(descriptor);
    const curf::TensorOutput writable(tensor);
    // Construction, copying and moving must not touch either protected layout.
    auto copy = native;
    auto moved = std::move(copy);
    refuses([&] { static_cast<void>(moved.get()); });
    refuses([&] { static_cast<void>(borrowed.get()); });
    refuses([&] { static_cast<void>(writable.get()); });
    refuses([&] { curf::signal::apply_window<float>(tensor, descriptor, tensor, 0); });
    const curf::signal::SarApertureInputs inputs{tensor, tensor, tensor, tensor, tensor, 8, 8};
    refuses([&] { static_cast<void>(inputs.native()); });
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    result = 1;
  }
  if (munmap(page, bytes) != 0) result = 1;
  return result;
}
