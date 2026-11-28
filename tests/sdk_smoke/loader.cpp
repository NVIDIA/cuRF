// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <dlfcn.h>

#include <cstring>
#include <curf/sdk/version.hpp>
#include <iostream>

int main(int argc, char** argv) {
  if (std::strcmp(curf::sdk::version(), CURF_SDK_VERSION) != 0 ||
      std::strcmp(curf::sdk::build_config_id(), CURF_SDK_CONFIG_ID) != 0 ||
      std::strlen(curf::sdk::build_config_id()) != 64) {
    std::cerr << "SDK library and installed build metadata disagree.\n";
    return 1;
  }
  if (argc == 1) {
    return 0;
  }
  if (argc != 2) {
    std::cerr << "Usage: curf_sdk_smoke_loader [plug-in.so]\n";
    return 1;
  }
  void* plugin = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
  if (plugin == nullptr) {
    std::cerr << "Cannot load SDK probe: " << dlerror() << '\n';
    return 1;
  }
  auto version = reinterpret_cast<const char* (*)()>(dlsym(plugin, "curf_sdk_smoke_version"));
  auto probe = reinterpret_cast<int (*)()>(dlsym(plugin, "curf_sdk_smoke_probe"));
  const bool valid = version != nullptr && probe != nullptr &&
                     std::strcmp(version(), CURF_SDK_VERSION) == 0 && probe() == 42;
  if (!valid) {
    std::cerr << "SDK probe symbols, metadata, or CUDA result are incorrect.\n";
  }
  if (dlclose(plugin) != 0) {
    std::cerr << "Cannot close SDK build probe.\n";
    return 1;
  }
  return valid ? 0 : 1;
}
