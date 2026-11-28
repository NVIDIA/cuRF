// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
#include <openssl/evp.h>
#include <spdlog/spdlog.h>
#include <yaml-cpp/yaml.h>

#include <array>
#include <iostream>

int main() {
  const YAML::Node configuration = YAML::Load("samples: 4");
  if (configuration["samples"].as<int>() != 4) {
    std::cerr << "yaml-cpp parse mismatch\n";
    return 1;
  }
  std::array<unsigned char, EVP_MAX_MD_SIZE> digest{};
  unsigned int length = 0;
  constexpr unsigned char kInput[] = {'a', 'b', 'c'};
  if (EVP_Digest(kInput, sizeof(kInput), digest.data(), &length, EVP_sha256(), nullptr) != 1 ||
      length != 32 || digest[0] != 0xba || digest[31] != 0xad) {
    std::cerr << "OpenSSL SHA-256 mismatch\n";
    return 1;
  }
  spdlog::info("yaml-cpp, OpenSSL and spdlog checks passed ({} samples)",
               configuration["samples"].as<int>());
  return 0;
}
