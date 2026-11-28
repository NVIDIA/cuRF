// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <stdio.h>
#include <string.h>

#include "curf/abi.h"

// The SDK harness changes only the installed header digest. C callers must detect
// that mismatch before making any call that depends on public record layouts.
int main(void) {
  const char* actual = curf_contract_digest();
  if (actual != NULL && strcmp(actual, CURF_CONTRACT_DIGEST) != 0) {
    return 0;
  }
  fputs("Expected different header and library contract digests\n", stderr);
  return 1;
}
