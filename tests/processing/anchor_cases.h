// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_TESTS_ANCHOR_CASES_H_
#define CURF_TESTS_ANCHOR_CASES_H_

#include <float.h>
#include <math.h>

typedef struct curf_test_anchor_case {
  double value;
  // Independent expected acceptance: bit 0 latitude, bit 1 longitude, bit 2 height.
  unsigned int valid_field_mask;
} curf_test_anchor_case;

// Hex values bracket the binary64 angular endpoints by exactly one representable step.
static const curf_test_anchor_case curf_test_anchor_cases[] = {{-INFINITY, 0},
                                                               {-DBL_MAX, 4},
                                                               {-0x1.6800000000001p+7, 4},
                                                               {-180, 6},
                                                               {-0x1.67fffffffffffp+7, 6},
                                                               {-0x1.6800000000001p+6, 6},
                                                               {-90, 7},
                                                               {-0x1.67fffffffffffp+6, 7},
                                                               {-DBL_MIN, 7},
                                                               {-DBL_TRUE_MIN, 7},
                                                               {-0.0, 7},
                                                               {0.0, 7},
                                                               {DBL_TRUE_MIN, 7},
                                                               {DBL_MIN, 7},
                                                               {37.25, 7},
                                                               {0x1.67fffffffffffp+6, 7},
                                                               {90, 7},
                                                               {0x1.6800000000001p+6, 6},
                                                               {0x1.67fffffffffffp+7, 6},
                                                               {180, 6},
                                                               {0x1.6800000000001p+7, 4},
                                                               {DBL_MAX, 4},
                                                               {INFINITY, 0},
                                                               {NAN, 0}};

#endif  // CURF_TESTS_ANCHOR_CASES_H_
