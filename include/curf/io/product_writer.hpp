// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <curf/contracts/data.hpp>
#include <curf/io/export.hpp>
#include <curf/io/output_directory.hpp>
#include <span>
namespace curf {
  struct DdmCodeDescription;
}
namespace curf::io {
  CURF_IO_EXPORT Status write_ddm_description(OutputDirectory& output,
                                              const DdmCodeDescription& code,
                                              const PulseBlock& pulse,
                                              std::span<char> storage) noexcept;
  CURF_IO_EXPORT Status write_signal_record(OutputDirectory& output_,
                                            const BlockHeader* block_header,
                                            const SignalBlock& signal,
                                            std::size_t maximum_frame_bytes_,
                                            std::span<char> row_storage_,
                                            bool described_,
                                            const SignalDescription& signal_,
                                            bool ddm = false) noexcept;
  CURF_IO_EXPORT Status write_detection_record(OutputDirectory& output_,
                                               const BlockHeader* block_header,
                                               const DetectionMapBlock& frame,
                                               const MapAxes& axes_,
                                               std::size_t maximum_bytes_,
                                               std::span<char> row_storage_) noexcept;
}  // namespace curf::io
