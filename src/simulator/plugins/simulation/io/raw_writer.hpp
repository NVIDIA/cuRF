// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <curf/io/raw_writer.hpp>

#include "sar/collection.hpp"
namespace curf::scene::detail {
  // Record the waveform energy and, when the timeline is stepped FD and the
  // waveform has a spectrum (physical FD), the Fourier scales and support
  // the synthesize stage uses for that pair.
  inline Status writer_source_configure(const IWaveform& waveform,
                                        WriterExecution& execution) noexcept {
    if (!execution.timeline) return invalid("writer timeline rows are absent");
    WaveformForm form{};
    const Status status = waveform_form(waveform, false, form);
    if (!is_ok(status)) return status;
    execution.waveform_energy_s = form.energy_s;
    execution.tx_loss = execution.timeline->tx_loss;
    if (execution.timeline->domain == Domain::fd_stepped &&
        form.family != WaveformFamily::ideal_fd) {
      execution.physical_fd = true;
      const Status scale_status = fd_scales(*execution.timeline,
                                            form.energy_s,
                                            execution.fd_fourier_scale_s,
                                            execution.fd_noise_interval_s);
      if (!is_ok(scale_status)) return scale_status;
      execution.fd_support_begin_s = form.sample_origin_s;
      execution.fd_support_end_s = form.support_end_s;
    }
    return success();
  }

  class RawWriter : public RawRecordWriter {
   public:
    RawWriter(const Params& params, bool truth_enabled);
    Status prepare(const RunContext& run) noexcept;
    Status preflight(const Inputs& values) noexcept;

   private:
    explicit RawWriter(const RawWriterOptions& options);
    RawWriterOptions options_;
  };
}  // namespace curf::scene::detail
