# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Signal and detection writers. PD axes come from any bound waveform and
# timeline through the radio library, whose record_json.hpp serializes the headers.
curf_add_plugin(curf_signal_io_plugin VERSION "${CURF_SDK_VERSION}"
  PLUGIN_NAME curf.signal_io
  SOURCES ${PROJECT_SOURCE_DIR}/src/simulator/plugins/signal_io/src/signal_writer.cpp ${PROJECT_SOURCE_DIR}/src/simulator/plugins/signal_io/src/detection_writer.cpp plugin_entry.cpp
  LINK_LIBRARIES cuRF::contracts cuRF::radio cuRF::io)
target_compile_options(curf_signal_io_plugin PRIVATE -Wall -Wextra -Wpedantic)
