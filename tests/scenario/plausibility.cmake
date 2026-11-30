# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Scenario plausibility (src/simulator/scenario/src/plausibility.cpp): implausible values warn
# and still validate (exit 0), and a target on the radar for the whole collection is refused at
# --validate (exit 2) at its path. Each warning is checked by its text; the unchanged examples
# do not warn (scenario.compose checks every composed example for these warnings too).
# Inputs: SDK (install prefix), ROOT (repository root), WORK (scratch directory).
set(runner "${SDK}/bin/curf-run")
file(GLOB plugin_files "${SDK}/lib/curf/plugins/*.so")
set(plugins)
foreach(plugin IN LISTS plugin_files)
  list(APPEND plugins --plugin "${plugin}")
endforeach()
file(REMOVE_RECURSE "${WORK}")
file(MAKE_DIRECTORY "${WORK}")

set(pd "examples/simulation/scenarios/pulse-doppler/point-target/config/pd-scenario.yaml")
set(fmcw "examples/simulation/scenarios/fmcw/point-target/fmcw-scenario.yaml")
set(sar "examples/simulation/scenarios/sar/spotlight/config/sar-td-scenario.yaml")
set(bistatic "examples/simulation/scenarios/pulse-doppler/bistatic/static-receiver.yaml")
# Every plausibility warning contains one of these.
set(any_warning "is below 1 MHz|dechirped beat|no synthetic aperture|outside the receive window|beyond the unambiguous range|past the next pulse")

# Validates `scenario` with the --set overrides in ARGN; checks the exit code and, for 0, that
# the result is valid. Leaves stderr in last_stderr.
function(validate name scenario expected_code)
  execute_process(COMMAND "${runner}" "${scenario}" --validate ${ARGN} ${plugins}
    WORKING_DIRECTORY "${ROOT}" RESULT_VARIABLE code OUTPUT_VARIABLE out ERROR_VARIABLE err)
  if(NOT code EQUAL expected_code)
    message(FATAL_ERROR "${name}: exit ${code}, expected ${expected_code}\n${out}\n${err}")
  endif()
  if(expected_code EQUAL 0 AND NOT out MATCHES "\"valid\":true")
    message(FATAL_ERROR "${name}: --validate did not report valid: ${out}")
  endif()
  set(last_stderr "${err}" PARENT_SCOPE)
endfunction()

# last_stderr has `text` (a literal) exactly once and no other plausibility warning.
function(expect_once name text)
  string(REGEX MATCHALL "${any_warning}" found "${last_stderr}")
  list(LENGTH found count)
  string(FIND "${last_stderr}" "${text}" at)
  if(NOT count EQUAL 1 OR at EQUAL -1)
    message(FATAL_ERROR "${name}: expected one warning with\n  ${text}\ngot:\n${last_stderr}")
  endif()
endfunction()

function(expect_none name)
  if(last_stderr MATCHES "${any_warning}")
    message(FATAL_ERROR "${name}: unexpected plausibility warning:\n${last_stderr}")
  endif()
endfunction()

# The examples as written.
foreach(entry "pd|${pd}" "fmcw|${fmcw}" "sar|${sar}" "bistatic|${bistatic}")
  string(REPLACE "|" ";" fields "${entry}")
  list(GET fields 0 name)
  list(GET fields 1 scenario)
  validate("${name} example" "${scenario}" 0)
  expect_none("${name} example")
endforeach()

# 1. A carrier in GHz written as Hz; 1 MHz itself is accepted quietly.
validate("carrier 10 Hz" "${pd}" 0 --set radar.carrier_hz=10)
expect_once("carrier 10 Hz" "$.radar.carrier_hz: 10 Hz is below 1 MHz (a wavelength of 3e+07 m); carrier_hz is in Hz, so 10 GHz is 10e9 or 1.0e10")
validate("carrier 1 MHz" "${pd}" 0 --set radar.carrier_hz=1.0e6)
expect_none("carrier 1 MHz")

# 2. A target on the radar for the whole collection is refused at its path; a target that only
# passes the radar is not.
validate("static target at the radar" "${pd}" 2
  --set "scene.targets=[{id: 1, position_m: [80, 0, 0]}, {id: 2, position_m: [0, 0, 0]}]")
if(NOT last_stderr MATCHES "\\$\\.scene\\.targets\\[1\\]: the target is at the radar for the whole collection \\(a zero-length leg")
  message(FATAL_ERROR "static target at the radar: unexpected diagnostic:\n${last_stderr}")
endif()
validate("target moving with the radar" "${pd}" 2
  --set "platform={position_m: [5, 0, 0], velocity_m_s: [0, 3, 0]}"
  --set "scene.targets=[{id: 1, position_m: [5, 0, 0], velocity_m_s: [0, 3, 0]}]")
if(NOT last_stderr MATCHES "\\$\\.scene\\.targets\\[0\\]: the target is at the radar")
  message(FATAL_ERROR "target moving with the radar: unexpected diagnostic:\n${last_stderr}")
endif()
validate("target at the bistatic receiver" "${bistatic}" 2
  --set "scene.targets=[{id: 1, position_m: [2000, 500, 10]}]")
if(NOT last_stderr MATCHES "\\$\\.scene\\.targets\\[0\\]: the target is at the receiving platform")
  message(FATAL_ERROR "target at the bistatic receiver: unexpected diagnostic:\n${last_stderr}")
endif()
# A target riding the platform's own kinematics model at its body origin.
file(READ "${ROOT}/${pd}" pd_text)
string(REPLACE "platform: {position_m: [0, 0, 0]}"
  "kinematics: {ship: {type: linear, position_m: [0, 0, 0], velocity_m_s: [5, 0, 0]}}\nplatform: {kinematics: ship}"
  riding "${pd_text}")
string(REPLACE "{id: 102, position_m: [80, 0, 0], velocity_m_s: [0, 0, 0]"
  "{id: 102, position_m: [0, 0, 0], kinematics: ship" riding "${riding}")
file(WRITE "${WORK}/riding.yaml" "${riding}")
validate("target on the platform's body" "${WORK}/riding.yaml" 2)
if(NOT last_stderr MATCHES "\\$\\.scene\\.targets\\[2\\]: the target is at the radar")
  message(FATAL_ERROR "target on the platform's body: unexpected diagnostic:\n${last_stderr}")
endif()

# 3. An FMCW beat above the ADC's Nyquist frequency: every target, named by the first.
validate("fmcw beat" "${fmcw}" 0 --set radar.ramp.slope_hz_per_s=1.0e14)
expect_once("fmcw beat" "$.scene.targets[0]: at ")
if(NOT last_stderr MATCHES "its dechirped beat, \\|radar\\.ramp\\.slope_hz_per_s\\| x delay = [0-9.e+]+ Hz, is above the ADC's Nyquist frequency radar\\.sample_rate_hz / 2 = 2e\\+06 Hz \\(and 4 more targets\\), so it aliases")
  message(FATAL_ERROR "fmcw beat: unexpected text:\n${last_stderr}")
endif()

# 4. A SAR platform at rest.
validate("sar at rest" "${sar}" 0 --set "platform.velocity_m_s=[0, 0, 0]")
expect_once("sar at rest" "$.platform.velocity_m_s: the SAR platform does not move, so the collection has no synthetic aperture")

# 5. PD: echoes outside the receive window (0 to 191.9 m here), and targets beyond the
# unambiguous range without history.
validate("pd beyond the window" "${pd}" 0
  --set "scene.targets=[{id: 1, position_m: [80, 0, 0]}, {id: 2, position_m: [500, 0, 0]}, {id: 3, position_m: [900, 0, 0]}]")
expect_once("pd beyond the window" "$.scene.targets[1]: its echo at the first pulse, from 500 m, falls outside the receive window, 0 to 191.867 m (radar.sample_delay_s to sample_delay_s + samples / sample_rate_hz) (and 1 more target), so it is missing from the data")
validate("pd leaves the window" "${pd}" 0
  --set "scene.targets=[{id: 1, position_m: [191.5, 0, 0], velocity_m_s: [1000, 0, 0]}]")
expect_once("pd leaves the window" "$.scene.targets[0]: its echo at the last pulse, from 193.05 m")
validate("pd sample delay" "${pd}" 0 --set radar.sample_delay_s=1.0e-6)
expect_once("pd sample delay" "$.scene.targets[0]: its echo at the first pulse, from 30 m, falls outside the receive window, 149.896 to 341.763 m (radar.sample_delay_s to sample_delay_s + samples / sample_rate_hz) (and 4 more targets)")
# A window past the PRI without history: 1.28 us (191.9 m) against 1 us (149.9 m). The
# targets, 30 to 130 m, are all within R_u, so only the window warns; gated to the PRI it
# does not.
validate("pd window past the PRI" "${pd}" 0 --set radar.prf_hz=1.0e6)
expect_once("pd window past the PRI" "$.radar.samples: the receive window runs to 191.867 m (radar.sample_delay_s to sample_delay_s + samples / sample_rate_hz), past the next pulse at 1 / radar.prf_hz = 1e-06 s (the unambiguous range, 149.896 m); with radar.history_pulses 0 it keeps listening through that transmission and hears only its own pulse, so a target beyond 149.896 m appears unfolded at its true range, which no real radar can record; gate the window to the PRI with radar.receiver.gate_s: [0, 1e-06] (such targets then vanish) or set radar.history_pulses with a window within the PRI (they then fold)")
validate("pd window gated to the PRI" "${pd}" 0 --set radar.prf_hz=1.0e6
  --set "radar.receiver={gate_s: [0, 1.0e-6]}")
expect_none("pd window gated to the PRI")
# R_u = 74.9 m at 2 MHz: the 80, 105 and 130 m targets lie beyond it, inside the window, which
# runs past the PRI: both the window and the targets warn.
validate("pd beyond R_u" "${pd}" 0 --set radar.prf_hz=2.0e6)
string(REGEX MATCHALL "${any_warning}" found "${last_stderr}")
list(LENGTH found count)
string(FIND "${last_stderr}" "$.radar.samples: the receive window runs to 191.867 m" window_at)
string(FIND "${last_stderr}" "$.scene.targets[2]: at the first pulse it is at 80 m, beyond the unambiguous range c / (2 radar.prf_hz) = 74.9481 m (and 2 more targets); with radar.history_pulses 0 each window hears only its own pulse, so it appears unfolded at its true range, which no real radar can record (a real radar sees it folded onto a nearer range); set radar.history_pulses to fold the earlier pulses' echoes in, or gate the window to the PRI with radar.receiver.gate_s: [0, 5e-07] to drop it" target_at)
if(NOT count EQUAL 2 OR window_at EQUAL -1 OR target_at EQUAL -1)
  message(FATAL_ERROR "pd beyond R_u: expected the window and the target warnings:\n${last_stderr}")
endif()
# Gated to the PRI, the same targets vanish: their echoes miss the gated window.
validate("pd beyond R_u gated" "${pd}" 0 --set radar.prf_hz=2.0e6
  --set "radar.receiver={gate_s: [0, 5.0e-7]}")
expect_once("pd beyond R_u gated" "$.scene.targets[2]: its echo at the first pulse, from 80 m, falls outside the receive window, 0 to 74.9481 m (radar.sample_delay_s to sample_delay_s + samples / sample_rate_hz, within radar.receiver.gate_s) (and 2 more targets), so it is missing from the data")
# With history the earlier pulse's echo folds into the window (0 to 48 m here): the 80 and
# 105 m targets are heard folded (at 5 and 30 m); the 55 m target's echo falls after the
# window and, folded, before it, and the 130 m target's folds to 55 m, after it.
validate("pd history" "${pd}" 0
  --set radar.prf_hz=2.0e6 --set radar.samples=32 --set radar.history_pulses=1)
expect_once("pd history" "$.scene.targets[1]: its echo at the first pulse, from 55 m, falls outside the receive window, 0 to 47.9668 m (radar.sample_delay_s to sample_delay_s + samples / sample_rate_hz) (and 1 more target)")
message(STATUS "scenario plausibility checks passed")
