# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Configure and build a consumer project (tests/simulator/installed by default) against a copy
# of the installed SDK without its plug-in directory (lib/curf/plugins), then run its
# program with LD_LIBRARY_PATH unset, so the shared libraries come from the copy through the
# program's and the libraries' run paths only, and no plug-in can be found; a nonzero exit fails
# the test. The copy is removed after a passing run.
# Inputs: SDK (install prefix), SOURCE (the consumer project), WORK (scratch directory owned by
# this test), PREFIX_PATH (':'-separated third-party dependency prefixes), CXX and PROGRAM (the
# executable the project builds, and the only target built; default simulator_consumer), and
# optionally COMPLEX_SCENE (ON or OFF, passed to the project as CURF_CONSUMER_COMPLEX_SCENE),
# PROGRAM_ARGUMENTS (optional executable arguments), RUN_REQUIRES and RUN_REJECTS (regular expressions the program's output must and must not match;
# empty or unset: no check).
foreach(required SDK SOURCE WORK)
  if(NOT DEFINED ${required} OR NOT IS_ABSOLUTE "${${required}}")
    message(FATAL_ERROR "${required} must be an absolute path")
  endif()
endforeach()
if(NOT DEFINED PROGRAM)
  set(PROGRAM simulator_consumer)
endif()
file(REMOVE_RECURSE "${WORK}")
file(MAKE_DIRECTORY "${WORK}")

function(run_checked step)
  execute_process(COMMAND ${ARGN} RESULT_VARIABLE result
    OUTPUT_FILE "${WORK}/${step}.log" ERROR_FILE "${WORK}/${step}.log")
  file(READ "${WORK}/${step}.log" output)
  if(NOT result EQUAL 0)
    message(FATAL_ERROR "${step} failed (${result}):\n${output}")
  endif()
  message(STATUS "${step}:\n${output}")
endfunction()

# The SDK without its plug-ins: the plug-in directory must exist in the SDK (so hiding it
# hides something) and be absent from the copy.
set(prefix "${WORK}/prefix")
if(NOT IS_DIRECTORY "${SDK}/lib/curf/plugins")
  message(FATAL_ERROR "${SDK}/lib/curf/plugins does not exist")
endif()
file(COPY "${SDK}/" DESTINATION "${prefix}" REGEX "/lib/curf/plugins$" EXCLUDE)
if(EXISTS "${prefix}/lib/curf/plugins" OR NOT EXISTS "${prefix}/lib/cmake/cuRF")
  message(FATAL_ERROR "the SDK copy in ${prefix} is not the SDK without its plug-ins")
endif()
message(STATUS "SDK copied to ${prefix} without lib/curf/plugins")

set(ENV{CMAKE_PREFIX_PATH} "${prefix}:${PREFIX_PATH}")
set(options)
if(DEFINED COMPLEX_SCENE)
  list(APPEND options "-DCURF_CONSUMER_COMPLEX_SCENE=${COMPLEX_SCENE}")
endif()
run_checked(configure "${CMAKE_COMMAND}" -S "${SOURCE}" -B "${WORK}/build" -G Ninja
  "-DCMAKE_CXX_COMPILER=${CXX}" -DCMAKE_BUILD_TYPE=Release ${options})
run_checked(build "${CMAKE_COMMAND}" --build "${WORK}/build" --parallel 2 --target "${PROGRAM}")
run_checked(run "${CMAKE_COMMAND}" -E env --unset=LD_LIBRARY_PATH
  "${WORK}/build/${PROGRAM}" ${PROGRAM_ARGUMENTS})
file(READ "${WORK}/run.log" run_output)
if(RUN_REQUIRES AND NOT run_output MATCHES "${RUN_REQUIRES}")
  message(FATAL_ERROR "the program's output does not match \"${RUN_REQUIRES}\"")
endif()
if(RUN_REJECTS AND run_output MATCHES "${RUN_REJECTS}")
  message(FATAL_ERROR "the program's output matches \"${RUN_REJECTS}\"")
endif()
file(REMOVE_RECURSE "${prefix}")
