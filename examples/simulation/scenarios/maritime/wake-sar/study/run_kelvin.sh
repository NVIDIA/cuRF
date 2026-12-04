#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Run the Kelvin study inside the development container (numpy FP64; no CUDA is started):
#
#   run_kelvin.sh --dev RUN [WORKERS]            reference checks that fit the time limits: the hulls, the
#                                                Wigley (Michell C_w, K7), the Wigley far field, the spectral
#                                                evaluator cross-check and K8
#   run_kelvin.sh --a8 RUN WORKERS STAGE...      the review hull with the exact-jump source (exact
#                                                sheets, N_x cap 1024), one stage at a time:
#     geometry            waterline lengths, the exact-jump validity table, T0-T3, T2 with a noise floor,
#                         the T4 change location, the exact-sheet Kochin change
#     farfield            the far-field levels (A1, A3, f_drop) of the pi/2 and unbanded review cases
#     protocol:CASE       the halving protocol for the cases whose key contains CASE
#                         (for example "fdr|7.0000|pi/2", or "unlimited" for every unbanded case);
#                         protocol.json merges every finished case of the run
#     a4                  the time step of the pi/2 cases in protocol.json
#     t5                  the closure against option (a) alone at the chosen levels
#     fit                 the panel rule refit (rest waterline lengths) and the GPU cost model; the
#                         refit is not the rule the model ships, see the last paragraph
#     k2:FN               the K2 power-law form at Wigley Froude number FN (0.2, 0.35 or 0.5);
#                         k2_a13.json merges the finished ones
#
# Limits: WORKERS <= 8 (default 8), every stage ends within 10 minutes (timeout 600; a stage that
# does not finish is reported as such), so a full --a8 run is a sequence of short calls. The pi/0.5
# review protocols, K1 and K3-K6, the tail study and the frozen option do not fit these limits; their
# results are evidence only.
#
# The review hull is the feeder (examples/simulation/assets/feeder), at 7 and 9 m/s. The panel
# rule the wake model ships was fitted by the fit stage over the Wigley and three earlier review hulls
# whose meshes are not distributed; it cannot be regenerated from the repository and is kept in
# w0_common.SHIPPED_PANEL_RULE. The fit stage now refits the Wigley and feeder cases and reports the
# shipped rule's counts against them.
#
# The fit reads the Wigley cases (unchanged by the exact jumps, T0) from W0_REF_RUN (default dev). Every output
# directory gets commit.txt and study_status.txt, stamped by each stage (HEAD, the git status of the
# study directory and the SHA-256 of every study script), and one log per stage.
set -Eeuo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

root="$(cd "$(dirname "$0")/../../../../../.." && pwd)"
study_dir="${root}/examples/simulation/scenarios/maritime/wake-sar/study"
out_root="${root}/examples/simulation/scenarios/maritime/wake-sar/data/output/w0-kelvin"
cd "${study_dir}"
usage="usage: run_kelvin.sh --dev RUN [WORKERS] | --a8 RUN WORKERS STAGE..."
mode="${1:?${usage}}"
run="${2:?${usage}}"
workers="${3:-8}"
shift $(( $# < 3 ? $# : 3 ))
(( workers <= 8 )) || { echo "at most 8 workers" >&2; exit 1; }
out="${out_root}/${run}"
# Steps send their output to logs, so name the step that failed and where its log is (on the
# script's stderr: a function's own redirection would put the message in the log).
exec {stderr_fd}>&2
trap 'rc=$?; ((BASH_SUBSHELL)) || echo "$0: line ${LINENO}${FUNCNAME:+ (in ${FUNCNAME[0]}, called from line ${BASH_LINENO[0]})}" \
  "failed (exit ${rc}): ${BASH_COMMAND}; see the logs in ${out}" >&${stderr_fd}' ERR
cap() { timeout 600 "$@"; }

stamp() {        # stamp STAGE: record the code state that produced the stage's outputs
  mkdir -p "${out}"
  echo "${1} $(git -C "${root}" rev-parse HEAD 2>/dev/null || echo unknown) $(date -u +%FT%TZ)" >> "${out}/commit.txt"
  { echo "## ${1} $(date -u +%FT%TZ)"
    { git -C "${root}" status --short -- "${study_dir}" 2>/dev/null || echo "(not a git checkout)"; }
    (cd "${study_dir}" && sha256sum w0_common.py kelvin_*.py run_kelvin.sh)
  } >> "${out}/study_status.txt"
}

if [[ "${mode}" == "--dev" ]]; then
  if [[ -d "${out}" && -n "$(ls -A "${out}")" ]]; then
    echo "run directory ${out} is not empty; choose a new RUN" >&2
    exit 1
  fi
  stamp dev
  cap python kelvin_steady.py --run "${run}" --items hulls wigley > "${out}/hulls_wigley.log" 2>&1
  W0_ONLY=wigley cap python kelvin_steady.py --run "${run}" --items farfield --workers "${workers}" \
    > "${out}/farfield.log" 2>&1
  cap python kelvin_spectral.py --run "${run}" --items validate --workers "${workers}" > "${out}/validate.log" 2>&1
  cap python kelvin_transient.py --run "${run}" --workers "${workers}" > "${out}/k8.log" 2>&1
  echo "done: ${out}"
  exit 0
fi

[[ "${mode}" == "--a8" && $# -gt 0 ]] || { echo "${usage}" >&2; exit 1; }
export W0_SOURCE=A8
for stage in "$@"; do
  stamp "${stage}"
  case "${stage}" in
    geometry)
      cap python kelvin_a8.py --run "${run}" --items waterline validity t0123 t2a17 t4dom q86frozen \
        > "${out}/geometry.log" 2>&1 ;;
    farfield)
      W0_BANDS="pi/2 unlimited" cap python kelvin_steady.py --run "${run}" --items farfield --workers "${workers}" \
        > "${out}/farfield.log" 2>&1 ;;
    protocol:*)
      case_key="${stage#protocol:}"
      tag="$(echo "${case_key}" | tr -c 'A-Za-z0-9.\n' '_')"
      W0_TAG="_${tag}" cap python kelvin_spectral.py --run "${run}" --items a2 --only "${case_key}" \
        --workers "${workers}" > "${out}/protocol_${tag}.log" 2>&1 || echo "protocol ${case_key}: not finished" >&2
      python -c 'import glob, json, sys
d = {}
for f in sorted(glob.glob(sys.argv[1] + "/protocol_*.json")):
    d.update(json.load(open(f)))
json.dump(d, open(sys.argv[1] + "/protocol.json", "w"), indent=1)' "${out}" ;;
    a4)
      cap python kelvin_spectral.py --run "${run}" --items a4 --only "pi/2" --workers "${workers}" \
        > "${out}/a4.log" 2>&1 || echo "a4: not finished" >&2 ;;
    t5)
      cap python kelvin_a8.py --run "${run}" --items t5 --workers "${workers}" > "${out}/t5.log" 2>&1 \
        || echo "t5: not finished" >&2 ;;
    k2:*)
      fn="${stage#k2:}"
      W0_K2_FN="${fn}" W0_TAG="_${fn}" cap python kelvin_steady.py --run "${run}" --items k2a13 --workers "${workers}" \
        > "${out}/k2a13_${fn}.log" 2>&1 || echo "k2 ${fn}: not finished" >&2
      python -c 'import glob, json, sys
d = {}
for f in sorted(glob.glob(sys.argv[1] + "/k2_a13_*.json")):
    d.update(json.load(open(f)))
json.dump(d, open(sys.argv[1] + "/k2_a13.json", "w"), indent=1)' "${out}" ;;
    fit)
      W0_REF_RUN="${W0_REF_RUN:-dev}" cap python kelvin_spectral.py --run "${run}" --items rule2 > "${out}/rule.log" 2>&1
      cap python kelvin_cost.py --run "${run}" > "${out}/cost.log" 2>&1 ;;
    *) echo "unknown stage ${stage}" >&2; exit 1 ;;
  esac
  echo "stage ${stage} done" >&2
done
