#!/bin/bash
# MAGPO の student と guider を同じ状態で比べる取り出し(student の軌道に guider を並走させる)。
# 使い方: pjsub -x TASK=tiny-2ag -x SEED=1 -x RUN_ROOT=results/train/fault -x OUT_DIR=results/policy_trace jobs/wisteria_shadow.sh
#PJM -g gg45
#PJM -L rscgrp=share-short
#PJM -L gpu=1
#PJM -L elapse=02:00:00
#PJM -N shadow
#PJM -j
#PJM -o logs/shadow_%j.out

set -euo pipefail
TASK="${TASK:-tiny-2ag}"; SEED="${SEED:-1}"; CKPT="${CKPT:-best}"
RUN_ROOT="${RUN_ROOT:-results/train/fault}"; OUT_DIR="${OUT_DIR:-results/policy_trace}"
SAMPLES="${SAMPLES:-200}"; STEPS="${STEPS:-}"
cd "${PJM_O_WORKDIR:-$PWD}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export TMPDIR="$PWD/tmp/shadow_${PJM_JOBID:-local}"
mkdir -p logs "${OUT_DIR}" "${TMPDIR}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
"$PWD/.venv/bin/python" analysis/dump_student_guider_shadow.py --task "${TASK}" --seed "${SEED}" --ckpt "${CKPT}" \
  --run-root "${RUN_ROOT}" --samples "${SAMPLES}" ${STEPS:+--steps "${STEPS}"} \
  --out "${OUT_DIR}/shadow_rware_${TASK}_s${SEED}_${CKPT}.npz"
