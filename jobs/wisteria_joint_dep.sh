#!/bin/bash
# 同じ状態で joint action を繰り返しサンプルし、agent 間の行動の依存(MI)を測る(analysis/measure_joint_dependence.py)。
# 使い方: pjsub -x ENV=rware -x TASK=tiny-4ag -x RUN_ROOT=results/train/fault -x OUT_DIR=results/joint_dep3 [-x SEEDS="1 2 3"] jobs/wisteria_joint_dep.sh
#PJM -g gg45
#PJM -L rscgrp=share-short
#PJM -L gpu=1
#PJM -L elapse=02:00:00
#PJM -N jointdep
#PJM -j
#PJM -o logs/jointdep_%j.out

set -uo pipefail
ENV="${ENV:-rware}"; TASK="${TASK:-tiny-4ag}"; CKPT="${CKPT:-best}"; SEEDS="${SEEDS:-1 2 3}"
RUN_ROOT="${RUN_ROOT:-results/train/fault}"; OUT_DIR="${OUT_DIR:-results/joint_dep3}"
SAMPLES="${SAMPLES:-200}"; EPISODES="${EPISODES:-64}"; EVERY="${EVERY:-10}"
cd "${PJM_O_WORKDIR:-$PWD}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export TMPDIR="$PWD/tmp/jointdep_${PJM_JOBID:-local}"
mkdir -p logs "${OUT_DIR}" "${TMPDIR}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
PY="$PWD/.venv/bin/python"
for s in ${SEEDS}; do
  for m in sable magpo_guider magpo_student mappo; do
    "${PY}" analysis/measure_joint_dependence.py --method "$m" --env "${ENV}" --task "${TASK}" --seed "$s" --ckpt "${CKPT}" \
      --run-root "${RUN_ROOT}" --samples "${SAMPLES}" --episodes "${EPISODES}" --every "${EVERY}" --steps 500 \
      --out "${OUT_DIR}/${TASK}_${m}_s${s}.npz" || echo "FAILED $m s$s"
  done
done
echo "== done task=${TASK}"
