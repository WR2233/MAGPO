#!/bin/bash
# 1 agent の入力だけを差し替えたときの、各 agent のエンコーダ埋め込みの変化を測る(analysis/measure_embedding_sensitivity.py)。
# 使い方: pjsub -x ENV=rware -x TASK=tiny-4ag -x RUN_ROOT=results/train/fault -x OUT_DIR=results/emb_sens [-x SEEDS="1 2 3"] jobs/wisteria_emb_sens.sh
#PJM -g gg45
#PJM -L rscgrp=share-short
#PJM -L gpu=1
#PJM -L elapse=02:00:00
#PJM -N embsens
#PJM -j
#PJM -o logs/embsens_%j.out

set -uo pipefail
ENV="${ENV:-rware}"; TASK="${TASK:-tiny-4ag}"; CKPT="${CKPT:-best}"; SEEDS="${SEEDS:-1 2 3}"
RUN_ROOT="${RUN_ROOT:-results/train/fault}"; OUT_DIR="${OUT_DIR:-results/emb_sens}"
EPISODES="${EPISODES:-64}"; EVERY="${EVERY:-10}"; STEPS="${STEPS:-500}"
cd "${PJM_O_WORKDIR:-$PWD}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export TMPDIR="$PWD/tmp/embsens_${PJM_JOBID:-local}"
mkdir -p logs "${OUT_DIR}" "${TMPDIR}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
PY="$PWD/.venv/bin/python"
for s in ${SEEDS}; do
  for m in sable magpo_guider; do
    "${PY}" analysis/measure_embedding_sensitivity.py --method "$m" --env "${ENV}" --task "${TASK}" --seed "$s" --ckpt "${CKPT}" \
      --run-root "${RUN_ROOT}" --episodes "${EPISODES}" --every "${EVERY}" --steps "${STEPS}" \
      --out "${OUT_DIR}/${TASK}_${m}_s${s}.npz" || echo "FAILED $m s$s"
  done
done
echo "== done task=${TASK}"
