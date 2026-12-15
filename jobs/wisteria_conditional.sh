#!/bin/bash
# Sable / guider の条件付き確率の取り出し。LABELS で対象を選ぶ(既定はシャッフルありの results/train/fault のみ)。
# 無し版は学習完了を確かめてから: pjsub -x LABELS=noshuffle jobs/wisteria_conditional.sh  (学習途中のモデルも読めてしまうので注意)
#PJM -g gg45
#PJM -L rscgrp=share-debug
#PJM -L gpu=1
#PJM -L elapse=00:30:00
#PJM -N cond
#PJM -j
#PJM -o logs/cond_%j.out

set -euo pipefail
cd "${PJM_O_WORKDIR:-$PWD}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export TMPDIR="$PWD/tmp/cond_${PJM_JOBID:-local}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
TASK="${TASK:-3x30-50}"; SEED="${SEED:-1}"
mkdir -p logs results/conditional "${TMPDIR}"
for label in ${LABELS:-shuffle}; do
  case "${label}" in shuffle) root=results/train/fault ;; noshuffle) root=results/train/noshuffle ;; *) echo "unknown label ${label}"; exit 1 ;; esac
  for m in sable magpo_guider; do
    "$PWD/.venv/bin/python" analysis/dump_conditional_probs.py --method "$m" --task "${TASK}" --seed "${SEED}" --run-root "$root" \
      --out "results/conditional/cond_${TASK}_${label}_${m}_s${SEED}.npz" || echo "SKIP ${label} ${m}"
  done
done
