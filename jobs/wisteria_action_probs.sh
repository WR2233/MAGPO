#!/bin/bash
# CoordSum の行動確率の取り出し(analysis/dump_action_probs.py を4手法ぶん回す)。
# 使い方: pjsub -x TASK=3x10-30 -x SEED=1 [-x RUN_ROOT=results/train/x2_coordsum -x OUT_DIR=results/action_probs/x2] jobs/wisteria_action_probs.sh
#PJM -g gg45
#PJM -L rscgrp=share-debug
#PJM -L gpu=1
#PJM -L elapse=00:30:00
#PJM -N probs
#PJM -j
#PJM -o logs/probs_%j.out

set -euo pipefail
TASK="${TASK:-3x10-30}"; SEED="${SEED:-1}"; CKPT="${CKPT:-best}"
OUT_DIR="${OUT_DIR:-results/action_probs/x1}"
RUN_ROOT="${RUN_ROOT:-results/train/fault}"   # チェックポイントのある結果ディレクトリ(2 倍学習なら results/train/x2_coordsum)
cd "${PJM_O_WORKDIR:-$PWD}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"   # このチェックアウトの mava を使う(.venv を共有していると別の場所を読む)
export TMPDIR="$PWD/tmp/probs_${PJM_JOBID:-local}"   # /tmp での ptxas の失敗を避ける
mkdir -p logs "${OUT_DIR}" "${TMPDIR}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
for m in magpo_student magpo_guider sable mappo; do
  "$PWD/.venv/bin/python" analysis/dump_action_probs.py --method "$m" --task "${TASK}" --seed "${SEED}" --ckpt "${CKPT}" --run-root "${RUN_ROOT}" \
    --out "${OUT_DIR}/probs_${TASK}_${m}_s${SEED}_${CKPT}.npz"
done
