#!/bin/bash
# 方策の確率の取り出し(任意の環境): 行動確率(4手法)と、条件付き確率(Sable・guider)。
# COND=0 を付けると、条件付き確率のダンプを省く。
# TRACE=1 を付けると、RWARE の状態(位置・向き・荷・棚・要求)、観測、行動マスク、終了フラグも保存する。
# 使い方: pjsub -x ENV=rware -x TASK=large-4ag -x SEED=1 -x RUN_ROOT=results/train/x2_rware -x OUT_DIR=results/policy_x2 jobs/wisteria_policy_general.sh
#PJM -g gg45
#PJM -L rscgrp=share-short
#PJM -L gpu=1
#PJM -L elapse=02:00:00
#PJM -N policy
#PJM -j
#PJM -o logs/policy_%j.out

set -euo pipefail
ENV="${ENV:-rware}"; TASK="${TASK:-large-4ag}"; SEED="${SEED:-1}"; CKPT="${CKPT:-best}"
RUN_ROOT="${RUN_ROOT:-results/train/x2_rware}"; OUT_DIR="${OUT_DIR:-results/policy}"
SAMPLES="${SAMPLES:-200}"; STEPS="${STEPS:-}"   # RWARE は 1 エピソードが長いので、1 状態あたりのサンプル数を減らす
cd "${PJM_O_WORKDIR:-$PWD}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export TMPDIR="$PWD/tmp/policy_${PJM_JOBID:-local}"
mkdir -p logs "${OUT_DIR}" "${TMPDIR}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
PY="$PWD/.venv/bin/python"
for m in magpo_student magpo_guider sable mappo; do
  "${PY}" analysis/dump_action_probs.py --method "$m" --env "${ENV}" --task "${TASK}" --seed "${SEED}" --ckpt "${CKPT}" \
    --run-root "${RUN_ROOT}" --samples "${SAMPLES}" ${STEPS:+--steps "${STEPS}"} ${TRACE:+--trace} \
    --out "${OUT_DIR}/probs_${ENV}_${TASK}_${m}_s${SEED}_${CKPT}.npz"
done
# COND=0 で、条件付き確率(cond_*)のダンプを省く(動きの分析など、行動確率と状態だけで足りるとき)
for m in $([ "${COND:-1}" = "0" ] || echo sable magpo_guider); do
  "${PY}" analysis/dump_conditional_general.py --method "$m" --env "${ENV}" --task "${TASK}" --seed "${SEED}" --ckpt "${CKPT}" \
    --run-root "${RUN_ROOT}" --out "${OUT_DIR}/cond_${ENV}_${TASK}_${m}_s${SEED}_${CKPT}.npz"
done
