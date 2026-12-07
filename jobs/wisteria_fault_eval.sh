#!/bin/bash
# 推論時の単一 agent 停止の評価ジョブ(analysis/eval_fault.py を1手法×1タスク×1seed で回す)。
# 学習は jobs/wisteria_coordsum.sh(SAVE_CKPT=1)で、チェックポイントを残してあること。
#
# 使い方(Wisteria のログインノードで):
#   pjsub -L rscgrp=share-debug -L elapse=00:30:00 \
#     -x METHOD=magpo_student -x TASK=3x10-30 -x SEED=1 -x RUN_ROOT=results_fault jobs/wisteria_fault_eval.sh
# 環境変数: METHOD(magpo_student|magpo_guider|sable|mappo) TASK SEED RUN_ROOT
#   CKPTS(既定 "best final") AGENTS(既定 all) PS(既定 0,0.1,0.25,0.5,1) EPISODES(既定 320)
#   OUT_DIR(既定 results_fault_eval) EXTRA_ARGS(例 "--override system.num_updates=20")
#
# 注意: #PJM 行の行末にコメントを書くと pjsub がエラーになる。
#PJM -g gg45
#PJM -L rscgrp=share-short
#PJM -L gpu=1
#PJM -L elapse=02:00:00
#PJM -N faulteval
#PJM -j
#PJM -o logs/faulteval_%j.out

set -euo pipefail
: "${METHOD:?METHOD が必要}" "${TASK:?TASK が必要}" "${SEED:?SEED が必要}" "${RUN_ROOT:?RUN_ROOT が必要}"
CKPTS="${CKPTS:-best final}"
AGENTS="${AGENTS:-all}"
PS="${PS:-0,0.1,0.25,0.5,1}"
EPISODES="${EPISODES:-320}"
OUT_DIR="${OUT_DIR:-results_fault_eval}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

cd "${PJM_O_WORKDIR:-$PWD}"
mkdir -p logs "${OUT_DIR}"
PY="$PWD/.venv/bin/python"
[ -x "${PY}" ] || { echo "ERROR: ${PY} not found" >&2; exit 1; }
export XLA_PYTHON_CLIENT_PREALLOCATE=false

echo "== host: $(hostname) method: ${METHOD} task: ${TASK} seed: ${SEED} ckpts: ${CKPTS} job: ${PJM_JOBID:-local}"
echo "== code: commit=$(git rev-parse HEAD 2>/dev/null || echo unknown) dirty=$([ -n "$(git status --porcelain --untracked-files=no 2>/dev/null)" ] && echo yes || echo no)"
"${PY}" -c "import jax; print('jax devices:', jax.devices())"

for ckpt in ${CKPTS}; do
  out="${OUT_DIR}/fault_${METHOD}_${TASK}_s${SEED}_${ckpt}.csv"
  rm -f "${out}"   # 追記式なので、再実行で二重にならないよう先に消す
  # shellcheck disable=SC2086
  "${PY}" analysis/eval_fault.py --method "${METHOD}" --task "${TASK}" --seed "${SEED}" \
    --run-root "${RUN_ROOT}" --agents "${AGENTS}" --ps "${PS}" --episodes "${EPISODES}" \
    --ckpt "${ckpt}" ${EXTRA_ARGS} --out "${out}"
done
echo "== done"
