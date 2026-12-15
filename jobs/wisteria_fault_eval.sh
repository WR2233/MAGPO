#!/bin/bash
# 推論時の単一 agent 停止の評価ジョブ(analysis/eval_fault.py を1手法×1タスク×1seed で回す)。
# 学習は jobs/wisteria_coordsum.sh(SAVE_CKPT=1)で、チェックポイントを残してあること。
#
# 使い方(Wisteria のログインノードで):
#   pjsub -L rscgrp=share-debug -L elapse=00:30:00 \
#     -x METHOD=magpo_student -x TASK=3x10-30 -x SEEDS=1 -x RUN_ROOT=results/train/fault jobs/wisteria_fault_eval.sh
# 環境変数: METHOD(magpo_student|magpo_guider|sable|mappo) TASK SEEDS(空白区切り。例 "1 2 3") RUN_ROOT
#   ENV_NAME(既定 coordsum。rware など)
#   CKPTS(既定 "best final") AGENTS(既定 all。複数なら "0 3") PS(既定 0,0.1,0.25,0.5,1。複数なら "0.5 1") EPISODES(既定 320)
#   ※ pjsub -x の値にカンマは使えない(次の変数の区切りになる)。空白区切りで渡す
#   OUT_DIR(既定 results/fault_eval/all) EXTRA_ARGS(例 "--override system.num_updates=20")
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
: "${METHOD:?METHOD が必要}" "${TASK:?TASK が必要}" "${RUN_ROOT:?RUN_ROOT が必要}"
SEEDS="${SEEDS:-${SEED:-}}"
: "${SEEDS:?SEEDS(または SEED)が必要}"
ENV_NAME="${ENV_NAME:-coordsum}"
CKPTS="${CKPTS:-best final}"
AGENTS="${AGENTS:-all}"
PS="${PS:-0,0.1,0.25,0.5,1}"
EPISODES="${EPISODES:-320}"
OUT_DIR="${OUT_DIR:-results/fault_eval/all}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
# pjsub -x は値のカンマを「次の変数の区切り」と解釈するので、AGENTS と PS は空白区切りでも渡せるようにする(例 -x "PS=0.5 1")
AGENTS="${AGENTS// /,}"
PS="${PS// /,}"

cd "${PJM_O_WORKDIR:-$PWD}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"   # このチェックアウトの mava を使う(.venv を共有していると別の場所を読む)
mkdir -p logs "${OUT_DIR}"
PY="$PWD/.venv/bin/python"
[ -x "${PY}" ] || { echo "ERROR: ${PY} not found" >&2; exit 1; }
export XLA_PYTHON_CLIENT_PREALLOCATE=false

echo "== host: $(hostname) env: ${ENV_NAME} method: ${METHOD} task: ${TASK} seeds: ${SEEDS} ckpts: ${CKPTS} job: ${PJM_JOBID:-local}"
echo "== code: commit=$(git rev-parse HEAD 2>/dev/null || echo unknown) dirty=$([ -n "$(git status --porcelain --untracked-files=no 2>/dev/null)" ] && echo yes || echo no)"
"${PY}" -c "import jax; print('jax devices:', jax.devices())"

for seed in ${SEEDS}; do
  for ckpt in ${CKPTS}; do
    out="${OUT_DIR}/fault_${ENV_NAME}_${METHOD}_${TASK}_s${seed}_${ckpt}.csv"
    rm -f "${out}"   # 追記式なので、再実行で二重にならないよう先に消す
    # shellcheck disable=SC2086
    "${PY}" analysis/eval_fault.py --env "${ENV_NAME}" --method "${METHOD}" --task "${TASK}" --seed "${seed}" \
      --run-root "${RUN_ROOT}" --agents "${AGENTS}" --ps "${PS}" --episodes "${EPISODES}" \
      --ckpt "${ckpt}" ${EXTRA_ARGS} --out "${out}"
  done
done
echo "== done"
