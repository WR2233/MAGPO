#!/bin/bash
# 論文 Figure (a) CoordSum の再現ジョブ。1ジョブ = 1手法 × (複数タスク × 複数seed) を同一GPUで並列実行。
# ハイパーパラメータは jobs/coordsum_overrides.py が experiment_data/params.csv から生成する。
#
# 使い方:
#   pjsub -x SYSTEM=magpo -x TASK=3x10-30 -x MODE=test jobs/wisteria_coordsum.sh   # 速度測定
#   pjsub -x SYSTEM=magpo jobs/wisteria_coordsum.sh                                # 本番(4タスク, seed 1)
#   bash jobs/submit_coordsum.sh                                                   # 全手法まとめて
#
# 注意: #PJM 行の行末にコメントを書くと pjsub がエラーになる。
#PJM -g gg45
#PJM -L rscgrp=share-short
#PJM -L gpu=1
#PJM -L elapse=01:00:00
#PJM -N coordsum
#PJM -j
#PJM -o logs/coordsum_%j.out

set -euo pipefail

SYSTEM="${SYSTEM:-magpo}"        # magpo | mappo | happo | sable | mat
TASK="${TASK:-all}"              # all | 3x10-30 | 3x30-50 | 5x20-80 | 8x15-100
SEED_START="${SEED_START:-1}"
SEED_END="${SEED_END:-1}"
MAXPAR="${MAXPAR:-4}"            # 同時に走らせる run 数
MODE="${MODE:-full}"             # test(20更新) | full(論文設定)
ENV_NAME="${ENV_NAME:-coordsum}"          # coordsum | rware | smax | connector(rware/smax/connector は TASK にタスク名を空白区切りで渡す)
# Hydra の env グループ名。params.csv の env_name(ENV_NAME)と違うときに指定する。例: ENV_NAME=connector ENV_CONFIG=vector-connector
ENV_CONFIG="${ENV_CONFIG:-${ENV_NAME}}"
RESULTS_ROOT="${RESULTS_ROOT:-results/train/base}"   # 結果の保存先(実験条件ごとに分けるため)

if [ "${TASK}" = "all" ]; then TASKS="3x10-30 3x30-50 5x20-80 8x15-100"; else TASKS="${TASK}"; fi
SEEDS="$(seq "${SEED_START}" "${SEED_END}" | tr '\n' ' ')"

cd "${PJM_O_WORKDIR:-$PWD}"
mkdir -p logs
PY="$PWD/.venv/bin/python"
if [ ! -x "${PY}" ]; then
  echo "ERROR: ${PY} not found. Run 'uv sync --extra cuda12' in $PWD on the login node." >&2
  exit 1
fi
export XLA_PYTHON_CLIENT_PREALLOCATE=false

# 実行したコードのバージョン(commit)を記録する。git が無い場所(rsync で送った作業ディレクトリ)では
# 送信前にローカルで作った .code_version(jobs/write_code_version.sh)を使う。
code_version() {
  if git rev-parse --git-dir >/dev/null 2>&1; then
    local dirty="no"
    [ -n "$(git status --porcelain --untracked-files=no 2>/dev/null)" ] && dirty="yes"
    echo "commit=$(git rev-parse HEAD) branch=$(git rev-parse --abbrev-ref HEAD) dirty=${dirty}"
  elif [ -f .code_version ]; then
    cat .code_version
  else
    echo "commit=unknown"
  fi
}
CODE_VERSION="$(code_version)"

echo "== host: $(hostname) system: ${SYSTEM} tasks: ${TASKS} seeds: ${SEEDS} mode: ${MODE} maxpar: ${MAXPAR}"
echo "== code: ${CODE_VERSION}"
"${PY}" -c "import jax; print('jax devices:', jax.devices())"

run_one() {
  local task="$1" seed="$2"
  local spec script
  spec="$("${PY}" jobs/coordsum_overrides.py "${SYSTEM}" "${task}" "${ENV_NAME}")"
  script="$(echo "${spec}" | head -n 1)"
  local envargs
  case "${ENV_NAME}" in
    smax) envargs=(env=smax "env.scenario.task_name=${task}") ;;
    *)    envargs=(env="${ENV_CONFIG}" env/scenario="${task}") ;;
  esac
  local overrides=()
  while IFS= read -r line; do overrides+=("${line}"); done < <(echo "${spec}" | tail -n +2)
  if [ "${MODE}" = "test" ]; then
    overrides+=("system.num_updates=20" "arch.num_evaluation=2")
  fi
  # 学習時間の倍率: num_updates と num_evaluation を UPDATES_SCALE 倍する(評価間隔は変えない)
  if [ -n "${UPDATES_SCALE:-}" ]; then
    local scaled=() o
    for o in "${overrides[@]}"; do
      case "${o}" in
        system.num_updates=*|arch.num_evaluation=*) scaled+=("${o%%=*}=$(( ${o#*=} * UPDATES_SCALE ))") ;;
        *) scaled+=("${o}") ;;
      esac
    done
    overrides=("${scaled[@]}")
  fi
  # 追加の override(空白区切り)。例: EXTRA_OVERRIDES="system.clip_gpo=1"
  if [ -n "${EXTRA_OVERRIDES:-}" ]; then
    local extra; read -r -a extra <<< "${EXTRA_OVERRIDES}"
    overrides+=("${extra[@]}")
  fi
  # 手元(Mac)での動作確認用: 環境数を絞る
  if [ -n "${NUM_ENVS:-}" ]; then
    overrides+=("arch.num_envs=${NUM_ENVS}")
  fi
  # チェックポイント保存(推論時の故障評価用)。SAVE_CKPT=1 で、最良点と最終点の両方を残す。
  #   最良点: Checkpointer の best_fn(評価の episode return 最大)で max_to_keep=1 が残す
  #   最終点: keep_period を最終ステップにして、周期の倍数として消されないようにする
  # 保存先は cwd 基準なので、並列 run が衝突しないよう rel_dir に run 名を含める。1 run = 1 ディレクトリ(checkpoints/<model>/ckpt/<step>)。
  if [ "${SAVE_CKPT:-0}" = "1" ]; then
    local final_step
    final_step="$("${PY}" jobs/final_step.py "${script}" "${envargs[@]}" "${overrides[@]}" system.total_timesteps=null 2>/dev/null | tail -n 1)"
    case "${final_step}" in ''|*[!0-9]*) echo "ERROR: 最終ステップを計算できない: '${final_step}'" >&2; return 1 ;; esac
    # UPDATES_SCALE=k(k>1)のときは、1 倍・2 倍・…の時点の最終点も残す(keep_period を「1 倍の最終ステップ」にして、その倍数をすべて残す)。
    # あわせて、各倍率の時点までの最良点も、checkpoints_{k}x に残す(k=1..UPDATES_SCALE-1。最良点は区間ごとに 1 つだけ残る)。
    local keep_period="${final_step}" scale="${UPDATES_SCALE:-1}"
    if [ "${scale}" -gt 1 ]; then
      keep_period=$(( final_step / scale ))
      overrides+=("+logger.checkpointing.partial_bests=$(( scale - 1 ))")
    fi
    overrides+=("logger.checkpointing.save_model=True" \
      "logger.checkpointing.save_args.rel_dir=${RESULTS_ROOT}/${ENV_NAME}_${SYSTEM}_${task}_s${seed}/checkpoints" \
      "logger.checkpointing.save_args.checkpoint_uid=ckpt" \
      "logger.checkpointing.save_args.keep_period=${keep_period}")
  fi
  # run ごとの専用 TMPDIR(同時JITコンパイル時の /tmp 競合による ptxas エラー対策)
  local tmpd="$PWD/tmp/${PJM_JOBID:-local}_${SYSTEM}_${task}_s${seed}"
  mkdir -p "${tmpd}"
  export TMPDIR="${tmpd}"
  local log="logs/${ENV_NAME}_${SYSTEM}_${task}_s${seed}_${PJM_JOBID:-local}.out"
  : > "${log}"
  echo "== code: ${CODE_VERSION} script: ${script} system: ${SYSTEM} job: ${PJM_JOBID:-local}" >> "${log}"
  # 結果ディレクトリにも、どのコードで実行したかを残す
  local rdir="${RESULTS_ROOT}/${ENV_NAME}_${SYSTEM}_${task}_s${seed}"
  mkdir -p "${rdir}"
  {
    echo "${CODE_VERSION}"
    echo "script=${script}"
    echo "system=${SYSTEM} task=${task} seed=${seed} job=${PJM_JOBID:-local} date=$(date +%Y-%m-%dT%H:%M:%S)"
    echo "overrides=${overrides[*]}"
  } > "${rdir}/code_version.txt"
  local attempt
  for attempt in 1 2 3; do
    echo "== attempt ${attempt}" >> "${log}"
    if "${PY}" "${script}" \
      "${envargs[@]}" \
      "${overrides[@]}" \
      system.total_timesteps=null \
      system.seed="${seed}" \
      logger.base_exp_path="${RESULTS_ROOT}/${ENV_NAME}_${SYSTEM}_${task}_s${seed}" \
      logger.loggers.json.enabled=True \
      >> "${log}" 2>&1; then
      rm -rf "${tmpd}"
      return 0
    fi
    echo "== attempt ${attempt} failed, retrying" >> "${log}"
    sleep 10
  done
  return 1
}

# 失敗した run は FAILDIR にファイルを作って記録する(wait -n を使わないので bash 3.2 でも動く)
FAILDIR="$(mktemp -d "${PWD}/logs/.fail_XXXXXX")"
for t in ${TASKS}; do
  for s in ${SEEDS}; do
    while [ "$(jobs -r | wc -l)" -ge "${MAXPAR}" ]; do sleep 5; done
    ( run_one "${t}" "${s}" || touch "${FAILDIR}/${t}_s${s}" ) &
    sleep "${STAGGER:-20}"
  done
done
wait
fail="$(ls "${FAILDIR}" | wc -l | tr -d ' ')"
if [ "${fail}" -gt 0 ]; then echo "== FAILED runs: $(ls "${FAILDIR}" | tr '\n' ' ')"; fi
rm -rf "${FAILDIR}"
echo "== done system=${SYSTEM} failed_runs=${fail}"
[ "${fail}" -eq 0 ]
