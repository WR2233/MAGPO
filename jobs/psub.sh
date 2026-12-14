#!/bin/bash
# pjsub の薄いラッパー: ジョブ名(-N)を付けて投入し、説明を台帳(logs/job_ledger.tsv)に残す。
# 使い方: jobs/psub.sh <ジョブ名> "<説明>" <pjsub の引数...> jobs/wisteria_coordsum.sh
#   例: jobs/psub.sh x4-sable-cs "Sable 4倍 CoordSum 3タスク seed1-3" -L rscgrp=share -L elapse=16:00:00 -x SYSTEM=sable ... jobs/wisteria_coordsum.sh
# 一覧は jobs/pjq.sh(pjstat の一覧に台帳の説明を付ける)。ジョブ名は pjstat だと 10 文字で切れる。全体は pjstat -l。
set -euo pipefail
name="$1"; desc="$2"; shift 2
mkdir -p logs
out="$(pjsub -N "${name}" "$@" 2>&1)"; echo "${out}"
id="$(echo "${out}" | sed -n 's/.*Job \([0-9][0-9]*\) submitted.*/\1/p')"
[ -n "${id}" ] && printf '%s\t%s\t%s\t%s\n' "${id}" "$(date +%m/%d_%H:%M)" "${name}" "${desc}" >> logs/job_ledger.tsv
