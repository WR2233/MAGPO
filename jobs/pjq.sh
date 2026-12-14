#!/bin/bash
# 自分のジョブの一覧に、台帳(logs/job_ledger.tsv)の説明を付けて表示する。使い方: jobs/pjq.sh [pjstat の引数]
cd "$(dirname "$0")/.."
ledger=logs/job_ledger.tsv; [ -f "${ledger}" ] || : > "${ledger}"
pjstat -l "$@" | awk -F'\t' 'NR==FNR { split($0, f, "\t"); d[f[1]] = f[3] " | " f[4]; next }
  { id = $0; sub(/^ +/, "", id); sub(/ .*/, "", id); if (id in d) print $0 "   # " d[id]; else print $0 }' "${ledger}" -
