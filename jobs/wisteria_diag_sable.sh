#!/bin/bash
# Sable / guider が前の agent の行動を使っているかの診断(analysis/diagnose_sable_conditioning.py)。
#PJM -g gg45
#PJM -L rscgrp=share-debug
#PJM -L gpu=1
#PJM -L elapse=00:30:00
#PJM -N diag
#PJM -j
#PJM -o logs/diag_%j.out

set -euo pipefail
cd "${PJM_O_WORKDIR:-$PWD}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"   # このチェックアウトの mava を使う(.venv を共有していると別の場所を読む)
export TMPDIR="$PWD/tmp/diag_${PJM_JOBID:-local}"
mkdir -p logs "${TMPDIR}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
for task in 3x30-50 3x10-30; do
  for m in sable magpo_guider; do
    "$PWD/.venv/bin/python" analysis/diagnose_sable_conditioning.py --method "$m" --task "$task" --seed 1
  done
done
