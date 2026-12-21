"""seed ごとの方策ダンプ(probs_*_s{1,2,3}_best.npz)を、環境の軸(axis 1)でつないで 1 つにする。
使い方: python analysis/pool_policy_trace.py <入力dir> <出力dir> <task> <ラベル(例 123)> <seed 列(例 "1 2 3")> [--only magpo_student,magpo_guider]
--only を付けると、その手法だけを作る(MAGPO の seed 2 抜きなど)。"""
import sys, os, numpy as np
src, dst, task, label, seeds = sys.argv[1:6]; only = sys.argv[7].split(",") if len(sys.argv) > 7 else ["magpo_student", "magpo_guider", "sable", "mappo"]
os.makedirs(dst, exist_ok=True)
for m in only:
    ds = [np.load(f"{src}/probs_rware_{task}_{m}_s{s}_best.npz", allow_pickle=True) for s in seeds.split()]
    out = {}
    for k in ds[0].files:
        v = ds[0][k]
        out[k] = np.concatenate([d[k] for d in ds], axis=1) if v.ndim >= 2 and k not in ("joint",) else v
    np.savez_compressed(f"{dst}/probs_rware_{task}_{m}_s{label}_best.npz", **out)
    print(m, label, out["probs"].shape)
