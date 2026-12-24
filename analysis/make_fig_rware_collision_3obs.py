"""観測 3×3 / 5×5 / 7×7 の衝突を、最良チェックポイントの方策ダンプ(--trace)から比べる。
fig 180 は学習ログからの版(analysis/make_fig_rware_collision_rate_logs.py)に移した。fig 181: 衝突した 2 agent の直前の距離(チェビシェフ)の内訳。
3×3 は results/policy_trace(環境 64 本、200 サンプル)、5×5 は results/policy_trace_obs2hq(環境 64 本)、7×7 は results/policy_trace_obs3(環境 64 本)。
使い方: uv run --no-project --with numpy --with matplotlib python analysis/make_fig_rware_collision_3obs.py"""
import os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
from rware_trace_common import DR, DC
plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]
OBS = [("", "results/policy_trace", "3×3"), ("-s2", "results/policy_trace_obs2hq", "5×5"), ("-s3", "results/policy_trace_obs3", "7×7")]
BASES = ["tiny-4ag", "medium-8ag-q4"]
M = [("magpo_student", "MAGPO student", "#2a78d6"), ("magpo_guider", "MAGPO guider", "#86b6ee"), ("sable", "Sable", "#008300"), ("mappo", "MAPPO", "#e67e22")]
HATCH = ["", "//", "xx"]
def events(f):
    d = np.load(f, allow_pickle=True); done = d["tr_done"]; T, E = done.shape
    first = np.where(done.any(0), done.argmax(0), T); ar = d["tr_agent_x"].astype(int); ac = d["tr_agent_y"].astype(int); dr_ = d["tr_agent_dir"].astype(int); act = d["action"]
    coll = np.where(first < T - 1)[0]; dist = []
    for e in coll:
        t = first[e]; x, y, dd, aa = ar[t, e], ac[t, e], dr_[t, e], act[t, e]; N = len(x)
        nx = np.where(aa == 1, np.clip(x + DR[dd], 0, None), x); ny = np.where(aa == 1, y + DC[dd], y); pair = None
        for i in range(N):
            for j in range(i + 1, N):
                if (nx[i] == nx[j] and ny[i] == ny[j]) or (nx[i] == x[j] and ny[i] == y[j] and nx[j] == x[i] and ny[j] == y[i]): pair = (i, j); break
            if pair: break
        if pair is None:
            pair = min(((max(abs(x[i] - x[j]), abs(y[i] - y[j])), (i, j)) for i in range(N) for j in range(i + 1, N)))[1]
        i, j = pair; dist.append(max(abs(x[i] - x[j]), abs(y[i] - y[j])))
    return len(coll), E, dist
R = {}
for base in BASES:
    for oi, (suf, dn, on) in enumerate(OBS):
        for m, _, _ in M:
            per = []
            for s in (1, 2, 3):
                f = f"{dn}/probs_rware_{base}{suf}_{m}_s{s}_best.npz"
                if os.path.exists(f): per.append(events(f))
            R[(base, on, m)] = per
print("衝突率(3 seed 合計 %)と件数")
fig, axs = plt.subplots(2, 3, figsize=(15, 7.5), sharey=True, layout="constrained")
for r, base in enumerate(BASES):
    for c, (_, _, on) in enumerate(OBS):
        ax = axs[r, c]
        for i, (m, lab, col) in enumerate(M):
            per = R[(base, on, m)]; d = np.concatenate([np.array(p[2]) for p in per]) if per else np.array([])
            C = sum(p[0] for p in per); E = sum(p[1] for p in per)
            print(f"  {base:14s}{on} {m:14s} 衝突率 {C / E * 100:5.1f}% ({C}/{E})  距離1 {np.mean(d == 1) * 100 if len(d) else float('nan'):4.0f}% 距離2 {np.mean(d == 2) * 100 if len(d) else float('nan'):4.0f}% 3以上 {np.mean(d >= 3) * 100 if len(d) else float('nan'):4.0f}%")
            if len(d):
                b = np.array([np.mean(d == 1), np.mean(d == 2), np.mean(d >= 3)]) * 100
                ax.bar(i, b[0], 0.7, color=col, alpha=.95); ax.bar(i, b[1], 0.7, bottom=b[0], color=col, alpha=.55, hatch="//", ec="k"); ax.bar(i, b[2], 0.7, bottom=b[0] + b[1], color="#bbbbbb", ec="k")
                ax.text(i, 101, f"n={len(d)}", ha="center", fontsize=8)
        ax.set_xticks(range(4)); ax.set_xticklabels([l for _, l, _ in M], fontsize=8); ax.set_ylim(0, 108); ax.grid(axis="y", alpha=.25)
        ax.set_title(f"{base}  観測 {on}", fontsize=11, loc="left")
        if c == 0: ax.set_ylabel("衝突した 2 agent の距離の内訳 (%)\n無地 = 距離 1、斜線 = 距離 2、灰 = 3 以上")
fig.suptitle("衝突の直前、衝突した 2 agent の距離(距離 2 は 3×3 では互いに見えない。5×5・7×7 では見える)", fontsize=11)
fig.savefig("figures/06_rware_scaling/181_rware_collision_distance_3obs.png", dpi=140)
