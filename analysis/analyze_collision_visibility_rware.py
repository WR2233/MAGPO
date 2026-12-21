"""衝突した瞬間に、衝突した agent 同士が互いの観測範囲に入っていたかを調べる(3×3 と 5×5 の比較)。
衝突 = 500 ステップ前に終わったエピソード。終了ステップの行動で、2 agent が同じマスに入る(または入れ替わる)組を衝突相手とする。
見つからなければ最も近い組を使う(割合を表示)。同じマスに入る 2 agent は距離が必ず 2 マス以内なので、5×5 では衝突相手は常に見える(自明)。そこで、距離 2(3×3 なら互いに見えない)だった割合を、3×3・5×5 の両方で比べる。
使い方: uv run --no-project --with numpy --with matplotlib python analysis/analyze_collision_visibility_rware.py [--num 170]"""
import argparse, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
from rware_trace_common import DR, DC, METHODS, sensor_range
plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]
ap = argparse.ArgumentParser(); ap.add_argument("--num", type=int, default=170); a = ap.parse_args()
SETS = [("tiny-4ag", "results/policy_trace"), ("tiny-4ag-s2", "results/policy_trace_obs2"), ("medium-8ag-q4", "results/policy_trace"), ("medium-8ag-q4-s2", "results/policy_trace_obs2")]
def events(f, rng):
    d = np.load(f, allow_pickle=True); done = d["tr_done"]; T, E = done.shape
    first = np.where(done.any(0), done.argmax(0), T); ar = d["tr_agent_x"].astype(int); ac = d["tr_agent_y"].astype(int); dr_ = d["tr_agent_dir"].astype(int); act = d["action"]
    n_ep = E; out = dict(n=0, vis=0, found=0, dist=[])
    for e in np.where(first < T - 1)[0]:
        t = first[e]; x, y, dd, aa = ar[t, e], ac[t, e], dr_[t, e], act[t, e]; N = len(x)
        nx = np.where(aa == 1, np.clip(x + DR[dd], 0, None), x); ny = np.where(aa == 1, y + DC[dd], y)
        pair = None
        for i in range(N):
            for j in range(i + 1, N):
                if (nx[i] == nx[j] and ny[i] == ny[j]) or (nx[i] == x[j] and ny[i] == y[j] and nx[j] == x[i] and ny[j] == y[i]):
                    pair = (i, j); break
            if pair: break
        found = pair is not None
        if not found:
            best = (99, None)
            for i in range(N):
                for j in range(i + 1, N):
                    c = max(abs(x[i] - x[j]), abs(y[i] - y[j]))
                    if c < best[0]: best = (c, (i, j))
            pair = best[1]
        i, j = pair; c = max(abs(x[i] - x[j]), abs(y[i] - y[j]))
        out["n"] += 1; out["found"] += found; out["vis"] += c >= 2; out["dist"].append(c)
    out["E"] = n_ep; return out
M = [("magpo_student", "MAGPO student", "#2a78d6"), ("magpo_guider", "MAGPO guider", "#86b6ee"), ("sable", "Sable", "#008300"), ("mappo", "MAPPO", "#e67e22")]
fig, axs = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")
for ax, base in zip(axs, ["tiny-4ag", "medium-8ag-q4"]):
    for i, (m, lab, col) in enumerate(M):
        for off, tk, dn, hatch in ((-0.2, base, "results/policy_trace", ""), (0.2, base + "-s2", "results/policy_trace_obs2", "//")):
            rng = sensor_range(tk); tot = dict(n=0, vis=0, found=0, E=0); per = []
            for s in (1, 2, 3):
                o = events(f"{dn}/probs_rware_{tk}_{m}_s{s}_best.npz", rng)
                for k in tot: tot[k] += o[k]
                per.append(o["vis"] / o["n"] * 100 if o["n"] else np.nan)
            frac = tot["vis"] / tot["n"] * 100 if tot["n"] else np.nan
            ax.bar(i + off, frac, 0.38, color=col, alpha=.5 if not hatch else .95, hatch=hatch, ec="k"); ax.scatter([i + off] * 3, per, c="k", s=12, zorder=3)
            ax.text(i + off, 2, f"n={tot['n']}", ha="center", fontsize=7)
            print(f"{tk:18s} {m:14s} 衝突 {tot['n']:3d}/{tot['E']}  相手を特定 {tot['found']/max(tot['n'],1)*100:3.0f}%  衝突した 2 agent が 3×3 では見えない距離(2 マス)だった {frac:5.1f}%  [{'/'.join(f'{p:.0f}' for p in per)}]")
    ax.set_xticks(range(4)); ax.set_xticklabels([l for _, l, _ in M], fontsize=9); ax.set_ylim(0, 105); ax.grid(axis="y", alpha=.25)
    ax.set_title(f"{base}: 淡色 = 観測 3×3、斜線 = 観測 5×5", loc="left", fontsize=11); ax.set_ylabel("衝突した 2 agent が距離 2 マス(3×3 では互いに見えない)だった割合 (%)", fontsize=8)
fig.suptitle("RWARE 衝突の直前、2 agent は 3×3 では見えない距離(2 マス)だったか(棒 = 3 seed 合計、点 = seed ごと、最良チェックポイント)", fontsize=11)
os.makedirs("figures/06_rware_scaling", exist_ok=True); fig.savefig(f"figures/06_rware_scaling/{a.num}_rware_collision_visibility_obs_compare.png", dpi=140)
