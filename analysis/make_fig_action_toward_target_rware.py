"""RWARE の行動確率を「目標に近づく動きか」で分類して、荷の有無 × 目標までの距離ごとに 4 手法を並べる。
横軸: 荷なし = 最寄りの要求棚までの距離、荷あり = 最寄りの荷降ろし場までの距離(マンハッタン距離。棚や通路の迂回は考えない)。
縦軸(確率を足し合わせた 7 分類):
  接近する前進 / 離れる前進(位置が変わらない前進も含む) / 向きを合わせる回転(目標に近づく向きになる) / 向きを外す回転 /
  向きが変わらない回転(どちらも近づく向き、またはどちらも違う) / 荷の積み降ろし / noop
「近づく向き」= 目標の方向(行・列が違えば 2 方向)。向き 0=上(行-1)、1=右(列+1)、2=下(行+1)、3=左(列-1)。左回転は向き-1、右回転は向き+1。
使い方: uv run --no-project --with numpy --with matplotlib python analysis/make_fig_action_toward_target_rware.py results/policy_trace --task tiny-2ag [--num 100]"""
import argparse, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]
ap = argparse.ArgumentParser(); ap.add_argument("dir"); ap.add_argument("--task", required=True); ap.add_argument("--seed", default="1"); ap.add_argument("--ckpt", default="best")
ap.add_argument("--num", type=int, default=100); ap.add_argument("--outdir", default="figures/05_policy_general"); a = ap.parse_args()
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rware_trace_common import BINS, BL, CATS, CM, METHODS, categories, geometry, sensor_range
fig, axs = plt.subplots(2, 4, figsize=(18, 7.8), layout="constrained", squeeze=False)
for c, (m, lab) in enumerate(METHODS):
    d = np.load(os.path.join(a.dir, f"probs_rware_{a.task}_{m}_s{a.seed}_{a.ckpt}.npz")); C, dist, carry = categories(d, a.task)
    done = d["tr_done"]; T, E = done.shape; first = np.where(done.any(0), done.argmax(0), T); early = int((first < T - 1).sum())
    valid = (np.arange(T)[:, None] <= first[None, :])[:, :, None]
    for r, cv in enumerate((0, 1)):
        ax = axs[r, c]; G = np.full((7, len(BINS)), np.nan); cnt = np.zeros(len(BINS), int)
        for b, (lo, hi) in enumerate(BINS):
            sel = (carry == cv) & (dist >= lo) & (dist <= hi) & valid; cnt[b] = sel.sum()
            if sel.sum() >= 30: G[:, b] = C[sel].mean(0)
        ax.imshow(np.ma.masked_invalid(G), origin="lower", aspect="auto", cmap=CM, vmin=0, vmax=1, interpolation="nearest")
        for b in range(len(BINS)):
            for k in range(7):
                if not np.isnan(G[k, b]) and G[k, b] >= 0.1: ax.text(b, k, f"{G[k, b]:.2f}", ha="center", va="center", fontsize=7, color="white" if G[k, b] > .5 else "#222")
        if cv == 0:   # 単体 agent が 3×3 の観測で見える範囲(距離 1 は必ず、距離 2 は斜めのときだけ)
            rg = sensor_range(a.task); ax.axvspan(-0.5, 0.5 + rg, color="#f5a623", alpha=.18, lw=0); ax.axvspan(0.5 + rg, 1.5 + rg, color="#f5a623", alpha=.08, lw=0)
        ax.set_xticks(range(len(BINS))); ax.set_xticklabels([f"{l}\n(n={n})" for l, n in zip(BL, cnt)], fontsize=7); ax.set_yticks(range(7)); ax.set_yticklabels(CATS if c == 0 else [], fontsize=8)
        if r == 0: ax.set_title(f"{lab}(途中終了 {early}/{E})", loc="left", fontsize=10, fontweight="bold")
        if c == 0: ax.set_ylabel("荷を持っていない" if cv == 0 else "荷を持っている")
        ax.set_xlabel(f"要求棚までの距離(橙の帯 = 単体 agent の {2*rg+1}×{2*rg+1} に見える範囲)" if cv == 0 else "荷降ろし場までの距離(荷降ろし場は観測に入らない・位置は固定)", fontsize=8)
fig.suptitle(f"RWARE {a.task}: 目標に近づく動きか(seed {a.seed}、{a.ckpt}、終了までの全環境・全時刻・全 agent。荷なし = 要求棚、荷あり = 荷降ろし場が目標)", fontsize=11)
os.makedirs(a.outdir, exist_ok=True); out = os.path.join(a.outdir, f"{a.num}_rware_{a.task.replace('-', '_')}_toward_target.png"); fig.savefig(out, dpi=130); print(out)
