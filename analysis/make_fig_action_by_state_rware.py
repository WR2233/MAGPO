"""RWARE の行動確率を「荷を持っているか × 目標までの距離」で分けて、4 手法を並べる(CoordSum の by_target 図の RWARE 版)。
データ: dump_action_probs.py --trace の npz(probs と tr_*)。全環境・全時刻・全 agent を集める。
目標 = 荷を持っていれば最寄りの荷降ろし場、持っていなければ最寄りの要求された棚。距離はマンハッタン距離。
横軸 = 距離の区間、縦軸 = 行動(5 種)、色 = その区間の平均行動確率。下に各区間の標本数。
荷降ろし場の位置: 最下行の中央 2 マス(列 W/2-1, W/2)。位置は x=行、y=列。
使い方: uv run --no-project --with numpy --with matplotlib python analysis/make_fig_action_by_state_rware.py results_policy_trace --task tiny-2ag [--num 98]"""
import argparse, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]
ap = argparse.ArgumentParser(); ap.add_argument("dir"); ap.add_argument("--task", required=True); ap.add_argument("--seed", default="1"); ap.add_argument("--ckpt", default="best")
ap.add_argument("--num", type=int, default=98); ap.add_argument("--outdir", default="figures/05_policy_general"); a = ap.parse_args()
ROWS = {"tiny": 1, "small": 2, "medium": 2, "large": 3}; COLS = {"tiny": 3, "small": 3, "medium": 5, "large": 5}
size = a.task.split("-")[0]; H = 9 * ROWS[size] + 2; W = 3 * COLS[size] + 1; GOALS = np.array([[H - 1, W // 2 - 1], [H - 1, W // 2]])   # (行, 列)
BINS = [(0, 0), (1, 1), (2, 2), (3, 4), (5, 8), (9, 16), (17, 99)]; BL = ["0", "1", "2", "3-4", "5-8", "9-16", "17+"]
ACT = ["noop", "前進", "左回転", "右回転", "荷の積み降ろし"]
CM = LinearSegmentedColormap.from_list("b", ["#ffffff", "#9dc8f7", "#338ced", "#0e3d7e"])
METHODS = [("magpo_student", "MAGPO student"), ("magpo_guider", "MAGPO guider"), ("sable", "Sable"), ("mappo", "MAPPO")]
fig, axs = plt.subplots(2, 4, figsize=(18, 7.6), layout="constrained", squeeze=False)
for c, (m, lab) in enumerate(METHODS):
    d = np.load(os.path.join(a.dir, f"probs_rware_{a.task}_{m}_s{a.seed}_{a.ckpt}.npz"))
    P = d["probs"]; ax_, ay_, carry = d["tr_agent_x"].astype(int), d["tr_agent_y"].astype(int), d["tr_agent_carry"].astype(int)     # (T, E, N)
    sx, sy, sr = d["tr_shelf_x"].astype(int), d["tr_shelf_y"].astype(int), d["tr_shelf_req"].astype(bool)                            # (T, E, S)
    done = d["tr_done"]; T, E, N = ax_.shape
    first = np.where(done.any(0), done.argmax(0), T); early = int((first < T - 1).sum())
    valid = (np.arange(T)[:, None] <= first[None, :])[:, :, None]   # 終了したステップまで(終了後の状態は使わない)
    dg = np.abs(ax_[..., None] - GOALS[:, 0]) + np.abs(ay_[..., None] - GOALS[:, 1]); dg = dg.min(-1)                                # (T,E,N)
    dsh = np.abs(ax_[..., None] - sx[:, :, None, :]) + np.abs(ay_[..., None] - sy[:, :, None, :])                              # (T,E,N,S)
    dsh = np.where(sr[:, :, None, :], dsh, 999).min(-1)
    dist = np.where(carry == 1, dg, dsh)
    for r, cv in enumerate((0, 1)):
        ax = axs[r, c]; G = np.full((5, len(BINS)), np.nan); cnt = np.zeros(len(BINS), int)
        for b, (lo, hi) in enumerate(BINS):
            sel = (carry == cv) & (dist >= lo) & (dist <= hi) & valid; cnt[b] = sel.sum()
            if sel.sum() >= 30: G[:, b] = P[sel].mean(0)
        ax.imshow(np.ma.masked_invalid(G), origin="lower", aspect="auto", cmap=CM, vmin=0, vmax=1, interpolation="nearest")
        for b in range(len(BINS)):
            for k in range(5):
                if not np.isnan(G[k, b]) and G[k, b] >= 0.12: ax.text(b, k, f"{G[k, b]:.2f}", ha="center", va="center", fontsize=7, color="white" if G[k, b] > .5 else "#222")
        ax.set_xticks(range(len(BINS))); ax.set_xticklabels([f"{l}\n(n={n})" for l, n in zip(BL, cnt)], fontsize=7); ax.set_yticks(range(5)); ax.set_yticklabels(ACT if c == 0 else [], fontsize=8)
        if r == 0: ax.set_title(f"{lab}(return {d['reward'].sum(0).mean():.1f}、途中終了 {early}/{E})", loc="left", fontsize=10, fontweight="bold")
        if c == 0: ax.set_ylabel("荷を持っていない\n(目標 = 最寄りの要求棚)" if cv == 0 else "荷を持っている\n(目標 = 最寄りの荷降ろし場)")
        ax.set_xlabel("目標までのマンハッタン距離")
fig.suptitle(f"RWARE {a.task}: 荷の有無と目標までの距離で分けた行動確率(seed {a.seed}、{a.ckpt}、終了までの全環境・全時刻・全 agent)", fontsize=12)
os.makedirs(a.outdir, exist_ok=True); out = os.path.join(a.outdir, f"{a.num}_rware_{a.task.replace('-', '_')}_action_by_state.png"); fig.savefig(out, dpi=130); print(out)
