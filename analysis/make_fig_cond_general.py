"""dump_conditional_general.py の npz から、「先行 agent の行動を差し替えたとき、後続 agent の行動分布が動くか」を行列にする。
影響の大きさ influence[i→j] = 状態と、差し替えた行動 x(行動マスクで選べるものだけ)について、
  TV( p(a_j | a_i = x), 差し替え値で平均した分布 ) の平均。0 = 反応しない(独立)、大きいほど先行の行動に反応する。
比較用に、後続 agent の「実際の分布の広がり」(最大確率)も示す。
使い方: uv run --no-project --with numpy --with matplotlib python analysis/make_fig_cond_general.py results_policy --env rware --task large-4ag [--seed 1] [--num 90]"""
import argparse, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]
ap = argparse.ArgumentParser(); ap.add_argument("dir"); ap.add_argument("--env", default="rware"); ap.add_argument("--task", required=True)
ap.add_argument("--seed", default="1"); ap.add_argument("--ckpt", default="best"); ap.add_argument("--num", type=int, default=90); ap.add_argument("--outdir", default="figures/05_policy_general")
a = ap.parse_args()
INK, INK2 = "#1a1a1a", "#6b6b6b"
CM = LinearSegmentedColormap.from_list("b", ["#ffffff", "#9dc8f7", "#338ced", "#0e3d7e"])
rows = []
for m, lab in (("sable", "Sable"), ("magpo_guider", "MAGPO guider")):
    f = os.path.join(a.dir, f"cond_{a.env}_{a.task}_{m}_s{a.seed}_{a.ckpt}.npz")
    if os.path.exists(f): rows.append((lab, np.load(f)))
if not rows: raise SystemExit("npz が無い")

def influence(d):
    p, legal = d["p"], d["legal"]; S, N, A = p.shape[0], p.shape[1], p.shape[2]; M = np.full((N, N), np.nan); frac = np.full((N, N), np.nan)
    for i in range(N - 1):
        w = legal[:, i, :].astype(float)                       # (S, A) 差し替えできる行動
        ok = w.sum(1) >= 2                                      # 選べる行動が 2 つ未満の状態は比較できない
        for j in range(i + 1, N):
            pj = p[:, i, :, j, :]                              # (S, x, A)
            mean = (pj * w[:, :, None]).sum(1) / np.maximum(w.sum(1), 1)[:, None]
            tv = 0.5 * np.abs(pj - mean[:, None, :]).sum(-1)    # (S, x)
            v = (tv * w).sum(1) / np.maximum(w.sum(1), 1)
            M[i, j] = v[ok].mean(); frac[i, j] = (v[ok] > 0.05).mean()
    return M, frac
fig, axs = plt.subplots(2, len(rows), figsize=(5.2 * len(rows), 8.6), squeeze=False, layout="constrained")
for c, (lab, d) in enumerate(rows):
    M, F = influence(d); N = M.shape[0]
    for r, (G, title, fmt, vmax) in enumerate([(M, "反応の大きさ(TV 距離の平均)", "{:.3f}", None), (F, "反応した状態の割合(TV > 0.05)", "{:.0%}", 1.0)]):
        ax = axs[r, c]; im = ax.imshow(np.ma.masked_invalid(G), cmap=CM, vmin=0, vmax=vmax or max(np.nanmax(M), 1e-6))
        for i in range(N):
            for j in range(N):
                if not np.isnan(G[i, j]): ax.text(j, i, fmt.format(G[i, j]), ha="center", va="center", fontsize=9, color="white" if G[i, j] / (vmax or np.nanmax(M)) > 0.55 else INK)
        ax.set_xticks(range(N)); ax.set_yticks(range(N)); ax.set_xlabel("反応する側(後の agent j)", fontsize=9, color=INK2); ax.set_ylabel("行動を差し替えた側(先の agent i)", fontsize=9, color=INK2)
        ax.tick_params(colors=INK2); ax.set_title(f"{lab}: {title}", loc="left", fontsize=9.5, fontweight="bold", color=INK); fig.colorbar(im, ax=ax, shrink=0.7)
    print(lab, "influence(i→j):\n", np.round(M, 3), "\n最も近い隣(j=i+1)の平均:", round(float(np.nanmean([M[i, i + 1] for i in range(N - 1)])), 3), " 遠い組の平均:", round(float(np.nanmean([M[i, j] for i in range(N) for j in range(i + 2, N)])) if N > 2 else float("nan"), 3))
fig.suptitle(f"{a.env} {a.task}(seed {a.seed}): 先行 agent の行動を変えたとき、後続 agent の行動分布は動くか", fontsize=10.5, color=INK)
os.makedirs(a.outdir, exist_ok=True); f = os.path.join(a.outdir, f"{a.num}_{a.env}_{a.task.replace('-', '_')}_conditional_influence.png"); fig.savefig(f, dpi=140); print(f)
