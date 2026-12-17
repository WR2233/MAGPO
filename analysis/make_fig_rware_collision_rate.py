"""RWARE の衝突確率を、手法ごとに棒で示す。状態つきダンプ(policy_trace)の npz から。
左: エピソードの衝突率(500 ステップより前に衝突で終わった割合)。右: 1 ステップあたりの衝突確率(衝突数 ÷ 衝突前に動いた延べステップ数、千分率)。点は seed ごと。
使い方: uv run --no-project --with numpy --with matplotlib python analysis/make_fig_rware_collision_rate.py results/policy_trace --task medium-8ag-q4 [--num 146]"""
import argparse, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]
ap = argparse.ArgumentParser(); ap.add_argument("dir"); ap.add_argument("--task", required=True); ap.add_argument("--seeds", default="1 2 3"); ap.add_argument("--num", type=int, default=146); ap.add_argument("--outdir", default="figures/05_policy_general"); a = ap.parse_args()
M = [("magpo_student", "MAGPO student", "#2a78d6"), ("magpo_guider", "MAGPO guider", "#86b6ee"), ("sable", "Sable", "#008300"), ("mappo", "MAPPO", "#e67e22")]
fig, axs = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
for i, (m, lab, col) in enumerate(M):
    ep, hz, C, S, E = [], [], 0, 0, 0
    for s in a.seeds.split():
        done = np.load(os.path.join(a.dir, f"probs_rware_{a.task}_{m}_s{s}_best.npz"), allow_pickle=True)["tr_done"]; T, N = done.shape
        first = np.where(done.any(0), done.argmax(0), T); c = int((first < T - 1).sum()); st = int(np.minimum(first + 1, T).sum())
        ep.append(c / N * 100); hz.append(c / st * 1000); C += c; S += st; E += N
    for ax, v, tot in ((axs[0], ep, C / E * 100), (axs[1], hz, C / S * 1000)):
        ax.bar(i, tot, color=col, width=.65); ax.text(i, tot * 0.04, f"{tot:.1f}" if ax is axs[0] else f"{tot:.2f}", ha="center", va="bottom", fontsize=10, color="white", fontweight="bold")
        ax.scatter([i] * len(v), v, color="k", s=14, zorder=3)
for ax, t, yl in ((axs[0], "エピソードの衝突率(%)", "500 ステップより前に衝突で終わった割合"), (axs[1], "1 ステップあたりの衝突確率(‰)", "衝突数 ÷ 衝突前に動いた延べステップ数")):
    ax.set_xticks(range(len(M))); ax.set_xticklabels([l for _, l, _ in M], fontsize=9); ax.set_title(t, loc="left", fontsize=10, fontweight="bold"); ax.set_ylabel(yl, fontsize=8); ax.grid(axis="y", alpha=.25); ax.set_ylim(0, ax.get_ylim()[1] * 1.08)
fig.suptitle(f"RWARE {a.task}: 衝突確率(棒 = seed {a.seeds} の合計、点 = seed ごと、最良チェックポイント)", fontsize=11)
os.makedirs(a.outdir, exist_ok=True); out = os.path.join(a.outdir, f"{a.num}_rware_{a.task.replace('-', '_')}_collision_rate.png"); fig.savefig(out, dpi=130); print(out)
