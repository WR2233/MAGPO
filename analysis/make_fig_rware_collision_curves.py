"""図 151 の上段と同じ形式(評価 return / 評価の衝突率 / 学習中の衝突率)を、衝突のログがある条件すべてについて並べる。
行: medium 3×3(2 倍学習)、medium 5×5、medium 7×7、tiny 5×5、tiny 7×7。列: 評価 return、評価の衝突率、学習中の衝突率(MAGPO は guider のデータ)。
seed 1-3 の平均、帯 = 最小〜最大。横軸 = 学習の長さ(1 = 20M ステップ)。
使い方: uv run --no-project --with numpy --with matplotlib python analysis/make_fig_rware_collision_curves.py [--num 179]"""
import argparse, json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]
ap = argparse.ArgumentParser(); ap.add_argument("--num", type=int, default=179); ap.add_argument("--outdir", default="figures/06_rware_scaling"); a = ap.parse_args()
D = json.load(open("results/rware_logs_new.json"))
ROWS = [("medium-8ag-q4", "medium-8ag-q4  観測 3×3(2 倍学習)", 244), ("medium-8ag-q4-s2", "medium-8ag-q4  観測 5×5", 122), ("medium-8ag-q4-s3", "medium-8ag-q4  観測 7×7", 122),
        ("tiny-4ag-s2", "tiny-4ag  観測 5×5", 122), ("tiny-4ag-s3", "tiny-4ag  観測 7×7", 122)]
M = [("magpoold", "MAGPO", "#d2742c"), ("sable", "Sable", "#4f86b8"), ("mappo", "MAPPO", "#7a7a7a")]
COLS = [("EVAL", "ret", "評価 return"), ("EVAL", "col", "評価の衝突率"), ("ACT", "col", "学習中の衝突率(MAGPO は guider のデータ)")]
sm = lambda v, w=8: np.convolve(v, np.ones(w) / w, mode="valid")
def runs(task, system, n, grp, key):
    return np.array([d[grp][key] for k, d in D.items() if k.split("|")[:2] == [system, task] and int(k.split("|")[2]) <= 3 and len(d["EVAL"]["ret"]) == n and len(d[grp][key]) == n])
fig, axs = plt.subplots(len(ROWS), 3, figsize=(17, 3.6 * len(ROWS)), squeeze=False)
for r, (task, ttl, n) in enumerate(ROWS):
    x = np.arange(1, n + 1) * (2.0 if n == 244 else 1.0) / n
    for c, (grp, key, lab) in enumerate(COLS):
        ax = axs[r, c]
        for sy, ml, col in M:
            y = runs(task, sy, n, grp, key)
            if not len(y): continue
            mu = y.mean(0); ax.plot(x[7:], sm(mu), c=col, lw=1.8, label=ml); ax.fill_between(x[7:], sm(y.min(0)), sm(y.max(0)), color=col, alpha=.13)
        if key == "col": ax.set_ylim(0, 1.0)
        ax.grid(alpha=.3)
        if r == 0: ax.set_title(lab, fontsize=11, fontweight="bold")
        if c == 0: ax.set_ylabel(ttl, fontsize=9.5)
        if r == 0 and c == 0: ax.legend(fontsize=9, loc="upper left")
        if r == len(ROWS) - 1: ax.set_xlabel("training length (x1 = 20M steps)")
fig.suptitle("評価 return と衝突率の学習曲線(seed 1-3 の平均、帯 = 最小〜最大)。衝突率は return と並べて読む(何もしない方策でも衝突率は下がる)", fontsize=12, fontweight="bold")
plt.tight_layout(rect=(0, 0, 1, 0.97)); out = os.path.join(a.outdir, f"{a.num}_rware_collision_curves.png"); fig.savefig(out, dpi=120); print(out)
