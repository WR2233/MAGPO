"""図 151 の上段と同じ形式(評価 return / 評価の衝突率 / 学習中の衝突率)を、衝突のログがある条件すべてについて並べる。
列: medium 3×3(2 倍学習)・5×5・7×7、tiny 3×3(1 倍)・5×5・7×7(同じ実験設定を縦に並べ、時間軸をそろえる)。行: return、衝突率(評価と guider)、学習中の衝突率。
seed 1-3 の平均、帯 = 最小〜最大。横軸 = 学習の長さ(1 = 20M ステップ)。
使い方: uv run --no-project --with numpy --with matplotlib python analysis/make_fig_rware_collision_curves.py [--num 179]"""
import argparse, json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]
ap = argparse.ArgumentParser(); ap.add_argument("--num", type=int, default=179); ap.add_argument("--outdir", default="figures/06_rware_scaling"); a = ap.parse_args()
DS = {"new": json.load(open("results/rware_logs_new.json")), "col3": json.load(open("results/rware_logs_col3.json"))}  # col3 = 3×3 を衝突ログ付きで 1 倍に取り直した run
ROWS = [("medium-8ag-q4", "medium-8ag-q4  観測 3×3(2 倍学習)", 244, "new"), ("medium-8ag-q4-s2", "medium-8ag-q4  観測 5×5", 122, "new"), ("medium-8ag-q4-s3", "medium-8ag-q4  観測 7×7", 122, "new"),
        ("tiny-4ag", "tiny-4ag  観測 3×3(1 倍)", 122, "col3"), ("tiny-4ag-s2", "tiny-4ag  観測 5×5", 122, "new"), ("tiny-4ag-s3", "tiny-4ag  観測 7×7", 122, "new")]
M = [("magpoold", "MAGPO", "#d2742c"), ("sable", "Sable", "#4f86b8"), ("mappo", "MAPPO", "#7a7a7a")]
COLS = [("EVAL", "ret", "評価 return\n(実線=評価、破線=guider の学習中データ)"), ("ACT", "ret", "学習中の return\n(全手法の学習中データ)"), ("EVAL", "col", "衝突率\n(実線=評価、破線=guider の学習中データ)"), ("ACT", "col", "学習中の衝突率\n(全手法の学習中データ)")]
sm = lambda v, w=8: np.convolve(v, np.ones(w) / w, mode="valid")
def runs(task, system, n, grp, key, src="new"):
    return np.array([d[grp][key] for k, d in DS[src].items() if k.split("|")[:2] == [system, task] and int(k.split("|")[2]) <= 3 and len(d["EVAL"]["ret"]) == n and len(d[grp][key]) == n])
fig, axs = plt.subplots(len(COLS), len(ROWS), figsize=(3.6 * (len(ROWS) + 2), 3.5 * len(COLS)), squeeze=False, sharex="col", gridspec_kw={"width_ratios": [2.0 if r[2] == 244 else 1.0 for r in ROWS]})
for r, (task, ttl, n, src) in enumerate(ROWS):
    x = np.arange(1, n + 1) * (2.0 if n == 244 else 1.0) / n
    n1 = n   # 2 倍学習の 3×3 も全体を出す。パネルの幅を学習の長さに比例させ、横軸の縮尺を全列でそろえる
    for c, (grp, key, lab) in enumerate(COLS):
        ax = axs[c, r]
        for sy, ml, col in M:
            y = runs(task, sy, n, grp, key, src)[:, :n1] if len(runs(task, sy, n, grp, key, src)) else runs(task, sy, n, grp, key, src)
            if not len(y): continue
            lab_ = {"magpoold": "MAGPO student(評価)" if grp == "EVAL" else "MAGPO guider(学習中データ。評価ではない)"}.get(sy, ml)
            mu = y.mean(0); ax.plot(x[7:], sm(mu), c=col, lw=1.8, label=lab_); ax.fill_between(x[7:], sm(y.min(0)), sm(y.max(0)), color=col, alpha=.13)
            if sy == "magpoold" and grp == "EVAL":   # 評価の行には、guider(学習中のロールアウト)も破線で重ねる
                yg = runs(task, sy, n, "ACT", key, src)[:, :n1]
                if len(yg): ax.plot(x[7:], sm(yg.mean(0)), c="#7a3b0c", lw=1.6, ls="--", label="MAGPO guider(学習中データ。評価ではない)"); ax.fill_between(x[7:], sm(yg.min(0)), sm(yg.max(0)), color="#7a3b0c", alpha=.07)
        ax.set_xlim(0, 2.0 if n == 244 else 1.0)
        if n == 244: ax.axvline(1.0, color="k", ls=":", lw=1.1)   # 1 倍(20M ステップ)の位置
        if key == "col": ax.set_ylim(0, 1.0)
        ax.grid(alpha=.3)
        if c == 0: ax.set_title(ttl, fontsize=10.5, fontweight="bold")
        if r == 0: ax.set_ylabel(lab, fontsize=9)
        if r == 0: ax.legend(fontsize=7.5, loc="upper left" if c in (0, 1) else "upper right")
        if c == len(COLS) - 1: ax.set_xlabel("training length (x1 = 20M steps)")
fig.suptitle("評価 return と衝突率の学習曲線(seed 1-3 の平均、帯 = 最小〜最大)。衝突率は return と並べて読む(何もしない方策でも衝突率は下がる)\n※ MAGPO guider の破線は、学習中に学習用の環境で集めたデータの値(評価用エピソードで測った値ではない)", fontsize=11.5, fontweight="bold")
plt.tight_layout(rect=(0, 0, 1, 0.945)); out = os.path.join(a.outdir, f"{a.num}_rware_collision_curves.png"); fig.savefig(out, dpi=120); print(out)
