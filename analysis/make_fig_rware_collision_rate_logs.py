"""観測 3×3 / 5×5 / 7×7 の最終の衝突率(fig 180)。学習ログ(評価の `Collided mean`、MAGPO の guider は学習中の ACTOR 行)の最後の 10 点の平均、seed 1-3。
衝突率 = 時間切れ(500 ステップ)より前に終了したエピソードの割合。3×3 は衝突ログ付きで 1 倍に取り直した run(results/rware_logs_col3.json)、
5×5・7×7 は results/rware_logs_new.json。medium 3×3 は 2 倍学習の run(同 new.json の 244 点)も別の棒で足す。
棒 = seed 平均、点 = seed ごと。guider は学習中に学習用の環境で集めたデータの値(評価ではない)。
使い方: uv run --no-project --with numpy --with matplotlib python analysis/make_fig_rware_collision_rate_logs.py"""
import json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]
NEW = json.load(open("results/rware_logs_new.json")); COL3 = json.load(open("results/rware_logs_col3.json"))
# (表示名, システム, ログの種類, 色)
M = [("MAGPO student\n(評価)", "magpoold", "EVAL", "#2a78d6"), ("MAGPO guider\n(学習中データ)", "magpoold", "ACT", "#86b6ee"), ("Sable", "sable", "EVAL", "#008300"), ("MAPPO", "mappo", "EVAL", "#e67e22")]
# 各棒の組: (ラベル, データ, タスク名の接尾辞, 点の数)
CONDS = {"tiny-4ag": [("3×3(1 倍)", COL3, "", 122), ("5×5", NEW, "-s2", 122), ("7×7", NEW, "-s3", 122)],
         "medium-8ag-q4": [("3×3(1 倍)", COL3, "", 122), ("3×3(2 倍学習)", NEW, "", 244), ("5×5", NEW, "-s2", 122), ("7×7", NEW, "-s3", 122)]}
def vals(D, task, system, grp, n):
    out = {}
    for k, d in D.items():
        sy, tk, sd, _ = k.split("|")
        if sy == system and tk == task and int(sd) <= 3 and len(d["EVAL"]["ret"]) == n and len(d[grp]["col"]) == n:
            out.setdefault(int(sd), float(np.mean(d[grp]["col"][-10:])) * 100)
    return list(out.values())
fig, axs = plt.subplots(1, 2, figsize=(16, 5), layout="constrained", gridspec_kw={"width_ratios": [3, 4]})
for ax, (base, conds) in zip(axs, CONDS.items()):
    k = len(conds); w = 0.8 / k
    print("==", base)
    for ci, (cl, D, suf, n) in enumerate(conds):
        for i, (ml, sy, grp, col) in enumerate(M):
            v = vals(D, base + suf, sy, grp, n)
            if not v: continue
            x = i + (ci - (k - 1) / 2) * w
            ax.bar(x, np.mean(v), w * 0.92, color=col, alpha={"3×3(1 倍)": .45, "3×3(2 倍学習)": .8, "5×5": .75, "7×7": .98}[cl], hatch={"3×3(1 倍)": "", "3×3(2 倍学習)": "..", "5×5": "//", "7×7": "xx"}[cl], ec="k")
            ax.scatter([x] * len(v), v, c="k", s=9, zorder=3)
            print(f"  {cl:12s} {ml.replace(chr(10), ''):24s} {np.mean(v):5.1f}%  seeds {[round(a, 1) for a in v]}")
    ax.set_xticks(range(len(M))); ax.set_xticklabels([m[0] for m in M], fontsize=9); ax.set_ylim(0, 100); ax.grid(axis="y", alpha=.25)
    ax.set_title(base + ":  " + " / ".join(f"{['無地', '点', '斜線', '×印'][i] if k == 4 else ['無地', '斜線', '×印'][i]} = {c[0]}" for i, c in enumerate(conds)), loc="left", fontsize=10); ax.set_ylabel("エピソードの衝突率 (%)")
fig.suptitle("RWARE 最終の衝突率(学習ログ、最後の 10 評価の平均、棒 = seed 1-3 の平均、点 = seed ごと。guider は学習中のデータの値で評価ではない)", fontsize=11)
fig.savefig("figures/06_rware_scaling/180_rware_collision_rate_3obs.png", dpi=140); print("saved")
