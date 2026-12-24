"""衝突した episode の平均の長さ(逆算)と衝突率。 平均 EP 長 = (1 − 衝突率)×500 + 衝突率×(衝突した episode の平均長) より、
衝突した episode の平均長 = (平均 EP 長 − (1 − 衝突率)×500) / 衝突率。最後の 10 評価の平均値から run ごとに逆算し、seed 平均(点 = seed)。
衝突率が 2% 未満の run は逆算が不安定なので除く。データ: 3×3 は results/rware_logs_col3.json(衝突ログ付きで取り直した run)、5×5・7×7 は results/rware_logs_new.json。
使い方: uv run --no-project --with numpy --with matplotlib python analysis/make_fig_collided_len.py"""
import json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]
C = json.load(open("results/rware_logs_col3.json")); N = json.load(open("results/rware_logs_new.json"))
SYS = [("magpoold", "MAGPO(student)", "#d2742c"), ("sable", "Sable", "#000000"), ("mappo", "MAPPO", "#999999")]
GROUPS = [("tiny 3×3", C, "tiny-4ag"), ("tiny 5×5", N, "tiny-4ag-s2"), ("tiny 7×7", N, "tiny-4ag-s3"), ("medium 3×3", C, "medium-8ag-q4"), ("medium 5×5", N, "medium-8ag-q4-s2"), ("medium 7×7", N, "medium-8ag-q4-s3")]
def runs(D, a, t):
    out = {}
    for k, d in D.items():
        aa, tt, s, j = k.split("|")
        if aa == a and tt == t and int(s) <= 3 and len(d["EVAL"]["ret"]) == 122 and len(d["EVAL"]["col"]) == 122:
            if int(s) not in out or int(j) > out[int(s)][0]: out[int(s)] = (int(j), d)
    return [v[1] for _, v in sorted(out.items())]
def stats(rs):
    c = np.array([np.mean(d["EVAL"]["col"][-10:]) for d in rs]); L = np.array([np.mean(d["EVAL"]["len"][-10:]) for d in rs])
    lc = np.where(c >= 0.02, (L - (1 - c) * 500) / np.where(c > 0, c, 1), np.nan)
    return c, L, lc
fig, axs = plt.subplots(3, 1, figsize=(13, 11), sharex=True)
w = 0.26; x = np.arange(len(GROUPS)); tab = []
for r, (idx, ttl, yl) in enumerate([(2, "衝突した episode の平均の長さ(逆算)", "ステップ"), (0, "衝突率(episode のうち、時間制限より前に終わった割合)", "衝突率"), (1, "平均 EP 長(全 episode)", "ステップ")]):
    ax = axs[r]
    for m, (a, nm, col) in enumerate(SYS):
        for i, (gn, D, t) in enumerate(GROUPS):
            v = stats(runs(D, a, t))[idx]; ok = v[~np.isnan(v)]
            if idx == 2: tab.append((gn, nm, np.mean(ok) if len(ok) else np.nan, len(ok)))
            if len(ok): ax.bar(x[i] + (m - 1) * w, ok.mean(), w * 0.92, color=col, alpha=0.75, label=nm if i == 0 else None); ax.scatter([x[i] + (m - 1) * w] * len(ok), ok, color="k", s=8, zorder=3)
            else: ax.text(x[i] + (m - 1) * w, 5, "衝突\n少", ha="center", fontsize=7)
    ax.set_title(ttl); ax.set_ylabel(yl); ax.grid(alpha=0.3, axis="y")
    if r == 0: ax.legend(ncol=3)
axs[2].set_xticks(x); axs[2].set_xticklabels([g[0] for g in GROUPS]); axs[2].axhline(500, color="r", ls=":", lw=1)
plt.tight_layout(); plt.savefig("figures/06_rware_scaling/190_collided_episode_length.png", dpi=120)
for gn, nm, v, n in tab: print(f"{gn:12s}{nm:16s} 衝突 episode の平均長 {v:6.1f} (有効 seed {n})")
