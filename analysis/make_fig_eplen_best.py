"""最良点(評価の return が最大の評価ステップ)での、評価の平均エピソード長・return の比較: MAGPO(student)/ Sable / MAPPO。
動き分析のダンプ対象の 6 タスク: tiny-4ag・small-4ag・small-4ag-q2・small-4ag-q4・large-4ag-q16(1 倍)と medium-8ag-q4(2 倍。参考に 1 倍も)。全部 3×3。
seed 1〜3。同じ(手法, タスク, seed)に run が複数あるときは job id が大きい方。棒 = seed 平均、点 = seed。
EP 長は衝突すると短くなる(time_limit = 500)。平均 EP 長から衝突率は出せない(衝突率は図 179・180・190)。
使い方: uv run --no-project --with numpy --with matplotlib python analysis/make_fig_eplen_best.py"""
import json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]
D = json.load(open("results/rware_logs_new.json"))
SYS = [("magpoold", "MAGPO(student)", "#d2742c"), ("sable", "Sable", "#000000"), ("mappo", "MAPPO", "#999999")]
# (表示名, タスク, 評価点の数: 122 = 1 倍、244 = 2 倍)
GROUPS = [("tiny-4ag", "tiny-4ag", 122), ("small-4ag", "small-4ag", 122), ("small-4ag-q2", "small-4ag-q2", 122), ("small-4ag-q4", "small-4ag-q4", 122),
          ("large-4ag-q16", "large-4ag-q16", 122), ("medium-8ag-q4\n(1 倍)", "medium-8ag-q4", 122), ("medium-8ag-q4\n(2 倍)", "medium-8ag-q4", 244)]
def runs(a, t, n):
    out = {}
    for k, d in D.items():
        aa, tt, s, j = k.split("|")
        if aa == a and tt == t and int(s) <= 3 and len(d["EVAL"]["ret"]) == n and len(d["EVAL"]["len"]) == n:
            if int(s) not in out or int(j) > out[int(s)][0]: out[int(s)] = (int(j), d)
    return [v[1] for _, v in sorted(out.items())]
def at_best(d):
    r = np.array(d["EVAL"]["ret"]); b = int(np.nanargmax(r)); return d["EVAL"]["len"][b], r[b]
fig, axs = plt.subplots(2, 1, figsize=(14, 8.5), sharex=True)
w = 0.26; x = np.arange(len(GROUPS)); tab = {}
for r, (idx, ttl, yl) in enumerate([(0, "最良点での評価の平均エピソード長", "平均 EP 長(500 = 時間切れまで生存)"), (1, "最良点での評価の return", "return")]):
    ax = axs[r]
    for m, (a, nm, c) in enumerate(SYS):
        for i, (gn, t, n) in enumerate(GROUPS):
            v = [at_best(d)[idx] for d in runs(a, t, n)]; tab[(gn, nm, idx)] = np.mean(v)
            ax.bar(x[i] + (m - 1) * w, np.mean(v), w * 0.92, color=c, alpha=0.75, label=nm if i == 0 else None)
            ax.scatter([x[i] + (m - 1) * w] * len(v), v, color="k", s=8, zorder=3)
    ax.set_title(ttl); ax.set_ylabel(yl); ax.grid(alpha=0.3, axis="y")
    if r == 0: ax.axhline(500, color="r", ls=":", lw=1); ax.legend(ncol=3, loc="lower right")
axs[1].set_xticks(x); axs[1].set_xticklabels([g[0] for g in GROUPS], fontsize=9)
plt.tight_layout(); plt.savefig("figures/06_rware_scaling/187_eplen_best_eval.png", dpi=120)
print(f"{'':22s}" + "".join(f"{nm:>24s}" for _, nm, _ in SYS))
for gn, _, _ in GROUPS: print(f"{gn.replace(chr(10),' '):22s}" + "".join(f"   EP長 {tab[(gn,nm,0)]:5.0f} / ret {tab[(gn,nm,1)]:5.1f}" for _, nm, _ in SYS))
