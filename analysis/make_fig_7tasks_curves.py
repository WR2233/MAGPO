"""動き分析のダンプ対象 6 タスクと、以前ダンプを取った tiny-2ag の計 7 タスク(3×3。large-4ag は外した)の学習曲線: 評価 return(図 192)と、平均エピソード長+衝突率(図 193)。
7 タスク: medium-8ag-q4(2 倍)・tiny-4ag・small-4ag-q4・large-4ag-q16・small-4ag-q2・small-4ag・tiny-2ag。
線 = seed 平均(移動平均 5)、帯 = seed の最小〜最大。seed 1〜3(同じ組に複数 run があれば job id が大きい方)。
衝突率の記録(評価の Collided mean)があるのは tiny-4ag と medium-8ag-q4 だけ(results/rware_logs_col3.json の取り直し run)。他の 5 タスクは平均 EP 長だけ。
使い方: uv run --no-project --with numpy --with matplotlib python analysis/make_fig_8tasks_curves.py"""
import json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]
N = json.load(open("results/rware_logs_new.json")); C = json.load(open("results/rware_logs_col3.json"))
TASKS = ["medium-8ag-q4", "tiny-4ag", "small-4ag-q4", "large-4ag-q16", "small-4ag-q2", "small-4ag", "tiny-2ag"]
SYS = [("magpoold", "MAGPO(student)", "#d2742c"), ("sable", "Sable", "#000000"), ("mappo", "MAPPO", "#999999")]
NPTS = lambda t: 244 if t == "medium-8ag-q4" else 122   # medium-8ag-q4 は 2 倍(ダンプも 2 倍の最良点)
def runs(D, a, t):
    out = {}
    for k, d in D.items():
        aa, tt, s, j = k.split("|")
        if aa == a and tt == t and int(s) <= 3 and len(d["EVAL"]["ret"]) == NPTS(t):
            if int(s) not in out or int(j) > out[int(s)][0]: out[int(s)] = (int(j), d)
    return [v[1] for _, v in sorted(out.items())]
sm = lambda v, w=5: np.convolve(np.pad(v, (w - 1, 0), mode="edge"), np.ones(w) / w, mode="valid")
xs = lambda t: np.linspace(0, NPTS(t) / 122, NPTS(t))
def src(t): return C if t == "tiny-4ag" else N   # tiny-4ag は取り直した run(衝突ログ付き)。medium-8ag-q4 の 2 倍の run には衝突ログがある   # 衝突ログがある 2 タスクは取り直した run
# 図 192: return
fig, axs = plt.subplots(2, 4, figsize=(18, 8.5)); axs = axs.ravel()
for i, t in enumerate(TASKS):
    ax = axs[i]
    for a, nm, c in SYS:
        m = np.array([sm(np.array(d["EVAL"]["ret"])) for d in runs(N, a, t)])
        ax.plot(xs(t), m.mean(0), color=c, lw=2, label=nm); ax.fill_between(xs(t), m.min(0), m.max(0), color=c, alpha=0.15, lw=0)
    ax.set_title(f"{t} 3×3" + ("(2 倍学習)" if NPTS(t) == 244 else "")); ax.grid(alpha=0.3)
    if NPTS(t) == 244: ax.axvline(1, color="k", ls=":", lw=0.8)
    if i >= 4: ax.set_xlabel("学習の進み(1 = 1 倍。medium-8ag-q4 は 2 まで)")
    if i % 4 == 0: ax.set_ylabel("評価 return")
axs[-1].axis("off"); axs[0].legend(); plt.tight_layout(); plt.savefig("figures/08_magpo_vs_mappo/192_7tasks_return_curves.png", dpi=110)
# 図 193: 平均 EP 長(実線)と衝突率(点線・右軸。記録がある 2 タスクのみ)
fig, axs = plt.subplots(2, 4, figsize=(18, 8.5)); axs = axs.ravel()
for i, t in enumerate(TASKS):
    ax = axs[i]; has = t in ("tiny-4ag", "medium-8ag-q4"); ax2 = ax.twinx() if has else None
    for a, nm, c in SYS:
        rs = runs(src(t), a, t)
        m = np.array([sm(np.array(d["EVAL"]["len"])) for d in rs])
        ax.plot(xs(t), m.mean(0), color=c, lw=2, label=nm); ax.fill_between(xs(t), m.min(0), m.max(0), color=c, alpha=0.12, lw=0)
        if has:
            q = np.array([sm(np.array(d["EVAL"]["col"])) for d in rs]); ax2.plot(xs(t), q.mean(0), color=c, lw=1.6, ls=":")
    ax.axhline(500, color="r", ls=":", lw=0.8); ax.set_ylim(0, 520)
    if NPTS(t) == 244: ax.axvline(1, color="k", ls=":", lw=0.8); ax.grid(alpha=0.3)
    ax.set_title(f"{t} 3×3" + ("(2 倍) " if NPTS(t) == 244 else "") + ("(実線: 平均 EP 長、点線: 衝突率)" if has else "(平均 EP 長のみ。衝突率の記録なし)"), fontsize=9)
    if has: ax2.set_ylim(0, 1.05); ax2.set_ylabel("衝突率")
    if i >= 4: ax.set_xlabel("学習の進み(1 = 1 倍。medium-8ag-q4 は 2 まで)")
    if i % 4 == 0: ax.set_ylabel("平均 EP 長")
axs[-1].axis("off"); axs[0].legend(loc="lower left"); plt.tight_layout(); plt.savefig("figures/08_magpo_vs_mappo/193_7tasks_eplen_collision_curves.png", dpi=110)
print("saved")
