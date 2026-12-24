"""clip_gpo=3 と 1.5(既定)の比較: medium 5×5(6 seed)と xlarge(3 seed)の学習曲線と、学習中の return が 1 を超える時点(立ち上がり)。
列 = student(評価)の return / guider(学習中)の return / 立ち上がりの時点。細線 = seed 平均(移動平均 5)、帯 = 最小〜最大。
データ: results/rware_logs_new.json(clip_gpo=1.5)、results/rware_logs_gpo3.json(clip_gpo=3。logs_new2 から analysis/extract_rware_logs.py で作る)。
使い方: uv run --no-project --with numpy --with matplotlib python analysis/make_fig_gpo3_takeoff.py"""
import json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]
N = json.load(open("results/rware_logs_new.json")); G = json.load(open("results/rware_logs_gpo3.json"))
def runs(D, task, jobs, algo="magpoold"):
    out = {}
    for k, d in D.items():
        a, t, s, j = k.split("|")
        if a == algo and t == task and j in jobs and len(d["EVAL"]["ret"]) == 122 and len(d["ACT"]["ret"]) == 122:
            out[int(s)] = d
    return dict(sorted(out.items()))
TASKS = [("medium-8ag-q4-s2", "medium 5×5", ["10801686", "10848111"], ["10872373", "10872374"], ["10801687", "10848114"], ["10801688"]),
         ("xlarge-4ag-q4", "xlarge 3×3", ["10739134"], ["10872375"], ["10739135"], ["10739136"])]
CL = {"1.5": "#d2742c", "3": "#1f77b4", "Sable": "#000000", "MAPPO": "#999999"}
NAME = {"1.5": "MAGPO clip_gpo=1.5", "3": "MAGPO clip_gpo=3", "Sable": "Sable", "MAPPO": "MAPPO"}
sm = lambda v, w=5: np.convolve(np.pad(v, (w - 1, 0), mode="edge"), np.ones(w) / w, mode="valid")
x = np.linspace(0, 1, 122)
fig, axs = plt.subplots(2, 3, figsize=(16, 8.5))
for r, (task, name, j15, j3, jsb, jmp) in enumerate(TASKS):
    R = {"1.5": runs(N, task, j15), "3": runs(G, task, j3), "Sable": runs(N, task, jsb, "sable"), "MAPPO": runs(N, task, jmp, "mappo")}
    for c, (w, ttl) in enumerate([("EVAL", "student(評価)の return"), ("ACT", "guider(学習中データ)の return")]):
        ax = axs[r, c]
        for cl, rs in R.items():
            m = np.array([sm(np.array(d[w]["ret"])) for d in rs.values()])
            ax.plot(x, m.mean(0), color=CL[cl], lw=2, label=f"{NAME[cl]}(n={len(m)})")
            ax.fill_between(x, m.min(0), m.max(0), color=CL[cl], alpha=0.15, lw=0)
        ax.set_title(f"{name} — {ttl}"); ax.grid(alpha=0.3); ax.set_xlabel("学習の進み(1 = 1 倍)")
        if c == 0: ax.legend()
    ax = axs[r, 2]
    labels = []
    for i, (cl, rs) in enumerate(R.items()):
        t = []
        for s, d in rs.items():
            a = np.array(d["ACT"]["ret"]); idx = np.where(a > 1)[0]
            t.append(x[idx[0]] if len(idx) else np.nan)
        fin = [np.mean(d["EVAL"]["ret"][-10:]) for d in rs.values()]
        ok = [v for v in t if not np.isnan(v)]
        labels.append(NAME[cl].replace(" clip", "\nclip") + (f"\n平均 {np.mean(ok):.2f}\n({min(ok):.2f}〜{max(ok):.2f})" if ok else "\n—") + f"\n最終 {np.mean(fin):.1f}")
        for k, (tt, f) in enumerate(zip(t, fin)):
            xx = i + (k - len(t) / 2) * 0.05
            ax.scatter(xx, 1.05 if np.isnan(tt) else tt, color=CL[cl], s=30, alpha=0.6, marker="x" if np.isnan(tt) else "o")
        if ok:
            ax.plot([i + 0.3, i + 0.3], [min(ok), max(ok)], color=CL[cl], lw=2)
            ax.scatter(i + 0.3, np.mean(ok), color=CL[cl], s=90, marker="D", edgecolor="k", zorder=5)
        if len(ok) < len(t): ax.annotate(f"超えず {len(t) - len(ok)}/{len(t)}", (i, 1.08), ha="center", fontsize=7, va="bottom")
    ax.set_xticks(range(4)); ax.set_xticklabels(labels, fontsize=7.5); ax.set_xlim(-0.6, 3.6)
    ax.set_ylim(0, 1.18); ax.set_ylabel("学習中 return が 1 を超える時点(×=超えず)"); ax.grid(alpha=0.3)
    ax.set_title(f"{name} — 立ち上がりの時点"); ax.set_xlabel("◆ 平均、線 最小〜最大、点 seed、× 超えず", fontsize=8)
plt.tight_layout(); plt.savefig("figures/06_rware_scaling/186_gpo3_takeoff.png", dpi=120)
for task, name, j15, j3, jsb, jmp in TASKS:
    for cl, D, jj, al in (("1.5", N, j15, "magpoold"), ("3", G, j3, "magpoold"), ("Sable", N, jsb, "sable"), ("MAPPO", N, jmp, "mappo")):
        rs = runs(D, task, jj, al)
        out = {}
        for s_, d in rs.items():
            a = np.array(d["ACT"]["ret"]); idx = np.where(a > 1)[0]
            out[s_] = (round(idx[0] / 121, 2) if len(idx) else None, round(float(np.mean(d["EVAL"]["ret"][-10:])), 1))
        print(name, cl, out)
