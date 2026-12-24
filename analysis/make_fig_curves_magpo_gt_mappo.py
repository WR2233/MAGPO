"""3×3 で MAGPO が MAPPO より有意に高い 11 タスクの学習曲線(評価の return)。線 = seed 平均(移動平均 5)、帯 = seed の最小〜最大。
1 倍の run・seed 1〜3(同じ組に複数 run があるときは job id が大きい方)。タスクは MAGPO − MAPPO の差が大きい順。
使い方: uv run --no-project --with numpy --with matplotlib python analysis/make_fig_curves_magpo_gt_mappo.py"""
import json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]
D = json.load(open("results/rware_logs_new.json"))
TASKS = ["large-8ag", "medium-8ag-q4", "tiny-4ag", "large-4ag-q4", "medium-6ag", "small-4ag-q4", "large-4ag-q16", "small-4ag-q2", "medium-4ag", "small-4ag", "medium-2ag-q4"]
SYS = [("magpoold", "MAGPO(student)", "#d2742c"), ("sable", "Sable", "#000000"), ("mappo", "MAPPO", "#999999")]
runs = {}
for k, d in D.items():
    a, t, s, j = k.split("|")
    if int(s) > 3 or len(d["EVAL"]["ret"]) != 122: continue
    key = (a, t, int(s))
    if key not in runs or int(j) > runs[key][0]: runs[key] = (int(j), d)
sm = lambda v, w=5: np.convolve(np.pad(v, (w - 1, 0), mode="edge"), np.ones(w) / w, mode="valid")
x = np.linspace(0, 1, 122)
fig, axs = plt.subplots(3, 4, figsize=(18, 11)); axs = axs.ravel()
for i, t in enumerate(TASKS):
    ax = axs[i]
    for a, nm, c in SYS:
        m = np.array([sm(np.array(runs[(a, t, s)][1]["EVAL"]["ret"])) for s in (1, 2, 3)])
        ax.plot(x, m.mean(0), color=c, lw=2, label=nm); ax.fill_between(x, m.min(0), m.max(0), color=c, alpha=0.15, lw=0)
    ax.set_title(f"{t} 3×3"); ax.grid(alpha=0.3)
    if i >= 8: ax.set_xlabel("学習の進み(1 = 1 倍)")
    if i % 4 == 0: ax.set_ylabel("評価 return")
axs[0].legend(); axs[-1].axis("off")
plt.tight_layout(); plt.savefig("figures/06_rware_scaling/188_curves_magpo_gt_mappo.png", dpi=110); print("saved")
