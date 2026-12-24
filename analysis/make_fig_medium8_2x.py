"""medium-8ag-q4 3×3 の 2 倍学習(244 評価点)の学習曲線(評価 return)と、1 倍時点・2 倍終了時点の値。線 = seed 平均(移動平均 5)、帯 = 最小〜最大。
使い方: uv run --no-project --with numpy --with matplotlib python analysis/make_fig_medium8_2x.py"""
import json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]
D = json.load(open("results/rware_logs_new.json")); T = "medium-8ag-q4"
SYS = [("magpoold", "MAGPO(student)", "#d2742c"), ("sable", "Sable", "#000000"), ("mappo", "MAPPO", "#999999")]
runs = {}
for k, d in D.items():
    a, t, s, j = k.split("|")
    if t == T and len(d["EVAL"]["ret"]) == 244: runs[(a, int(s))] = (j, d)
print("2 倍の run:", {k: v[0] for k, v in sorted(runs.items())})
sm = lambda v, w=5: np.convolve(np.pad(v, (w - 1, 0), mode="edge"), np.ones(w) / w, mode="valid")
x = np.linspace(0, 2, 244)
fig, ax = plt.subplots(figsize=(9, 5.5))
for a, nm, c in SYS:
    ss = sorted(s for (aa, s) in runs if aa == a)
    if not ss: continue
    m = np.array([sm(np.array(runs[(a, s)][1]["EVAL"]["ret"])) for s in ss])
    ax.plot(x, m.mean(0), color=c, lw=2, label=f"{nm}(n={len(ss)})"); ax.fill_between(x, m.min(0), m.max(0), color=c, alpha=0.15, lw=0)
    y = np.array([runs[(a, s)][1]["EVAL"]["ret"] for s in ss])
    print(f"{nm:15s} seeds={ss} 1倍の終わり(111〜122 点目){y[:, 111:122].mean():5.1f}  2倍の終わり(最後の 10 点){y[:, -10:].mean():5.1f}  seed別2倍末 {np.round(y[:, -10:].mean(1), 1)}")
ax.axvline(1, color="k", ls=":", lw=1); ax.set_xlabel("学習の進み(1 = 1 倍、2 = 2 倍)"); ax.set_ylabel("評価 return"); ax.set_title(f"{T} 3×3 の 2 倍学習"); ax.grid(alpha=0.3); ax.legend()
plt.tight_layout(); plt.savefig("figures/06_rware_scaling/189_medium8_2x_curves.png", dpi=120)
