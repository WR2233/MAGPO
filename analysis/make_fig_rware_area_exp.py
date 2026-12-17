"""面積だけを変える対照(RWARE、4 agent・要求 4 固定、medium-4ag のハイパーパラメータ行、1 倍、3 手法 × seed 1-3)の図。
面積 110(tiny)・200(small)・320(medium-4ag、results/train/fault)・464(large-4ag-q4、density)・608(xlarge)。指標は、学習中の評価 return の最後 10 点の平均。
左: 手法ごとの最終 return(棒 = 3 seed の平均、点 = seed ごと)。右: (MAGPO − Sable) / 3 手法の最良。
使い方: uv run --no-project --with numpy --with matplotlib python analysis/make_fig_rware_area_exp.py [--num 149]"""
import argparse, glob, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]
ap = argparse.ArgumentParser(); ap.add_argument("--num", type=int, default=149); ap.add_argument("--outdir", default="figures/06_rware_scaling"); a = ap.parse_args()
POINTS = [(110, "tiny", "area", "tiny-4ag-q4"), (200, "small", "area", "small-4ag-q4"), (320, "medium", "fault", "medium-4ag"), (464, "large", "density", "large-4ag-q4"), (608, "xlarge", "area", "xlarge-4ag-q4")]
M = [("magpoold", "MAGPO", "#2a78d6"), ("sable", "Sable", "#008300"), ("mappo", "MAPPO", "#e67e22")]
def final(root, task, m):
    out = []
    for s in (1, 2, 3):
        fs = glob.glob(f"results/train/{root}/rware_{m}_{task}_s{s}/json/**/metrics.json", recursive=True)
        if not fs: continue
        d = json.load(open(fs[0])); seed = next(iter(next(iter(next(iter(next(iter(d.values())).values())).values())).values()))
        ks = sorted((int(k.split("_")[1]), k) for k in seed if k.startswith("step_"))
        out.append(float(np.mean([np.mean(seed[k]["mean_episode_return"]) for _, k in ks][-10:])))
    return out
R = {(p[1], m): final(p[2], p[3], m) for p in POINTS for m, _, _ in M}
print("面積  タスク  | " + " | ".join(f"{l} 平均(seed別)" for _, l, _ in M) + " | (MAGPO−Sable)/最良")
rat = []
for area, name, _, _ in POINTS:
    mu = {m: np.mean(R[(name, m)]) for m, _, _ in M}; best = max(mu.values()); r = (mu["magpoold"] - mu["sable"]) / best if best > 0 else np.nan; rat.append(r)
    print(f"{area:4d} {name:7s}| " + " | ".join(f"{mu[m]:5.2f} ({' '.join(f'{v:.1f}' for v in R[(name, m)])})" for m, _, _ in M) + f" | {r:+.2f}")
fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.2), layout="constrained", gridspec_kw={"width_ratios": [1.5, 1]})
x = np.arange(len(POINTS)); w = .26
for j, (m, lab, col) in enumerate(M):
    mu = [np.mean(R[(p[1], m)]) for p in POINTS]; axs[0].bar(x + (j - 1) * w, mu, w, color=col, label=lab)
    for i, p in enumerate(POINTS): axs[0].scatter([x[i] + (j - 1) * w] * len(R[(p[1], m)]), R[(p[1], m)], color="k", s=9, zorder=3)
axs[0].set_xticks(x); axs[0].set_xticklabels([f"{p[1]}\n(面積 {p[0]})" for p in POINTS], fontsize=9); axs[0].set_ylabel("最後 10 評価の平均 return"); axs[0].legend(frameon=False, fontsize=9); axs[0].grid(axis="y", alpha=.25)
axs[0].set_title("面積だけを変える(4 agent・要求 4、1 倍)", loc="left", fontsize=10, fontweight="bold")
axs[1].axhline(0, color="gray", lw=.8); axs[1].plot([p[0] for p in POINTS], rat, "o-", color="#2a78d6")
axs[1].set_xlabel("面積(格子のマス数)"); axs[1].set_ylabel("(MAGPO − Sable) / 3 手法の最良"); axs[1].grid(alpha=.25)
axs[1].set_title("MAGPO − Sable の差(正 = MAGPO が上)", loc="left", fontsize=10, fontweight="bold")
os.makedirs(a.outdir, exist_ok=True); out = os.path.join(a.outdir, f"{a.num}_rware_area_exp.png"); fig.savefig(out, dpi=130); print(out)
