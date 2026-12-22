"""面積だけを変える対照(図 149 と同じ実験)の学習曲線。RWARE、4 agent・要求 4、1 倍、3 手法 × seed 1-3。
5 サイズ(tiny / small / medium / large / xlarge)を 1 枚に並べる。曲線 = seed 平均(移動平均 8)、帯 = seed の最小〜最大。
使い方: uv run --no-project --with numpy --with matplotlib python analysis/make_fig_rware_area_curves.py [--num 173]"""
import argparse, glob, json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]
ap = argparse.ArgumentParser(); ap.add_argument("--num", type=int, default=173); ap.add_argument("--outdir", default="figures/06_rware_scaling"); a = ap.parse_args()
POINTS = [(110, "tiny", "area", "tiny-4ag-q4"), (200, "small", "area", "small-4ag-q4"), (320, "medium", "fault", "medium-4ag"), (464, "large", "density", "large-4ag-q4"), (608, "xlarge", "area", "xlarge-4ag-q4")]
M = [("magpoold", "MAGPO", "#d2742c"), ("sable", "Sable", "#4f86b8"), ("mappo", "MAPPO", "#7a7a7a")]
def curves(root, task, m):
    out = []
    for s in (1, 2, 3):
        fs = glob.glob(f"results/train/{root}/rware_{m}_{task}_s{s}/json/**/metrics.json", recursive=True)
        if not fs: continue
        d = json.load(open(fs[0])); seed = next(iter(next(iter(next(iter(next(iter(d.values())).values())).values())).values()))
        ks = sorted((int(k.split("_")[1]), k) for k in seed if k.startswith("step_"))
        out.append([float(np.mean(seed[k]["mean_episode_return"])) for _, k in ks])
    n = min(map(len, out)) if out else 0
    return np.array([c[:n] for c in out])
sm = lambda v, w=8: np.convolve(v, np.ones(w) / w, mode="valid")
fig, axs = plt.subplots(1, 5, figsize=(22, 4.6), sharey=False)
for ax, (area, name, root, task) in zip(axs, POINTS):
    for m, lab, col in M:
        y = curves(root, task, m)
        if not len(y): continue
        x = np.arange(1, y.shape[1] + 1) * 20 / y.shape[1]; mu = y.mean(0)
        ax.plot(x[7:], sm(mu), c=col, lw=2, label=f"{lab}  最終 {mu[-10:].mean():.1f}"); ax.fill_between(x[7:], sm(y.min(0)), sm(y.max(0)), color=col, alpha=.13)
    ax.set_title(f"{name}(面積 {area})\n{task}", fontsize=11, fontweight="bold"); ax.grid(alpha=.3); ax.legend(loc="upper left", fontsize=8.5); ax.set_xlabel("環境ステップ (M)")
axs[0].set_ylabel("評価 return(seed 1-3 平均、帯 = 最小〜最大)")
fig.suptitle("面積だけを変える対照の学習曲線(4 agent・要求 4・観測 3×3、1 倍)", fontsize=12)
plt.tight_layout(); out = os.path.join(a.outdir, f"{a.num}_rware_area_curves.png"); fig.savefig(out, dpi=130); print(out)
# ---- xlarge だけ(seed ごとの細線つき)
area, name, root, task = POINTS[-1]
fig, ax = plt.subplots(figsize=(8.5, 5.2))
for m, lab, col in M:
    y = curves(root, task, m)
    if not len(y): continue
    x = np.arange(1, y.shape[1] + 1) * 20 / y.shape[1]; mu = y.mean(0)
    ax.fill_between(x[7:], sm(y.min(0)), sm(y.max(0)), color=col, alpha=.15)
    for i, c in enumerate(y): ax.plot(x[7:], sm(c), c=col, lw=.8, alpha=.45, ls=":")
    ax.plot(x[7:], sm(mu), c=col, lw=2.4, label=f"{lab}  最終 {mu[-10:].mean():.1f}(seed 別 {', '.join(f'{c[-10:].mean():.1f}' for c in y)})")
ax.set_title(f"{task}(38×16 マス、棚 304、面積 {area})の学習曲線", fontsize=12, fontweight="bold", loc="left"); ax.grid(alpha=.3); ax.legend(loc="upper left", fontsize=9); ax.set_xlabel("環境ステップ (M)"); ax.set_ylabel("評価 return(太線 = seed 1-3 平均、帯 = 最小〜最大、点線 = seed ごと)")
plt.tight_layout(); out = os.path.join(a.outdir, f"{a.num + 1}_rware_xlarge_curves.png"); fig.savefig(out, dpi=130); print(out)
