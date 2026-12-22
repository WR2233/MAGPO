"""xlarge-4ag-q4(3×3)と medium-8ag-q4 の 5×5 について、seed 1-3 の学習曲線(左)と、学習が進んでいない run を除いた曲線(右)。
「進んでいない」= 最後 10 評価の平均 return が 1 未満。除いた run は右の図に細い破線で重ねる。
使い方: uv run --no-project --with numpy --with matplotlib python analysis/make_fig_rware_exclude_failed.py [--num 175]"""
import argparse, glob, json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]
ap = argparse.ArgumentParser(); ap.add_argument("--num", type=int, default=175); ap.add_argument("--outdir", default="figures/06_rware_scaling"); ap.add_argument("--thr", type=float, default=1.0); a = ap.parse_args()
TASKS = [("xlarge-4ag-q4(観測 3×3)", "area", "xlarge-4ag-q4"), ("medium-8ag-q4(観測 5×5)", "obs2", "medium-8ag-q4-s2")]
M = [("magpoold", "MAGPO", "#d2742c"), ("sable", "Sable", "#4f86b8"), ("mappo", "MAPPO", "#7a7a7a")]
def runs(root, task, m):
    out = {}
    for s in (1, 2, 3):
        fs = glob.glob(f"results/train/{root}/rware_{m}_{task}_s{s}/json/**/metrics.json", recursive=True)
        if not fs: continue
        d = json.load(open(fs[0])); seed = next(iter(next(iter(next(iter(next(iter(d.values())).values())).values())).values()))
        ks = sorted((int(k.split("_")[1]), k) for k in seed if k.startswith("step_"))
        out[s] = np.array([float(np.mean(seed[k]["mean_episode_return"])) for _, k in ks])
    return out
sm = lambda v, w=8: np.convolve(v, np.ones(w) / w, mode="valid")
fig, axs = plt.subplots(2, 2, figsize=(15, 9.5))
for r, (title, root, task) in enumerate(TASKS):
    for c, excl in enumerate((False, True)):
        ax = axs[r, c]
        for m, lab, col in M:
            d = runs(root, task, m); dropped = [s for s, v in d.items() if v[-10:].mean() < a.thr] if excl else []
            keep = [v for s, v in d.items() if s not in dropped]; n = min(map(len, d.values()))
            note = f"(seed {','.join(map(str, dropped))} 除外)" if dropped else ""
            for j, sd in enumerate(dropped):    # 除いた run は細い破線で重ねる
                v = d[sd][:n]; ax.plot((np.arange(1, n + 1) * 20 / n)[7:], sm(v), c=col, lw=1.4, ls="--", alpha=.9, label=f"{lab} 除外した run(seed {','.join(map(str, dropped))})" if j == 0 else None)
            if not keep: continue
            y = np.array([v[:n] for v in keep]); x = np.arange(1, n + 1) * 20 / n; mu = y.mean(0)
            ax.plot(x[7:], sm(mu), c=col, lw=2.2, label=f"{lab}  最終 {mu[-10:].mean():.1f}  n={len(keep)} {note}")
            ax.fill_between(x[7:], sm(y.min(0)), sm(y.max(0)), color=col, alpha=.13)
        ax.set_title(f"{title}: " + ("学習が進んでいない run を除く" if excl else "seed 1-3 すべて"), fontsize=11.5, fontweight="bold", loc="left")
        ax.grid(alpha=.3); ax.legend(loc="upper left", fontsize=9); ax.set_xlabel("環境ステップ (M)")
        if c == 0: ax.set_ylabel("評価 return(平均、帯 = 最小〜最大)")
plt.tight_layout(); out = os.path.join(a.outdir, f"{a.num}_rware_curves_exclude_failed.png"); fig.savefig(out, dpi=130); print(out)
