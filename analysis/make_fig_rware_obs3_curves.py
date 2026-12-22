"""観測 3×3 / 5×5 / 7×7 の学習曲線(tiny-4ag・medium-8ag-q4、seed 1-3)と、medium 5×5 の 6 seed 版。
fig 171: 2×3 の学習曲線。fig 172: medium 5×5 の seed 別曲線(MAGPO・Sable は seed 1-6、MAPPO は 1-3)。
使い方: uv run --no-project --with numpy --with matplotlib python analysis/make_fig_rware_obs3_curves.py"""
import json, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]
D = json.load(open("results/rware_logs_new.json"))
def get(t, s):
    return {int(k.split("|")[2]): d["EVAL"]["ret"] for k, d in D.items() if k.split("|")[:2] == [s, t] and len(d["EVAL"]["ret"]) == 122}
sm = lambda x, w=8: np.convolve(x, np.ones(w) / w, mode="valid")
S = [("magpoold", "MAGPO", "#d2742c"), ("sable", "Sable", "#4f86b8"), ("mappo", "MAPPO", "#7a7a7a")]
x = np.arange(1, 123) * 20 / 122
fig, axs = plt.subplots(2, 3, figsize=(16, 9), sharey="row")
for r, base in enumerate(("tiny-4ag", "medium-8ag-q4")):
    for c, (suf, obs) in enumerate((("", "3×3"), ("-s2", "5×5"), ("-s3", "7×7"))):
        ax = axs[r, c]; t = base + suf
        for s, lab, col in S:
            d = get(t, s); y = np.array([d[k] for k in sorted(d) if k <= 3])
            if not len(y): continue
            m = y.mean(0); ax.plot(x[7:], sm(m), c=col, lw=2, label=f"{lab}  最終 {m[-10:].mean():.1f}")
            ax.fill_between(x[7:], sm(y.min(0)), sm(y.max(0)), color=col, alpha=0.12)
        ax.set_title(f"{base}  観測 {obs}", fontsize=12, fontweight="bold"); ax.grid(alpha=.3); ax.legend(loc="upper left", fontsize=9)
        if r == 1: ax.set_xlabel("環境ステップ (M)")
        if c == 0: ax.set_ylabel("評価 return(seed 1-3 平均、帯 = 最小〜最大)")
plt.tight_layout(); plt.savefig("figures/06_rware_scaling/171_rware_obs3_curves.png", dpi=140); plt.close()
# fig 172
fig, axs = plt.subplots(1, 3, figsize=(16, 4.8), sharey=True)
for ax, (s, lab, col) in zip(axs, S):
    d = get("medium-8ag-q4-s2", s)
    for k in sorted(d):
        ax.plot(x[7:], sm(np.array(d[k])), c=col, lw=1.6, alpha=0.9 if k <= 3 else 0.9, ls="-" if k <= 3 else "--", label=f"seed {k}  最終 {np.mean(d[k][-10:]):.1f}")
    ax.set_title(f"medium-8ag-q4 観測 5×5: {lab}", fontsize=12, fontweight="bold"); ax.grid(alpha=.3); ax.legend(fontsize=8, loc="upper left"); ax.set_xlabel("環境ステップ (M)")
axs[0].set_ylabel("評価 return(seed 別。破線 = seed 4-6)")
plt.tight_layout(); plt.savefig("figures/06_rware_scaling/172_rware_medium_obs2_seeds.png", dpi=140); plt.close()
# 数値
for base in ("tiny-4ag", "medium-8ag-q4"):
    for suf in ("", "-s2", "-s3"):
        row = []
        for s, lab, _ in S:
            d = get(base + suf, s); v = [np.mean(d[k][-10:]) for k in sorted(d) if k <= 3]
            row.append(f"{lab} {np.mean(v):.1f}" + (f" ({', '.join(f'{u:.1f}' for u in v)})" if suf == '-s3' else ""))
        print(base + suf, " | ".join(row))
d = get("medium-8ag-q4-s2", "magpoold"); print("medium 5×5 MAGPO seed別:", {k: round(float(np.mean(d[k][-10:])), 1) for k in sorted(d)})
d = get("medium-8ag-q4-s2", "sable"); print("medium 5×5 Sable seed別:", {k: round(float(np.mean(d[k][-10:])), 1) for k in sorted(d)})
