"""観測範囲 2(5×5)の学習曲線(fig 152)。MAGPO は seed 2 あり(全 3 seed)・なしの両方を描く。results/rware_logs_new.json を使う。"""
import json, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
D = json.load(open("results/rware_logs_new.json"))
def get(t, s):
    r = {int(k.split("|")[2]): d["EVAL"]["ret"] for k, d in D.items() if k.split("|")[:2] == [s, t] and len(d["EVAL"]["ret"]) == 122}
    return r
sm = lambda x, w=8: np.convolve(x, np.ones(w) / w, mode="valid")
fig, axs = plt.subplots(1, 2, figsize=(13, 4.8))
for ax, t, ttl in zip(axs, ["tiny-4ag-s2", "medium-8ag-q4-s2"], ["tiny-4ag (5x5 obs)", "medium-8ag-q4 (5x5 obs)"]):
    x = np.arange(1, 123) * 20 / 122
    curves = [("magpoold", "MAGPO (3 seeds)", "#d2742c", "-", None), ("magpoold", "MAGPO (without seed 2)", "#d2742c", "--", 2),
              ("sable", "Sable", "#4f86b8", "-", None), ("mappo", "MAPPO", "#7a7a7a", "-", None)]
    for s, lab, c, ls, excl in curves:
        r = get(t, s); ks = [k for k in sorted(r) if k != excl]
        if not ks: continue
        y = np.array([r[k] for k in ks]); m = y.mean(0)
        ax.plot(x[7:], sm(m), c=c, ls=ls, lw=2, label=f"{lab}  final {m[-10:].mean():.1f}")
        if ls == "-":
            ax.fill_between(x[7:], sm(y.min(0)), sm(y.max(0)), color=c, alpha=0.12)
    ax.set_title(ttl + "  (mean, band = min-max of seeds)"); ax.set_xlabel("environment steps (M)"); ax.set_ylabel("Eval return"); ax.grid(alpha=.3); ax.legend(loc="upper left", fontsize=9)
plt.tight_layout(); plt.savefig("figures/06_rware_scaling/152_rware_obs2_curves.png", dpi=150)
