"""RWARE medium-8ag-q4 の 2 倍学習の曲線と、観測範囲 2 の対照(fig 150)。results/rware_logs_new.json を使う。"""
import json, collections, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
D = json.load(open("results/rware_logs_new.json"))
SYS = [("magpoold", "MAGPO", "#d2742c"), ("sable", "Sable", "#4f86b8"), ("mappo", "MAPPO", "#7a7a7a")]
JOB = {("medium-8ag-q4", "magpoold"): 10799576, ("medium-8ag-q4", "sable"): 10799577, ("medium-8ag-q4", "mappo"): 10799578}
def runs(t, s, job=None):
    r = [(int(k.split("|")[2]), d) for k, d in D.items() if k.split("|")[:2] == [s, t] and (job is None or int(k.split("|")[3]) == job)]
    r = [x for x in r if len(x[1]["EVAL"]["ret"]) >= 122]
    return sorted(r, key=lambda x: x[0])
def last10(x): return float(np.mean(x[-10:]))
def smooth(x, w=8): return np.convolve(x, np.ones(w) / w, mode="valid")
fig, axs = plt.subplots(2, 3, figsize=(15, 8))
# (a) 2x learning curves: return, eval collision, train collision
for s, lab, c in SYS:
    rs = runs("medium-8ag-q4", s, JOB[("medium-8ag-q4", s)])
    ret = np.array([d["EVAL"]["ret"] for _, d in rs]); col = np.array([d["EVAL"]["col"] for _, d in rs])
    tc = np.array([[a / max(b, 1) for a, b, _ in d["MISC"]] for _, d in rs])
    x = np.arange(1, ret.shape[1] + 1) / 122
    for ax, y in ((axs[0, 0], ret), (axs[0, 1], col), (axs[0, 2], tc)):
        xx = x if y.shape[1] == len(x) else np.arange(1, y.shape[1] + 1) / (y.shape[1] / 2)
        m = y.mean(0); ax.plot(xx[7:], smooth(m), c=c, label=lab); 
        ax.fill_between(xx[7:], smooth(y.min(0)), smooth(y.max(0)), color=c, alpha=0.12)
for ax, t in zip(axs[0], ["Eval return (mean, min-max of 3 seeds)", "Eval collision rate (student/Sable/MAPPO)", "Training collision rate (MAGPO: guider data)"]):
    ax.axvline(1, c="k", ls=":", lw=1); ax.set_title(t, fontsize=11); ax.set_xlabel("training length (x1 = 20M steps)"); ax.grid(alpha=.3)
axs[0, 0].legend(); axs[0, 1].set_ylim(0, 1); axs[0, 2].set_ylim(0, 1)
# (b) obs range 1 vs 2
for ax, t, t2 in ((axs[1, 0], "tiny-4ag", "tiny-4ag-s2"), (axs[1, 1], "medium-8ag-q4", "medium-8ag-q4-s2")):
    for i, (s, lab, c) in enumerate(SYS):
        for j, (tt, off, hatch) in enumerate(((t, -0.2, ""), (t2, 0.2, "//"))):
            rs = runs(tt, s)
            if tt == "medium-8ag-q4": rs = runs(tt, s, {"magpoold": 10710177, "sable": 10710179, "mappo": 10710181}[s])
            v = [last10(d["EVAL"]["ret"]) for _, d in rs]
            ax.bar(i + off, np.mean(v), 0.38, color=c, alpha=0.9 if j else 0.45, hatch=hatch, ec="k")
            ax.scatter([i + off] * len(v), v, c="k", s=12, zorder=3)
    ax.set_xticks(range(3)); ax.set_xticklabels([l for _, l, _ in SYS]); ax.set_title(f"{t}: obs 3x3 (plain) vs 5x5 (hatched)", fontsize=11); ax.set_ylabel("Eval return (last 10)"); ax.grid(alpha=.3, axis="y")
# (c) eval collision rate for obs2
ax = axs[1, 2]
for i, (s, lab, c) in enumerate(SYS):
    for j, (tt, off, hatch) in enumerate((("tiny-4ag-s2", -0.2, ""), ("medium-8ag-q4-s2", 0.2, "//"))):
        v = [last10(d["EVAL"]["col"]) for _, d in runs(tt, s)]
        ax.bar(i + off, np.mean(v), 0.38, color=c, ec="k", hatch=hatch, alpha=0.9); ax.scatter([i + off] * len(v), v, c="k", s=12, zorder=3)
ax.set_xticks(range(3)); ax.set_xticklabels([l for _, l, _ in SYS]); ax.set_ylim(0, 0.6)
ax.set_title("Eval collision rate, 5x5 obs\n(plain: tiny-4ag-s2, hatched: medium-8ag-q4-s2)", fontsize=10); ax.grid(alpha=.3, axis="y")
plt.tight_layout(); plt.savefig("figures/06_rware_scaling/151_rware_x2_and_obs2.png", dpi=150)
