"""観測 3×3 と 5×5 の比較(tiny-4ag・medium-8ag-q4)。fig 153: 学習曲線(2×2)、fig 154: 衝突率(最良チェックポイント、エピソード単位)。
使い方: uv run --no-project --with numpy --with matplotlib python analysis/make_fig_rware_obs_compare.py"""
import json, os, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]
D = json.load(open("results/rware_logs_new.json"))
def get(t, s):
    return {int(k.split("|")[2]): d["EVAL"]["ret"] for k, d in D.items() if k.split("|")[:2] == [s, t] and len(d["EVAL"]["ret"]) == 122}
sm = lambda x, w=8: np.convolve(x, np.ones(w) / w, mode="valid")
CUR = [("magpoold", "MAGPO", "#d2742c", "-", None), ("magpoold", "MAGPO (seed 2 なし)", "#d2742c", "--", 2), ("sable", "Sable", "#4f86b8", "-", None), ("mappo", "MAPPO", "#7a7a7a", "-", None)]
TASKS = [("tiny-4ag", "tiny-4ag-s2"), ("medium-8ag-q4", "medium-8ag-q4-s2")]
# ---- fig 153
fig, axs = plt.subplots(2, 2, figsize=(13, 9), sharey="row")
x = np.arange(1, 123) * 20 / 122
for r, pair in enumerate(TASKS):
    for c, (t, obs) in enumerate(zip(pair, ("3×3", "5×5"))):
        ax = axs[r, c]
        for s, lab, col, ls, excl in CUR:
            if excl and c == 0 and t == "tiny-4ag": pass
            d = get(t, s); ks = [k for k in sorted(d) if k != excl]
            if not ks or (excl and c == 0 and t == "tiny-4ag" and False): continue
            y = np.array([d[k] for k in ks]); m = y.mean(0)
            if excl and not (t.endswith("s2") and t.startswith("medium")): continue     # seed 2 除外版は 5×5 の medium だけ
            ax.plot(x[7:], sm(m), c=col, ls=ls, lw=2, label=f"{lab}  最終 {m[-10:].mean():.1f}")
            if ls == "-": ax.fill_between(x[7:], sm(y.min(0)), sm(y.max(0)), color=col, alpha=0.12)
        ax.set_title(f"{t.split('-s2')[0]}  観測 {obs}", fontsize=12, fontweight="bold"); ax.grid(alpha=.3); ax.legend(loc="upper left", fontsize=9)
        if r == 1: ax.set_xlabel("環境ステップ (M)")
        if c == 0: ax.set_ylabel("評価 return(3 seed 平均、帯 = 最小〜最大)")
plt.tight_layout(); plt.savefig("figures/06_rware_scaling/153_rware_obs_compare_curves.png", dpi=140); plt.close()
# ---- fig 154
M = [("magpo_student", "MAGPO student", "#2a78d6"), ("magpo_guider", "MAGPO guider", "#86b6ee"), ("sable", "Sable", "#008300"), ("mappo", "MAPPO", "#e67e22")]
def rate(dirn, task, m):
    ep, C, E = [], 0, 0
    for s in (1, 2, 3):
        f = f"{dirn}/probs_rware_{task}_{m}_s{s}_best.npz"
        if not os.path.exists(f): return None
        done = np.load(f, allow_pickle=True)["tr_done"]; T, N = done.shape
        first = np.where(done.any(0), done.argmax(0), T); c = int((first < T - 1).sum()); ep.append(c / N * 100); C += c; E += N
    return C / E * 100, ep
fig, axs = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")
for ax, (t, obs) in zip(axs, TASKS):
    for i, (m, lab, col) in enumerate(M):
        for off, (dn, tk, hatch) in ((-0.2, ("results/policy_trace", t, "")), (0.2, ("results/policy_trace_obs2", obs, "//"))):
            r_ = rate(dn, tk, m)
            if r_ is None: continue
            ax.bar(i + off, r_[0], 0.38, color=col, alpha=0.5 if not hatch else 0.95, hatch=hatch, ec="k"); ax.scatter([i + off] * 3, r_[1], c="k", s=12, zorder=3)
    ax.set_xticks(range(4)); ax.set_xticklabels([l for _, l, _ in M], fontsize=9); ax.set_ylim(0, 100); ax.grid(axis="y", alpha=.25)
    ax.set_title(f"{t}: 淡色 = 観測 3×3、斜線 = 観測 5×5", fontsize=11, loc="left"); ax.set_ylabel("エピソードの衝突率 (%)")
fig.suptitle("RWARE 衝突率(500 ステップ前に衝突で終わった割合。棒 = 3 seed 合計、点 = seed ごと、最良チェックポイント)", fontsize=11)
plt.savefig("figures/06_rware_scaling/154_rware_obs_compare_collision.png", dpi=140)
