"""動き分析のダンプ(最良点・環境 64・サンプル 200・TRACE)の 7 タスク版の図。各タスクは seed 1〜3 を合わせて(192 環境)集計する。
  191_dump_overview: 行動の割合 / 前進率の時間変化(実線)と生存曲線(点線) / 衝突率・位置が変わった割合・荷を持つ割合
  194_action_rate_and_survival: 各ステップの行動の選択率を、生存率の範囲内に積み上げた図
  195_collision_heatmap: 衝突した場所のヒートマップ(各マスの衝突確率 %/エピソード)
有効なステップ(各環境の最初の done まで)だけを使う。生きている環境が少ない t(合計 24 本未満)は、時間変化を描かない。
使い方: uv run --no-project --with numpy --with matplotlib python analysis/make_figs_dump7.py"""
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from dump7 import TASKS7, METHODS, SEEDS, ACT, ACOL, load, goals_of
plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]
OUT = "figures/08_magpo_vs_mappo/"
def sm(v, w=20): return np.array([np.nanmean(v[max(0, i - w + 1): i + 1]) if not np.all(np.isnan(v[max(0, i - w + 1): i + 1])) else np.nan for i in range(len(v))])
def pooled(d, task, m):
    """seed 1〜3 を合わせた集計: 行動の度数・前進の度数(時刻別)・生きている環境数(時刻別)・位置変化・荷・衝突"""
    Z = [load(d, task, m, s) for s in SEEDS]; T = Z[0]["T"]; A = Z[0]["A"]
    cnt = np.zeros(5); cnt_t = np.zeros((5, T)); alive = np.zeros(T); V = 0; mv = 0; mvn = 0; carry = 0; coll = []; E = 0; clen = []
    for z in Z:
        v = z["valid"]; V += v.sum(); alive += v.sum(1); E += z["E"]
        for k in range(5): m_k = (z["a"] == k) * v[:, :, None]; cnt[k] += m_k.sum(); cnt_t[k] += m_k.sum((1, 2))
        vm = np.broadcast_to(v[:-1, :, None], (T - 1, z["E"], A)); mvv = (z["x"][1:] != z["x"][:-1]) | (z["y"][1:] != z["y"][:-1]); mv += (mvv & vm).sum(); mvn += vm.sum()
        carry += (z["carry"] * v[:, :, None]).sum(); coll.append(z["coll"].mean()); clen += list(z["first"][z["coll"]] + 1)
    return dict(freq=cnt / (V * A), cnt_t=cnt_t, alive=alive, E=E, A=A, T=T, moved=mv / mvn, carry=carry / (V * A), coll=np.array(coll), clen=np.mean(clen) if clen else np.nan)
P = {(t[1], t[2], m): pooled(t[2], t[1], m) for t in TASKS7 for m, _, _ in METHODS}
nT = len(TASKS7)
# ---- 191 ----
fig, axs = plt.subplots(nT, 3, figsize=(17, 3.3 * nT))
for r, (ttl, task, d) in enumerate(TASKS7):
    ax = axs[r, 0]; bot = np.zeros(4)
    for k in range(5):
        v = np.array([P[(task, d, m)]["freq"][k] for m, _, _ in METHODS]); ax.bar(range(4), v, bottom=bot, color=ACOL[k], label=ACT[k] if r == 0 else None); bot += v
    ax.set_xticks(range(4)); ax.set_xticklabels([n.replace("(", "\n(") for _, n, _ in METHODS], fontsize=8); ax.set_ylim(0, 1); ax.set_ylabel(ttl, fontsize=10)
    if r == 0: ax.set_title("行動の割合(有効ステップ、3 seed 合計)"); ax.legend(ncol=5, fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.13))
    ax = axs[r, 1]; ax2 = ax.twinx()
    for m, n, c in METHODS:
        p = P[(task, d, m)]; fw = np.where(p["alive"] >= 24, p["cnt_t"][1] / np.maximum(p["alive"] * p["A"], 1), np.nan)
        ax.plot(sm(fw), color=c, lw=1.6, label=n if r == 0 else None); ax2.plot(p["alive"] / p["E"], color=c, lw=0.9, ls=":")
    ax2.set_ylim(0, 1.05); ax.grid(alpha=0.3)
    if r == 0: ax.set_title("前進率の時間変化(実線)と生存曲線(点線・右軸)"); ax.legend(fontsize=7)
    ax = axs[r, 2]; w = 0.2
    for i, (m, n, c) in enumerate(METHODS):
        p = P[(task, d, m)]; v = [p["coll"].mean(), p["moved"], p["carry"]]; ax.bar(np.arange(3) + (i - 1.5) * w, v, w * 0.92, color=c, alpha=0.8)
        ax.scatter([0 + (i - 1.5) * w] * len(p["coll"]), p["coll"], color="k", s=7, zorder=3); ax.text(0 + (i - 1.5) * w, v[0] + 0.02, f"{p['clen']:.0f}", ha="center", fontsize=6)
    ax.set_xticks(range(3)); ax.set_xticklabels(["衝突率\n(点 = seed、数字 = 衝突 ep 長)", "位置が変わった割合", "荷を持つ割合"], fontsize=8); ax.set_ylim(0, 1.05); ax.grid(alpha=0.3, axis="y")
    if r == 0: ax.set_title("衝突率・動き")
plt.tight_layout(); plt.savefig(OUT + "191_dump_overview.png", dpi=90); plt.close(fig)
# ---- 194 ----
fig, axs = plt.subplots(nT, 4, figsize=(19, 3.0 * nT), sharey=True)
for r, (ttl, task, d) in enumerate(TASKS7):
    for c, (m, n, col) in enumerate(METHODS):
        p = P[(task, d, m)]; T = p["T"]; alive = p["alive"]; rate = p["cnt_t"] / np.maximum(alive * p["A"], 1); rate[:, alive < 24] = np.nan
        rate = np.stack([sm(x) for x in rate]); tot = np.nansum(rate, 0); rate = rate / np.where(tot > 0, tot, 1) * (alive / p["E"])[None, :]
        ax = axs[r, c]; xs = np.arange(T); ax.stackplot(xs, np.nan_to_num(rate), colors=ACOL, labels=ACT if (r == 0 and c == 0) else [None] * 5, alpha=0.9); ax.plot(xs, alive / p["E"], color="k", lw=1.3)
        ax.set_ylim(0, 1); ax.set_xlim(0, T - 1); ax.set_title(n if r == 0 else "", fontsize=10)
        if c == 0: ax.set_ylabel(ttl, fontsize=9)
        if r == nT - 1: ax.set_xlabel("ステップ")
axs[0, 0].legend(fontsize=6, ncol=3, loc="lower left", framealpha=0.9)
fig.suptitle("各ステップの行動の選択率を、生存率の範囲内に積み上げた図(積み上げの総量 = 生存率。3 seed 合計)", fontsize=11, y=1.0)
plt.tight_layout(); plt.savefig(OUT + "194_action_rate_and_survival.png", dpi=80); plt.close(fig)
# ---- 195 ----
fig, axs = plt.subplots(nT, 4, figsize=(15, 3.3 * nT), squeeze=False)
for r, (ttl, task, d) in enumerate(TASKS7):
    goals = goals_of(d, task); H = {}; info = {}
    for m, _, _ in METHODS:
        Z = [load(d, task, m, s) for s in SEEDS]; R, C = Z[0]["shape"]; h = np.zeros((R, C)); nc = nu = ne = 0
        for z in Z:
            x, y = z["x"], z["y"]; A = z["A"]; ne += z["E"]
            for e in np.where(z["coll"])[0]:
                t = z["first"][e]; nc += 1
                if t + 1 >= z["T"]: nu += 1; continue
                cells = {}
                for g in range(A): cells.setdefault((x[t + 1, e, g], y[t + 1, e, g]), []).append(g)
                dup = [c for c, v in cells.items() if len(v) >= 2]
                if dup: h[dup[0]] += 1
                else: nu += 1
        H[m] = h / ne * 100; info[m] = (nc, nu, ne); shelf0 = Z[0]["shelf0"]
    vmax = max(h.max() for h in H.values()) or 1
    for c, (m, n, _) in enumerate(METHODS):
        ax = axs[r, c]; bg = np.zeros(H[m].shape)
        for (i, j) in shelf0: bg[i, j] = 1
        ax.imshow(bg, cmap="Greys", vmin=0, vmax=4, interpolation="nearest"); im = ax.imshow(np.where(H[m] > 0, H[m], np.nan), cmap="Reds", vmin=0, vmax=vmax, interpolation="nearest")
        for (i, j) in goals: ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="green", lw=2.2))
        nc, nu, ne = info[m]; ax.set_xticks([]); ax.set_yticks([]); ax.set_title(f"{n}\n衝突 {nc}/{ne}({nc/ne*100:.0f}%)、特定できず {nu}", fontsize=8)
        if c == 0: ax.set_ylabel(ttl, fontsize=9)
    fig.colorbar(im, ax=axs[r, :].tolist(), shrink=0.7, label="衝突確率(%/エピソード)", pad=0.01)
plt.savefig(OUT + "195_collision_heatmap.png", dpi=80, bbox_inches="tight"); plt.close(fig)
print("saved 191, 194, 195")
