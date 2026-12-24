"""各 agent の担当領域(どのマスにどれだけ滞在したか)のヒートマップと、領域の分かれ方の数値。
滞在確率 = その agent が、有効ステップ(各環境の最初の done まで)のうち、そのマスにいた割合(%)。行 = 手法、列 = agent 番号。seed 1(図 196 = tiny-4ag、197 = medium-8ag-q4 1 倍)。色の上限は、図ごとに、全手法・全 agent の値の 99.5 パーセンタイルで共通(手法間で濃さを比べられる)。
領域の分かれ方: 「agent 番号」と「いたマス」の相互情報量 I(agent; マス)(bit)。agent 番号をステップごとに入れ替えた場合(領域が無い場合)の値を引いた「超過分」を、seed 1〜3 の平均で示す。
  超過分が大きい = agent ごとに担当領域が分かれている(最大は log2(agent 数))。0 に近い = どの agent も同じ場所を使う。
灰色 = 棚の初期位置、緑の枠 = ゴール。入力: results/policy_trace(状態つきダンプ)。使い方: .venv/bin/python analysis/make_fig_agent_territory.py"""
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]
M = [("magpo_student", "MAGPO(student)"), ("magpo_guider", "MAGPO(guider)"), ("sable", "Sable"), ("mappo", "MAPPO")]
from dump7 import TASKS7
HEAT = {"tiny-4ag": "196_agent_territory_tiny-4ag.png", "medium-8ag-q4": "197_agent_territory_medium-8ag-q4.png"}   # ヒートマップは、この 2 タスク(seed 1)
TASKS = [(t[1], t[0], HEAT.get(t[1]), t[2]) for t in TASKS7]
def occupancy(f):
    z = np.load(f, allow_pickle=True); done = z["tr_done"]; T, E = done.shape; x, y = z["tr_agent_x"].astype(int), z["tr_agent_y"].astype(int); A = x.shape[-1]
    first = np.array([np.where(done[:, e])[0][0] if done[:, e].any() else T - 1 for e in range(E)]); valid = np.arange(T)[:, None] <= first[None, :]
    rows, cols = int(max(x.max(), z["tr_shelf_x"].max())) + 1, int(max(y.max(), z["tr_shelf_y"].max())) + 1
    cell = x * cols + y; N = np.zeros((A, rows * cols))
    for g in range(A): np.add.at(N[g], cell[:, :, g][valid], 1)
    return N, (rows, cols), set(zip(z["tr_shelf_x"][0, 0].astype(int), z["tr_shelf_y"][0, 0].astype(int))), cell, valid
def mi(N):
    P = N / N.sum(); pa = P.sum(1, keepdims=True); pc = P.sum(0, keepdims=True); nz = P > 0
    return float((P[nz] * np.log2(P[nz] / (pa @ pc)[nz])).sum())
def excess(f, rng, reps=5):
    N, _, _, cell, valid = occupancy(f); A = N.shape[0]; real = mi(N); nulls = []
    ts, es = np.where(valid)
    for _ in range(reps):
        Nn = np.zeros_like(N); perm = np.argsort(rng.random((len(ts), A)), axis=1)      # 各(環境, ステップ)で agent 番号を入れ替える
        c = cell[ts, es]; cp = np.take_along_axis(c, perm, axis=1)
        for g in range(A): np.add.at(Nn[g], cp[:, g], 1)
        nulls.append(mi(Nn))
    return real, real - np.mean(nulls)
def goals_of(D, task, seed):
    z = np.load(f"{D}/probs_rware_{task}_sable_s{seed}_best.npz", allow_pickle=True); x, y, c, r, done = z["tr_agent_x"].astype(int), z["tr_agent_y"].astype(int), z["tr_agent_carry"].astype(int), z["reward"], z["tr_done"]; T, E, A = c.shape; cnt = {}; n = 0
    for e in range(E):
        first = np.where(done[:, e])[0][0] if done[:, e].any() else T - 1
        for t in range(min(first, T - 2) + 1):
            if r[t, e] > 0:
                n += 1
                for g in range(A):
                    if c[t, e, g] == 1 and (x[t + 1, e, g] != x[t, e, g] or y[t + 1, e, g] != y[t, e, g]): k = (x[t + 1, e, g], y[t + 1, e, g]); cnt[k] = cnt.get(k, 0) + 1
    return [k for k, v in cnt.items() if v >= 0.15 * n]
rng = np.random.default_rng(0); summary = {}
for task, ttl, out, D in TASKS:
    for m, _ in M:
        ex = [excess(f"{D}/probs_rware_{task}_{m}_s{s}_best.npz", rng) for s in (1, 2, 3)]
        summary[(task, m)] = (np.mean([e[1] for e in ex]), np.mean([e[0] for e in ex]), [e[1] for e in ex])
    if out is None: continue
    goals = goals_of(D, task, 1)
    N0, (R, C), shelf0, _, _ = occupancy(f"{D}/probs_rware_{task}_sable_s1_best.npz"); A = N0.shape[0]
    fig, axs = plt.subplots(len(M), A, figsize=(2.3 * A, 2.6 * len(M)), squeeze=False)
    HS = {}
    for m, _ in M:
        N, _, _, _, _ = occupancy(f"{D}/probs_rware_{task}_{m}_s1_best.npz"); HS[m] = N / N.sum(1, keepdims=True) * 100
    vmax = np.percentile(np.concatenate([h.ravel() for h in HS.values()]), 99.5)   # 色の上限は全手法・全 agent で共通
    for r, (m, nm) in enumerate(M):
        H = HS[m]
        for g in range(A):
            ax = axs[r, g]; bg = np.zeros((R, C))
            for (i, j) in shelf0: bg[i, j] = 1
            ax.imshow(bg, cmap="Greys", vmin=0, vmax=4, interpolation="nearest")
            ax.imshow(np.where(H[g].reshape(R, C) > 0, H[g].reshape(R, C), np.nan), cmap="Reds", vmin=0, vmax=vmax, interpolation="nearest")
            for (i, j) in goals: ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="green", lw=1.8))
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0: ax.set_title(f"agent {g}", fontsize=9)
            if g == 0: ax.set_ylabel(f"{nm}\n超過 MI {summary[(task, m)][0]:.3f} bit", fontsize=8)
    fig.suptitle(f"{ttl}: 各 agent の滞在確率(%、seed 1)。色の上限は全手法・全 agent で共通(上限 {vmax:.1f}%)", fontsize=11)
    fig.subplots_adjust(right=0.9); cax = fig.add_axes([0.92, 0.15, 0.015, 0.7]); fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, vmax), cmap="Reds"), cax=cax, label="滞在確率(%)")
    plt.savefig(f"figures/08_magpo_vs_mappo/{out}", dpi=100, bbox_inches="tight"); plt.close(fig)
print("agent 番号と位置の相互情報量(超過分 bit、seed 1〜3 の平均。最大 = log2(agent 数))")
for task, ttl, _, _ in TASKS:
    A = 2 if "2ag" in task else (4 if "4ag" in task else 8)
    print(f"  {ttl:20s}(最大 {np.log2(A):.2f} bit)  " + "  ".join(f"{nm} {summary[(task, m)][0]:.3f}" for m, nm in M))
# 図 198: 7 タスク × 4 手法の相互情報量(棒 = seed 平均、点 = seed)
fig, ax = plt.subplots(figsize=(14, 4.5)); w = 0.2; cols = ["#d2742c", "#e8b07a", "#000000", "#999999"]
for i, (task, ttl, _, _) in enumerate(TASKS):
    for k, (m, nm) in enumerate(M):
        v = summary[(task, m)][2]; ax.bar(i + (k - 1.5) * w, np.mean(v), w * 0.92, color=cols[k], alpha=0.8, label=nm if i == 0 else None); ax.scatter([i + (k - 1.5) * w] * len(v), v, color="k", s=7, zorder=3)
ax.set_xticks(range(len(TASKS))); ax.set_xticklabels([t[1] + "\n(" + str(2 if "2ag" in t[0] else (4 if "4ag" in t[0] else 8)) + " agent)" for t in TASKS], fontsize=8)
ax.set_ylabel("agent 番号と位置の相互情報量(超過分、bit)"); ax.set_title("agent ごとの担当領域の強さ(大きいほど、agent ごとに使う場所が違う)。棒 = 3 seed 平均、点 = seed"); ax.legend(ncol=4); ax.grid(alpha=0.3, axis="y")
plt.tight_layout(); plt.savefig("figures/08_magpo_vs_mappo/198_agent_territory_mi.png", dpi=100); print("saved 198")
