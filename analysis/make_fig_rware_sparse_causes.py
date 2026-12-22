"""疎な報酬で学習が進まない原因の検証(観測範囲・衝突)。全 run(seed 1-3、tiny と medium、観測 3×3/5×5/7×7、3 手法)の学習中ロールアウトから。
A: 「学習中の return が最初に 1 を超えた時期」を観測範囲別に(立ち上がらなかった run は 20M の位置に三角、打ち切り)。
B: 序盤 2M のエピソード長(衝突で短くなる)と、立ち上がり時期の関係。
C: 「エピソード長が最初に 300 を超えた時期」と立ち上がり時期の関係(長く生き延びれば報酬に当たるか)。
使い方: uv run --no-project --with numpy --with matplotlib python analysis/make_fig_rware_sparse_causes.py [--num 178]"""
import argparse, json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]
ap = argparse.ArgumentParser(); ap.add_argument("--num", type=int, default=178); ap.add_argument("--outdir", default="figures/06_rware_scaling"); a = ap.parse_args()
L = json.load(open("results/rware_logs_new.json"))
M = [("magpoold", "MAGPO", "#d2742c", "o"), ("sable", "Sable", "#4f86b8", "s"), ("mappo", "MAPPO", "#7a7a7a", "^")]
BASES = [("tiny-4ag", "tiny"), ("medium-8ag-q4", "medium")]
OBS = [("", "3×3"), ("-s2", "5×5"), ("-s3", "7×7")]
T = 20.0 / 122
def first(v, thr):
    i = np.argmax(v > thr) if (v > thr).any() else None
    return None if i is None else (i + 1) * T
recs = []   # (base, obs, system, seed, early_len, t_ret, t_len)
for k, d in L.items():
    sy, tk, sd, _ = k.split("|"); sd = int(sd)
    if sd > 3 or sy not in {m[0] for m in M} or len(d["ACT"]["ret"]) != 122 or len(d["ACT"]["len"]) != 122: continue
    for b, bn in BASES:
        for suf, on in OBS:
            if tk == b + suf:
                r, l = np.array(d["ACT"]["ret"]), np.array(d["ACT"]["len"])
                recs.append((bn, on, sy, sd, l[:12].mean(), first(r, 1), first(l, 300)))
def spearman(x, y):
    rk = lambda v: np.argsort(np.argsort(v)).astype(float)
    return float(np.corrcoef(rk(np.array(x)), rk(np.array(y)))[0, 1])
fig, axs = plt.subplots(1, 3, figsize=(20, 5.6))
# A
ax = axs[0]; xs = {}
for bi, (b, bn) in enumerate(BASES):
    for oi, (suf, on) in enumerate(OBS):
        for mi, (sy, ml, col, mk) in enumerate(M):
            v = [r for r in recs if r[0] == bn and r[1] == on and r[2] == sy]
            x0 = bi * 4.2 + oi + (mi - 1) * 0.2
            for r in v:
                y = r[5]
                if y is None: ax.scatter(x0, 20.3, marker="v", c=col, s=45, edgecolors="k", linewidths=.5, zorder=3)
                else: ax.scatter(x0, y, marker=mk, c=col, s=40, edgecolors="k", linewidths=.5, zorder=3)
ax.set_xticks([bi * 4.2 + oi for bi in range(2) for oi in range(3)]); ax.set_xticklabels([f"{bn}\n{on}" for _, bn in BASES for _, on in OBS], fontsize=9)
ax.set_ylabel("学習中の return が最初に 1 を超えた時期 (M)\n▼ = 20M までに超えなかった run"); ax.set_ylim(0, 21.5); ax.grid(alpha=.3)
for sy, ml, col, mk in M: ax.scatter([], [], c=col, marker=mk, label=ml, edgecolors="k", linewidths=.5)
ax.legend(fontsize=9, loc="upper right"); ax.set_title("A: 立ち上がり時期は観測範囲でほぼ変わらない(MAPPO の medium だけ早まる)", fontsize=12, fontweight="bold", loc="left")
# B
ax = axs[1]; xb, yb = [], []
for r in recs:
    sy = r[2]; col, mk = next((c, m) for s, _, c, m in M if s == sy); y = r[5] if r[5] is not None else 20.3
    ax.scatter(r[4], y, c=col, marker=mk if r[5] is not None else "v", s=40, edgecolors="k", linewidths=.5); xb.append(r[4]); yb.append(y)
ax.set_xlabel("序盤 2M の平均エピソード長(短い = 衝突が多い)"); ax.set_ylabel("return が最初に 1 を超えた時期 (M)"); ax.grid(alpha=.3)
ax.set_title(f"B: 序盤が短い run ほど立ち上がりが遅い(全体 Spearman {spearman(xb, yb):+.2f}、n={len(xb)})", fontsize=11, fontweight="bold", loc="left")
# C
ax = axs[2]; xc, yc = [], []
for r in recs:
    if r[6] is None or r[5] is None: continue
    col, mk = next((c, m) for s, _, c, m in M if s == r[2])
    ax.scatter(r[6], r[5], c=col, marker=mk, s=40, edgecolors="k", linewidths=.5); xc.append(r[6]); yc.append(r[5])
mx = max(xc + yc) + 1; ax.plot([0, mx], [0, mx], "k--", lw=.8, alpha=.6); ax.text(mx * .55, mx * .5, "y = x", fontsize=9, alpha=.7)
ax.set_xlabel("エピソード長が最初に 300 を超えた時期 (M)"); ax.set_ylabel("return が最初に 1 を超えた時期 (M)"); ax.grid(alpha=.3)
ax.set_title(f"C: 点が y=x より上 = 長く生きるのが先(Spearman {spearman(xc, yc):+.2f}、n={len(xc)})", fontsize=11, fontweight="bold", loc="left")
fig.suptitle("疎な報酬で学習が進まない原因の検証: 観測範囲と衝突(seed 1-3、tiny と medium)", fontsize=13, fontweight="bold")
plt.tight_layout(rect=(0, 0, 1, 0.95)); out = os.path.join(a.outdir, f"{a.num}_rware_sparse_causes.png"); fig.savefig(out, dpi=130); print(out)
# 数値
print("A: 立ち上がり時期の中央値(M)、立ち上がらなかった run 数/全 run 数")
for _, bn in BASES:
    for _, on in OBS:
        row = []
        for sy, ml, _, _ in M:
            v = [r for r in recs if r[0] == bn and r[1] == on and r[2] == sy]; t = [r[5] for r in v if r[5] is not None]
            row.append(f"{ml} {np.median(t) if t else float('nan'):4.1f}M({len(v) - len(t)}/{len(v)})")
        print(f"  {bn:7s}{on}: " + "  ".join(row))
print("B: 手法ごとの Spearman(序盤エピソード長 と 立ち上がり時期、未到達は 20.3M)")
for sy, ml, _, _ in M:
    v = [(r[4], r[5] if r[5] is not None else 20.3) for r in recs if r[2] == sy]; print(f"  {ml}: {spearman([a for a, _ in v], [b for _, b in v]):+.2f} (n={len(v)})")
# C: 先に長く生きる vs 先に報酬
pre = sum(1 for x, y in zip(xc, yc) if x < y); same = sum(1 for x, y in zip(xc, yc) if x == y); post = sum(1 for x, y in zip(xc, yc) if x > y)
for sy, ml, _, _ in M:
    v = [(r[6], r[5]) for r in recs if r[2] == sy and r[5] is not None and r[6] is not None]
    print(f"  C {ml}: 長さ>300 が先 {sum(x < y for x, y in v)}、return>1 が先 {sum(x > y for x, y in v)}(n={len(v)})")
print(f"C: 長さ>300 が先 {pre}、同時 {same}、return>1 が先 {post}(全 {len(xc)} run)")
