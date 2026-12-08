"""3 agent の同時確率 p(a0, a1, a2 | 目標値) を 3 次元で描く。点の大きさ = 確率、青 = 成功(和が目標値)、橙 = 失敗。
半透明の面が a0+a1+a2 = 目標値。静止画(指定した目標値)と、回して見られる HTML(目標値はスライダー)を出す。
使い方: uv run --no-project --with numpy --with matplotlib --with plotly python analysis/make_fig_joint3d.py <npz のディレクトリ> --task 3x30-50 --targets 10 25 40 [--num 38]"""
import argparse, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import plotly.graph_objects as go
from plotly.subplots import make_subplots
plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]

ap = argparse.ArgumentParser()
ap.add_argument("dir"); ap.add_argument("--task", required=True); ap.add_argument("--seed", default="1")
ap.add_argument("--ckpt", default="best"); ap.add_argument("--targets", type=int, nargs="+", required=True)
ap.add_argument("--outdir", default="figures/05_coordsum_policy"); ap.add_argument("--num", type=int, default=38)
ap.add_argument("--min-prob", type=float, default=0.002, help="これ未満の組は描かない")
a = ap.parse_args()

METHODS = [("magpo_student", "MAGPO student"), ("magpo_guider", "MAGPO guider"), ("sable", "Sable"), ("mappo", "MAPPO")]
OK, NG, INK, INK2 = "#257de0", "#f47230", "#1a1a1a", "#6b6b6b"
data = {m: np.load(os.path.join(a.dir, f"probs_{a.task}_{m}_s{a.seed}_{a.ckpt}.npz"))["joint"] for m, _ in METHODS}
A = data["sable"].shape[1]; n_targets = data["sable"].shape[0]
tag = a.task.replace("-", "_"); os.makedirs(a.outdir, exist_ok=True)

def points(J, t):
    P = J[t].astype(float); P /= P.sum()
    idx = np.argwhere(P >= a.min_prob); p = P[tuple(idx.T)]
    ok = idx.sum(1) == t
    i = np.indices(P.shape).sum(0)
    return idx, p, ok, float(P[i == t].sum())

def plane(t):  # a0+a1+a2=t と立方体 [0, A-1]^3 の交わり(頂点を周回順に)
    m = A - 1; pts = set()
    for u in (0, m):
        for v in (0, m):
            w = t - u - v
            if 0 <= w <= m:
                pts |= {(u, v, w), (u, w, v), (w, u, v)}
    if len(pts) < 3: return np.empty((0, 3))
    q = np.array(sorted(pts), float); c = q.mean(0)
    e1 = np.array([1, -1, 0]) / np.sqrt(2); e2 = np.array([1, 1, -2]) / np.sqrt(6)
    return q[np.argsort(np.arctan2((q - c) @ e2, (q - c) @ e1))]

fig = plt.figure(figsize=(16, 4.2 * len(a.targets) + 0.6), layout="constrained")
for r, t in enumerate(a.targets):
    for j, (m, lab) in enumerate(METHODS):
        ax = fig.add_subplot(len(a.targets), 4, r * 4 + j + 1, projection="3d")
        q = plane(t)
        if len(q): ax.add_collection3d(Poly3DCollection([q], facecolor="#8a8a8a", alpha=0.12, edgecolor="#8a8a8a", linewidth=0.6))
        idx, p, ok, hit = points(data[m], t)
        for sel, col in ((ok, OK), (~ok, NG)):
            ax.scatter(*idx[sel].T, s=6 + 300 * p[sel], color=col, alpha=0.8, edgecolors="none", depthshade=False)
        ax.set_xlim(0, A - 1); ax.set_ylim(0, A - 1); ax.set_zlim(0, A - 1); ax.view_init(22, 35)
        ax.set_xlabel("agent 0", fontsize=8, color=INK2); ax.set_ylabel("agent 1", fontsize=8, color=INK2); ax.set_zlabel("agent 2", fontsize=8, color=INK2)
        ax.tick_params(labelsize=7, colors=INK2)
        ax.set_title((f"{lab}\n" if r == 0 else "") + f"目標値 {t}(成功 {hit * 100:.0f}%)", fontsize=10, color=INK, fontweight="bold")
fig.suptitle(f"CoordSum {a.task}: 3人の行動の同時確率(点の大きさ = 確率、青 = 成功、橙 = 失敗、面 = 和が目標値)", fontsize=12, color=INK)
out = os.path.join(a.outdir, f"{a.num}_coordsum_{tag}_joint3d.png"); fig.savefig(out, dpi=130); print(out)

# 回して見られる版
h = make_subplots(1, 4, specs=[[{"type": "scene"}] * 4], subplot_titles=[l for _, l in METHODS], horizontal_spacing=0.01)
per = 3  # 1パネルあたり: 面, 成功, 失敗
start = a.targets[len(a.targets) // 2]
for t in range(n_targets):
    q = plane(t)
    for j, (m, _) in enumerate(METHODS):
        vis = t == start
        xyz = q.T if len(q) else ([], [], [])
        h.add_trace(go.Mesh3d(x=xyz[0], y=xyz[1], z=xyz[2], delaunayaxis="z", color="#8a8a8a", opacity=0.18, hoverinfo="skip", visible=vis), 1, j + 1)
        idx, p, ok, _ = points(data[m], t)
        for sel, col, name in ((ok, OK, "成功"), (~ok, NG, "失敗")):
            h.add_trace(go.Scatter3d(x=idx[sel, 0], y=idx[sel, 1], z=idx[sel, 2], mode="markers", name=name, visible=vis,
                                     marker=dict(size=3 + 22 * np.sqrt(p[sel]), color=col, opacity=0.85, line=dict(width=0)),
                                     customdata=p[sel] * 100, showlegend=j == 0,
                                     hovertemplate="a0=%{x} a1=%{y} a2=%{z}<br>確率 %{customdata:.1f}%<extra></extra>"), 1, j + 1)
block = 4 * per
steps = []
for t in range(n_targets):
    vis = [False] * (n_targets * block); vis[t * block:(t + 1) * block] = [True] * block
    rates = " / ".join(f"{l} {points(data[m], t)[3] * 100:.0f}%" for m, l in METHODS)
    steps.append(dict(method="update", label=str(t), args=[{"visible": vis}, {"title.text": f"CoordSum {a.task}  目標値 {t} の成功率: {rates}"}]))
scene = dict(xaxis=dict(title="agent 0", range=[0, A - 1]), yaxis=dict(title="agent 1", range=[0, A - 1]),
             zaxis=dict(title="agent 2", range=[0, A - 1]), aspectmode="cube", camera=dict(eye=dict(x=1.7, y=1.5, z=0.9)))
h.update_layout(**{f"scene{i if i > 1 else ''}": scene for i in range(1, 5)}, height=620, margin=dict(l=0, r=0, t=90, b=10),
                title=steps[start]["args"][1]["title.text"], sliders=[dict(active=start, currentvalue=dict(prefix="目標値: "), steps=steps)])
out = os.path.join(a.outdir, f"{a.num + 1}_coordsum_{tag}_joint3d.html"); h.write_html(out, include_plotlyjs=True); print(out)
