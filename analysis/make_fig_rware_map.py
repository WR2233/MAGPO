"""RWARE の地図と観測の中身を図にする。Jumanji の RobotWarehouse を直接リセットして、実際の状態と観測から描く。
図 A: 5 つの地図(tiny-4ag / small-4ag / medium-4ag / large-4ag / xlarge-4ag)。棚(要求あり・なし)、荷降ろし場 G、agent と向き。
図 B: 1 agent の観測(66 次元)を、自分・周囲 8 マスの他 agent・周囲 9 マスの棚に分けて示す。
使い方: .venv/bin/python analysis/make_fig_rware_map.py [--num 93]"""
import argparse, os
import numpy as np, jax, jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrow
from jumanji.environments.routing.robot_warehouse.env import RobotWarehouse
from jumanji.environments.routing.robot_warehouse.generator import RandomGenerator
plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]
ap = argparse.ArgumentParser(); ap.add_argument("--num", type=int, default=93); ap.add_argument("--outdir", default="figures/07_rware_task"); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args(); os.makedirs(a.outdir, exist_ok=True)
TASKS = {"tiny-4ag": (1, 3, 4, 4), "small-4ag": (2, 3, 4, 4), "medium-4ag": (2, 5, 4, 4), "large-4ag": (3, 5, 4, 4), "xlarge-4ag": (4, 5, 4, 4)}  # rows, cols, agents, queue
SHELF, REQ, AGC, GOAL, BG = "#c9ced6", "#f0a23a", "#1f6fd1", "#2f9e5a", "#ffffff"
DIRV = {0: (-1, 0), 1: (0, 1), 2: (1, 0), 3: (0, -1)}   # direction -> (d_row, d_col)。x=行(下向きが増える)、y=列

def make(task):
    r, c, n, q = TASKS[task]
    env = RobotWarehouse(generator=RandomGenerator(r, c, 8, n, 1, q), time_limit=500)
    st, ts = env.reset(jax.random.PRNGKey(a.seed))
    return env, st, ts

def draw_map(ax, env, st, title, label_agents=True):
    H, W = st.grid.shape[1], st.grid.shape[2]
    ax.set_xlim(-0.5, W - 0.5); ax.set_ylim(H - 0.5, -0.5); ax.set_aspect("equal")
    sp = np.array(st.shelves.position.x), np.array(st.shelves.position.y); rq = np.array(st.shelves.is_requested)
    for x, y, q in zip(*sp, rq): ax.add_patch(Rectangle((y - .5, x - .5), 1, 1, fc=REQ if q else SHELF, ec="white", lw=.4))
    for gc, gr in np.array(env.goals): ax.add_patch(Rectangle((gc - .5, gr - .5), 1, 1, fc=GOAL, ec="white")); ax.text(gc, gr, "G", ha="center", va="center", color="white", fontsize=8, fontweight="bold")
    ax_, ay_, ad, ac = np.array(st.agents.position.x), np.array(st.agents.position.y), np.array(st.agents.direction), np.array(st.agents.is_carrying)
    for i, (x, y, d) in enumerate(zip(ax_, ay_, ad)):
        ax.add_patch(plt.Circle((y, x), .42, fc=AGC, ec="white", lw=1))
        dx, dy = DIRV[int(d)]; ax.add_patch(FancyArrow(y, x, dy * .45, dx * .45, width=.12, head_width=.4, head_length=.25, fc="white", ec="none", length_includes_head=True))
        if label_agents: ax.text(y + .55, x - .55, str(i), color=AGC, fontsize=9, fontweight="bold")
    ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, loc="center", fontsize=10, fontweight="bold")
    for s in ax.spines.values(): s.set_visible(False)

# ---- 図 A: 5 つの地図
fig, axs = plt.subplots(1, 5, figsize=(21, 6.6), layout="constrained", gridspec_kw={"width_ratios": [10, 10, 16, 16, 16]})
for ax, t in zip(axs, TASKS):
    env, st, ts = make(t); r, c, n, q = TASKS[t]
    draw_map(ax, env, st, f"{t}\n{st.grid.shape[1]}×{st.grid.shape[2]} マス / 棚 {len(st.shelves.is_requested)}\n要求 {q}(密度 {q / len(st.shelves.is_requested):.1%})")
fig.suptitle("RWARE の地図(リセット直後。灰=棚、橙=要求された棚、緑 G=荷降ろし場、青丸=agent で矢印は向き)", fontsize=12)
fig.savefig(os.path.join(a.outdir, f"{a.num}_rware_maps.png"), dpi=130)

# ---- 図 B: 観測の中身(tiny-4ag の 1 agent を、棚が見える位置へ動かさず、そのまま使う)
env, st, ts = make("medium-4ag")
# 棚が周囲に見える agent を選ぶ
obs = np.array(ts.observation.agents_view)  # (n, 66)
score = [obs[i][8 + 40: 8 + 40 + 18].sum() for i in range(obs.shape[0])]
k = int(np.argmax(score)); o = obs[k]
fig = plt.figure(figsize=(18, 8.2), layout="constrained"); gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 0.9, 1.6])
axm = fig.add_subplot(gs[0, 0]); draw_map(axm, env, st, f"medium-4ag の状態(agent {k} の周りを枠で示す)")
px, py = int(st.agents.position.x[k]), int(st.agents.position.y[k])
axm.add_patch(Rectangle((py - 1.5, px - 1.5), 3, 3, fc="none", ec="#d62728", lw=2))
# 局所 3×3 の図(agent が実際に見るもの)
axl = fig.add_subplot(gs[0, 1]); axl.set_xlim(-.5, 2.5); axl.set_ylim(2.5, -.5); axl.set_aspect("equal"); axl.set_xticks([]); axl.set_yticks([])
agent_part = o[8:8 + 40].reshape(8, 5); shelf_part = o[8 + 40:].reshape(9, 2)
oth = list(agent_part); cell_agent = []; it = iter(oth)
for cell in range(9): cell_agent.append(None if cell == 4 else next(it))
for cell in range(9):
    rr, cc = divmod(cell, 3); sh, rq = shelf_part[cell]
    axl.add_patch(Rectangle((cc - .5, rr - .5), 1, 1, fc=(REQ if rq else SHELF) if sh else BG, ec="#555", lw=1))
    if cell == 4:
        axl.add_patch(plt.Circle((cc, rr), .33, fc=AGC, ec="white")); d = int(np.argmax(o[3:7])); dx, dy = DIRV[d]
        axl.add_patch(FancyArrow(cc, rr, dy * .35, dx * .35, width=.1, head_width=.3, head_length=.2, fc="white", ec="none", length_includes_head=True))
    elif cell_agent[cell][0]:
        axl.add_patch(plt.Circle((cc, rr), .33, fc="#d62728", ec="white")); d = int(np.argmax(cell_agent[cell][1:])); dx, dy = DIRV[d]
        axl.add_patch(FancyArrow(cc, rr, dy * .35, dx * .35, width=.1, head_width=.3, head_length=.2, fc="white", ec="none", length_includes_head=True))
axl.set_title("agent が実際に見える 3×3(センサー範囲 1)", loc="left", fontsize=11, fontweight="bold")
# 66 次元の内訳
axv = fig.add_subplot(gs[0, 2]); axv.axis("off"); axv.set_xlim(0, 1); axv.set_ylim(0, 1)
blocks = [("自分", "位置 (x, y) 2 + 荷を持つか 1 + 向き(one-hot)4 + 通路上か 1", "8", "#1f6fd1"),
          ("周囲 8 マスの他 agent", "各マス: いるか 1 + 向き(one-hot)4。自分のマスは含まない", "8×5 = 40", "#d62728"),
          ("周囲 9 マスの棚", "各マス: 棚があるか 1 + その棚が要求されているか 1", "9×2 = 18", "#f0a23a")]
y = .95; axv.text(0, y, f"観測は 66 次元(8 + 40 + 18)。この agent の値:", fontsize=12, fontweight="bold", va="top"); y -= .09
pos = 0
for name, desc, dim, col in blocks:
    n = {"8": 8, "8×5 = 40": 40, "9×2 = 18": 18}[dim]; seg = o[pos:pos + n]; pos += n
    axv.add_patch(Rectangle((0, y - .17), .012, .17, fc=col, ec="none"))
    axv.text(.025, y, f"{name}  [{dim}]", fontsize=11, fontweight="bold", va="top", color=col)
    axv.text(.025, y - .045, desc, fontsize=9, va="top", color="#444")
    txt = " ".join(str(int(v)) for v in seg); lines = [txt[i:i + 70] for i in range(0, len(txt), 70)]
    axv.text(.025, y - .085, "\n".join(lines), fontsize=9, va="top", family="monospace")
    y -= .26 if n > 8 else .2
notes = ["見えないもの: 3×3 より外の棚・agent、要求された棚が遠くにあること、荷降ろし場の位置",
         "例外: 自分の絶対位置 (x, y) は入っているので、固定の荷降ろし場や通路の位置は覚えられる",
         "Mava が先頭に agent 番号の one-hot(agent 数の次元)を足す(add_agent_id=True)ので、実際の入力は 66 + agent 数 次元"]
axv.text(0, y - .01, "\n".join("・" + s for s in notes), fontsize=10, va="top", color="#222")
fig.suptitle("RWARE の観測の中身(Jumanji RobotWarehouse、センサー範囲 1)", fontsize=12)
fig.savefig(os.path.join(a.outdir, f"{a.num + 1}_rware_observation.png"), dpi=130)
print("done", o.shape)
