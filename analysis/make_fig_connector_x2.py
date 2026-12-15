"""Connector(con-10x10x10a、vector-connector)2 倍学習の学習曲線。3 手法 × 3 seed、横軸は更新数相当の環境ステップ。
使い方: uv run --no-project --with numpy --with matplotlib python analysis/make_fig_connector_x2.py [--num 97]"""
import glob, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import LABEL, COLOR, SURF, INK, INK2, GRID
plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); NUM = int(sys.argv[sys.argv.index("--num") + 1]) if "--num" in sys.argv else 97
def curve(p):
    d = json.load(open(p)); a = next(iter(next(iter(next(iter(d.values())).values())).values()))
    sd = next(v for k, v in a.items() if k.startswith("seed_"))
    ks = sorted((int(k.split("_")[1]), k) for k in sd if k.startswith("step_"))
    return np.array([sd[k]["step_count"] for _, k in ks]), np.array([np.mean(sd[k]["mean_episode_return"]) for _, k in ks])
fig, ax = plt.subplots(figsize=(9, 5.5), facecolor=SURF, layout="constrained"); ax.set_facecolor(SURF); ax.grid(color=GRID)
for s, name in (("magpoold", "magpo"), ("sable", "sable"), ("mappo", "mappo")):
    cs = [curve(p) for p in sorted(glob.glob(os.path.join(ROOT, "results", "train", "x2_connector", f"connector_{s}_con-10x10x10a_s*", "json", "**", "metrics.json"), recursive=True))]
    n = min(len(c[1]) for c in cs); x = cs[0][0][:n]; Y = np.stack([c[1][:n] for c in cs])
    ax.plot(x, Y.mean(0), color=COLOR[name], lw=2, label=LABEL[name]); ax.fill_between(x, Y.min(0), Y.max(0), color=COLOR[name], alpha=.15)
    print(name, len(cs), "seeds final(last10 mean)=", round(float(Y[:, -10:].mean()), 3), [round(float(v), 3) for v in Y[:, -10:].mean(1)])
ax.set_xlabel("環境ステップ", color=INK2); ax.set_ylabel("評価 return", color=INK2); ax.legend(frameon=False)
ax.set_title("Connector con-10x10x10a、2 倍学習(3 seed の平均と範囲)", loc="left", fontweight="bold", color=INK)
out = os.path.join(ROOT, "figures", "02_training_x2", f"{NUM}_connector_con10x10x10a_x2.png"); fig.savefig(out, dpi=130, facecolor=SURF); print(out)
