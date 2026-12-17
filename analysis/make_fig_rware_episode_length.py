"""RWARE の評価エピソードの長さの推移(学習ログ logs/*.out の EVALUATOR 行から)。衝突すると 2 agent が同じマスに入った時点でエピソードが終わるので、
500 より短い = 衝突で終わったエピソードが混じっている。長さ 500 が「衝突なし」。ログは results/evlen_rware.json(Wisteria で抽出)。
どのログがどの結果ディレクトリかは、評価 return の系列が一致するもので対応づける。
使い方: uv run --no-project --with numpy --with matplotlib python analysis/make_fig_rware_episode_length.py [--num 126]"""
import argparse, glob, json, os, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]
ap = argparse.ArgumentParser(); ap.add_argument("--num", type=int, default=126); ap.add_argument("--kind", default="eval", choices=["eval", "train"]); ap.add_argument("--outdir", default="figures/06_rware_scaling"); a = ap.parse_args()
COL = {"magpoold": "#2a78d6", "sable": "#008300", "mappo": "#e67e22"}; LAB = {"magpoold": "MAGPO", "sable": "Sable", "mappo": "MAPPO"}
LOGS = json.load(open("results/evlen_rware.json"))
def info(task):
    t = open(f"mava/configs/env/scenario/{task}.yaml").read()
    return int(re.search(r"num_agents:\s*(\d+)", t)[1]), int(re.search(r"request_queue_size:\s*(\d+)", t)[1])
def ret_series(root, task, m, sd):
    fs = glob.glob(f"results/train/{root}/rware_{m}_{task}_s{sd}/json/**/metrics.json", recursive=True)
    if not fs: return None
    d = json.load(open(fs[0])); seed = next(iter(next(iter(next(iter(next(iter(d.values())).values())).values())).values()))
    ks = sorted((int(k.split("_")[1]), k) for k in seed if k.startswith("step_"))
    return np.array([seed[k]["step_count"] for _, k in ks]), np.array([np.mean(seed[k]["mean_episode_return"]) for _, k in ks])
def load(root, task, m):
    out = []
    for sd in (1, 2, 3):
        rs = ret_series(root, task, m, sd)
        if rs is None: continue
        x, r = rs
        for f, (L, R, AL) in LOGS.items():
            if not f.startswith(f"rware_{m}_{task}_s{sd}_"): continue
            n = min(len(R), len(r), 20)
            if len(L) >= len(r) and np.allclose(np.array(R[:n]), r[:n], atol=2e-3): out.append((x, np.array((L if a.kind == 'eval' else AL)[:len(r)]))); break
    return out
def panel(ax, root, task, title):
    for m in COL:
        ys = load(root, task, m)
        if not ys: continue
        n = min(len(y) for _, y in ys); x = ys[0][0][:n] / 1e6; Y = np.stack([y[:n] for _, y in ys]); mu, sd = Y.mean(0), Y.std(0)
        ax.fill_between(x, mu - sd, mu + sd, color=COL[m], alpha=.13, lw=0); ax.plot(x, mu, color=COL[m], lw=1.5, label=f"{LAB[m]} {mu[-10:].mean():.0f}")
    ax.axhline(500, color="gray", lw=.8, ls=":"); ax.set_ylim(0, 520)
    ax.set_title(title, loc="left", fontsize=10, fontweight="bold"); ax.legend(frameon=False, fontsize=8, loc="lower left"); ax.set_xlabel("環境ステップ(M)", fontsize=8); ax.grid(alpha=.25)
def grid(tasks, root, name, cols):
    rows = -(-len(tasks) // cols); fig, axs = plt.subplots(rows, cols, figsize=(4.6 * cols, 3.5 * rows), layout="constrained", squeeze=False)
    for i, t in enumerate(tasks):
        n, q = info(t); panel(axs[i // cols, i % cols], root, t, f"{t}  (agent {n}, q={q})")
    for j in range(len(tasks), rows * cols): axs[j // cols, j % cols].axis("off")
    fig.suptitle("評価エピソードの長さの平均(500 = 衝突なしで最後まで。短いほど衝突で終わっている。凡例は最後の 10 評価の平均)" if a.kind == "eval" else "学習中のエピソードの長さの平均(MAGPO は guider が動かしたデータ。500 = 衝突なし、短いほど衝突。凡例は最後の 10 評価の平均)", fontsize=10)
    os.makedirs(a.outdir, exist_ok=True); out = os.path.join(a.outdir, name); fig.savefig(out, dpi=120); print(out)
grid(["tiny-2ag", "tiny-4ag", "small-4ag", "medium-4ag", "medium-6ag", "large-8ag"], "fault", f"{a.num}_rware_episode_length_{a.kind}_1x_original.png", 3)
grid(["tiny-4ag-q1", "small-4ag-q2", "medium-2ag-q4", "medium-8ag-q4", "large-4ag-q1", "large-4ag-q4", "large-4ag-q6", "large-4ag-q16"], "density", f"{a.num + 1}_rware_episode_length_{a.kind}_density.png", 4)
