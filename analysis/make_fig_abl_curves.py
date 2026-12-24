"""要素分解(rec_ctds_abl)の学習曲線。列 = tiny 3×3 / medium 3×3、行 = student(評価)の return / guider(学習中)の return / student の衝突率。
線 = seed 平均(移動平均 5)、帯 = seed の最小〜最大。MAGPO・Sable・MAPPO は既存の run(return は rware_logs_new.json、衝突率は取り直した results/rware_logs_col3.json)。横軸は学習の進み(0〜1 = 1 倍)。
使い方: uv run --no-project --with numpy --with matplotlib python analysis/make_fig_abl_curves.py"""
import json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]
A = json.load(open("results/rware_logs_abl.json")); N = json.load(open("results/rware_logs_new.json")); C = json.load(open("results/rware_logs_col3.json"))  # C = 衝突ログ付きで 3×3 を 1 倍で取り直した run
def get(D, sy, task, job, w, key, borrow=False):
    # borrow=True: 衝突ログのある 2 倍の run(244 点)の前半 122 点を借りる(1 倍の run には衝突ログが無い手法用)
    out = {}
    n = 244 if borrow else 122
    for k, d in D.items():
        a, t, s, j = k.split("|")
        if a == sy and t == task and int(s) <= 3 and len(d["EVAL"]["ret"]) == n and (job is None or j == job) and len(d[w][key]) == n:
            out.setdefault(int(s), np.array(d[w][key])[:122])
    return np.array(list(out.values()))
COL = {"MAGPO(guider の束縛あり・student の PPO あり・student の KL 蒸留あり)": "#d2742c", "guider の束縛なし・student の PPO あり・student の KL 蒸留あり": "#1f77b4", "guider の束縛なし・student の PPO なし・student の KL 蒸留あり": "#2ca02c", "guider の束縛なし・student の PPO あり・student の KL 蒸留なし": "#9467bd", "Sable": "#000000", "MAPPO": "#999999"}
SETS = {"tiny-4ag": [("MAGPO(guider の束縛あり・student の PPO あり・student の KL 蒸留あり)", N, "magpoold", None), ("guider の束縛なし・student の PPO あり・student の KL 蒸留あり", A, "ctdsabl", "10874368"), ("guider の束縛なし・student の PPO なし・student の KL 蒸留あり", A, "ctdsabl", "10874365"), ("guider の束縛なし・student の PPO あり・student の KL 蒸留なし", A, "ctdsabl", "10874366"), ("Sable", N, "sable", None), ("MAPPO", N, "mappo", None)],
        "medium-8ag-q4": [("MAGPO(guider の束縛あり・student の PPO あり・student の KL 蒸留あり)", N, "magpoold", None), ("guider の束縛なし・student の PPO あり・student の KL 蒸留あり", A, "ctdsabl", "10874371"), ("guider の束縛なし・student の PPO なし・student の KL 蒸留あり", A, "ctdsabl", "10874369"), ("guider の束縛なし・student の PPO あり・student の KL 蒸留なし", A, "ctdsabl", "10874370"), ("Sable", N, "sable", None), ("MAPPO", N, "mappo", None)]}
ROWS = [("student(評価)の return", "EVAL", "ret"), ("guider(学習中)の return", "ACT", "ret"), ("student の衝突率", "EVAL", "col")]
sm = lambda v, w=5: np.convolve(np.pad(v, (w - 1, 0), mode="edge"), np.ones(w) / w, mode="valid")
fig, axs = plt.subplots(3, 2, figsize=(14, 12), sharex=True)
x = np.linspace(0, 1, 122)
for c, (task, sets) in enumerate(SETS.items()):
    for r, (rl, w, key) in enumerate(ROWS):
        ax = axs[r, c]
        for lab, D, sy, job in sets:
            if w == "ACT" and sy == "mappo" and False: continue
            m = get(D, sy, task, job, w, key)
            borrowed = False
            if key == "col" and D is N:
                m = get(C, sy, task, None, w, key)
            if len(m) == 0: continue
            ms = np.array([sm(v) for v in m])
            ax.plot(x, ms.mean(0), color=COL[lab], lw=1.8, ls="--" if borrowed else "-", label=lab if (r == 0 and c == 0) else None)
            ax.fill_between(x, ms.min(0), ms.max(0), color=COL[lab], alpha=0.15, lw=0)
        ax.set_title(f"{task} 3×3 — {rl}", fontsize=11); ax.grid(alpha=0.3)
        if r == 2: ax.set_xlabel("学習の進み(1 = 1 倍)")
h, l = axs[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=9, frameon=False)
plt.tight_layout(rect=(0, 0.1, 1, 1)); plt.savefig("figures/06_rware_scaling/184_abl_curves.png", dpi=120); print("saved")
