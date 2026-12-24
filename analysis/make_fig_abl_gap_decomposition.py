"""Sable と各設定の student の差を、2 つに分けて積み上げる(図 185)。
差(Sable の評価 return − student の評価 return)= 束縛による影響(Sable の評価 return − guider の学習中 return)+ 模倣ギャップ(guider の学習中 return − student の評価 return)。
最後の 10 点の平均、seed 1-3 の平均。MAGPO と Sable は results/rware_logs_new.json、他の設定は results/rware_logs_abl.json(ジョブ ID は make_fig_abl_components.py と同じ)。
guider の値は学習中のデータの値で、評価ではない。束縛による影響が負の設定は、0 より下に描く。
使い方: uv run --no-project --with numpy --with matplotlib python analysis/make_fig_abl_gap_decomposition.py"""
import json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]
A = json.load(open("results/rware_logs_abl.json")); N = json.load(open("results/rware_logs_new.json"))
fin = lambda d, w: np.mean(d[w]["ret"][-10:])
def get(D, sy, task, job=None):
    out = {}
    for k, d in D.items():
        a, t, s, j = k.split("|")
        if a == sy and t == task and int(s) <= 3 and len(d["EVAL"]["ret"]) == 122 and (job is None or j == job):
            out.setdefault(int(s), (fin(d, "EVAL"), fin(d, "ACT")))
    return np.array(list(out.values()))
SETS = {"tiny-4ag": [("MAGPO\nguider の束縛あり\nstudent の PPO あり\nstudent の KL\n蒸留あり", N, "magpoold", None), ("guider の束縛なし\nstudent の PPO あり\nstudent の KL\n蒸留あり", A, "ctdsabl", "10874368"),
                     ("guider の束縛なし\nstudent の PPO なし\nstudent の KL\n蒸留あり", A, "ctdsabl", "10874365"), ("guider の束縛なし\nstudent の PPO あり\nstudent の KL\n蒸留なし", A, "ctdsabl", "10874366")],
        "medium-8ag-q4": [("MAGPO\nguider の束縛あり\nstudent の PPO あり\nstudent の KL\n蒸留あり", N, "magpoold", None), ("guider の束縛なし\nstudent の PPO あり\nstudent の KL\n蒸留あり", A, "ctdsabl", "10874371"),
                          ("guider の束縛なし\nstudent の PPO なし\nstudent の KL\n蒸留あり", A, "ctdsabl", "10874369"), ("guider の束縛なし\nstudent の PPO あり\nstudent の KL\n蒸留なし", A, "ctdsabl", "10874370")]}
fig, axs = plt.subplots(1, 2, figsize=(15, 5.6), layout="constrained")
for ax, (task, sets) in zip(axs, SETS.items()):
    sable = get(N, "sable", task)[:, 0].mean(); print("==", task, f"Sable {sable:.1f}")
    for i, (lab, D, sy, job) in enumerate(sets):
        r = get(D, sy, task, job); st, gd = r[:, 0].mean(), r[:, 1].mean()
        teth, imit = sable - gd, gd - st
        ax.bar(i, imit, 0.6, color="#d2742c", ec="k", label="模倣ギャップ(guider − student)" if i == 0 else None)
        ax.bar(i, teth, 0.6, bottom=imit if teth >= 0 else 0, color="#4f86b8", ec="k", label="束縛による影響(Sable − guider)" if i == 0 else None)
        ax.scatter([i], [sable - st], marker="_", s=900, c="k", zorder=4, label="合計(Sable − student)" if i == 0 else None)
        ax.text(i, sable - st + max(sable * 0.012, 0.25), f"{sable - st:.1f}", ha="center", fontsize=9)
        print(f"  {lab.replace(chr(10), ' ')[:60]:60s} 合計 {sable - st:5.1f} = 束縛 {teth:5.1f} + 模倣 {imit:5.1f}")
    lo, hi = ax.get_ylim(); ax.set_ylim(lo, hi * 1.22)
    ax.axhline(0, color="k", lw=0.8); ax.set_xticks(range(len(sets))); ax.set_xticklabels([s[0] for s in sets], fontsize=8)
    ax.set_title(f"{task} 3×3(最後の 10 点の平均、seed 1-3)"); ax.set_ylabel("Sable との差(return)"); ax.grid(axis="y", alpha=0.3)
axs[0].legend(fontsize=9, loc="upper right", ncol=1)
fig.savefig("figures/06_rware_scaling/185_abl_gap_decomposition.png", dpi=130); print("saved")
