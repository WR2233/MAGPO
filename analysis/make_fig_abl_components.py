"""要素分解(rec_ctds_abl)の guider と student の最終 return。tiny-4ag 3×3 と medium-8ag-q4 3×3、seed 1-3、最後の 10 点の平均。
設定: MAGPO(既存 magpoold)/ MAGPO 再現(abl_magpo, tiny seed1 のみ)/ 4 つ目(guider 自由+student PPO+KL)/ CTDS 相当(student は KL のみ)/ MAPPO 相当(student は PPO のみ)/ Sable・MAPPO(既存)。
guider = ACTOR 行、student = EVALUATOR 行。ジョブ ID: tiny 65=CTDS 相当, 66=MAPPO 相当, 68=4 つ目, 72=MAGPO 再現 / medium 69=CTDS 相当, 70=MAPPO 相当, 71=4 つ目。
使い方: analysis/extract_rware_logs.py results/logs_new2 results/rware_logs_abl.json の後、uv run --no-project --with numpy --with matplotlib python analysis/make_fig_abl_components.py"""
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
            out.setdefault(int(s), (fin(d, "EVAL"), fin(d, "ACT") if d["ACT"]["ret"] else np.nan))
    return list(out.values())
SETS = {"tiny-4ag": [("MAGPO\nguider の束縛あり\nstudent の PPO あり\nstudent の KL\n蒸留あり", N, "magpoold", None), ("MAGPO 再現\nguider の束縛あり\nstudent の PPO あり\nstudent の KL\n蒸留あり", A, "ctdsabl", "10874372"), ("guider の束縛なし\nstudent の PPO あり\nstudent の KL\n蒸留あり", A, "ctdsabl", "10874368"), ("guider の束縛なし\nstudent の PPO なし\nstudent の KL\n蒸留あり", A, "ctdsabl", "10874365"), ("guider の束縛なし\nstudent の PPO あり\nstudent の KL\n蒸留なし", A, "ctdsabl", "10874366"), ("Sable", N, "sable", None), ("MAPPO", N, "mappo", None)],
        "medium-8ag-q4": [("MAGPO\nguider の束縛あり\nstudent の PPO あり\nstudent の KL\n蒸留あり", N, "magpoold", None), ("guider の束縛なし\nstudent の PPO あり\nstudent の KL\n蒸留あり", A, "ctdsabl", "10874371"), ("guider の束縛なし\nstudent の PPO なし\nstudent の KL\n蒸留あり", A, "ctdsabl", "10874369"), ("guider の束縛なし\nstudent の PPO あり\nstudent の KL\n蒸留なし", A, "ctdsabl", "10874370"), ("Sable", N, "sable", None), ("MAPPO", N, "mappo", None)]}
fig, axs = plt.subplots(1, 2, figsize=(19, 5.6), gridspec_kw={"width_ratios": [7, 6]})
w = 0.36
for ax, (task, sets) in zip(axs, SETS.items()):
    print("==", task)
    for i, (lab, D, sy, job) in enumerate(sets):
        r = np.array(get(D, sy, task, job)); st, gu = r[:, 0], r[:, 1]
        ax.bar(i - w / 2, st.mean(), w, color="#d2742c", ec="k", label="student(評価)" if i == 0 else None)
        ax.bar(i + w / 2, np.nanmean(gu), w, color="#7a3b0c", ec="k", label="guider(学習中のデータ)" if i == 0 else None)
        ax.scatter([i - w / 2] * len(st), st, c="k", s=10, zorder=3); ax.scatter([i + w / 2] * len(gu), gu, c="k", s=10, zorder=3)
        print(f"  {lab.replace(chr(10), ' '):10s} n={len(st)} student {st.mean():5.1f}  guider {np.nanmean(gu):5.1f}")
    ax.set_xticks(range(len(sets))); ax.set_xticklabels([s[0] for s in sets], fontsize=7)
    ax.set_title(f"{task} 3×3(最後の 10 点の平均、点 = seed)"); ax.set_ylabel("平均 return"); ax.grid(alpha=0.3, axis="y")
axs[0].legend()
plt.tight_layout(rect=(0, 0, 1, 1)); plt.savefig("figures/06_rware_scaling/183_abl_components.png", dpi=130)
