"""停止させる agent の番号で、性能悪化に差があるかを見る図。
各 (seed, 手法, p) で「agent 平均からのずれ」= 正規化 return(agent i)- 正規化 return(agent 平均)を取り、seed 間で平均する。
上段は絶対値(return)のずれ、下段は正規化 return(停止なしで割った比)のずれ。停止なしが弱い手法は比のずれが大きく出るので、並べて読む。
seed 内で agent を比べるので、モデルの強さの違いは打ち消される。誤差棒は seed 間の標準偏差。0 から有意に離れていなければ、agent 番号による差は無い。
使い方: uv run --no-project --with numpy --with matplotlib python analysis/make_fig_fault_agents.py <CSVディレクトリ> --env rware --task tiny-4ag [--ckpt best|final] [--outdir figures]"""
import argparse, csv, glob, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]  # 日本語ラベル用(macOS)

ap = argparse.ArgumentParser()
ap.add_argument("dir"); ap.add_argument("--env", required=True); ap.add_argument("--task", required=True)
ap.add_argument("--ckpt", default="best"); ap.add_argument("--outdir", default="figures/04_with_fault")
ap.add_argument("--num", default="21", help="図の通し番号(figures/ の命名規則 NN_名前.png)")
a = ap.parse_args()

METHODS = [("magpo_student", "MAGPO student"), ("magpo_guider", "MAGPO guider"), ("sable", "Sable"), ("mappo", "MAPPO")]
INK, INK2, GRID, SURF = "#1a1a1a", "#6b6b6b", "#e6e6e6", "#ffffff"
RAMP = ["#9dc8f7", "#519ced", "#1b64be", "#0e3d7e", "#0a2a58", "#071c3b", "#05122a", "#030a18"]  # agent 番号の順序(青の1色相、明→暗)
MARK = "osD^v<>p"

rows = []
for f in glob.glob(os.path.join(a.dir, "*.csv")):
    with open(f, newline="") as fh:
        rows += [r for r in csv.DictReader(fh) if r["env"] == a.env and r["task"] == a.task and r["ckpt"] == a.ckpt]
base = {(r["method"], r["seed"]): float(r["mean"]) for r in rows if r["agent"] == ""}
ratio, absv = {}, {}
for r in rows:
    b = base.get((r["method"], r["seed"]))
    if r["agent"] != "" and b and b > 0:
        ratio[(r["method"], r["seed"], int(r["agent"]), float(r["p"]))] = float(r["mean"]) / b
        absv[(r["method"], r["seed"], int(r["agent"]), float(r["p"]))] = float(r["mean"])
ps = sorted({k[3] for k in ratio}); agents = sorted({k[2] for k in ratio})

def dev(table, m, p):  # agent -> seed ごとの「agent 平均からのずれ」
    seeds = sorted({k[1] for k in table if k[0] == m})
    out = {ag: [] for ag in agents}
    for s in seeds:
        mu = np.mean([table[(m, s, ag, p)] for ag in agents])
        for ag in agents:
            out[ag].append(table[(m, s, ag, p)] - mu)
    return out

fig, axs = plt.subplots(2, 4, figsize=(16, 7.8), facecolor=SURF, sharey="row")
print(f"[{a.env} {a.task} {a.ckpt}] p=1 の agent 間の最大差(max-min)と seed 間 std の平均")
for row, (table, ylabel, unit) in enumerate([(absv, "agent 平均からのずれ(return の絶対値)", "絶対値"), (ratio, "agent 平均からのずれ(正規化 return)", "比")]):
    for ax, (m, lab) in zip(axs[row], METHODS):
        ax.set_facecolor(SURF)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
        for s in ("left", "bottom"): ax.spines[s].set_color(GRID)
        ax.tick_params(colors=INK2, labelsize=8, length=0); ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
        ax.axhline(0, color=INK2, lw=0.8, ls=":")
        if not any(k[0] == m for k in table): ax.set_title(lab + "(データなし)", fontsize=10, loc="left"); continue
        D = {p: dev(table, m, p) for p in ps}
        for i, ag in enumerate(agents):
            mu = np.array([np.mean(D[p][ag]) for p in ps]); sd = np.array([np.std(D[p][ag], ddof=1) if len(D[p][ag]) > 1 else 0 for p in ps])
            x = np.arange(len(ps)) + (i - (len(agents) - 1) / 2) * 0.09
            ax.errorbar(x, mu, yerr=sd, color=RAMP[i % len(RAMP)], marker=MARK[i % len(MARK)], ms=6, mfc=RAMP[i % len(RAMP)], mec=SURF, mew=1.2,
                        lw=1.6, elinewidth=0.9, capsize=2, label=f"agent {ag}")
        ax.set_xticks(range(len(ps))); ax.set_xticklabels([f"{p:g}" for p in ps])
        ax.tick_params(labelleft=ax is axs[row][0])
        if row == 1: ax.set_xlabel("停止の確率 p", fontsize=8, color=INK2)
        ax.set_title(f"{lab}({unit})", fontsize=10, color=INK, loc="left", fontweight="bold")
        p1 = ps[-1]; spread = max(np.mean(D[p1][g]) for g in agents) - min(np.mean(D[p1][g]) for g in agents)
        sdm = np.mean([np.std(D[p1][g], ddof=1) for g in agents if len(D[p1][g]) > 1])
        print(f"  {unit} {lab:14s}: 最大差 {spread:.3f}  / seed 間 std {sdm:.3f}")
    axs[row][0].set_ylabel(ylabel, fontsize=8, color=INK2)
axs[0][0].legend(fontsize=7, frameon=False, loc="best", ncol=2 if len(agents) > 4 else 1)
fig.suptitle(f"{a.env} {a.task} [{a.ckpt}]: どの agent を止めるかで悪化に差はあるか(上: 絶対値、下: 比。0 = agent 平均、誤差棒は seed 間 std)", fontsize=11, color=INK, x=0.01, ha="left")
fig.tight_layout(rect=(0, 0, 1, 0.95))
os.makedirs(a.outdir, exist_ok=True)
out = os.path.join(a.outdir, f"{a.num}_fault_{a.env}_{a.task.replace('-', '_')}_by_agent_{a.ckpt}.png"); fig.savefig(out, dpi=160, facecolor=SURF); print(out)
