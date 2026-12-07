"""推論時の単一 agent 停止の評価結果(eval_fault.py の CSV)を集計する。

使い方(リポジトリのルートで):
  uv run --no-project --with numpy python analysis/fault_summary.py <CSV のあるディレクトリ> \
      [--ckpt best|final|all] [--out analysis/data/fault_summary.csv]

指標: 正規化 return = 停止あり return / 停止なし(p=0)return。同じ seed・同じモデルの p=0 で割る。
seed 間の平均と標準偏差を出す(seed が 1 つなら std は空)。基準が 0 以下の seed は比が不安定なので除く。

出力:
  1. 長い形の CSV(env, task, method, ckpt, agent, p, n_seeds, ratio_mean, ratio_std, return_mean, baseline_mean)
  2. 画面に、(env, task, ckpt)ごとの表: 手法 × 停止する agent の行、p の列
  3. 画面に、p=1(完全停止)で最も効く agent と、その比(手法間の比較用)
"""
import argparse
import csv
import glob
import os
from collections import defaultdict

import numpy as np


def load(dirpath):
    rows = []
    for f in sorted(glob.glob(os.path.join(dirpath, "*.csv"))):
        with open(f, newline="") as fh:
            rows += list(csv.DictReader(fh))
    return rows


def summarize(rows, ckpt_filter):
    # (env, task, method, ckpt, seed) -> 基準 return(agent が空の行 = p=0)
    base = {}
    for r in rows:
        if r["agent"] == "":
            base[(r["env"], r["task"], r["method"], r["ckpt"], r["seed"])] = float(r["mean"])

    cell = defaultdict(list)  # (env, task, method, ckpt, agent, p) -> [(ratio, return, baseline), ...] seed ごと
    for r in rows:
        if r["agent"] == "" or (ckpt_filter != "all" and r["ckpt"] != ckpt_filter):
            continue
        k = (r["env"], r["task"], r["method"], r["ckpt"], r["seed"])
        b = base.get(k)
        if b is None or b <= 0:  # 基準が無い、または 0 以下なら比が定義できない
            continue
        cell[(r["env"], r["task"], r["method"], r["ckpt"], int(r["agent"]), float(r["p"]))].append(
            (float(r["mean"]) / b, float(r["mean"]), b)
        )

    out = []
    for key, vals in sorted(cell.items()):
        ratios = np.array([v[0] for v in vals])
        out.append({
            "env": key[0], "task": key[1], "method": key[2], "ckpt": key[3], "agent": key[4], "p": key[5],
            "n_seeds": len(vals), "ratio_mean": float(ratios.mean()),
            "ratio_std": float(ratios.std(ddof=1)) if len(vals) > 1 else "",
            "return_mean": float(np.mean([v[1] for v in vals])),
            "baseline_mean": float(np.mean([v[2] for v in vals])),
        })
    return out


def fmt(r):
    s = f"{r['ratio_mean']:.2f}"
    return s + (f"±{r['ratio_std']:.2f}" if r["ratio_std"] != "" else "")


def print_tables(out):
    groups = defaultdict(list)
    for r in out:
        groups[(r["env"], r["task"], r["ckpt"])].append(r)
    for (env, task, ckpt), rs in groups.items():
        ps = sorted({r["p"] for r in rs})
        methods = sorted({r["method"] for r in rs})
        ns = sorted({r["n_seeds"] for r in rs})
        print(f"\n## {env} {task} [{ckpt}]  正規化 return(停止あり/なし)  seed 数={ns}")
        print(f"{'method':14s} {'agent':>5s}  " + "  ".join(f"p={p:<9g}" for p in ps))
        for m in methods:
            for a in sorted({r["agent"] for r in rs if r["method"] == m}):
                cells = {r["p"]: r for r in rs if r["method"] == m and r["agent"] == a}
                print(f"{m:14s} {a:>5d}  " + "  ".join(f"{fmt(cells[p]) if p in cells else '-':<11s}" for p in ps))
        pmax = max(ps)
        print(f"-- p={pmax:g} で最も効く agent(比が最小):")
        for m in methods:
            at_p = [r for r in rs if r["method"] == m and r["p"] == pmax]
            if at_p:
                w = min(at_p, key=lambda r: r["ratio_mean"])
                print(f"   {m:14s} agent {w['agent']}: {fmt(w)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--ckpt", default="all", choices=["best", "final", "all"])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rows = load(a.dir)
    if not rows:
        raise SystemExit(f"CSV が無い: {a.dir}")
    out = summarize(rows, a.ckpt)
    print_tables(out)
    if a.out and out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(out[0]))
            w.writeheader()
            w.writerows(out)
        print(f"\n-> {a.out}")


if __name__ == "__main__":
    main()
