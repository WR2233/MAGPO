"""experiment_data/params.csv から、CoordSum 用の Hydra override と実行ファイルを出力する。

使い方:  python jobs/coordsum_overrides.py SYSTEM TASK [ENV]   (ENV: coordsum(既定) | rware | smax)
  SYSTEM: magpo | magpoold | ctds | ctdsabl | mappo | happo | sable | mat
  TASK  : 3x10-30 | 3x30-50 | 5x20-80 | 8x15-100
出力:   1行目に実行する python ファイル、2行目以降に1行1個の override。
標準ライブラリのみ使用(計算ノードの .venv でも動く)。

対応づけの仮定(params.csv の列名 -> コードのキー):
  - magpo の delta -> system.clip_gpo
  - magpo / sable / mat は学習率が1つだけ(system.actor_lr)。CoordSum の行では
    その値が critic_lr 列に入っているため、actor_lr が空なら critic_lr を使う
  - mappo / happo は actor_lr と critic_lr の両方を設定する
"""
import csv
import os
import sys

SCRIPTS = {
    "magpo": "mava/systems/gpo/anakin/rec_magpo.py",
    # 旧版: learner の RNN 隠れ状態を更新しない(d2ac38b "fix bugs" の直前の版)
    "magpoold": "mava/systems/gpo/anakin/rec_magpo_prefix.py",
    # CTDS: rec_magpo_prefix.py から二重clip・KLマスクを外したコピー。alpha=0 で学習側のRL補助損失も外す
    "ctds": "mava/systems/gpo/anakin/rec_ctds.py",
    # 損失の要素(guider の制約・student の PPO・student の KL)を切り替えられる版(論文実装の ctds とは別)。切り替えは EXTRA_OVERRIDES で渡す(rec_ctds_abl.py の冒頭を参照)
    "ctdsabl": "mava/systems/gpo/anakin/rec_ctds_abl.py",
    "mappo": "mava/systems/ppo/anakin/rec_mappo.py",
    "happo": "mava/systems/ppo/anakin/rec_happo.py",
    "sable": "mava/systems/sable/anakin/rec_sable.py",
    "mat": "mava/systems/mat/anakin/mat.py",
}
CSV_NAME = {"magpoold": "magpo", "ctds": "magpo", "ctdsabl": "magpo"}  # params.csv 上の手法名
# rware / smax の params.csv には magpo と happo の行しかない。mappo / sable の行が無いときは次の行で代用する
#   mappo <- happo(探索空間が同じ)、sable <- magpo(ネットワーク・学習率・エポック等。alpha/delta は使わない)
FALLBACK_NAME = {"mappo": "happo", "sable": "magpo"}
# params.csv に行が無い派生タスク(request_queue_size や agent 数だけを変えた yaml)は、密度・地図・agent 数の実験では
# すべて medium-4ag の行に統一する(タスク間・実験間で、ネットワークの大きさなどの設定を揃えるため)
ALIAS = {t: "medium-4ag" for t in (
    "large-4ag-q1", "large-4ag-q4", "large-4ag-q6", "large-4ag-q16",
    "tiny-4ag-q1", "small-4ag-q2", "medium-2ag-q4", "medium-8ag-q4",
    "tiny-4ag-q4", "small-4ag-q4", "xlarge-4ag-q4",   # 面積だけを変える対照(要求 4・agent 4 固定)
    "medium-8ag-q4-s2",                               # 観測範囲だけを 2(5×5)にした対照(medium-8ag-q4 と同じ行)
    "medium-8ag-q4-s3",                               # 同・3(7×7)
)}
ALIAS["tiny-4ag-s2"] = "tiny-4ag"   # 観測範囲だけを 2 にした対照は、元の tiny-4ag の行を使う
ALIAS["tiny-4ag-s3"] = "tiny-4ag"   # 観測範囲 3(7×7)の対照
TASK_TO_CSV = {"3x10-30": "3x10", "3x30-50": "3x30", "5x20-80": "5x20", "8x15-100": "8x15"}
CSV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiment_data", "params.csv")


def load_row(system, task, env="coordsum"):
    csv_task = TASK_TO_CSV[task] if env == "coordsum" else ALIAS.get(task, task)
    allrows = list(csv.DictReader(open(CSV_PATH)))

    def pick(name):
        return [r for r in allrows if r["system_name"] == name and r["env_name"] == env and r["task"] == csv_task]

    rows = pick(CSV_NAME.get(system, system))
    if not rows and env != "coordsum" and system in FALLBACK_NAME:
        rows = pick(FALLBACK_NAME[system])
        print(f"# params.csv に {system}/{env}/{task} の行が無いので {FALLBACK_NAME[system]} の行を使用", file=sys.stderr)
    if len(rows) != 1:
        sys.exit(f"params.csv: {system}/{env}/{task} に一致する行が {len(rows)} 件")
    return {k: (v or "").strip() for k, v in rows[0].items()}


def build(system, task, env="coordsum"):
    r = load_row(system, task, env)
    out = []

    def add(key, col):
        if r.get(col):
            out.append(f"{key}={r[col]}")

    add("arch.num_envs", "num_envs")
    add("system.num_updates", "num_updates")
    add("arch.num_evaluation", "num_evaluation")
    for k in ("ppo_epochs", "num_minibatches", "clip_eps", "ent_coef", "max_grad_norm"):
        add(f"system.{k}", k)

    if system in ("mappo", "happo"):
        add("system.actor_lr", "actor_lr")
        add("system.critic_lr", "critic_lr")
        add("system.recurrent_chunk_size", "recurrent_chunk_size")
    else:
        lr = r.get("actor_lr") or r.get("critic_lr")
        if lr:
            out.append(f"system.actor_lr={lr}")

    if system in ("magpo", "magpoold", "ctdsabl"):
        add("system.alpha", "alpha")
        add("system.clip_gpo", "delta")
    if system == "ctds":
        out.append("system.alpha=0")  # clip_gpo は CTDS では使わない
    if system in ("magpo", "magpoold", "ctds", "sable", "ctdsabl"):
        add("network.net_config.embed_dim", "n_embd")
        add("network.net_config.n_block", "n_block")
        add("network.net_config.n_head", "n_head")
        add("network.memory_config.decay_scaling_factor", "decay_scaling_factor")
    if system == "mat":
        add("network.embed_dim", "n_embd")
        add("network.n_block", "n_block")
        add("network.n_head", "n_head")
    return SCRIPTS[system], out


if __name__ == "__main__":
    env = sys.argv[3] if len(sys.argv) > 3 else "coordsum"
    if len(sys.argv) not in (3, 4) or sys.argv[1] not in SCRIPTS or (env == "coordsum" and sys.argv[2] not in TASK_TO_CSV):
        sys.exit(__doc__)
    script, overrides = build(sys.argv[1], sys.argv[2], env)
    print(script)
    print("\n".join(overrides))
