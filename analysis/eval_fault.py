"""学習済みモデルに対する、推論時の単一 agent 停止の評価。

各ステップで確率 p で agent i の行動を 0 に置き換え(他の agent は停止を知らない)、episode return を測る。
故障の注入は mava/utils/fault.py(手法・環境に依存しない)。ここは「手法ごとの復元」と「掃引」だけを持つ。

使い方(リポジトリのルートで):
  .venv/bin/python analysis/eval_fault.py --method magpo_student --task 3x10-30 --seed 1 \
      --run-root results --agents all --ps 0,0.1,0.25,0.5,1 --out analysis/data/fault_coordsum.csv

前提: 学習時に SAVE_CKPT=1 で保存してあること(最良点と最終点の両方が残る)(jobs/wisteria_coordsum.sh)。
      <run-root>/<env>_<system>_<task>_s<seed>/checkpoints/<model_name>/ckpt/<step>(最良点と最終点の両方が残る)

拡張: 手法を足すときは METHODS に1行、環境を足すときは ENVS に1行(停止時の行動など)を足す。
"""
import argparse
import csv
import importlib
import itertools
import os
import random
import sys
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple

import flax
import jax
import jax.numpy as jnp
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "jobs"))
import coordsum_overrides  # noqa: E402  (jobs/ にあるハイパーパラメータ生成。学習時と同じ値を使うため)

from mava.evaluator import get_eval_fn, get_num_eval_envs, make_rec_eval_act_fn  # noqa: E402
from mava.networks import ScannedRNN  # noqa: E402
from mava.networks.utils.sable import get_init_hidden_state  # noqa: E402
from mava.utils import make_env as environments  # noqa: E402
from mava.utils.checkpointing import Checkpointer  # noqa: E402
from mava.utils.config import check_total_timesteps  # noqa: E402
from mava.utils.fault import with_agent_fault  # noqa: E402


@dataclass
class Method:
    train_system: str  # jobs/coordsum_overrides.py の手法名(= どの学習 run のチェックポイントを使うか)
    config_name: str  # mava/configs/default/ の設定名
    model_name: str  # チェックポイントのディレクトリ名(= logger.system_name)
    global_state: bool = False  # environments.make の add_global_state
    kind: str = "rnn"  # rnn: 分散 RNN actor / sable: 集中 Sable(guider を含む)


# 手法の追加はここに1行。
METHODS: Dict[str, Method] = {
    "magpo_student": Method("magpoold", "rec_magpo", "rec_magpo", kind="rnn"),
    "magpo_guider": Method("magpoold", "rec_magpo", "rec_magpo", kind="sable"),
    "sable": Method("sable", "rec_sable", "rec_sable", kind="sable"),
    "mappo": Method("mappo", "rec_mappo", "rec_mappo", global_state=True, kind="rnn"),
}
MODULES = {
    "magpoold": "mava.systems.gpo.anakin.rec_magpo_prefix",
    "sable": "mava.systems.sable.anakin.rec_sable",
    "mappo": "mava.systems.ppo.anakin.rec_mappo",
}

# 環境ごとの設定。stop_action=None は 0。no-op が別の値の環境はここで上書きする。
ENVS: Dict[str, Dict[str, Any]] = {
    "coordsum": {"stop_action": None},  # 0 = 全員の和への寄与ゼロ
    "rware": {"stop_action": 0},  # 0 = NOOP(何もしない)
    # SMAX: 0 は「北へ移動」。4 が stop(死んだユニットも常にこれだけ選べる = 置き換えても変化なし)
    "smax": {"stop_action": 4, "scenario_key": "env.scenario.task_name"},
}


def make_config(
    method: Method, env_name: str, task: str, episodes: int, extra: Optional[list] = None
) -> DictConfig:
    """学習時と同じハイパーパラメータで設定を組む(ネットワークの形を合わせるため)。"""
    _, ov = coordsum_overrides.build(method.train_system, task, env_name)
    scenario = f"{ENVS[env_name].get('scenario_key', 'env/scenario')}={task}"  # SMAX だけ指定のキーが違う
    overrides = [f"env={env_name}", scenario, *ov]
    overrides += [f"arch.num_absolute_metric_eval_episodes={episodes}", "system.total_timesteps=null"]
    overrides += extra or []  # 学習時に変えた設定(最小テストなど)を合わせるための追加 override
    with initialize_config_dir(
        config_dir=os.path.join(ROOT, "mava", "configs", "default"), version_base="1.2"
    ):
        cfg = compose(config_name=f"{method.config_name}.yaml", overrides=overrides)
    OmegaConf.set_struct(cfg, False)
    cfg.logger.system_name = method.model_name
    return cfg


def build_act_fn(
    method: Method, config: DictConfig, ckpt_dir: str, which: str
) -> Tuple[Callable, Any, Any, Any, int]:
    """チェックポイントを復元して (act_fn, 複製した params, 初期 actor_state, eval_env, 使った step) を返す。

    which: "best"(学習中の評価で return 最良の点) か "final"(最終評価の点)。
    """
    mod = importlib.import_module(MODULES[method.train_system])
    env, eval_env = environments.make(config=config, add_global_state=method.global_state)
    k = jax.random.PRNGKey(0)
    ks = jax.random.split(k, 4)

    # run_experiment と同じ前処理(learner_setup が参照する値を揃える)
    config = check_total_timesteps(config)
    config.system.num_updates_per_eval = config.system.num_updates // config.arch.num_evaluation

    extra = {}
    if method.train_system == "magpoold":
        learn, net, ls, guider_fn = mod.learner_setup(
            env, (ks[0], ks[1], ks[2]), config, return_guider_fn=True
        )
        extra["guider_fn"] = guider_fn
    elif method.train_system == "sable":
        learn, net, ls = mod.learner_setup(env, (ks[0], ks[1]), config)
    else:  # mappo
        learn, net, ls = mod.learner_setup(env, (ks[0], ks[1], ks[2]), config)

    ckpt = Checkpointer(
        model_name=config.logger.system_name, rel_dir=ckpt_dir, checkpoint_uid="ckpt"
    )
    steps = sorted(ckpt._manager.all_steps())
    if which == "best":
        step = ckpt._manager.best_step()
    else:
        # 最終点が残っているか確かめる(keep_period で残す設定。jobs/final_step.py と同じ式)
        expected = (
            jax.device_count() * (config.system.num_updates // config.arch.num_evaluation)
            * config.system.rollout_length * config.system.update_batch_size
            * config.arch.num_envs * config.arch.num_evaluation
        )
        if expected not in steps:
            sys.exit(f"最終点(step {expected})が無い。保存済みの step: {steps}")
        step = expected
    print(f"checkpoint step={step} ({which}; 保存済み: {steps})", flush=True)
    restored, _ = ckpt.restore_params(
        input_params=jax.tree.map(lambda x: x[0, 0], ls.params), timestep=step
    )
    rep = lambda x: flax.jax_utils.replicate(x, devices=jax.devices())

    n_devices = jax.device_count()
    eval_batch = get_num_eval_envs(config, absolute_metric=True)
    n_agents = config.system.num_agents

    if method.kind == "rnn":
        act_fn = make_rec_eval_act_fn(net.apply, config)
        params = rep(restored.actor_params)
        state = {
            "hidden_state": ScannedRNN.initialize_carry(
                (n_devices, eval_batch, n_agents), config.network.hidden_state_dim
            )
        }
    else:
        sable_fn = extra["guider_fn"] if method.train_system == "magpoold" else net
        params = rep(restored.guider_params if method.train_system == "magpoold" else restored)

        def act_fn(p, timestep, key, actor_state):  # rec_sable.py の eval_act_fn と同じ
            out, _, _, hs = sable_fn(p, timestep.observation, actor_state["hidden_state"], key)
            return out, {"hidden_state": hs}

        act_fn.get_actions = sable_fn  # 診断用: 推論の関数と
        act_fn.train_apply = sable_fn.func  # 学習の順伝播(sable_network.apply)
        hs = get_init_hidden_state(config.network.net_config, eval_batch)
        state = {"hidden_state": rep(hs)}
    return act_fn, params, state, eval_env, step


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=sorted(METHODS))
    ap.add_argument("--env", default="coordsum", choices=sorted(ENVS))
    ap.add_argument("--task", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--run-root", default="results")
    ap.add_argument("--agents", default="all", help="all か、カンマ区切りの agent 添字")
    ap.add_argument("--ps", default="0,0.1,0.25,0.5,1")
    ap.add_argument("--episodes", type=int, default=320)
    ap.add_argument("--ks", type=int, nargs="+", default=None,
                    help="同時に止める台数(複数可)。指定すると agent の組を掃引する(--agents は無視)。例: --ks 1 2 3")
    ap.add_argument("--max-sets", type=int, default=10, help="--ks で、組の数がこれを超える k は固定乱数で抜き出す")
    ap.add_argument("--together", action="store_true", help="k 台がそろって止まる(既定は各自独立に確率 p)")
    ap.add_argument("--eval-seed", type=int, default=0)
    ap.add_argument("--ckpt", default="best", choices=["best", "final"],
                    help="best: 学習中の評価で return 最良の点 / final: 最終評価の点(どちらも SAVE_CKPT=1 で残る)")
    ap.add_argument("--override", action="append", default=[],
                    help="学習時に上書きした Hydra 設定を合わせる(複数可)。例: --override system.num_updates=4")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    m = METHODS[a.method]
    config = make_config(m, a.env, a.task, a.episodes, a.override)
    run = f"{a.env}_{m.train_system}_{a.task}_s{a.seed}"
    ckpt_dir = os.path.abspath(os.path.join(a.run_root, run, "checkpoints"))
    final = os.path.join(ckpt_dir, m.model_name, "ckpt")
    if not os.path.isdir(final):  # Checkpointer は無いパスを黙って作るので、先に確かめる
        sys.exit(f"チェックポイントが無い: {final}")

    act_fn, params, state, eval_env, step = build_act_fn(m, config, ckpt_dir, a.ckpt)
    n_agents = config.system.num_agents
    agents = list(range(n_agents)) if a.agents == "all" else [int(x) for x in a.agents.split(",")]
    ps = [float(x) for x in a.ps.split(",")]
    stop_action = ENVS[a.env]["stop_action"]

    # 条件間で同じ評価キー(= 同じ初期状態・同じ target 列)を使う: 条件差の分散が小さくなる
    eval_keys = jax.random.split(jax.random.PRNGKey(a.eval_seed), jax.device_count())

    rows = []
    if a.ks is None:
        targets = [(i,) for i in agents]
    else:
        targets = []
        for k in a.ks:
            sets = list(itertools.combinations(range(n_agents), k))
            if len(sets) > a.max_sets:  # 手法・seed によらず同じ組になるように固定する
                sets = sorted(random.Random(k).sample(sets, a.max_sets))
            targets += sets
    conds = [((), 0.0)] + [(g, p) for g in targets for p in ps if p > 0]
    for group, p in conds:
        agent = "+".join(map(str, group))
        t0 = time.time()
        faulty = with_agent_fault(act_fn, group, p, stop_action, together=a.together)
        evaluator = get_eval_fn(eval_env, faulty, config, absolute_metric=True)
        res = jax.block_until_ready(evaluator(params, eval_keys, state))
        ret = jnp.asarray(res["episode_return"]).reshape(-1)
        # 勝敗を返す環境(SMAX)だけ勝率(%)も記録する。それ以外は空欄
        won = res.get("won_episode") if hasattr(res, "get") else None
        win_rate = "" if won is None else float(jnp.asarray(won, dtype=jnp.float32).mean() * 100)
        row = {
            "method": a.method, "env": a.env, "task": a.task, "seed": a.seed,
            "ckpt": a.ckpt, "step": step, "agent": agent, "p": p, "n_episodes": int(ret.size),
            "mean": float(ret.mean()), "std": float(ret.std()),
            "sem": float(ret.std() / jnp.sqrt(ret.size)), "win_rate": win_rate,
        }
        if a.ks is not None:
            row["k"] = len(group)
            row["together"] = int(a.together)
        rows.append(row)
        print(f"{a.method} agent={row['agent']!s:>2} p={p:<5} return={row['mean']:.2f} "
              f"± {row['sem']:.2f} win={row['win_rate']} ({time.time() - t0:.1f}s)", flush=True)

    new = not os.path.exists(a.out)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        if new:
            w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
