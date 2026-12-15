"""手法 × タスクごとのモデルのパラメータ数を数える(チェックポイントは復元せず、初期化したネットワークの形から数える)。
使い方: .venv/bin/python analysis/count_params.py [--tasks coordsum:3x10-30 rware:large-4ag ...]  (CPU で動く)"""
import argparse, importlib, sys
import jax, numpy as np
from eval_fault import METHODS, MODULES, make_config
from mava.utils import make_env as environments
from mava.utils.config import check_total_timesteps

def n(tree): return int(sum(np.prod(x.shape[2:]) if x.ndim > 2 else x.size for x in jax.tree.leaves(tree)))  # 先頭 2 軸(device, update_batch)は複製

ap = argparse.ArgumentParser(); ap.add_argument("--tasks", nargs="+", default=["coordsum:3x10-30", "coordsum:3x30-50", "coordsum:5x20-80", "coordsum:8x15-100", "rware:tiny-4ag", "rware:large-4ag", "rware:large-8ag"])
a = ap.parse_args()
print("task | magpo guider(Sable 型) | magpo student(RNN) | Sable | MAPPO actor | MAPPO critic | obs次元 | 行動数")
for tk in a.tasks:
    env_name, task = tk.split(":"); row = {}
    for name, key in [("magpo_guider", "magpo"), ("sable", "sable"), ("mappo", "mappo")]:
        m = METHODS[name]; config = make_config(m, env_name, task, 8, extra=["arch.num_envs=2"])
        mod = importlib.import_module(MODULES[m.train_system]); env, _ = environments.make(config=config, add_global_state=m.global_state)
        config = check_total_timesteps(config); config.system.num_updates_per_eval = config.system.num_updates // config.arch.num_evaluation
        ks = jax.random.split(jax.random.PRNGKey(0), 4)
        if m.train_system == "magpoold": _, _, ls, _ = mod.learner_setup(env, (ks[0], ks[1], ks[2]), config, return_guider_fn=True); row["magpo"] = (n(ls.params.guider_params), n(ls.params.actor_params))
        elif m.train_system == "sable": _, _, ls = mod.learner_setup(env, (ks[0], ks[1]), config); row["sable"] = n(ls.params)
        else: _, _, ls = mod.learner_setup(env, (ks[0], ks[1], ks[2]), config); row["mappo"] = (n(ls.params.actor_params), n(ls.params.critic_params))
    obs = env.observation_spec.agents_view.shape; print(f"{tk:22s} {row['magpo'][0]:>10,d} {row['magpo'][1]:>10,d} {row['sable']:>10,d} {row['mappo'][0]:>10,d} {row['mappo'][1]:>10,d}  {obs}  {int(env.action_dim)}", flush=True)
