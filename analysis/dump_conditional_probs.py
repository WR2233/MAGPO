"""Sable / MAGPO guider の条件付き確率を、状態を固定して取り出す(GPU ノードで実行)。

同じ状態・同じ記憶のまま、ある1ステップの先行 agent の行動だけを 0..A-1 に差し替えて、後続 agent の分布を記録する。
  p1_a0[状態, x, :] = p(a1 | a0=x) / p2_a0[状態, x, :] = p(a2 | a0=x, a1=実際) / p2_a1[状態, y, :] = p(a2 | a0=実際, a1=y)
学習の順伝播を使う(推論と確率が一致することは diagnose_sable_conditioning.py で確認済み)。
使い方: .venv/bin/python analysis/dump_conditional_probs.py --method sable --task 3x30-50 --seed 1 --run-root results/train/fault --out x.npz
"""
import argparse
import os

import jax
import jax.numpy as jnp
import numpy as np

from eval_fault import METHODS, build_act_fn, make_config
from mava.utils import make_env as environments


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["sable", "magpo_guider"])
    ap.add_argument("--task", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--run-root", default="results/train/fault")
    ap.add_argument("--ckpt", default="best", choices=["best", "final"])
    ap.add_argument("--times", type=int, nargs="+", default=[10, 40, 70])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    m = METHODS[a.method]
    config = make_config(m, "coordsum", a.task, 320)
    ckpt_dir = os.path.abspath(os.path.join(a.run_root, f"coordsum_{m.train_system}_{a.task}_s{a.seed}", "checkpoints"))
    if not os.path.isdir(os.path.join(ckpt_dir, m.model_name, "ckpt")):
        raise SystemExit(f"チェックポイントが無い: {ckpt_dir}")
    act_fn, params, state, _, step_no = build_act_fn(m, config, ckpt_dir, a.ckpt)
    params, state = jax.tree.map(lambda x: x[0], (params, state))
    env, _ = environments.make(config=config)
    n_envs = jax.tree.leaves(state)[0].shape[0]
    n_agents, n_act = int(env.num_agents), int(env.action_dim)
    assert n_agents == 3, "3 agent のタスク用"
    T = int(config.system.rollout_length)
    get_actions, train_apply = jax.jit(act_fn.get_actions), jax.jit(act_fn.train_apply)
    step = jax.jit(jax.vmap(env.step))

    key, rk = jax.random.split(jax.random.PRNGKey(0))
    env_state, ts = jax.vmap(env.reset)(jax.random.split(rk, n_envs))
    hs = prev_hs = state["hidden_state"]
    cols = []
    for _ in range(T):
        key, k = jax.random.split(key)
        action, _, _, hs = get_actions(params, ts.observation, hs, k)
        cols.append((ts.observation, action, jnp.repeat(ts.last()[:, None], n_agents, 1)))
        env_state, ts = step(env_state, action)
        hs = jax.tree.map(lambda h: jnp.where(ts.last().reshape((-1,) + (1,) * (h.ndim - 1)), 0, h), hs)
    seq = lambda xs: jax.tree.map(lambda *x: jnp.stack(x, 1).reshape((n_envs, T * n_agents) + x[0].shape[2:]), *xs)
    obs, act, done = (seq([c[i] for c in cols]) for i in range(3))

    def dist_at(mod, pos):
        _, _, _, dist = train_apply(params, obs, mod, prev_hs, done, key)
        return np.asarray(jax.nn.softmax(dist.logits[:, pos], -1))

    out = {k: [] for k in ("p1_a0", "p2_a0", "p2_a1", "action", "target")}
    for t in a.times:
        base = t * n_agents
        p1, p2a, p2b = [], [], []
        for x in range(n_act):
            m0 = act.at[:, base].set(x)
            _, _, _, dist = train_apply(params, obs, m0, prev_hs, done, key)
            pr = np.asarray(jax.nn.softmax(dist.logits[:, base + 1 : base + 3], -1))
            p1.append(pr[:, 0]); p2a.append(pr[:, 1])
            p2b.append(dist_at(act.at[:, base + 1].set(x), base + 2))
        out["p1_a0"].append(np.stack(p1, 1)); out["p2_a0"].append(np.stack(p2a, 1)); out["p2_a1"].append(np.stack(p2b, 1))
        out["action"].append(np.asarray(act[:, base : base + n_agents]))
        out["target"].append(np.asarray(obs.agents_view[:, base, -1]))
    out = {k: np.concatenate(v) for k, v in out.items()}
    np.savez_compressed(a.out, **out, method=a.method, task=a.task, seed=a.seed, step=step_no, run_root=a.run_root)
    print(f"saved {a.out}: 状態数 {len(out['target'])}")


if __name__ == "__main__":
    main()
