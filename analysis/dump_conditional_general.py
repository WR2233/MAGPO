"""Sable / MAGPO guider が、同じステップの「前の agent の行動」に反応するかを、任意の環境・agent 数で取り出す(GPU ノードで実行)。

同じ状態・同じ記憶のまま、先行 agent i の行動だけを 0..A-1 に差し替え、後続の全 agent j>i の行動分布を記録する。
  p[状態, i, x, j, :] = p(a_j | a_i = x, 他の先行行動は実際のまま)   (j <= i は未使用 = 0)
  legal[状態, i, x]   = その状態で agent i が x を選べるか(行動マスク。選べない x は集計から外す)
  p_actual[状態, j, :] = 差し替え前(実際の行動列)の p(a_j | 先行は実際)
  action[状態, n], step_t[状態](どの時刻の状態か)
学習の順伝播を使う(推論と確率が一致することは diagnose_sable_conditioning.py で確認済み)。
3 agent・CoordSum 専用の dump_conditional_probs.py を、環境と agent 数に依らないよう一般化したもの。
使い方: .venv/bin/python analysis/dump_conditional_general.py --method sable --env rware --task large-4ag --seed 1 --run-root results/train/x2_rware --out x.npz
"""
import argparse
import os

import jax
import jax.numpy as jnp
import numpy as np

from eval_fault import ENVS, METHODS, build_act_fn, make_config
from mava.utils import make_env as environments


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["sable", "magpo_guider"])
    ap.add_argument("--env", default="coordsum", choices=sorted(ENVS))
    ap.add_argument("--task", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--run-root", default="results/train/fault")
    ap.add_argument("--ckpt", default="best", choices=["best", "final"])
    ap.add_argument("--times", type=int, nargs="+", default=None, help="差し替える時刻(既定は rollout 長の 1/6, 1/2, 5/6)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    m = METHODS[a.method]
    config = make_config(m, a.env, a.task, 320)
    ckpt_dir = os.path.abspath(os.path.join(a.run_root, f"{a.env}_{m.train_system}_{a.task}_s{a.seed}", "checkpoints"))
    if not os.path.isdir(os.path.join(ckpt_dir, m.model_name, "ckpt")):
        raise SystemExit(f"チェックポイントが無い: {ckpt_dir}")
    act_fn, params, state, _, step_no = build_act_fn(m, config, ckpt_dir, a.ckpt)
    params, state = jax.tree.map(lambda x: x[0], (params, state))
    env, _ = environments.make(config=config)
    n_envs = jax.tree.leaves(state)[0].shape[0]
    n_agents, n_act = int(env.num_agents), int(env.action_dim)
    T = int(config.system.rollout_length)
    times = a.times or [T // 6, T // 2, 5 * T // 6]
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
    has_mask = hasattr(obs, "action_mask")

    def dists(mod):  # (envs, T*n, A) の確率(行動マスク済みのロジットの softmax)
        _, _, _, dist = train_apply(params, obs, mod, prev_hs, done, key)
        return np.asarray(jax.nn.softmax(dist.logits, -1))

    out = {k: [] for k in ("p", "legal", "p_actual", "action", "step_t")}
    for t in times:
        base = t * n_agents
        p = np.zeros((n_envs, n_agents, n_act, n_agents, n_act), np.float32)
        legal = np.ones((n_envs, n_agents, n_act), bool)
        for i in range(n_agents - 1):
            if has_mask:
                legal[:, i] = np.asarray(obs.action_mask[:, base + i]).astype(bool)
            for x in range(n_act):
                pr = dists(act.at[:, base + i].set(x))
                p[:, i, x, i + 1 :] = pr[:, base + i + 1 : base + n_agents]
        out["p"].append(p); out["legal"].append(legal)
        out["p_actual"].append(dists(act)[:, base : base + n_agents])
        out["action"].append(np.asarray(act[:, base : base + n_agents]))
        out["step_t"].append(np.full(n_envs, t))
    out = {k: np.concatenate(v) for k, v in out.items()}
    np.savez_compressed(a.out, **out, method=a.method, env=a.env, task=a.task, seed=a.seed, step=step_no, run_root=a.run_root)
    print(f"saved {a.out}: 状態数 {len(out['action'])}, agent {n_agents}, 行動 {n_act}, 時刻 {times}")


if __name__ == "__main__":
    main()
