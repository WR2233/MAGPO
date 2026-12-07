"""CoordSum の学習済み方策の行動確率 p(a_i | 状態) を、時間と agent ごとに取り出して npz に保存する(GPU ノードで実行)。

各ステップで、同じ状態・同じ隠れ状態に対して乱数だけを変えて --samples 回行動をサンプリングし、頻度を確率とする。
ネットワークを変更せず全手法で同じ方法になる。Sable / guider は自己回帰なので、出るのは前の agent の選び方を平均した周辺確率。
軌道は、方策から1回サンプリングした行動で進める(評価と同じ確率的方策)。--eval-seed が同じなら、全手法で目標値の列は同じ。

使い方: .venv/bin/python analysis/dump_action_probs.py --method magpo_student --task 3x10-30 --seed 1 --run-root results_fault --out probs.npz
"""
import argparse
import os

import jax
import jax.numpy as jnp
import numpy as np

from eval_fault import METHODS, build_act_fn, make_config


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=sorted(METHODS))
    ap.add_argument("--task", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--run-root", default="results_fault")
    ap.add_argument("--ckpt", default="best", choices=["best", "final"])
    ap.add_argument("--samples", type=int, default=2000)
    ap.add_argument("--eval-seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    m = METHODS[a.method]
    config = make_config(m, "coordsum", a.task, 320)
    ckpt_dir = os.path.abspath(os.path.join(a.run_root, f"coordsum_{m.train_system}_{a.task}_s{a.seed}", "checkpoints"))
    if not os.path.isdir(os.path.join(ckpt_dir, m.model_name, "ckpt")):
        raise SystemExit(f"チェックポイントが無い: {ckpt_dir}")
    act_fn, params, state, env, step = build_act_fn(m, config, ckpt_dir, a.ckpt)
    # 1デバイス分にする
    params, state = jax.tree.map(lambda x: x[0], (params, state))
    n_envs = jax.tree.leaves(state)[0].shape[0]
    n_actions = int(env.action_dim)

    key, reset_key = jax.random.split(jax.random.PRNGKey(a.eval_seed))
    env_state, ts = jax.vmap(env.reset)(jax.random.split(reset_key, n_envs))

    @jax.jit
    def one_step(env_state, ts, state, key):
        key, act_key, sample_key = jax.random.split(key, 3)
        samples = jax.lax.map(
            lambda k: act_fn(params, ts, k, state)[0],
            jax.random.split(sample_key, a.samples),
            batch_size=100,
        )  # (samples, envs, agents)
        probs = jax.nn.one_hot(samples, n_actions).mean(0)  # (envs, agents, actions)
        action, state = act_fn(params, ts, act_key, state)
        target = ts.observation.agents_view[:, 0, 0]
        env_state, ts = jax.vmap(env.step)(env_state, action)
        return env_state, ts, state, key, (probs, target, action, ts.reward[:, 0])

    records = []
    for _ in range(env.time_limit):
        env_state, ts, state, key, rec = one_step(env_state, ts, state, key)
        records.append(jax.device_get(rec))
    probs, target, action, reward = (np.stack(x) for x in zip(*records))  # 先頭の軸が時間
    np.savez_compressed(a.out, probs=probs, target=target, action=action, reward=reward,
                        method=a.method, task=a.task, seed=a.seed, ckpt=a.ckpt, step=step, samples=a.samples)
    print(f"saved {a.out}: probs{probs.shape} mean episode return={reward.sum(0).mean():.1f}")


if __name__ == "__main__":
    main()
