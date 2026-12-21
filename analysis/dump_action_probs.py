"""CoordSum の学習済み方策の行動確率 p(a_i | 状態) を、時間と agent ごとに取り出して npz に保存する(GPU ノードで実行)。

各ステップで、同じ状態・同じ隠れ状態に対して乱数だけを変えて --samples 回行動をサンプリングし、頻度を確率とする。
ネットワークを変更せず全手法で同じ方法になる。Sable / guider は自己回帰なので、出るのは前の agent の選び方を平均した周辺確率。
3 agent のタスクでは、同じサンプルから同時分布も数える: joint[目標値, a0, a1, a2](同じ目標値の状態をまとめた回数)と、
match[時間, env](その状態で 行動の和 = 目標値 となる確率)。
軌道は、方策から1回サンプリングした行動で進める(評価と同じ確率的方策)。--eval-seed が同じなら、全手法で目標値の列は同じ。

--trace を付けると、RWARE の状態(agent の位置・向き・荷、棚の位置・要求、観測そのもの、行動マスク、エピソード終了)も保存する
(各ステップで「行動を選ぶ直前の状態」。終了は、そのステップの行動で終わったか = done)。

CoordSum 以外(--env rware など)では、目標値(target)・行動の和の一致(match)・同時分布は意味が無いので 0 で埋める(probs / action / reward は有効)。

使い方: .venv/bin/python analysis/dump_action_probs.py --method magpo_student --task 3x10-30 --seed 1 --run-root results/train/fault --out probs.npz
"""
import argparse
import os

import jax
import jax.numpy as jnp
import numpy as np

from eval_fault import ENVS, METHODS, build_act_fn, make_config


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=sorted(METHODS))
    ap.add_argument("--env", default="coordsum", choices=sorted(ENVS))
    ap.add_argument("--task", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--run-root", default="results/train/fault")
    ap.add_argument("--ckpt", default="best", choices=["best", "final"])
    ap.add_argument("--samples", type=int, default=2000)
    ap.add_argument("--steps", type=int, default=None, help="記録するステップ数(既定は環境の時間制限)")
    ap.add_argument("--eval-seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=320, help="並列に回す環境の数(既定 320)")
    ap.add_argument("--trace", action="store_true", help="RWARE の状態・観測・終了フラグも保存する")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    m = METHODS[a.method]
    config = make_config(m, a.env, a.task, a.episodes)
    ckpt_dir = os.path.abspath(os.path.join(a.run_root, f"{a.env}_{m.train_system}_{a.task}_s{a.seed}", "checkpoints"))
    if not os.path.isdir(os.path.join(ckpt_dir, m.model_name, "ckpt")):
        raise SystemExit(f"チェックポイントが無い: {ckpt_dir}")
    act_fn, params, state, env, step = build_act_fn(m, config, ckpt_dir, a.ckpt)
    # 1デバイス分にする
    params, state = jax.tree.map(lambda x: x[0], (params, state))
    n_envs = jax.tree.leaves(state)[0].shape[0]
    n_actions = int(env.action_dim)

    key, reset_key = jax.random.split(jax.random.PRNGKey(a.eval_seed))
    env_state, ts = jax.vmap(env.reset)(jax.random.split(reset_key, n_envs))

    n_agents = int(config.system.num_agents)
    max_target = 256  # 目標値の上限(保存前に使った範囲に切り詰める)
    joint_shape = (max_target,) + (n_actions,) * n_agents if (n_agents == 3 and a.env == "coordsum") else (1,)
    joint = jnp.zeros(int(np.prod(joint_shape)), jnp.int32)

    def core_state(st):  # ラッパーの状態を剥がして Jumanji の State にする
        while hasattr(st, "env_state"):
            st = st.env_state
        return st

    def trace_of(env_state, ts):
        st = core_state(env_state)
        ag, sh = st.agents, st.shelves
        return dict(
            agent_x=ag.position.x.astype(jnp.uint8), agent_y=ag.position.y.astype(jnp.uint8), agent_dir=ag.direction.astype(jnp.uint8),
            agent_carry=ag.is_carrying.astype(jnp.uint8), shelf_x=sh.position.x.astype(jnp.uint8), shelf_y=sh.position.y.astype(jnp.uint8),
            shelf_req=sh.is_requested.astype(jnp.uint8), step_count=st.step_count.astype(jnp.int16),
            obs=ts.observation.agents_view.astype(jnp.uint8), mask=ts.observation.action_mask.astype(jnp.uint8))

    @jax.jit
    def one_step(env_state, ts, state, key, joint):
        key, act_key, sample_key = jax.random.split(key, 3)
        samples = jax.lax.map(
            lambda k: act_fn(params, ts, k, state)[0],
            jax.random.split(sample_key, a.samples),
            batch_size=100,
        )  # (samples, envs, agents)
        probs = jax.nn.one_hot(samples, n_actions).mean(0)  # (envs, agents, actions)
        action, state = act_fn(params, ts, act_key, state)
        if a.env == "coordsum":
            target = ts.observation.agents_view[:, 0, -1]  # 先頭は agent 番号の one-hot、末尾が目標値
            match = (samples.sum(-1) == target).mean(0)  # (envs,)
        else:  # 目標値・和の規則が無い環境
            target = jnp.zeros(n_envs, jnp.int32)
            match = jnp.zeros(n_envs)
        if n_agents == 3 and a.env == "coordsum":
            idx = jnp.broadcast_to(target, samples.shape[:2])
            for i in range(n_agents):
                idx = idx * n_actions + samples[..., i]
            joint = joint.at[idx.reshape(-1)].add(1)
        tr = trace_of(env_state, ts) if a.trace else {}
        env_state, ts = jax.vmap(env.step)(env_state, action)
        tr = {**tr, "done": ts.last(), "discount": ts.discount[:, 0]} if a.trace else {}
        return env_state, ts, state, key, joint, (probs, target, action, ts.reward[:, 0], match, tr)

    records = []
    for _ in range(a.steps or env.time_limit):
        env_state, ts, state, key, joint, rec = one_step(env_state, ts, state, key, joint)
        records.append(jax.device_get(rec))
    probs, target, action, reward, match = (np.stack(x) for x in zip(*[r[:5] for r in records]))  # 先頭の軸が時間
    trace = {f"tr_{k}": np.stack([r[5][k] for r in records]) for k in (records[0][5] if a.trace else {})}
    joint = np.asarray(joint).reshape(joint_shape)
    if n_agents == 3 and a.env == "coordsum":
        joint = joint[: int(target.max()) + 1]
        assert joint.sum() == target.size * a.samples, "同時分布の数え漏れ"
    np.savez_compressed(a.out, probs=probs, target=target, action=action, reward=reward, match=match, joint=joint,
                        method=a.method, env=a.env, task=a.task, seed=a.seed, ckpt=a.ckpt, step=step, samples=a.samples, **trace)
    print(f"saved {a.out}: probs{probs.shape} mean episode return={reward.sum(0).mean():.1f}")


if __name__ == "__main__":
    main()
