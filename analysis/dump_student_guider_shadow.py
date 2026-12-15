"""MAGPO の student と guider を、同じ状態で比べるための取り出し(GPU ノードで実行)。
軌道は student の行動(確率的方策から 1 回サンプル)で進める。各ステップで、同じ状態(観測)に対して
  student: 行動確率 p_s(a | o_i, h_i)
  guider : 行動確率 p_g(a | 全 agent の観測, 記憶)
を、乱数だけを変えて --samples 回サンプリングした頻度として保存する。
注意: guider の記憶(隠れ状態)は、guider 自身がサンプルした行動で更新する(student が実際に選んだ行動ではない)。
      guider の記憶に、実行された行動が入らない近似。観測の列は同じなので、観測側の記憶は正確。
状態(位置・向き・荷・棚・観測・行動マスク・終了)も保存する(dump_action_probs.py --trace と同じキー)。
使い方: .venv/bin/python analysis/dump_student_guider_shadow.py --task tiny-2ag --seed 1 --run-root results/train/fault --out shadow.npz"""
import argparse
import os

import jax
import jax.numpy as jnp
import numpy as np

from eval_fault import METHODS, build_act_fn, make_config


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="rware")
    ap.add_argument("--task", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--run-root", default="results/train/fault")
    ap.add_argument("--ckpt", default="best", choices=["best", "final"])
    ap.add_argument("--samples", type=int, default=200)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--eval-seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    ms, mg = METHODS["magpo_student"], METHODS["magpo_guider"]
    config = make_config(ms, a.env, a.task, 320)
    ckpt_dir = os.path.abspath(os.path.join(a.run_root, f"{a.env}_{ms.train_system}_{a.task}_s{a.seed}", "checkpoints"))
    if not os.path.isdir(os.path.join(ckpt_dir, ms.model_name, "ckpt")):
        raise SystemExit(f"チェックポイントが無い: {ckpt_dir}")
    act_s, par_s, st_s, env, step = build_act_fn(ms, config, ckpt_dir, a.ckpt)
    act_g, par_g, st_g, _, _ = build_act_fn(mg, config, ckpt_dir, a.ckpt)
    par_s, st_s = jax.tree.map(lambda x: x[0], (par_s, st_s))
    par_g, st_g = jax.tree.map(lambda x: x[0], (par_g, st_g))
    n_envs = jax.tree.leaves(st_s)[0].shape[0]
    n_actions = int(env.action_dim)
    key, reset_key = jax.random.split(jax.random.PRNGKey(a.eval_seed))
    env_state, ts = jax.vmap(env.reset)(jax.random.split(reset_key, n_envs))

    def core_state(st):
        while hasattr(st, "env_state"):
            st = st.env_state
        return st

    def trace_of(env_state, ts):
        st = core_state(env_state); ag, sh = st.agents, st.shelves
        return dict(
            agent_x=ag.position.x.astype(jnp.uint8), agent_y=ag.position.y.astype(jnp.uint8), agent_dir=ag.direction.astype(jnp.uint8),
            agent_carry=ag.is_carrying.astype(jnp.uint8), shelf_x=sh.position.x.astype(jnp.uint8), shelf_y=sh.position.y.astype(jnp.uint8),
            shelf_req=sh.is_requested.astype(jnp.uint8), step_count=st.step_count.astype(jnp.int16),
            obs=ts.observation.agents_view.astype(jnp.uint8), mask=ts.observation.action_mask.astype(jnp.uint8))

    def probs_of(act_fn, params, ts, state, key):
        samples = jax.lax.map(lambda k: act_fn(params, ts, k, state)[0], jax.random.split(key, a.samples), batch_size=100)
        return jax.nn.one_hot(samples, n_actions).mean(0)

    @jax.jit
    def one_step(env_state, ts, st_s, st_g, key):
        key, ks, kg, kas, kag = jax.random.split(key, 5)
        p_s = probs_of(act_s, par_s, ts, st_s, ks)
        p_g = probs_of(act_g, par_g, ts, st_g, kg)
        action, st_s = act_s(par_s, ts, kas, st_s)
        _, st_g = act_g(par_g, ts, kag, st_g)            # guider の記憶を、同じ観測の列で進める
        tr = trace_of(env_state, ts)
        env_state, ts = jax.vmap(env.step)(env_state, action)
        tr = {**tr, "done": ts.last(), "discount": ts.discount[:, 0]}
        return env_state, ts, st_s, st_g, key, (p_s, p_g, action, ts.reward[:, 0], tr)

    recs = []
    for _ in range(a.steps or env.time_limit):
        env_state, ts, st_s, st_g, key, rec = one_step(env_state, ts, st_s, st_g, key)
        recs.append(jax.device_get(rec))
    p_s, p_g, action, reward = (np.stack(x) for x in zip(*[r[:4] for r in recs]))
    trace = {f"tr_{k}": np.stack([r[4][k] for r in recs]) for k in recs[0][4]}
    np.savez_compressed(a.out, probs_student=p_s, probs_guider=p_g, action=action, reward=reward,
                        env=a.env, task=a.task, seed=a.seed, ckpt=a.ckpt, step=step, samples=a.samples, **trace)
    print(f"saved {a.out}: probs{p_s.shape} student return={reward.sum(0).mean():.1f}")


if __name__ == "__main__":
    main()
