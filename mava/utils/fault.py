"""推論時の agent 停止(故障)を注入するラッパ。手法・環境に依存しない。

`mava.evaluator.get_eval_fn` は `act_fn(params, timestep, key, actor_state) -> (action, actor_state)`
を受け取る。この act_fn を包み、行動を作った後で、指定した agent の行動を停止時の行動に置き換える。
手法ごとの act_fn の違い(RNN / Sable / MAT など)は、行動を出した後には関係ないので吸収できる。

停止の定義(主設定): 各ステップで確率 p で、agent `agent_id` の行動を `stop_action` に置き換える。
`agent_id` に複数の添字を渡すと k 台の同時故障になり、既定では各 agent が独立に確率 p で止まる(together=True なら全員そろって止まる)。
`stop_action` が None なら 0(離散なら index 0、連続なら 0.0)。他の agent は停止を知らない(通知なし)。
"""
from typing import Any, Callable, Optional, Sequence, Tuple, Union

import chex
import jax
import jax.numpy as jnp

# (params, timestep, key, actor_state) -> (action, actor_state)
ActFn = Callable[[Any, Any, chex.PRNGKey, Any], Tuple[chex.Array, Any]]

# 行動を作る乱数と、故障を決める乱数を分けるための固定ソルト。
# 故障の有無で、行動側の乱数列が変わらないようにする。
_FAULT_SALT = 0x5EED


def with_agent_fault(
    act_fn: ActFn,
    agent_id: Optional[Union[int, Sequence[int]]],
    p: float,
    stop_action: Optional[Any] = None,
    together: bool = False,
) -> ActFn:
    """`act_fn` を包み、agent `agent_id` の行動を確率 p(ステップごと)で `stop_action` にする。

    Args:
    ----
        act_fn: 元の行動関数。出力 action の形は (num_envs, num_agents, ...)。
        agent_id: 停止させる agent の添字(複数なら列)。None か空か p<=0 のときは元の act_fn をそのまま返す。
        p: 各ステップ・各環境で停止する確率。1.0 なら常に停止。
        stop_action: 停止時の行動(スカラーか、agent 1 つ分の行動と同じ形)。None なら 0。
        together: 複数 agent のとき、True なら同じステップで一斉に止まる。False(既定)なら各自が独立に止まる。
            agent が 1 台のときは、どちらでも同じ乱数・同じ結果になる。
    """
    if agent_id is None or p <= 0.0:
        return act_fn
    ids = (int(agent_id),) if isinstance(agent_id, int) else tuple(int(i) for i in agent_id)
    if not ids:
        return act_fn

    def faulty_act_fn(
        params: Any, timestep: Any, key: chex.PRNGKey, actor_state: Any
    ) -> Tuple[chex.Array, Any]:
        action, actor_state = act_fn(params, timestep, key, actor_state)
        n_envs, n_agents = action.shape[0], action.shape[1]

        fault_key = jax.random.fold_in(key, _FAULT_SALT)
        is_target = jnp.isin(jnp.arange(n_agents), jnp.array(ids))  # (num_agents,)
        if len(ids) == 1 or together:
            stopped = jax.random.uniform(fault_key, (n_envs, 1)) < p
        else:
            stopped = jax.random.uniform(fault_key, (n_envs, n_agents)) < p
        mask = stopped & is_target[None, :]  # (num_envs, num_agents)
        # 行動に付いている余分な次元(連続行動など)に合わせて広げる
        mask = mask.reshape(mask.shape + (1,) * (action.ndim - 2))

        stop = jnp.zeros_like(action) if stop_action is None else jnp.asarray(stop_action, action.dtype)
        return jnp.where(mask, stop, action), actor_state

    return faulty_act_fn
