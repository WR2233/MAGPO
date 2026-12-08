import jax
import jax.numpy as jnp

from mava.utils.fault import with_agent_fault


def _base(n_envs=4000, n_agents=3):
    return lambda params, ts, key, st: (jnp.full((n_envs, n_agents), 7, jnp.int32), st)


def test_noop_when_disabled():
    base = _base()
    assert with_agent_fault(base, 1, 0.0) is base
    assert with_agent_fault(base, None, 0.5) is base


def test_always_stops_only_target_agent():
    a, _ = with_agent_fault(_base(), 1, 1.0)(None, None, jax.random.PRNGKey(0), None)
    assert (a[:, 1] == 0).all() and (a[:, 0] == 7).all() and (a[:, 2] == 7).all()


def test_stop_fraction_matches_p():
    a, _ = with_agent_fault(_base(), 2, 0.3)(None, None, jax.random.PRNGKey(1), None)
    assert abs(float((a[:, 2] == 0).mean()) - 0.3) < 0.03
    assert (a[:, :2] == 7).all()


def test_continuous_action_and_custom_stop():
    cont = lambda params, ts, key, st: (jnp.ones((10, 3, 2)), st)
    a, _ = with_agent_fault(cont, 0, 1.0, stop_action=-1.0)(None, None, jax.random.PRNGKey(0), None)
    assert a.shape == (10, 3, 2) and (a[:, 0] == -1).all() and (a[:, 1:] == 1).all()


def test_multiple_agents_independent_and_together() -> None:
    def act_fn(params, timestep, key, actor_state):
        return jnp.ones((4000, 4), dtype=jnp.int32), actor_state

    key = jax.random.PRNGKey(0)
    ind = with_agent_fault(act_fn, (1, 3), 0.5)(None, None, key, None)[0] == 0
    assert not ind[:, 0].any() and not ind[:, 2].any()
    assert abs(ind[:, 1].mean() - 0.5) < 0.03 and abs(ind[:, 3].mean() - 0.5) < 0.03
    assert abs((ind[:, 1] & ind[:, 3]).mean() - 0.25) < 0.03  # 独立なら同時停止は p^2

    tog = with_agent_fault(act_fn, (1, 3), 0.5, together=True)(None, None, key, None)[0] == 0
    assert jnp.array_equal(tog[:, 1], tog[:, 3])

    # 1台のときは、整数でも1要素の列でも同じ結果(過去の単一故障の評価と一致する)
    a1 = with_agent_fault(act_fn, 1, 0.5)(None, None, key, None)[0]
    a2 = with_agent_fault(act_fn, (1,), 0.5)(None, None, key, None)[0]
    assert jnp.array_equal(a1, a2)
