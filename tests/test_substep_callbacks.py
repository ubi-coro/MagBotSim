import numpy as np
import pytest

from magbotsim import BasicMagBotEnv
from magbotsim.rl_envs.object_manipulation.pushing.state_based_global_pushing_env import StateBasedGlobalPushingEnv

def test_impedance_controller_leaves_mujoco_data_unchanged():
    env = StateBasedGlobalPushingEnv(num_movers=2)
    env.reset(seed=0)
    xpos = env.data.xpos.copy()
    for c in env.impedance_controllers:
        c.update(env.model, env.data, env.data.xpos[c.mover_body_id].copy(), np.array([1.0, 0, 0, 0]))
    np.testing.assert_array_equal(env.data.xpos, xpos)
    env.close()


@pytest.mark.parametrize('shape, size', [('circle', 0.11), ('box', np.array([0.08, 0.08]))])
def test_mover_collision_all_pairs_equals_spatial_hash(shape, size):
    env = BasicMagBotEnv(layout_tiles=np.ones((4, 4)), num_movers=6, collision_params={'shape': shape, 'size': size})
    hashed = BasicMagBotEnv(layout_tiles=np.ones((4, 4)), num_movers=6, collision_params={'shape': shape, 'size': size})
    hashed._ALL_PAIRS_MAX_MOVERS = 0
    rng = np.random.default_rng(0)
    results = []
    for _ in range(500):
        qpos = np.zeros((6, 7))
        qpos[:, :2] = rng.uniform(0.0, 0.96, size=(6, 2))
        yaw = rng.uniform(-np.pi, np.pi, size=6)
        qpos[:, 3], qpos[:, 6] = np.cos(yaw / 2), np.sin(yaw / 2)
        a = env.check_mover_collision(env.mover_names, env.c_size, mover_qpos=qpos)
        assert a == hashed.check_mover_collision(hashed.mover_names, hashed.c_size, mover_qpos=qpos)
        results.append(bool(a))
    assert 0 < sum(results) < len(results)  # both outcomes covered
