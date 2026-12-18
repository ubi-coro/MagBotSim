############################################################
# Copyright (c) 2026 Cedric Grothues, Bielefeld University #
############################################################

import gymnasium as gym
import numpy as np
import pytest

from magbotsim.rl_envs.trajectory_planning.long_horizon_global_trajectory_planning_relative_env import (
    LongHorizonGlobalTrajectoryPlanningEnvRelative,
    relative_observation,
)
from magbotsim.utils.benchmark_utils import BENCHMARK_PLANNING_LAYOUTS, BENCHMARK_PLANNING_NUM_MOVERS

# one recorded state of 4 movers: positions, velocities, goals, previous actions
POS = np.array([[0.3689, 0.2148], [0.1942, 0.5393], [0.7481, 0.1608], [0.7170, 0.4651]])
VEL = np.array([[-0.6497, 0.7011], [0.3215, 0.7826], [-0.7632, -0.3319], [0.3543, -0.3186]])
GOAL = np.array([[0.3238, 0.3183], [0.7588, 0.1081], [0.1121, 0.1571], [0.6131, 0.4395]])
PREV = np.array([[0.4383, -0.0028], [-0.0236, -0.3383], [-0.0333, 0.2041], [-0.4149, 0.3699]])


def _env(**kwargs):
    kwargs.setdefault('layout_tiles', np.ones((4, 3), dtype=np.int8))
    return LongHorizonGlobalTrajectoryPlanningEnvRelative(std_noise=0.0, render_mode=None, **kwargs)


def _recorded_observation():
    return relative_observation(
        POS,
        VEL,
        GOAL,
        PREV,
        table_size=np.array([0.96, 0.72]),
        c_size=np.array([0.09, 0.09]),
        a_max=10.0,
        v_max=2.0,
        layout_tiles=np.ones((4, 3), dtype=np.int8),
    )


def test_relative_observation_by_hand():
    obs = _recorded_observation()
    assert obs.shape == (4 * 36,)
    # mover 0; e.g. the wall stopping margin (index 9): the -y gap 0.1248, the mover moves away from it
    expected = [
        *[-0.0902, 0.2070, 0.2258, -0.3248, 0.3505, 0.9925, 0.9999, 0.8477, 0.9995, 0.8477, 0.4383, -0.0028],
        *[-0.3494, 0.6490, 0.4856, 0.0408, 0.9938, 0.8947, 0.7798, -0.2134],  # mover 1
        *[0.7584, -0.1080, -0.0567, -0.5165, 0.9993, 0.9632, -0.5136, -0.1154],  # mover 2
        *[0.6962, 0.5006, 0.5020, -0.5099, 0.9976, 0.9330, 0.4884, 0.4494],  # mover 3
    ]
    assert np.allclose(obs[:36], expected, atol=1e-4)


def test_wall_offset_affects_wall_gaps_and_margin_only():
    collision_params = {'shape': 'box', 'size': np.array([0.09, 0.09]), 'offset_wall': 0.02}
    with _env(num_movers=2, collision_params=collision_params) as env:
        env.reset(seed=0)
        env.reload_model(mover_start_xy_pos=np.array([[0.105, 0.36], [0.305, 0.36]]), mover_goal_xy_pos=env.goals)
        obs, _, terminated, _, info = env.step(np.zeros(4))

        assert terminated and info['wall_collision'] and not info['mover_collision']
        # At rest, mover 0 is 5 mm inside the wall offset and 20 mm clear of mover 1.
        block = obs['observation'].reshape(2, 20)[0]
        np.testing.assert_allclose(block[5:10], np.tanh(np.array([-0.005, 0.745, 0.25, 0.25, -0.005]) / 0.1))
        np.testing.assert_allclose(block[16:18], np.tanh([0.02 / 0.05, 0.02 / 0.1]))


def test_neighbours_in_cyclic_order():
    obs = _recorded_observation()
    blocks = obs.reshape(4, 36)
    for i in range(4):
        for k in range(1, 4):
            n = 12 + 8 * (k - 1)
            assert np.allclose(blocks[i, n : n + 2], (POS[(i + k) % 4] - POS[i]) / 0.5)


def test_reset_and_step():
    env = _env()
    obs, _ = env.reset(seed=0)
    assert obs['observation'].shape == env.observation_space['observation'].shape == (4 * 36,)
    blocks = obs['observation'].reshape(4, 36)
    assert np.all(blocks[:, 10:12] == 0.0)  # no previous action
    error = (obs['desired_goal'] - obs['achieved_goal']).reshape(4, 2)
    assert np.allclose(blocks[:, 0:2], error / 0.5)

    action = np.array([3.0, -12.0, 0.0, 1.0, -5.0, 5.0, 20.0, 0.0])
    obs, _, terminated, _, _ = env.step(action)
    assert not terminated
    blocks = obs['observation'].reshape(4, 36)
    assert np.allclose(blocks[:, 10:12], np.clip(action, -10.0, 10.0).reshape(4, 2) / 10.0)
    env.close()


def test_observation_contains_new_goal_after_goal_reached():
    env = _env()
    obs, _ = env.reset(seed=0)
    reached_goal = obs['achieved_goal'][:2].copy()
    env.goals[0] = reached_goal
    obs, reward, _, _, _ = env.step(np.zeros(8))
    assert reward == env.reward_success
    assert not np.allclose(obs['desired_goal'][:2], reached_goal)
    assert np.allclose(obs['observation'][0:2], (obs['desired_goal'][:2] - obs['achieved_goal'][:2]) / 0.5)
    env.close()


def test_defaults():
    env = _env()
    assert env.num_movers == 4 and env.reward_per_step == 0.0 and env.timeout_steps is None
    assert env.c_shape == 'box' and np.allclose(env.c_size, 0.09) and np.allclose(env.table_size, [0.96, 0.72])
    env.close()


def test_missing_tile_limits_wall_gaps_and_stopping_margin():
    layout = np.ones((3, 3), dtype=np.int8)
    layout[1, 1] = 0
    with _env(
        layout_tiles=layout,
        num_movers=1,
        tile_params={'size': np.array([0.15, 0.12, 0.0176])},
        collision_params={'shape': 'box', 'size': np.array([0.09, 0.09]), 'offset_wall': 0.01},
    ) as env:
        env.reset(seed=0)
        # Only the corner of the box faces the missing tile at x = 0.30, y = 0.24.
        env.reload_model(mover_start_xy_pos=np.array([[0.17, 0.18]]), mover_goal_xy_pos=env.goals)
        obs, _, terminated, _, _ = env.step(np.zeros(2))
        assert not terminated
        np.testing.assert_allclose(obs['observation'][5:10], np.tanh(np.array([0.07, 0.03, 0.08, 0.44, 0.03]) / 0.1))


def test_rejects_circle():
    with pytest.raises(ValueError):
        _env(collision_params={'shape': 'circle', 'size': 0.11})


def test_rejects_jerk_control():
    with pytest.raises(ValueError, match='learn_jerk=False'):
        _env(learn_jerk=True)


@pytest.mark.parametrize('name', ['v_max_xy', 'a_max_xy'])
@pytest.mark.parametrize('value', [0.0, -1.0, np.inf, np.nan])
def test_rejects_invalid_dynamics_limits(name, value):
    with pytest.raises(ValueError, match=f'{name} must be finite and positive'):
        _env(**{name: value})


def test_gymnasium_registration():
    env = gym.make('LongHorizonGlobalTrajectoryPlanningEnvRelative-v0', layout_tiles=np.ones((4, 3), dtype=np.int8), render_mode=None)
    assert env.spec is not None and env.spec.max_episode_steps == 250
    obs, _ = env.reset(seed=0)
    assert obs['observation'].shape == (4 * 36,)
    env.close()


@pytest.mark.parametrize('benchmark', range(len(BENCHMARK_PLANNING_LAYOUTS)), ids=lambda i: f'B{i}')
def test_relative_planning_benchmark(benchmark):
    num_movers = BENCHMARK_PLANNING_NUM_MOVERS[benchmark]
    with gym.make(f'LongHorizonGlobalTrajectoryPlanningEnvRelativeB{benchmark}-v0', render_mode=None) as env:
        assert isinstance(env.unwrapped, LongHorizonGlobalTrajectoryPlanningEnvRelative)
        assert env.spec is not None and env.spec.max_episode_steps == 250
        assert env.unwrapped.num_movers == num_movers
        np.testing.assert_array_equal(env.unwrapped.layout_tiles, BENCHMARK_PLANNING_LAYOUTS[benchmark])

        obs, _ = env.reset(seed=0)
        assert obs['observation'].shape == (num_movers * (12 + 8 * (num_movers - 1)),)
        assert env.observation_space.contains(obs)
        obs, *_ = env.step(np.zeros(2 * num_movers))
        assert env.observation_space.contains(obs)
