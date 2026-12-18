##########################################################
# Copyright (c) 2024 Lara Bergmann, Bielefeld University #
##########################################################

import numpy as np
import pytest

from magbotsim.rl_envs.trajectory_planning.long_horizon_global_trajectory_planning_env import LongHorizonGlobalTrajectoryPlanningEnv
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


def test_relabel_one_goal_updates_all_mover_blocks():
    observation = _recorded_observation()
    goals = GOAL.copy()
    goals[1] = POS[1]
    with _env() as env:
        relabeled = env.relabel_observation(observation, POS.flatten(), goals.flatten())

    expected = observation.copy().reshape(4, 36)
    expected[1, :3] = 0.0
    # Mover 1 is the first neighbour of mover 0, the third of mover 2 and the second of mover 3.
    expected[0, 18:20] = (goals[1] - POS[0]) / 0.5
    expected[2, 34:36] = (goals[1] - POS[2]) / 0.5
    expected[3, 26:28] = (goals[1] - POS[3]) / 0.5
    np.testing.assert_array_equal(relabeled, expected.flatten())


@pytest.mark.parametrize('num_movers', [1, 2, 4])
@pytest.mark.parametrize('batch_size', [None, 1, 3])
def test_relabel_observation_matches_regular_step(num_movers, batch_size):
    with _env(num_movers=num_movers, num_cycles=4, threshold_pos=0.0) as env:
        original, positions, goals, expected = [], [], [], []
        for seed in range(batch_size or 1):
            action = np.linspace(-2.0, 3.0, 2 * num_movers) + seed
            env.reset(seed=seed)
            obs, *_ = env.step(action)

            # Repeat the same motion with different goals.
            env.reset(seed=seed)
            env._sample_goals()
            reference, *_ = env.step(action)
            np.testing.assert_array_equal(reference['achieved_goal'], obs['achieved_goal'])
            assert not np.array_equal(reference['desired_goal'], obs['desired_goal'])
            original.append(obs['observation'])
            positions.append(obs['achieved_goal'])
            goals.append(reference['desired_goal'])
            expected.append(reference['observation'])

        # Relabel stored samples independently of the current simulation state.
        env.reset(seed=42)
        observation, achieved_goal, desired_goal, reference = (
            values[0] if batch_size is None else np.stack(values) for values in (original, positions, goals, expected)
        )
        before = observation.copy()
        relabeled = env.relabel_observation(observation, achieved_goal, desired_goal)
        np.testing.assert_array_equal(relabeled, reference, strict=True)
        np.testing.assert_array_equal(observation, before)
        assert not np.shares_memory(relabeled, observation)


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


@pytest.mark.parametrize('learn_jerk', [False, True])
def test_energy_tracking_uses_elapsed_step_time(learn_jerk):
    env = LongHorizonGlobalTrajectoryPlanningEnv(
        layout_tiles=np.ones((4, 3)),
        num_movers=2,
        show_2D_plot=False,
        render_mode=None,
        num_cycles=4,
        learn_jerk=learn_jerk,
        enable_energy_tracking=True,
    )
    try:
        env.reset(seed=42)
        tracker = env.energy_tracker
        assert tracker.step_count == 0
        for step, action in enumerate([np.ones(4), -np.ones(4)], start=1):
            _, _, _, _, info = env.step(action)
            assert tracker.step_count == step
            assert tracker.dt == pytest.approx(env.num_cycles * env.cycle_time)
            np.testing.assert_array_equal(tracker.last_velocities, env.get_mover_qvel(env.mover_names)[:, :2])
            np.testing.assert_array_equal(tracker.last_accelerations, env.get_mover_qacc(env.mover_names)[:, :2])
            assert info['energy_efficiency']['cumulative_energy_metric'] == tracker.cumulative_energy_metric > 0
    finally:
        env.close()


def test_reset_restarts_blocked_mover_placement():
    # With seed 36 the first two boxes leave no valid position for the third mover.
    with LongHorizonGlobalTrajectoryPlanningEnv(
        layout_tiles=np.ones((4, 3)),
        num_movers=4,
        show_2D_plot=False,
        render_mode=None,
        std_noise=0.0,
        collision_params={'shape': 'box', 'size': np.array([0.14, 0.14])},
    ) as env:
        obs, info = env.reset(seed=36)
        assert not info['mover_collision'] and not info['wall_collision']
        repeated, _ = env.reset(seed=36)
        np.testing.assert_array_equal(repeated['achieved_goal'], obs['achieved_goal'])
        np.testing.assert_array_equal(repeated['desired_goal'], obs['desired_goal'])


def test_reset_rejects_impossible_mover_placement():
    # Two boxes of width 0.26 m cannot fit side by side on a 0.48 m x 0.24 m table.
    with LongHorizonGlobalTrajectoryPlanningEnv(
        layout_tiles=np.ones((2, 1)),
        num_movers=2,
        show_2D_plot=False,
        render_mode=None,
        collision_params={'shape': 'box', 'size': np.array([0.13, 0.09])},
    ) as env:
        with pytest.raises(ValueError, match='No collision-free start positions'):
            env.reset(seed=0)


def test_resampled_goals_in_next_observation():
    env = LongHorizonGlobalTrajectoryPlanningEnv(layout_tiles=np.ones((4, 3)), num_movers=2, show_2D_plot=False, render_mode=None)
    try:
        obs, _ = env.reset(seed=42)
        env.goals[0] = obs['achieved_goal'][:2]
        env.goals[1] = [0.8, 0.6]
        previous = env.goals.copy()
        obs, reward, _, _, _ = env.step(np.zeros(4))
        assert reward == env.reward_success
        assert not np.array_equal(env.goals[0], previous[0])
        np.testing.assert_array_equal(env.goals[1], previous[1])
        np.testing.assert_array_equal(obs['desired_goal'], env.goals.flatten())
        assert not np.shares_memory(obs['desired_goal'], env.goals)
    finally:
        env.close()


@pytest.mark.parametrize(
    'num_movers, mover_mass, jerk, num_cycles, test_x, test_y',
    [
        (1, 0.628, 100, 1, True, True),
        (1, 0.628, 100, 1, True, False),
        (1, 0.628, 100, 1, False, True),
        (1, 1.237, 100, 1, True, True),
        (1, 0.628, -100, 1, True, True),
        (1, 0.628, -100, 1, True, False),
        (1, 0.628, -100, 1, False, True),
        (1, 1.237, -100, 1, True, True),
        (1, 0.628, 100, 42, True, True),
        (1, 1.237, 100, 42, True, True),
        (1, 0.628, -100, 42, True, True),
        (1, 1.237, -100, 42, True, True),
        (2, 0.628, 100, 42, True, True),
        (2, 0.628, -100, 42, True, True),
        (2, np.array([0.628, 1.237]), 100, 42, True, True),
        (2, np.array([0.628, 1.237]), -150, 42, True, True),
        (1, 0.628, 150, 1, True, True),
        (1, 0.628, 150, 1, True, False),
        (1, 0.628, 150, 1, False, True),
        (1, 1.237, 150, 1, True, True),
        (1, 0.628, -150, 1, True, True),
        (1, 0.628, -150, 1, True, False),
        (1, 0.628, -150, 1, False, True),
        (1, 1.237, -150, 1, True, True),
        (1, 0.628, 150, 42, True, True),
        (1, 1.237, 150, 42, True, True),
        (1, 0.628, -150, 42, True, True),
        (1, 1.237, -150, 42, True, True),
    ],
)
def test_xy_jerk_actuator(num_movers, mover_mass, jerk, num_cycles, test_x, test_y):
    env = LongHorizonGlobalTrajectoryPlanningEnv(
        layout_tiles=np.ones((9, 9)),
        num_movers=num_movers,
        show_2D_plot=False,
        mover_colors_2D_plot=['green', 'orange'],
        mover_params={'mass': mover_mass},
        std_noise=0.0,
        render_mode=None,
        num_cycles=num_cycles,
        v_max_xy=0.01,
        a_max_xy=0.2,
        j_max_xy=150,
        learn_jerk=True,
    )

    if num_movers == 1:
        mover_start_xy_pos = np.array([[1.2, 1.2]])
    elif num_movers == 2:
        mover_start_xy_pos = np.array([[0.96, 0.96], [1.2, 1.2]])
    env.goals = env.np_random.uniform(low=env.min_xy_pos, high=env.max_xy_pos, size=(env.num_movers, 2))
    env.reload_model(mover_start_xy_pos=mover_start_xy_pos, mover_goal_xy_pos=env.goals)

    num_steps = 100
    dt = num_cycles
    timestep = env.model.opt.timestep

    pos_mj_actuator = np.zeros((num_steps, 2 * num_movers))
    velo_mj_actuator = np.zeros((num_steps, 2 * num_movers))
    acc_mj_actuator = np.zeros((num_steps, 2 * num_movers))

    pos_mj_manual = np.zeros((num_steps, 2 * num_movers))
    velo_mj_manual = np.zeros((num_steps, 2 * num_movers))
    acc_mj_manual = np.zeros((num_steps, 2 * num_movers))

    for step in range(0, num_steps):
        if test_x and test_y:
            jerk_arr = np.array([jerk, jerk] * num_movers)
        elif test_x and not test_y:
            jerk_arr = np.array([jerk, 0] * num_movers)
        elif not test_x and test_y:
            jerk_arr = np.array([0, jerk] * num_movers)
        else:
            jerk_arr = np.array([0, 0] * num_movers)
        jerk_arr_step = jerk_arr.copy()

        next_j = jerk_arr.reshape((env.num_movers, 2))
        # ensure maximum jerk
        action_norm_tmp = np.linalg.norm(next_j, ord=2, axis=1)
        action_norm = np.where(action_norm_tmp <= env.j_max_xy, 1.0, action_norm_tmp)[:, None]
        action_max_vals = np.where(action_norm == 1.0, 1.0, env.j_max_xy)
        next_j = np.divide(next_j, action_norm) * action_max_vals

        for idx_mover in range(0, num_movers):
            if step > 0:
                v = velo_mj_manual[step - 1, 2 * idx_mover : 2 * idx_mover + 2].copy()
                p = pos_mj_manual[step - 1, 2 * idx_mover : 2 * idx_mover + 2].copy()
                a = acc_mj_manual[step - 1, 2 * idx_mover : 2 * idx_mover + 2].copy()
            else:
                v = np.zeros(2)
                p = mover_start_xy_pos[idx_mover, :].copy()
                a = np.zeros(2)

            for _ in range(0, dt):
                next_a, _ = env.ensure_max_dyn_val(a, env.a_max_xy, next_j[idx_mover, :])
                v, a_tmp = env.ensure_max_dyn_val(v, env.v_max_xy, next_a)

                a = a_tmp.copy()
                p = timestep * v + p

            pos_mj_manual[step, 2 * idx_mover : 2 * idx_mover + 2] = p.flatten().copy()
            velo_mj_manual[step, 2 * idx_mover : 2 * idx_mover + 2] = v.flatten().copy()
            acc_mj_manual[step, 2 * idx_mover : 2 * idx_mover + 2] = a.flatten().copy()

        # set jerk in env
        env.step(action=jerk_arr_step)

        # measure position, velocity and acceleration
        for idx_mover in range(0, num_movers):
            pos_mj_actuator[step, 2 * idx_mover : 2 * idx_mover + 2] = env.get_mover_qpos(
                mover_names=env.mover_names[idx_mover], add_noise=False
            )[0, :2]
            velo_mj_actuator[step, 2 * idx_mover : 2 * idx_mover + 2] = env.get_mover_qvel(
                mover_names=env.mover_names[idx_mover], add_noise=False
            )[0, :2]
            acc_mj_actuator[step, 2 * idx_mover : 2 * idx_mover + 2] = env.get_mover_qacc(
                mover_names=env.mover_names[idx_mover], add_noise=False
            )[0, :2]

            norm_velo = np.linalg.norm(velo_mj_actuator[step, 2 * idx_mover : 2 * idx_mover + 2], ord=2)
            norm_acc = np.linalg.norm(acc_mj_actuator[step, 2 * idx_mover : 2 * idx_mover + 2], ord=2)
            assert np.allclose(norm_velo, env.v_max_xy) or float(norm_velo) < env.v_max_xy
            assert np.allclose(norm_acc, env.a_max_xy) or float(norm_acc) < env.a_max_xy

    env.close()

    assert np.allclose(pos_mj_manual, pos_mj_actuator)
    assert np.allclose(velo_mj_manual, velo_mj_actuator)
    assert np.allclose(acc_mj_manual, acc_mj_actuator)


@pytest.mark.parametrize(
    'num_movers, mover_mass, acc, num_cycles, test_x, test_y',
    [
        (1, 0.628, 0.15, 1, True, True),
        (1, 0.628, 0.15, 1, True, False),
        (1, 0.628, 0.15, 1, False, True),
        (1, 1.237, 0.15, 1, True, True),
        (1, 0.628, -0.15, 1, True, True),
        (1, 0.628, -0.15, 1, True, False),
        (1, 0.628, -0.15, 1, False, True),
        (1, 1.237, -0.15, 1, True, True),
        (1, 0.628, 0.15, 42, True, True),
        (1, 1.237, 0.15, 42, True, True),
        (1, 0.628, -0.15, 42, True, True),
        (1, 1.237, -0.15, 42, True, True),
        (2, 0.628, 0.15, 42, True, True),
        (2, 0.628, -0.15, 42, True, True),
        (2, np.array([0.628, 1.237]), 0.15, 42, True, True),
        (2, np.array([0.628, 1.237]), -0.2, 42, True, True),
        (1, 0.628, 0.2, 1, True, True),
        (1, 0.628, 0.2, 1, True, False),
        (1, 0.628, 0.2, 1, False, True),
        (1, 1.237, 0.2, 1, True, True),
        (1, 0.628, -0.2, 1, True, True),
        (1, 0.628, -0.2, 1, True, False),
        (1, 0.628, -0.2, 1, False, True),
        (1, 1.237, -0.2, 1, True, True),
        (1, 0.628, 0.2, 42, True, True),
        (1, 1.237, 0.2, 42, True, True),
        (1, 0.628, -0.2, 42, True, True),
        (1, 1.237, -0.2, 42, True, True),
    ],
)
def test_xy_acceleration_actuator(num_movers, mover_mass, acc, num_cycles, test_x, test_y):
    env = LongHorizonGlobalTrajectoryPlanningEnv(
        layout_tiles=np.ones((9, 9)),
        num_movers=num_movers,
        show_2D_plot=False,
        mover_colors_2D_plot=[],
        mover_params={'mass': mover_mass},
        std_noise=0.0,
        render_mode=None,
        num_cycles=num_cycles,
        v_max_xy=0.01,
        a_max_xy=0.2,
        j_max_xy=150,
        learn_jerk=False,
    )
    if num_movers == 1:
        mover_start_xy_pos = np.array([[1.2, 1.2]])
    elif num_movers == 2:
        mover_start_xy_pos = np.array([[0.96, 0.96], [1.2, 1.2]])
    env.goals = env.np_random.uniform(low=env.min_xy_pos, high=env.max_xy_pos, size=(env.num_movers, 2))
    env.reload_model(mover_start_xy_pos=mover_start_xy_pos, mover_goal_xy_pos=env.goals)

    num_steps = 100
    dt = num_cycles
    timestep = env.model.opt.timestep

    pos_mj_actuator = np.zeros((num_steps, 2 * num_movers))
    velo_mj_actuator = np.zeros((num_steps, 2 * num_movers))
    acc_mj_actuator = np.zeros((num_steps, 2 * num_movers))

    pos_mj_manual = np.zeros((num_steps, 2 * num_movers))
    velo_mj_manual = np.zeros((num_steps, 2 * num_movers))
    acc_mj_manual = np.zeros((num_steps, 2 * num_movers))

    for step in range(0, num_steps):
        if test_x and test_y:
            acc_arr = np.array([acc, acc] * num_movers)
        elif test_x and not test_y:
            acc_arr = np.array([acc, 0] * num_movers)
        elif not test_x and test_y:
            acc_arr = np.array([0, acc] * num_movers)
        else:
            acc_arr = np.array([0, 0] * num_movers)
        acc_arr_step = acc_arr.copy()

        next_a = acc_arr.reshape((env.num_movers, 2))
        # ensure maximum acceleration
        action_norm_tmp = np.linalg.norm(next_a, ord=2, axis=1)
        action_norm = np.where(action_norm_tmp <= env.a_max_xy, 1.0, action_norm_tmp)[:, None]
        action_max_vals = np.where(action_norm == 1.0, 1.0, env.a_max_xy)
        next_a = np.divide(next_a, action_norm) * action_max_vals

        for idx_mover in range(0, num_movers):
            if step > 0:
                v = velo_mj_manual[step - 1, 2 * idx_mover : 2 * idx_mover + 2].copy()
                p = pos_mj_manual[step - 1, 2 * idx_mover : 2 * idx_mover + 2].copy()
                a = acc_mj_manual[step - 1, 2 * idx_mover : 2 * idx_mover + 2].copy()
            else:
                v = np.zeros(2)
                p = mover_start_xy_pos[idx_mover, :].copy()
                a = np.zeros(2)

            for _ in range(0, dt):
                v, a_tmp = env.ensure_max_dyn_val(v, env.v_max_xy, next_a[idx_mover, :])

                a = a_tmp.copy()
                p = timestep * v + p
            pos_mj_manual[step, 2 * idx_mover : 2 * idx_mover + 2] = p.flatten().copy()
            velo_mj_manual[step, 2 * idx_mover : 2 * idx_mover + 2] = v.flatten().copy()
            acc_mj_manual[step, 2 * idx_mover : 2 * idx_mover + 2] = a.flatten().copy()

        # set acc in env
        env.step(action=acc_arr_step)

        # measure position, velocity and acceleration
        for idx_mover in range(0, num_movers):
            pos_mj_actuator[step, 2 * idx_mover : 2 * idx_mover + 2] = env.get_mover_qpos(
                mover_names=env.mover_names[idx_mover], add_noise=False
            )[0, :2]
            velo_mj_actuator[step, 2 * idx_mover : 2 * idx_mover + 2] = env.get_mover_qvel(
                mover_names=env.mover_names[idx_mover], add_noise=False
            )[0, :2]
            acc_mj_actuator[step, 2 * idx_mover : 2 * idx_mover + 2] = env.get_mover_qacc(
                mover_names=env.mover_names[idx_mover], add_noise=False
            )[0, :2]

            norm_velo = np.linalg.norm(velo_mj_actuator[step, 2 * idx_mover : 2 * idx_mover + 2], ord=2)
            norm_acc = np.linalg.norm(acc_mj_actuator[step, 2 * idx_mover : 2 * idx_mover + 2], ord=2)
            assert np.allclose(norm_velo, env.v_max_xy) or float(norm_velo) < env.v_max_xy
            assert np.allclose(norm_acc, env.a_max_xy) or float(norm_acc) < env.a_max_xy

    env.close()

    assert np.allclose(pos_mj_manual, pos_mj_actuator)
    assert np.allclose(velo_mj_manual, velo_mj_actuator)
    assert np.allclose(acc_mj_manual, acc_mj_actuator)
