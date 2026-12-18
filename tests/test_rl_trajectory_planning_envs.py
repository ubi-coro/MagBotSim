##########################################################
# Copyright (c) 2024 Lara Bergmann, Bielefeld University #
##########################################################

import numpy as np
import pytest

from magbotsim.rl_envs.trajectory_planning.long_horizon_global_trajectory_planning_env import LongHorizonGlobalTrajectoryPlanningEnv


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
