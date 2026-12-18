##########################################################
# Copyright (c) 2025 Lara Bergmann, Bielefeld University #
##########################################################

from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from magbotsim.rl_envs.object_manipulation.pushing.state_based_global_pushing_env import StateBasedGlobalPushingEnv


@pytest.mark.parametrize('learn_pose', [False, True])
def test_success_requires_consecutive_steps(learn_pose):
    env = StateBasedGlobalPushingEnv(render_mode=None, num_cycles=3, learn_pose=learn_pose, early_termination_steps=2)
    try:
        _, info = env.reset(seed=42)
        assert info['steps_at_goal'] == 0 and info['time_to_success_s'] == -1
        goal = env.object_xy_goal_pos
        env.object_goal_yaw = env.object_start_yaw
        for at_goal, count in [(True, 1), (False, 0), (True, 1), (True, 2)]:
            env.object_xy_goal_pos = env.object_xy_start_pos if at_goal else goal
            _, _, terminated, _, info = env.step(np.zeros(env.action_space.shape))
            assert info['steps_at_goal'] == count
            assert info['is_success'] == terminated == (count == 2)
            assert info['time_to_success_s'] == pytest.approx(env.data.time if terminated else -1)
        assert env.num_elapsed_cycles == 12
    finally:
        env.close()


def test_first_success_without_early_termination():
    env = StateBasedGlobalPushingEnv(render_mode=None, num_cycles=2, max_position_err=2.0)
    try:
        _, info = env.reset(seed=42)
        assert not info['is_success']
        for _ in range(2):
            _, _, terminated, _, info = env.step(np.zeros(env.action_space.shape))
            assert info['is_success'] and not terminated
            assert info['time_to_success_s'] == pytest.approx(2 * env.cycle_time)
    finally:
        env.close()


@pytest.mark.parametrize('object_centric_obs', [False, True])
def test_coverage_reuse_and_reset(object_centric_obs):
    """Compute coverage once per pose and discard it when the episode goal changes."""
    env = StateBasedGlobalPushingEnv(render_mode=None, learn_pose=True, object_centric_obs=object_centric_obs, num_cycles=1)
    try:
        options = {'object_start_yaw': 0.0, 'object_goal_yaw': 0.0, 'object_xy_start_pos': [0.3, 0.3], 'object_xy_goal_pos': [0.65, 0.3]}
        env.reset(seed=42, options=options)
        with patch.object(env, '_pose_poly', wraps=env._pose_poly) as pose_poly:
            obs, _, _, _, info = env.step(np.zeros(env.action_space.shape))
            assert pose_poly.call_count == 1

        # The old goal becomes the new start, so the same pose must change from full to zero coverage.
        goal = obs['desired_goal']
        assert env.compute_reward(goal, goal, info).item() == pytest.approx(env.object_at_goal_reward)
        env.object_noise_xy_pos = env.object_noise_yaw = 0.0
        options.update(object_xy_start_pos=goal[:2], object_xy_goal_pos=[0.3, 0.3])
        obs, info = env.reset(seed=42, options=options)
        np.testing.assert_array_equal(obs['achieved_goal'], goal)
        assert info['goal_metric'].item() == 0.0
    finally:
        env.close()


def test_configurable_precision_ramp():
    """Check a custom bonus onset, linear ramp and success bonus using actual square overlap."""
    env = StateBasedGlobalPushingEnv(render_mode=None, learn_pose=True, precision_bonus=0.4, precision_ramp_start=0.5)
    try:
        obs, info = env.reset(seed=42, options={'object_goal_yaw': 0.0, 'object_width': 0.06})
        goal = obs['desired_goal']
        for coverage, expected_reward in ((0.4, 0.4), (0.5, 0.5), (0.7, 0.9), (0.95, 1.75), (1.0, 1.8)):
            achieved = goal.copy()
            achieved[0] += 0.12 * (1 - coverage)
            assert env.compute_reward(achieved, goal, info).item() == pytest.approx(expected_reward)
    finally:
        env.close()


def test_configurable_reset_attempt_limit(monkeypatch):
    """Check that both pose sampling and complete reset sampling stop at the configured attempt limit."""
    env = StateBasedGlobalPushingEnv(render_mode=None, max_reset_attempts=3)
    try:
        attempts = 0

        def reject_pose(*args):
            nonlocal attempts
            attempts += 1
            return 0.0

        with monkeypatch.context() as patch:
            patch.setattr(env, '_object_boundary_distance', reject_pose)
            with pytest.raises(ValueError, match='No valid object pose'):
                env._sample_object_position(0.0, 0.0)
        assert attempts == 3

        attempts = 0
        monkeypatch.setattr(env, '_reset_movers_valid', lambda qpos: True)
        monkeypatch.setattr(env, '_reset_object_movers_valid', reject_pose)
        with pytest.raises(ValueError, match='after 3 attempts'):
            env.reset(seed=42, options={'object_xy_start_pos': [0.3, 0.3], 'object_xy_goal_pos': [0.65, 0.45]})
        assert attempts == 3
    finally:
        env.close()


@pytest.mark.parametrize(
    'kwargs, message',
    [
        ({'precision_ramp_start': -0.1}, 'precision_ramp_start'),
        ({'precision_ramp_start': 1.0}, 'precision_ramp_start'),
        ({'precision_ramp_start': np.nan}, 'precision_ramp_start'),
        ({'precision_ramp_start': 0.9, 'precision_bonus': 0.4, 'learn_pose': True}, 'below min_coverage'),
        ({'max_reset_attempts': 0}, 'max_reset_attempts'),
        ({'max_reset_attempts': -1}, 'max_reset_attempts'),
        ({'max_reset_attempts': 1.5}, 'max_reset_attempts'),
        ({'max_reset_attempts': True}, 'max_reset_attempts'),
    ],
)
def test_invalid_precision_ramp_and_reset_attempt_limit(kwargs, message):
    """Reject invalid coverage thresholds and nonpositive, fractional or boolean sampling limits."""
    with pytest.raises(ValueError, match=message):
        env = StateBasedGlobalPushingEnv(render_mode=None, **kwargs)
        env.close()


@pytest.mark.parametrize('hole', [False, True])
@pytest.mark.parametrize('object_type', ['box', 'cylinder'])
def test_boundary_info_uses_physical_footprints(hole, object_type):
    """Check analytic reset/step distances, yaw, mover ordering, holes and zero clearance after crossings."""
    layout = np.ones((5, 5))
    if hole:
        layout[2, 2] = 0
    env = StateBasedGlobalPushingEnv(
        num_movers=2,
        layout_tiles=layout,
        object_type=object_type,
        render_mode=None,
        num_cycles=1,
        std_noise=0.0,
        learn_mover_c_rotation=True,
        mover_params={'size': np.array([[0.04, 0.05, 0.006], [0.07, 0.03, 0.006]])},
        collision_params={'size': np.array([0.07, 0.08])},
    )
    try:
        _, info = env.reset(
            seed=7,
            options={
                'object_width': 0.08,
                'object_height': 0.04,
                'object_radius': 0.05,
                'object_start_yaw': np.pi / 4,
                'object_goal_yaw': np.pi / 2,
                'object_xy_start_pos': np.array([0.35, 0.6]),
                'object_xy_goal_pos': np.array([0.9, 0.6]),
                'mover_xy_start_pos': np.array([[0.2, 0.2], [1.0, 1.0]]),
            },
        )
        start_extent = 0.12 / np.sqrt(2) if object_type == 'box' else 0.05
        goal_extent = 0.04 if object_type == 'box' else 0.05
        expected_start = (0.48 - 0.35 if hole else 0.35) - start_extent
        expected_goal = (0.9 - 0.72 if hole else 1.2 - 0.9) - goal_extent
        assert info['object_boundary_distance'] == pytest.approx(expected_start)
        assert info['object_goal_boundary_distance'] == pytest.approx(expected_goal)
        np.testing.assert_allclose(info['mover_boundary_distances'], [0.15, 0.13], atol=1e-12)
        assert env._object_boundary_distance(np.array([start_extent, 0.6]), np.pi / 4) == pytest.approx(0, abs=1e-12)
        if hole:
            corner_gap = np.hypot(0.05, 0.09) if object_type == 'box' else np.sqrt(2) * 0.13 - 0.05
            assert env._object_boundary_distance(np.array([0.35, 0.35]), 0.0) == pytest.approx(corner_gap)
            if object_type == 'box':
                # The enclosing box overlaps the hole even when the rotated footprint has positive clearance.
                for gap in (1e-6, 0.0, -1e-6):
                    xy = np.full(2, 0.48 - (0.04 + gap) / np.sqrt(2))
                    assert env._object_boundary_distance(xy, -np.pi / 4) == pytest.approx(max(0.0, gap), abs=1e-12)

        # A step must use the current simulation poses, not reset values or noisy observations.
        env.data.qpos[env.object_joint_qpos_adr : env.object_joint_qpos_adr + 2] = [1.4, 0.6]
        env.data.qpos[env.mover_qpos_indices[0, 0]] = 0.02
        env.data.qpos[env.mover_qpos_indices[1, 3:]] = [np.cos(np.pi / 8), 0, 0, np.sin(np.pi / 8)]
        mujoco.mj_forward(env.model, env.data)
        _, _, _, _, info = env.step(np.zeros(6))
        assert info['object_boundary_distance'] == 0
        assert info['mover_boundary_distances'][0] == 0
        assert info['mover_boundary_distances'][1] == pytest.approx(0.2 - 0.1 / np.sqrt(2), abs=1e-6)
        assert info['object_goal_boundary_distance'] == pytest.approx(expected_goal)
    finally:
        env.close()


@pytest.mark.parametrize('hole', [False, True])
@pytest.mark.parametrize('require_mover_clearance', [False, True])
def test_reset_boundary_sampling_modes(hole, require_mover_clearance):
    """Check both sampling regions, collision-free resets, minimum goal distance, seeds and bounded failure."""
    layout = np.ones((7, 7))
    if hole:
        layout[3, 3] = 0
    env = StateBasedGlobalPushingEnv(
        layout_tiles=layout,
        render_mode=None,
        std_noise=0.0,
        require_mover_clearance=require_mover_clearance,
        object_type=['box', 'cylinder', 'triangle', 'o_shape'],
    )
    try:
        distances = []
        for seed in range(12):
            observation, info = env.reset(seed=seed)
            assert env.observation_space.contains(observation)
            assert not info['mover_collision'] and not info['wall_collision']
            assert np.linalg.norm(env.object_xy_start_pos - env.object_xy_goal_pos) > 0.15
            assert info['mover_boundary_distances'].min() > 0
            current = [info['object_boundary_distance'], info['object_goal_boundary_distance']]
            assert min(current) > (0.22 if require_mover_clearance else 0)
            distances.append(current)
            object_qpos = env.data.qpos[env.object_joint_qpos_adr : env.object_joint_qpos_adr + 7]
            assert np.linalg.norm(object_qpos[:2] - env.get_mover_qpos(env.mover_names)[0, :2]) > 0.11
            # MuJoCo must not find any physical mover-object contact at the sampled start.
            object_body = env.model.body('object').id
            mover_bodies = {env.model.joint(name).bodyid[0] for name in env.mover_joint_names}
            for contact in env.data.contact:
                bodies = {env.model.geom_bodyid[contact.geom1], env.model.geom_bodyid[contact.geom2]}
                assert not (object_body in bodies and bodies & mover_bodies)
        if not require_mover_clearance:
            # Both start and goal can be near edges or well inside the system.
            assert np.all(np.min(distances, axis=0) < 0.22)
            assert np.all(np.max(distances, axis=0) > 0.22)
        repeated_observation, repeated_info = env.reset(seed=11)
        for key in observation:
            np.testing.assert_array_equal(observation[key], repeated_observation[key])
        np.testing.assert_array_equal(info['mover_boundary_distances'], repeated_info['mover_boundary_distances'])
        with pytest.raises(ValueError, match='No valid object pose'):
            env.reset(options={'object_type': 'square_box', 'object_width': 2.0})
    finally:
        env.close()


@pytest.mark.parametrize(
    'fixed_keys',
    [
        ('object_xy_start_pos',),
        ('object_xy_goal_pos',),
        ('mover_xy_start_pos',),
        ('object_xy_start_pos', 'object_xy_goal_pos', 'mover_xy_start_pos'),
    ],
)
def test_reset_boundary_options_preserve_centers(fixed_keys):
    """Check partial overrides, near-edge fixed poses, sampling of missing poses and mover-goal overlap."""
    env = StateBasedGlobalPushingEnv(layout_tiles=np.ones((5, 5)), render_mode=None, std_noise=0.0)
    centers = {
        'object_xy_start_pos': np.array([0.07, 0.6]),
        'object_xy_goal_pos': np.array([1.13, 0.9]),
        'mover_xy_start_pos': np.array([[1.03, 0.9]]),
    }
    try:
        assert env.require_mover_clearance is True
        observation, info = env.reset(
            seed=8,
            options={
                **{key: centers[key] for key in fixed_keys},
                'object_start_yaw': 0.0,
                'object_goal_yaw': 0.0,
            },
        )
        assert env.observation_space.contains(observation)
        actual = {
            'object_xy_start_pos': env.object_xy_start_pos,
            'object_xy_goal_pos': env.object_xy_goal_pos,
            'mover_xy_start_pos': env.get_mover_qpos(env.mover_names)[:, :2],
        }
        for key in fixed_keys:
            np.testing.assert_array_equal(actual[key], centers[key])
        for key, info_key in (
            ('object_xy_start_pos', 'object_boundary_distance'),
            ('object_xy_goal_pos', 'object_goal_boundary_distance'),
        ):
            if key in fixed_keys:
                assert info[info_key] == pytest.approx(0.01)
            else:
                assert info[info_key] > 0.22
        assert info['mover_boundary_distances'].min() > 0
        assert np.linalg.norm(actual['object_xy_start_pos'] - actual['object_xy_goal_pos']) > 0.15
    finally:
        env.close()


@pytest.mark.parametrize(
    'override, message',
    [
        ({'object_xy_start_pos': [0.03, 0.6]}, 'object_xy_start_pos'),
        ({'object_xy_goal_pos': [1.18, 0.6]}, 'object_xy_goal_pos'),
        ({'object_xy_start_pos': [0.45, 0.6]}, 'object_xy_start_pos'),
        ({'object_xy_goal_pos': [0.4, 0.6]}, 'more than'),
        ({'mover_xy_start_pos': [[0.35, 0.6], [1.0, 1.0]]}, 'fixed object and mover'),
        ({'mover_xy_start_pos': [[0.2, 0.2], [0.2, 0.2]]}, 'mover_xy_start_pos'),
        ({'mover_xy_start_pos': [[0.03, 0.2], [1.0, 1.0]]}, 'mover_xy_start_pos'),
        ({'object_xy_goal_pos': [np.nan, 0.6]}, 'finite center'),
    ],
)
def test_reset_boundary_options_reject_invalid_poses(override, message):
    """Reject fixed boundary overlaps, holes, body collisions, insufficient goal distance and nonfinite positions."""
    layout = np.ones((5, 5))
    layout[2, 2] = 0
    env = StateBasedGlobalPushingEnv(num_movers=2, layout_tiles=layout, render_mode=None)
    try:
        options = {
            'object_start_yaw': 0.0,
            'object_goal_yaw': 0.0,
            'object_xy_start_pos': [0.35, 0.6],
            'object_xy_goal_pos': [0.9, 0.6],
            'mover_xy_start_pos': [[0.2, 0.2], [1.0, 1.0]],
        }
        with pytest.raises(ValueError, match=message):
            env.reset(seed=0, options={**options, **override})
    finally:
        env.close()


@pytest.mark.parametrize('yaw', [0.0, 0.2])
def test_boundary_clearance_distinguishes_hollow_and_solid_objects(yaw):
    """Preserve a rotated frame's interior ring, but reject a solid footprint covering the system hole."""
    layout = np.ones((7, 7))
    layout[2, 2] = 0
    env = StateBasedGlobalPushingEnv(layout_tiles=layout, render_mode=None)
    options = {
        'object_type': 'o_shape',
        'object_width': 0.2,
        'object_height': 0.2,
        'object_segment_width': 0.02,
        'object_start_yaw': yaw,
        'object_goal_yaw': 0.0,
        'object_xy_start_pos': [0.6, 0.6],
        'object_xy_goal_pos': [1.2, 1.2],
        'mover_xy_start_pos': [[0.2, 0.2]],
    }
    try:
        _, info = env.reset(seed=0, options=options)
        assert info['object_boundary_distance'] == pytest.approx(0.16 - 0.12 * (np.cos(yaw) + np.sin(yaw)))
        with pytest.raises(ValueError, match='object_xy_start_pos'):
            env.reset(seed=0, options={**options, 'object_type': 'square_box'})
    finally:
        env.close()


@pytest.mark.parametrize('learn_pose, object_centric_obs', [(False, False), (True, False), (True, True)])
def test_reload_updates_boundary_geometry_without_duplicate_reset_builds(monkeypatch, learn_pose, object_centric_obs):
    """Refresh geometry after direct edits, reuse it for pose-only reloads, and build once per initialization/reset."""
    builds = 0
    original = StateBasedGlobalPushingEnv._cache_object_footprint

    def counted_build(env):
        nonlocal builds
        builds += 1
        original(env)

    monkeypatch.setattr(StateBasedGlobalPushingEnv, '_cache_object_footprint', counted_build)
    env = StateBasedGlobalPushingEnv(
        layout_tiles=np.ones((5, 5)),
        render_mode=None,
        num_cycles=1,
        std_noise=0.0,
        learn_pose=learn_pose,
        object_centric_obs=object_centric_obs,
    )
    options = {
        'object_type': 'box',
        'object_width': 0.06,
        'object_height': 0.04,
        'object_start_yaw': 0.0,
        'object_goal_yaw': 0.0,
        'object_xy_start_pos': [0.35, 0.35],
        'object_xy_goal_pos': [0.9, 0.9],
        'mover_xy_start_pos': [[0.15, 0.85]],
    }
    try:
        assert builds == 1
        _, info = env.reset(seed=7, options=options)
        assert builds == 2
        assert info['object_goal_boundary_distance'] == pytest.approx(0.24)
        changes = [
            ({'object_width': 0.1}, 0.2),
            ({'object_height': 0.12}, 0.18),
            ({'object_type': 'cylinder', 'object_radius': 0.07}, 0.23),
            ({'object_radius': 0.09}, 0.21),
            ({'object_type': 'o_shape', 'object_segment_width': 0.01}, 0.18),
            ({'object_segment_width': 0.02}, 0.18),
        ]
        for expected_builds, (parameters, expected_distance) in enumerate(changes, start=3):
            for name, value in parameters.items():
                setattr(env, name, value)
            env.reload_model(mover_start_xy_pos=np.asarray(options['mover_xy_start_pos']))
            assert builds == expected_builds
            _, _, _, _, info = env.step(np.zeros(env.action_space.shape))
            assert info['object_goal_boundary_distance'] == pytest.approx(expected_distance)
            if learn_pose:
                np.testing.assert_array_equal(env._episode_object_geoms, env._geoms('object'))
        assert env._object_footprint.area == pytest.approx(0.0288)

        # Pose, mass and depth updates affect the model/goal but not the local planar footprint.
        env.object_xy_goal_pos = np.array([1.05, 0.8])
        env.object_goal_yaw = np.pi / 2
        env.object_mass = 1.2
        env.object_depth = 0.008
        env.reload_model(mover_start_xy_pos=np.asarray(options['mover_xy_start_pos']))
        assert builds == 8
        assert env._object_goal_boundary_distance == pytest.approx(0.03)
        assert env.model.body('object').mass[0] == pytest.approx(1.2)
        if learn_pose:
            np.testing.assert_allclose(env._episode_goal_poly.centroid.coords[0], env.object_xy_goal_pos, atol=1e-12)
            np.testing.assert_array_equal(env._episode_object_geoms, env._geoms('object'))
            assert env._episode_outline.area == pytest.approx(0.0288)

        _, info = env.reset(seed=7, options=options)
        assert builds == 9
        assert info['object_goal_boundary_distance'] == pytest.approx(0.24)
    finally:
        env.close()


def test_impedance_control_uses_current_kinematics():
    """Each control cycle should match a step with explicitly refreshed kinematics."""
    env = StateBasedGlobalPushingEnv(num_movers=2, render_mode=None, num_cycles=1, learn_mover_c_rotation=True)
    try:
        action = np.full(env.action_space.shape, 0.5, dtype=np.float32)
        states = []
        for refresh in (False, True):
            env.reset(seed=42)
            for _ in range(5):
                if refresh:
                    mujoco.mj_forward(env.model, env.data)
                env.step(action)
            spec = mujoco.mjtState.mjSTATE_INTEGRATION
            state = np.empty(mujoco.mj_stateSize(env.model, spec))
            mujoco.mj_getState(env.model, env.data, state, spec)
            states.append(state)
        np.testing.assert_array_equal(*states)
    finally:
        env.close()


@pytest.mark.parametrize('rotation', [False, True])
def test_commanded_acceleration_observation(rotation):
    """Check actuator order and the acceleration block after one cycle from rest."""
    env = StateBasedGlobalPushingEnv(num_movers=2, render_mode=None, num_cycles=1, learn_jerk=True, learn_mover_c_rotation=rotation)
    try:
        env.reset(seed=42)
        action = np.array([[10.0, -20.0], [-30.0, 40.0]])
        if rotation:
            action = np.column_stack((action, [0.02, -0.01]))
        obs, *_ = env.step(action.ravel())
        expected = action * env.cycle_time
        np.testing.assert_allclose(env.get_mover_set_acc(), expected)
        np.testing.assert_allclose(obs['observation'][-expected.size :], expected.ravel())
        if rotation:
            np.testing.assert_allclose(env.get_mover_qvel(env.mover_names)[:, -1:], expected[:, 2:] * env.cycle_time)
            # Zero jerk preserves the commanded acceleration.
            env.step(np.zeros_like(action).ravel())
            np.testing.assert_allclose(env.get_mover_set_acc(), expected)
            np.testing.assert_allclose(env.get_mover_qvel(env.mover_names)[:, -1:], 2 * expected[:, 2:] * env.cycle_time)

        env.reset(seed=43)
        np.testing.assert_array_equal(env.get_mover_set_acc(), np.zeros_like(expected))
        if rotation:
            # A measured angular acceleration must not feed back into the jerk command.
            env.data.qacc[env.mover_qvel_qacc_indices[:, -1]] = [0.1, -0.1]
            env.step(np.zeros_like(action).ravel())
            np.testing.assert_array_equal(env.data.ctrl[env.mover_actuator_c_ids], np.zeros(env.num_movers))
    finally:
        env.close()


@pytest.mark.parametrize('learn_jerk', [False, True])
def test_velocity_limits_use_measured_xy_and_c(learn_jerk):
    env = StateBasedGlobalPushingEnv(
        num_movers=2,
        render_mode=None,
        num_cycles=1,
        std_noise=0.0,
        learn_jerk=learn_jerk,
        learn_mover_c_rotation=True,
        v_max_xy=0.00015,
        v_max_c=0.00015,
        j_max_xy=100.0,
        j_max_c=100.0,
    )
    try:
        env.reset(seed=42)
        direction = np.array([[0.6, 0.8, 1.0], [-0.8, 0.6, -1.0]])
        action = direction * (100.0 if learn_jerk else 0.1)

        # A stopped mover must be able to accelerate again on all axes.
        limits = np.array([env.v_max_xy, env.v_max_xy, env.v_max_c])
        for speed, expected_acc in [(limits, 0.0), (0.0, 0.1)]:
            env.data.qvel[env.mover_qvel_qacc_indices[:, [0, 1, -1]]] = direction * speed
            obs, *_ = env.step(action.ravel())
            ids = np.column_stack((env.mover_actuator_x_ids, env.mover_actuator_y_ids, env.mover_actuator_c_ids))
            acc = env.get_mover_set_acc() if learn_jerk else env.data.ctrl[ids]
            np.testing.assert_allclose(acc, direction * expected_acc, atol=1e-12)
            measured = env.get_mover_qvel(env.mover_names, add_noise=False)[:, [0, 1, -1]]
            np.testing.assert_allclose(obs['observation'][8:14].reshape(2, 3), measured)

        env.reset(seed=43)
        np.testing.assert_array_equal(env.get_mover_qvel(env.mover_names)[:, -1:], np.zeros((2, 1)))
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
        (2, 0.628, 100, 1, True, True),
        (2, 0.628, 100, 1, True, False),
        (2, 0.628, 100, 1, False, True),
        (2, 1.237, 100, 1, True, True),
        (2, 0.628, -100, 1, True, True),
        (2, 0.628, -100, 1, True, False),
        (2, 0.628, -100, 1, False, True),
        (2, 1.237, -100, 1, True, True),
        (2, 0.628, 100, 42, True, True),
        (2, 1.237, 100, 42, True, True),
        (2, 0.628, -100, 42, True, True),
        (2, 1.237, -100, 42, True, True),
        (2, 0.628, 150, 1, True, True),
        (2, 0.628, 150, 1, True, False),
        (2, 0.628, 150, 1, False, True),
        (2, 1.237, 150, 1, True, True),
        (2, 0.628, -150, 1, True, True),
        (2, 0.628, -150, 1, True, False),
        (2, 0.628, -150, 1, False, True),
        (2, 1.237, -150, 1, True, True),
        (2, 0.628, 150, 42, True, True),
        (2, 1.237, 150, 42, True, True),
        (2, 0.628, -150, 42, True, True),
        (2, 1.237, -150, 42, True, True),
    ],
)
def test_xy_jerk_actuator(num_movers, mover_mass, jerk, num_cycles, test_x, test_y):
    # environment
    v_max = 0.01  # [m/s]
    a_max = 0.2  # [m/s²]
    j_max = 150  # [m/s³]
    learn_jerk = True
    collision_shape = 'box'
    collision_size = np.array([0.113 / 2 + 1e-6, 0.113 / 2 + 1e-6])
    collision_offset = 0.0
    collision_offset_wall = 0.0

    mover_params = {'size': np.array([0.113 / 2, 0.113 / 2, 0.012 / 2]), 'mass': mover_mass}

    collision_params = {
        'shape': collision_shape,
        'size': collision_size,
        'offset': collision_offset,
        'offset_wall': collision_offset_wall,
    }

    env = StateBasedGlobalPushingEnv(
        num_movers=num_movers,
        layout_tiles=np.ones((9, 9)),
        mover_params=mover_params,
        std_noise=0.0,
        collision_params=collision_params,
        render_mode=None,
        render_every_cycle=False,
        num_cycles=num_cycles,
        v_max_xy=v_max,
        a_max_xy=a_max,
        j_max_xy=j_max,
        learn_jerk=learn_jerk,
        use_mj_passive_viewer=False,
    )
    if num_movers == 1:
        mover_start_xy_pos = np.array([[0.72, 0.36]])
    elif num_movers == 2:
        mover_start_xy_pos = np.array([[0.96, 0.96], [1.2, 1.2]])
    env.reload_model(mover_start_xy_pos=mover_start_xy_pos)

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
        (2, 0.628, 0.15, 1, True, True),
        (2, 0.628, 0.15, 1, True, False),
        (2, 0.628, 0.15, 1, False, True),
        (2, 1.237, 0.15, 1, True, True),
        (2, 0.628, -0.15, 1, True, True),
        (2, 0.628, -0.15, 1, True, False),
        (2, 0.628, -0.15, 1, False, True),
        (2, 1.237, -0.15, 1, True, True),
        (2, 0.628, 0.15, 42, True, True),
        (2, 1.237, 0.15, 42, True, True),
        (2, 0.628, -0.15, 42, True, True),
        (2, 1.237, -0.15, 42, True, True),
        (2, 0.628, 0.2, 1, True, True),
        (2, 0.628, 0.2, 1, True, False),
        (2, 0.628, 0.2, 1, False, True),
        (2, 1.237, 0.2, 1, True, True),
        (2, 0.628, -0.2, 1, True, True),
        (2, 0.628, -0.2, 1, True, False),
        (2, 0.628, -0.2, 1, False, True),
        (2, 1.237, -0.2, 1, True, True),
        (2, 0.628, 0.2, 42, True, True),
        (2, 1.237, 0.2, 42, True, True),
        (2, 0.628, -0.2, 42, True, True),
        (2, 1.237, -0.2, 42, True, True),
    ],
)
def test_xy_acceleration_actuator(num_movers, mover_mass, acc, num_cycles, test_x, test_y):
    # environment
    v_max = 0.01  # [m/s]
    a_max = 0.2  # [m/s²]
    j_max = 150  # [m/s³]
    learn_jerk = False
    collision_shape = 'box'
    collision_size = np.array([0.113 / 2 + 1e-6, 0.113 / 2 + 1e-6])
    collision_offset = 0.0
    collision_offset_wall = 0.0

    mover_params = {'size': np.array([0.113 / 2, 0.113 / 2, 0.012 / 2]), 'mass': mover_mass}

    collision_params = {
        'shape': collision_shape,
        'size': collision_size,
        'offset': collision_offset,
        'offset_wall': collision_offset_wall,
    }

    env = StateBasedGlobalPushingEnv(
        num_movers=num_movers,
        layout_tiles=np.ones((9, 9)),
        mover_params=mover_params,
        std_noise=0.0,
        collision_params=collision_params,
        render_mode=None,
        render_every_cycle=False,
        num_cycles=num_cycles,
        v_max_xy=v_max,
        a_max_xy=a_max,
        j_max_xy=j_max,
        learn_jerk=learn_jerk,
        use_mj_passive_viewer=False,
    )

    if num_movers == 1:
        mover_start_xy_pos = np.array([[0.72, 0.36]])
    elif num_movers == 2:
        mover_start_xy_pos = np.array([[0.96, 0.96], [1.2, 1.2]])
    env.reload_model(mover_start_xy_pos=mover_start_xy_pos)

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


@pytest.mark.parametrize(
    'num_movers, mover_mass, acc, num_cycles, p_max_c',
    [
        (1, 0.628, 122.0, 1, None),
        (1, 0.628, -122.0, 1, None),
        (1, 0.628, 61.0, 1, None),
        (1, 0.628, -61.0, 1, None),
        (2, 0.628, 122.0, 1, None),
        (2, 0.628, -122.0, 1, None),
        (2, 0.628, 61.0, 1, None),
        (2, 0.628, -61.0, 1, None),
        (1, 1.237, 122.0, 1, None),
        (1, 1.237, -122.0, 1, None),
        (1, 1.237, 61.0, 1, None),
        (1, 1.237, -61.0, 1, None),
        (2, 1.237, 122.0, 1, None),
        (2, 1.237, -122.0, 1, None),
        (2, 1.237, 61.0, 1, None),
        (2, 1.237, -61.0, 1, None),
        (1, 0.628, 122.0, 42, None),
        (1, 0.628, -122.0, 42, None),
        (1, 0.628, 61.0, 42, None),
        (1, 0.628, -61.0, 42, None),
        (2, 0.628, 122.0, 42, None),
        (2, 0.628, -122.0, 42, None),
        (2, 0.628, 61.0, 42, None),
        (2, 0.628, -61.0, 42, None),
        (1, 1.237, 122.0, 42, None),
        (1, 1.237, -122.0, 42, None),
        (1, 1.237, 61.0, 42, None),
        (1, 1.237, -61.0, 42, None),
        (2, 1.237, 122.0, 42, None),
        (2, 1.237, -122.0, 42, None),
        (2, 1.237, 61.0, 42, None),
        (2, 1.237, -61.0, 42, None),
        #
        (1, 0.628, 122.0, 1, np.deg2rad(10)),
        (1, 0.628, -122.0, 1, np.deg2rad(10)),
        (1, 0.628, 61.0, 1, np.deg2rad(10)),
        (1, 0.628, -61.0, 1, np.deg2rad(10)),
        (2, 0.628, 122.0, 1, np.deg2rad(10)),
        (2, 0.628, -122.0, 1, np.deg2rad(10)),
        (2, 0.628, 61.0, 1, np.deg2rad(10)),
        (2, 0.628, -61.0, 1, np.deg2rad(10)),
        (1, 1.237, 122.0, 1, np.deg2rad(10)),
        (1, 1.237, -122.0, 1, np.deg2rad(10)),
        (1, 1.237, 61.0, 1, np.deg2rad(10)),
        (1, 1.237, -61.0, 1, np.deg2rad(10)),
        (2, 1.237, 122.0, 1, np.deg2rad(10)),
        (2, 1.237, -122.0, 1, np.deg2rad(10)),
        (2, 1.237, 61.0, 1, np.deg2rad(10)),
        (2, 1.237, -61.0, 1, np.deg2rad(10)),
        (1, 0.628, 122.0, 42, np.deg2rad(10)),
        (1, 0.628, -122.0, 42, np.deg2rad(10)),
        (1, 0.628, 61.0, 42, np.deg2rad(10)),
        (1, 0.628, -61.0, 42, np.deg2rad(10)),
        (2, 0.628, 122.0, 42, np.deg2rad(10)),
        (2, 0.628, -122.0, 42, np.deg2rad(10)),
        (2, 0.628, 61.0, 42, np.deg2rad(10)),
        (2, 0.628, -61.0, 42, np.deg2rad(10)),
        (1, 1.237, 122.0, 42, np.deg2rad(10)),
        (1, 1.237, -122.0, 42, np.deg2rad(10)),
        (1, 1.237, 61.0, 42, np.deg2rad(10)),
        (1, 1.237, -61.0, 42, np.deg2rad(10)),
        (2, 1.237, 122.0, 42, np.deg2rad(10)),
        (2, 1.237, -122.0, 42, np.deg2rad(10)),
        (2, 1.237, 61.0, 42, np.deg2rad(10)),
        (2, 1.237, -61.0, 42, np.deg2rad(10)),
    ],
)
def test_c_acceleration_actuator(num_movers, mover_mass, acc, num_cycles, p_max_c):
    # environment
    v_max = np.deg2rad(7000)  # [rad/s]
    a_max = np.deg2rad(7000)  # [rad/s²]
    j_max = np.deg2rad(35000)  # [rad/s³]
    learn_jerk = False
    collision_shape = 'box'
    collision_size = np.array([0.113 / 2 + 1e-6, 0.113 / 2 + 1e-6])
    collision_offset = 0.0
    collision_offset_wall = 0.0

    mover_params = {'size': np.array([0.113 / 2, 0.113 / 2, 0.012 / 2]), 'mass': mover_mass}

    collision_params = {
        'shape': collision_shape,
        'size': collision_size,
        'offset': collision_offset,
        'offset_wall': collision_offset_wall,
    }

    env = StateBasedGlobalPushingEnv(
        num_movers=num_movers,
        layout_tiles=np.ones((9, 9)),
        mover_params=mover_params,
        std_noise=0.0,
        collision_params=collision_params,
        render_mode=None,
        render_every_cycle=False,
        num_cycles=num_cycles,
        learn_mover_c_rotation=True,
        p_max_c=p_max_c,
        v_max_c=v_max,
        a_max_c=a_max,
        j_max_c=j_max,
        learn_jerk=learn_jerk,
        use_mj_passive_viewer=False,
    )

    if num_movers == 1:
        mover_start_xy_pos = np.array([[0.72, 0.36]])
    elif num_movers == 2:
        mover_start_xy_pos = np.array([[0.96, 0.96], [1.2, 1.2]])
    env.reload_model(mover_start_xy_pos=mover_start_xy_pos)

    num_steps = 200 if num_cycles == 1 else 10

    pos_mj_actuator = np.zeros((num_steps, num_movers))
    velo_mj_actuator = np.zeros((num_steps, num_movers))
    acc_mj_actuator = np.zeros((num_steps, num_movers))

    for step in range(0, num_steps):
        acc_c = np.array([0.0, 0.0, acc] * num_movers)

        # set acc in env
        env.step(action=acc_c)

        # measure position, velocity and acceleration
        for idx_mover in range(0, num_movers):
            qpos = env.get_mover_qpos(mover_names=env.mover_names[idx_mover], add_noise=False)
            pos_mj_actuator[step, idx_mover] = env._get_yaw_from_qpos(qpos)[0]
            velo_mj_actuator[step, idx_mover] = env.get_mover_qvel(mover_names=env.mover_names[idx_mover], add_noise=False)[0, -1]
            acc_mj_actuator[step, idx_mover] = env.get_mover_qacc(mover_names=env.mover_names[idx_mover], add_noise=False)[0, -1]

            if p_max_c is not None:
                assert np.abs(pos_mj_actuator[step, idx_mover]) < p_max_c + np.deg2rad(0.5)
            assert velo_mj_actuator[step, idx_mover] < env.v_max_c + 0.001

    env.close()


def test_c_acceleration_brakes_to_rest_at_angle_limits():
    """Check both directions at every cycle, including the first braking command."""
    env = StateBasedGlobalPushingEnv(
        num_movers=2,
        layout_tiles=np.ones((9, 9)),
        render_mode=None,
        num_cycles=1,
        std_noise=0.0,
        learn_jerk=False,
        learn_mover_c_rotation=True,
        p_max_c=np.pi,
    )
    try:
        env.reload_model(mover_start_xy_pos=np.array([[0.96, 0.96], [1.2, 1.2]]))
        action = np.array([0.0, 0.0, 5.0, 0.0, 0.0, -5.0])
        yaw = np.zeros(2)
        for _ in range(1200):
            env.step(action)
            assert np.max(np.abs(env.data.ctrl[env.mover_actuator_c_ids])) <= env.a_max_c
            # Integrate measured velocity to detect overshoot across the +/-pi wrap.
            yaw += env.get_mover_qvel(env.mover_names, add_noise=False)[:, -1] * env.cycle_time
            assert np.max(np.abs(yaw)) <= env.p_max_c + 1e-10
        np.testing.assert_allclose(yaw, [np.pi, -np.pi], rtol=0.0, atol=1e-10)
        np.testing.assert_allclose(env.get_mover_qvel(env.mover_names)[:, -1], 0.0, atol=1e-10)
    finally:
        env.close()


def test_mesh_mover_stays_level_through_full_c_rotation():
    """The mesh principal axes differ from the mover axes. Check free yaw through the +/-pi wrap."""
    env = StateBasedGlobalPushingEnv(
        num_movers=2,
        layout_tiles=np.ones((4, 3)),
        mover_params={
            'shape': 'mesh',
            'mesh': {'mover_stl_path': 'beckhoff_apm4220_mover', 'bumper_stl_path': 'beckhoff_apm4220_bumper'},
            'mass': 0.605,
            'bumper_mass': 0.034,
        },
        collision_params={'shape': 'box', 'size': np.full(2, 0.113 / 2 + 1e-6), 'offset': 0.0, 'offset_wall': 0.0},
        use_profile_frame=True,
        learn_mover_c_rotation=True,
        learn_jerk=False,
        num_cycles=1,
        render_mode=None,
    )
    try:
        env.reset(seed=42)
        action = np.array([0, 0, 0, 0, 0, -5])
        for step in range(1, 1701):
            env.step(action)
            velocity = env.get_mover_qvel(env.mover_names[-1], add_noise=False)[0]
            assert abs(velocity[5] + 5 * step * env.cycle_time) < 1e-5
            assert np.linalg.norm(velocity[3:5]) < 1e-3
    finally:
        env.close()


@pytest.mark.parametrize('a_max_c', [122.17305, 5.2])
def test_c_jerk_brakes_to_rest_at_angle_limits(a_max_c):
    """Cover both triangular braking and braking with a constant deceleration phase."""
    env = StateBasedGlobalPushingEnv(
        num_movers=2,
        layout_tiles=np.ones((9, 9)),
        render_mode=None,
        num_cycles=1,
        std_noise=0.0,
        learn_jerk=True,
        learn_mover_c_rotation=True,
        p_max_c=np.deg2rad(10),
        a_max_c=a_max_c,
    )
    try:
        env.reload_model(mover_start_xy_pos=np.array([[0.96, 0.96], [1.2, 1.2]]))
        for direction in (1, -1):
            signs = np.array([direction, -direction])
            action = np.zeros((2, 3))
            action[:, 2] = signs * 122.0
            for _ in range(750):
                env.step(action.ravel())
                yaw = env._get_yaw_from_qpos(env.get_mover_qpos(mover_names=env.mover_names, add_noise=False))
                assert np.max(np.abs(yaw)) <= env.p_max_c + 1e-10
                assert np.min(signs * env.get_mover_qvel(env.mover_names)[:, -1]) >= -1e-10
                assert np.max(np.abs(env.get_mover_set_acc()[:, 2])) <= env.a_max_c + 1e-10
                assert np.max(np.abs(env.data.ctrl[env.mover_actuator_c_ids])) <= env.j_max_c

            np.testing.assert_allclose(yaw, signs * env.p_max_c, atol=1e-6)
            np.testing.assert_allclose(env.get_mover_qvel(env.mover_names)[:, -1], 0.0, atol=1e-10)
            np.testing.assert_allclose(env.get_mover_set_acc()[:, 2], 0.0, atol=1e-10)
    finally:
        env.close()


@pytest.mark.parametrize(
    'num_movers, mover_mass, jerk, num_cycles, p_max_c',
    [
        (1, 0.628, 122.0, 1, None),
        (1, 0.628, -122.0, 1, None),
        (1, 0.628, 61.0, 1, None),
        (1, 0.628, -61.0, 1, None),
        (2, 0.628, 122.0, 1, None),
        (2, 0.628, -122.0, 1, None),
        (2, 0.628, 61.0, 1, None),
        (2, 0.628, -61.0, 1, None),
        (1, 1.237, 122.0, 1, None),
        (1, 1.237, -122.0, 1, None),
        (1, 1.237, 61.0, 1, None),
        (1, 1.237, -61.0, 1, None),
        (2, 1.237, 122.0, 1, None),
        (2, 1.237, -122.0, 1, None),
        (2, 1.237, 61.0, 1, None),
        (2, 1.237, -61.0, 1, None),
        (1, 0.628, 122.0, 42, None),
        (1, 0.628, -122.0, 42, None),
        (1, 0.628, 61.0, 42, None),
        (1, 0.628, -61.0, 42, None),
        (2, 0.628, 122.0, 42, None),
        (2, 0.628, -122.0, 42, None),
        (2, 0.628, 61.0, 42, None),
        (2, 0.628, -61.0, 42, None),
        (1, 1.237, 122.0, 42, None),
        (1, 1.237, -122.0, 42, None),
        (1, 1.237, 61.0, 42, None),
        (1, 1.237, -61.0, 42, None),
        (2, 1.237, 122.0, 42, None),
        (2, 1.237, -122.0, 42, None),
        (2, 1.237, 61.0, 42, None),
        (2, 1.237, -61.0, 42, None),
        #
        (1, 0.628, 122.0, 1, np.deg2rad(10)),
        (1, 0.628, -122.0, 1, np.deg2rad(10)),
        (1, 0.628, 61.0, 1, np.deg2rad(10)),
        (1, 0.628, -61.0, 1, np.deg2rad(10)),
        (2, 0.628, 122.0, 1, np.deg2rad(10)),
        (2, 0.628, -122.0, 1, np.deg2rad(10)),
        (2, 0.628, 61.0, 1, np.deg2rad(10)),
        (2, 0.628, -61.0, 1, np.deg2rad(10)),
        (1, 1.237, 122.0, 1, np.deg2rad(10)),
        (1, 1.237, -122.0, 1, np.deg2rad(10)),
        (1, 1.237, 61.0, 1, np.deg2rad(10)),
        (1, 1.237, -61.0, 1, np.deg2rad(10)),
        (2, 1.237, 122.0, 1, np.deg2rad(10)),
        (2, 1.237, -122.0, 1, np.deg2rad(10)),
        (2, 1.237, 61.0, 1, np.deg2rad(10)),
        (2, 1.237, -61.0, 1, np.deg2rad(10)),
        (1, 0.628, 122.0, 42, np.deg2rad(10)),
        (1, 0.628, -122.0, 42, np.deg2rad(10)),
        (1, 0.628, 61.0, 42, np.deg2rad(10)),
        (1, 0.628, -61.0, 42, np.deg2rad(10)),
        (2, 0.628, 122.0, 42, np.deg2rad(10)),
        (2, 0.628, -122.0, 42, np.deg2rad(10)),
        (2, 0.628, 61.0, 42, np.deg2rad(10)),
        (2, 0.628, -61.0, 42, np.deg2rad(10)),
        (1, 1.237, 122.0, 42, np.deg2rad(10)),
        (1, 1.237, -122.0, 42, np.deg2rad(10)),
        (1, 1.237, 61.0, 42, np.deg2rad(10)),
        (1, 1.237, -61.0, 42, np.deg2rad(10)),
        (2, 1.237, 122.0, 42, np.deg2rad(10)),
        (2, 1.237, -122.0, 42, np.deg2rad(10)),
        (2, 1.237, 61.0, 42, np.deg2rad(10)),
        (2, 1.237, -61.0, 42, np.deg2rad(10)),
    ],
)
def test_c_jerk_actuator(num_movers, mover_mass, jerk, num_cycles, p_max_c):
    # environment
    v_max = np.deg2rad(7000)  # [rad/s]
    a_max = np.deg2rad(7000)  # [rad/s²]
    j_max = np.deg2rad(35000)  # [rad/s³]
    learn_jerk = True
    collision_shape = 'box'
    collision_size = np.array([0.113 / 2 + 1e-6, 0.113 / 2 + 1e-6])
    collision_offset = 0.0
    collision_offset_wall = 0.0

    mover_params = {'size': np.array([0.113 / 2, 0.113 / 2, 0.012 / 2]), 'mass': mover_mass}

    collision_params = {
        'shape': collision_shape,
        'size': collision_size,
        'offset': collision_offset,
        'offset_wall': collision_offset_wall,
    }

    env = StateBasedGlobalPushingEnv(
        num_movers=num_movers,
        layout_tiles=np.ones((9, 9)),
        mover_params=mover_params,
        std_noise=0.0,
        collision_params=collision_params,
        render_mode=None,
        render_every_cycle=False,
        num_cycles=num_cycles,
        learn_mover_c_rotation=True,
        p_max_c=p_max_c,
        v_max_c=v_max,
        a_max_c=a_max,
        j_max_c=j_max,
        learn_jerk=learn_jerk,
        use_mj_passive_viewer=False,
    )

    if num_movers == 1:
        mover_start_xy_pos = np.array([[0.72, 0.36]])
    elif num_movers == 2:
        mover_start_xy_pos = np.array([[0.96, 0.96], [1.2, 1.2]])
    env.reload_model(mover_start_xy_pos=mover_start_xy_pos)

    num_steps = 200 if num_cycles == 1 else 10

    pos_mj_actuator = np.zeros((num_steps, num_movers))
    velo_mj_actuator = np.zeros((num_steps, num_movers))
    acc_mj_actuator = np.zeros((num_steps, num_movers))

    for step in range(0, num_steps):
        acc_c = np.array([0.0, 0.0, jerk] * num_movers)

        # set acc in env
        env.step(action=acc_c)

        # measure position, velocity and acceleration
        for idx_mover in range(0, num_movers):
            qpos = env.get_mover_qpos(mover_names=env.mover_names[idx_mover], add_noise=False)
            pos_mj_actuator[step, idx_mover] = env._get_yaw_from_qpos(qpos)[0]
            velo_mj_actuator[step, idx_mover] = env.get_mover_qvel(mover_names=env.mover_names[idx_mover], add_noise=False)[0, -1]
            acc_mj_actuator[step, idx_mover] = env.get_mover_qacc(mover_names=env.mover_names[idx_mover], add_noise=False)[0, -1]

            if p_max_c is not None:
                assert np.abs(pos_mj_actuator[step, idx_mover]) < p_max_c + np.deg2rad(0.5)
            assert velo_mj_actuator[step, idx_mover] < env.v_max_c + 0.001

    env.close()
