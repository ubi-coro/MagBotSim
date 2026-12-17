##########################################################
# Copyright (c) 2024 Lara Bergmann, Bielefeld University #
##########################################################

from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from shapely.geometry import box
from shapely.ops import unary_union

from magbotsim import BasicMagBotEnv, BasicMagBotMultiAgentEnv, BasicMagBotSingleAgentEnv

CHECKS = ('check_wall_collision', 'check_mover_collision', 'check_mover_rotation')


def _poses(xy, yaw=0.0):
    qpos = np.zeros((len(xy), 7))
    qpos[:, :2] = xy
    qpos[:, 3] = np.cos(np.asarray(yaw) / 2)
    qpos[:, 6] = np.sin(np.asarray(yaw) / 2)
    return qpos


def _check(env, method, qpos, names=None, size=None, **kwargs):
    if names is None:
        names = env.mover_names
    if method != 'check_mover_rotation':
        kwargs['c_size'] = env.c_size if size is None else size
    return getattr(env, method)(mover_names=names, mover_qpos=qpos, **kwargs)


@pytest.fixture
def checker():
    env = BasicMagBotEnv(layout_tiles=np.ones((2, 2)), num_movers=2, build_model=False)
    yield env
    env.close()


def test_model_free_skips_simulation_and_rendering(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail('Model-free checks must not build or access a simulation or viewer.')

    monkeypatch.setattr(mujoco, 'MjModel', SimpleNamespace(from_xml_string=forbidden))
    monkeypatch.setattr(mujoco, 'MjData', forbidden)
    monkeypatch.setattr(mujoco, 'mj_step', forbidden)
    monkeypatch.setattr(BasicMagBotEnv, '_custom_xml_string_callback', forbidden)
    monkeypatch.setattr(BasicMagBotEnv, 'generate_model_xml_string', forbidden)
    monkeypatch.setattr(BasicMagBotEnv, '_render_callback', forbidden)
    monkeypatch.setattr('magbotsim.basic_magbot_env.rendering.MujocoViewerCollection', forbidden)

    env = BasicMagBotEnv(layout_tiles=np.ones((2, 2)), num_movers=2, build_model=False)
    try:
        assert env.model is None and env.data is None
        assert env.render_mode is None
        assert env.mover_names == ['mover_0', 'mover_1']
        qpos = _poses([[0.12, 0.12], [0.36, 0.36]])
        original_qpos = qpos.copy()
        rng_state = env.rng_noise.bit_generator.state
        np.testing.assert_array_equal(_check(env, CHECKS[0], qpos, add_qpos_noise=True), [0, 0])
        assert not _check(env, CHECKS[1], qpos, add_qpos_noise=True)
        np.testing.assert_array_equal(_check(env, CHECKS[2], qpos, add_qpos_noise=True), [False, False])
        np.testing.assert_array_equal(qpos, original_qpos)
        assert env.rng_noise.bit_generator.state == rng_state
        assert env.render() is None
        assert env.window_viewer_is_running() is False
    finally:
        env.close()
        env.close()


@pytest.mark.parametrize('shape', ['mesh', ['box', 'mesh']])
@pytest.mark.parametrize('collision_shape, size', [('circle', 0.11), ('box', np.array([0.08, 0.09]))])
@pytest.mark.parametrize('mesh_config', [False, True])
def test_model_free_ignores_physical_mesh_geometry(monkeypatch, shape, collision_shape, size, mesh_config):
    def forbidden(*args, **kwargs):
        pytest.fail('Model-free checks must not resolve physical dimensions, mesh files or build a model.')

    monkeypatch.setattr(BasicMagBotEnv, '_resolve_mover_size', forbidden)
    monkeypatch.setattr(BasicMagBotEnv, '_resolve_mover_mesh_path', forbidden)
    monkeypatch.setattr(mujoco, 'MjModel', SimpleNamespace(from_xml_string=forbidden))
    monkeypatch.setattr(mujoco, 'MjData', forbidden)
    monkeypatch.setattr('magbotsim.basic_magbot_env.logger.warn', forbidden)
    mover_params = {'shape': shape}
    if mesh_config:
        mover_params.update(
            mesh={'mover_stl_path': '/missing/mover.stl', 'bumper_stl_path': '/missing/bumper.stl', 'scale': np.ones(3) * 10},
            size=np.ones(3),
            bumper_mass=0.1,
        )
    config = dict(
        layout_tiles=np.ones((2, 2)),
        num_movers=2,
        collision_params={'shape': collision_shape, 'size': size},
        build_model=False,
    )
    mesh = BasicMagBotEnv(**config, mover_params=mover_params)
    reference = BasicMagBotEnv(**config)
    try:
        for xy, yaw in (([[0.12, 0.12], [0.36, 0.36]], 0.0), ([[0.02, 0.02], [0.03, 0.03]], np.pi / 4)):
            for method in CHECKS:
                qpos = _poses(xy, yaw)
                np.testing.assert_array_equal(_check(mesh, method, qpos), _check(reference, method, qpos))
    finally:
        mesh.close()
        reference.close()


@pytest.mark.parametrize(
    'collision_params, message',
    [
        ({'shape': 'mesh'}, 'Unexpected collision shape'),
        ({'shape': 'circle', 'size': np.ones(3)}, 'size parameter'),
        ({'shape': 'box', 'size': np.ones((3, 2))}, 'size array'),
    ],
)
def test_model_free_mesh_keeps_collision_config_validation(collision_params, message):
    with pytest.raises(AssertionError, match=message):
        BasicMagBotEnv(
            layout_tiles=np.ones((2, 2)),
            num_movers=2,
            mover_params={'shape': 'mesh'},
            collision_params=collision_params,
            build_model=False,
        )


@pytest.mark.parametrize('build_model', [False, True])
@pytest.mark.parametrize('shape, size_shape', [('circle', ()), ('circle', (2,)), ('box', (2,)), ('box', (2, 2))])
@pytest.mark.parametrize('invalid', [0.0, -0.1, np.nan, np.inf, -np.inf])
def test_collision_config_rejects_invalid_sizes(build_model, shape, size_shape, invalid):
    size = np.full(size_shape, 0.11)
    size.flat[-1] = invalid
    size = float(size) if size_shape == () else size
    with pytest.raises(ValueError, match=r'size.*finite positive'):
        BasicMagBotEnv(
            layout_tiles=np.ones((2, 2)),
            num_movers=2,
            render_mode=None,
            build_model=build_model,
            collision_params={'shape': shape, 'size': size},
        )


@pytest.mark.parametrize('build_model', [False, True])
@pytest.mark.parametrize('parameter', ['offset', 'offset_wall'])
@pytest.mark.parametrize('invalid', [-0.1, np.nan, np.inf, -np.inf])
def test_collision_config_rejects_invalid_offsets(build_model, parameter, invalid):
    with pytest.raises(ValueError, match=f'{parameter}.*finite and non-negative'):
        BasicMagBotEnv(
            layout_tiles=np.ones((2, 2)),
            num_movers=2,
            render_mode=None,
            build_model=build_model,
            mover_params={'shape': 'mesh'} if not build_model else None,
            collision_params={parameter: invalid},
        )


@pytest.fixture(params=[False, True])
def rotation_checker(request):
    env = BasicMagBotEnv(layout_tiles=np.ones((2, 2)), num_movers=2, render_mode=None, build_model=request.param)
    yield env
    env.close()


@pytest.mark.parametrize('parameter', ['max_yaw_deviation', 'tol'])
@pytest.mark.parametrize('invalid', [-0.1, np.nan, np.inf, -np.inf])
def test_rotation_rejects_invalid_limits(rotation_checker, parameter, invalid):
    qpos = _poses([[0.18, 0.18], [0.12, 0.12]], np.pi / 4)
    with pytest.raises(ValueError, match=f'{parameter} must be finite and non-negative'):
        _check(rotation_checker, 'check_mover_rotation', qpos, **{parameter: invalid})
    if parameter == 'tol':
        with pytest.raises(ValueError, match='tol must be finite and non-negative'):
            rotation_checker.full_rotation_possible(qpos, tol=invalid)


@pytest.mark.parametrize('limit, expected', [(0.0, True), (np.deg2rad(10.0), True), (np.pi / 2, False)])
def test_rotation_accepts_valid_limits_including_zero(rotation_checker, limit, expected):
    qpos = _poses([[0.18, 0.18], [0.12, 0.12]], np.pi / 4)
    np.testing.assert_array_equal(
        _check(rotation_checker, 'check_mover_rotation', qpos, max_yaw_deviation=limit, tol=0.0), [expected, False]
    )
    np.testing.assert_array_equal(rotation_checker.full_rotation_possible(qpos, tol=0.0), [False, True])


@pytest.mark.parametrize('method', CHECKS)
@pytest.mark.parametrize('num_movers', [1, 2])
def test_model_free_requires_explicit_poses(method, num_movers):
    env = BasicMagBotEnv(layout_tiles=np.ones((2, 2)), num_movers=num_movers, build_model=False)
    try:
        with pytest.raises(ValueError, match='mover_qpos is required'):
            _check(env, method, None)
    finally:
        env.close()


@pytest.mark.parametrize('method', CHECKS)
@pytest.mark.parametrize('num_movers, num_poses', [(1, 1), (1, 2), (2, 1), (2, 2), (2, 3)])
def test_model_free_pose_count_limit(method, num_movers, num_poses):
    env = BasicMagBotEnv(layout_tiles=np.ones((2, 2)), num_movers=num_movers, build_model=False)
    try:
        qpos = _poses([[0.12, 0.12]] * num_poses)
        names = [f'mover_{idx}' for idx in range(num_poses)]
        if num_poses > num_movers:
            with pytest.raises(ValueError, match='at most num_movers'):
                _check(env, method, qpos, names)
        else:
            expected = num_poses > 1 if method == 'check_mover_collision' else np.zeros(num_poses)
            np.testing.assert_array_equal(_check(env, method, qpos, names), expected)
    finally:
        env.close()


@pytest.mark.parametrize('method', ['get_mover_qpos', 'get_mover_qvel', 'get_mover_qacc', 'update_cached_mover_mujoco_data'])
def test_model_free_rejects_simulation_state_access(checker, method):
    args = () if method == 'update_cached_mover_mujoco_data' else (checker.mover_names,)
    with pytest.raises(RuntimeError, match='build_model=False'):
        getattr(checker, method)(*args)


@pytest.mark.parametrize('method', CHECKS)
@pytest.mark.parametrize('invalid', ['shape', 'count', 'nan', 'inf', 'zero_quaternion', 'nonunit_quaternion'])
def test_model_free_validates_external_poses(checker, method, invalid):
    qpos = _poses([[0.12, 0.12], [0.36, 0.36]])
    message = 'unit quaternions'
    if invalid == 'shape':
        qpos = qpos[:, :6]
        message = 'shape'
    elif invalid == 'count':
        qpos = qpos[:1]
        message = 'shape'
    elif invalid in ('nan', 'inf'):
        qpos[0, 0] = float(invalid)
        message = 'finite'
    elif invalid == 'zero_quaternion':
        qpos[0, 3:] = 0
    else:
        qpos[0, 3] = 2
    with pytest.raises(ValueError, match=message):
        _check(checker, method, qpos)


@pytest.mark.parametrize('method', CHECKS[:2])
@pytest.mark.parametrize('shape', ['circle', 'box'])
@pytest.mark.parametrize('invalid', ['count', 'negative', 'nan'])
def test_model_free_validates_collision_sizes(checker, method, shape, invalid):
    checker.c_shape = shape
    size = np.full((2,) if shape == 'circle' else (2, 2), 0.11)
    if invalid == 'count':
        size = size[:1]
    else:
        size[0] = -0.1 if invalid == 'negative' else np.nan
    with pytest.raises(ValueError, match='c_size'):
        _check(checker, method, _poses([[0.12, 0.12], [0.36, 0.36]]), size=size)


@pytest.mark.parametrize('shape', ['circle', 'box'])
@pytest.mark.parametrize('individual_sizes', [False, True])
@pytest.mark.parametrize('hole', [False, True])
def test_model_free_matches_simulation(shape, individual_sizes, hole):
    layout = np.ones((4, 4))
    if hole:
        layout[2, 2] = 0
    size = 0.11 if shape == 'circle' else np.array([0.08, 0.09])
    if individual_sizes:
        size = np.linspace(0.11, 0.12, 10) if shape == 'circle' else np.linspace([0.08, 0.09], [0.09, 0.1], 10)
    config = dict(
        layout_tiles=layout,
        num_movers=10,
        render_mode=None,
        collision_params={'shape': shape, 'size': size, 'offset': 0.003, 'offset_wall': 0.002},
    )
    regular = BasicMagBotEnv(**config)
    offline = BasicMagBotEnv(**config, build_model=False)
    try:
        assert isinstance(regular.model, mujoco.MjModel)
        assert isinstance(regular.data, mujoco.MjData)
        assert regular.cycle_time > 0
        assert regular.mover_names == offline.mover_names
        np.testing.assert_array_equal(regular.rotation_points, offline.rotation_points)
        # Compare external poses against actual model state, including the getter path.
        actual_qpos = regular.get_mover_qpos(regular.mover_names)
        for method in CHECKS:
            np.testing.assert_array_equal(_check(regular, method, None), _check(offline, method, actual_qpos))
        rng = np.random.default_rng(42)
        # One mover, a non-contiguous subset and all movers (spatial hash).
        for indices in ([4], [1, 4, 8], list(range(10))):
            names = [regular.mover_names[i] for i in indices]
            subset_size = size[indices] if individual_sizes else size
            for _ in range(20):
                qpos = _poses(rng.uniform(-0.02, 0.98, (len(indices), 2)), rng.uniform(-np.pi, np.pi, len(indices)))
                for method in CHECKS:
                    for offset in (False, True):
                        kwargs = {} if method == 'check_mover_rotation' else {'add_safety_offset': offset}
                        expected = _check(regular, method, qpos, names, subset_size, **kwargs)
                        actual = _check(offline, method, qpos, names, subset_size, **kwargs)
                        np.testing.assert_array_equal(actual, expected)
        # Model-dependent operations remain available with the default constructor.
        regular.update_cached_mover_mujoco_data()
        assert regular.get_mover_qvel(regular.mover_names).shape == (10, 6)
        assert regular.get_mover_qacc(regular.mover_names).shape == (10, 6)
    finally:
        regular.close()
        offline.close()


@pytest.mark.parametrize('rotation_points, expected', [(None, False), (np.empty((0, 2)), True), (np.array([[0.12, 0.12]]), False)])
def test_model_free_rotation_points(rotation_points, expected):
    env = BasicMagBotEnv(layout_tiles=np.ones((1, 1)), num_movers=1, rotation_points=rotation_points, build_model=False)
    try:
        assert _check(env, 'check_mover_rotation', _poses([[0.12, 0.12]], np.pi / 4))[0] == expected
    finally:
        env.close()


@pytest.mark.parametrize('num_movers', [1, 2])
def test_collision_check_preserves_subsequent_noisy_measurements(num_movers):
    config = dict(layout_tiles=np.ones((2, 2)), num_movers=num_movers, render_mode=None)
    env = BasicMagBotEnv(**config)
    reference = BasicMagBotEnv(**config)
    try:
        env.rng_noise = np.random.default_rng(42)
        reference.rng_noise = np.random.default_rng(42)
        # Historically a one-mover environment returns before reading poses; a subset reads them.
        if num_movers > 1:
            reference.get_mover_qpos(reference.mover_names[:1], add_noise=True)
        assert not env.check_mover_collision(env.mover_names[:1], env.c_size, add_qpos_noise=True)
        np.testing.assert_array_equal(
            env.get_mover_qpos(env.mover_names, add_noise=True),
            reference.get_mover_qpos(reference.mover_names, add_noise=True),
        )
    finally:
        env.close()
        reference.close()


@pytest.mark.parametrize(
    'num_movers, mover_params, error_expected, expected_message',
    [
        (
            1,
            {
                'shape': 'mesh',
                'mesh': {'mover_stl_path': 'beckhoff_apm4220_mover', 'bumper_stl_path': 'beckhoff_apm4220_bumper'},
                'mass': 0.639 - 0.034,
                'bumper_mass': 0.034,
            },
            False,
            '',
        ),
        (
            1,
            {
                'shape': 'mesh',
                'mesh': {'mover_stl_path': 'beckhoff_apm4220_mover', 'bumper_stl_path': None},
                'mass': 0.639,
                'bumper_mass': 0.0,
            },
            False,
            '',
        ),
        (
            1,
            {
                'shape': 'mesh',
                'mesh': {'mover_stl_path': 'beckhoff_apm4220_mover', 'bumper_stl_path': None},
                'mass': 0.639,
            },
            False,
            '',
        ),
        (
            2,
            {
                'shape': 'mesh',
                'mesh': {
                    'mover_stl_path': ['beckhoff_apm4220_mover', 'beckhoff_apm4220_mover'],
                    'bumper_stl_path': ['beckhoff_apm4220_bumper', 'beckhoff_apm4220_bumper'],
                },
                'mass': 0.639 - 0.034,
                'bumper_mass': 0.034,
            },
            False,
            '',
        ),
        (
            2,
            {
                'shape': 'mesh',
                'mesh': {
                    'mover_stl_path': ['beckhoff_apm4220_mover', 'beckhoff_apm4330_mover'],
                    'bumper_stl_path': ['beckhoff_apm4220_bumper', 'beckhoff_apm4330_bumper'],
                },
                'mass': np.array([0.639 - 0.034, 1.264 - 0.05]),
                'bumper_mass': np.array([0.034, 0.05]),
            },
            False,
            '',
        ),
        (
            1,
            {
                'shape': 'mesh',
                'mesh': {},
                'mass': 0.639 - 0.034,
                'bumper_mass': 0.034,
            },
            True,
            "Mover shape is 'mesh', but no mover mesh file is specified.",
        ),
        (
            1,
            {
                'shape': 'mesh',
                'mesh': {'mover_stl_path': 'beckhoff_apm4220_mover', 'bumper_stl_path': None},
                'mass': 0.639 - 0.034,
                'bumper_mass': 0.034,
            },
            True,
            'Mover bumper mass is != 0, but no mover bumper mesh file is specified, i.e. no bumper is used.',
        ),
        (
            1,
            {
                'shape': 'mesh',
                'mesh': {'mover_stl_path': 'beckhoff_apm4220_mover', 'bumper_stl_path': None},
                'mass': 0.639 - 0.034,
                'bumper_mass': -0.034,
            },
            True,
            'Mover bumper mass is != 0, but no mover bumper mesh file is specified, i.e. no bumper is used.',
        ),
        (
            1,
            {
                'shape': 'box',
                'size': np.array([0.113 / 2, 0.113 / 2, 0.012 / 2]),
                'mass': 0.639,
                'bumper_mass': 0.034,
            },
            True,
            'Mover bumper mass is != 0, but no mover bumper mesh file is specified, i.e. no bumper is used.',
        ),
        (
            1,
            {
                'shape': 'box',
                'size': np.array([0.113 / 2, 0.113 / 2, 0.012 / 2]),
                'mass': 0.639,
                'bumper_mass': -0.034,
            },
            True,
            'Mover bumper mass is != 0, but no mover bumper mesh file is specified, i.e. no bumper is used.',
        ),
        (1, {'shape': 'box', 'size': np.array([0.113 / 2, 0.113 / 2, 0.012 / 2]), 'mass': 0.639, 'bumper_mass': 0.0}, False, ''),
        (
            1,
            {
                'shape': 'box',
                'size': np.array([0.113 / 2, 0.113 / 2, 0.012 / 2]),
                'mass': 0.639,
            },
            False,
            '',
        ),
    ],
)
def test_bumper_config(num_movers, mover_params, error_expected, expected_message):
    collision_params = {
        'shape': 'circle',
        'size': 0.8,
        'offset': 0.0,
        'offset_wall': 0.0,
    }
    if error_expected:
        with pytest.raises(AssertionError, match=expected_message):
            env = BasicMagBotEnv(
                layout_tiles=np.ones((4, 4)),
                num_movers=num_movers,
                mover_params=mover_params,
                initial_mover_zpos=0.001,
                collision_params=collision_params,
            )
    else:
        env = BasicMagBotEnv(
            layout_tiles=np.ones((4, 4)),
            num_movers=num_movers,
            mover_params=mover_params,
            initial_mover_zpos=0.001,
            collision_params=collision_params,
        )
        mujoco.mj_step(env.model, env.data, nstep=1)


@pytest.mark.parametrize(
    'mover_params, initial_mover_zpos',
    [
        # shape box
        ({'shape': 'box', 'size': np.array([0.113 / 2, 0.113 / 2, 0.012 / 2]), 'mass': 0.63}, 0.001),
        ({'shape': 'box', 'size': np.array([0.113 / 2, 0.113 / 2, 0.012 / 2]), 'mass': 0.63}, 0.0025),
        ({'shape': 'box', 'size': np.array([0.113 / 2, 0.113 / 2, 0.012 / 2]), 'mass': 0.63}, 0.0032),
        ({'shape': 'box', 'size': np.array([0.113 / 2, 0.113 / 2, 0.012 / 2]), 'mass': 0.63}, 0.004),
        # shape cylinder
        # shape cylinder
        ({'shape': 'cylinder', 'size': np.array([0.113 / 2, 0.012 / 2, 0.01]), 'mass': 0.639}, 0.001),
        ({'shape': 'cylinder', 'size': np.array([0.113 / 2, 0.012 / 2, 0.01]), 'mass': 0.639}, 0.0025),
        ({'shape': 'cylinder', 'size': np.array([0.113 / 2, 0.012 / 2, 0.01]), 'mass': 0.639}, 0.0032),
        ({'shape': 'cylinder', 'size': np.array([0.113 / 2, 0.012 / 2, 0.01]), 'mass': 0.639}, 0.004),
        ({'shape': 'cylinder', 'size': np.array([0.155 / 2, 0.1 / 2, 0.01]), 'mass': 1.264}, 0.001),
        ({'shape': 'cylinder', 'size': np.array([0.155 / 2, 0.1 / 2, 0.01]), 'mass': 1.264}, 0.0025),
        ({'shape': 'cylinder', 'size': np.array([0.155 / 2, 0.1 / 2, 0.01]), 'mass': 1.264}, 0.0032),
        ({'shape': 'cylinder', 'size': np.array([0.155 / 2, 0.1 / 2, 0.01]), 'mass': 1.264}, 0.004),
        # mesh files Beckhoff APM4220
        (
            {
                'shape': 'mesh',
                'mesh': {'mover_stl_path': 'beckhoff_apm4220_mover', 'bumper_stl_path': 'beckhoff_apm4220_bumper'},
                'mass': 0.639 - 0.034,
                'bumper_mass': 0.034,
            },
            0.001,
        ),
        (
            {
                'shape': 'mesh',
                'mesh': {'mover_stl_path': 'beckhoff_apm4220_mover', 'bumper_stl_path': 'beckhoff_apm4220_bumper'},
                'mass': 0.639 - 0.034,
                'bumper_mass': 0.034,
            },
            0.0025,
        ),
        (
            {
                'shape': 'mesh',
                'mesh': {'mover_stl_path': 'beckhoff_apm4220_mover', 'bumper_stl_path': 'beckhoff_apm4220_bumper'},
                'mass': 0.639 - 0.034,
                'bumper_mass': 0.034,
            },
            0.0032,
        ),
        (
            {
                'shape': 'mesh',
                'mesh': {'mover_stl_path': 'beckhoff_apm4220_mover', 'bumper_stl_path': 'beckhoff_apm4220_bumper'},
                'mass': 0.639 - 0.034,
                'bumper_mass': 0.034,
            },
            0.004,
        ),
        # mesh files Beckhoff APM4330
        (
            {
                'shape': 'mesh',
                'mesh': {'mover_stl_path': 'beckhoff_apm4330_mover', 'bumper_stl_path': 'beckhoff_apm4330_bumper'},
                'mass': 1.264 - 0.05,
                'bumper_mass': 0.05,
            },
            0.001,
        ),
        (
            {
                'shape': 'mesh',
                'mesh': {'mover_stl_path': 'beckhoff_apm4330_mover', 'bumper_stl_path': 'beckhoff_apm4330_bumper'},
                'mass': 1.264 - 0.05,
                'bumper_mass': 0.05,
            },
            0.0025,
        ),
        (
            {
                'shape': 'mesh',
                'mesh': {'mover_stl_path': 'beckhoff_apm4330_mover', 'bumper_stl_path': 'beckhoff_apm4330_bumper'},
                'mass': 1.264 - 0.05,
                'bumper_mass': 0.05,
            },
            0.0032,
        ),
        (
            {
                'shape': 'mesh',
                'mesh': {'mover_stl_path': 'beckhoff_apm4330_mover', 'bumper_stl_path': 'beckhoff_apm4330_bumper'},
                'mass': 1.264 - 0.05,
                'bumper_mass': 0.05,
            },
            0.004,
        ),
        # mesh files Beckhoff APM4550
        (
            {
                'shape': 'mesh',
                'mesh': {'mover_stl_path': 'beckhoff_apm4550_mover', 'bumper_stl_path': 'beckhoff_apm4550_bumper'},
                'mass': 3.414,
                'bumper_mass': 0.01,
            },
            0.001,
        ),
        (
            {
                'shape': 'mesh',
                'mesh': {'mover_stl_path': 'beckhoff_apm4550_mover', 'bumper_stl_path': 'beckhoff_apm4550_bumper'},
                'mass': 3.414,
                'bumper_mass': 0.01,
            },
            0.0025,
        ),
        (
            {
                'shape': 'mesh',
                'mesh': {'mover_stl_path': 'beckhoff_apm4550_mover', 'bumper_stl_path': 'beckhoff_apm4550_bumper'},
                'mass': 3.414,
                'bumper_mass': 0.01,
            },
            0.0032,
        ),
        (
            {
                'shape': 'mesh',
                'mesh': {'mover_stl_path': 'beckhoff_apm4550_mover', 'bumper_stl_path': 'beckhoff_apm4550_bumper'},
                'mass': 3.414,
                'bumper_mass': 0.01,
            },
            0.004,
        ),
        # planar motor M4 XBots
        (
            {
                'shape': 'mesh',
                'mesh': {'mover_stl_path': 'planar_motor_M4-11-SD', 'bumper_stl_path': None},
                'mass': 2.0,
            },
            0.001,
        ),
        (
            {
                'shape': 'mesh',
                'mesh': {'mover_stl_path': 'planar_motor_M4-11-SD', 'bumper_stl_path': None},
                'mass': 2.0,
            },
            0.0025,
        ),
        (
            {
                'shape': 'mesh',
                'mesh': {'mover_stl_path': 'planar_motor_M4-11-SD', 'bumper_stl_path': None},
                'mass': 2.0,
            },
            0.0032,
        ),
        (
            {
                'shape': 'mesh',
                'mesh': {'mover_stl_path': 'planar_motor_M4-11-SD', 'bumper_stl_path': None},
                'mass': 2.0,
            },
            0.004,
        ),
    ],
)
def test_initial_mover_zpos(mover_params, initial_mover_zpos):
    collision_params = {
        'shape': 'circle',
        'size': 0.8,
        'offset': 0.0,
        'offset_wall': 0.0,
    }
    env = BasicMagBotEnv(
        layout_tiles=np.ones((4, 4)),
        num_movers=1,
        mover_params=mover_params,
        initial_mover_zpos=initial_mover_zpos,
        collision_params=collision_params,
    )
    mujoco.mj_step(env.model, env.data, nstep=1)

    mover_qpos = env.get_mover_qpos(mover_names=env.mover_names, add_noise=False)
    assert mover_qpos.shape == (env.num_movers, 7)
    assert np.allclose(mover_qpos[:, 2], initial_mover_zpos)


@pytest.mark.parametrize(
    'mover_params, initial_mover_zpos',
    [
        # shape box
        ({'shape': 'box', 'size': np.array([0.113 / 2, 0.113 / 2, 0.012 / 2]), 'mass': 0.63}, 0.001),
        ({'shape': 'box', 'size': np.array([0.113 / 2, 0.113 / 2, 0.012 / 2]), 'mass': 0.63}, 0.004),
        # shape cylinder
        ({'shape': 'cylinder', 'size': np.array([0.113 / 2, 0.012 / 2, 0.01]), 'mass': 0.639}, 0.001),
        ({'shape': 'cylinder', 'size': np.array([0.113 / 2, 0.012 / 2, 0.01]), 'mass': 0.639}, 0.004),
        # shape mesh
        (
            {
                'shape': 'mesh',
                'mesh': {'mover_stl_path': 'beckhoff_apm4220_mover', 'bumper_stl_path': 'beckhoff_apm4220_bumper'},
                'mass': 0.639 - 0.034,
                'bumper_mass': 0.034,
            },
            0.001,
        ),
        (
            {
                'shape': 'mesh',
                'mesh': {'mover_stl_path': 'beckhoff_apm4220_mover', 'bumper_stl_path': 'beckhoff_apm4220_bumper'},
                'mass': 0.639 - 0.034,
                'bumper_mass': 0.034,
            },
            0.004,
        ),
    ],
)
def test_initial_mover_zpos_slow_path(mover_params, initial_mover_zpos):
    """get_mover_qpos should apply the z adjustment correctly when called with a subset of mover
    names (slow path), not just when called with the full env.mover_names list (fast path).
    """
    collision_params = {
        'shape': 'circle',
        'size': 0.8,
        'offset': 0.0,
        'offset_wall': 0.0,
    }
    env = BasicMagBotEnv(
        layout_tiles=np.ones((4, 4)),
        num_movers=2,
        mover_params=mover_params,
        initial_mover_zpos=initial_mover_zpos,
        collision_params=collision_params,
    )
    mujoco.mj_step(env.model, env.data, nstep=1)

    # Pass a list (not the identity env.mover_names) to force the slow path for each mover
    for mover_name in env.mover_names:
        mover_qpos = env.get_mover_qpos(mover_names=[mover_name], add_noise=False)
        assert mover_qpos.shape == (1, 7)
        assert np.isclose(mover_qpos[0, 2], initial_mover_zpos), (
            f'z adjustment incorrect for mover {mover_name!r}: expected {initial_mover_zpos}, got {mover_qpos[0, 2]}'
        )


@pytest.mark.parametrize(
    'mover_params, expected_size',
    [
        # shape box
        (
            {'shape': 'box', 'size': np.array([0.113 / 2, 0.113 / 2, 0.012 / 2]), 'mass': 0.639},
            np.array([0.113 / 2, 0.113 / 2, 0.012 / 2]),
        ),
        (
            {'shape': 'box', 'size': np.array([0.155 / 2, 0.155 / 2, 0.012 / 2]), 'mass': 1.264},
            np.array([0.155 / 2, 0.155 / 2, 0.012 / 2]),
        ),
        (
            {'shape': 'box', 'size': np.array([0.235 / 2, 0.235 / 2, 0.012 / 2]), 'mass': 3.414},
            np.array([0.235 / 2, 0.235 / 2, 0.012 / 2]),
        ),
        # shape cylinder
        ({'shape': 'cylinder', 'size': np.array([0.113 / 2, 0.012 / 2, 0.01]), 'mass': 0.639}, np.array([0.113 / 2, 0.012 / 2, 0.01])),
        ({'shape': 'cylinder', 'size': np.array([0.155 / 2, 0.1 / 2, 0.01]), 'mass': 1.264}, np.array([0.155 / 2, 0.1 / 2, 0.01])),
        # shape mesh
        (
            {
                'shape': 'mesh',
                'mesh': {'mover_stl_path': 'beckhoff_apm4220_mover', 'bumper_stl_path': 'beckhoff_apm4220_bumper'},
                'mass': 0.639 - 0.034,
                'bumper_mass': 0.034,
            },
            np.array([0.113 / 2, 0.113 / 2, 0.012 / 2]),
        ),
        (
            {
                'shape': 'mesh',
                'mesh': {'mover_stl_path': 'beckhoff_apm4330_mover', 'bumper_stl_path': 'beckhoff_apm4330_bumper'},
                'mass': 1.264 - 0.05,
                'bumper_mass': 0.05,
            },
            np.array([0.155 / 2, 0.155 / 2, 0.012 / 2]),
        ),
        (
            {
                'shape': 'mesh',
                'mesh': {'mover_stl_path': 'beckhoff_apm4550_mover', 'bumper_stl_path': 'beckhoff_apm4550_bumper'},
                'mass': 3.414,
                'bumper_mass': 0.01,
            },
            np.array([0.235 / 2, 0.235 / 2, 0.012 / 2]),
        ),
        (
            {
                'shape': 'mesh',
                'mesh': {'mover_stl_path': 'planar_motor_M4-11-SD', 'bumper_stl_path': None},
                'mass': 2.0,
            },
            np.array([0.236 / 2, 0.156 / 2, 0.01235 / 2]),  # CAD file does not correspond to sizes on website, we use "CAD" size here
        ),
    ],
)
def test_mover_size(mover_params, expected_size):
    collision_params = {
        'shape': 'circle',
        'size': 0.8,
        'offset': 0.0,
        'offset_wall': 0.0,
    }
    env = BasicMagBotEnv(
        layout_tiles=np.ones((4, 4)),
        num_movers=1,
        mover_params=mover_params,
        initial_mover_zpos=0.002,
        collision_params=collision_params,
    )
    mujoco.mj_step(env.model, env.data, nstep=1)

    assert np.allclose(expected_size, env.mover_size)


@pytest.mark.parametrize(
    'layout_tiles, qpos, collision_params, add_safety_offset, expected_result, c_size',
    [
        # collsion shape circle, add_safety_offset = False, 0°
        (  # 0
            np.array([[1, 1], [1, 0]]),
            np.array(
                [
                    [0, 0.12, 0.24] * 3 + [0.11, 0.111] + [0.12] * 2,
                    [0] * 3 + [0.12] * 3 + [0.24] * 3 + [0.12] * 2 + [0.11, 0.111],
                    [0] * 13,
                    [1] * 13,
                    [0] * 13,
                    [0] * 13,
                    [0] * 13,
                ]
            ).T,
            {'shape': 'circle'},
            False,
            np.array([0, 0, 0, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1]),
            None,
        ),
        (  # 1
            np.array([[1, 1], [1, 0]]),
            np.array(
                [
                    [0, 0.12, 0.24] * 3 + [0.11, 0.111] + [0.12] * 2,
                    [0] * 3 + [0.12] * 3 + [0.24] * 3 + [0.12] * 2 + [0.11, 0.111],
                    [0] * 13,
                    [1] * 13,
                    [0] * 13,
                    [0] * 13,
                    [0] * 13,
                ]
            ).T,
            {'shape': 'circle', 'offset_wall': 0.001},
            False,
            np.array([0, 0, 0, 0, 1, 1, 0, 1, 0, 0, 0, 0, 0]),
            None,
        ),
        (  # 2
            np.array([[1, 1], [1, 1]]),
            np.array([[0, 0.12, 0.24] * 3, [0] * 3 + [0.12] * 3 + [0.24] * 3, [0] * 9, [1] * 9, [0] * 9, [0] * 9, [0] * 9]).T,
            {'shape': 'circle'},
            False,
            np.array([0, 0, 0, 0, 1, 1, 0, 1, 1]),
            None,
        ),
        (  # 3
            np.array([[1, 1], [0, 1]]),
            np.array(
                [
                    [0, 0.12, 0.24] * 3 + [0.11, 0.111] + [0.12] * 2,
                    [0.24] * 3 + [0.36] * 3 + [0.48] * 3 + [0.36] * 2 + [0.37, 0.369],
                    [0] * 13,
                    [1] * 13,
                    [0] * 13,
                    [0] * 13,
                    [0] * 13,
                ]
            ).T,
            {'shape': 'circle'},
            False,
            np.array([0, 1, 0, 0, 1, 1, 0, 0, 0, 0, 1, 0, 1]),
            None,
        ),
        (  # 4
            np.array([[1, 1], [0, 1]]),
            np.array(
                [
                    [0, 0.12, 0.24] * 3 + [0.11, 0.111] + [0.12] * 2,
                    [0.24] * 3 + [0.36] * 3 + [0.48] * 3 + [0.36] * 2 + [0.37, 0.369],
                    [0] * 13,
                    [1] * 13,
                    [0] * 13,
                    [0] * 13,
                    [0] * 13,
                ]
            ).T,
            {'shape': 'circle', 'offset_wall': 0.001},
            False,
            np.array([0, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0]),
            None,
        ),
        (  # 5
            np.array([[1, 1], [1, 1]]),
            np.array([[0, 0.12, 0.24] * 3, [0.24] * 3 + [0.36] * 3 + [0.48] * 3, [0] * 9, [1] * 9, [0] * 9, [0] * 9, [0] * 9]).T,
            {'shape': 'circle'},
            False,
            np.array([0, 1, 1, 0, 1, 1, 0, 0, 0]),
            None,
        ),
        (  # 6
            np.array([[1, 0], [1, 1]]),
            np.array(
                [
                    [0.24, 0.36, 0.48] * 3 + [0.37, 0.369] + [0.36] * 2,
                    [0] * 3 + [0.12] * 3 + [0.24] * 3 + [0.12] * 2 + [0.11, 0.111],
                    [0] * 13,
                    [1] * 13,
                    [0] * 13,
                    [0] * 13,
                    [0] * 13,
                ]
            ).T,
            {'shape': 'circle'},
            False,
            np.array([0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 1, 0, 1]),
            None,
        ),
        (  # 7
            np.array([[1, 0], [1, 1]]),
            np.array(
                [
                    [0.24, 0.36, 0.48] * 3 + [0.37, 0.369] + [0.36] * 2,
                    [0] * 3 + [0.12] * 3 + [0.24] * 3 + [0.12] * 2 + [0.11, 0.111],
                    [0] * 13,
                    [1] * 13,
                    [0] * 13,
                    [0] * 13,
                    [0] * 13,
                ]
            ).T,
            {'shape': 'circle', 'offset_wall': 0.001},
            False,
            np.array([0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0]),
            None,
        ),
        (  # 8
            np.array([[1, 1], [1, 1]]),
            np.array([[0.24, 0.36, 0.48] * 3, [0] * 3 + [0.12] * 3 + [0.24] * 3, [0] * 9, [1] * 9, [0] * 9, [0] * 9, [0] * 9]).T,
            {'shape': 'circle'},
            False,
            np.array([0, 0, 0, 1, 1, 0, 1, 1, 0]),
            None,
        ),
        (  # 9
            np.array([[0, 1], [1, 1]]),
            np.array(
                [
                    [0.24, 0.36, 0.48] * 3 + [0.37, 0.369] + [0.36] * 2,
                    [0.24] * 3 + [0.36] * 3 + [0.48] * 3 + [0.36] * 2 + [0.37, 0.369],
                    [0] * 13,
                    [1] * 13,
                    [0] * 13,
                    [0] * 13,
                    [0] * 13,
                ]
            ).T,
            {'shape': 'circle'},
            False,
            np.array([0, 1, 0, 1, 1, 0, 0, 0, 0, 0, 1, 0, 1]),
            None,
        ),
        (  # 10
            np.array([[0, 1], [1, 1]]),
            np.array(
                [
                    [0.24, 0.36, 0.48] * 3 + [0.37, 0.369] + [0.36] * 2,
                    [0.24] * 3 + [0.36] * 3 + [0.48] * 3 + [0.36] * 2 + [0.37, 0.369],
                    [0] * 13,
                    [1] * 13,
                    [0] * 13,
                    [0] * 13,
                    [0] * 13,
                ]
            ).T,
            {'shape': 'circle', 'offset_wall': 0.001},
            False,
            np.array([0, 1, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0]),
            None,
        ),
        (  # 11
            np.array([[1, 1], [1, 1]]),
            np.array([[0.24, 0.36, 0.48] * 3, [0.24] * 3 + [0.36] * 3 + [0.48] * 3, [0] * 9, [1] * 9, [0] * 9, [0] * 9, [0] * 9]).T,
            {'shape': 'circle'},
            False,
            np.array([1, 1, 0, 1, 1, 0, 0, 0, 0]),
            None,
        ),
        # collsion shape box, add_safety_offset = False, 0°
        (  # 12
            np.array([[1, 1], [1, 0]]),
            np.array(
                [
                    [0, 0.12, 0.24] * 3 + [0.08, 0.081] + [0.12] * 2 + [0.08],
                    [0] * 3 + [0.12] * 3 + [0.24] * 3 + [0.12] * 2 + [0.08, 0.081] + [0.08],
                    [0] * 14,
                    [1] * 14,
                    [0] * 14,
                    [0] * 14,
                    [0] * 14,
                ]
            ).T,
            {'shape': 'box', 'size': np.array([0.08, 0.08])},
            False,
            np.array([0, 0, 0, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 0]),
            None,
        ),
        (  # 13
            np.array([[1, 1], [1, 0]]),
            np.array(
                [
                    [0, 0.12, 0.24] * 3 + [0.08, 0.081] + [0.12] * 2 + [0.08],
                    [0] * 3 + [0.12] * 3 + [0.24] * 3 + [0.12] * 2 + [0.08, 0.081] + [0.08],
                    [0] * 14,
                    [1] * 14,
                    [0] * 14,
                    [0] * 14,
                    [0] * 14,
                ]
            ).T,
            {'shape': 'box', 'size': np.array([0.08, 0.08]), 'offset_wall': 0.001},
            False,
            np.array([0, 0, 0, 0, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0]),
            None,
        ),
        (  # 14
            np.array([[1, 1], [1, 1]]),
            np.array([[0, 0.12, 0.24] * 3, [0] * 3 + [0.12] * 3 + [0.24] * 3, [0] * 9, [1] * 9, [0] * 9, [0] * 9, [0] * 9]).T,
            {'shape': 'box', 'size': np.array([0.08, 0.08])},
            False,
            np.array([0, 0, 0, 0, 1, 1, 0, 1, 1]),
            None,
        ),
        (  # 15
            np.array([[1, 1], [0, 1]]),
            np.array(
                [
                    [0, 0.12, 0.24] * 3 + [0.08, 0.081] + [0.12] * 2 + [0.08],
                    [0.24] * 3 + [0.36] * 3 + [0.48] * 3 + [0.36] * 2 + [0.4, 0.399] + [0.4],
                    [0] * 14,
                    [1] * 14,
                    [0] * 14,
                    [0] * 14,
                    [0] * 14,
                ]
            ).T,
            {'shape': 'box', 'size': np.array([0.08, 0.08])},
            False,
            np.array([0, 1, 0, 0, 1, 1, 0, 0, 0, 0, 1, 0, 1, 0]),
            None,
        ),
        (  # 16
            np.array([[1, 1], [0, 1]]),
            np.array(
                [
                    [0, 0.12, 0.24] * 3 + [0.08, 0.081] + [0.12] * 2 + [0.08],
                    [0.24] * 3 + [0.36] * 3 + [0.48] * 3 + [0.36] * 2 + [0.4, 0.399] + [0.4],
                    [0] * 14,
                    [1] * 14,
                    [0] * 14,
                    [0] * 14,
                    [0] * 14,
                ]
            ).T,
            {'shape': 'box', 'size': np.array([0.08, 0.08]), 'offset_wall': 0.001},
            False,
            np.array([0, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0]),
            None,
        ),
        (  # 17
            np.array([[1, 1], [1, 1]]),
            np.array([[0, 0.12, 0.24] * 3, [0.24] * 3 + [0.36] * 3 + [0.48] * 3, [0] * 9, [1] * 9, [0] * 9, [0] * 9, [0] * 9]).T,
            {'shape': 'box', 'size': np.array([0.08, 0.08])},
            False,
            np.array([0, 1, 1, 0, 1, 1, 0, 0, 0]),
            None,
        ),
        (  # 18
            np.array([[1, 0], [1, 1]]),
            np.array(
                [
                    [0.24, 0.36, 0.48] * 3 + [0.4, 0.399] + [0.36] * 2 + [0.4],
                    [0] * 3 + [0.12] * 3 + [0.24] * 3 + [0.12] * 2 + [0.08, 0.081] + [0.08],
                    [0] * 14,
                    [1] * 14,
                    [0] * 14,
                    [0] * 14,
                    [0] * 14,
                ]
            ).T,
            {'shape': 'box', 'size': np.array([0.08, 0.08])},
            False,
            np.array([0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 1, 0, 1, 0]),
            None,
        ),
        (  # 19
            np.array([[1, 0], [1, 1]]),
            np.array(
                [
                    [0.24, 0.36, 0.48] * 3 + [0.4, 0.399] + [0.36] * 2 + [0.4],
                    [0] * 3 + [0.12] * 3 + [0.24] * 3 + [0.12] * 2 + [0.08, 0.081] + [0.08],
                    [0] * 14,
                    [1] * 14,
                    [0] * 14,
                    [0] * 14,
                    [0] * 14,
                ]
            ).T,
            {'shape': 'box', 'size': np.array([0.08, 0.08]), 'offset_wall': 0.001},
            False,
            np.array([0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0]),
            None,
        ),
        (  # 20
            np.array([[1, 1], [1, 1]]),
            np.array([[0.24, 0.36, 0.48] * 3, [0] * 3 + [0.12] * 3 + [0.24] * 3, [0] * 9, [1] * 9, [0] * 9, [0] * 9, [0] * 9]).T,
            {'shape': 'box', 'size': np.array([0.08, 0.08])},
            False,
            np.array([0, 0, 0, 1, 1, 0, 1, 1, 0]),
            None,
        ),
        (  # 21
            np.array([[0, 1], [1, 1]]),
            np.array(
                [
                    [0.24, 0.36, 0.48] * 3 + [0.4, 0.399] + [0.36] * 2 + [0.4],
                    [0.24] * 3 + [0.36] * 3 + [0.48] * 3 + [0.36] * 2 + [0.4, 0.399] + [0.4],
                    [0] * 14,
                    [1] * 14,
                    [0] * 14,
                    [0] * 14,
                    [0] * 14,
                ]
            ).T,
            {'shape': 'box', 'size': np.array([0.08, 0.08])},
            False,
            np.array([0, 1, 0, 1, 1, 0, 0, 0, 0, 0, 1, 0, 1, 0]),
            None,
        ),
        (  # 22
            np.array([[0, 1], [1, 1]]),
            np.array(
                [
                    [0.24, 0.36, 0.48] * 3 + [0.4, 0.399] + [0.36] * 2 + [0.4],
                    [0.24] * 3 + [0.36] * 3 + [0.48] * 3 + [0.36] * 2 + [0.4, 0.399] + [0.4],
                    [0] * 14,
                    [1] * 14,
                    [0] * 14,
                    [0] * 14,
                    [0] * 14,
                ]
            ).T,
            {'shape': 'box', 'size': np.array([0.08, 0.08]), 'offset_wall': 0.001},
            False,
            np.array([0, 1, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
            None,
        ),
        (  # 23
            np.array([[1, 1], [1, 1]]),
            np.array(
                [
                    [0.24, 0.36, 0.48] * 3,
                    [0.24] * 3 + [0.36] * 3 + [0.48] * 3,
                    [0] * 9,
                    [1] * 9,
                    [0] * 9,
                    [0] * 9,
                    [0] * 9,
                ]
            ).T,
            {'shape': 'box', 'size': np.array([0.08, 0.08])},
            False,
            np.array([1, 1, 0, 1, 1, 0, 0, 0, 0]),
            None,
        ),
        # collsion shape circle, add_safety_offset = True, 0°
        (  # 24
            np.array([[1, 1], [1, 0]]),
            np.array(
                [
                    [0, 0.12, 0.24] * 3 + [0.11, 0.111] + [0.12] * 2,
                    [0] * 3 + [0.12] * 3 + [0.24] * 3 + [0.12] * 2 + [0.11, 0.111],
                    [0] * 13,
                    [1] * 13,
                    [0] * 13,
                    [0] * 13,
                    [0] * 13,
                ]
            ).T,
            {'shape': 'circle', 'offset': 0.005},
            True,
            np.array([0, 0, 0, 0, 1, 1, 0, 1, 0, 0, 0, 0, 0]),
            None,
        ),
        (  # 25
            np.array([[1, 1], [1, 1]]),
            np.array(
                [
                    [0, 0.12, 0.24] * 3,
                    [0] * 3 + [0.12] * 3 + [0.24] * 3,
                    [0] * 9,
                    [1] * 9,
                    [0] * 9,
                    [0] * 9,
                    [0] * 9,
                ]
            ).T,
            {'shape': 'circle', 'offset': 0.005},
            True,
            np.array([0, 0, 0, 0, 1, 1, 0, 1, 1]),
            None,
        ),
        (  # 26
            np.array([[1, 1], [0, 1]]),
            np.array(
                [
                    [0, 0.12, 0.24] * 3 + [0.11, 0.111] + [0.12] * 2,
                    [0.24] * 3 + [0.36] * 3 + [0.48] * 3 + [0.36] * 2 + [0.37, 0.369],
                    [0] * 13,
                    [1] * 13,
                    [0] * 13,
                    [0] * 13,
                    [0] * 13,
                ]
            ).T,
            {'shape': 'circle', 'offset': 0.005},
            True,
            np.array([0, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0]),
            None,
        ),
        (  # 27
            np.array([[1, 1], [1, 1]]),
            np.array(
                [
                    [0, 0.12, 0.24] * 3,
                    [0.24] * 3 + [0.36] * 3 + [0.48] * 3,
                    [0] * 9,
                    [1] * 9,
                    [0] * 9,
                    [0] * 9,
                    [0] * 9,
                ]
            ).T,
            {'shape': 'circle', 'offset': 0.005},
            True,
            np.array([0, 1, 1, 0, 1, 1, 0, 0, 0]),
            None,
        ),
        (  # 28
            np.array([[1, 0], [1, 1]]),
            np.array(
                [
                    [0.24, 0.36, 0.48] * 3 + [0.37, 0.369] + [0.36] * 2,
                    [0] * 3 + [0.12] * 3 + [0.24] * 3 + [0.12] * 2 + [0.11, 0.111],
                    [0] * 13,
                    [1] * 13,
                    [0] * 13,
                    [0] * 13,
                    [0] * 13,
                ]
            ).T,
            {'shape': 'circle', 'offset': 0.005},
            True,
            np.array([0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0]),
            None,
        ),
        (  # 29
            np.array([[1, 1], [1, 1]]),
            np.array([[0.24, 0.36, 0.48] * 3, [0] * 3 + [0.12] * 3 + [0.24] * 3, [0] * 9, [1] * 9, [0] * 9, [0] * 9, [0] * 9]).T,
            {'shape': 'circle', 'offset': 0.005},
            True,
            np.array([0, 0, 0, 1, 1, 0, 1, 1, 0]),
            None,
        ),
        (  # 30
            np.array([[0, 1], [1, 1]]),
            np.array(
                [
                    [0.24, 0.36, 0.48] * 3 + [0.37, 0.369] + [0.36] * 2,
                    [0.24] * 3 + [0.36] * 3 + [0.48] * 3 + [0.36] * 2 + [0.37, 0.369],
                    [0] * 13,
                    [1] * 13,
                    [0] * 13,
                    [0] * 13,
                    [0] * 13,
                ]
            ).T,
            {'shape': 'circle', 'offset': 0.005},
            True,
            np.array([0, 1, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0]),
            None,
        ),
        (  # 31
            np.array([[1, 1], [1, 1]]),
            np.array([[0.24, 0.36, 0.48] * 3, [0.24] * 3 + [0.36] * 3 + [0.48] * 3, [0] * 9, [1] * 9, [0] * 9, [0] * 9, [0] * 9]).T,
            {'shape': 'circle', 'offset': 0.005},
            True,
            np.array([1, 1, 0, 1, 1, 0, 0, 0, 0]),
            None,
        ),
        # collsion shape box, add_safety_offset = True, 0°
        (  # 32
            np.array([[1, 1], [1, 0]]),
            np.array(
                [
                    [0, 0.12, 0.24] * 3 + [0.08, 0.081] + [0.12] * 2 + [0.08],
                    [0] * 3 + [0.12] * 3 + [0.24] * 3 + [0.12] * 2 + [0.08, 0.081] + [0.08],
                    [0] * 14,
                    [1] * 14,
                    [0] * 14,
                    [0] * 14,
                    [0] * 14,
                ]
            ).T,
            {'shape': 'box', 'size': np.array([0.08, 0.08]), 'offset': 0.01},
            True,
            np.array([0, 0, 0, 0, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0]),
            None,
        ),
        (  # 33
            np.array([[1, 1], [1, 1]]),
            np.array([[0, 0.12, 0.24] * 3, [0] * 3 + [0.12] * 3 + [0.24] * 3, [0] * 9, [1] * 9, [0] * 9, [0] * 9, [0] * 9]).T,
            {'shape': 'box', 'size': np.array([0.08, 0.08]), 'offset': 0.01},
            True,
            np.array([0, 0, 0, 0, 1, 1, 0, 1, 1]),
            None,
        ),
        (  # 34
            np.array([[1, 1], [0, 1]]),
            np.array(
                [
                    [0, 0.12, 0.24] * 3 + [0.08, 0.081] + [0.12] * 2 + [0.08],
                    [0.24] * 3 + [0.36] * 3 + [0.48] * 3 + [0.36] * 2 + [0.4, 0.399] + [0.4],
                    [0] * 14,
                    [1] * 14,
                    [0] * 14,
                    [0] * 14,
                    [0] * 14,
                ]
            ).T,
            {'shape': 'box', 'size': np.array([0.08, 0.08]), 'offset': 0.01},
            True,
            np.array([0, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0]),
            None,
        ),
        (  # 35
            np.array([[1, 1], [1, 1]]),
            np.array([[0, 0.12, 0.24] * 3, [0.24] * 3 + [0.36] * 3 + [0.48] * 3, [0] * 9, [1] * 9, [0] * 9, [0] * 9, [0] * 9]).T,
            {'shape': 'box', 'size': np.array([0.08, 0.08]), 'offset': 0.01},
            True,
            np.array([0, 1, 1, 0, 1, 1, 0, 0, 0]),
            None,
        ),
        (  # 36
            np.array([[1, 0], [1, 1]]),
            np.array(
                [
                    [0.24, 0.36, 0.48] * 3 + [0.4, 0.399] + [0.36] * 2 + [0.4],
                    [0] * 3 + [0.12] * 3 + [0.24] * 3 + [0.12] * 2 + [0.08, 0.081] + [0.08],
                    [0] * 14,
                    [1] * 14,
                    [0] * 14,
                    [0] * 14,
                    [0] * 14,
                ]
            ).T,
            {'shape': 'box', 'size': np.array([0.08, 0.08]), 'offset': 0.01},
            True,
            np.array([0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0]),
            None,
        ),
        (  # 37
            np.array([[1, 1], [1, 1]]),
            np.array([[0.24, 0.36, 0.48] * 3, [0] * 3 + [0.12] * 3 + [0.24] * 3, [0] * 9, [1] * 9, [0] * 9, [0] * 9, [0] * 9]).T,
            {'shape': 'box', 'size': np.array([0.08, 0.08]), 'offset': 0.01},
            True,
            np.array([0, 0, 0, 1, 1, 0, 1, 1, 0]),
            None,
        ),
        (  # 38
            np.array([[0, 1], [1, 1]]),
            np.array(
                [
                    [0.24, 0.36, 0.48] * 3 + [0.4, 0.399] + [0.36] * 2 + [0.4],
                    [0.24] * 3 + [0.36] * 3 + [0.48] * 3 + [0.36] * 2 + [0.4, 0.399] + [0.4],
                    [0] * 14,
                    [1] * 14,
                    [0] * 14,
                    [0] * 14,
                    [0] * 14,
                ]
            ).T,
            {'shape': 'box', 'size': np.array([0.08, 0.08]), 'offset': 0.01},
            True,
            np.array([0, 1, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
            None,
        ),
        (  # 39
            np.array([[1, 1], [1, 1]]),
            np.array([[0.24, 0.36, 0.48] * 3, [0.24] * 3 + [0.36] * 3 + [0.48] * 3, [0] * 9, [1] * 9, [0] * 9, [0] * 9, [0] * 9]).T,
            {'shape': 'box', 'size': np.array([0.08, 0.08]), 'offset': 0.01},
            True,
            np.array([1, 1, 0, 1, 1, 0, 0, 0, 0]),
            None,
        ),
        # collsion shape circle, add_safety_offset = False, 90°
        (  # 40
            np.array([[1, 1], [1, 0]]),
            np.array(
                [
                    [0, 0.12, 0.24] * 3 + [0.11, 0.111] + [0.12] * 2,
                    [0] * 3 + [0.12] * 3 + [0.24] * 3 + [0.12] * 2 + [0.11, 0.111],
                    [0] * 13,
                    [0.7071068] * 13,
                    [0] * 13,
                    [0] * 13,
                    [0.7071068] * 13,
                ]
            ).T,
            {'shape': 'circle'},
            False,
            np.array([0, 0, 0, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1]),
            None,
        ),
        (  # 41
            np.array([[1, 1], [1, 0]]),
            np.array(
                [
                    [0, 0.12, 0.24] * 3 + [0.11, 0.111] + [0.12] * 2,
                    [0] * 3 + [0.12] * 3 + [0.24] * 3 + [0.12] * 2 + [0.11, 0.111],
                    [0] * 13,
                    [0.7071068] * 13,
                    [0] * 13,
                    [0] * 13,
                    [0.7071068] * 13,
                ]
            ).T,
            {'shape': 'circle', 'offset_wall': 0.001},
            False,
            np.array([0, 0, 0, 0, 1, 1, 0, 1, 0, 0, 0, 0, 0]),
            None,
        ),
        (  # 42
            np.array([[1, 1], [1, 1]]),
            np.array(
                [
                    [0, 0.12, 0.24] * 3,
                    [0.24] * 3 + [0.36] * 3 + [0.48] * 3,
                    [0] * 9,
                    [0.7071068] * 9,
                    [0] * 9,
                    [0] * 9,
                    [0.7071068] * 9,
                ]
            ).T,
            {'shape': 'circle'},
            False,
            np.array([0, 1, 1, 0, 1, 1, 0, 0, 0]),
            None,
        ),
        (  # 43
            np.array([[1, 1], [0, 1]]),
            np.array(
                [
                    [0, 0.12, 0.24] * 3 + [0.11, 0.111] + [0.12] * 2,
                    [0.24] * 3 + [0.36] * 3 + [0.48] * 3 + [0.36] * 2 + [0.37, 0.369],
                    [0] * 13,
                    [0.7071068] * 13,
                    [0] * 13,
                    [0] * 13,
                    [0.7071068] * 13,
                ]
            ).T,
            {'shape': 'circle'},
            False,
            np.array([0, 1, 0, 0, 1, 1, 0, 0, 0, 0, 1, 0, 1]),
            None,
        ),
        (  # 44
            np.array([[1, 1], [0, 1]]),
            np.array(
                [
                    [0, 0.12, 0.24] * 3 + [0.11, 0.111] + [0.12] * 2,
                    [0.24] * 3 + [0.36] * 3 + [0.48] * 3 + [0.36] * 2 + [0.37, 0.369],
                    [0] * 13,
                    [0.7071068] * 13,
                    [0] * 13,
                    [0] * 13,
                    [0.7071068] * 13,
                ]
            ).T,
            {'shape': 'circle', 'offset_wall': 0.001},
            False,
            np.array([0, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0]),
            None,
        ),
        (  # 45
            np.array([[1, 1], [1, 1]]),
            np.array(
                [
                    [0, 0.12, 0.24] * 3,
                    [0.24] * 3 + [0.36] * 3 + [0.48] * 3,
                    [0] * 9,
                    [0.7071068] * 9,
                    [0] * 9,
                    [0] * 9,
                    [0.7071068] * 9,
                ]
            ).T,
            {'shape': 'circle'},
            False,
            np.array([0, 1, 1, 0, 1, 1, 0, 0, 0]),
            None,
        ),
        (  # 46
            np.array([[1, 0], [1, 1]]),
            np.array(
                [
                    [0.24, 0.36, 0.48] * 3 + [0.37, 0.369] + [0.36] * 2,
                    [0] * 3 + [0.12] * 3 + [0.24] * 3 + [0.12] * 2 + [0.11, 0.111],
                    [0] * 13,
                    [0.7071068] * 13,
                    [0] * 13,
                    [0] * 13,
                    [0.7071068] * 13,
                ]
            ).T,
            {'shape': 'circle'},
            False,
            np.array([0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 1, 0, 1]),
            None,
        ),
        (  # 47
            np.array([[1, 0], [1, 1]]),
            np.array(
                [
                    [0.24, 0.36, 0.48] * 3 + [0.37, 0.369] + [0.36] * 2,
                    [0] * 3 + [0.12] * 3 + [0.24] * 3 + [0.12] * 2 + [0.11, 0.111],
                    [0] * 13,
                    [0.7071068] * 13,
                    [0] * 13,
                    [0] * 13,
                    [0.7071068] * 13,
                ]
            ).T,
            {'shape': 'circle', 'offset_wall': 0.001},
            False,
            np.array([0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0]),
            None,
        ),
        (  # 48
            np.array([[1, 1], [1, 1]]),
            np.array(
                [
                    [0.24, 0.36, 0.48] * 3,
                    [0] * 3 + [0.12] * 3 + [0.24] * 3,
                    [0] * 9,
                    [0.7071068] * 9,
                    [0] * 9,
                    [0] * 9,
                    [0.7071068] * 9,
                ]
            ).T,
            {'shape': 'circle'},
            False,
            np.array([0, 0, 0, 1, 1, 0, 1, 1, 0]),
            None,
        ),
        (  # 49
            np.array([[0, 1], [1, 1]]),
            np.array(
                [
                    [0.24, 0.36, 0.48] * 3 + [0.37, 0.369] + [0.36] * 2,
                    [0.24] * 3 + [0.36] * 3 + [0.48] * 3 + [0.36] * 2 + [0.37, 0.369],
                    [0] * 13,
                    [0.7071068] * 13,
                    [0] * 13,
                    [0] * 13,
                    [0.7071068] * 13,
                ]
            ).T,
            {'shape': 'circle'},
            False,
            np.array([0, 1, 0, 1, 1, 0, 0, 0, 0, 0, 1, 0, 1]),
            None,
        ),
        (  # 50
            np.array([[0, 1], [1, 1]]),
            np.array(
                [
                    [0.24, 0.36, 0.48] * 3 + [0.37, 0.369] + [0.36] * 2,
                    [0.24] * 3 + [0.36] * 3 + [0.48] * 3 + [0.36] * 2 + [0.37, 0.369],
                    [0] * 13,
                    [0.7071068] * 13,
                    [0] * 13,
                    [0] * 13,
                    [0.7071068] * 13,
                ]
            ).T,
            {'shape': 'circle', 'offset_wall': 0.001},
            False,
            np.array([0, 1, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0]),
            None,
        ),
        (  # 51
            np.array([[1, 1], [1, 1]]),
            np.array(
                [
                    [0.24, 0.36, 0.48] * 3,
                    [0.24] * 3 + [0.36] * 3 + [0.48] * 3,
                    [0] * 9,
                    [0.7071068] * 9,
                    [0] * 9,
                    [0] * 9,
                    [0.7071068] * 9,
                ]
            ).T,
            {'shape': 'circle'},
            False,
            np.array([1, 1, 0, 1, 1, 0, 0, 0, 0]),
            None,
        ),
        # collsion shape box, add_safety_offset = False
        (  # 52
            np.array([[1, 1], [1, 0]]),
            np.array(
                [
                    [0, 0.12, 0.24] * 3 + [0.08, 0.081] + [0.12] * 2 + [0.08],
                    [0] * 3 + [0.12] * 3 + [0.24] * 3 + [0.12] * 2 + [0.08, 0.081] + [0.08],
                    [0] * 14,
                    [0.7071068] * 14,
                    [0] * 14,
                    [0] * 14,
                    [0.7071068] * 14,
                ]
            ).T,
            {'shape': 'box', 'size': np.array([0.08, 0.08])},
            False,
            np.array([0, 0, 0, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 0]),
            None,
        ),
        (  # 53
            np.array([[1, 1], [1, 0]]),
            np.array(
                [
                    [0, 0.12, 0.24] * 3 + [0.08, 0.081] + [0.12] * 2 + [0.08],
                    [0] * 3 + [0.12] * 3 + [0.24] * 3 + [0.12] * 2 + [0.08, 0.081] + [0.08],
                    [0] * 14,
                    [0.7071068] * 14,
                    [0] * 14,
                    [0] * 14,
                    [0.7071068] * 14,
                ]
            ).T,
            {'shape': 'box', 'size': np.array([0.08, 0.08]), 'offset_wall': 0.001},
            False,
            np.array([0, 0, 0, 0, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0]),
            None,
        ),
        (  # 54
            np.array([[1, 1], [1, 1]]),
            np.array(
                [[0, 0.12, 0.24] * 3, [0] * 3 + [0.12] * 3 + [0.24] * 3, [0] * 9, [0.7071068] * 9, [0] * 9, [0] * 9, [0.7071068] * 9]
            ).T,
            {'shape': 'box', 'size': np.array([0.08, 0.08])},
            False,
            np.array([0, 0, 0, 0, 1, 1, 0, 1, 1]),
            None,
        ),
        (  # 55
            np.array([[1, 1], [0, 1]]),
            np.array(
                [
                    [0, 0.12, 0.24] * 3 + [0.08, 0.081] + [0.12] * 2 + [0.08],
                    [0.24] * 3 + [0.36] * 3 + [0.48] * 3 + [0.36] * 2 + [0.4, 0.399] + [0.4],
                    [0] * 14,
                    [0.7071068] * 14,
                    [0] * 14,
                    [0] * 14,
                    [0.7071068] * 14,
                ]
            ).T,
            {'shape': 'box', 'size': np.array([0.08, 0.08])},
            False,
            np.array([0, 1, 0, 0, 1, 1, 0, 0, 0, 0, 1, 0, 1, 0]),
            None,
        ),
        (  # 56
            np.array([[1, 1], [0, 1]]),
            np.array(
                [
                    [0, 0.12, 0.24] * 3 + [0.08, 0.081] + [0.12] * 2 + [0.08],
                    [0.24] * 3 + [0.36] * 3 + [0.48] * 3 + [0.36] * 2 + [0.4, 0.399] + [0.4],
                    [0] * 14,
                    [0.7071068] * 14,
                    [0] * 14,
                    [0] * 14,
                    [0.7071068] * 14,
                ]
            ).T,
            {'shape': 'box', 'size': np.array([0.08, 0.08]), 'offset_wall': 0.001},
            False,
            np.array([0, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0]),
            None,
        ),
        (  # 57
            np.array([[1, 1], [1, 1]]),
            np.array(
                [
                    [0, 0.12, 0.24] * 3,
                    [0.24] * 3 + [0.36] * 3 + [0.48] * 3,
                    [0] * 9,
                    [0.7071068] * 9,
                    [0] * 9,
                    [0] * 9,
                    [0.7071068] * 9,
                ]
            ).T,
            {'shape': 'box', 'size': np.array([0.08, 0.08])},
            False,
            np.array([0, 1, 1, 0, 1, 1, 0, 0, 0]),
            None,
        ),
        (  # 58
            np.array([[1, 0], [1, 1]]),
            np.array(
                [
                    [0.24, 0.36, 0.48] * 3 + [0.4, 0.399] + [0.36] * 2 + [0.4],
                    [0] * 3 + [0.12] * 3 + [0.24] * 3 + [0.12] * 2 + [0.08, 0.081] + [0.08],
                    [0] * 14,
                    [0.7071068] * 14,
                    [0] * 14,
                    [0] * 14,
                    [0.7071068] * 14,
                ]
            ).T,
            {'shape': 'box', 'size': np.array([0.08, 0.08])},
            False,
            np.array([0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 1, 0, 1, 0]),
            None,
        ),
        (  # 59
            np.array([[1, 0], [1, 1]]),
            np.array(
                [
                    [0.24, 0.36, 0.48] * 3 + [0.4, 0.399] + [0.36] * 2 + [0.4],
                    [0] * 3 + [0.12] * 3 + [0.24] * 3 + [0.12] * 2 + [0.08, 0.081] + [0.08],
                    [0] * 14,
                    [0.7071068] * 14,
                    [0] * 14,
                    [0] * 14,
                    [0.7071068] * 14,
                ]
            ).T,
            {'shape': 'box', 'size': np.array([0.08, 0.08]), 'offset_wall': 0.001},
            False,
            np.array([0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0]),
            None,
        ),
        (  # 60
            np.array([[1, 1], [1, 1]]),
            np.array(
                [
                    [0.24, 0.36, 0.48] * 3,
                    [0] * 3 + [0.12] * 3 + [0.24] * 3,
                    [0] * 9,
                    [0.7071068] * 9,
                    [0] * 9,
                    [0] * 9,
                    [0.7071068] * 9,
                ]
            ).T,
            {'shape': 'box', 'size': np.array([0.08, 0.08])},
            False,
            np.array([0, 0, 0, 1, 1, 0, 1, 1, 0]),
            None,
        ),
        (  # 61
            np.array([[0, 1], [1, 1]]),
            np.array(
                [
                    [0.24, 0.36, 0.48] * 3 + [0.4, 0.399] + [0.36] * 2 + [0.4],
                    [0.24] * 3 + [0.36] * 3 + [0.48] * 3 + [0.36] * 2 + [0.4, 0.399] + [0.4],
                    [0] * 14,
                    [0.7071068] * 14,
                    [0] * 14,
                    [0] * 14,
                    [0.7071068] * 14,
                ]
            ).T,
            {'shape': 'box', 'size': np.array([0.08, 0.08])},
            False,
            np.array([0, 1, 0, 1, 1, 0, 0, 0, 0, 0, 1, 0, 1, 0]),
            None,
        ),
        (  # 62
            np.array([[0, 1], [1, 1]]),
            np.array(
                [
                    [0.24, 0.36, 0.48] * 3 + [0.4, 0.399] + [0.36] * 2 + [0.4],
                    [0.24] * 3 + [0.36] * 3 + [0.48] * 3 + [0.36] * 2 + [0.4, 0.399] + [0.4],
                    [0] * 14,
                    [0.7071068] * 14,
                    [0] * 14,
                    [0] * 14,
                    [0.7071068] * 14,
                ]
            ).T,
            {'shape': 'box', 'size': np.array([0.08, 0.08]), 'offset_wall': 0.001},
            False,
            np.array([0, 1, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
            None,
        ),
        (  # 63
            np.array([[1, 1], [1, 1]]),
            np.array(
                [
                    [0.24, 0.36, 0.48] * 3,
                    [0.24] * 3 + [0.36] * 3 + [0.48] * 3,
                    [0] * 9,
                    [0.7071068] * 9,
                    [0] * 9,
                    [0] * 9,
                    [0.7071068] * 9,
                ]
            ).T,
            {'shape': 'box', 'size': np.array([0.08, 0.08])},
            False,
            np.array([1, 1, 0, 1, 1, 0, 0, 0, 0]),
            None,
        ),
        # collsion shape circle, add_safety_offset = True, 90°
        (  # 64
            np.array([[1, 1], [1, 0]]),
            np.array(
                [
                    [0, 0.12, 0.24] * 3 + [0.11, 0.111] + [0.12] * 2,
                    [0] * 3 + [0.12] * 3 + [0.24] * 3 + [0.12] * 2 + [0.11, 0.111],
                    [0] * 13,
                    [0.7071068] * 13,
                    [0] * 13,
                    [0] * 13,
                    [0.7071068] * 13,
                ]
            ).T,
            {'shape': 'circle', 'offset': 0.005},
            True,
            np.array([0, 0, 0, 0, 1, 1, 0, 1, 0, 0, 0, 0, 0]),
            None,
        ),
        (  # 65
            np.array([[1, 1], [1, 1]]),
            np.array(
                [[0, 0.12, 0.24] * 3, [0] * 3 + [0.12] * 3 + [0.24] * 3, [0] * 9, [0.7071068] * 9, [0] * 9, [0] * 9, [0.7071068] * 9]
            ).T,
            {'shape': 'circle', 'offset': 0.005},
            True,
            np.array([0, 0, 0, 0, 1, 1, 0, 1, 1]),
            None,
        ),
        (  # 66
            np.array([[1, 1], [0, 1]]),
            np.array(
                [
                    [0, 0.12, 0.24] * 3 + [0.11, 0.111] + [0.12] * 2,
                    [0.24] * 3 + [0.36] * 3 + [0.48] * 3 + [0.36] * 2 + [0.37, 0.369],
                    [0] * 13,
                    [0.7071068] * 13,
                    [0] * 13,
                    [0] * 13,
                    [0.7071068] * 13,
                ]
            ).T,
            {'shape': 'circle', 'offset': 0.005},
            True,
            np.array([0, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0]),
            None,
        ),
        (  # 67
            np.array([[1, 1], [1, 1]]),
            np.array(
                [
                    [0, 0.12, 0.24] * 3,
                    [0.24] * 3 + [0.36] * 3 + [0.48] * 3,
                    [0] * 9,
                    [0.7071068] * 9,
                    [0] * 9,
                    [0] * 9,
                    [0.7071068] * 9,
                ]
            ).T,
            {'shape': 'circle', 'offset': 0.005},
            True,
            np.array([0, 1, 1, 0, 1, 1, 0, 0, 0]),
            None,
        ),
        (  # 68
            np.array([[1, 0], [1, 1]]),
            np.array(
                [
                    [0.24, 0.36, 0.48] * 3 + [0.37, 0.369] + [0.36] * 2,
                    [0] * 3 + [0.12] * 3 + [0.24] * 3 + [0.12] * 2 + [0.11, 0.111],
                    [0] * 13,
                    [0.7071068] * 13,
                    [0] * 13,
                    [0] * 13,
                    [0.7071068] * 13,
                ]
            ).T,
            {'shape': 'circle', 'offset': 0.005},
            True,
            np.array([0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0]),
            None,
        ),
        (  # 69
            np.array([[1, 1], [1, 1]]),
            np.array(
                [
                    [0.24, 0.36, 0.48] * 3,
                    [0] * 3 + [0.12] * 3 + [0.24] * 3,
                    [0] * 9,
                    [0.7071068] * 9,
                    [0] * 9,
                    [0] * 9,
                    [0.7071068] * 9,
                ]
            ).T,
            {'shape': 'circle', 'offset': 0.005},
            True,
            np.array([0, 0, 0, 1, 1, 0, 1, 1, 0]),
            None,
        ),
        (  # 70
            np.array([[0, 1], [1, 1]]),
            np.array(
                [
                    [0.24, 0.36, 0.48] * 3 + [0.37, 0.369] + [0.36] * 2,
                    [0.24] * 3 + [0.36] * 3 + [0.48] * 3 + [0.36] * 2 + [0.37, 0.369],
                    [0] * 13,
                    [0.7071068] * 13,
                    [0] * 13,
                    [0] * 13,
                    [0.7071068] * 13,
                ]
            ).T,
            {'shape': 'circle', 'offset': 0.005},
            True,
            np.array([0, 1, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0]),
            None,
        ),
        (  # 71
            np.array([[1, 1], [1, 1]]),
            np.array(
                [
                    [0.24, 0.36, 0.48] * 3,
                    [0.24] * 3 + [0.36] * 3 + [0.48] * 3,
                    [0] * 9,
                    [0.7071068] * 9,
                    [0] * 9,
                    [0] * 9,
                    [0.7071068] * 9,
                ]
            ).T,
            {'shape': 'circle', 'offset': 0.005},
            True,
            np.array([1, 1, 0, 1, 1, 0, 0, 0, 0]),
            None,
        ),
        # collsion shape box, add_safety_offset = True, 90°
        (  # 72
            np.array([[1, 1], [1, 0]]),
            np.array(
                [
                    [0, 0.12, 0.24] * 3 + [0.08, 0.081] + [0.12] * 2 + [0.08],
                    [0] * 3 + [0.12] * 3 + [0.24] * 3 + [0.12] * 2 + [0.08, 0.081] + [0.08],
                    [0] * 14,
                    [0.7071068] * 14,
                    [0] * 14,
                    [0] * 14,
                    [0.7071068] * 14,
                ]
            ).T,
            {'shape': 'box', 'size': np.array([0.08, 0.08]), 'offset': 0.01},
            True,
            np.array([0, 0, 0, 0, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0]),
            None,
        ),
        (  # 73
            np.array([[1, 1], [1, 1]]),
            np.array(
                [[0, 0.12, 0.24] * 3, [0] * 3 + [0.12] * 3 + [0.24] * 3, [0] * 9, [0.7071068] * 9, [0] * 9, [0] * 9, [0.7071068] * 9]
            ).T,
            {'shape': 'box', 'size': np.array([0.08, 0.08]), 'offset': 0.01},
            True,
            np.array([0, 0, 0, 0, 1, 1, 0, 1, 1]),
            None,
        ),
        (  # 74
            np.array([[1, 1], [0, 1]]),
            np.array(
                [
                    [0, 0.12, 0.24] * 3 + [0.08, 0.081] + [0.12] * 2 + [0.08],
                    [0.24] * 3 + [0.36] * 3 + [0.48] * 3 + [0.36] * 2 + [0.4, 0.399] + [0.4],
                    [0] * 14,
                    [0.7071068] * 14,
                    [0] * 14,
                    [0] * 14,
                    [0.7071068] * 14,
                ]
            ).T,
            {'shape': 'box', 'size': np.array([0.08, 0.08]), 'offset': 0.01},
            True,
            np.array([0, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0]),
            None,
        ),
        (  # 75
            np.array([[1, 1], [1, 1]]),
            np.array(
                [
                    [0, 0.12, 0.24] * 3,
                    [0.24] * 3 + [0.36] * 3 + [0.48] * 3,
                    [0] * 9,
                    [0.7071068] * 9,
                    [0] * 9,
                    [0] * 9,
                    [0.7071068] * 9,
                ]
            ).T,
            {'shape': 'box', 'size': np.array([0.08, 0.08]), 'offset': 0.01},
            True,
            np.array([0, 1, 1, 0, 1, 1, 0, 0, 0]),
            None,
        ),
        (  # 76
            np.array([[1, 0], [1, 1]]),
            np.array(
                [
                    [0.24, 0.36, 0.48] * 3 + [0.4, 0.399] + [0.36] * 2 + [0.4],
                    [0] * 3 + [0.12] * 3 + [0.24] * 3 + [0.12] * 2 + [0.08, 0.081] + [0.08],
                    [0] * 14,
                    [0.7071068] * 14,
                    [0] * 14,
                    [0] * 14,
                    [0.7071068] * 14,
                ]
            ).T,
            {'shape': 'box', 'size': np.array([0.08, 0.08]), 'offset': 0.01},
            True,
            np.array([0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0]),
            None,
        ),
        (  # 77
            np.array([[1, 1], [1, 1]]),
            np.array(
                [
                    [0.24, 0.36, 0.48] * 3,
                    [0] * 3 + [0.12] * 3 + [0.24] * 3,
                    [0] * 9,
                    [0.7071068] * 9,
                    [0] * 9,
                    [0] * 9,
                    [0.7071068] * 9,
                ]
            ).T,
            {'shape': 'box', 'size': np.array([0.08, 0.08]), 'offset': 0.01},
            True,
            np.array([0, 0, 0, 1, 1, 0, 1, 1, 0]),
            None,
        ),
        (  # 78
            np.array([[0, 1], [1, 1]]),
            np.array(
                [
                    [0.24, 0.36, 0.48] * 3 + [0.4, 0.399] + [0.36] * 2 + [0.4],
                    [0.24] * 3 + [0.36] * 3 + [0.48] * 3 + [0.36] * 2 + [0.4, 0.399] + [0.4],
                    [0] * 14,
                    [0.7071068] * 14,
                    [0] * 14,
                    [0] * 14,
                    [0.7071068] * 14,
                ]
            ).T,
            {'shape': 'box', 'size': np.array([0.08, 0.08]), 'offset': 0.01},
            True,
            np.array([0, 1, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
            None,
        ),
        (  # 79
            np.array([[1, 1], [1, 1]]),
            np.array(
                [
                    [0.24, 0.36, 0.48] * 3,
                    [0.24] * 3 + [0.36] * 3 + [0.48] * 3,
                    [0] * 9,
                    [0.7071068] * 9,
                    [0] * 9,
                    [0] * 9,
                    [0.7071068] * 9,
                ]
            ).T,
            {'shape': 'box', 'size': np.array([0.08, 0.08]), 'offset': 0.01},
            True,
            np.array([1, 1, 0, 1, 1, 0, 0, 0, 0]),
            None,
        ),
        # collsion shape box, add_safety_offset = True, 45°
        (  # 80
            np.array([[1, 1], [1, 0]]),
            np.array(
                [
                    [0, 0.12, 0.24] * 3 + [0.08, 0.081] + [0.12] * 2 + [0.08, 0.2],
                    [0] * 3 + [0.12] * 3 + [0.24] * 3 + [0.12] * 2 + [0.08, 0.081] + [0.08, 0.2],
                    [0] * 15,
                    [0.9238795] * 15,
                    [0] * 15,
                    [0] * 15,
                    [0.3826834] * 15,
                ]
            ).T,
            {'shape': 'box', 'size': np.array([0.08, 0.08]), 'offset': 0.01},
            True,
            np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
            None,
        ),
        (  # 81
            np.array([[1, 1], [1, 1]]),
            np.array(
                [[0, 0.12, 0.24] * 3, [0] * 3 + [0.12] * 3 + [0.24] * 3, [0] * 9, [0.9238795] * 9, [0] * 9, [0] * 9, [0.3826834] * 9]
            ).T,
            {'shape': 'box', 'size': np.array([0.08, 0.08]), 'offset': 0.01},
            True,
            np.array([0, 0, 0, 0, 0, 0, 0, 0, 1]),
            None,
        ),
        (  # 82
            np.array([[1, 1], [0, 1]]),
            np.array(
                [
                    [0, 0.12, 0.24] * 3 + [0.08, 0.081] + [0.12] * 2 + [0.08, 0.2],
                    [0.24] * 3 + [0.36] * 3 + [0.48] * 3 + [0.36] * 2 + [0.4, 0.399] + [0.4, 0.28],
                    [0] * 15,
                    [0.9238795] * 15,
                    [0] * 15,
                    [0] * 15,
                    [0.3826834] * 15,
                ]
            ).T,
            {'shape': 'box', 'size': np.array([0.08, 0.08]), 'offset': 0.01},
            True,
            np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
            None,
        ),
        (  # 83
            np.array([[1, 1], [1, 1]]),
            np.array(
                [
                    [0, 0.12, 0.24] * 3,
                    [0.24] * 3 + [0.36] * 3 + [0.48] * 3,
                    [0] * 9,
                    [0.9238795] * 9,
                    [0] * 9,
                    [0] * 9,
                    [0.3826834] * 9,
                ]
            ).T,
            {'shape': 'box', 'size': np.array([0.08, 0.08]), 'offset': 0.01},
            True,
            np.array([0, 0, 1, 0, 0, 0, 0, 0, 0]),
            None,
        ),
        (  # 84
            np.array([[1, 0], [1, 1]]),
            np.array(
                [
                    [0.24, 0.36, 0.48] * 3 + [0.4, 0.399] + [0.36] * 2 + [0.4, 0.28],
                    [0] * 3 + [0.12] * 3 + [0.24] * 3 + [0.12] * 2 + [0.08, 0.081] + [0.08, 0.2],
                    [0] * 15,
                    [0.9238795] * 15,
                    [0] * 15,
                    [0] * 15,
                    [0.3826834] * 15,
                ]
            ).T,
            {'shape': 'box', 'size': np.array([0.08, 0.08]), 'offset': 0.01},
            True,
            np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
            None,
        ),
        (  # 85
            np.array([[1, 1], [1, 1]]),
            np.array(
                [
                    [0.24, 0.36, 0.48] * 3,
                    [0] * 3 + [0.12] * 3 + [0.24] * 3,
                    [0] * 9,
                    [0.9238795] * 9,
                    [0] * 9,
                    [0] * 9,
                    [0.3826834] * 9,
                ]
            ).T,
            {'shape': 'box', 'size': np.array([0.08, 0.08]), 'offset': 0.01},
            True,
            np.array([0, 0, 0, 0, 0, 0, 1, 0, 0]),
            None,
        ),
        (  # 86
            np.array([[0, 1], [1, 1]]),
            np.array(
                [
                    [0.24, 0.36, 0.48] * 3 + [0.4, 0.399] + [0.36] * 2 + [0.4, 0.28],
                    [0.24] * 3 + [0.36] * 3 + [0.48] * 3 + [0.36] * 2 + [0.4, 0.399] + [0.4, 0.28],
                    [0] * 15,
                    [0.9238795] * 15,
                    [0] * 15,
                    [0] * 15,
                    [0.3826834] * 15,
                ]
            ).T,
            {'shape': 'box', 'size': np.array([0.08, 0.08]), 'offset': 0.01},
            True,
            np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
            None,
        ),
        (  # 87
            np.array([[1, 1], [1, 1]]),
            np.array(
                [
                    [0.24, 0.36, 0.48] * 3,
                    [0.24] * 3 + [0.36] * 3 + [0.48] * 3,
                    [0] * 9,
                    [0.9238795] * 9,
                    [0] * 9,
                    [0] * 9,
                    [0.3826834] * 9,
                ]
            ).T,
            {'shape': 'box', 'size': np.array([0.08, 0.08]), 'offset': 0.01},
            True,
            np.array([1, 0, 0, 0, 0, 0, 0, 0, 0]),
            None,
        ),
        # different sizes
        (  # 88
            np.array([[1, 1], [1, 1]]),
            np.array([[0.24, 0.24], [0.24, 0.24], [0, 0], [0.9238795] * 2, [0] * 2, [0] * 2, [0.3826834] * 2]).T,
            {'shape': 'box', 'size': np.array([0.08, 0.08]), 'offset': 0.01},
            True,
            np.array([1, 1]),
            np.array([[0.08, 0.08], [0.02, 0.02]]),
        ),
        (  # 89
            np.array([[1, 1], [1, 1]]),
            np.array([[0.24, 0.24], [0.24, 0.24], [0, 0], [0.9238795] * 2, [0] * 2, [0] * 2, [0.3826834] * 2]).T,
            {'shape': 'box', 'size': np.array([0.08, 0.08]), 'offset': 0.01},
            True,
            np.array([1, 1]),
            np.array([[0.02, 0.08], [0.08, 0.02]]),
        ),
        (  # 90
            np.array([[1, 1], [1, 1]]),
            np.array([[0.12, 0.12], [0.12, 0.12], [0, 0], [0.9238795] * 2, [0] * 2, [0] * 2, [0.3826834] * 2]).T,
            {'shape': 'box', 'size': np.array([0.08, 0.08]), 'offset': 0.01},
            True,
            np.array([0, 1]),
            np.array([[0.08, 0.08], [0.02, 0.02]]),
        ),
        (  # 91
            np.array([[1, 1], [1, 1]]),
            np.array([[0.12, 0.12], [0.12, 0.12], [0, 0], [0.9238795] * 2, [0] * 2, [0] * 2, [0.3826834] * 2]).T,
            {'shape': 'box', 'size': np.array([0.08, 0.08]), 'offset': 0.01},
            True,
            np.array([1, 1]),
            np.array([[0.02, 0.08], [0.08, 0.02]]),
        ),
        # mover larger than tile
        (  # 92
            np.array([[1, 0, 1], [1, 1, 1], [1, 1, 1]]),
            np.array(
                [
                    [0.24, 0.36, 0.48] * 3,
                    [0.24] * 3 + [0.36] * 3 + [0.48] * 3,
                    [0] * 9,
                    [1] * 9,
                    [0] * 9,
                    [0] * 9,
                    [0] * 9,
                ]
            ).T,
            {'shape': 'box', 'size': np.array([0.3, 0.3]), 'offset': 0.01},
            True,
            np.array([0, 0, 0, 0, 0, 0, 0, 0, 0]),
            None,
        ),
        (  # 93
            np.array([[1, 1, 1], [1, 1, 1], [1, 0, 1]]),
            np.array(
                [
                    [0.24, 0.36, 0.48] * 3,
                    [0.24] * 3 + [0.36] * 3 + [0.48] * 3,
                    [0] * 9,
                    [1] * 9,
                    [0] * 9,
                    [0] * 9,
                    [0] * 9,
                ]
            ).T,
            {'shape': 'box', 'size': np.array([0.3, 0.3]), 'offset': 0.01},
            True,
            np.array([0, 0, 0, 0, 0, 0, 0, 0, 0]),
            None,
        ),
        (  # 94
            np.array([[1, 1, 1], [0, 1, 1], [1, 1, 1]]),
            np.array(
                [
                    [0.24, 0.36, 0.48] * 3,
                    [0.24] * 3 + [0.36] * 3 + [0.48] * 3,
                    [0] * 9,
                    [1] * 9,
                    [0] * 9,
                    [0] * 9,
                    [0] * 9,
                ]
            ).T,
            {'shape': 'box', 'size': np.array([0.3, 0.3]), 'offset': 0.01},
            True,
            np.array([0, 0, 0, 0, 0, 0, 0, 0, 0]),
            None,
        ),
        (  # 95
            np.array([[1, 1, 1], [1, 1, 0], [1, 1, 1]]),
            np.array(
                [
                    [0.24, 0.36, 0.48] * 3,
                    [0.24] * 3 + [0.36] * 3 + [0.48] * 3,
                    [0] * 9,
                    [1] * 9,
                    [0] * 9,
                    [0] * 9,
                    [0] * 9,
                ]
            ).T,
            {'shape': 'box', 'size': np.array([0.3, 0.3]), 'offset': 0.01},
            True,
            np.array([0, 0, 0, 0, 0, 0, 0, 0, 0]),
            None,
        ),
        (  # 96
            np.array([[0, 1, 1], [1, 1, 1], [1, 1, 1]]),
            np.array(
                [
                    [0.24, 0.36, 0.48] * 3,
                    [0.24] * 3 + [0.36] * 3 + [0.48] * 3,
                    [0] * 9,
                    [1] * 9,
                    [0] * 9,
                    [0] * 9,
                    [0] * 9,
                ]
            ).T,
            {'shape': 'box', 'size': np.array([0.3, 0.3]), 'offset': 0.01},
            True,
            np.array([0, 0, 0, 0, 0, 0, 0, 0, 0]),
            None,
        ),
        (  # 97
            np.array([[1, 1, 0], [1, 1, 1], [1, 1, 1]]),
            np.array(
                [
                    [0.24, 0.36, 0.48] * 3,
                    [0.24] * 3 + [0.36] * 3 + [0.48] * 3,
                    [0] * 9,
                    [1] * 9,
                    [0] * 9,
                    [0] * 9,
                    [0] * 9,
                ]
            ).T,
            {'shape': 'box', 'size': np.array([0.3, 0.3]), 'offset': 0.01},
            True,
            np.array([0, 0, 0, 0, 0, 0, 0, 0, 0]),
            None,
        ),
        (  # 98
            np.array([[1, 1, 1], [1, 1, 1], [0, 1, 1]]),
            np.array(
                [
                    [0.24, 0.36, 0.48] * 3,
                    [0.24] * 3 + [0.36] * 3 + [0.48] * 3,
                    [0] * 9,
                    [1] * 9,
                    [0] * 9,
                    [0] * 9,
                    [0] * 9,
                ]
            ).T,
            {'shape': 'box', 'size': np.array([0.3, 0.3]), 'offset': 0.01},
            True,
            np.array([0, 0, 0, 0, 0, 0, 0, 0, 0]),
            None,
        ),
        (  # 99
            np.array([[1, 1, 1], [1, 1, 1], [1, 1, 0]]),
            np.array(
                [
                    [0.24, 0.36, 0.48] * 3,
                    [0.24] * 3 + [0.36] * 3 + [0.48] * 3,
                    [0] * 9,
                    [1] * 9,
                    [0] * 9,
                    [0] * 9,
                    [0] * 9,
                ]
            ).T,
            {'shape': 'box', 'size': np.array([0.3, 0.3]), 'offset': 0.01},
            True,
            np.array([0, 0, 0, 0, 0, 0, 0, 0, 0]),
            None,
        ),
    ],
)
def test_mover_position_is_valid_check(layout_tiles, qpos, collision_params, add_safety_offset, expected_result, c_size):
    env = BasicMagBotEnv(layout_tiles=layout_tiles, num_movers=1, collision_params=collision_params)

    num_qpos = qpos.shape[0]
    pos_is_valid = env.qpos_is_valid(qpos, c_size=c_size if c_size is not None else env.c_size, add_safety_offset=add_safety_offset)

    # test output shape and result
    assert len(pos_is_valid.shape) == 1
    assert pos_is_valid.shape[0] == num_qpos
    assert (pos_is_valid == expected_result).all()


# 3x3 layout with absent tile (2, 2); tile size 0.24 m -> tile centers at 0.12, 0.36, 0.60 m
ROTATION_TEST_LAYOUT = np.array([[1, 1, 1], [1, 1, 1], [1, 1, 0]])


def _qpos_from_xy_yaw(xy: list, yaw_deg: list | float = 0.0) -> np.ndarray:
    """Build qpos of shape (num_qpos, 7) from (x, y) positions and yaw angles in degrees."""
    xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    yaw = np.deg2rad(np.broadcast_to(np.asarray(yaw_deg, dtype=np.float64), (xy.shape[0],)))
    qpos = np.zeros((xy.shape[0], 7))
    qpos[:, :2] = xy
    qpos[:, 3] = np.cos(yaw / 2)
    qpos[:, 6] = np.sin(yaw / 2)
    return qpos


def _sorted_points(points: np.ndarray) -> np.ndarray:
    """Sort (x, y) points lexicographically for order-independent comparisons."""
    return points[np.lexsort((points[:, 1], points[:, 0]))]


@pytest.mark.parametrize(
    'layout_tiles, expected_indices',
    [
        # points at the border of the layout and points touching the absent tile (2, 2) are no rotation points
        (ROTATION_TEST_LAYOUT, [(m, n) for m in range(1, 6) for n in range(1, 6) if not (m >= 4 and n >= 4)]),
        # complete layout: all points except the ones at the border
        (np.ones((2, 3)), [(m, n) for m in range(1, 4) for n in range(1, 6)]),
        # single tile: only the center
        (np.ones((1, 1)), [(1, 1)]),
    ],
)
def test_get_default_tile_rotation_points(layout_tiles, expected_indices):
    env = BasicMagBotEnv(layout_tiles=layout_tiles, num_movers=1, render_mode=None)
    # candidate points are spaced half a tile (0.12 m) apart
    expected = np.array(expected_indices, dtype=np.float64) * 0.12

    points = env.get_default_tile_rotation_points()

    assert points.shape == (len(expected_indices), 2)
    assert np.allclose(_sorted_points(points), _sorted_points(expected))
    # used by default
    assert np.allclose(_sorted_points(env.rotation_points), _sorted_points(expected))


def test_custom_rotation_points():
    custom_points = np.array([[0.30, 0.30], [0.4237, 0.1]])
    qpos = _qpos_from_xy_yaw([[0.30, 0.30], [0.4245, 0.1], [0.36, 0.36]], yaw_deg=45.0)

    # Custom rotation points
    env = BasicMagBotEnv(layout_tiles=ROTATION_TEST_LAYOUT, num_movers=1, render_mode=None, rotation_points=custom_points)
    try:
        assert np.allclose(env.rotation_points, custom_points)
        assert np.array_equal(env.full_rotation_possible(qpos=qpos), [True, True, False])
        for qpos_i, expected in zip(qpos, [False, False, True], strict=True):
            assert env.check_mover_rotation(mover_names=env.mover_names, mover_qpos=qpos_i[np.newaxis, :])[0] == expected
    finally:
        env.close()

    # Default rotation points
    env = BasicMagBotEnv(layout_tiles=ROTATION_TEST_LAYOUT, num_movers=1, render_mode=None)
    try:
        assert np.array_equal(env.full_rotation_possible(qpos=qpos), [False, False, True])
    finally:
        env.close()

    # No rotation points
    for empty_points in (np.empty((0, 2)), []):
        env = BasicMagBotEnv(layout_tiles=ROTATION_TEST_LAYOUT, num_movers=1, render_mode=None, rotation_points=empty_points)
        try:
            assert env.rotation_points.shape == (0, 2)
            assert not env.full_rotation_possible(qpos=qpos).any()
            assert env.check_mover_rotation(mover_names=env.mover_names, mover_qpos=qpos[2:])[0]
        finally:
            env.close()

    # Invalid shapes
    for invalid_points in (np.array([0.3, 0.3]), np.zeros((2, 3))):
        with pytest.raises(AssertionError):
            BasicMagBotEnv(layout_tiles=ROTATION_TEST_LAYOUT, num_movers=1, render_mode=None, rotation_points=invalid_points)


class _MinimalSingleAgentEnv(BasicMagBotSingleAgentEnv):
    """Minimal concrete ``BasicMagBotSingleAgentEnv`` (the abstract methods are not used by the tests)."""

    def _get_obs(self):
        return np.zeros(0)

    def _get_info(self, *args, **kwargs):
        return {}

    def compute_reward(self, *args, **kwargs):
        return 0.0

    def compute_terminated(self, *args, **kwargs):
        return False

    def compute_truncated(self, *args, **kwargs):
        return False


@pytest.mark.parametrize('env_cls', [_MinimalSingleAgentEnv, BasicMagBotMultiAgentEnv], ids=['single_agent', 'multi_agent'])
def test_rotation_points_forwarded_by_rl_base_envs(env_cls):
    custom_points = np.array([[0.30, 0.30], [0.4237, 0.1]])

    env = env_cls(layout_tiles=ROTATION_TEST_LAYOUT, num_movers=1, render_mode=None, rotation_points=custom_points)
    try:
        assert np.allclose(env.rotation_points, custom_points)
    finally:
        env.close()

    # default: tile rotation points
    env = env_cls(layout_tiles=ROTATION_TEST_LAYOUT, num_movers=1, render_mode=None)
    try:
        assert np.allclose(_sorted_points(env.rotation_points), _sorted_points(env.get_default_tile_rotation_points()))
    finally:
        env.close()


@pytest.mark.parametrize(
    'xy, tol, expected',
    [
        # nine points of tile (1, 1); corner (0.48, 0.48) touches the absent tile (2, 2)
        (
            [[0.36, 0.36], [0.24, 0.24], [0.48, 0.24], [0.24, 0.48], [0.48, 0.48], [0.36, 0.24], [0.36, 0.48], [0.24, 0.36], [0.48, 0.36]],
            0.001,
            [True, True, True, True, False, True, True, True, True],
        ),
        # tile centers at the layout border are rotation points (the mover covers only one tile)
        ([[0.12, 0.12], [0.12, 0.60], [0.60, 0.12], [0.60, 0.36]], 0.001, [True] * 4),
        # corners and edge midpoints at the layout border are no rotation points (the mover would not fully cover tiles)
        ([[0.0, 0.0], [0.72, 0.0], [0.0, 0.12], [0.36, 0.72], [0.0, 0.24]], 0.001, [False] * 5),
        # default tolerance (Euclidean distance)
        ([[0.3609, 0.36], [0.3611, 0.36], [0.36, 0.3591], [0.3608, 0.3608]], 0.001, [True, False, True, False]),
        # custom tolerance
        ([[0.363, 0.36], [0.36, 0.366]], 0.005, [True, False]),
        # (almost) zero tolerance
        ([[0.36, 0.36], [0.3601, 0.36]], 1e-9, [True, False]),
        # arbitrary positions on tiles
        ([[0.30, 0.30], [0.18, 0.36], [0.12, 0.06]], 0.001, [False] * 3),
        # no point touching the absent tile (2, 2) is a rotation point
        (
            [[0.60, 0.60], [0.72, 0.60], [0.60, 0.72], [0.72, 0.72], [0.60, 0.48], [0.48, 0.60], [0.48, 0.48], [0.72, 0.48]],
            0.001,
            [False] * 8,
        ),
        # outside the layout
        ([[-0.24, 0.12], [0.12, 0.96], [-0.0005, 0.0]], 0.001, [False] * 3),
    ],
)
def test_full_rotation_possible(xy, tol, expected):
    env = BasicMagBotEnv(layout_tiles=ROTATION_TEST_LAYOUT, num_movers=1, render_mode=None)
    qpos = _qpos_from_xy_yaw(xy, yaw_deg=30.0)

    result = env.full_rotation_possible(qpos=qpos, tol=tol)

    assert result.shape == (len(xy),)
    assert result.dtype == bool
    assert (result == np.array(expected)).all()


@pytest.mark.parametrize(
    'xy, yaw_deg, kwargs, expected',
    [
        # rotation point: any yaw is allowed
        ([0.36, 0.36], [0, 10.5, 45, 135, -170, 359], {}, [False] * 6),
        ([0.24, 0.48], [45], {}, [False]),
        # no rotation point: yaw must be within 10° of the nearest multiple of 90°
        (
            [0.30, 0.30],
            [0, 5, -9.9, 10.5, -10.5, 45, 85, 95, -95, 180, 189, 200, 275],
            {},
            [False, False, False, True, True, True, False, False, False, False, False, True, False],
        ),
        # custom yaw limit
        ([0.30, 0.30], [5, 15, 25, -25], {'max_yaw_deviation': np.deg2rad(20.0)}, [False, False, True, True]),
        # tolerance
        ([0.362, 0.36], [45], {}, [True]),
        ([0.362, 0.36], [45], {'tol': 0.005}, [False]),
        # center of the absent tile, corner next to the absent tile, and edge midpoint at the layout border are no rotation points
        ([0.60, 0.60], [45], {}, [True]),
        ([0.48, 0.48], [5, 45], {}, [False, True]),
        ([0.0, 0.36], [5, 45], {}, [False, True]),
    ],
)
def test_check_mover_rotation(xy, yaw_deg, kwargs, expected):
    env = BasicMagBotEnv(layout_tiles=ROTATION_TEST_LAYOUT, num_movers=1, render_mode=None)

    for yaw, exp in zip(yaw_deg, expected, strict=True):
        mover_qpos = _qpos_from_xy_yaw([xy], yaw_deg=yaw)
        result = env.check_mover_rotation(mover_names=env.mover_names, mover_qpos=mover_qpos, **kwargs)
        assert result.shape == (1,)
        assert result[0] == exp, f'xy={xy}, yaw={yaw}°: expected {exp}, got {result[0]}'


def test_check_mover_rotation_current_qpos():
    # movers are placed in the tile centers by default
    env = BasicMagBotEnv(layout_tiles=ROTATION_TEST_LAYOUT, num_movers=2, render_mode=None)
    result = env.check_mover_rotation(mover_names=env.mover_names)
    assert result.shape == (2,)
    assert not result.any()

    # move mover 1 off the rotation point and rotate it by 45° -> violation
    env.data.qpos[env.mover_qpos_indices[1]] = _qpos_from_xy_yaw([[0.15, 0.36]], yaw_deg=45.0)[0] + np.array(
        [0, 0, env.data.qpos[env.mover_qpos_indices[1, 2]], 0, 0, 0, 0]
    )
    result = env.check_mover_rotation(mover_names=env.mover_names)
    assert (result == np.array([False, True])).all()
    assert (env.check_mover_rotation(mover_names=[env.mover_names[1]]) == np.array([True])).all()


def _frame_geom_bounds(env, prefix):
    """Return world-space mesh bounds for frame geoms matching a name prefix."""
    bounds = []
    for geom_id in range(env.model.ngeom):
        geom = env.model.geom(geom_id)
        if not (geom.name or '').startswith(prefix):
            continue
        mesh_id = int(geom.dataid[0])
        start = env.model.mesh_vertadr[mesh_id]
        stop = start + env.model.mesh_vertnum[mesh_id]
        vertices = env.model.mesh_vert[start:stop]
        world = vertices @ env.data.geom_xmat[geom_id].reshape(3, 3).T + env.data.geom_xpos[geom_id]
        bounds.append((world.min(axis=0), world.max(axis=0)))
    return np.array(bounds)


@pytest.mark.parametrize('enabled', [None, False])
def test_profile_frame_disabled(enabled):
    kwargs = {} if enabled is None else {'use_profile_frame': enabled}
    env = BasicMagBotEnv(np.ones((1, 1)), 1, render_mode=None, **kwargs)
    try:
        assert not env.use_profile_frame
        assert env.model.nmesh == 0
        assert env.model.nbody == 3
        assert 'profile_frame' not in env.generate_model_xml_string()
    finally:
        env.close()


@pytest.mark.parametrize(
    'layout, num_sections',
    [
        (np.ones((1, 1)), 4),
        (np.ones((3, 2)), 4),
        (np.array([[1, 1], [1, 0]]), 6),
        (np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]]), 8),
        (np.eye(2, dtype=int), 8),
        (np.array([[1, 0, 1]]), 8),
        (np.array([[1, 1, 1], [1, 0, 1], [1, 1, 0]]), 10),
    ],
)
@pytest.mark.parametrize('tile_xy', [(0.24, 0.24), (0.32, 0.32), (0.18, 0.41), (0.11, 0.13)])
def test_profile_frame_geometry(layout, num_sections, tile_xy):
    env = BasicMagBotEnv(layout, 1, tile_params={'size': np.array([*tile_xy, 0.0352]) / 2}, render_mode=None, use_profile_frame=True)
    try:
        profiles = _frame_geom_bounds(env, 'profile_frame_profile_')
        covers = _frame_geom_bounds(env, 'profile_frame_cover_')
        assert len(profiles) == len(covers) == num_sections
        for bounds in (profiles, covers):
            np.testing.assert_allclose(bounds[:, 0, 2], -0.035, atol=1e-7)
            np.testing.assert_allclose(bounds[:, 1, 2], 0.065, atol=1e-7)
        np.testing.assert_allclose(np.min(np.diff(covers[:, :, :2], axis=1), axis=2).ravel(), 0.001, atol=1e-7)
        np.testing.assert_allclose(np.max(np.diff(covers[:, :, :2], axis=1), axis=2).ravel(), 0.05, atol=1e-7)
        for lower, upper in profiles:
            assert np.any(np.isclose((upper - lower)[:2], 0.05, atol=1e-7))
        for idx, (profile, cover) in enumerate(zip(profiles, covers, strict=True)):
            profile_box = box(*profile[0, :2], *profile[1, :2])
            cover_box = box(*cover[0, :2], *cover[1, :2])
            assert profile_box.distance(cover_box) < 1e-7
            support = env.model.geom(f'table_support_{idx}')
            center = env.data.geom_xpos[support.id, :2]
            np.testing.assert_allclose(center - support.size[:2], np.minimum(profile[0, :2], cover[0, :2]), atol=1e-7)
            np.testing.assert_allclose(center + support.size[:2], np.maximum(profile[1, :2], cover[1, :2]), atol=1e-7)

        tiles = unary_union(
            [box(i * tile_xy[0], j * tile_xy[1], (i + 1) * tile_xy[0], (j + 1) * tile_xy[1]) for i, j in np.argwhere(layout)]
        )
        footprints = [box(*lower[:2], *upper[:2]) for lower, upper in np.concatenate((profiles, covers))]
        expected = tiles.buffer(0.05, join_style=2).difference(tiles)
        actual = unary_union(footprints)
        assert actual.symmetric_difference(expected).area < 1e-7
        assert actual.intersection(tiles).area < 1e-8
        for idx, footprint in enumerate(footprints):
            assert all(footprint.intersection(other).area < 1e-8 for other in footprints[:idx])
        frame_body = env.model.body('profile_frame')
        assert frame_body.jntnum[0] == 0
        assert frame_body.parentid[0] == 0
    finally:
        env.close()


@pytest.mark.parametrize('tile_width, tile_thickness', [(0.24, 0.0352), (0.32, 0.0488), (0.24, 0.035)])
@pytest.mark.parametrize('use_profile_frame', [False, True])
def test_table_and_profile_supports(tile_width, tile_thickness, use_profile_frame):
    """The table spans the ground-to-tile distance and supports fill any gap below the frame."""
    env = BasicMagBotEnv(
        np.ones((1, 1)),
        1,
        tile_params={'size': np.array([tile_width, tile_width, tile_thickness]) / 2},
        table_height=0.2,
        render_mode=None,
        use_profile_frame=use_profile_frame,
    )
    try:

        def z_bounds(name):
            geom = env.model.geom(name)
            center = env.data.geom_xpos[geom.id, 2]
            return center - geom.size[2], center + geom.size[2]

        tile_bottom, tile_top = z_bounds('tile_0_0')
        table_bottom, table_top = z_bounds('table')
        assert tile_top == pytest.approx(0)
        assert table_top == pytest.approx(tile_bottom)
        assert table_bottom == pytest.approx(env.data.geom_xpos[env.model.geom('ground_plane').id, 2])
        names = (env.model.geom(i).name for i in range(env.model.ngeom))
        supports = [name for name in names if name.startswith('table_support_')]
        if use_profile_frame and tile_thickness > 0.035:
            assert len(supports) == 4
            for name in supports:
                np.testing.assert_allclose(z_bounds(name), [table_top, -0.035], atol=1e-10)
        else:
            assert not supports
    finally:
        env.close()


@pytest.mark.parametrize('tile_thickness, table_height', [(0.0352, 0.4), (0.08, 0.2)])
def test_profile_frame_height_relative_to_tile_surface(tile_thickness, table_height):
    env = BasicMagBotEnv(
        np.ones((1, 1)),
        1,
        tile_params={'size': np.array([0.12, 0.12, tile_thickness / 2])},
        table_height=table_height,
        render_mode=None,
        use_profile_frame=True,
    )
    try:
        tile = env.model.geom('tile_0_0')
        tile_top = env.data.geom_xpos[tile.id, 2] + tile.size[2]
        bounds = _frame_geom_bounds(env, 'profile_frame_')
        np.testing.assert_allclose(bounds[:, 1, 2] - tile_top, 0.065, atol=1e-7)
        np.testing.assert_allclose(bounds[:, 0, 2] - tile_top, -0.035, atol=1e-7)
    finally:
        env.close()


@pytest.mark.parametrize('tile_length', [0.04, 0.08])
def test_profile_frame_rejects_narrow_holes(tile_length):
    layout = np.ones((3, 3))
    layout[1, 1] = 0
    kwargs = {'tile_params': {'size': np.array([tile_length / 2, tile_length / 2, 0.0176])}, 'render_mode': None}
    with pytest.raises(ValueError, match='Profile frame does not fit'):
        BasicMagBotEnv(layout, 1, use_profile_frame=True, **kwargs)
    env = BasicMagBotEnv(layout, 1, **kwargs)
    env.close()


def test_profile_frame_multi_agent_initialization():
    env = BasicMagBotMultiAgentEnv(np.ones((1, 1)), 1, render_mode=None, use_profile_frame=True)
    try:
        assert env.model.body('profile_frame').id > 0
        assert env.agents == env.possible_agents == env.mover_names
    finally:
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
