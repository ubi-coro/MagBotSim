from copy import deepcopy
from dataclasses import replace
from xml.etree import ElementTree

import mujoco
import numpy as np
import pytest

import magbotsim
from magbotsim import GripperMagBotsAPM4330, GripperMagBotsAPM4330Params


CYCLE_TIME = 0.001
MOVER_Z = 0.001
NUM_SAMPLES = 50


def _new_gripper(indices=((0,), (1,), (2,)), params=None):
    arrays = [np.asarray(index, dtype=int) for index in indices]
    return GripperMagBotsAPM4330(
        num_magbots=len(arrays[0]),
        num_movers=3 * len(arrays[0]),
        indices_mover_c0=arrays[0],
        indices_mover_c1=arrays[1],
        indices_mover_c2=arrays[2],
        magbot_params=params if params is not None else GripperMagBotsAPM4330Params(),
        cycle_time=CYCLE_TIME,
    )


def _make_model(indices=((0,), (1,), (2,))):
    gripper = _new_gripper(indices)
    model = gripper._build_calibration_model()
    gravity = model.opt.gravity.copy()
    gripper.update_cached_mujoco_data(model)
    np.testing.assert_array_equal(model.opt.gravity, gravity)
    return gripper, model


@pytest.fixture(scope='module')
def calibrated_model():
    return _make_model()


@pytest.fixture(scope='module')
def grouped_model():
    return _make_model(((0, 1), (2, 3), (4, 5)))


@pytest.fixture
def gripper_model(calibrated_model):
    gripper, model = calibrated_model
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return deepcopy(gripper), model, data


def _observations(gripper, headings, mover_yaws):
    qpos = np.zeros((3 * gripper.num_magbots, 7))
    qpos[:, 2] = MOVER_Z
    qpos[:, 3] = np.cos(mover_yaws / 2)
    qpos[:, 6] = np.sin(mover_yaws / 2)
    for bot, (c0, c1, c2) in enumerate(gripper.connection_mover_indices):
        center = np.array([2.0 * bot, 0.0])
        heading = headings[bot]
        offset = 0.2 * np.array([np.cos(heading), np.sin(heading)])
        qpos[c0, :2] = center - offset
        qpos[c1, :2] = center + offset
        qpos[c2, :2] = center + 0.2 * np.array([np.sin(heading), -np.cos(heading)])
    return qpos


def _targets(yaws):
    poses = np.zeros((len(yaws), 6))
    poses[:, 5] = yaws
    return poses


def _mover_controls(model, data, count):
    return np.array([data.ctrl[model.actuator(f'magbot_mover_actuator_c_{i}').id] for i in range(count)])


@pytest.mark.parametrize('ratio', [0.9969, 1.1])
def test_equal_connection_ratios_are_accepted(ratio):
    """Accept equal connection-0/1 ratios, including nondefault equal values."""
    params = replace(GripperMagBotsAPM4330Params(), s_m0=ratio, s_m1=ratio)
    gripper = _new_gripper(params=params)
    assert gripper.magbot_params == params


@pytest.mark.parametrize('ratio', [1.1, 0.9969 + 1e-12])
def test_unequal_connection_ratios_are_rejected(ratio):
    """Reject unequal ratios, which would couple continuous C into A and B."""
    params = replace(GripperMagBotsAPM4330Params(), s_m1=ratio)
    with pytest.raises(ValueError, match='equal s_m0 and s_m1'):
        _new_gripper(params=params)


@pytest.mark.parametrize(
    'first_call, num_magbots, single_track, c_turns',
    [
        pytest.param('ik', 1, False, 0, id='ik-default'),
        pytest.param('ik', 1, True, 0, id='ik-single-track'),
        pytest.param('ik', 1, False, 2, id='ik-full-turns'),
        pytest.param('ik', 1, True, 2, id='ik-single-track-full-turns'),
        pytest.param('fk', 1, False, 0, id='fk-one-magbot'),
        pytest.param('fk', 2, False, 0, id='fk-two-magbots'),
    ],
)
def test_standalone_kinematics_calibrates_once(calibrated_model, monkeypatch, first_call, num_magbots, single_track, c_turns):
    """Calibrate on the first FK or IK call without an environment or mover assignments, then reuse the splines for both."""

    def unexpected_simulation(*args, **kwargs):
        pytest.fail('Standalone kinematics must not create an environment or repeat calibration.')

    monkeypatch.setattr(magbotsim.BasicMagBotEnv, '__init__', unexpected_simulation)
    gripper = GripperMagBotsAPM4330(num_magbots=num_magbots, num_movers=3 * num_magbots)
    assert gripper._finger_distance_to_angle_spline is None
    assert gripper._finger_angle_to_distance_spline is None
    if first_call == 'ik':
        rng = np.random.default_rng(42)
        z_m = rng.uniform(0.001, 0.003, NUM_SAMPLES)
        poses = _sample_gripper_poses(gripper.magbot_params, z_m, rng)
        poses[:, 5] += 2 * np.pi * c_turns
        poses[:, 6] = np.maximum(poses[:, 6], 0.001)
        movers = gripper.gripperSetPose2MoverSetPose(poses, z_m=z_m, single_track=single_track)
        first_result = movers
    else:
        z_m = MOVER_Z
        poses = np.array([[0.48, 0.48, 0.38, -0.3, 0.2, 0.0, 0.01]])
        # Prepare FK input using a separate calibrated object, leaving the object under test uncalibrated.
        reference, _ = calibrated_model
        movers = reference.gripperSetPose2MoverSetPose(poses, z_m=z_m)
        first_result = gripper.moverSetPose2GripperSetPose(movers, c_turns=c_turns)

    monkeypatch.setattr(mujoco, 'mj_step', unexpected_simulation)
    monkeypatch.setattr(GripperMagBotsAPM4330, '_build_calibration_model', unexpected_simulation)
    monkeypatch.setattr(gripper, '_build_finger_distance_calibration', unexpected_simulation)
    actual = gripper.moverSetPose2GripperSetPose(movers, c_turns=c_turns)
    repeated_movers = gripper.gripperSetPose2MoverSetPose(poses, z_m=z_m, single_track=single_track)
    np.testing.assert_array_equal(repeated_movers if first_call == 'ik' else actual, first_result)

    assert not hasattr(gripper, 'gripper_pad_1_geom_ids')
    assert not hasattr(gripper, 'mover_actuator_names')
    assert movers.shape == (poses.shape[0], 3, 6)
    np.testing.assert_allclose(actual[:, :6], poses[:, :6], atol=1e-12, rtol=0)
    np.testing.assert_allclose(actual[:, 6], poses[:, 6], atol=5e-5, rtol=0)


@pytest.mark.parametrize('pad_scale', [1.0, 0.9])
def test_standalone_calibration_matches_regular_model(monkeypatch, pad_scale):
    """Compare both spline directions with a regular headless environment, also after a finger-model change."""
    generate_xml = GripperMagBotsAPM4330.generate_magbot_xml_strings

    def generate_scaled_pad_xml(self, *args, **kwargs):
        parts = generate_xml(self, *args, **kwargs)
        # Change the shared XML source to verify that neither calibration uses stale stored samples.
        assets = ElementTree.fromstring(f'<asset>{parts["custom_assets_xml_str"]}</asset>')
        pad = assets.find("mesh[@name='finger_pad']")
        assert pad is not None
        scale = np.fromstring(pad.get('scale', '1 1 1'), sep=' ') * pad_scale
        pad.set('scale', ' '.join(map(str, scale)))
        parts['custom_assets_xml_str'] = ''.join(ElementTree.tostring(child, encoding='unicode') for child in assets)
        return parts

    monkeypatch.setattr(GripperMagBotsAPM4330, 'generate_magbot_xml_strings', generate_scaled_pad_xml)
    reference = _new_gripper()
    positions = np.array(
        [
            [0.24, 0.36],
            [0.24 + reference.DEFAULT_M0M1_DIST, 0.36],
            [0.24 + reference.DEFAULT_M0M1_DIST / 2, 0.36 - reference.DEFAULT_M2_OFFSET],
        ]
    )
    parts = reference.generate_magbot_xml_strings(np.array([[*positions[0], MOVER_Z]]), {'custom_mover_body_xml_str_list': [None] * 3})
    parts['custom_outworldbody_xml_str'] += f'<actuator>{reference.generate_actuator_xml_strings()}</actuator>'
    env = magbotsim.BasicMagBotEnv(
        layout_tiles=np.ones((4, 3)),
        num_movers=3,
        initial_mover_start_xy_pos=positions,
        initial_mover_zpos=MOVER_Z,
        custom_model_xml_strings=parts,
        render_mode=None,
    )
    try:
        reference.update_cached_mujoco_data(env.model)
        standalone = GripperMagBotsAPM4330(num_magbots=1, num_movers=3)
        angle_grid = reference._finger_angle_grid_by_angle
        angles = np.linspace(angle_grid[0], angle_grid[-1], 1001)
        np.testing.assert_allclose(
            standalone.finger_angle_to_distance(angles), reference.finger_angle_to_distance(angles), atol=5e-5, rtol=0
        )
        distances = np.linspace(
            max(standalone.finger_distance_min, reference.finger_distance_min),
            min(standalone.finger_distance_max, reference.finger_distance_max),
            1001,
        )
        # Express disagreement in the inverse spline as a pad-distance error on the regular model.
        np.testing.assert_allclose(
            reference.finger_angle_to_distance(standalone.finger_distance_to_angle(distances)),
            reference.finger_angle_to_distance(reference.finger_distance_to_angle(distances)),
            atol=5e-5,
            rtol=0,
        )
    finally:
        env.close()


@pytest.mark.parametrize('already_calibrated', [False, True])
@pytest.mark.parametrize('invalid_direction', ['distance', 'angle'])
def test_failed_finger_calibration_preserves_state(already_calibrated, invalid_direction):
    """Neither a failed first nor second spline may publish partial state or replace a working calibration."""
    gripper = _new_gripper()
    distances, angles = np.array([0.0, 0.01, 0.02]), np.array([0.0, 0.4, 0.8])
    if already_calibrated:
        gripper._set_finger_calibration(distances, angles)
    saved = {name: value for name, value in vars(gripper).items() if name.startswith(('_finger_', 'finger_distance_'))}
    invalid_distances = np.array([0.0, 0.0, 0.02]) if invalid_direction == 'distance' else distances
    invalid_angles = np.array([0.0, 0.4, 0.4]) if invalid_direction == 'angle' else angles

    with pytest.raises(ValueError):
        gripper._set_finger_calibration(invalid_distances, invalid_angles)
    for name, value in saved.items():
        assert getattr(gripper, name) is value

    if already_calibrated:
        np.testing.assert_allclose(gripper.finger_distance_to_angle(distances), angles, atol=1e-12)
        np.testing.assert_allclose(gripper.finger_angle_to_distance(angles), distances, atol=1e-12)
    else:
        assert gripper.finger_distance_min is None and gripper.finger_distance_max is None
        # A failed initialization must still allow lazy calibration on the next public call.
        assert np.isfinite(gripper.finger_distance_to_angle(np.array([0.01]))).all()
        assert gripper.finger_distance_min < gripper.finger_distance_max


@pytest.mark.parametrize('name', ['single_track', 'c_turns'])
@pytest.mark.parametrize('value', [np.zeros((2, 1)), np.zeros(3), np.nan, np.inf])
def test_gripper_rejects_invalid_mode_inputs(name, value):
    gripper = _new_gripper()
    with pytest.raises(ValueError, match=name):
        if name == 'single_track':
            gripper.gripperSetPose2MoverSetPose(np.zeros((2, 7)), z_m=MOVER_Z, single_track=value)
        else:
            gripper.moverSetPose2GripperSetPose(np.zeros((2, 3, 6)), c_turns=value)
    assert gripper._finger_distance_to_angle_spline is None


def test_model_refresh_replaces_existing_calibration(calibrated_model, monkeypatch):
    """Regenerate the splines from the actual model when refreshing cached simulation data."""
    reference, model = calibrated_model
    gripper = deepcopy(reference)

    def unexpected_standalone_model(*args, **kwargs):
        pytest.fail('A supplied simulation model must not trigger standalone model construction.')

    monkeypatch.setattr(GripperMagBotsAPM4330, '_build_calibration_model', unexpected_standalone_model)
    # Seed distinguishable internal samples to detect a skipped model calibration.
    gripper._set_finger_calibration(finger_distances=np.array([0.0, 0.02]), finger_angles=np.array([0.8, 0.0]))
    before = gripper.finger_angle_to_distance(np.array([0.0, 0.8]))
    gravity = model.opt.gravity.copy()
    gripper.update_cached_mujoco_data(model)
    np.testing.assert_array_equal(model.opt.gravity, gravity)
    assert not np.allclose(gripper.finger_angle_to_distance(np.array([0.0, 0.8])), before)
    np.testing.assert_allclose(gripper._finger_distance_grid, reference._finger_distance_grid, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(gripper._finger_angle_grid, reference._finger_angle_grid)


@pytest.mark.parametrize('c_degrees', [-1080, -810, 810, 1080])
def test_inverse_kinematics_retains_full_c_turns(gripper_model, c_degrees):
    """Preserve full C revolutions in all mover yaw targets while XY remains periodic."""
    gripper, _, _ = gripper_model
    pose = np.array([[0.5, 0.5, 0.37, -0.4, 0.2, np.deg2rad(c_degrees), 0.01]])
    actual = gripper.gripperSetPose2MoverSetPose(pose, MOVER_Z)
    wrapped = pose.copy()
    wrapped[:, 5] = (pose[:, 5] + np.pi) % (2 * np.pi) - np.pi
    reference = gripper.gripperSetPose2MoverSetPose(wrapped, MOVER_Z)
    np.testing.assert_allclose(actual[:, :, :5], reference[:, :, :5], atol=1e-12)
    np.testing.assert_allclose(actual[:, :, 5] - reference[:, :, 5], pose[0, 5] - wrapped[0, 5], atol=1e-12)


def test_pid_targets_reach_the_correct_physical_movers(grouped_model):
    """Map distinct PID torques to mover IDs even when connection order is not numeric order."""
    template, model = grouped_model
    gripper = deepcopy(template)
    data = mujoco.MjData(model)
    gripper.Kp, gripper.Ki, gripper.Kd = 2.0, 0.5, 0.25
    target = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    velocity = np.zeros((6, 6))
    velocity[:, 5] = [0.05, -0.1, 0.2, -0.25, 0.3, -0.35]
    observed = _observations(gripper, [0, 0], np.zeros(6))
    gripper.control_gripper(model, data, _targets(target), observed, velocity)
    np.testing.assert_allclose(_mover_controls(model, data, 6), [0.18755, 0.4251, 0.55015, 0.8627, 0.92525, 1.2878], atol=1e-12)
    np.testing.assert_allclose(data.ctrl[gripper.gripper_abf_actuator_ids], 0, atol=1e-12)


def test_two_grippers_keep_independent_turn_counts_and_coupling(grouped_model):
    """Recover A/B/jaw targets through multiple C turns and reversal for two independent grippers."""
    template, model = grouped_model
    gripper = deepcopy(template)
    data = mujoco.MjData(model)
    forward = np.linspace(0, 6 * np.pi, 241)
    route = np.concatenate((forward, forward[-2::-1], -forward[1:]))
    for step, angle in enumerate(route):
        c = np.array([angle, -2 * angle / 3])
        a = -np.array([0.8, 0.5]) * np.sin(angle / 6) ** 2
        b = np.array([0.3, -0.2]) * np.sin(angle / 3)
        finger = np.array([0.4, 0.3]) * np.sin(angle / 10) ** 2
        yaw = np.empty(6)
        yaw[gripper.connection_mover_indices[:, 0]] = -0.9969 * (a + b) + c
        yaw[gripper.connection_mover_indices[:, 1]] = 0.9969 * (a - b) + c
        yaw[gripper.connection_mover_indices[:, 2]] = -182.4376 * finger + a + c
        observed = _observations(gripper, c, yaw)
        if step % 7 == 0:
            observed[:, 3:] *= -1
        gripper.control_gripper(model, data, _targets(yaw), observed, np.zeros((6, 6)))
        np.testing.assert_allclose(data.ctrl[gripper.gripper_abf_actuator_ids], np.column_stack((a, b, finger)), atol=1e-10)
        np.testing.assert_allclose(_mover_controls(model, data, 6), 0, atol=1e-10)
    np.testing.assert_allclose(gripper.gripper_c_unwrapper.yaws, np.deg2rad([-1080, 720]), atol=1e-10)


def test_integral_state_saturates_and_unwinds_immediately(gripper_model):
    """Bound the stored integral torque on all three movers and unwind on the first reversed error."""
    gripper, model, data = gripper_model
    gripper.Kp, gripper.Ki, gripper.Kd = 0.0, 2.0, 0.0
    observed = _observations(gripper, [0], np.zeros(3))
    target = np.array([1.0, -1.0, 1.0])
    for _ in range(1000):
        gripper.control_gripper(model, data, _targets(target), observed, np.zeros((3, 6)))
    np.testing.assert_allclose(gripper.integral_term, target, atol=1e-12)
    gripper.control_gripper(model, data, _targets(-target), observed, np.zeros((3, 6)))
    np.testing.assert_allclose(gripper.integral_term, 0.998 * target, atol=1e-12)
    np.testing.assert_allclose(_mover_controls(model, data, 3), 0.998 * target, atol=1e-12)


@pytest.mark.parametrize('refresh_cache', [False, True])
def test_reset_discards_old_turn_counts_and_integral_state(gripper_model, refresh_cache):
    """Clear accumulated C revolutions and integral torque through reset or public cache refresh."""
    gripper, model, data = gripper_model
    for angle in np.linspace(0, 4 * np.pi, 73):
        yaw = np.repeat(angle, 3)
        observed = _observations(gripper, [angle], yaw)
        gripper.control_gripper(model, data, _targets(yaw + 0.5), observed, np.zeros((3, 6)))
    assert np.all(gripper.integral_term > 0)
    if refresh_cache:
        gravity = model.opt.gravity.copy()
        qpos, ctrl = data.qpos.copy(), data.ctrl.copy()
        gripper.update_cached_mujoco_data(model)
        np.testing.assert_array_equal(model.opt.gravity, gravity)
        np.testing.assert_array_equal(data.qpos, qpos)
        np.testing.assert_array_equal(data.ctrl, ctrl)
    else:
        gripper.reset_yaw_extractor()
    np.testing.assert_array_equal(gripper.integral_term, np.zeros(3))
    observed = _observations(gripper, [0], np.zeros(3))
    gripper.control_gripper(model, data, _targets(np.zeros(3)), observed, np.zeros((3, 6)))
    np.testing.assert_allclose(data.ctrl, 0, atol=1e-12)
    np.testing.assert_allclose(gripper.gripper_c_unwrapper.yaws, 0, atol=1e-12)
    np.testing.assert_allclose(gripper.mover_yaw_extractor.yaws, 0, atol=1e-12)


def test_pose_getter_returns_requested_order_and_actual_pad_distance(grouped_model):
    """Return world poses and geometric pad separations in the requested gripper order."""
    template, model = grouped_model
    gripper = deepcopy(template)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    poses = gripper.get_gripper_pose(model, data, np.array([1, 0]))
    assert poses.shape == (2, 8)
    np.testing.assert_allclose(poses[0, :3] - poses[1, :3], [2, 0, 0], atol=1e-12)
    for row, bot in enumerate([1, 0]):
        site = model.site(f'gripper_pose_site_{bot}').id
        np.testing.assert_allclose(poses[row, :3], data.site_xpos[site], atol=1e-12)
        expected_rotation = data.site_xmat[site]
        actual_rotation = np.empty(9)
        mujoco.mju_quat2Mat(actual_rotation, poses[row, 3:7])
        np.testing.assert_allclose(actual_rotation, expected_rotation, atol=1e-12)
        pad1 = model.geom(f'gripper_pad_1_{bot}').id
        pad2 = model.geom(f'gripper_pad_2_{bot}').id
        distance = mujoco.mj_geomDistance(model, data, pad1, pad2, 1.0, None)
        np.testing.assert_allclose(poses[row, 7], distance, atol=1e-12)


@pytest.fixture
def gripper_magbots():
    magbot_params = GripperMagBotsAPM4330Params()
    magbots = GripperMagBotsAPM4330(
        num_magbots=1,
        num_movers=3,
        indices_mover_c0=np.array([0]),
        indices_mover_c1=np.array([1]),
        indices_mover_c2=np.array([2]),
        magbot_params=magbot_params,
        cycle_time=0.001,
    )
    # synthetic, monotonic finger calibration (usually built from the MuJoCo model in update_cached_mujoco_data);
    # the angle decreases with increasing distance to also test the sorting in _set_finger_calibration
    magbots._set_finger_calibration(finger_distances=np.linspace(0.0, 0.02, 25), finger_angles=np.linspace(0.8, 0.0, 25))
    return magbots


def _sample_gripper_poses(magbot_params: GripperMagBotsAPM4330Params, z_m: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Sample valid gripper poses, i.e. poses that are not clipped by the inverse kinematics. Shape: (NUM_SAMPLES,7)."""
    poses = np.zeros((NUM_SAMPLES, 7))
    poses[:, 0] = rng.uniform(0.3, 1.0, NUM_SAMPLES)  # x
    poses[:, 1] = rng.uniform(0.3, 1.0, NUM_SAMPLES)  # y
    poses[:, 3] = rng.uniform(-np.pi + 0.01, -0.01, NUM_SAMPLES)  # a
    poses[:, 4] = rng.uniform(-np.pi / 2, np.pi / 2, NUM_SAMPLES)  # b
    poses[:, 5] = rng.uniform(-np.pi + 0.01, np.pi - 0.01, NUM_SAMPLES)  # c
    poses[:, 6] = rng.uniform(0.0, magbot_params.f_d_max, NUM_SAMPLES)  # finger distance
    # z: choose the platform height within its limits, such that the gripper z-position is not less than z_d_min
    gripper_offset = z_m + magbot_params.n * np.cos(poses[:, 3])
    z_p_lo = np.maximum(magbot_params.z_p_min, magbot_params.z_d_min - gripper_offset) + 1e-4
    z_p = rng.uniform(z_p_lo, magbot_params.z_p_max - 1e-4)
    poses[:, 2] = z_p + gripper_offset
    return poses


@pytest.mark.parametrize('z_m_is_float', [True, False])
@pytest.mark.parametrize('single_track', [False, True])
def test_gripper_roundtrip_ik_fk(gripper_magbots, z_m_is_float, single_track):
    """Verify that gripper pose -> mover poses (IK) -> gripper pose (FK) returns the original gripper pose."""
    rng = np.random.default_rng(0)
    z_m = 0.001 if z_m_is_float else rng.uniform(0.0005, 0.003, NUM_SAMPLES)
    gripper_poses_d = _sample_gripper_poses(gripper_magbots.magbot_params, np.asarray(z_m), rng)

    mover_poses = gripper_magbots.gripperSetPose2MoverSetPose(gripper_poses_d.copy(), z_m=z_m, single_track=single_track)
    gripper_poses = gripper_magbots.moverSetPose2GripperSetPose(mover_poses)

    assert mover_poses.shape == (NUM_SAMPLES, 3, 6)
    assert gripper_poses.shape == (NUM_SAMPLES, 7)
    assert np.allclose(gripper_poses, gripper_poses_d, atol=1e-9)


@pytest.mark.parametrize('single_track', [False, True])
def test_gripper_roundtrip_fk_ik(gripper_magbots, single_track):
    """Verify that mover poses -> gripper pose (FK) -> mover poses (IK) returns the original mover poses (including the x,y-position
    of the mover attached to connection 2, which is not used by the FK).
    """
    rng = np.random.default_rng(1)
    z_m = 0.002
    mover_poses_d = gripper_magbots.gripperSetPose2MoverSetPose(
        _sample_gripper_poses(gripper_magbots.magbot_params, np.asarray(z_m), rng), z_m=z_m, single_track=single_track
    )

    gripper_poses = gripper_magbots.moverSetPose2GripperSetPose(mover_poses_d)
    mover_poses = gripper_magbots.gripperSetPose2MoverSetPose(gripper_poses, z_m=z_m, single_track=single_track)

    assert np.allclose(mover_poses, mover_poses_d, atol=1e-9)


def test_gripper_fk_single_sample(gripper_magbots):
    """Verify the FK for a single MagBot. Shape: (1,3,6)."""
    z_m, a = 0.001, -0.3
    z = 0.19 + z_m + gripper_magbots.magbot_params.n * np.cos(a)  # platform height 0.19 m
    gripper_pose_d = np.array([[0.48, 0.48, z, a, np.deg2rad(-45.0), 0.2, 0.01]])
    mover_poses = gripper_magbots.gripperSetPose2MoverSetPose(gripper_pose_d.copy(), z_m=z_m)

    gripper_pose = gripper_magbots.moverSetPose2GripperSetPose(mover_poses)

    assert gripper_pose.shape == (1, 7)
    assert np.allclose(gripper_pose, gripper_pose_d)


@pytest.mark.parametrize('height_delta', [0.0, -5e-10, 5e-10])
def test_gripper_fk_uses_first_mover_height(gripper_magbots, height_delta):
    """Use the first mover's height per sample, allowing roundoff and different shared heights between samples."""
    desired = np.array([[0.5, 0.5, 0.38, -0.3, -0.2, 0.2, 0.01], [1.5, 0.7, 0.36, -0.4, 0.3, -0.4, 0.012]])
    movers = gripper_magbots.gripperSetPose2MoverSetPose(desired.copy(), z_m=np.array([0.001, 0.003]))
    movers[:, 1:, 2] += height_delta

    actual = gripper_magbots.moverSetPose2GripperSetPose(movers)

    # Tight tolerance distinguishes the first mover's height from averaging the perturbed heights.
    np.testing.assert_allclose(actual, desired, atol=1e-14, rtol=0)


@pytest.mark.parametrize('mover_index, height_delta', [(0, 2e-9), (1, -2e-9), (2, 2e-9), (2, np.nan), (2, np.inf)])
def test_gripper_fk_rejects_different_mover_heights(gripper_magbots, mover_index, height_delta):
    """Reject height mismatches in any of the three movers and nonfinite heights, including in later samples."""
    desired = np.tile([0.5, 0.5, 0.38, -0.3, 0.2, 0.0, 0.01], (2, 1))
    movers = gripper_magbots.gripperSetPose2MoverSetPose(desired, z_m=np.array([0.001, 0.003]))
    movers[1, mover_index, 2] += height_delta

    with pytest.raises(ValueError, match='flight altitudes'):
        gripper_magbots.moverSetPose2GripperSetPose(movers)


def _gripper_c_turns(mover_poses: np.ndarray, c_reference: np.ndarray) -> np.ndarray:
    """Apply the documented turn-count formula relative to the actual mover-derived raw angle."""
    xy_p = 0.5 * (mover_poses[:, 0, :2] + mover_poses[:, 1, :2])
    offset = mover_poses[:, 1, :2] - xy_p
    c_raw = np.arctan2(offset[:, 1], offset[:, 0])
    return np.rint((c_reference - c_raw) / (2 * np.pi)).astype(int)


def test_gripper_roundtrip_full_turns(gripper_magbots):
    """Verify the round trips IK -> FK and FK -> IK for gripper c-rotations beyond +/-pi, i.e. for a gripper rotated by several full
    turns, if the full turns of the gripper c-rotation are specified (``c_turns``).
    """
    rng = np.random.default_rng(4)
    z_m = 0.001
    gripper_poses_d = _sample_gripper_poses(gripper_magbots.magbot_params, np.asarray(z_m), rng)
    gripper_poses_d[:, 5] = rng.uniform(-3.0 * np.pi, 3.0 * np.pi, NUM_SAMPLES)  # c, incl. negative turns
    mover_poses = gripper_magbots.gripperSetPose2MoverSetPose(gripper_poses_d.copy(), z_m=z_m)
    c_turns = _gripper_c_turns(mover_poses, gripper_poses_d[:, 5])
    assert np.any(c_turns != 0)
    gripper_poses = gripper_magbots.moverSetPose2GripperSetPose(mover_poses, c_turns=c_turns)
    mover_poses_rt = gripper_magbots.gripperSetPose2MoverSetPose(gripper_poses, z_m=z_m)

    assert np.allclose(gripper_poses, gripper_poses_d, atol=1e-9)
    assert np.allclose(mover_poses_rt, mover_poses, atol=1e-9)


@pytest.mark.parametrize('c_degrees', [-900, -540, -180, 180, 540, 900])
def test_gripper_roundtrip_c_angle_boundaries(gripper_magbots, c_degrees):
    """Recover all pose components at odd multiples of pi and on both sides, including adjacent floating-point values."""
    c = np.deg2rad(c_degrees)
    angles = np.array([c - 1e-8, np.nextafter(c, -np.inf), c, np.nextafter(c, np.inf), c + 1e-8])
    z_m, a = 0.001, -0.3
    z = 0.19 + z_m + gripper_magbots.magbot_params.n * np.cos(a)
    desired = np.tile([0.48, 0.48, z, a, 0.2, 0.0, 0.01], (angles.size, 1))
    desired[:, 5] = angles

    mover_poses = gripper_magbots.gripperSetPose2MoverSetPose(desired.copy(), z_m=z_m)
    c_turns = _gripper_c_turns(mover_poses, angles)
    actual = gripper_magbots.moverSetPose2GripperSetPose(mover_poses, c_turns=c_turns)
    mover_poses_rt = gripper_magbots.gripperSetPose2MoverSetPose(actual, z_m=z_m)

    np.testing.assert_allclose(actual, desired, atol=1e-12, rtol=0)
    np.testing.assert_allclose(mover_poses_rt, mover_poses, atol=1e-12, rtol=0)


def test_gripper_fk_c_turns_must_be_integer(gripper_magbots):
    mover_poses = gripper_magbots.gripperSetPose2MoverSetPose(np.array([[0.48, 0.48, 0.3, -0.3, 0.0, 0.0, 0.01]]), z_m=0.001)
    with pytest.raises(ValueError):
        gripper_magbots.moverSetPose2GripperSetPose(mover_poses, c_turns=0.5)


@pytest.mark.parametrize('calibration', ['standalone', 'model'])
def test_gripper_finger_roundtrip(calibrated_model, calibration):
    """Check both calibrations: round trips match at sample points and stay within 0.05 mm between them."""
    gripper = GripperMagBotsAPM4330(num_magbots=1, num_movers=3) if calibration == 'standalone' else calibrated_model[0]
    gripper.finger_angle_to_distance(np.array([0.0]))
    distances = gripper._finger_distance_grid
    angles = gripper.finger_distance_to_angle(distances)
    np.testing.assert_allclose(gripper.finger_angle_to_distance(angles), distances, atol=1e-12, rtol=0)

    # Probe every calibration interval; the two independent splines are only approximate inverses between samples.
    between = (distances[:-1, None] + np.diff(distances)[:, None] * np.array([0.25, 0.5, 0.75])).ravel()
    angles = gripper.finger_distance_to_angle(between)
    np.testing.assert_allclose(gripper.finger_angle_to_distance(angles), between, atol=5e-5, rtol=0)


def test_standalone_finger_conversion_clips_to_calibrated_range():
    gripper = GripperMagBotsAPM4330(num_magbots=1, num_movers=3)
    np.testing.assert_allclose(
        gripper.finger_angle_to_distance(np.array([-1.0, 2.0])), [gripper.finger_distance_min, gripper.finger_distance_max]
    )
    np.testing.assert_allclose(gripper.finger_distance_to_angle(np.array([-0.01, 0.03])), [0.0, 1.07], atol=1e-12)
