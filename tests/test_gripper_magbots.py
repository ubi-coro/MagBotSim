from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import re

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
    initial = np.array([[2.0 * i, 0.0, MOVER_Z] for i in range(gripper.num_magbots)])
    parts = gripper.generate_magbot_xml_strings(initial, {'custom_mover_body_xml_str_list': [None] * (3 * gripper.num_magbots)})
    actuators = gripper.generate_actuator_xml_strings()
    defined = set(re.findall(r'<material name="([^"]+)"', parts['custom_assets_xml_str']))
    required = set(re.findall(r'material="([^"]+)"', parts['custom_worldbody_xml_str'] + ''.join(parts['custom_mover_body_xml_str_list'])))
    materials = ''.join(f'<material name="{name}"/>' for name in sorted(required - defined))
    movers = ''.join(
        f'<body name="mover_{i}"><freejoint name="mover_joint_{i}"/><geom type="box" size="0.075 0.075 0.006" mass="1.214"/>{part}</body>'
        for i, part in enumerate(parts['custom_mover_body_xml_str_list'])
    )
    meshdir = Path(magbotsim.__file__).resolve().parent / 'assets' / 'meshes'
    xml = (
        f'<mujoco><compiler angle="radian" meshdir="{meshdir}"/>{parts["custom_option_xml_str"]}'
        f'<asset>{parts["custom_assets_xml_str"]}{materials}</asset>'
        f'<worldbody>{movers}{parts["custom_worldbody_xml_str"]}</worldbody>'
        f'<contact>{parts["custom_contact_xml_str"]}</contact>{parts["custom_outworldbody_xml_str"]}'
        f'<actuator>{actuators}</actuator></mujoco>'
    )
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    # Align the minimal host movers with the generated rail mounts before calibration.
    for bot, mover_ids in enumerate(gripper.connection_mover_indices):
        for connection, mover in enumerate(mover_ids):
            mover_site = data.site_xpos[model.site(f'm_{mover}_rail_site').id]
            mount_site = data.site_xpos[model.site(f'rail_mount_{connection}_site_{bot}').id]
            address = model.joint(f'mover_joint_{mover}').qposadr[0]
            model.qpos0[address : address + 3] += mount_site - mover_site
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


def test_finger_conversion_requires_calibration():
    """Reject finger conversion and inverse kinematics before calibration exists."""
    gripper = _new_gripper()
    with pytest.raises(RuntimeError, match='calibration'):
        gripper.finger_distance_to_angle(np.array([0.01]))
    with pytest.raises(RuntimeError, match='calibration'):
        gripper.gripperSetPose2MoverSetPose(np.array([[0.5, 0.5, 0.374, 0, 0, 0, 0.01]]), MOVER_Z)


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


def test_gripper_finger_roundtrip(calibrated_model):
    """Check real MuJoCo calibration: round trips match at calibration points and stay within 0.05 mm between them."""
    gripper, _ = calibrated_model
    distances = gripper._finger_distance_grid
    angles = gripper.finger_distance_to_angle(distances)
    np.testing.assert_allclose(gripper.finger_angle_to_distance(angles), distances, atol=1e-12, rtol=0)

    # Probe every calibration interval; the two independent splines are only approximate inverses between samples.
    between = (distances[:-1, None] + np.diff(distances)[:, None] * np.array([0.25, 0.5, 0.75])).ravel()
    angles = gripper.finger_distance_to_angle(between)
    np.testing.assert_allclose(gripper.finger_angle_to_distance(angles), between, atol=5e-5, rtol=0)


def test_gripper_finger_angle_to_distance_without_calibration():
    magbots = GripperMagBotsAPM4330(
        num_magbots=1,
        num_movers=3,
        indices_mover_c0=np.array([0]),
        indices_mover_c1=np.array([1]),
        indices_mover_c2=np.array([2]),
        magbot_params=GripperMagBotsAPM4330Params(),
        cycle_time=0.001,
    )
    with pytest.raises(RuntimeError):
        magbots.finger_angle_to_distance(np.zeros((1,)))
