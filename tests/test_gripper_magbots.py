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
