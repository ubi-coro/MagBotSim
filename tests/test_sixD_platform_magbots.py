from pathlib import Path
import re

import mujoco
import numpy as np
import pytest

import magbotsim
from magbotsim import SixDPlatformMagBotsAPM4330


CYCLE_TIME = 0.001
MOVER_Z = 0.001
NUM_SAMPLES = 50


def _make_model(indices_a=(0,), indices_b=(1,)):
    indices_a = np.asarray(indices_a)
    indices_b = np.asarray(indices_b)
    count = len(indices_a)
    platform = SixDPlatformMagBotsAPM4330(
        num_magbots=count, num_movers=2 * count, indices_mover_a=indices_a, indices_mover_b=indices_b, cycle_time=CYCLE_TIME
    )
    positions = np.zeros((2 * count, 3))
    positions[:, 2] = MOVER_Z
    for pair, (a, b) in enumerate(zip(indices_a, indices_b, strict=True)):
        positions[a, :2] = [pair, 0]
        positions[b, :2] = [pair + 0.402616, 0]
    parts = platform.generate_magbot_xml_strings(positions[indices_b], {'custom_mover_body_xml_str_list': [None] * (2 * count)})
    actuators = platform.generate_actuator_xml_strings()
    materials = ''.join(
        f'<material name="{name}"/>'
        for name in sorted(set(re.findall(r'material="([^"]+)"', parts['custom_worldbody_xml_str'])) | {'green'})
    )
    movers = ''.join(
        f'<body name="mover_{i}" pos="{x} {y} {z + 0.006}">'
        f'<freejoint name="mover_joint_{i}"/><geom type="box" size="0.075 0.075 0.006" mass="1.214"/>'
        f'{parts["custom_mover_body_xml_str_list"][i]}</body>'
        for i, (x, y, z) in enumerate(positions)
    )
    mesh_directory = Path(magbotsim.__file__).resolve().parent / 'assets' / 'meshes'
    xml = (
        f'<mujoco><compiler angle="radian" meshdir="{mesh_directory}"/>'
        f'<option timestep="{CYCLE_TIME}" gravity="0 0 0"/>'
        f'<asset>{parts["custom_assets_xml_str"]}{materials}</asset>'
        f'<worldbody>{movers}{parts["custom_worldbody_xml_str"]}</worldbody>'
        f'<contact>{parts["custom_contact_xml_str"]}</contact>{parts["custom_outworldbody_xml_str"]}'
        f'<actuator>{actuators}</actuator></mujoco>'
    )
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    platform.update_cached_mujoco_data(model)
    return platform, model, data


@pytest.fixture
def platform_model():
    return _make_model()


@pytest.mark.parametrize(('indices_a', 'indices_b'), [((0, 2), (1, 3)), ((3, 2), (1, 0))])
def test_connection_order_matches_physical_movers_and_welds(indices_a, indices_b):
    """Verify that connection 0 is physically attached to mover A and connection 1 to mover B, including their site frames."""
    platform, model, data = _make_model(indices_a, indices_b)
    expected = np.column_stack((indices_a, indices_b))
    np.testing.assert_array_equal(platform.connection_mover_indices, expected)
    for idx_magbot, movers in enumerate(expected):
        for idx_c, idx_mover in enumerate(movers):
            mount = model.site(f'rail_mount_{idx_c}_site_{idx_magbot}').id
            weld = platform.eq_ids_mover_weld[idx_mover, idx_magbot, idx_c]
            assert data.eq_active[weld]
            assert model.eq_obj2id[weld] == mount
            adapter = model.eq_obj1id[weld]
            np.testing.assert_allclose(data.site_xpos[mount], data.site_xpos[adapter], atol=1e-7)
            np.testing.assert_allclose(data.site_xmat[mount], data.site_xmat[adapter], atol=1e-5)


def _observations(platform, heading, mover_yaw):
    heading = np.atleast_1d(heading)
    qpos = np.zeros((2 * platform.num_magbots, 7))
    qpos[:, 2] = MOVER_Z
    qpos[:, 3] = np.cos(mover_yaw / 2)
    qpos[:, 6] = np.sin(mover_yaw / 2)
    # connection order [a, b]
    indices_a, indices_b = platform.connection_mover_indices.T
    for i, (a, b) in enumerate(zip(indices_a, indices_b, strict=True)):
        offset = 0.2 * np.array([np.cos(heading[i]), np.sin(heading[i])])
        qpos[a, :2] = np.array([i, 0]) - offset
        qpos[b, :2] = np.array([i, 0]) + offset
    return qpos


def _targets(mover_yaw):
    poses = np.zeros((len(mover_yaw), 6))
    poses[:, 5] = mover_yaw
    return poses


def _yaw_controls(model, data, count):
    return np.array([data.ctrl[model.actuator(f'magbot_mover_actuator_c_{i}').id] for i in range(count)])


def test_inverse_kinematics_retains_full_turns(platform_model):
    """Verify the expected mover poses for nonzero platform tilts and C = 810 degrees.

    Check that XY positions follow the platform heading and mover yaw targets retain full turns and gear offsets.
    """
    platform, _, _ = platform_model
    pose = np.array([[0.5, 0.5, 0.24, *np.deg2rad([8, -6, 810])]])
    actual = platform.platformSetPose2MoverSetPose(pose, MOVER_Z)
    half_distance = 0.20041005438258408
    expected = [
        [
            [0.5, 0.5 - half_distance, MOVER_Z, 0, 0, np.deg2rad(810 - 8 / 0.119)],
            [0.5, 0.5 + half_distance, MOVER_Z, 0, 0, np.deg2rad(810 + 6 / 0.131)],
        ]
    ]
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)


def test_batched_kinematics_supports_different_mover_heights(platform_model):
    """Verify batched inverse kinematics with a different mover height for each platform pose.

    Check the platform centres, independently specified mover distances, and shared height of each mover pair.
    """
    platform, _, _ = platform_model
    distance = np.array([0.3, 0.44])
    mover_z = np.array([0.001, 0.003])
    height = mover_z + 0.1278 + np.sqrt(0.156**2 - (distance / 2 - 0.091) ** 2)
    pose = np.array([[0.5, 0.4, height[0], 0, 0, 0], [1.5, 0.6, height[1], 0, 0, np.pi / 2]])
    movers = platform.platformSetPose2MoverSetPose(pose, mover_z)
    np.testing.assert_allclose(np.mean(movers[:, :, :2], axis=1), pose[:, :2], atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(movers[:, 1, :2] - movers[:, 0, :2], axis=1), distance, atol=1e-12)
    np.testing.assert_allclose(movers[:, :, 2], np.repeat(mover_z[:, None], 2, axis=1), atol=1e-12)


@pytest.mark.parametrize('height', [0.0, 0.12, 0.30, np.nan, np.inf, -np.inf])
def test_invalid_linkage_height_raises_instead_of_returning_nan(platform_model, height):
    """Verify that invalid or nonfinite linkage heights raise ValueError.

    Cover the negative-height branch and invalid square-root inputs instead of accepting NaN mover distances.
    """
    platform, _, _ = platform_model
    with pytest.raises(ValueError):
        platform.platformZPos2MoverDist(np.array([height]), np.array([MOVER_Z]))


@pytest.mark.parametrize(('height', 'distance'), [(0.19, 0.455), (0.282, 0.258)])
@pytest.mark.parametrize('column', [False, True])
def test_geometric_heights_outside_workspace_are_clipped_with_warning(platform_model, height, distance, column):
    """Verify distance clipping for geometrically valid heights outside the configured mover travel.

    Check both distance limits, the warning, and preservation of one-dimensional or column-array shapes.
    """
    platform, _, _ = platform_model
    shape = (1, 1) if column else (1,)
    with pytest.warns(UserWarning):
        actual = platform.platformZPos2MoverDist(np.full(shape, height), np.full(shape, MOVER_Z))
    assert actual.shape == shape
    np.testing.assert_allclose(actual, distance, atol=1e-12)


@pytest.mark.parametrize(('indices_a', 'indices_b'), [((0, 2), (1, 3)), ((0, 1), (2, 3)), ((3, 2), (1, 0))])
def test_pid_controls_reach_the_correct_physical_movers(indices_a, indices_b):
    """Verify that PID yaw torques are assigned to physical mover indices for different pairings.

    Use distinct yaw errors and velocities to check proportional, integral, and damping contributions together.
    """
    platform, model, data = _make_model(indices_a, indices_b)
    platform.Kp, platform.Ki, platform.Kd = 2.0, 0.5, 0.25
    observed = _observations(platform, [0, 0], np.zeros(4))
    velocity = np.zeros((4, 6))
    velocity[:, 5] = [0.05, -0.1, 0.2, -0.25]
    platform.control_platform(model, data, _targets(np.array([0.1, 0.2, 0.3, 0.4])), observed, velocity)
    np.testing.assert_allclose(_yaw_controls(model, data, 4), [0.18755, 0.4251, 0.55015, 0.8627], atol=1e-12)


def test_two_platforms_keep_independent_turn_counts_through_reversal():
    """Verify independent continuous yaw tracking for two platforms moving in opposite directions and reversing.

    Check full-turn counts, constant A/B actuator targets, and zero yaw-control error at prescribed target poses.
    """
    platform, model, data = _make_model((0, 1), (2, 3))
    a = np.deg2rad([8, -6])
    b = np.deg2rad([-3, 10])
    forward = np.linspace(0, 6 * np.pi, 121)
    route = np.concatenate((forward, forward[-2::-1], -forward[1:]))
    for angle in route:
        heading = np.array([angle, -2 * angle / 3])
        mover_yaw = np.empty(4)
        mover_yaw[platform.connection_mover_indices[:, 0]] = heading - a / 0.119
        mover_yaw[platform.connection_mover_indices[:, 1]] = heading - b / 0.131
        observed = _observations(platform, heading, mover_yaw)
        platform.control_platform(model, data, _targets(mover_yaw), observed, np.zeros((4, 6)))
        np.testing.assert_allclose(data.ctrl[platform.platform_ab_actuator_ids], -np.column_stack((a, b)), atol=1e-11)
        np.testing.assert_allclose(_yaw_controls(model, data, 4), 0, atol=1e-11)
    np.testing.assert_allclose(platform.platform_c_unwrapper.yaws, np.deg2rad([-1080, 720]), atol=1e-11)
    np.testing.assert_allclose(platform.mover_yaw_extractor.yaws, mover_yaw, atol=1e-11)


def test_integral_state_is_bounded_and_unwinds_immediately(platform_model):
    """Verify that persistent opposite yaw errors saturate the stored integral terms at their bounds.

    Reverse the errors and check that both the stored terms and actuator torques unwind immediately.
    """
    platform, model, data = platform_model
    platform.Kp, platform.Ki, platform.Kd = 0.0, 2.0, 0.0
    observed = _observations(platform, [0], np.zeros(2))
    target = np.array([1.0, -1.0])
    for _ in range(1000):
        platform.control_platform(model, data, _targets(target), observed, np.zeros((2, 6)))
    np.testing.assert_allclose(platform.integral_term, [1, -1], atol=1e-12)
    for _ in range(100):
        platform.control_platform(model, data, _targets(-target), observed, np.zeros((2, 6)))
    np.testing.assert_allclose(platform.integral_term, [0.8, -0.8], atol=1e-12)
    np.testing.assert_allclose(_yaw_controls(model, data, 2), [0.8, -0.8], atol=1e-12)


@pytest.mark.parametrize('refresh_cache', [False, True])
def test_reset_discards_old_turn_counts_and_integral_state(platform_model, refresh_cache):
    """Verify that an explicit reset or cache refresh clears accumulated turns and integral torque.

    Check that the next zero-heading observation produces no residual actuator commands.
    """
    platform, model, data = platform_model
    for angle in np.linspace(0, 4 * np.pi, 73):
        yaw = np.repeat(angle, 2)
        observed = _observations(platform, [angle], yaw)
        platform.control_platform(model, data, _targets(yaw), observed, np.zeros((2, 6)))
    platform.control_platform(model, data, _targets(yaw + 0.5), observed, np.zeros((2, 6)))
    assert np.all(platform.integral_term > 0)
    if refresh_cache:
        platform.update_cached_mujoco_data(model)
    else:
        platform.reset_yaw_extractor()
    np.testing.assert_array_equal(platform.integral_term, [0, 0])
    observed = _observations(platform, [0], np.zeros(2))
    platform.control_platform(model, data, _targets(np.zeros(2)), observed, np.zeros((2, 6)))
    np.testing.assert_allclose(data.ctrl, 0, atol=1e-12)
    np.testing.assert_allclose(platform.platform_c_unwrapper.yaws, 0, atol=1e-12)


@pytest.mark.parametrize('axis', [0, 1])
@pytest.mark.parametrize('angle_deg', [-14, 14])
def test_tilt_targets_match_the_actual_platform_site_frame(platform_model, axis, angle_deg):
    """Verify that positive and negative A/B commands produce the intended platform surface orientation.

    Apply each actuator target through its gear transmission and compare the MuJoCo site normal with the expected tilt.
    """
    platform, model, data = platform_model
    angle = np.deg2rad(angle_deg)
    yaw = np.zeros(2)
    yaw[axis] = -angle / [0.119, 0.131][axis]
    platform.control_platform(model, data, _targets(yaw), _observations(platform, [0], yaw), np.zeros((2, 6)))
    actuator_id = platform.platform_ab_actuator_ids[0, axis]
    gear = model.actuator_gear[actuator_id, :3]
    rotation = gear * data.ctrl[actuator_id] / np.dot(gear, gear)
    magnitude = np.linalg.norm(rotation)
    quat = np.concatenate(([np.cos(magnitude / 2)], rotation / magnitude * np.sin(magnitude / 2)))
    data.qpos[platform.platform_qpos_indices[0]] = quat
    mujoco.mj_forward(model, data)
    np.testing.assert_allclose(data.actuator_length[actuator_id], data.ctrl[actuator_id], atol=1e-12)
    pose = platform.get_platform_pose(model, data, np.array([0]))
    matrix = np.zeros(9)
    mujoco.mju_quat2Mat(matrix, pose[0, 3:])
    expected_normal = [0, -np.sin(angle), np.cos(angle)] if axis == 0 else [np.sin(angle), 0, np.cos(angle)]
    # The source XML rounds right angles to four decimal places.
    np.testing.assert_allclose(matrix.reshape(3, 3)[:, 2], expected_normal, atol=2e-5)


def test_pose_getter_preserves_requested_platform_order():
    """Verify that the pose getter returns selected platforms in the requested order.

    Use identical mechanisms separated by one metre to check positions and equivalent quaternion orientations.
    """
    platform, model, data = _make_model((0, 2), (1, 3))
    poses = platform.get_platform_pose(model, data, np.array([1, 0]))
    assert poses.shape == (2, 7)
    # The second platform's identical mechanism is translated by one metre.
    np.testing.assert_allclose(poses[0, :3] - poses[1, :3], [1, 0, 0], atol=1e-12)
    np.testing.assert_allclose(abs(np.dot(poses[0, 3:], poses[1, 3:])), 1, atol=1e-12)


def _set_known_local_ball_motion(platform, model, data, acceleration=False):
    data.qpos[model.joint('platform_yaw_0').qposadr[0]] = np.pi / 2
    address = model.joint('ball_socket_joint_0').dofadr[0]
    if not acceleration:
        data.qvel[address] = 1.0
    mujoco.mj_forward(model, data)
    if acceleration:
        data.qacc[:] = 0
        data.qacc[address] = 1.0
        mujoco.mj_rnePostConstraint(model, data)
    site_position = data.site_xpos[platform.platform_pose_site_ids[0]]
    ball_position = data.xpos[model.body('ball_socket_0').id]
    angular = np.array([0, -1, 0])
    return np.concatenate((np.cross(angular, site_position - ball_position), angular))


def test_velocity_is_world_aligned_and_linear_components_come_first(platform_model):
    """Verify the velocity getter against a prescribed local ball-joint rotation.

    Check world-frame angular velocity and the surface point velocity, with linear components returned first.
    """
    platform, model, data = platform_model
    expected = _set_known_local_ball_motion(platform, model, data)
    np.testing.assert_allclose(platform.get_platform_vel(model, data, 0), expected, atol=2e-5)


def test_acceleration_is_world_aligned_after_post_constraint_update(platform_model):
    """Verify the acceleration getter after updating MuJoCo post-constraint acceleration data.

    Check the prescribed angular acceleration and corresponding surface point acceleration in world axes and output order.
    """
    platform, model, data = platform_model
    expected = _set_known_local_ball_motion(platform, model, data, acceleration=True)
    np.testing.assert_allclose(platform.get_platform_acc(model, data, 0), expected, atol=2e-5)


@pytest.mark.parametrize('column', [False, True])
def test_platform_z_mover_dist_roundtrip(platform_magbots, column):
    """Preserve vector/column shapes and per-sample heights through the distance-height round trip."""
    mover_z = np.linspace(0.001, 0.003, NUM_SAMPLES)
    mover_dist = np.linspace(platform_magbots.min_dist_movers_m, platform_magbots.max_dist_movers_m, NUM_SAMPLES)
    if column:
        mover_z, mover_dist = mover_z[:, None], mover_dist[:, None]
    platform_z = platform_magbots.moverDist2PlatformZPos(mover_dist=mover_dist, mover_z=mover_z)
    assert platform_z.shape == mover_dist.shape
    assert np.allclose(platform_magbots.platformZPos2MoverDist(platform_z_d=platform_z, mover_z_d=mover_z), mover_dist)


@pytest.mark.parametrize('distance_shape, height_shape', [((2,), (2, 1)), ((2, 1), (2,)), ((2,), (1,))])
def test_platform_height_rejects_mismatched_shapes(platform_magbots, distance_shape, height_shape):
    """Reject mixed vector/column shapes and unequal sample counts instead of broadcasting across samples."""
    with pytest.raises(ValueError, match='same shape'):
        platform_magbots.moverDist2PlatformZPos(np.full(distance_shape, 0.3), np.full(height_shape, 0.001))


@pytest.fixture
def platform_magbots():
    return SixDPlatformMagBotsAPM4330(
        num_magbots=1, num_movers=2, indices_mover_a=np.array([0]), indices_mover_b=np.array([1]), cycle_time=0.001
    )


def _sample_platform_poses(magbots: SixDPlatformMagBotsAPM4330, z_m: float, rng: np.random.Generator) -> np.ndarray:
    """Sample valid platform poses, i.e. poses that are not clipped by the inverse kinematics. Shape: (NUM_SAMPLES,6)."""
    poses = np.zeros((NUM_SAMPLES, 6))
    poses[:, 0] = rng.uniform(0.3, 1.0, NUM_SAMPLES)  # x
    poses[:, 1] = rng.uniform(0.3, 1.0, NUM_SAMPLES)  # y
    poses[:, 2] = z_m + rng.uniform(0.21, 0.27, NUM_SAMPLES)  # z (reachable range: approx. z_m + [0.204, 0.278])
    poses[:, 3] = rng.uniform(-magbots.max_platform_rot_ab, magbots.max_platform_rot_ab, NUM_SAMPLES)  # a
    poses[:, 4] = rng.uniform(-magbots.max_platform_rot_ab, magbots.max_platform_rot_ab, NUM_SAMPLES)  # b
    poses[:, 5] = rng.uniform(-np.pi + 0.01, np.pi - 0.01, NUM_SAMPLES)  # c
    return poses


def test_standalone_platform_kinematics(monkeypatch):
    """Use FK/IK without an environment, simulation steps or mover assignments."""

    def unexpected_simulation(*args, **kwargs):
        pytest.fail('Standalone kinematics must not initialize or step a simulation.')

    monkeypatch.setattr(magbotsim.BasicMagBotEnv, '__init__', unexpected_simulation)
    monkeypatch.setattr(mujoco, 'mj_step', unexpected_simulation)
    platform = SixDPlatformMagBotsAPM4330(num_magbots=1, num_movers=2)
    poses = _sample_platform_poses(platform, MOVER_Z, np.random.default_rng(42))
    movers = platform.platformSetPose2MoverSetPose(poses.copy(), mover_z_d=MOVER_Z)
    actual = platform.moverSetPose2PlatformSetPose(movers)
    assert movers.shape == (NUM_SAMPLES, 2, 6)
    np.testing.assert_allclose(actual, poses, atol=1e-12, rtol=0)


def test_platform_roundtrip_ik_fk(platform_magbots):
    """Verify that platform pose -> mover poses (IK) -> platform pose (FK) returns the original platform pose."""
    rng = np.random.default_rng(2)
    z_m = 0.001
    platform_poses_d = _sample_platform_poses(platform_magbots, z_m, rng)

    # copy, since platformSetPose2MoverSetPose modifies its input
    mover_poses = platform_magbots.platformSetPose2MoverSetPose(platform_poses_d.copy(), mover_z_d=z_m)
    platform_poses = platform_magbots.moverSetPose2PlatformSetPose(mover_poses)

    assert mover_poses.shape == (NUM_SAMPLES, 2, 6)
    assert platform_poses.shape == (NUM_SAMPLES, 6)
    assert np.allclose(platform_poses, platform_poses_d, atol=1e-9)


def test_platform_roundtrip_multiple_c_turns_with_tilt(platform_magbots):
    """Preserve position and varying nonzero A/B tilts across three positive/negative C turns; compare C modulo full turns."""
    c = np.linspace(-6 * np.pi, 6 * np.pi, 73)
    desired = np.tile([0.5, 0.5, 0.25, 0.0, 0.0, 0.0], (c.size, 1))
    desired[:, 3] = np.deg2rad(10 + 4 * np.sin(c / 3))
    desired[:, 4] = np.deg2rad(-10 + 4 * np.cos(c / 2))
    desired[:, 5] = c

    movers = platform_magbots.platformSetPose2MoverSetPose(desired.copy(), mover_z_d=0.001)
    actual = platform_magbots.moverSetPose2PlatformSetPose(movers)

    np.testing.assert_allclose(actual[:, :5], desired[:, :5], atol=1e-12, rtol=0)
    # FK returns the principal C angle, while the IK inputs retain all full turns.
    c_error = np.angle(np.exp(1j * (actual[:, 5] - desired[:, 5])))
    np.testing.assert_allclose(c_error, 0.0, atol=1e-12, rtol=0)


def test_platform_roundtrip_fk_ik(platform_magbots):
    """Verify that mover poses -> platform pose (FK) -> mover poses (IK) returns the original mover poses."""
    rng = np.random.default_rng(3)
    z_m = 0.002
    platform_poses_d = _sample_platform_poses(platform_magbots, z_m, rng)
    mover_poses_d = platform_magbots.platformSetPose2MoverSetPose(platform_poses_d.copy(), mover_z_d=z_m)

    platform_poses = platform_magbots.moverSetPose2PlatformSetPose(mover_poses_d)
    mover_poses = platform_magbots.platformSetPose2MoverSetPose(platform_poses, mover_z_d=z_m)

    assert np.allclose(mover_poses, mover_poses_d, atol=1e-9)


@pytest.mark.parametrize('height_delta', [0.0, -5e-10, 5e-10])
def test_platform_fk_uses_first_mover_height(platform_magbots, height_delta):
    """Use each pair's first mover height, allowing roundoff and different shared heights between independent samples."""
    desired = np.array([[0.5, 0.5, 0.25, 0.1, -0.1, 0.2], [1.5, 0.7, 0.26, -0.1, 0.1, -0.3]])
    movers = platform_magbots.platformSetPose2MoverSetPose(desired.copy(), mover_z_d=np.array([0.001, 0.003]))
    movers[:, 1, 2] += height_delta

    actual = platform_magbots.moverSetPose2PlatformSetPose(movers)

    # Tight tolerance distinguishes the first mover's height from averaging the perturbed heights.
    np.testing.assert_allclose(actual, desired, atol=1e-14, rtol=0)


@pytest.mark.parametrize('height_delta', [-2e-9, 2e-9, np.nan, np.inf])
def test_platform_fk_rejects_different_mover_heights(platform_magbots, height_delta):
    """Reject height mismatches beyond the absolute tolerance and nonfinite heights, including in later samples."""
    desired = np.array([[0.5, 0.5, 0.25, 0.0, 0.0, 0.0], [1.5, 0.5, 0.25, 0.0, 0.0, 0.0]])
    movers = platform_magbots.platformSetPose2MoverSetPose(desired, mover_z_d=np.array([0.001, 0.003]))
    movers[1, 1, 2] += height_delta

    with pytest.raises(ValueError, match='flight altitudes'):
        platform_magbots.moverSetPose2PlatformSetPose(movers)


def test_platform_fk_clips_ab_rotation(platform_magbots):
    """Verify that the FK clips the platform's a- and b-rotations to the maximum platform rotation."""
    mover_poses = platform_magbots.platformSetPose2MoverSetPose(np.array([[0.5, 0.5, 0.25, 0.0, 0.0, 0.0]]), mover_z_d=0.001)
    mover_poses[:, 0, 5] = -2.5  # exceeds the maximum a-rotation
    mover_poses[:, 1, 5] = 2.5  # exceeds the maximum b-rotation

    platform_pose = platform_magbots.moverSetPose2PlatformSetPose(mover_poses)

    assert np.isclose(platform_pose[0, 3], platform_magbots.max_platform_rot_ab)
    assert np.isclose(platform_pose[0, 4], -platform_magbots.max_platform_rot_ab)
