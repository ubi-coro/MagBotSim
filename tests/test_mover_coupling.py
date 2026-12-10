from copy import deepcopy
from pathlib import Path
import re

import mujoco
import numpy as np
import pytest

import magbotsim
from magbotsim import GripperMagBotsAPM4330, MoverImpedanceController, SixDPlatformMagBotsAPM4330
from magbotsim.magbots.mover_coupling import wrap_angle
from magbotsim.utils.rotations_utils import vec_quat2euler

CYCLE_TIME = 0.001
MOVER_Z = 0.001
MOVER_HALF_HEIGHT = 0.006
NUM_CYCLES = 20
# joint masks of the impedance controllers: all DoFs (free mover), or all DoFs except the c-rotation (mover attached to a MagBot, whose
# c-rotation is controlled by the MagBot)
JOINT_MASK_FREE = np.array([1, 1, 1, 1, 1, 1])
JOINT_MASK_ATTACHED = np.array([1, 1, 1, 1, 1, 0])
# connection -> mover assignments in dynamic mode, incl. one free mover (gripper: mover 1, 6D-Platform: mover 1)
ASSIGNMENTS = {GripperMagBotsAPM4330: {0: 3, 1: 0, 2: 2}, SixDPlatformMagBotsAPM4330: {0: 2, 1: 0}}
NUM_MOVERS = {GripperMagBotsAPM4330: 4, SixDPlatformMagBotsAPM4330: 3}


###################################################
# Static and dynamic mode (MagBot classes)        #
###################################################


def test_static_mode_gripper() -> None:
    magbots = GripperMagBotsAPM4330(
        num_magbots=2,
        num_movers=6,
        indices_mover_c0=np.array([0, 3]),
        indices_mover_c1=np.array([1, 4]),
        indices_mover_c2=np.array([2, 5]),
    )
    assert not magbots.dynamic_mover_coupling
    assert magbots.num_movers == 6
    assert np.array_equal(magbots.connection_mover_indices, [[0, 1, 2], [3, 4, 5]])
    # the movers have the adapter orientation of their connection, i.e. no yaw offsets (same kinematics as the MagBot)
    assert np.allclose(magbots.mover_adapter_yaws, [-np.pi / 2, np.pi / 2, np.pi / 2] * 2)
    for idx_mover in range(6):
        assert magbots.get_mover_yaw_offset(idx_mover=idx_mover, idx_c=idx_mover % 3) == pytest.approx(0.0)
    # welds between all movers and rail mounts, only the welds of the specified movers are active
    xml_strings = magbots.generate_magbot_xml_strings(
        initial_pos_xyz_mover_c0=np.zeros((2, 3)), custom_model_xml_strings={'custom_mover_body_xml_str_list': [None] * 6}
    )
    equality_xml = xml_strings['custom_outworldbody_xml_str']
    assert equality_xml.count('<weld name="mover_weld_') == 6 * 6
    for idx_mover in range(6):
        weld = f'<weld name="{magbots.mover_weld_name(idx_mover=idx_mover, idx_c=idx_mover % 3, idx_magbot=idx_mover // 3)}"'
        assert 'active="true"' in equality_xml.split(weld)[1].split('/>')[0]
    assert equality_xml.count('active="true"') == 6


def test_static_mode_unused_movers() -> None:
    """In static mode, only the specified movers get an adapter; the other movers of the environment are not attached."""
    magbots = GripperMagBotsAPM4330(
        num_magbots=1, num_movers=7, indices_mover_c0=np.array([2]), indices_mover_c1=np.array([3]), indices_mover_c2=np.array([4])
    )
    assert not magbots.dynamic_mover_coupling
    assert magbots.num_movers == 7
    assert np.array_equal(magbots.adapter_mover_indices, [2, 3, 4])
    assert magbots.get_mover_attachments() == [None, None, (0, 0), (0, 1), (0, 2), None, None]


def test_static_mode_platform() -> None:
    magbots = SixDPlatformMagBotsAPM4330(num_magbots=2, num_movers=4, indices_mover_a=np.array([0, 2]), indices_mover_b=np.array([1, 3]))
    assert not magbots.dynamic_mover_coupling
    # connection order [a, b]
    assert np.array_equal(magbots.connection_mover_indices, [[0, 1], [2, 3]])
    assert np.allclose(magbots.mover_adapter_yaws, [-np.pi / 2, np.pi / 2] * 2)
    for idx_magbot in range(2):
        for idx_c in range(2):
            idx_mover = magbots.connection_mover_indices[idx_magbot, idx_c]
            assert magbots.get_mover_yaw_offset(idx_mover=idx_mover, idx_c=idx_c) == pytest.approx(0.0)


@pytest.mark.parametrize('magbot_class', [GripperMagBotsAPM4330, SixDPlatformMagBotsAPM4330])
def test_dynamic_mode(magbot_class: type) -> None:
    magbots = magbot_class(num_magbots=1, num_movers=5)
    assert magbots.dynamic_mover_coupling
    assert (magbots.connection_mover_indices == -1).all()
    assert np.allclose(magbots.mover_adapter_yaws, np.pi / 2)
    # all movers carry the standard adapter, i.e. the yaw offsets only depend on the connection
    assert np.allclose(np.abs(magbots.pair_yaw_offsets), magbot_class.MOVER_YAW_OFFSETS[np.newaxis, :])
    assert np.allclose(magbot_class.mover_yaw_offsets(), magbot_class.MOVER_YAW_OFFSETS)
    assert magbots.get_mover_attachments() == [None] * 5
    assert not magbots.connections_carried.any()


@pytest.fixture(params=[GripperMagBotsAPM4330, SixDPlatformMagBotsAPM4330], ids=['gripper', 'platform'])
def initially_coupled_magbots(request):
    cls = request.param
    names = ['c0', 'c1', 'c2'] if cls is GripperMagBotsAPM4330 else ['a', 'b']
    return cls(
        num_magbots=2,
        num_movers=2 * cls.NUM_CONNECTIONS,
        **{f'indices_mover_{name}': np.array([idx_c, idx_c + cls.NUM_CONNECTIONS]) for idx_c, name in enumerate(names)},
    )


def test_initially_coupled_magbots_accept_default_and_zero_yaw(initially_coupled_magbots) -> None:
    magbots = initially_coupled_magbots
    positions = np.zeros((magbots.num_magbots, 3))
    default_xml = magbots.generate_magbot_xml_strings(
        positions, {'custom_mover_body_xml_str_list': [None] * magbots.num_movers}, initial_yaw=None
    )
    zero_xml = magbots.generate_magbot_xml_strings(
        positions, {'custom_mover_body_xml_str_list': [None] * magbots.num_movers}, initial_yaw=np.zeros(magbots.num_magbots)
    )
    assert zero_xml == default_xml
    assert default_xml['custom_outworldbody_xml_str'].count('active="true"') == magbots.num_movers


@pytest.mark.parametrize('yaw', [np.deg2rad(30.0), np.deg2rad(-30.0), 1e-12, 2 * np.pi])
@pytest.mark.parametrize('idx_magbot', [0, 1])
def test_initially_coupled_magbots_reject_nonzero_yaw_without_mutating_xml(initially_coupled_magbots, yaw, idx_magbot) -> None:
    magbots = initially_coupled_magbots
    initial_yaw = np.zeros(magbots.num_magbots)
    initial_yaw[idx_magbot] = yaw
    parts = {
        'custom_mover_body_xml_str_list': ['<body name="existing_adapter"/>'] + [None] * (magbots.num_movers - 1),
        'custom_worldbody_xml_str': '<body name="existing_body"/>',
    }
    before = deepcopy(parts)
    with pytest.raises(ValueError, match='initial_yaw must be zero for initially coupled MagBots'):
        magbots.generate_magbot_xml_strings(np.zeros((magbots.num_magbots, 3)), parts, initial_yaw=initial_yaw)
    assert parts == before


def test_invalid_mode_arguments() -> None:
    indices = np.array([0])
    with pytest.raises(AssertionError):
        GripperMagBotsAPM4330(num_magbots=1, num_movers=3, indices_mover_c0=indices, indices_mover_c1=indices + 1)
    with pytest.raises(AssertionError):
        SixDPlatformMagBotsAPM4330(num_magbots=1, num_movers=2, indices_mover_a=indices)
    with pytest.raises(AssertionError):  # one mover for two connections
        SixDPlatformMagBotsAPM4330(num_magbots=1, num_movers=2, indices_mover_a=indices, indices_mover_b=indices)


@pytest.mark.parametrize('magbot_class', [GripperMagBotsAPM4330, SixDPlatformMagBotsAPM4330])
@pytest.mark.parametrize('idx_mover', [-2, -1, 3])
def test_static_mode_rejects_out_of_range_mover_indices(magbot_class, idx_mover) -> None:
    """Reject negative mover indices, including the unassigned sentinel, and indices beyond the available movers."""
    if magbot_class is GripperMagBotsAPM4330:
        indices = dict(indices_mover_c0=np.array([idx_mover]), indices_mover_c1=np.array([0]), indices_mover_c2=np.array([1]))
    else:
        indices = dict(indices_mover_a=np.array([idx_mover]), indices_mover_b=np.array([0]))
    with pytest.raises(AssertionError, match='mover indices must be'):
        magbot_class(num_magbots=1, num_movers=3, **indices)


###################################################
# Dynamic mode at runtime                         #
###################################################


def _build_model(parts: dict, num_movers: int, actuators: str) -> mujoco.MjModel:
    """Build a minimal MuJoCo model with one MagBot (at the origin) and free movers (in a row next to the MagBot)."""
    defined = set(re.findall(r'<material name="([^"]+)"', parts['custom_assets_xml_str']))
    required = set(re.findall(r'material="([^"]+)"', parts['custom_worldbody_xml_str'] + ''.join(parts['custom_mover_body_xml_str_list'])))
    materials = ''.join(f'<material name="{name}"/>' for name in sorted(required - defined))
    movers = ''.join(
        f'<body name="mover_{i}" pos="{0.5 + 0.2 * i} 0.5 {MOVER_Z + MOVER_HALF_HEIGHT}"><freejoint name="mover_joint_{i}"/>'
        f'<geom type="box" size="0.075 0.075 {MOVER_HALF_HEIGHT}" mass="1.214"/>{part}</body>'
        for i, part in enumerate(parts['custom_mover_body_xml_str_list'])
    )
    meshdir = Path(magbotsim.__file__).resolve().parent / 'assets' / 'meshes'
    xml = (
        f'<mujoco><compiler angle="radian" meshdir="{meshdir}"/>{parts.get("custom_option_xml_str", "")}'
        f'<asset>{parts["custom_assets_xml_str"]}{materials}</asset>'
        f'<worldbody>{movers}{parts["custom_worldbody_xml_str"]}</worldbody>'
        f'<contact>{parts["custom_contact_xml_str"]}</contact>{parts["custom_outworldbody_xml_str"]}'
        f'<actuator>{actuators}</actuator></mujoco>'
    )
    return mujoco.MjModel.from_xml_string(xml)


def _make_dynamic_model(magbot_class: type):
    """Create a MagBot in dynamic mode (no mover attached) with one more mover than connections and an impedance controller per mover,
    which controls all DoFs of the mover as long as the mover is free.
    """
    num_movers = NUM_MOVERS[magbot_class]
    magbots = magbot_class(num_magbots=1, num_movers=num_movers, cycle_time=CYCLE_TIME)
    parts = magbots.generate_magbot_xml_strings(np.array([[0.0, 0.0, MOVER_Z]]), {'custom_mover_body_xml_str_list': [None] * num_movers})
    magbot_actuators = magbots.generate_actuator_xml_strings()
    # the impedance controllers require a model to generate their actuators
    model = _build_model(parts, num_movers, magbot_actuators)
    controllers = [
        MoverImpedanceController(
            model=model, mover_joint_name=f'mover_joint_{i}', mover_half_height=MOVER_HALF_HEIGHT, joint_mask=JOINT_MASK_FREE.copy()
        )
        for i in range(num_movers)
    ]
    impedance_actuators = ''.join(controller.generate_actuator_xml_string(idx_mover=i) for i, controller in enumerate(controllers))
    model = _build_model(parts, num_movers, magbot_actuators + impedance_actuators)
    for controller in controllers:
        controller.update_cached_mujoco_data(model)
    magbots.update_cached_mujoco_data(model)
    return magbots, controllers, model


@pytest.fixture(scope='module', params=[GripperMagBotsAPM4330, SixDPlatformMagBotsAPM4330], ids=['gripper', 'sixD_platform'])
def dynamic_model(request):
    return _make_dynamic_model(request.param)


@pytest.fixture
def scene(dynamic_model):
    magbots, controllers, model = dynamic_model
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return deepcopy(magbots), deepcopy(controllers), model, data


def _mover_qpos(model: mujoco.MjModel, data: mujoco.MjData, num_movers: int) -> np.ndarray:
    adrs = [model.joint(f'mover_joint_{i}').qposadr[0] for i in range(num_movers)]
    return np.array([data.qpos[adr : adr + 7] for adr in adrs])


def _set_mover_pose(model: mujoco.MjModel, data: mujoco.MjData, idx_mover: int, xy: np.ndarray, yaw: float) -> None:
    adr = model.joint(f'mover_joint_{idx_mover}').qposadr[0]
    data.qpos[adr : adr + 2] = xy
    data.qpos[adr + 3 : adr + 7] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
    mujoco.mj_forward(model, data)


def _dock(magbots, model: mujoco.MjModel, data: mujoco.MjData, idx_mover: int, idx_c: int) -> float:
    """Move a mover to the rail mount of a connection with the docking yaw. Returns the docking yaw."""
    yaw = magbots.get_docking_mover_yaw(data=data, idx_mover=idx_mover, idx_magbot=0, idx_c=idx_c)
    _set_mover_pose(model, data, idx_mover, data.xpos[magbots.rail_mount_body_ids[0, idx_c], :2], yaw)
    return yaw


def _control_magbot(magbots, model: mujoco.MjModel, data: mujoco.MjData, mover_yaws_d: np.ndarray) -> None:
    mover_poses_d = np.zeros((magbots.num_movers, 6))
    mover_poses_d[:, 5] = mover_yaws_d
    args = (model, data, mover_poses_d, _mover_qpos(model, data, magbots.num_movers), np.zeros((magbots.num_movers, 6)))
    if isinstance(magbots, GripperMagBotsAPM4330):
        magbots.control_gripper(*args)
    else:
        magbots.control_platform(*args)


def _magbot_actuator_ids(magbots) -> np.ndarray:
    return magbots.gripper_abf_actuator_ids if isinstance(magbots, GripperMagBotsAPM4330) else magbots.platform_ab_actuator_ids


@pytest.mark.parametrize('idx_c', [0, 1], ids=['A', 'B'])
@pytest.mark.parametrize('yaw_change', [-0.2, 0.2])
def test_dynamic_platform_connections_control_a_then_b(idx_c, yaw_change) -> None:
    """Verify A/B docking orientations and that each connection controls only its corresponding platform tilt."""
    platform, _, model = _make_dynamic_model(SixDPlatformMagBotsAPM4330)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    np.testing.assert_allclose(platform.mover_yaw_offsets(), [np.pi, 0.0], atol=1e-12)
    yaws_d = np.zeros(platform.num_movers)
    assignment = ASSIGNMENTS[SixDPlatformMagBotsAPM4330]
    for connection, mover in assignment.items():
        yaws_d[mover] = _dock(platform, model, data, idx_mover=mover, idx_c=connection)
        expected_yaw = np.pi if connection == 0 else 0.0
        assert wrap_angle(yaws_d[mover] - expected_yaw) == pytest.approx(0.0, abs=1e-5)
        platform.attach_mover(data=data, idx_mover=mover, idx_magbot=0, idx_c=connection)
    _control_magbot(platform, model, data, yaws_d)
    initial_ctrl = data.ctrl[platform.platform_ab_actuator_ids].copy()
    mover = assignment[idx_c]
    xy = _mover_qpos(model, data, platform.num_movers)[mover, :2]
    yaws_d[mover] += yaw_change
    _set_mover_pose(model, data, mover, xy, yaws_d[mover])
    _control_magbot(platform, model, data, yaws_d)
    expected_change = np.zeros((1, 2))
    expected_change[0, idx_c] = [0.119, 0.131][idx_c] * yaw_change
    np.testing.assert_allclose(data.ctrl[platform.platform_ab_actuator_ids] - initial_ctrl, expected_change, atol=1e-12)


def test_dynamic_mode_model(scene) -> None:
    """In dynamic mode, all movers get an adapter, a MagBot c-rotation actuator and a weld to each rail mount, all welds are inactive."""
    magbots, _, model, data = scene
    assert np.array_equal(magbots.adapter_mover_indices, np.arange(magbots.num_movers))
    assert (magbots.mover_actuator_ids >= 0).all()
    assert magbots.eq_ids_mover_weld.shape == (magbots.num_movers, 1, magbots.NUM_CONNECTIONS)
    assert (magbots.eq_ids_mover_weld >= 0).all()
    assert not data.eq_active[magbots.eq_ids_mover_weld].any()
    for idx_mover in range(magbots.num_movers):
        model.body(f'm_{idx_mover}_rail')


def test_any_mover_attaches_to_any_connection(scene) -> None:
    magbots, _, model, data = scene
    assignment = ASSIGNMENTS[type(magbots)]
    for idx_c, idx_mover in assignment.items():
        _dock(magbots, model, data, idx_mover=idx_mover, idx_c=idx_c)
        magbots.attach_mover(data=data, idx_mover=idx_mover, idx_magbot=0, idx_c=idx_c)

    # exactly the welds of the attached movers are active
    expected_active = np.zeros(magbots.eq_ids_mover_weld.shape, dtype=bool)
    for idx_c, idx_mover in assignment.items():
        expected_active[idx_mover, 0, idx_c] = True
    assert np.array_equal(data.eq_active[magbots.eq_ids_mover_weld].astype(bool), expected_active)
    assert magbots.connections_carried.all()
    attachments = [None] * magbots.num_movers
    for idx_c, idx_mover in assignment.items():
        attachments[idx_mover] = (0, idx_c)
    assert magbots.get_mover_attachments() == attachments

    # a carried connection cannot be attached again, and an attached mover cannot carry a second connection
    free_mover = attachments.index(None)
    with pytest.raises(AssertionError):
        magbots.attach_mover(data=data, idx_mover=free_mover, idx_magbot=0, idx_c=0)
    magbots.detach_mover(data=data, idx_magbot=0, idx_c=0)
    with pytest.raises(AssertionError):
        magbots.attach_mover(data=data, idx_mover=assignment[1], idx_magbot=0, idx_c=0)

    # the free mover takes over connection 0
    assert not data.eq_active[magbots.eq_ids_mover_weld[assignment[0], 0, 0]]
    _dock(magbots, model, data, idx_mover=free_mover, idx_c=0)
    magbots.attach_mover(data=data, idx_mover=free_mover, idx_magbot=0, idx_c=0)
    assert data.eq_active[magbots.eq_ids_mover_weld[free_mover, 0, 0]]
    assert magbots.connection_mover_indices[0, 0] == free_mover

    # reset: no mover attached (dynamic mode)
    magbots.reset_mover_coupling(data=data)
    assert not magbots.connections_carried.any()
    assert not data.eq_active[magbots.eq_ids_mover_weld].any()


def test_rotation_control_switching(scene) -> None:
    """The c-rotation of a free mover is controlled by its impedance controller, the c-rotation of an attached mover by the MagBot. The
    control is switched with ``attach_mover()`` / ``detach_mover()`` and ``MoverImpedanceController.set_joint_mask()``.
    """
    magbots, controllers, model, data = scene
    assignment = ASSIGNMENTS[type(magbots)]
    attached = np.zeros(magbots.num_movers, dtype=bool)
    attached[list(assignment.values())] = True
    impedance_c_ids = np.array([controller.actuator_ids[5] for controller in controllers])

    def control_cycle(yaw_error: float) -> None:
        """One control cycle: all movers should rotate by ``yaw_error`` relative to their current yaw."""
        qpos = _mover_qpos(model, data, magbots.num_movers)
        mover_yaws_d = 2 * np.arctan2(qpos[:, 6], qpos[:, 3]) + yaw_error  # the movers are only rotated about the z-axis
        for idx_mover, controller in enumerate(controllers):
            yaw_d = mover_yaws_d[idx_mover]
            controller.update(model, data, pos_d=qpos[idx_mover, :3], quat_d=np.array([np.cos(yaw_d / 2), 0.0, 0.0, np.sin(yaw_d / 2)]))
        _control_magbot(magbots, model, data, mover_yaws_d)

    # all movers are free: the c-rotations are controlled by the impedance controllers, not by the MagBot
    control_cycle(yaw_error=0.3)
    assert (np.abs(data.ctrl[impedance_c_ids]) > 1e-6).all()
    assert np.allclose(data.ctrl[magbots.mover_actuator_ids], 0.0)

    # attach movers: the impedance controllers of the attached movers no longer control the c-rotation (control set to zero)
    for idx_c, idx_mover in assignment.items():
        _dock(magbots, model, data, idx_mover=idx_mover, idx_c=idx_c)
        magbots.attach_mover(data=data, idx_mover=idx_mover, idx_magbot=0, idx_c=idx_c)
        controllers[idx_mover].set_joint_mask(JOINT_MASK_ATTACHED, data=data)
    assert np.allclose(data.ctrl[impedance_c_ids[attached]], 0.0)

    # the attached movers are controlled by the MagBot, the free mover by its impedance controller
    control_cycle(yaw_error=0.3)
    assert np.allclose(data.ctrl[impedance_c_ids[attached]], 0.0)
    assert (np.abs(data.ctrl[impedance_c_ids[~attached]]) > 1e-6).all()
    assert (np.abs(data.ctrl[magbots.mover_actuator_ids[attached]]) > 1e-6).all()
    assert np.allclose(data.ctrl[magbots.mover_actuator_ids[~attached]], 0.0)

    # detach movers: all movers are controlled by the impedance controllers again
    for idx_c in assignment:
        idx_mover = magbots.detach_mover(data=data, idx_magbot=0, idx_c=idx_c)
        controllers[idx_mover].set_joint_mask(JOINT_MASK_FREE, data=data)
    control_cycle(yaw_error=0.3)
    assert (np.abs(data.ctrl[impedance_c_ids]) > 1e-6).all()
    assert np.allclose(data.ctrl[magbots.mover_actuator_ids], 0.0)


@pytest.mark.parametrize('operation', ['detach', 'reset'])
def test_releasing_movers_clears_yaw_torque_immediately(scene, operation) -> None:
    """Clear released movers' yaw torque before another control cycle, preserving unrelated actuator commands."""
    magbots, _, model, data = scene
    yaws_d = np.zeros(magbots.num_movers)
    assignment = ASSIGNMENTS[type(magbots)]
    for idx_c, idx_mover in assignment.items():
        yaws_d[idx_mover] = _dock(magbots, model, data, idx_mover, idx_c)
        magbots.attach_mover(data, idx_mover, 0, idx_c)
    _control_magbot(magbots, model, data, yaws_d)
    yaws_d[list(assignment.values())] += 0.2
    _control_magbot(magbots, model, data, yaws_d)
    data.ctrl[model.actuator('mover_actuator_c_1').id] = 0.4
    expected_ctrl = data.ctrl.copy()
    if operation == 'detach':
        released_ids = magbots.mover_actuator_ids[[assignment[0]]]
        assert magbots.detach_mover(data, 0, 0) == assignment[0]
    else:
        released_ids = magbots.mover_actuator_ids[list(assignment.values())]
        magbots.reset_mover_coupling(data)
    assert (np.abs(expected_ctrl[released_ids]) > 0.1).all()
    expected_ctrl[released_ids] = 0.0
    np.testing.assert_array_equal(data.ctrl, expected_ctrl)
    mujoco.mj_forward(model, data)
    np.testing.assert_array_equal(data.actuator_force[released_ids], 0.0)


@pytest.mark.parametrize('argument', ['idx_mover', 'idx_magbot', 'idx_c'])
@pytest.mark.parametrize('invalid_index', [-2, -1, None], ids=['negative', 'sentinel', 'upper_bound'])
def test_attach_rejects_out_of_range_indices_without_mutating_state(scene, argument, invalid_index) -> None:
    """Reject invalid indices before activating welds, including negative aliases of an already attached mover."""
    magbots, _, _, data = scene
    magbots.attach_mover(data, magbots.num_movers - 2, 0, 0)
    args = dict(idx_mover=0, idx_magbot=0, idx_c=1)
    limits = dict(idx_mover=magbots.num_movers, idx_magbot=magbots.num_magbots, idx_c=magbots.NUM_CONNECTIONS)
    args[argument] = limits[argument] if invalid_index is None else invalid_index
    welds, attachments = data.eq_active.copy(), magbots.connection_mover_indices.copy()
    with pytest.raises(AssertionError, match='index out of range'):
        magbots.attach_mover(data, **args)
    np.testing.assert_array_equal(data.eq_active, welds)
    np.testing.assert_array_equal(magbots.connection_mover_indices, attachments)


@pytest.mark.parametrize('argument', ['idx_magbot', 'idx_c'])
@pytest.mark.parametrize('invalid_index', [-1, None], ids=['negative', 'upper_bound'])
def test_detach_rejects_out_of_range_indices_without_mutating_state(scene, argument, invalid_index) -> None:
    """Reject invalid indices instead of detaching a connection through negative indexing."""
    magbots, _, _, data = scene
    magbots.attach_mover(data, 0, 0, magbots.NUM_CONNECTIONS - 1)
    args = dict(idx_magbot=0, idx_c=magbots.NUM_CONNECTIONS - 1)
    limits = dict(idx_magbot=magbots.num_magbots, idx_c=magbots.NUM_CONNECTIONS)
    args[argument] = limits[argument] if invalid_index is None else invalid_index
    welds, attachments = data.eq_active.copy(), magbots.connection_mover_indices.copy()
    with pytest.raises(AssertionError, match='index out of range'):
        magbots.detach_mover(data, **args)
    np.testing.assert_array_equal(data.eq_active, welds)
    np.testing.assert_array_equal(magbots.connection_mover_indices, attachments)


@pytest.mark.parametrize(
    'reset_method', [None, 'reset_yaw_extractor', 'update_cached_mujoco_data'], ids=['first_control', 'yaw_reset', 'cache_refresh']
)
def test_attachment_yaw_alignment_after_initialization_or_reset(scene, reset_method: str | None) -> None:
    """Keep matching docking targets torque-free on the first control cycle and after either yaw reset path."""
    magbots, _, model, data = scene
    yaw_joint = 'gripper_yaw_0' if isinstance(magbots, GripperMagBotsAPM4330) else 'platform_yaw_0'
    # A positive heading wraps the docking yaw of the connection with a pi offset to a negative angle.
    data.qpos[model.joint(yaw_joint).qposadr[0]] = 0.1
    mujoco.mj_forward(model, data)

    yaws_d = np.zeros(magbots.num_movers)
    for idx_c, idx_mover in ASSIGNMENTS[type(magbots)].items():
        yaws_d[idx_mover] = _dock(magbots, model, data, idx_mover=idx_mover, idx_c=idx_c)
        magbots.attach_mover(data=data, idx_mover=idx_mover, idx_magbot=0, idx_c=idx_c)

    if reset_method is not None:
        _control_magbot(magbots, model, data, yaws_d)
        np.testing.assert_allclose(data.ctrl[magbots.mover_actuator_ids], 0.0, atol=1e-9)
        qpos, welds = data.qpos.copy(), data.eq_active.copy()
        attachments = magbots.connection_mover_indices.copy()
        if reset_method == 'reset_yaw_extractor':
            magbots.reset_yaw_extractor()
        else:
            magbots.update_cached_mujoco_data(model)
        np.testing.assert_array_equal(data.qpos, qpos)
        np.testing.assert_array_equal(data.eq_active, welds)
        np.testing.assert_array_equal(magbots.connection_mover_indices, attachments)

    # The movers are already at their targets; initialization and subsequent cycles must produce zero yaw torque.
    for _ in range(2):
        _control_magbot(magbots, model, data, yaws_d)
        np.testing.assert_allclose(data.ctrl[magbots.mover_actuator_ids], 0.0, atol=1e-9)


def test_attach_after_full_turn(scene) -> None:
    """A mover that rotated by a full turn while it was free is attached without spinning and without moving the MagBot, also if its set
    yaw is shifted by 2*pi: the continuous mover yaw and the set yaw are aligned with the held kinematic connection yaw.
    """
    magbots, _, model, data = scene
    idx_mover = 0
    idx_c = 1 if isinstance(magbots, GripperMagBotsAPM4330) else 0
    yaws_d = np.zeros(magbots.num_movers)

    # no mover attached: the kinematic connection yaws are held
    _control_magbot(magbots, model, data, yaws_d)
    held_yaws = magbots.connection_yaws.copy()
    magbot_ctrl = data.ctrl[_magbot_actuator_ids(magbots)].copy()

    # the free mover rotates by a full turn plus the docking yaw (continuous yaw), then moves to the rail mount
    docking_yaw = magbots.get_docking_mover_yaw(data=data, idx_mover=idx_mover, idx_magbot=0, idx_c=idx_c)
    xy_free = _mover_qpos(model, data, magbots.num_movers)[idx_mover, :2]
    for yaw in np.linspace(0.0, docking_yaw + 2 * np.pi, 30):
        _set_mover_pose(model, data, idx_mover, xy_free, yaw)
        yaws_d[idx_mover] = yaw
        _control_magbot(magbots, model, data, yaws_d)
    assert np.allclose(magbots.connection_yaws, held_yaws)
    _dock(magbots, model, data, idx_mover=idx_mover, idx_c=idx_c)

    # attach: neither the mover nor the MagBot moves
    magbots.attach_mover(data=data, idx_mover=idx_mover, idx_magbot=0, idx_c=idx_c)
    _control_magbot(magbots, model, data, yaws_d)
    assert magbots.mover_yaw_extractor.yaws[idx_mover] == pytest.approx(docking_yaw + 2 * np.pi)
    assert np.allclose(magbots.connection_yaws, held_yaws, atol=1e-9)
    assert data.ctrl[magbots.mover_actuator_ids[idx_mover]] == pytest.approx(0.0, abs=1e-9)
    assert np.allclose(data.ctrl[_magbot_actuator_ids(magbots)], magbot_ctrl, atol=1e-9)


###################################################
# Static mode in the example envs                 #
###################################################


@pytest.fixture
def headless_example_envs(monkeypatch: pytest.MonkeyPatch) -> None:
    """The example envs of the static mode do not expose the render mode, i.e. rendering is disabled for all BasicMagBotEnvs."""
    from magbotsim import BasicMagBotEnv

    init = BasicMagBotEnv.__init__

    def headless_init(self, *args, **kwargs) -> None:
        kwargs['render_mode'] = None
        init(self, *args, **kwargs)

    monkeypatch.setattr(BasicMagBotEnv, '__init__', headless_init)


@pytest.mark.usefixtures('headless_example_envs')
@pytest.mark.parametrize('example', ['gripper', 'gripper_application', 'platform', 'platform_application'])
def test_examples_reload_magbots_at_requested_positions(example) -> None:
    from magbotsim.envs_without_rl_api.magbots.gripper_example_env import GripperMagBotExampleEnv
    from magbotsim.envs_without_rl_api.magbots.gripper_application_example import GripperMagBotApplicationExampleEnv
    from magbotsim.envs_without_rl_api.magbots.sixD_platform_example_env import SixDPlatformMagBotExampleEnv
    from magbotsim.envs_without_rl_api.magbots.sixD_platform_application_example_env import SixDPlatformMagBotApplicationExampleEnv

    cls = {
        'gripper': GripperMagBotExampleEnv,
        'gripper_application': GripperMagBotApplicationExampleEnv,
        'platform': SixDPlatformMagBotExampleEnv,
        'platform_application': SixDPlatformMagBotApplicationExampleEnv,
    }[example]
    env = cls()
    try:
        magbots = env.magbots if hasattr(env, 'magbots') else env.magbot
        initial_rail_positions = env.data.xpos[magbots.rail_mount_body_ids].copy()
        assignments = magbots.initial_connection_mover_indices.copy()
        initial_positions = env.initial_mover_start_xy_pos.copy()
        translated_positions = initial_positions.copy()
        for idx_magbot, movers in enumerate(assignments):
            translated_positions[movers] += [0.02 * (idx_magbot + 1), 0.03 * (idx_magbot + 1)]

        for positions in (translated_positions, initial_positions):
            # Old mover poses must not determine the new MagBot placement, including its height.
            for joint_name in env.mover_joint_names:
                adr = env.model.joint(joint_name).qposadr[0]
                env.data.qpos[adr : adr + 3] += [0.01, -0.015, 0.002]
            mujoco.mj_forward(env.model, env.data)
            env.reload_model(positions)
            magbots = env.magbots if hasattr(env, 'magbots') else env.magbot
            mover_qpos = env.get_mover_qpos(mover_names=env.mover_names, add_noise=False)
            np.testing.assert_allclose(mover_qpos[:, :2], positions, rtol=0.0, atol=1e-9)
            np.testing.assert_allclose(mover_qpos[:, 2], env.initial_mover_zpos, rtol=0.0, atol=1e-9)
            # Preserve the nominal rail geometry, including the examples' rounded mover spacing.
            expected_rail_positions = initial_rail_positions.copy()
            expected_rail_positions[:, :, :2] += (positions - initial_positions)[assignments]
            np.testing.assert_allclose(
                env.data.xpos[magbots.rail_mount_body_ids], expected_rail_positions, rtol=0.0, atol=1e-9
            )
    finally:
        env.close()


@pytest.mark.usefixtures('headless_example_envs')
@pytest.mark.parametrize('example', ['gripper', 'gripper_application', 'platform', 'platform_application'])
def test_examples_preserve_impedance_yaw_actuators_after_reload(example) -> None:
    from magbotsim.envs_without_rl_api.magbots.gripper_example_env import GripperMagBotExampleEnv
    from magbotsim.envs_without_rl_api.magbots.gripper_application_example import GripperMagBotApplicationExampleEnv
    from magbotsim.envs_without_rl_api.magbots.sixD_platform_example_env import SixDPlatformMagBotExampleEnv
    from magbotsim.envs_without_rl_api.magbots.sixD_platform_application_example_env import SixDPlatformMagBotApplicationExampleEnv

    cls = {
        'gripper': GripperMagBotExampleEnv,
        'gripper_application': GripperMagBotApplicationExampleEnv,
        'platform': SixDPlatformMagBotExampleEnv,
        'platform_application': SixDPlatformMagBotApplicationExampleEnv,
    }[example]
    env = cls()
    try:
        for reload in (False, True):
            if reload:
                env.reload_model(env.initial_mover_start_xy_pos.copy())
            magbots = env.magbots if hasattr(env, 'magbots') else env.magbot
            mover_qpos = env.get_mover_qpos(mover_names=env.mover_names, add_noise=False)
            for idx_magbot, movers in enumerate(magbots.initial_connection_mover_indices):
                for idx_c, idx_mover in enumerate(movers):
                    controller = env.impedance_controllers[idx_mover]
                    np.testing.assert_array_equal(controller.joint_mask, [1, 1, 1, 1, 1, 0])
                    yaw_id = env.model.actuator(controller.actuator_names[5]).id
                    assert controller.actuator_ids[5] == yaw_id
                    assert env.data.ctrl[yaw_id] == 0.0

                    magbots.detach_mover(env.data, idx_magbot=idx_magbot, idx_c=idx_c)
                    controller.set_joint_mask(np.ones(6, dtype=bool), data=env.data)
                    env.data.ctrl[:] = 0.125
                    env.data.ctrl[yaw_id] = 0.0
                    previous_ctrl = env.data.ctrl.copy()
                    controller.update(
                        env.model,
                        env.data,
                        mover_qpos[idx_mover, :3] - [0.0, 0.0, controller.mover_half_height],
                        np.array([np.cos(0.1), 0.0, 0.0, np.sin(0.1)]),
                    )
                    assert abs(env.data.ctrl[yaw_id]) > 0.0
                    other_ids = np.setdiff1d(np.arange(env.model.nu), controller.actuator_ids)
                    np.testing.assert_array_equal(env.data.ctrl[other_ids], previous_ctrl[other_ids])
                    controller.set_joint_mask(np.array([1, 1, 1, 1, 1, 0]), data=env.data)
                    assert env.data.ctrl[yaw_id] == 0.0
                    env.data.ctrl[:] = 0.0
    finally:
        env.close()


@pytest.mark.usefixtures('headless_example_envs')
def test_static_mode_gripper_example_env_follows_setpose() -> None:
    from magbotsim.envs_without_rl_api.magbots.gripper_example_env import GripperMagBotExampleEnv

    env = GripperMagBotExampleEnv()
    p = env.magbot_params
    gripper_setposes = np.array(
        [
            [0.48, 0.36, p.z_p_min + p.n + 0.03, np.deg2rad(-10.0), np.deg2rad(15.0), np.deg2rad(5.0), 0.01],
            [1.44, 0.36, p.z_p_min + p.n + 0.03, np.deg2rad(-5.0), np.deg2rad(-10.0), np.deg2rad(-5.0), 0.005],
        ]
    )
    for _ in range(0, 100):
        env.step(gripper_setposes=gripper_setposes, single_track=np.array([False, True]), num_cycles=NUM_CYCLES)
    # the gripper rotations and finger angles (derived from the mover rotations) reach the set pose
    abf_d = np.stack([gripper_setposes[:, 3], gripper_setposes[:, 4], env.magbots.finger_distance_to_angle(gripper_setposes[:, 6])], axis=1)
    assert np.allclose(env.data.ctrl[env.magbots.gripper_abf_actuator_ids], abf_d, atol=np.deg2rad(1.0))
    gripper_pose = env.magbots.get_gripper_pose(env.model, env.data, indices_magbots=np.arange(2))
    assert np.linalg.norm(gripper_pose[:, :2] - gripper_setposes[:, :2], axis=1).max() < 0.01
    env.close()


@pytest.mark.usefixtures('headless_example_envs')
def test_static_mode_platform_example_env_follows_setpose() -> None:
    from magbotsim.envs_without_rl_api.magbots.sixD_platform_example_env import SixDPlatformMagBotExampleEnv

    env = SixDPlatformMagBotExampleEnv()
    platform_setposes = np.array(
        [[0.56, 0.40, 0.24, np.deg2rad(5.0), np.deg2rad(-4.0), np.deg2rad(10.0)], [1.30, 0.38, 0.24, np.deg2rad(-3.0), 0.0, 0.0]]
    )
    for _ in range(0, 100):
        env.step(platform_setposes=platform_setposes.copy(), num_cycles=NUM_CYCLES)
    platform_pose = env.magbots.get_platform_pose(env.model, env.data, indices_magbots=np.arange(2))
    assert np.linalg.norm(platform_pose[:, :3] - platform_setposes[:, :3], axis=1).max() < 0.01
    assert np.abs(wrap_angle(vec_quat2euler(platform_pose[:, 3:]) - platform_setposes[:, 3:])).max() < np.deg2rad(1.0)
    env.close()
