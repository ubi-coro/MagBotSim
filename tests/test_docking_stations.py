from copy import deepcopy
from contextlib import contextmanager
from pathlib import Path
import re

import mujoco
import numpy as np
import pytest

import magbotsim
from magbotsim import (
    GripperMagBotsAPM4330,
    GripperMagBotsAPM4330Params,
    GripperMagBotAPM4330DockingStation,
    MoverImpedanceController,
    SixDPlatformMagBotAPM4330DockingStation,
    SixDPlatformMagBotsAPM4330,
    DockingCollisionProxiesAPM4330,
    DockingHandover,
)
from magbotsim.magbots.mover_coupling import NO_INDEX, wrap_angle

CYCLE_TIME = 0.001
MOVER_Z = 0.001  # [m] distance between the tile surface and the bottom of a mover
MOVER_HALF_HEIGHT = 0.006  # [m]
# z-pos of the rail mount origin of a parked MagBot (= z-pos of the mover adapter: mover z-pos + mover half height + 0.006 m)
RAIL_MOUNT_Z = MOVER_Z + MOVER_HALF_HEIGHT + 0.006  # [m]
STATION_POS = np.array([0.6, 1.2, 0.01])  # [m] station anchor
STATION_YAW = np.deg2rad(-60.0)  # [rad] neither the MagBot nor the station axes are aligned with the world axes
STEP = 0.0005  # [m] movement of a mover set position per call of update() (smaller than switch_tol)
NUM_MOVERS = {GripperMagBotsAPM4330: 4, SixDPlatformMagBotsAPM4330: 3}  # one more mover than connections
STATION_CLASSES = {
    GripperMagBotsAPM4330: GripperMagBotAPM4330DockingStation,
    SixDPlatformMagBotsAPM4330: SixDPlatformMagBotAPM4330DockingStation,
}
YAWS = np.deg2rad([-180.0, -135.0, -90.0, -60.0, 0.0, 45.0, 90.0, 180.0])


###################################################
# Docking station geometry                        #
###################################################


@pytest.mark.parametrize('station_class', [GripperMagBotAPM4330DockingStation, SixDPlatformMagBotAPM4330DockingStation])
@pytest.mark.parametrize('yaw', YAWS)
def test_station_mover_poses(station_class: type, yaw: float) -> None:
    """The mover poses in the station follow the station pose, and the kinematic connection yaws (mover yaws - yaw offsets) are equal."""
    station = station_class(pos=STATION_POS, yaw=yaw)
    poses = station.get_mover_poses(z_m=MOVER_Z)

    assert poses.shape == (station.num_connections, 6)
    assert station.num_connections == len(station.MOVER_ENTRY_SIGNS) == len(station.MOVER_YAW_OFFSETS)
    c, s = np.cos(yaw), np.sin(yaw)
    expected_xy = STATION_POS[:2] + station.MOVER_REL_XY_POS @ np.array([[c, -s], [s, c]]).T
    assert np.allclose(poses[:, :2], expected_xy, rtol=0.0, atol=1e-12)
    assert np.allclose(poses[:, 2], MOVER_Z) and np.allclose(poses[:, 3:5], 0.0)
    kinematic_yaws = poses[:, 5] - station.MOVER_YAW_OFFSETS
    assert np.allclose(kinematic_yaws, wrap_angle(yaw + station.MOVER_REL_YAW), rtol=0.0, atol=1e-12)


@pytest.mark.parametrize('station_class', [GripperMagBotAPM4330DockingStation, SixDPlatformMagBotAPM4330DockingStation])
@pytest.mark.parametrize('yaw', YAWS)
def test_is_along_entry_axis(station_class: type, yaw: float) -> None:
    """The movers enter along the y-axis of the station body frame, the MagBot is taken out along its x-axis."""
    station = station_class(pos=STATION_POS, yaw=yaw)
    entry_axis = station.rotation_matrix_xy() @ np.array([0.0, 1.0])
    take_out_axis = station.rotation_matrix_xy() @ np.array([1.0, 0.0])
    for sign in [1.0, -1.0]:
        assert station.is_along_entry_axis(sign * STEP * entry_axis)
        assert station.is_along_entry_axis(sign * STEP * (entry_axis + 0.9 * take_out_axis))
        assert not station.is_along_entry_axis(sign * STEP * take_out_axis)
        assert not station.is_along_entry_axis(sign * STEP * (take_out_axis + 0.9 * entry_axis))


def test_default_geometry() -> None:
    """The stations fit the default configuration of the MagBots, in which the MagBot XML is generated."""
    xy = GripperMagBotAPM4330DockingStation.MOVER_REL_XY_POS
    assert np.linalg.norm(xy[1] - xy[0]) == pytest.approx(GripperMagBotsAPM4330.DEFAULT_M0M1_DIST, abs=1e-12)
    # mover 2 is located on the perpendicular bisector of mover 0 and mover 1 at the distance DEFAULT_M2_OFFSET
    assert np.allclose(xy[2] - 0.5 * (xy[0] + xy[1]), [GripperMagBotsAPM4330.DEFAULT_M2_OFFSET, 0.0], rtol=0.0, atol=1e-12)
    assert GripperMagBotsAPM4330.DEFAULT_M2_OFFSET == pytest.approx(0.12, abs=1e-5)
    xy = SixDPlatformMagBotAPM4330DockingStation.MOVER_REL_XY_POS
    assert np.linalg.norm(xy[0] - xy[1]) == pytest.approx(SixDPlatformMagBotsAPM4330.DEFAULT_MOVER_DIST, abs=1e-12)


@pytest.mark.parametrize('yaw', YAWS)
def test_gripper_station_mover_pose_round_trip(yaw: float) -> None:
    """The gripper pose deduced from the station mover poses (forward kinematics) maps exactly to the station mover poses (inverse
    kinematics), since the rail mounts are only switched between the station and the movers at these positions.
    """
    magbots = GripperMagBotsAPM4330(num_magbots=1, num_movers=3, magbot_params=GripperMagBotsAPM4330Params())
    # synthetic finger calibration (usually built from the MuJoCo model), the gripper is closed in the station
    finger_angles = np.linspace(0.0, 1.07, 25)
    magbots._set_finger_calibration(
        finger_distances=0.0002 + 0.0226 * np.sin(0.5 * np.pi * finger_angles / 1.07), finger_angles=finger_angles
    )
    station = GripperMagBotAPM4330DockingStation(pos=STATION_POS, yaw=yaw)
    # the kinematics use the kinematic connection yaws (without the yaw offsets of the docked movers)
    station_mover_poses = station.get_mover_poses(z_m=MOVER_Z)[np.newaxis]
    station_mover_poses[:, :, 5] -= GripperMagBotAPM4330DockingStation.MOVER_YAW_OFFSETS

    gripper_pose = magbots.moverSetPose2GripperSetPose(mover_poses=station_mover_poses)
    mover_poses_rt = magbots.gripperSetPose2MoverSetPose(gripper_pose_d=gripper_pose, z_m=MOVER_Z)

    assert np.allclose(mover_poses_rt, station_mover_poses, rtol=0.0, atol=1e-9)
    # the gripper is closed and horizontal in the station
    assert np.allclose(gripper_pose[0, 3:5], 0.0, atol=1e-9)
    assert gripper_pose[0, 6] == pytest.approx(0.0002)


@pytest.mark.parametrize('yaw', YAWS)
def test_platform_station_mover_pose_round_trip(yaw: float) -> None:
    """The platform pose deduced from the station mover poses maps exactly to the station mover poses, and the platform is not tilted."""
    magbots = SixDPlatformMagBotsAPM4330(num_magbots=1, num_movers=2)
    station = SixDPlatformMagBotAPM4330DockingStation(pos=STATION_POS, yaw=yaw)
    station_mover_poses = station.get_mover_poses(z_m=MOVER_Z)
    station_mover_poses[:, 5] -= SixDPlatformMagBotAPM4330DockingStation.MOVER_YAW_OFFSETS
    mover_poses = station_mover_poses[np.newaxis]

    platform_pose = magbots.moverSetPose2PlatformSetPose(mover_poses=mover_poses)
    mover_poses_rt = magbots.platformSetPose2MoverSetPose(platform_pose_d=platform_pose, mover_z_d=MOVER_Z)

    assert np.allclose(mover_poses_rt, mover_poses, rtol=0.0, atol=1e-9)
    assert np.allclose(platform_pose[0, 3:5], 0.0, atol=1e-9)
    assert platform_pose[0, 5] == pytest.approx(wrap_angle(yaw + SixDPlatformMagBotAPM4330DockingStation.MOVER_REL_YAW), abs=1e-12)


###################################################
# MuJoCo model                                    #
###################################################


def _magbot_xml_strings(magbots, station, parts: dict) -> dict:
    """Generate the MagBot in the station. Gripper MagBot: the MagBot base is located at the mover docked at connection 0, and its yaw
    is given by the direction from connection 0 to connection 1. 6D-Platform MagBot: the MagBot base is located at the mover docked at
    connection 1 (mover b), and the platform c-rotation is given by the direction from connection 0 (mover a) to connection 1 (mover b).
    """
    xy = station.get_mover_poses(z_m=MOVER_Z)[:, :2]
    yaw = np.arctan2(*(xy[1] - xy[0])[::-1])
    if isinstance(magbots, GripperMagBotsAPM4330):
        pos = np.array([[xy[0, 0], xy[0, 1], MOVER_Z]])
        return magbots.generate_magbot_xml_strings(
            initial_pos_xyz_mover_c0=pos, custom_model_xml_strings=parts, initial_yaw=np.array([yaw])
        )
    pos = np.array([[xy[1, 0], xy[1, 1], MOVER_Z]])
    return magbots.generate_magbot_xml_strings(initial_pos_xyz_mover_b=pos, custom_model_xml_strings=parts, initial_yaw=np.array([yaw]))


def _build_model(parts: dict, station, handover_xml: str, proxies, actuators: str) -> mujoco.MjModel:
    """Build a minimal MuJoCo model with one MagBot in a station and free movers (in a row next to the station)."""
    worldbody = parts['custom_worldbody_xml_str'] + station.generate_body_xml_str(proxies=proxies, rail_mount_z=RAIL_MOUNT_Z)
    assets = parts['custom_assets_xml_str'] + type(station).generate_assets_xml_str()
    defined = set(re.findall(r'<material name="([^"]+)"', assets))
    required = set(re.findall(r'material="([^"]+)"', worldbody + ''.join(parts['custom_mover_body_xml_str_list'])))
    materials = ''.join(f'<material name="{name}"/>' for name in sorted(required - defined))
    movers = ''.join(
        f'<body name="mover_{i}" pos="{0.2 + 0.2 * i} 0.2 {MOVER_Z + MOVER_HALF_HEIGHT}"><freejoint name="mover_joint_{i}"/>'
        f'<geom type="box" size="0.075 0.075 {MOVER_HALF_HEIGHT}" mass="1.214"/>{part}</body>'
        for i, part in enumerate(parts['custom_mover_body_xml_str_list'])
    )
    meshdir = Path(magbotsim.__file__).resolve().parent / 'assets' / 'meshes'
    xml = (
        f'<mujoco><compiler angle="radian" meshdir="{meshdir}"/>{parts.get("custom_option_xml_str", "")}'
        f'<asset>{assets}{materials}</asset><worldbody>{movers}{worldbody}</worldbody>'
        f'<contact>{parts["custom_contact_xml_str"]}</contact>{parts["custom_outworldbody_xml_str"]}'
        f'<equality>{handover_xml}</equality><actuator>{actuators}</actuator></mujoco>'
    )
    return mujoco.MjModel.from_xml_string(xml)


def _make_model(
    magbot_class: type,
    proxies: DockingCollisionProxiesAPM4330 | None = None,
    controller_joint_mask: np.ndarray | None = None,
    station_yaw: float = STATION_YAW,
):
    """Create a MagBot (dynamic mode) in a docking station, an impedance controller per mover and the handover handler."""
    num_movers = NUM_MOVERS[magbot_class]
    magbots = magbot_class(num_magbots=1, num_movers=num_movers, cycle_time=CYCLE_TIME, station_proxies=proxies)
    station = STATION_CLASSES[magbot_class](pos=STATION_POS, yaw=station_yaw)
    parts = _magbot_xml_strings(magbots, station, {'custom_mover_body_xml_str_list': [None] * num_movers})
    magbot_actuators = magbots.generate_actuator_xml_strings()
    # the impedance controllers require a model to generate their actuators
    model = _build_model(parts, station, '', proxies, magbot_actuators)
    controllers = [
        MoverImpedanceController(
            model=model,
            mover_joint_name=f'mover_joint_{i}',
            mover_half_height=MOVER_HALF_HEIGHT,
            joint_mask=DockingHandover.JOINT_MASK_FREE.copy() if controller_joint_mask is None else controller_joint_mask,
        )
        for i in range(num_movers)
    ]
    handover = DockingHandover(stations=[station], magbots=magbots, impedance_controllers=controllers)
    impedance_actuators = ''.join(controller.generate_actuator_xml_string(idx_mover=i) for i, controller in enumerate(controllers))
    model = _build_model(parts, station, handover.generate_equality_xml_str(), proxies, magbot_actuators + impedance_actuators)
    for controller in controllers:
        controller.update_cached_mujoco_data(model)
    magbots.update_cached_mujoco_data(model)
    handover.update_cached_mujoco_data(model)
    return handover, model


@pytest.fixture(scope='module', params=[GripperMagBotsAPM4330, SixDPlatformMagBotsAPM4330], ids=['gripper', 'sixD_platform'])
def station_model(request):
    return _make_model(request.param)


@pytest.fixture
def scene(station_model):
    """A fresh copy of the handover (incl. MagBots and controllers) with the MagBot parked in the station."""
    handover, model = station_model
    handover = deepcopy(handover)
    model = deepcopy(model)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    handover.park_all(model=model, data=data, connection_station_indices=np.zeros((1, handover.num_connections), dtype=int))
    mujoco.mj_forward(model, data)
    return handover, model, data


def _set_mover_pose(model: mujoco.MjModel, data: mujoco.MjData, idx_mover: int, xy: np.ndarray, yaw: float) -> None:
    adr = model.joint(f'mover_joint_{idx_mover}').qposadr[0]
    data.qpos[adr : adr + 2] = xy
    data.qpos[adr + 3 : adr + 7] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
    mujoco.mj_forward(model, data)


def _dock(handover: DockingHandover, model: mujoco.MjModel, data: mujoco.MjData, idx_mover: int, idx_c: int, yaw_error: float = 0.0):
    """Move a free mover to the parked rail mount of a connection with the docking yaw (plus ``yaw_error``). Returns the mover set
    positions of all movers (the other movers stay where they are).
    """
    yaw = handover.magbots.get_docking_mover_yaw(data=data, idx_mover=idx_mover, idx_magbot=0, idx_c=idx_c)
    _set_mover_pose(model, data, idx_mover, handover.get_rail_mount_xy(data)[0, idx_c], yaw + yaw_error)
    adrs = [model.joint(f'mover_joint_{i}').qposadr[0] for i in range(handover.magbots.num_movers)]
    return np.array([data.qpos[adr : adr + 2] for adr in adrs])


def _axes(handover: DockingHandover) -> tuple[np.ndarray, np.ndarray]:
    """Return the entry axis and the take-out axis of the station in the world frame."""
    rot = handover.stations[0].rotation_matrix_xy()
    return rot @ np.array([0.0, 1.0]), rot @ np.array([1.0, 0.0])


def _station_weld_active(handover: DockingHandover, data: mujoco.MjData) -> np.ndarray:
    return data.eq_active[handover.eq_ids_station_weld[0, :, 0]].astype(bool)


def _joint_masks_c(handover: DockingHandover) -> np.ndarray:
    return np.array([controller.joint_mask[5] for controller in handover.impedance_controllers])


@contextmanager
def _unchanged_handover_state(handover: DockingHandover, model: mujoco.MjModel, data: mujoco.MjData):
    """Assert that a rejected handover preserves welds, assignments and controller state."""

    def snapshot():
        return [
            value.copy()
            for value in (
                model.eq_data,
                data.eq_active,
                data.ctrl,
                handover.connection_station_indices,
                handover.magbots.connection_mover_indices,
                handover.magbots.integral_term,
                handover.magbots._connections_attached_at_runtime,
                handover.magbots._connection_newly_attached,
                *(controller.joint_mask for controller in handover.impedance_controllers),
            )
        ]

    before = snapshot()
    yield
    for actual, expected in zip(snapshot(), before, strict=True):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize('magbot_class', [GripperMagBotsAPM4330, SixDPlatformMagBotsAPM4330])
@pytest.mark.parametrize('use_proxies', [False, True])
@pytest.mark.parametrize('station_yaw', [STATION_YAW, 0.0, np.pi / 2])
def test_model(magbot_class: type, use_proxies: bool, station_yaw: float) -> None:
    """The model with the MagBot generated in the station compiles with and without collision proxies. The rail mounts are located
    exactly at the nominal mover positions for each station yaw, and can be parked without attaching movers.
    """
    handover, model = _make_model(
        magbot_class, proxies=DockingCollisionProxiesAPM4330() if use_proxies else None, station_yaw=station_yaw
    )
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    station_poses = handover.stations[0].get_mover_poses(z_m=MOVER_Z)
    station_xy = station_poses[:, :2]
    assert np.allclose(handover.get_rail_mount_xy(data)[0], station_xy, rtol=0.0, atol=1e-6)
    # the mover yaws in the station (incl. MOVER_YAW_OFFSETS) are the docking yaws of the rail mounts (the MagBot XMLs specify the
    # rotations of the rotated rail mounts with a rounded pi, i.e. the yaws deviate by a few microradians)
    assert np.allclose(wrap_angle(handover.magbots.get_docking_mover_yaws(data)[0] - station_poses[:, 5]), 0.0, rtol=0.0, atol=1e-5)
    assert np.allclose(handover.station_mover_xy_pos[0], station_xy)
    assert handover.eq_ids_station_weld.shape == (1, handover.num_connections, 1)
    assert len(set(handover.eq_ids_station_weld.flatten())) == handover.num_connections
    assert not data.eq_active[handover.eq_ids_station_weld.flatten()].any()
    assert not handover.connections_parked.any()
    pin_geoms = [
        model.geom(i).name for i in range(model.ngeom) if model.geom(i).name.startswith(DockingCollisionProxiesAPM4330.PROXY_NAME_PREFIX)
    ]
    assert any('_pins_' in name for name in pin_geoms) == use_proxies

    handover.park_all(model, data, np.zeros((1, handover.num_connections), dtype=int))
    assert handover.connections_parked.all()
    assert data.eq_active[handover.eq_ids_station_weld].all()
    assert not handover.magbots.connections_carried.any()
    assert not data.eq_active[handover.magbots.eq_ids_mover_weld].any()


def _proxy_contacts(model: mujoco.MjModel, data: mujoco.MjData) -> set[tuple[str, str]]:
    """Return the names of all geom pairs in contact that include a station collision proxy."""
    names = [
        (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g1), mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g2))
        for g1, g2 in data.contact.geom[: data.ncon]
    ]
    prefix = DockingCollisionProxiesAPM4330.PROXY_NAME_PREFIX
    return {(n1, n2) for n1, n2 in names if (n1 or '').startswith(prefix) or (n2 or '').startswith(prefix)}


@pytest.mark.parametrize('magbot_class', [GripperMagBotsAPM4330, SixDPlatformMagBotsAPM4330])
def test_end_cap(magbot_class: type) -> None:
    """The end cap of the rail rod (end flange of the mover adapter) does not collide if a mover enters a rail mount correctly, but
    hits the jaws if the mover overshoots the docked position or if the mover is rotated by pi and enters from the entry side. From the
    round side of the rail mount, a mover rotated by pi fits through the jaws (this is why ``DockingHandover.update()`` checks the mover
    yaw).
    """
    handover, model = _make_model(magbot_class, proxies=DockingCollisionProxiesAPM4330())
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    entry_axis, _ = _axes(handover)
    station = handover.stations[0]
    end_cap = f'{DockingCollisionProxiesAPM4330.PROXY_NAME_PREFIX}m_0_rail_rod_end_cap'
    shift = 0.07  # [m] the end cap of a mover rotated by pi reaches the jaws, the rail rod is inside the channel

    def contacts(idx_c: int, yaw_error: float, entry_side_dist: float) -> set[tuple[str, str]]:
        """Contacts of mover 0 at the rail mount of connection idx_c, shifted toward the entry side of the connection."""
        xy = handover.get_rail_mount_xy(data)[0, idx_c] + station.MOVER_ENTRY_SIGNS[idx_c] * entry_side_dist * entry_axis
        yaw = handover.magbots.get_docking_mover_yaw(data=data, idx_mover=0, idx_magbot=0, idx_c=idx_c) + yaw_error
        _set_mover_pose(model, data, 0, xy, yaw)
        return _proxy_contacts(model, data)

    def end_cap_hits_jaws(idx_c: int, yaw_error: float, entry_side_dist: float) -> bool:
        """Whether the end cap of mover 0 is in contact with the rail mount proxy of connection idx_c."""
        rail_mount_proxy = f'{DockingCollisionProxiesAPM4330.PROXY_NAME_PREFIX}rail_mount_{idx_c}_0_proxy_'
        hits = contacts(idx_c, yaw_error=yaw_error, entry_side_dist=entry_side_dist)
        return any(end_cap in pair and any(name.startswith(rail_mount_proxy) for name in pair) for pair in hits)

    for idx_c in range(0, handover.num_connections):
        # docked correctly (clearance tol between the end cap and the flat side) and on the way in: no contact
        assert contacts(idx_c, yaw_error=0.0, entry_side_dist=0.0) == set()
        assert contacts(idx_c, yaw_error=0.0, entry_side_dist=shift) == set()
        # rotated by pi, entering from the entry side: the end cap hits the jaws
        assert end_cap_hits_jaws(idx_c, yaw_error=np.pi, entry_side_dist=shift)
        # correct yaw, but 7 cm beyond the docked position (overshoot toward the round side): the end cap stops at the flat side
        assert end_cap_hits_jaws(idx_c, yaw_error=0.0, entry_side_dist=-shift)
        # rotated by pi, entering from the round side: no contact
        assert contacts(idx_c, yaw_error=np.pi, entry_side_dist=-shift) == set()


def test_park_all(scene) -> None:
    """After parking, all rail mounts are welded to the station in their current poses, no mover is attached and all movers are free."""
    handover, model, data = scene
    assert np.array_equal(handover.connection_station_indices, np.zeros((1, handover.num_connections)))
    assert handover.connections_parked.all()
    assert _station_weld_active(handover, data).all()
    assert not handover.magbots.connections_carried.any()
    assert (_joint_masks_c(handover) == 1).all()
    # the relative pose of each weld is the current relative pose (weld with anchor 0: xpos1 + xmat1 @ relpos = xpos2)
    id_station = handover.body_ids_station[0]
    for idx_c in range(handover.num_connections):
        id_rail_mount = handover.magbots.rail_mount_body_ids[0, idx_c]
        relpos = model.eq_data[handover.eq_ids_station_weld[0, idx_c, 0], 3:6]
        xpos_station = data.xpos[id_rail_mount] + data.xmat[id_rail_mount].reshape((3, 3)) @ relpos
        assert np.allclose(xpos_station, data.xpos[id_station], rtol=0.0, atol=1e-12)
        # xquat1 * relquat = xquat2
        xquat_station = np.zeros(4)
        mujoco.mju_mulQuat(xquat_station, data.xquat[id_rail_mount], model.eq_data[handover.eq_ids_station_weld[0, idx_c, 0], 6:10])
        assert np.allclose(xquat_station, data.xquat[id_station], rtol=0.0, atol=1e-12)
    # parking again with fewer connections deactivates the welds of the other connections
    indices = np.zeros((1, handover.num_connections), dtype=int)
    indices[0, 1] = NO_INDEX
    handover.park_all(model=model, data=data, connection_station_indices=indices)
    assert np.array_equal(handover.connections_parked[0], indices[0] == 0)
    assert np.array_equal(_station_weld_active(handover, data), indices[0] == 0)


@pytest.mark.parametrize('index_type', [int, np.int32, np.int64])
def test_pick_up_and_put_back(scene, index_type) -> None:
    """Explicit pick-up and put-back switch the welds, the attachments and the rotation control of the movers."""
    handover, model, data = scene
    magbots = handover.magbots
    idx_mover, idx_c = 1, handover.num_connections - 1
    _dock(handover, model, data, idx_mover=idx_mover, idx_c=idx_c)

    handover.pick_up(data=data, idx_mover=idx_mover, idx_magbot=0, idx_c=idx_c)
    assert handover.connection_station_indices[0, idx_c] == NO_INDEX
    assert not handover.connections_parked[0, idx_c] and handover.connections_parked[0, :idx_c].all()
    assert not _station_weld_active(handover, data)[idx_c] and _station_weld_active(handover, data)[:idx_c].all()
    assert data.eq_active[magbots.eq_ids_mover_weld[idx_mover, 0, idx_c]]
    assert magbots.connection_mover_indices[0, idx_c] == idx_mover
    assert _joint_masks_c(handover)[idx_mover] == 0 and _joint_masks_c(handover).sum() == magbots.num_movers - 1
    with pytest.raises(AssertionError):  # the rail mount is not parked anymore
        handover.pick_up(data=data, idx_mover=0, idx_magbot=0, idx_c=idx_c)

    assert handover.put_back(model=model, data=data, idx_magbot=0, idx_c=idx_c, idx_station=index_type(0)) == idx_mover
    assert handover.connections_parked.all()
    assert _station_weld_active(handover, data).all()
    assert not data.eq_active[magbots.eq_ids_mover_weld].any()
    assert not magbots.connections_carried.any()
    assert (_joint_masks_c(handover) == 1).all()


def test_pick_up_requires_free_mover_without_mutating_state(scene) -> None:
    """An occupied mover must not release a second rail mount from its station when pick-up is rejected."""
    handover, model, data = scene
    _dock(handover, model, data, idx_mover=0, idx_c=0)
    handover.pick_up(data=data, idx_mover=0, idx_magbot=0, idx_c=0)
    data.ctrl[:] = 0.25
    handover.magbots.integral_term[:] = 0.125
    with _unchanged_handover_state(handover, model, data), pytest.raises(AssertionError, match='already attached'):
        handover.pick_up(data=data, idx_mover=0, idx_magbot=0, idx_c=1)


@pytest.mark.parametrize('magbot_class', [GripperMagBotsAPM4330, SixDPlatformMagBotsAPM4330])
@pytest.mark.parametrize('missing_axis', range(5), ids=['x', 'y', 'z', 'a', 'b'])
def test_pick_up_rejects_missing_actuator_without_mutating_state(magbot_class, missing_axis) -> None:
    mask = DockingHandover.JOINT_MASK_FREE.copy()
    mask[missing_axis] = 0
    handover, model = _make_model(magbot_class, controller_joint_mask=mask)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    # Park without switching the deliberately incomplete controllers, then test pickup.
    controllers = handover.impedance_controllers
    handover.impedance_controllers = None
    handover.park_all(model, data, np.zeros((1, handover.num_connections), dtype=int))
    handover.impedance_controllers = controllers
    _dock(handover, model, data, idx_mover=0, idx_c=0)
    data.ctrl[:] = 0.25
    handover.magbots.integral_term[:] = 0.125

    with _unchanged_handover_state(handover, model, data), pytest.raises(ValueError, match='no actuators were generated'):
        handover.pick_up(data=data, idx_mover=0, idx_magbot=0, idx_c=0)


@pytest.mark.parametrize('magbot_class', [GripperMagBotsAPM4330, SixDPlatformMagBotsAPM4330])
def test_put_back_rejects_missing_yaw_actuator_without_mutating_state(magbot_class) -> None:
    handover, model = _make_model(magbot_class, controller_joint_mask=DockingHandover.JOINT_MASK_ATTACHED)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    controllers = handover.impedance_controllers
    handover.impedance_controllers = None
    handover.park_all(model, data, np.zeros((1, handover.num_connections), dtype=int))
    handover.impedance_controllers = controllers
    _dock(handover, model, data, idx_mover=0, idx_c=0)
    handover.pick_up(data=data, idx_mover=0, idx_magbot=0, idx_c=0)
    data.ctrl[:] = 0.25
    handover.magbots.integral_term[:] = 0.125

    with _unchanged_handover_state(handover, model, data), pytest.raises(ValueError, match='no actuators were generated'):
        handover.put_back(model=model, data=data, idx_magbot=0, idx_c=0, idx_station=0)


@pytest.mark.parametrize('magbot_class', [GripperMagBotsAPM4330, SixDPlatformMagBotsAPM4330])
def test_park_all_rejects_missing_yaw_actuator_without_mutating_state(magbot_class) -> None:
    handover, model = _make_model(magbot_class, controller_joint_mask=DockingHandover.JOINT_MASK_ATTACHED)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    data.ctrl[:] = 0.25

    with _unchanged_handover_state(handover, model, data), pytest.raises(ValueError, match='no actuators were generated'):
        handover.park_all(model, data, np.zeros((1, handover.num_connections), dtype=int))


def test_put_back_requires_carried_connection_without_mutating_state(scene) -> None:
    """A connection without a mover must not acquire a station weld when put-back is rejected."""
    handover, model, data = scene
    indices = np.zeros((1, handover.num_connections), dtype=int)
    indices[0, 0] = NO_INDEX
    handover.park_all(model=model, data=data, connection_station_indices=indices)
    data.ctrl[:] = 0.25
    with _unchanged_handover_state(handover, model, data), pytest.raises(AssertionError, match='no mover is attached'):
        handover.put_back(model=model, data=data, idx_magbot=0, idx_c=0, idx_station=0)


@pytest.mark.parametrize(
    ('operation', 'argument'),
    [('pick_up', 'idx_mover'), ('pick_up', 'idx_magbot'), ('pick_up', 'idx_c'), ('put_back', 'idx_magbot'), ('put_back', 'idx_c')],
)
@pytest.mark.parametrize('invalid_index', [-1, None], ids=['negative', 'upper_bound'])
def test_handover_rejects_invalid_indices_without_mutating_state(scene, operation, argument, invalid_index) -> None:
    """Reject invalid mover and connection indices before touching any weld or controller."""
    handover, model, data = scene
    args = dict(data=data, idx_magbot=0, idx_c=0)
    if operation == 'pick_up':
        args['idx_mover'] = 0
    else:
        _dock(handover, model, data, idx_mover=0, idx_c=0)
        handover.pick_up(data=data, idx_mover=0, idx_magbot=0, idx_c=0)
        args.update(model=model, idx_station=0)
    limits = dict(idx_mover=handover.magbots.num_movers, idx_magbot=handover.num_magbots, idx_c=handover.num_connections)
    args[argument] = limits[argument] if invalid_index is None else invalid_index
    data.ctrl[:] = 0.25
    with _unchanged_handover_state(handover, model, data), pytest.raises(AssertionError, match='index out of range'):
        getattr(handover, operation)(**args)


@pytest.mark.parametrize('idx_station', [-2, -1, None, 0.0, 0.5, True, np.bool_(False)])
def test_put_back_rejects_invalid_station_index_without_mutating_state(scene, idx_station) -> None:
    """Reject negative, out-of-range and non-integer stations instead of aliasing another station or NO_INDEX."""
    handover, model, data = scene
    _dock(handover, model, data, idx_mover=0, idx_c=0)
    handover.pick_up(data=data, idx_mover=0, idx_magbot=0, idx_c=0)
    if idx_station is None:
        idx_station = handover.num_stations
    data.ctrl[:] = 0.25
    handover.magbots.integral_term[:] = 0.125
    with _unchanged_handover_state(handover, model, data), pytest.raises(AssertionError, match='station index'):
        handover.put_back(model=model, data=data, idx_magbot=0, idx_c=0, idx_station=idx_station)


def test_park_all_validates_attachments_and_updates_rotation_control(scene) -> None:
    """Parking requires that the parked rail mounts are not carried, and it frees the rotation control of all detached movers."""
    handover, model, data = scene
    _dock(handover, model, data, idx_mover=0, idx_c=0)
    handover.pick_up(data=data, idx_mover=0, idx_magbot=0, idx_c=0)
    indices = np.zeros((1, handover.num_connections), dtype=int)
    with pytest.raises(AssertionError):  # connection 0 is carried
        handover.park_all(model=model, data=data, connection_station_indices=indices)
    # only the carried connection is not parked: the attached mover is still controlled by the MagBot
    indices[0, 0] = NO_INDEX
    handover.park_all(model=model, data=data, connection_station_indices=indices)
    assert np.array_equal(_station_weld_active(handover, data), handover.connections_parked[0])
    assert _joint_masks_c(handover)[0] == 0 and (_joint_masks_c(handover)[1:] == 1).all()
    # after detaching the mover, parking frees its rotation control
    handover.magbots.reset_mover_coupling(data=data)
    handover.park_all(model=model, data=data, connection_station_indices=np.zeros((1, handover.num_connections), dtype=int))
    assert handover.connections_parked.all() and (_joint_masks_c(handover) == 1).all()


def test_mover_yaw_from_adapter(scene) -> None:
    handover, model, data = scene
    for yaw in YAWS:
        _set_mover_pose(model, data, 2, np.array([0.5, 0.3]), yaw)
        assert wrap_angle(handover.get_mover_yaw(data=data, idx_mover=2) - yaw) == pytest.approx(0.0, abs=1e-9)


def _leave(handover: DockingHandover, model, data, mover_xy: np.ndarray, idx_mover: int, direction: np.ndarray, num_steps: int = 3):
    """Call ``update()`` while the set position of a mover moves from its current position in ``direction`` (other movers hold)."""
    mover_pos_d = mover_xy.copy()
    handover.reset_handover_detection()
    handover.update(model=model, data=data, mover_pos_d=mover_pos_d)
    for _ in range(num_steps):
        mover_pos_d[idx_mover] += STEP * direction
        handover.update(model=model, data=data, mover_pos_d=mover_pos_d)
    return mover_pos_d


@pytest.mark.parametrize('idx_mover', [0, 2])
def test_update_pick_up(scene, idx_mover: int) -> None:
    """A free mover at a parked rail mount picks up the rail mount when it leaves along the take-out axis (any mover, any connection)."""
    handover, model, data = scene
    entry_axis, take_out_axis = _axes(handover)
    for idx_c in range(handover.num_connections):
        mover_xy = _dock(handover, model, data, idx_mover=idx_mover, idx_c=idx_c)
        # entering the station (towards the rail mount) and leaving along the entry axis do not switch
        _leave(handover, model, data, mover_xy + STEP * take_out_axis, idx_mover, -take_out_axis, num_steps=1)
        _leave(handover, model, data, mover_xy, idx_mover, entry_axis)
        assert handover.connections_parked[0, idx_c]
        # leaving along the take-out axis -> pick-up
        _leave(handover, model, data, mover_xy, idx_mover, take_out_axis)
        assert handover.magbots.connection_mover_indices[0, idx_c] == idx_mover
        assert not handover.connections_parked[0, idx_c] and not _station_weld_active(handover, data)[idx_c]
        assert _joint_masks_c(handover)[idx_mover] == 0
        handover.put_back(model=model, data=data, idx_magbot=0, idx_c=idx_c, idx_station=0)


@pytest.mark.parametrize('yaw_error_deg', [180.0, 95.0, -95.0])
def test_update_no_pick_up_if_rotated(scene, yaw_error_deg: float) -> None:
    """A mover whose adapter does not point in the direction of the rail mount (e.g. rotated by pi) does not pick up the rail mount."""
    handover, model, data = scene
    _, take_out_axis = _axes(handover)
    mover_xy = _dock(handover, model, data, idx_mover=0, idx_c=0, yaw_error=np.deg2rad(yaw_error_deg))
    _leave(handover, model, data, mover_xy, 0, take_out_axis)
    assert handover.connections_parked.all() and not handover.magbots.connections_carried.any()


def test_update_put_back(scene) -> None:
    """A mover carrying a rail mount at its nominal station position puts it back when it leaves along the entry axis."""
    handover, model, data = scene
    entry_axis, take_out_axis = _axes(handover)
    idx_mover, idx_c = 2, 0
    mover_xy = _dock(handover, model, data, idx_mover=idx_mover, idx_c=idx_c)
    handover.pick_up(data=data, idx_mover=idx_mover, idx_magbot=0, idx_c=idx_c)
    # leaving along the take-out axis keeps the rail mount on the mover
    _leave(handover, model, data, mover_xy, idx_mover, take_out_axis)
    assert handover.magbots.connection_mover_indices[0, idx_c] == idx_mover
    # leaving along the entry axis -> put-back
    _leave(handover, model, data, mover_xy, idx_mover, entry_axis)
    assert handover.connection_station_indices[0, idx_c] == 0
    assert _station_weld_active(handover, data).all() and not handover.magbots.connections_carried.any()
    assert _joint_masks_c(handover)[idx_mover] == 1


def test_update_no_put_back_off_nominal(scene) -> None:
    """A rail mount that is not within switch_tol of its nominal station position is not put back."""
    handover, model, data = scene
    entry_axis, take_out_axis = _axes(handover)
    mover_xy = _dock(handover, model, data, idx_mover=0, idx_c=0)
    handover.pick_up(data=data, idx_mover=0, idx_magbot=0, idx_c=0)
    # the rail mount follows the mover (in the simulation, the weld pulls it); here it is moved directly via the MagBot base joints
    offset = 3 * handover.switch_tol * take_out_axis
    base_joints = handover.magbots.base_xy_joint_names[0]
    for axis, joint_name in enumerate(base_joints):
        data.qpos[model.joint(joint_name).qposadr[0]] += offset[axis]
    mujoco.mj_forward(model, data)
    _leave(handover, model, data, mover_xy + offset, 0, entry_axis)
    assert handover.magbots.connection_mover_indices[0, 0] == 0


def test_reset_handover_detection(scene) -> None:
    """After a reset of the handover detection, the first call of update() does not switch (no previous set positions)."""
    handover, model, data = scene
    _, take_out_axis = _axes(handover)
    mover_xy = _dock(handover, model, data, idx_mover=0, idx_c=0)
    handover.update(model=model, data=data, mover_pos_d=mover_xy)
    handover.reset_handover_detection()
    handover.update(model=model, data=data, mover_pos_d=mover_xy + STEP * take_out_axis[np.newaxis])
    assert handover.connections_parked.all()


def test_invalid_arguments(station_model) -> None:
    handover, _ = station_model
    with pytest.raises(AssertionError):  # static mode
        DockingHandover(
            stations=handover.stations,
            magbots=SixDPlatformMagBotsAPM4330(num_magbots=1, num_movers=2, indices_mover_a=np.array([0]), indices_mover_b=np.array([1])),
        )
    with pytest.raises(AssertionError):  # station type does not fit the MagBot type
        other = (
            GripperMagBotAPM4330DockingStation
            if isinstance(handover.stations[0], SixDPlatformMagBotAPM4330DockingStation)
            else SixDPlatformMagBotAPM4330DockingStation
        )
        DockingHandover(stations=[other(pos=STATION_POS)], magbots=handover.magbots)
    with pytest.raises(AssertionError):  # one impedance controller per mover
        DockingHandover(stations=handover.stations, magbots=handover.magbots, impedance_controllers=handover.impedance_controllers[:1])
