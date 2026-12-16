##########################################################
# Copyright (c) 2026 Lara Bergmann, Bielefeld University #
##########################################################

import numpy as np
import mujoco
from mujoco import MjModel, MjData
from gymnasium import logger
from magbotsim.utils import rotations_utils, mujoco_utils
from magbotsim.reconfigurability.docking_collision_proxies import DockingCollisionProxiesAPM4330
from magbotsim.magbots.mover_coupling import CouplableMagBots
from magbotsim.utils.rotations_utils import ContinuousYawExtractor


class SixDPlatformMagBotsAPM4330(CouplableMagBots):
    """Base class for 6D-Platform MagBots. This class can handle multiple 6D-Platform MagBots, allowing calculations to be vectorized.
    Forward and inverse kinematics (FK and IK) can be used without creating a ``BasicMagBotEnv`` instance.

    :param num_magbots: number of 6D-Platform MagBots
    :param num_movers: the number of movers in the environment
    :param indices_mover_a: static mode: a numpy array of shape (num_magbots,) containing all indices of movers controlling the
        alpha-rotation (around x-axis) of a platform, defaults to None
    :param indices_mover_b: static mode: a numpy array of shape (num_magbots,) containing all indices of movers controlling the
        beta-rotation (around y-axis) of a platform, defaults to None
    :param cycle_time: the cycle time used in the BasicMagBotEnv (usually 1ms), defaults to 0.001
    :param station_proxies: the hidden collision proxies for docking and handover at docking stations, defaults to None. If specified,
        the rail mount and mover adapter meshes are visual-only, each rail mount gets a collision proxy and each mover adapter a rail
        rod (see ``DockingCollisionProxiesAPM4330``), which is required to park the MagBot in stations. If None, the meshes collide
        as usual.

    The rail mounts are numbered as connections: connection 0 (``rail_mount_0``) is attached to the mover that controls the alpha-rotation
    (mover a), connection 1 (``rail_mount_1``) to the mover that controls the beta-rotation (mover b). The movers are coupled with the
    connections as described in ``CouplableMagBots``: either the movers attached to the connections are specified (static mode:
    ``indices_mover_a`` and ``indices_mover_b``) or not (dynamic mode), in which case the movers are attached to and detached from the
    connections at runtime (``attach_mover()``, ``detach_mover()``). The body frames of both rail mounts
    follow the convention of ``DockingCollisionProxiesAPM4330``: the x-axis is the axis along which an empty mover enters or leaves
    the rail mount and the flat side of the rail mount is located at -x.
    """

    # distance between the two rail mounts (= mover distance) in the default configuration in which the MagBot XML is generated
    DEFAULT_MOVER_DIST = 0.402616  # [m]
    NUM_CONNECTIONS = 2
    # yaw conventions in connection order [a, b] (see CouplableMagBots): kinematic connection yaw - rail mount yaw (rail mount 1 is
    # rotated by pi relative to mover b), the yaws of the rail mount sites, and the connections that are entered from the side of the
    # flipped adapter (connection 0)
    RAIL_MOUNT_YAW_OFFSETS = np.array([0.0, np.pi])
    RAIL_MOUNT_SITE_YAWS = np.array([np.pi, np.pi])
    FLIPPED_ADAPTER_CONNECTIONS = np.array([True, False])
    # yaw offsets (mover yaw - kinematic connection yaw) of movers with the standard adapter (dynamic mode), i.e. a mover attached to
    # connection 0 (mover a) is rotated by pi; equal to mover_yaw_offsets(), which derives them from the yaw conventions above (see tests)
    MOVER_YAW_OFFSETS = np.array([np.pi, 0.0])
    MOVER_WELD_ATTRS = ' solref="0.001 1" solimp="0.9999 0.9999 0.001"'
    MOVER_EXCLUDE_BODIES = ('m_{idx_mover}_rail',)

    def __init__(
        self,
        num_magbots: int,
        num_movers: int,
        indices_mover_a: np.ndarray | None = None,
        indices_mover_b: np.ndarray | None = None,
        cycle_time: float = 0.001,
        station_proxies: DockingCollisionProxiesAPM4330 | None = None,
    ) -> None:
        self.num_magbots = num_magbots
        self.station_proxies = station_proxies

        # mover coupling (static or dynamic mode), connection order [a, b]
        assert (indices_mover_a is None) == (indices_mover_b is None), 'specify the movers of both connections or of none (dynamic mode)'
        connection_mover_indices = None if indices_mover_a is None else np.stack([indices_mover_a, indices_mover_b], axis=1)
        self._init_mover_coupling(num_magbots=num_magbots, num_movers=num_movers, connection_mover_indices=connection_mover_indices)

        # minimum and maximum mover distance
        self.min_dist_movers_m = 0.258  # in m
        self.max_dist_movers_m = 0.455  # in m

        # geometry of the scissor mechanism (relation between mover distance and platform z-position), in m
        self.mover_dist_offset_m = 0.091  # half mover distance offset
        self.link_length_m = 0.156  # length of the connection links
        self.platform_z_offset_m = 0.1278  # z-offset between mover and platform

        # gear ratios
        self.gear_ratio_mover2platform_a = 0.119
        self.gear_ratio_mover2platform_b = 0.131
        self.gear_ratio_platform2mover_a = 1 / self.gear_ratio_mover2platform_a
        self.gear_ratio_platform2mover_b = 1 / self.gear_ratio_mover2platform_b

        # max rot
        self.max_platform_rot_ab = np.deg2rad(14.0)  # rad

        # platform A,B rot
        self.platform_joint_names = [f'ball_socket_joint_{idx_magbot}' for idx_magbot in range(0, self.num_magbots)]
        # platform qpos
        self.platform_pose_site_names = [f'platform_pose_site_{idx_magbot}' for idx_magbot in range(0, self.num_magbots)]
        # slide joints of the MagBot bases (x, y)
        self.base_xy_joint_names = [(f'platform_x_{idx_magbot}', f'platform_y_{idx_magbot}') for idx_magbot in range(0, self.num_magbots)]

        # couple mover rotation to platform rotations
        self.cycle_time = cycle_time
        self.Kp = 3.0
        self.Ki = 0.1
        self.Kd = 0.6
        self.reset_yaw_extractor()

    def _update_cached_platform_site_ids(self, model: MjModel) -> None:
        """Update platform site ids.

        :param model: mjModel of the MuJoCo environment
        """
        self.platform_pose_site_ids = np.zeros((self.num_magbots,), dtype=np.int32)
        for idx_magbot in range(0, self.num_magbots):
            self.platform_pose_site_ids[idx_magbot] = model.site(self.platform_pose_site_names[idx_magbot]).id

    def _update_cached_platform_qpos_indices(self, model: MjModel) -> None:
        """Update platform qpos indices.

        :param model: mjModel of the MuJoCo environment
        """
        platform_joint_adrs = np.zeros((len(self.platform_joint_names),), dtype=np.int32)
        for idx_joint, joint_name in enumerate(self.platform_joint_names):
            joint_qpos_adr, _, qpos_ndim, qvel_qacc_ndim = mujoco_utils.get_joint_addrs_and_ndims(model, joint_name)
            assert qpos_ndim == 4 and qvel_qacc_ndim == 3, 'Platform joint ndims are not as expected'
            platform_joint_adrs[idx_joint] = joint_qpos_adr

        self.platform_qpos_indices = platform_joint_adrs[:, np.newaxis] + np.arange(qpos_ndim)

    def _update_cached_actuator_ids(self, model: MjModel) -> None:
        """Update actuator ids.

        :param model: mjModel of the MuJoCo environment
        """
        # mover c-rotation actuators
        self._update_cached_mover_actuator_ids(model)

        # platform actuators
        self.platform_ab_actuator_ids = np.zeros((self.num_magbots, 2), dtype=np.int32)
        for idx_magbot in range(0, self.num_magbots):
            for idx_a, actuator_name in enumerate(self.platform_ab_actuator_names[idx_magbot]):
                self.platform_ab_actuator_ids[idx_magbot, idx_a] = model.actuator(actuator_name).id

    def reset_yaw_extractor(self) -> None:
        """Reset the state of the coupling between the mover rotations and the platforms (continuous mover yaws and platform
        c-rotations, kinematic connection yaws, integral terms). The state is initialized again in the next call of ``control_platform()``.
        """
        super().reset_yaw_extractor()
        # the platform c-rotation is derived from an arctan2 and therefore has to be unwrapped, otherwise the platform a- and b-rotations,
        # which are both derived from c, jump whenever c crosses +/-pi
        self.platform_c_unwrapper = ContinuousYawExtractor(num_samples=self.num_magbots)

    def update_cached_mujoco_data(self, model: MjModel) -> None:
        """Update all cached information about MuJoCo objects, such as names and IDs.

        Also reset mover/platform yaw tracking and the integral controller term.
        Call after rebuilding the MuJoCo model.

        :param model: MuJoCo model containing the generated MagBots and actuators
        """
        # actuator IDs
        self._update_cached_actuator_ids(model)
        # platform A,B rot
        self._update_cached_platform_qpos_indices(model)
        # platform site IDs
        self._update_cached_platform_site_ids(model)
        # rail mount body IDs ([idx_magbot, idx_c]: rail mount of connection idx_c (0: mover a, 1: mover b)) and mover weld IDs
        self._update_cached_coupling_ids(model)
        # MagBot mass
        self.magbot_masses = np.zeros((self.num_magbots,))
        for idx_magbot in range(0, self.num_magbots):
            body_name = f'6D_platform_magbot_{idx_magbot}'
            self.magbot_masses[idx_magbot] = model.body(body_name).subtreemass[0]
        # update yaw estimator
        self.reset_yaw_extractor()

    def _get_magbot_c_rotations(self, xy_connections: np.ndarray) -> np.ndarray:
        """Return the platform c-rotations resulting from the positions of the connections, i.e. the direction from the center between
        the two connections to connection 1 (mover b).

        :param xy_connections: the (x,y) positions of the connections. Shape: (num_magbots,2,2)
        :return: the platform c-rotations in (-pi, pi] [rad]. Shape: (num_magbots,)
        """
        xy_b = xy_connections[:, 1]
        xy_p = 0.5 * (xy_connections[:, 0] + xy_b)
        return np.arctan2(xy_b[:, 1] - xy_p[:, 1], xy_b[:, 0] - xy_p[:, 0])

    def control_platform(
        self, model: MjModel, data: MjData, mover_poses_d: np.ndarray, current_mover_qpos: np.ndarray, current_mover_qvels: np.ndarray
    ) -> None:
        """Couple the rotations around the z-axes of the attached movers with the platform's a and b rotations. This method is vectorized
        and can therefore couple the rotations for multiple MagBots.

        The platform a- and b-rotations are derived from the kinematic connection yaws, i.e. the continuous yaws of the attached movers
        (minus the yaw offset of the mover, see ``CouplableMagBots``). The kinematic yaw of a connection without a mover (e.g. a rail
        mount parked in a station) is held, i.e. a parked platform does not tilt. The c-rotations of the attached movers are controlled by
        a PID controller, whereas the c-rotation actuators of all other movers are set to zero.

        If a mover is attached at runtime (``attach_mover()``), its continuous yaw and its set yaw are aligned with the kinematic
        connection yaw by multiples of 2*pi, i.e. the mover set yaw can be specified as wrapped angle until the mover is attached, but must
        be continuous afterwards (e.g. as returned by ``platformSetPose2MoverSetPose``).

        All input arrays use environment mover indices: row i belongs to mover i, including free movers. Here, ``num_movers`` is the
        total number of movers in the environment. With exactly two movers per platform and no additional movers,
        ``num_movers = num_magbots*2``, giving the shapes ``(num_magbots*2,6)`` and ``(num_magbots*2,7)`` below.

        :param model: mjModel of the MuJoCo environment
        :param data: mjData of the MuJoCo environment
        :param mover_poses_d: the desired mover poses (rotation specified as Euler angles (xyz) in rad), [idx_mover,:]: pose of mover
            idx_mover. Only the poses of the attached movers are used. Shape: (num_movers,6)
        :param current_mover_qpos: the current qpos of all movers (rotation specified as quaternion [w,x,y,z]). Shape: (num_movers,7)
        :param current_mover_qvels: the current qvel of all movers. Shape: (num_movers,6)
        """
        if not hasattr(self, 'platform_ab_actuator_ids'):
            self._update_cached_actuator_ids(model)
        if len(mover_poses_d.shape) > 2:
            mover_poses_d = mover_poses_d.reshape((-1, 6))

        # kinematic connection yaws, connection order [a, b]
        _, xy_connections = self._update_connection_yaws(data=data, mover_poses_d=mover_poses_d, current_mover_qpos=current_mover_qpos)
        assert self.connection_yaws is not None

        # platform rotations
        c = self.platform_c_unwrapper.update_from_angle(self._get_magbot_c_rotations(xy_connections))
        a = self.gear_ratio_mover2platform_a * (c - self.connection_yaws[:, 0])
        b = self.gear_ratio_mover2platform_b * (c - self.connection_yaws[:, 1])

        data.ctrl[self.platform_ab_actuator_ids[:, 0]] = -a  # Joint x-axis points opposite to platform x-axis
        data.ctrl[self.platform_ab_actuator_ids[:, 1]] = -b  # Joint y-axis points opposite to platform y-axis

        # set mover c pose (attached movers), the c-rotations of all other movers are not controlled by the MagBot
        self._control_attached_mover_yaws(data=data, mover_poses_d=mover_poses_d, current_mover_qvels=current_mover_qvels)

    def generate_magbot_xml_strings(
        self, initial_pos_xyz_mover_b: np.ndarray, custom_model_xml_strings: dict | None, initial_yaw: np.ndarray | None = None
    ) -> dict:
        """Generate the MuJoCo XML strings for all 6D-Platform MagBots and add them to the ``custom_model_xml_strings``-dict. The MagBots
        are generated in their default configuration, i.e. the distance between the movers is ``DEFAULT_MOVER_DIST`` and the mover
        rotations are equal to the platform c-rotation.

        :param initial_pos_xyz_mover_b: the initial x,y,z-positions for all movers that control the b rotation of the platforms.
            Shape: (num_magbots,3)
        :param custom_model_xml_strings: the current ``custom_model_xml_strings``-dict which is modified by this method
        :param initial_yaw: the initial c-rotation of the platforms [rad], i.e. the direction from mover a to mover b, defaults to None
            (no rotation, i.e. mover a is located at -x of mover b). Shape: (num_magbots,)
            Nonzero angles are only allowed without initial mover assignments (dynamic mode), e.g. for a rotated station start.
            Initially coupled MagBots require exactly zero angles; full turns such as 2*pi are rejected as well.
        :return: the modified ``custom_model_xml_strings``-dict
        :raises ValueError: if any initial yaw is nonzero while movers are assigned at initialization. The XML dictionary is not modified.
        """
        assert initial_pos_xyz_mover_b.shape == (self.num_magbots, 3)
        if initial_yaw is None:
            initial_yaw = np.zeros(self.num_magbots)
        assert initial_yaw.shape == (self.num_magbots,)
        if not self.dynamic_mover_coupling and np.any(initial_yaw != 0.0):
            raise ValueError('initial_yaw must be zero for initially coupled MagBots; nonzero angles require dynamic mover coupling.')

        if custom_model_xml_strings is None:
            custom_model_xml_strings = {}

        # rail mount meshes are visual-only if the station collision proxies are used
        contact_attr = ' contype="0" conaffinity="0"' if self.station_proxies is not None else ''

        # mover adapters of all movers that can carry a rail mount
        self._add_mover_adapters_xml(custom_model_xml_strings)

        def rail_mount_proxy(idx_c: int, idx_magbot: int) -> str:
            """Return the XML string of the rail mount collision proxy (empty if no station collision proxies are used)."""
            if self.station_proxies is None:
                return ''
            # both rail mount body frames follow the convention of the proxies (flat side at -x), i.e. no mirroring
            return '\n' + self.station_proxies.rail_mount_proxy_xml_str(body_name=f'rail_mount_{idx_c}_{idx_magbot}_proxy', mirror_x=False)

        for idx_magbot in range(0, self.num_magbots):
            # assets
            if idx_magbot == 0:
                platform_assets_list = [
                    '\n\t\t<!-- assets 6D-Platform MagBot -->',
                    '\t\t<mesh name="mover_adapter" file="./magbots/6D_platform_XPlanar_APM4330/Mover_Adapter.stl" scale="1 1 1" />',
                    '\t\t<mesh name="rail_mount_mesh_a" file="./magbots/6D_platform_XPlanar_APM4330/rail_mount_a.stl" scale="1 1 1" />',
                    '\t\t<mesh name="rail_mount_mesh_b" file="./magbots/6D_platform_XPlanar_APM4330/rail_mount_b.stl" scale="1 1 1" />',
                    '\t\t<mesh name="rotation_plate_mesh" file="./magbots/6D_platform_XPlanar_APM4330/rotation_plate.stl" scale="1 1 1" />',
                    '\t\t<mesh name="solid_connection" file="./magbots/6D_platform_XPlanar_APM4330/solid_connection.stl" scale="1 1 1" />',
                    '\t\t<mesh name="connection_mid_1_mesh" file="./magbots/6D_platform_XPlanar_APM4330/mid_connection.stl" '
                    'scale="1 1 1"/>',
                    '\t\t<mesh name="platform_bottom_mesh" file="./magbots/6D_platform_XPlanar_APM4330/platform_bottom.stl" '
                    'scale="1 1 1" />',
                    '\t\t<mesh name="platform_top_mesh" file="./magbots/6D_platform_XPlanar_APM4330/platform_top.stl" scale="1 1 1" />',
                    '\t\t<mesh name="ball_stud_mesh" file="./magbots/6D_platform_XPlanar_APM4330/ball_stud.stl" scale="1 1 1" />',
                    '\t\t<mesh name="ball_socket_mesh" file="./magbots/6D_platform_XPlanar_APM4330/ball_socket.stl" scale="1 1 1" />',
                    '\t\t<mesh name="flange_coupling_mesh" file="./magbots/6D_platform_XPlanar_APM4330/flange_coupling_M6.stl" '
                    'scale="1 1 1"/>',
                    '\t\t<mesh name="ball_stud_m4_mesh" file="./magbots/6D_platform_XPlanar_APM4330/ball_stud_M4.stl" scale="1 1 1" />',
                    '\t\t<mesh name="linear_coupling_mesh" file="./magbots/6D_platform_XPlanar_APM4330/linear_coupling_M4.stl" '
                    'scale="1 1 1" />',
                    '\t\t<mesh name="toothed_rack_mesh" file="./magbots/6D_platform_XPlanar_APM4330/toothed_rack.stl" scale="1 1 1" />',
                    '\t\t<mesh name="bevel_gear_mesh" file="./magbots/6D_platform_XPlanar_APM4330/bevel_gear.stl" scale="1 1 1" />',
                    '\t\t<mesh name="spur_gear_mesh" file="./magbots/6D_platform_XPlanar_APM4330/spur_gear.stl" scale="1 1 1" />',
                    '\t\t<mesh name="gliding_bearing_mesh" file="./magbots/6D_platform_XPlanar_APM4330/gliding_bearing_toothed_rack.stl" '
                    'scale="1 1 1" />',
                    '\t\t<mesh name="GT2_Pulley_mesh" file="./magbots/6D_platform_XPlanar_APM4330/GT2_pulley.stl" scale="1 1 1"/>',
                    '\t\t<mesh name="shaft_5mm_short_mesh" file="./magbots/6D_platform_XPlanar_APM4330/shaft_5mm_short.stl" '
                    'scale="1 1 1"/>',
                    '\t\t<mesh name="shaft_5mm_long_mesh" file="./magbots/6D_platform_XPlanar_APM4330/shaft_5mm_long.stl" scale="1 1 1" />',
                    '\t\t<mesh name="toothed_belt_short_mesh" file="./magbots/6D_platform_XPlanar_APM4330/toothed_belt_short.stl" '
                    'scale="1 1 1" />',
                    '\t\t<mesh name="toothed_belt_long_mesh" file="./magbots/6D_platform_XPlanar_APM4330/toothed_belt_long.stl" '
                    'scale="1 1 1" />',
                ]
                if self.station_proxies is not None:
                    platform_assets_list.append(self.station_proxies.assets_xml_str())
                platform_assets_xml_str = '\n'.join(platform_assets_list)
                custom_assets_xml_str = custom_model_xml_strings.get('custom_assets_xml_str', None)
                if custom_assets_xml_str is not None:
                    custom_assets_xml_str += platform_assets_xml_str
                else:
                    custom_assets_xml_str = platform_assets_xml_str
                custom_model_xml_strings['custom_assets_xml_str'] = custom_assets_xml_str

            # platform magbot
            platform_magbot_list = [
                f'\n\t\t<!-- 6D-Platform MagBot {idx_magbot} -->',
                f'\t\t<body name="6D_platform_magbot_{idx_magbot}" pos="{initial_pos_xyz_mover_b[idx_magbot, 0]} '
                f'{initial_pos_xyz_mover_b[idx_magbot, 1]} {initial_pos_xyz_mover_b[idx_magbot, 2] + 0.012}" gravcomp="1" '
                f'euler="0 0 {initial_yaw[idx_magbot] + np.pi:.7f}">',
                '\t\t\t<inertial mass="0.001" diaginertia="1e-6 1e-6 1e-6" pos="0 0 0"/>',
                f'\t\t\t<joint name="platform_x_{idx_magbot}" type="slide" axis="1 0 0"/>',
                f'\t\t\t<joint name="platform_y_{idx_magbot}" type="slide" axis="0 1 0"/>',
                f'\t\t\t<joint name="platform_yaw_{idx_magbot}" type="hinge" axis="0 0 1"/>',
                '\t\t\t<!-- connection 1 (mover b) -->',
                f'\t\t\t<body name="rail_mount_1_{idx_magbot}" pos="0.0 0.0 0.0" gravcomp="1">',
                f'\t\t\t\t<joint name="rail_mount_1_joint_{idx_magbot}" type="slide" axis="0 -1 0" damping="0.1"/>',
                f'\t\t\t\t<joint name="rail_mount_1_joint_yaw_{idx_magbot}" type="hinge" axis="0 0 1"/>',
                f'\t\t\t\t<geom name="rail_mount_geom_1_{idx_magbot}" type="mesh" mesh="rail_mount_mesh_a" mass="0.5" pos="0 0 0" '
                f'euler="0 0 -1.5708" material="black"{contact_attr}/>',
                '\t\t\t\t' + self._rail_mount_site_xml_str(idx_c=1, idx_magbot=idx_magbot) + rail_mount_proxy(1, idx_magbot),
                f'\t\t\t\t<body name="bevel_gear_A_0_{idx_magbot}" pos="0.0 0.0 0.038" gravcomp="1" euler="0 0 -1.5708">',
                f'\t\t\t\t\t<geom name="bevel_gear_A_0_geom_{idx_magbot}" type="mesh" mesh="bevel_gear_mesh" mass="0.01" pos="0 0 0" '
                'material="off_white"/>',
                '\t\t\t\t</body>',
                f'\t\t\t\t<body name="rotation_plate_0_{idx_magbot}" pos="0.0 0.0 0.03" gravcomp="1">',
                f'\t\t\t\t\t<joint name="rotation_plate_0_joint_{idx_magbot}" type="hinge" axis="0 0 1" pos="0 0 0" damping="0" />',
                f'\t\t\t\t\t<geom name="rotation_plate_geom_0_{idx_magbot}" type="mesh" mesh="rotation_plate_mesh" mass="0.01" pos="0 0 0" '
                'material="black"/>',
                f'\t\t\t\t\t<body name="shaft_B_0_{idx_magbot}" pos="0.0 0.0475 0.0269" gravcomp="1" euler="1.5708 0 0">',
                f'\t\t\t\t\t\t<geom name="shaft_B_0_geom_{idx_magbot}" type="mesh" mesh="shaft_5mm_short_mesh" mass="0.01" pos="0 0 0" '
                'material="gray"/>',
                f'\t\t\t\t\t\t<body name="bevel_gear_A_1_{idx_magbot}" pos="0.0 0.0 0.0659" gravcomp="1" euler="3.1416 0 0">',
                f'\t\t\t\t\t\t\t<geom name="bevel_gear_A_1_geom_{idx_magbot}" type="mesh" mesh="bevel_gear_mesh" mass="0.01" pos="0 0 0" '
                'material="off_white"/>',
                '\t\t\t\t\t\t</body>',
                f'\t\t\t\t\t\t<body name="gt2_pulley_B_0_{idx_magbot}" pos="0.0 0.0 0.039" gravcomp="1" euler="3.1416 0 0">',
                f'\t\t\t\t\t\t\t<geom name="gt2_pulley_B_0_geom_{idx_magbot}" type="mesh" mesh="GT2_Pulley_mesh" mass="0.01" pos="0 0 0" '
                'material="gray"/>',
                f'\t\t\t\t\t\t\t<body name="toothed_belt_long_B_{idx_magbot}" pos="0.0 0.0 0.011" gravcomp="1" '
                'euler="1.5708 0.7854 1.5708">',
                f'\t\t\t\t\t\t\t\t<joint name="toothed_belt_long_B_joint_{idx_magbot}" type="hinge" axis="1 0 0" pos="0 0 0.0" '
                'damping="0"/>',
                f'\t\t\t\t\t\t\t\t<geom name="toothed_belt_long_B_geom_{idx_magbot}" type="mesh" mesh="toothed_belt_long_mesh" '
                'mass="0.01" pos="0 0 0" material="black"/>',
                '\t\t\t\t\t\t\t</body>',
                '\t\t\t\t\t\t</body>',
                '\t\t\t\t\t</body>',
                f'\t\t\t\t\t<body name="solid_connection_0_{idx_magbot}" pos="0.075154 0.0 0.082154" gravcomp="1" euler="0 -0.7854 0">',
                f'\t\t\t\t\t\t<joint name="solid_connection_0_joint_{idx_magbot}" type="hinge" axis="0 1 0" pos="-0.078 0 0" damping="0" ',
                'range="-0.3 0.6109"/>',
                f'\t\t\t\t\t\t<geom name="solid_connection_0_geom_{idx_magbot}" type="mesh" mesh="solid_connection" mass="0.01" pos="0 0 0"'
                ' material="green"/>',
                '\t\t\t\t\t</body>',
                f'\t\t\t\t\t<body name="second_connection_0_{idx_magbot}" pos="0.105154 0.0 0.082154" gravcomp="1" euler="0 -0.7854 0">',
                f'\t\t\t\t\t\t<joint name="second_connection_0_joint_{idx_magbot}" type="hinge" axis="0 1 0" pos="-0.078 0 0" damping="0" ',
                ' range="-0.3 0.6109"/>',
                f'\t\t\t\t\t\t<geom name="second_connection_0_geom_{idx_magbot}" type="mesh" mesh="connection_mid_1_mesh" mass="0.01" '
                'pos="0 0 0" material="green"/>',
                f'\t\t\t\t\t\t<body name="platform_bottom_{idx_magbot}" pos="0.10699 0 -0.02903" gravcomp="1" euler="0 0.7854 0">',
                f'\t\t\t\t\t\t\t<joint name="connection_0_{idx_magbot}" type="hinge" axis="0 1 0" pos="-0.041 0.05123 0" damping="0"/>',
                f'\t\t\t\t\t\t\t<geom name="platform_bottom_geom_{idx_magbot}" type="mesh" mesh="platform_bottom_mesh" mass="0.01" '
                'pos="0 0 0" material="black" />',
                f'\t\t\t\t\t\t\t<site name="pb_hinge_p_{idx_magbot}" pos="0.071 0.05123 0.0" size="0.001" type="sphere"/>',
                f'\t\t\t\t\t\t\t<site name="pb_hinge_m_{idx_magbot}" pos="0.071 -0.05123 0.0" size="0.001" type="sphere"/>',
                f'\t\t\t\t\t\t\t<body name="shaft_B_1_{idx_magbot}" pos="-0.08988 0.0475 0.0" gravcomp="1" euler="1.5708 0 0">',
                f'\t\t\t\t\t\t\t\t<geom name="shaft_B_1_geom_{idx_magbot}" type="mesh" mesh="shaft_5mm_short_mesh" mass="0.01" pos="0 0 0" '
                'material="gray"/>',
                f'\t\t\t\t\t\t\t\t<body name="gt2_pulley_B_1_{idx_magbot}" pos="0.0 0.0 0.039" gravcomp="1" euler="3.1416 0 0">',
                f'\t\t\t\t\t\t\t\t\t<geom name="gt2_pulley_B_1_geom_{idx_magbot}" type="mesh" mesh="GT2_Pulley_mesh" mass="0.01" '
                'pos="0 0 0" material="gray"/>',
                '\t\t\t\t\t\t\t\t</body>',
                f'\t\t\t\t\t\t\t\t<body name="spur_gear_B_{idx_magbot}" pos="0 0 0.0475" gravcomp="1" euler="0 -1.5708 0">',
                f'\t\t\t\t\t\t\t\t\t<geom name="spur_gear_B_geom_{idx_magbot}" type="mesh" mesh="spur_gear_mesh" mass="0.01" pos="0 0 0" '
                'material="off_white"/>',
                '\t\t\t\t\t\t\t\t</body>',
                '\t\t\t\t\t\t\t</body>',
                f'\t\t\t\t\t\t\t<body name="shaft_A_1_{idx_magbot}" pos="0.08988 0.0475 0.0" gravcomp="1" euler="1.5708 0 0">',
                f'\t\t\t\t\t\t\t\t<geom name="shaft_A_1_geom_{idx_magbot}" type="mesh" mesh="shaft_5mm_short_mesh" mass="0.01" pos="0 0 0" '
                'material="gray"/>',
                f'\t\t\t\t\t\t\t\t<body name="gt2_pulley_A_1_{idx_magbot}" pos="0.0 0.0 0.056" gravcomp="1" euler="0 0 0">',
                f'\t\t\t\t\t\t\t\t\t<geom name="gt2_pulley_A_1_geom_{idx_magbot}" type="mesh" mesh="GT2_Pulley_mesh" mass="0.01" '
                'pos="0 0 0" material="gray"/>',
                '\t\t\t\t\t\t\t\t</body>',
                f'\t\t\t\t\t\t\t\t<body name="gt2_pulley_A_2_{idx_magbot}" pos="0.0 0.0 0.040" gravcomp="1" euler="3.1416 0 0">',
                f'\t\t\t\t\t\t\t\t\t<geom name="gt2_pulley_A_2_geom_{idx_magbot}" type="mesh" mesh="GT2_Pulley_mesh" mass="0.01" '
                'pos="0 0 0" material="gray"/>',
                f'\t\t\t\t\t\t\t\t\t<body name="toothed_belt_short_A_{idx_magbot}" pos="0.0 0.0 0.011" gravcomp="1" euler="0 -1.5708 0">',
                f'\t\t\t\t\t\t\t\t\t\t<geom name="toothed_belt_short_A_geom_{idx_magbot}" type="mesh" mesh="toothed_belt_short_mesh" '
                'mass="0.01" pos="0 0 0" material="black"/>',
                '\t\t\t\t\t\t\t\t\t</body>',
                '\t\t\t\t\t\t\t\t</body>',
                '\t\t\t\t\t\t\t</body>',
                f'\t\t\t\t\t\t\t<body name="shaft_A_2_{idx_magbot}" pos="0.01508 0.105 0.0" gravcomp="1" euler="1.5708 0 0">',
                f'\t\t\t\t\t\t\t\t<geom name="shaft_A_2_geom_{idx_magbot}" type="mesh" mesh="shaft_5mm_long_mesh" mass="0.01" pos="0 0 0" '
                'material="gray"/>',
                f'\t\t\t\t\t\t\t\t<body name="gt2_pulley_A_3_{idx_magbot}" pos="0.0 0.0 0.0975" gravcomp="1" euler="3.1416 0 0">',
                f'\t\t\t\t\t\t\t\t\t<geom name="gt2_pulley_A_3_geom_{idx_magbot}" type="mesh" mesh="GT2_Pulley_mesh" mass="0.01" '
                'pos="0 0 0" material="gray"/>',
                '\t\t\t\t\t\t\t\t</body>',
                f'\t\t\t\t\t\t\t\t<body name="spur_gear_A_{idx_magbot}" pos="0 0 0.027" gravcomp="1" euler="0 -1.5708 0">',
                f'\t\t\t\t\t\t\t\t\t<geom name="spur_gear_A_geom_{idx_magbot}" type="mesh" mesh="spur_gear_mesh" mass="0.01" pos="0 0 0" '
                'material="off_white"/>',
                '\t\t\t\t\t\t\t\t</body>',
                '\t\t\t\t\t\t\t</body>',
                f'\t\t\t\t\t\t\t<body name="gliding_bearing_rack_A_{idx_magbot}" pos="0.002 0.077 -0.0333" gravcomp="1">',
                f'\t\t\t\t\t\t\t\t<geom name="gliding_bearing_rack_A_geom_{idx_magbot}" type="mesh" mesh="gliding_bearing_mesh" mass="0.01"'
                ' pos="0 0 0" material="green"/>',
                '\t\t\t\t\t\t\t</body>',
                f'\t\t\t\t\t\t\t<body name="toothed_rack_A_rot_{idx_magbot}" pos="0.0012 0.0772 0.0433" gravcomp="1" euler="0 0 -1.5708">',
                f'\t\t\t\t\t\t\t\t<joint name="toothed_rack_A_rot_joint_{idx_magbot}" type="slide" axis="0 0 1" pos="0 0 0" damping="0.1" ',
                'limited="true" range="-0.022 0.02818"/>',
                f'\t\t\t\t\t\t\t\t<geom name="toothed_rack_A_rot_geom_{idx_magbot}" type="mesh" mesh="toothed_rack_mesh" mass="0.01" '
                'pos="0 0 0" material="off_white"/>',
                f'\t\t\t\t\t\t\t\t<body name="ball_stud_A_rot_{idx_magbot}" pos="0.0 0.0 -0.006" gravcomp="1">',
                f'\t\t\t\t\t\t\t\t\t<geom name="ball_stud_A_rot_geom_{idx_magbot}" type="mesh" mesh="ball_stud_m4_mesh" mass="0.01" '
                'pos="0 0 0" material="gray"/>',
                f'\t\t\t\t\t\t\t\t\t<site name="A_ball_site_{idx_magbot}" pos="0 0 0.014" size="0.001" type="sphere"/>',
                '\t\t\t\t\t\t\t\t</body>',
                '\t\t\t\t\t\t\t</body>',
                f'\t\t\t\t\t\t\t<body name="gliding_bearing_rack_B_{idx_magbot}" pos="-0.075 0.001 -0.0333" gravcomp="1" '
                'euler="0 0 3.1416">',
                f'\t\t\t\t\t\t\t\t<geom name="gliding_bearing_rack_B_geom_{idx_magbot}" type="mesh" mesh="gliding_bearing_mesh" mass="0.01"'
                ' pos="0 0 0" material="green"/>',
                '\t\t\t\t\t\t\t</body>',
                f'\t\t\t\t\t\t\t<body name="toothed_rack_B_rot_{idx_magbot}" pos="-0.0745 0.0008 0.0433" gravcomp="1" euler="0 0 1.5708">',
                f'\t\t\t\t\t\t\t\t<joint name="toothed_rack_B_rot_joint_{idx_magbot}" type="slide" axis="0 0 1" pos="0 0 0" damping="0.1" ',
                'limited="true" range="-0.022 0.02818"/>',
                f'\t\t\t\t\t\t\t\t<geom name="toothed_rack_B_rot_geom_{idx_magbot}" type="mesh" mesh="toothed_rack_mesh" mass="0.01" '
                'pos="0 0 0" material="off_white"/>',
                f'\t\t\t\t\t\t\t\t<body name="ball_stud_B_rot_{idx_magbot}" pos="0.0 0.0 -0.006" gravcomp="1">',
                f'\t\t\t\t\t\t\t\t\t<geom name="ball_stud_B_rot_geom_{idx_magbot}" type="mesh" mesh="ball_stud_m4_mesh" mass="0.01" '
                'pos="0 0 0" material="gray"/>',
                f'\t\t\t\t\t\t\t\t\t<site name="B_ball_site_{idx_magbot}" pos="0 0 0.014" size="0.001" type="sphere"/>',
                '\t\t\t\t\t\t\t\t</body>',
                '\t\t\t\t\t\t\t</body>',
                f'\t\t\t\t\t\t\t<body name="flange_coupling_{idx_magbot}" pos="0.0 0.0 0.017" gravcomp="1">',
                f'\t\t\t\t\t\t\t\t<geom name="flange_coupling_geom_{idx_magbot}" type="mesh" mesh="flange_coupling_mesh" mass="0.01" '
                'pos="0 0 0" material="gray"/>',
                f'\t\t\t\t\t\t\t\t<body name="ball_stud_{idx_magbot}" pos="0.0 0.0 0.005" gravcomp="1">',
                f'\t\t\t\t\t\t\t\t\t<geom name="ball_stud_geom_{idx_magbot}" type="mesh" mesh="ball_stud_mesh" mass="0.01" pos="0 0 0" '
                'material="gray"/>',
                f'\t\t\t\t\t\t\t\t\t<body name="ball_socket_{idx_magbot}" pos="0.0 0.0 0.0215" gravcomp="1">',
                f'\t\t\t\t\t\t\t\t\t\t<joint name="ball_socket_joint_{idx_magbot}" type="ball" pos="0 0 0" damping="0.0" '
                'solimplimit="0.95 1 0.001" solreflimit="0.001 5"/>',
                f'\t\t\t\t\t\t\t\t\t\t<geom name="ball_socket_geom_{idx_magbot}" type="mesh" mesh="ball_socket_mesh" mass="0.01" '
                'pos="0 0 0" material="black"/>',
                f'\t\t\t\t\t\t\t\t\t\t<body name="platform_top_{idx_magbot}" pos="0.0 0.0 0.0075" gravcomp="1" euler="0 0 1.5708">',
                f'\t\t\t\t\t\t\t\t\t\t\t<geom name="platform_top_geom_{idx_magbot}" type="mesh" mesh="platform_top_mesh" mass="0.01" '
                'pos="0 0 0" material="black"/>',
                f'\t\t\t\t\t\t\t\t\t\t\t<site name="platform_pose_site_{idx_magbot}" pos="0 0 0.004" euler="0 0 1.5708" size="0.001" '
                'type="sphere" rgba="1 0 0 0"/>',
                f'\t\t\t\t\t\t\t\t\t\t\t<body name="guide_A_{idx_magbot}" pos="0 0 0">',
                f'\t\t\t\t\t\t\t\t\t\t\t\t<joint name="linear_coupling_A_slide_{idx_magbot}" type="slide" axis="1 0 0" damping="0.1" ',
                'range="-0.0045 0.0045"/>',
                f'\t\t\t\t\t\t\t\t\t\t\t\t<body name="linear_coupling_A_{idx_magbot}" pos="0.077 -0.001 -0.004" euler="0 0 1.5708" '
                'gravcomp="1">',
                f'\t\t\t\t\t\t\t\t\t\t\t\t\t<geom name="linear_coupling_A_geom_{idx_magbot}" type="mesh" mesh="linear_coupling_mesh" '
                'mass="0.01" material="black"/>',
                f'\t\t\t\t\t\t\t\t\t\t\t\t\t<site name="A_socket_site_{idx_magbot}" pos="0 0 0.002" size="0.001" type="sphere"/>',
                '\t\t\t\t\t\t\t\t\t\t\t\t</body>',
                '\t\t\t\t\t\t\t\t\t\t\t</body>',
                f'\t\t\t\t\t\t\t\t\t\t\t<body name="guide_B_{idx_magbot}" pos="0 0 0">',
                f'\t\t\t\t\t\t\t\t\t\t\t\t<joint name="linear_coupling_B_slide_{idx_magbot}" type="slide" axis="0 1 0" damping="0.1" ',
                'range="-0.0045 0.0045"/>',
                f'\t\t\t\t\t\t\t\t\t\t\t\t<body name="linear_coupling_B_{idx_magbot}" pos="0.0008 0.0748 -0.004" euler="0 0 0" '
                'gravcomp="1">',
                f'\t\t\t\t\t\t\t\t\t\t\t\t\t<geom name="linear_coupling_B_geom_{idx_magbot}" type="mesh" mesh="linear_coupling_mesh" '
                'mass="0.01" material="black"/>',
                f'\t\t\t\t\t\t\t\t\t\t\t\t\t<site name="B_socket_site_{idx_magbot}" pos="0 0 0.002" size="0.001" type="sphere"/>',
                '\t\t\t\t\t\t\t\t\t\t\t\t</body>',
                '\t\t\t\t\t\t\t\t\t\t\t</body>',
                '\t\t\t\t\t\t\t\t\t\t</body>',
                '\t\t\t\t\t\t\t\t\t</body>',
                '\t\t\t\t\t\t\t\t</body>',
                '\t\t\t\t\t\t\t</body>',
                '\t\t\t\t\t\t</body>',
                '\t\t\t\t\t</body>',
                '\t\t\t\t</body>',
                '\t\t\t</body>',
                '\t\t\t<!-- connection 0 (mover a) -->',
                f'\t\t\t<body name="rail_mount_0_{idx_magbot}" pos="{self.DEFAULT_MOVER_DIST} 0.0 0.0" gravcomp="1" euler="0 0 3.1416">',
                f'\t\t\t\t<joint name="rail_mount_0_joint_{idx_magbot}" type="slide" axis="1 0 0" damping="0.1"/>',
                f'\t\t\t\t<joint name="rail_mount_0_joint_yaw_{idx_magbot}" type="hinge" axis="0 0 1"/>',
                f'\t\t\t\t<geom name="rail_mount_geom_0_{idx_magbot}" type="mesh" mesh="rail_mount_mesh_b" mass="0.5" pos="0 0 0" '
                f'material="black"{contact_attr}/>',
                '\t\t\t\t' + self._rail_mount_site_xml_str(idx_c=0, idx_magbot=idx_magbot) + rail_mount_proxy(0, idx_magbot),
                f'\t\t\t\t<body name="bevel_gear_B_0_{idx_magbot}" pos="0.0 0.0 0.038" gravcomp="1" euler="0 0 0">',
                f'\t\t\t\t\t<geom name="bevel_gear_B_0_geom_{idx_magbot}" type="mesh" mesh="bevel_gear_mesh" mass="0.01" pos="0 0 0" '
                'material="off_white"/>',
                '\t\t\t\t</body>',
                f'\t\t\t\t<body name="rotation_plate_1_{idx_magbot}" pos="0.0 0.0 0.03" gravcomp="1">',
                f'\t\t\t\t\t<joint name="rotation_plate_1_joint_{idx_magbot}" type="hinge" axis="0 0 1" pos="0 0 0" damping="0" />',
                f'\t\t\t\t\t<geom name="rotation_plate_geom_1_{idx_magbot}" type="mesh" mesh="rotation_plate_mesh" mass="0.01" pos="0 0 0" '
                'material="black"/>',
                f'\t\t\t\t\t<body name="shaft_A_0_{idx_magbot}" pos="0.0 0.0475 0.0269" gravcomp="1" euler="1.5708 0 0">',
                f'\t\t\t\t\t\t<geom name="shaft_A_0_geom_{idx_magbot}" type="mesh" mesh="shaft_5mm_short_mesh" mass="0.01" pos="0 0 0" '
                'material="gray"/>',
                f'\t\t\t\t\t\t<body name="bevel_gear_B_1_{idx_magbot}" pos="0.0 0.0 0.0659" gravcomp="1" euler="3.1416 0 0">',
                f'\t\t\t\t\t\t\t<geom name="bevel_gear_B_1_geom_{idx_magbot}" type="mesh" mesh="bevel_gear_mesh" mass="0.01" pos="0 0 0" '
                'material="off_white"/>',
                '\t\t\t\t\t\t</body>',
                f'\t\t\t\t\t\t<body name="gt2_pulley_A_0_{idx_magbot}" pos="0.0 0.0 0.039" gravcomp="1" euler="3.1416 0 0">',
                f'\t\t\t\t\t\t\t<geom name="gt2_pulley_A_0_geom_{idx_magbot}" type="mesh" mesh="GT2_Pulley_mesh" mass="0.01" pos="0 0 0" '
                'material="gray"/>',
                f'\t\t\t\t\t\t\t<body name="toothed_belt_long_A_{idx_magbot}" pos="0.0 0.0 0.011" gravcomp="1" '
                'euler="1.5708 0.7854 1.5708">',
                f'\t\t\t\t\t\t\t\t<joint name="toothed_belt_long_A_joint_{idx_magbot}" type="hinge" axis="1 0 0" pos="0 0 0.0" '
                'damping="0"/>',
                f'\t\t\t\t\t\t\t\t<geom name="toothed_belt_long_A_geom_{idx_magbot}" type="mesh" mesh="toothed_belt_long_mesh" mass="0.01" '
                'pos="0 0 0" material="black"/>',
                '\t\t\t\t\t\t\t</body>',
                '\t\t\t\t\t\t</body>',
                '\t\t\t\t\t</body>',
                f'\t\t\t\t\t<body name="solid_connection_1_{idx_magbot}" pos="0.075154 0.0 0.082154" gravcomp="1" euler="0 -0.7854 0">',
                f'\t\t\t\t\t\t<joint name="solid_connection_1_joint_{idx_magbot}" type="hinge" axis="0 1 0" pos="-0.078 0 0" damping="0" ',
                'range="-0.3 0.6109"/>',
                f'\t\t\t\t\t\t<geom name="solid_connection_geom_1_1_{idx_magbot}" type="mesh" mesh="solid_connection" mass="0.01" '
                'pos="0 0 0" material="green"/>',
                f'\t\t\t\t\t\t<site name="sc1_hinge_p_{idx_magbot}" pos="0.078 -0.05123 0" size="0.001" type="sphere"/>',
                f'\t\t\t\t\t\t<site name="sc1_hinge_m_{idx_magbot}" pos="0.078 0.05123 0" size="0.001" type="sphere"/>',
                '\t\t\t\t\t</body>',
                f'\t\t\t\t\t<body name="second_connection_1_{idx_magbot}" pos="0.105154 0.0 0.082154" gravcomp="1" euler="0 -0.7854 0">',
                f'\t\t\t\t\t\t<joint name="second_connection_1_joint_{idx_magbot}" type="hinge" axis="0 1 0" pos="-0.078 0 0" damping="0" ',
                ' range="-0.3 0.6109"/>',
                f'\t\t\t\t\t\t<geom name="second_connection_1_geom_{idx_magbot}" type="mesh" mesh="connection_mid_1_mesh" mass="0.01" '
                'pos="0 0 0" material="green"/>',
                '\t\t\t\t\t</body>',
                '\t\t\t\t</body>',
                '\t\t\t</body>',
                '\t\t</body>',
            ]
            platform_magbot_xml_str = '\n'.join(platform_magbot_list)
            custom_worldbody_xml_str = custom_model_xml_strings.get('custom_worldbody_xml_str', None)
            if custom_worldbody_xml_str is not None:
                custom_worldbody_xml_str += platform_magbot_xml_str
            else:
                custom_worldbody_xml_str = platform_magbot_xml_str
            custom_model_xml_strings['custom_worldbody_xml_str'] = custom_worldbody_xml_str

            # contacts
            platform_contact_list = [
                f'\n\t\t<!-- contacts 6D-Platform MagBot {idx_magbot}  -->',
                f'\t\t<exclude body1="platform_bottom_{idx_magbot}" body2="solid_connection_0_{idx_magbot}"/>',
                f'\t\t<exclude body1="platform_bottom_{idx_magbot}" body2="second_connection_0_{idx_magbot}"/>',
                f'\t\t<exclude body1="platform_bottom_{idx_magbot}" body2="solid_connection_1_{idx_magbot}"/>',
                f'\t\t<exclude body1="second_connection_1_{idx_magbot}" body2="platform_bottom_{idx_magbot}"/>',
                f'\t\t<exclude body1="rotation_plate_0_{idx_magbot}" body2="second_connection_0_{idx_magbot}"/>',
                # rail mounts and the mover adapters of all movers that can carry them
                *self._mover_exclude_xml_lines(idx_magbot=idx_magbot),
                f'\t\t<exclude body1="second_connection_0_{idx_magbot}" body2="toothed_rack_B_rot_{idx_magbot}"/>',
                f'\t\t<exclude body1="solid_connection_0_{idx_magbot}" body2="toothed_rack_B_rot_{idx_magbot}"/>',
                f'\t\t<exclude body1="linear_coupling_A_{idx_magbot}" body2="ball_stud_A_rot_{idx_magbot}"/>',
                f'\t\t<exclude body1="linear_coupling_B_{idx_magbot}" body2="ball_stud_B_rot_{idx_magbot}"/>',
                f'\t\t<exclude body1="gliding_bearing_rack_A_{idx_magbot}" body2="toothed_rack_A_rot_{idx_magbot}"/>',
                f'\t\t<exclude body1="gliding_bearing_rack_B_{idx_magbot}" body2="toothed_rack_B_rot_{idx_magbot}"/>',
                f'\t\t<exclude body1="second_connection_0_{idx_magbot}" body2="gliding_bearing_rack_B_{idx_magbot}"/>',
                f'\t\t<exclude body1="solid_connection_0_{idx_magbot}" body2="toothed_belt_long_B_{idx_magbot}"/>',
                f'\t\t<exclude body1="solid_connection_1_{idx_magbot}" body2="toothed_belt_long_A_{idx_magbot}"/>',
                f'\t\t<exclude body1="solid_connection_0_{idx_magbot}" body2="gliding_bearing_rack_B_{idx_magbot}"/>',
                f'\t\t<exclude body1="toothed_belt_long_B_{idx_magbot}" body2="gt2_pulley_B_1_{idx_magbot}"/>',
                f'\t\t<exclude body1="toothed_belt_long_B_{idx_magbot}" body2="shaft_B_1_{idx_magbot}"/>',
                f'\t\t<exclude body1="toothed_belt_long_B_{idx_magbot}" body2="platform_bottom_{idx_magbot}"/>',
                f'\t\t<exclude body1="toothed_belt_long_A_{idx_magbot}" body2="gt2_pulley_A_1_{idx_magbot}"/>',
                f'\t\t<exclude body1="toothed_belt_long_A_{idx_magbot}" body2="shaft_A_1_{idx_magbot}"/>',
                f'\t\t<exclude body1="toothed_belt_long_A_{idx_magbot}" body2="platform_bottom_{idx_magbot}"/>',
                f'\t\t<exclude body1="toothed_belt_short_A_{idx_magbot}" body2="gt2_pulley_A_3_{idx_magbot}"/>',
                f'\t\t<exclude body1="toothed_belt_short_A_{idx_magbot}" body2="shaft_A_2_{idx_magbot}"/>',
                f'\t\t<exclude body1="toothed_belt_short_A_{idx_magbot}" body2="platform_bottom_{idx_magbot}"/>',
                f'\t\t<exclude body1="toothed_belt_short_A_{idx_magbot}" body2="solid_connection_1_{idx_magbot}"/>',
                f'\t\t<exclude body1="spur_gear_B_{idx_magbot}" body2="solid_connection_0_{idx_magbot}"/>',
                f'\t\t<exclude body1="gt2_pulley_B_1_{idx_magbot}" body2="solid_connection_0_{idx_magbot}"/>',
                f'\t\t<exclude body1="gt2_pulley_A_1_{idx_magbot}" body2="solid_connection_1_{idx_magbot}"/>',
                f'\t\t<exclude body1="gt2_pulley_A_2_{idx_magbot}" body2="solid_connection_1_{idx_magbot}"/>',
                f'\t\t<exclude body1="rail_mount_1_{idx_magbot}" body2="rotation_plate_0_{idx_magbot}"/>',
                f'\t\t<exclude body1="rail_mount_1_{idx_magbot}" body2="bevel_gear_A_0_{idx_magbot}"/>',
                f'\t\t<exclude body1="rail_mount_0_{idx_magbot}" body2="rotation_plate_1_{idx_magbot}"/>',
                f'\t\t<exclude body1="rail_mount_0_{idx_magbot}" body2="bevel_gear_B_0_{idx_magbot}"/>',
            ]
            if self.station_proxies is not None:
                # the rail mount proxies are located directly below the rotation plates and bevel gears of the rail mounts
                for idx_c, (idx_plate, bevel_gear) in enumerate([(1, 'bevel_gear_B_0'), (0, 'bevel_gear_A_0')]):
                    platform_contact_list += [
                        f'\t\t<exclude body1="rail_mount_{idx_c}_{idx_magbot}_proxy" body2="rotation_plate_{idx_plate}_{idx_magbot}"/>',
                        f'\t\t<exclude body1="rail_mount_{idx_c}_{idx_magbot}_proxy" body2="{bevel_gear}_{idx_magbot}"/>',
                    ]
            platform_contact_xml_str = '\n'.join(platform_contact_list)
            custom_contact_xml_str = custom_model_xml_strings.get('custom_contact_xml_str', None)
            if custom_contact_xml_str is not None:
                custom_contact_xml_str += platform_contact_xml_str
            else:
                custom_contact_xml_str = platform_contact_xml_str
            custom_model_xml_strings['custom_contact_xml_str'] = custom_contact_xml_str

            # equality constraints
            equality_list = [
                '\n\t<equality>',
                f'\t\t<joint joint1="solid_connection_0_joint_{idx_magbot}" joint2="second_connection_0_joint_{idx_magbot}"/>',
                f'\t\t<joint joint1="solid_connection_0_joint_{idx_magbot}" joint2="solid_connection_1_joint_{idx_magbot}"/>',
                f'\t\t<joint joint1="second_connection_1_joint_{idx_magbot}" joint2="solid_connection_1_joint_{idx_magbot}"/>',
                f'\t\t<joint joint1="linear_coupling_A_slide_{idx_magbot}" joint2="toothed_rack_A_rot_joint_{idx_magbot}" '
                'polycoef="0 0.010"/>',
                f'\t\t<joint joint1="linear_coupling_B_slide_{idx_magbot}" joint2="toothed_rack_B_rot_joint_{idx_magbot}" '
                'polycoef="0 0.010"/>',
                f'\t\t<connect site1="A_socket_site_{idx_magbot}" site2="A_ball_site_{idx_magbot}"/>',
                f'\t\t<connect site1="B_socket_site_{idx_magbot}" site2="B_ball_site_{idx_magbot}"/>',
                f'\t\t<joint joint1="toothed_belt_long_B_joint_{idx_magbot}" joint2="solid_connection_0_joint_{idx_magbot}"/>',
                f'\t\t<joint joint1="toothed_belt_long_A_joint_{idx_magbot}" joint2="solid_connection_0_joint_{idx_magbot}"/>',
                f'\t\t<connect site1="pb_hinge_p_{idx_magbot}" site2="sc1_hinge_p_{idx_magbot}" solref="0.005 1" solimp="0.9 0.95 0.001"/>',
                f'\t\t<connect site1="pb_hinge_m_{idx_magbot}" site2="sc1_hinge_m_{idx_magbot}" solref="0.005 1" solimp="0.9 0.95 0.001"/>',
                # welds between the mover adapters and the rail mounts (switched by attach_mover() and detach_mover())
                *self._mover_weld_xml_lines(idx_magbot=idx_magbot),
                '\t</equality>',
            ]
            equality_xml_str = '\n'.join(equality_list)
            custom_outworldbody_xml_str = custom_model_xml_strings.get('custom_outworldbody_xml_str', None)
            if custom_outworldbody_xml_str is not None:
                custom_outworldbody_xml_str += equality_xml_str
            else:
                custom_outworldbody_xml_str = equality_xml_str
            custom_model_xml_strings['custom_outworldbody_xml_str'] = custom_outworldbody_xml_str

        return custom_model_xml_strings

    def _mover_adapter_xml_str(self, idx_mover: int, adapter_yaw: float) -> str:
        """Generate the XML string of the mover adapter (incl. the site of the mover c-rotation actuator), which is added to the mover
        body.

        :param idx_mover: the index of the mover
        :param adapter_yaw: the yaw of the adapter in the mover frame [rad]
        :return: the XML string
        """
        # mover adapter meshes are visual-only if the station collision proxies are used
        contact_attr = ' contype="0" conaffinity="0"' if self.station_proxies is not None else ''
        rail_rod = '' if self.station_proxies is None else '\n' + self.station_proxies.rail_rod_xml_str(body_name=f'm_{idx_mover}_rail_rod')
        lines = [
            f'\t\t\t<site name="site_m_{idx_mover}" pos="0 0 0"/>',
            f'\n\t\t\t<body name="m_{idx_mover}_rail" pos="0 0 0.006" gravcomp="1" euler="0 0 {adapter_yaw:.9f}">',
            f'\t\t\t\t<geom name="m_{idx_mover}_to_mount_geom" type="mesh" mesh="mover_adapter" mass="0.065" pos="0 0 0" '
            f'material="green"{contact_attr}/>',
            f'\t\t\t\t<site name="m_{idx_mover}_rail_site" pos="0 0 0" euler="0 0 {self.MOVER_RAIL_SITE_YAW:.9f}" size="0.001" '
            'type="sphere"/>' + rail_rod,
            '\t\t\t</body>',
        ]
        return '\n'.join(lines)

    def generate_actuator_xml_strings(self) -> str:
        """Generate MuJoCo XML strings for the c-rot actuators of the movers (all movers with a mover adapter) and the a,b-rot platform
        actuators of all 6D-Platform MagBots.

        :return: the MuJoCo XML actuator string (start <actuator> and end '</actuator>' are not included)
        """
        self.platform_ab_actuator_names = []
        # mover c-rotation actuators of all movers that can carry a rail mount
        actuator_str_list = self._mover_actuator_xml_lines()

        # platform actuators
        for idx_magbot in range(0, self.num_magbots):
            current_actuator_names = [f'platform_actuator_a_{idx_magbot}', f'platform_actuator_b_{idx_magbot}']
            self.platform_ab_actuator_names.append(current_actuator_names)
            actuator_str_list.append(f'\n\t\t<!-- platform A,B actuators 6D-Platform MagBot {idx_magbot} -->')
            actuator_str_list.append(
                f'\t\t<position name="{current_actuator_names[0]}" joint="ball_socket_joint_{idx_magbot}" gear="1 0 0" dampratio="1" '
                f'kp="100" ctrlrange="-{self.max_platform_rot_ab} {self.max_platform_rot_ab}" ctrllimited="true"/>'
            )
            actuator_str_list.append(
                f'\t\t<position name="{current_actuator_names[1]}" joint="ball_socket_joint_{idx_magbot}" gear="0 1 0" dampratio="1" '
                f'kp="100" ctrlrange="-{self.max_platform_rot_ab} {self.max_platform_rot_ab}" ctrllimited="true"/>'
            )

        actuator_xml_str = '\n'.join(actuator_str_list)
        return actuator_xml_str

    def platformZPos2MoverDist(self, platform_z_d: np.ndarray, mover_z_d: np.ndarray) -> np.ndarray:
        """Calculate the desired mover distance from a desired platform z-position. This method is vectorized and can therefore calculate
        desired mover distances for multiple MagBots. Additionally this method takes the minimum and maximum possible mover distances into
        account, i.e. distances that are less (greater) than the minimum (maximum) distance are set to the minimum (maximum) distance.

        :param platform_z_d: the desired platform z-positions. Shape: (num_samples,) or (num_samples,1)
        :param mover_z_d: the desired mover z-pos (corresponds to the distance between the tile surface and the bottom of a mover).
            Shape: (num_samples,) or (num_samples,1)
        :return: the desired mover distances. Shape: (num_samples,) or (num_samples,1) depending on the input shapes
        """
        assert platform_z_d.shape == mover_z_d.shape

        height_d = platform_z_d - mover_z_d - self.platform_z_offset_m
        sqrt_argument = self.link_length_m**2 - np.power(height_d, 2)
        if np.any(height_d < 0) or not np.all(np.isfinite(sqrt_argument)) or np.any(sqrt_argument < 0):
            raise ValueError('[6D Platform MagBot]: Desired platform height is outside the valid linkage range.')

        mover_dist_d = 2 * (self.mover_dist_offset_m + np.sqrt(sqrt_argument))
        mask_less_than_min = mover_dist_d < self.min_dist_movers_m
        mask_greater_than_max = mover_dist_d > self.max_dist_movers_m

        if np.sum(mask_less_than_min) > 0:
            mover_dist_d[mask_less_than_min] = self.min_dist_movers_m
            logger.warn(
                '[6D Platform MagBot]: At least one desired platform z-position requires a mover distance that is less than the minimum '
                + 'mover distance. These values are set to the minimum possible distance.'
            )

        if np.sum(mask_greater_than_max) > 0:
            mover_dist_d[mask_greater_than_max] = self.max_dist_movers_m
            logger.warn(
                '[6D Platform MagBot]: At least one desired platform z-position requires a mover distance that is greater than the '
                + 'maximum mover distance. These values are set to the maximum possible distance.'
            )

        return mover_dist_d

    def moverDist2PlatformZPos(self, mover_dist: np.ndarray, mover_z: np.ndarray) -> np.ndarray:
        """Calculate the platform z-position from the distance between the two movers, i.e. the inverse of ``platformZPos2MoverDist``.
        This method is vectorized and can therefore calculate platform z-positions for multiple MagBots. The mover distances are
        clipped to the minimum and maximum possible mover distances. Both inputs must have the same shape.

        :param mover_dist: the distances between the two movers of each MagBot (projection to the x,y-plane).
            Shape: (num_samples,) or (num_samples,1)
        :param mover_z: the mover z-pos (corresponds to the distance between the tile surface and the bottom of a mover).
            Shape: (num_samples,) or (num_samples,1)
        :return: the platform z-positions. Shape: (num_samples,) or (num_samples,1) depending on the input shapes
        :raises ValueError: if the input shapes differ
        """
        if mover_dist.shape != mover_z.shape:
            raise ValueError('[6D Platform MagBot]: Mover distances and mover heights must have the same shape.')
        mover_dist = np.clip(mover_dist, self.min_dist_movers_m, self.max_dist_movers_m)
        return mover_z + self.platform_z_offset_m + np.sqrt(self.link_length_m**2 - np.power(mover_dist / 2 - self.mover_dist_offset_m, 2))

    def platformSetPose2MoverSetPose(self, platform_pose_d: np.ndarray, mover_z_d: np.ndarray | float) -> np.ndarray:
        """Calculate the desired mover pose from a desired platform pose. This method is vectorized and can therefore calculate desired
        mover poses for multiple MagBots.

        :param platform_pose_d: the desired platform poses (rotation specified as Euler angles (xyz) in rad). Shape: (num_samples,6)
        :param mover_z_d: the desired mover z-pos (corresponds to the distance between the tile surface and the bottom of a mover).
            Can be a numpy array of shape (num_samples,) or a single float value (similar position for all movers).
        :return: the desired mover poses. Shape: (num_samples,2,6)
            [:,0,:]: poses for the mover that controls the platform's alpha-rotation; [:,1,:]: poses for the mover that controls the
            platform's beta-rotation
        :raises ValueError: if input shapes are invalid or poses or mover heights are non-finite
        """
        platform_pose_d = np.asarray(platform_pose_d, dtype=float)
        if platform_pose_d.ndim != 2 or platform_pose_d.shape[1] != 6:
            raise ValueError('[6D Platform MagBot]: Platform poses must have shape (num_samples, 6).')
        num_samples = platform_pose_d.shape[0]
        mover_z_d = np.asarray(mover_z_d, dtype=float)
        if mover_z_d.shape not in ((), (num_samples,)):
            raise ValueError('[6D Platform MagBot]: Mover heights must be scalar or have shape (num_samples,).')
        if not np.all(np.isfinite(platform_pose_d)) or not np.all(np.isfinite(mover_z_d)):
            raise ValueError('[6D Platform MagBot]: Platform poses and mover heights must be finite.')
        mover_z_d = np.broadcast_to(mover_z_d, (num_samples,))

        mover_pose_euler_d = np.zeros((num_samples, 2, 6))
        mover_pose_euler_d[:, 0, 2] = mover_z_d
        mover_pose_euler_d[:, 1, 2] = mover_z_d
        mover_dist_d = self.platformZPos2MoverDist(platform_z_d=platform_pose_d[:, 2], mover_z_d=mover_z_d)

        # ensure max platform rot
        platform_ab_d = np.clip(platform_pose_d[:, 3:5], -self.max_platform_rot_ab, self.max_platform_rot_ab)

        # calculate desired mover C rotation
        mover_pose_euler_d[:, 0, 5] = (-1) * self.gear_ratio_platform2mover_a * platform_ab_d[:, 0] + platform_pose_d[:, 5]
        mover_pose_euler_d[:, 1, 5] = (-1) * self.gear_ratio_platform2mover_b * platform_ab_d[:, 1] + platform_pose_d[:, 5]

        # calculate x-positions of the movers
        mover_pose_euler_d[:, 0, 0] = platform_pose_d[:, 0] - (mover_dist_d / 2) * np.cos(platform_pose_d[:, 5])
        mover_pose_euler_d[:, 1, 0] = platform_pose_d[:, 0] + (mover_dist_d / 2) * np.cos(platform_pose_d[:, 5])

        # calculate y-positions of the movers
        mover_pose_euler_d[:, 0, 1] = platform_pose_d[:, 1] - (mover_dist_d / 2) * np.sin(platform_pose_d[:, 5])
        mover_pose_euler_d[:, 1, 1] = platform_pose_d[:, 1] + (mover_dist_d / 2) * np.sin(platform_pose_d[:, 5])

        return mover_pose_euler_d

    def moverSetPose2PlatformSetPose(self, mover_poses: np.ndarray) -> np.ndarray:
        """Calculate batched platform poses from mover XY positions, heights and c-rotations, reversing ``platformSetPose2MoverSetPose``.
        Assumes an ideal, rigid mechanism; unlike ``get_platform_pose``, this returns a geometric prediction rather than a measured
        simulation pose.

        Each mover pair must have finite flight altitudes equal within 1e-9 m (absolute tolerance); the first mover's height is used.
        Different samples may have different shared heights. Mover distance is clipped to its configured limits; a/b are clipped to
        ``[-max_platform_rot_ab, max_platform_rot_ab]``. The c-rotation is returned in [-pi, pi].

        :param mover_poses: poses in alpha-/beta-mover order, shape (num_samples,2,6); positions in m, Euler angles (xyz) in rad
        :return: platform poses (x,y,z,a,b,c), shape (num_samples,6); positions in m, Euler angles (xyz) in rad
        :raises ValueError: if input shape is invalid, poses are non-finite, or mover flight altitudes differ by more than 1e-9 m
            within a sample
        """
        mover_poses = np.asarray(mover_poses, dtype=float)
        if mover_poses.ndim != 3 or mover_poses.shape[1:] != (2, 6):
            raise ValueError('[6D Platform MagBot]: Mover poses must have shape (num_samples, 2, 6).')
        num_samples = mover_poses.shape[0]
        c_m = mover_poses[:, :, 5]

        xy_m_a = mover_poses[:, 0, :2]
        xy_m_b = mover_poses[:, 1, :2]
        mover_z = mover_poses[:, 0, 2]
        if not np.all(np.isfinite(mover_poses[:, :, 2])) or not np.allclose(mover_z, mover_poses[:, 1, 2], atol=1e-9, rtol=0):
            raise ValueError('[6D Platform MagBot]: Mover flight altitudes must be finite and equal within 1e-9 m per sample.')
        if not np.all(np.isfinite(mover_poses)):
            raise ValueError('[6D Platform MagBot]: Mover poses must be finite.')

        platform_pose = np.zeros((num_samples, 6))
        # platform xyz-pos
        platform_pose[:, :2] = 0.5 * (xy_m_a + xy_m_b)
        mover_dist = np.linalg.norm(xy_m_b - xy_m_a, ord=2, axis=1)
        platform_pose[:, 2] = self.moverDist2PlatformZPos(mover_dist=mover_dist, mover_z=mover_z)

        # platform c-rot (the mover that controls the beta-rotation is located in the direction of the platform's c-rotation)
        c = np.arctan2(xy_m_b[:, 1] - platform_pose[:, 1], xy_m_b[:, 0] - platform_pose[:, 0])
        platform_pose[:, 5] = c

        # platform a,b-rot; the difference between mover and platform c-rotation is wrapped to (-pi, pi], which is valid as long as
        # the platform rotations are within the mechanical limits (max. mover rotation relative to the platform < pi)
        rel_c_m_a = np.angle(np.exp(1j * (c_m[:, 0] - c)))
        rel_c_m_b = np.angle(np.exp(1j * (c_m[:, 1] - c)))
        platform_pose[:, 3] = np.clip(-self.gear_ratio_mover2platform_a * rel_c_m_a, -self.max_platform_rot_ab, self.max_platform_rot_ab)
        platform_pose[:, 4] = np.clip(-self.gear_ratio_mover2platform_b * rel_c_m_b, -self.max_platform_rot_ab, self.max_platform_rot_ab)

        return platform_pose

    def get_platform_pose(self, model: MjModel, data: MjData, indices_magbots: np.ndarray) -> np.ndarray:
        """Get the current pose of a MagBot's platform (measured at the center of the platform's surface). This method is vectorized
        and can therefore calculate the current pose of multiple MagBots.

        :param model: mjModel of the MuJoCo environment
        :param data: mjData of the MuJoCo environment
        :param indices_magbots: the indices of the MagBots for which to return the pose. Shape: (num_indices,)
        :return: the current pose of the platforms (rotation represented as quaternion). Shape: (num_indices,7)
            (representation: (x_p,y_p,z_p,w_o,x_o,y_o,z_o))
        """
        if not hasattr(self, 'platform_pose_site_ids'):
            self._update_cached_platform_site_ids(model)

        site_pose = np.zeros((indices_magbots.shape[0], 7))
        site_pose[:, :3] = data.site_xpos.reshape((-1, 3))[self.platform_pose_site_ids[indices_magbots], :]

        site_xmats = data.site_xmat.reshape((-1, 3, 3))[self.platform_pose_site_ids[indices_magbots], :, :]
        site_pose[:, 3:] = rotations_utils.vec_mat2quat(site_xmats)

        return site_pose

    def get_platform_vel(self, model: MjModel, data: MjData, idx_magbot: int) -> np.ndarray:
        """Get the current velocity of a MagBot's platform (measured at the center of the platform's surface).

        :param model: mjModel of the MuJoCo environment
        :param data: mjData of the MuJoCo environment
        :param idx_magbot: the index of the MagBot for which to return the velocity
        :return: the current velocity of the platform. Shape: (6,) (first 3: linear velocities, last 3: angular velocities)
        """
        if hasattr(self, 'platform_pose_site_ids'):
            site_id = self.platform_pose_site_ids[idx_magbot]
        else:
            site_id = model.site(self.platform_pose_site_names[idx_magbot]).id
        site_vel = np.zeros((6,))
        # first 3: angluar velcity, last 3: linear velocity
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_SITE, site_id, site_vel, 0)
        # switch linear and angluar velocities
        site_vel = site_vel[[3, 4, 5, 0, 1, 2]]
        return site_vel

    def get_platform_acc(self, model: MjModel, data: MjData, idx_magbot: int) -> np.ndarray:
        """Get the current acceleration of a MagBot's platform (measured at the center of the platform's surface).

        :param model: mjModel of the MuJoCo environment
        :param data: mjData of the MuJoCo environment
        :param idx_magbot: the index of the MagBot for which to return the acceleration
        :return: the current acceleration of the platform. Shape: (6,) (first 3: linear accelerations, last 3: angular accelerations)
        """
        if hasattr(self, 'platform_pose_site_ids'):
            site_id = self.platform_pose_site_ids[idx_magbot]
        else:
            site_id = model.site(self.platform_pose_site_names[idx_magbot]).id
        site_acc = np.zeros((6,))
        # first 3: angluar acceleration, last 3: linear acceleration
        mujoco.mj_objectAcceleration(model, data, mujoco.mjtObj.mjOBJ_SITE, site_id, site_acc, 0)
        # switch linear and angluar accelerations
        site_acc = site_acc[[3, 4, 5, 0, 1, 2]]
        return site_acc
