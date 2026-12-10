from collections.abc import Sequence

import mujoco
import numpy as np
from mujoco import MjData, MjModel

from magbotsim.magbots.mover_coupling import NO_INDEX, CouplableMagBots, wrap_angle
from magbotsim.reconfigurability.docking_station import DockingStationAPM4330
from magbotsim.utils.impedance_control import MoverImpedanceController


class DockingHandover:
    """Handover of MagBot rail mounts between docking stations and movers during pick-up and put-back. A parked rail mount (connection)
    is welded to a station; a carried rail mount is welded to a mover adapter (see ``CouplableMagBots``). The MagBots must use dynamic
    mover coupling, i.e. any mover can be attached to any connection.

    Docking and undocking describe the mechanical engagement and disengagement of a mover adapter with a parked rail mount.
    The handover changes which body holds the rail mount: from station to mover at pick-up, or from mover to station at put-back.
    It is performed explicitly (``pick_up()``, ``put_back()``) or automatically based on the mover set positions
    (``update()``, which must be called before each MuJoCo integrator step). If impedance controllers are specified, the c-rotation of a
    mover is controlled by the MagBot while the mover is attached to a connection, and by its impedance controller otherwise
    (``JOINT_MASK_ATTACHED``, ``JOINT_MASK_FREE``).

    The model must contain the station welds (``generate_equality_xml_str()``), and the cached IDs must be updated after compiling the
    model (``update_cached_mujoco_data()``, after ``update_cached_mujoco_data()`` of the MagBots).

    :param stations: the docking stations in which the MagBots can be parked
    :param magbots: the MagBots (dynamic mover coupling)
    :param switch_tol: the maximum distance between a rail mount and the nominal mover position of its connection in a station
        (put-back), or between a mover and a parked rail mount (pick-up), at which the rail mount is switched [m], defaults to 0.001
    :param impedance_controllers: the impedance controllers of all movers (one per mover, actuators for all DoFs), defaults to None. If
        specified, the rotation control of a mover is switched when the mover is attached or detached. If None, the rotation control is
        not changed.
    """

    # joint masks of the impedance controllers: the c-rotation of a mover attached to a connection is controlled by the MagBot
    JOINT_MASK_FREE = np.array([1, 1, 1, 1, 1, 1])
    JOINT_MASK_ATTACHED = np.array([1, 1, 1, 1, 1, 0])

    def __init__(
        self,
        stations: Sequence[DockingStationAPM4330],
        magbots: CouplableMagBots,
        switch_tol: float = 0.001,
        impedance_controllers: Sequence[MoverImpedanceController] | None = None,
    ) -> None:
        assert len(stations) > 0, 'at least one station is required'
        assert magbots.dynamic_mover_coupling, 'the MagBots must use the dynamic mover coupling'
        assert all(station.num_connections == magbots.NUM_CONNECTIONS for station in stations), (
            'the stations must hold all connections of the MagBots'
        )
        assert impedance_controllers is None or len(impedance_controllers) == magbots.num_movers
        assert switch_tol > 0.0
        self.stations = list(stations)
        self.magbots = magbots
        self.switch_tol = switch_tol
        self.impedance_controllers = None if impedance_controllers is None else list(impedance_controllers)

        self.num_stations = len(self.stations)
        self.num_magbots = magbots.num_magbots
        self.num_connections = magbots.NUM_CONNECTIONS
        # nominal (x, y) positions of the movers docked at the stations, i.e. the positions at which the rail mounts are switched
        # [idx_station, idx_c, :]: position of the mover docked at connection idx_c [m]
        self.station_mover_xy_pos = np.array([station.get_mover_poses(z_m=0.0)[:, :2] for station in self.stations])

        # [idx_magbot, idx_c]: index of the station in which the rail mount of connection idx_c is parked (NO_INDEX: rail mount carried by
        # a mover or neither parked nor carried, see connections_parked); set by park_all()
        self.connection_station_indices = np.full((self.num_magbots, self.num_connections), NO_INDEX, dtype=int)
        # the mover set positions of the previous call of update() (None: the next call does not switch, see reset_handover_detection())
        self.last_mover_pos_d: np.ndarray | None = None

    @property
    def connections_parked(self) -> np.ndarray:
        """Whether the rail mount of a connection is parked in a station (numpy array of shape (num_magbots, num_connections), bool)."""
        return self.connection_station_indices != NO_INDEX

    def station_weld_name(self, idx_station: int, idx_c: int, idx_magbot: int) -> str:
        """Return the name of the weld between the rail mount of a connection and a station
        (see ``DockingStationAPM4330.generate_equality_xml_str()``).

        :param idx_station: the index of the station
        :param idx_c: the index of the connection
        :param idx_magbot: the index of the MagBot
        :return: the name of the weld
        """
        return f'{self.stations[idx_station].name}_weld_c{idx_c}_{idx_magbot}'

    ###################################################
    # MuJoCo model                                    #
    ###################################################

    def generate_equality_xml_str(self) -> str:
        """Generate the XML string for the welds between the rail mounts of all MagBots and all stations. The welds are inactive at the
        beginning (see ``park_all()``).

        :return: the XML string of the welds (without the surrounding equality tag)
        """
        return '\n'.join(
            station.generate_equality_xml_str(idx_magbot=idx_magbot) for station in self.stations for idx_magbot in range(self.num_magbots)
        )

    def update_cached_mujoco_data(self, model: MjModel) -> None:
        """Update the cached IDs of the station welds, the station bodies and the mover adapter bodies. This method must be called after
        compiling the model and after ``update_cached_mujoco_data()`` of the MagBots.

        :param model: mjModel of the MuJoCo environment
        """
        # [idx_magbot, idx_c, idx_station]: weld between the rail mount of connection idx_c and the station
        self.eq_ids_station_weld = np.zeros((self.num_magbots, self.num_connections, self.num_stations), dtype=int)
        for idx_magbot in range(0, self.num_magbots):
            for idx_c in range(0, self.num_connections):
                for idx_station in range(0, self.num_stations):
                    self.eq_ids_station_weld[idx_magbot, idx_c, idx_station] = model.equality(
                        self.station_weld_name(idx_station=idx_station, idx_c=idx_c, idx_magbot=idx_magbot)
                    ).id
        self.body_ids_station = np.array([model.body(station.name).id for station in self.stations], dtype=int)
        # [idx_mover]: mover adapter body (all movers carry an adapter in dynamic mode)
        self.body_ids_mover_adapter = np.array([model.body(f'm_{idx_mover}_rail').id for idx_mover in range(self.magbots.num_movers)])

    ###################################################
    # Handover                                        #
    ###################################################

    def get_rail_mount_xy(self, data: MjData) -> np.ndarray:
        """Return the real (x, y) positions of the rail mounts.

        :param data: mjData of the MuJoCo environment
        :return: the positions (numpy array of shape (num_magbots, num_connections, 2)), ``[idx_magbot, idx_c, :]``: rail mount of
            connection ``idx_c`` of MagBot ``idx_magbot`` [m]
        """
        return data.xpos[self.magbots.rail_mount_body_ids, :2].copy()

    def get_mover_yaw(self, data: MjData, idx_mover: int) -> float:
        """Return the real yaw of a mover, which is deduced from the yaw of its mover adapter.

        :param data: mjData of the MuJoCo environment
        :param idx_mover: the index of the mover
        :return: the yaw of the mover, wrapped to (-pi, pi] [rad]
        """
        xmat = data.xmat[self.body_ids_mover_adapter[idx_mover]]
        adapter_yaw = np.arctan2(xmat[3], xmat[0])
        return float(wrap_angle(adapter_yaw - self.magbots.mover_adapter_yaws[idx_mover]))

    def _set_mover_rotation_control(self, data: MjData, idx_mover: int, attached: bool) -> None:
        """Switch the control of the c-rotation of a mover (only if impedance controllers are specified): the c-rotation of a mover
        attached to a connection is controlled by the MagBot, the c-rotations of all other movers by the impedance controllers.

        :param data: mjData of the MuJoCo environment
        :param idx_mover: the index of the mover
        :param attached: whether the mover is attached to a connection
        """
        if self.impedance_controllers is None:
            return
        joint_mask = self.JOINT_MASK_ATTACHED if attached else self.JOINT_MASK_FREE
        self.impedance_controllers[idx_mover].set_joint_mask(joint_mask.copy(), data=data)

    def _set_station_weld_relpose(self, model: MjModel, data: MjData, idx_magbot: int, idx_c: int, idx_station: int) -> None:
        """Set the relative pose of the station weld of a rail mount to the current relative pose between the rail mount and the station,
        i.e. the rail mount is held in its current pose when the weld is activated.

        :param model: mjModel of the MuJoCo environment
        :param data: mjData of the MuJoCo environment
        :param idx_magbot: the index of the MagBot
        :param idx_c: the index of the connection whose rail mount is welded to the station
        :param idx_station: the index of the station to which the rail mount is welded
        """
        id_body1 = self.magbots.rail_mount_body_ids[idx_magbot, idx_c]
        id_body2 = self.body_ids_station[idx_station]
        # weld (anchor = 0): xpos1 + xmat1 @ relpos = xpos2 and xquat1 * relquat = xquat2
        quat1_inv = np.zeros(4)
        mujoco.mju_negQuat(quat1_inv, data.xquat[id_body1])
        relpos = np.zeros(3)
        mujoco.mju_rotVecQuat(relpos, data.xpos[id_body2] - data.xpos[id_body1], quat1_inv)
        relquat = np.zeros(4)
        mujoco.mju_mulQuat(relquat, quat1_inv, data.xquat[id_body2])

        eq_id = self.eq_ids_station_weld[idx_magbot, idx_c, idx_station]
        model.eq_data[eq_id, 0:3] = 0.0
        model.eq_data[eq_id, 3:6] = relpos
        model.eq_data[eq_id, 6:10] = relquat

    def park_all(self, model: MjModel, data: MjData, connection_station_indices: np.ndarray) -> None:
        """Park rail mounts in stations in their current poses, e.g. at a reset. All other station welds are deactivated. The parked
        connections must not be carried by movers. The rotation control of all movers is set according to their attachments, and the
        handover detection is reset (see ``reset_handover_detection()``).

        :param model: mjModel of the MuJoCo environment
        :param data: mjData of the MuJoCo environment (the body poses must be up to date, e.g. after ``mujoco.mj_forward()``)
        :param connection_station_indices: the index of the station in which each rail mount is parked (numpy array of shape (num_magbots,
            num_connections), ``NO_INDEX``: not parked)
        """
        assert connection_station_indices.shape == (self.num_magbots, self.num_connections)
        assert ((connection_station_indices >= NO_INDEX) & (connection_station_indices < self.num_stations)).all()
        assert not (self.magbots.connections_carried & (connection_station_indices != NO_INDEX)).any(), 'a parked rail mount is carried'
        if self.impedance_controllers is not None:
            for idx_mover, attachment in enumerate(self.magbots.get_mover_attachments()):
                joint_mask = self.JOINT_MASK_ATTACHED if attachment is not None else self.JOINT_MASK_FREE
                self.impedance_controllers[idx_mover].validate_joint_mask(joint_mask)
        self.connection_station_indices = connection_station_indices.astype(int, copy=True)
        data.eq_active[self.eq_ids_station_weld.flatten()] = 0
        for idx_magbot, idx_c in zip(*np.nonzero(self.connections_parked), strict=True):
            idx_station = self.connection_station_indices[idx_magbot, idx_c]
            self._set_station_weld_relpose(model=model, data=data, idx_magbot=idx_magbot, idx_c=idx_c, idx_station=idx_station)
            data.eq_active[self.eq_ids_station_weld[idx_magbot, idx_c, idx_station]] = 1
        for idx_mover, attachment in enumerate(self.magbots.get_mover_attachments()):
            self._set_mover_rotation_control(data=data, idx_mover=idx_mover, attached=attachment is not None)
        self.reset_handover_detection()

    def pick_up(self, data: MjData, idx_mover: int, idx_magbot: int, idx_c: int) -> None:
        """Perform the pick-up handover for one parked rail mount: weld it to the mover instead of the station and switch the mover's
        rotation control. The mover should be docked at the rail mount with the docking yaw (see ``CouplableMagBots.attach_mover()``).

        :param data: mjData of the MuJoCo environment
        :param idx_mover: the index of the mover (must not be attached)
        :param idx_magbot: the index of the MagBot
        :param idx_c: the index of the connection (the rail mount must be parked)
        """
        assert 0 <= idx_magbot < self.num_magbots, 'MagBot index out of range'
        assert 0 <= idx_c < self.num_connections, 'connection index out of range'
        assert self.connections_parked[idx_magbot, idx_c], f'connection {idx_c} of MagBot {idx_magbot} is not parked'
        assert 0 <= idx_mover < self.magbots.num_movers, 'mover index out of range'
        if self.impedance_controllers is not None:
            self.impedance_controllers[idx_mover].validate_joint_mask(self.JOINT_MASK_ATTACHED)
        idx_station = self.connection_station_indices[idx_magbot, idx_c]
        # attach_mover validates the mover and connection before changing state; keep the station weld until it succeeds.
        self.magbots.attach_mover(data=data, idx_mover=idx_mover, idx_magbot=idx_magbot, idx_c=idx_c)
        data.eq_active[self.eq_ids_station_weld[idx_magbot, idx_c, idx_station]] = 0
        self.connection_station_indices[idx_magbot, idx_c] = NO_INDEX
        self._set_mover_rotation_control(data=data, idx_mover=idx_mover, attached=True)

    def put_back(self, model: MjModel, data: MjData, idx_magbot: int, idx_c: int, idx_station: int) -> int:
        """Perform the put-back handover for one carried rail mount: weld it to the station in its current pose instead of the mover
        and switch the mover's rotation control. The mover can then undock from the parked rail mount.

        :param model: mjModel of the MuJoCo environment
        :param data: mjData of the MuJoCo environment
        :param idx_magbot: the index of the MagBot
        :param idx_c: the index of the connection (the rail mount must be carried by a mover)
        :param idx_station: the integer index of the station (0 <= idx_station < num_stations; NO_INDEX is not allowed)
        :return: the index of the detached mover
        """
        assert 0 <= idx_magbot < self.num_magbots, 'MagBot index out of range'
        assert 0 <= idx_c < self.num_connections, 'connection index out of range'
        assert isinstance(idx_station, (int, np.integer)) and not isinstance(idx_station, bool), 'station index must be an integer'
        assert 0 <= idx_station < self.num_stations, 'station index out of range'
        assert self.magbots.connections_carried[idx_magbot, idx_c], f'no mover is attached to connection {idx_c} of MagBot {idx_magbot}'
        idx_mover = self.magbots.connection_mover_indices[idx_magbot, idx_c]
        if self.impedance_controllers is not None:
            self.impedance_controllers[idx_mover].validate_joint_mask(self.JOINT_MASK_FREE)
        self._set_station_weld_relpose(model=model, data=data, idx_magbot=idx_magbot, idx_c=idx_c, idx_station=idx_station)
        data.eq_active[self.eq_ids_station_weld[idx_magbot, idx_c, idx_station]] = 1
        idx_mover = self.magbots.detach_mover(data=data, idx_magbot=idx_magbot, idx_c=idx_c)
        self.connection_station_indices[idx_magbot, idx_c] = idx_station
        self._set_mover_rotation_control(data=data, idx_mover=idx_mover, attached=False)
        return idx_mover

    def reset_handover_detection(self) -> None:
        """Forget the last mover set positions, i.e. the next call of ``update()`` does not switch any rail mount. This is required if
        the movers are moved without ``update()``, e.g. if they are placed directly by setting their positions.
        """
        self.last_mover_pos_d = None

    def update(self, model: MjModel, data: MjData, mover_pos_d: np.ndarray) -> None:
        """Perform handovers between movers and stations based on the mover set positions and the real rail mount positions.
        The handover happens on the first call in which a mover leaves (i.e. the distance increases), so that the rail mount does not jump.
        This method must be called before each MuJoCo integrator step.

        - pick-up: a free mover (not attached to any connection) leaves a parked rail mount, i.e. the last mover set position is within
          ``switch_tol`` of the real position of the nearest parked rail mount and the mover leaves along the take-out axis of the
          station. Additionally, the adapter of the mover must point in the direction of the rail mount, i.e. the mover yaw must be within
          +/-90 deg of the docking yaw (see ``CouplableMagBots.get_docking_mover_yaw()``). Then, the rail mount is welded to the mover,
          i.e. any mover can pick up any rail mount. Smaller yaw errors are not checked, since such a mover collides with the station
          collision proxies (see ``DockingCollisionProxiesAPM4330``) when entering the station. A mover rotated by pi collides with the
          end cap of its rail rod when entering from the entry side. From the round side of the rail mount, however, it fits through
          the jaws, i.e. it is not attached and its rail rod hits the jaws when it leaves the station.
        - put-back: the rail mount carried by a mover is within ``switch_tol`` of the nominal position of its connection in a station
          and the mover set position moves away from it. If the mover leaves along the entry axis of the station, the rail mount is
          welded to this station and the mover is free again.

        Entering a station never switches the welds, since the decision only depends on the direction in which the mover leaves.

        :param model: mjModel of the MuJoCo environment
        :param data: mjData of the MuJoCo environment
        :param mover_pos_d: the current mover set positions (numpy array of shape (num_movers, >=2))
        """
        if self.last_mover_pos_d is not None:
            rail_mount_xy = self.get_rail_mount_xy(data)
            for idx_mover, attachment in enumerate(self.magbots.get_mover_attachments()):
                last_xy, curr_xy = self.last_mover_pos_d[idx_mover, :2], mover_pos_d[idx_mover, :2]
                delta = curr_xy - last_xy
                if np.linalg.norm(delta) < 1e-6:  # ignore deltas close to numerical noise
                    continue

                if attachment is None:
                    # pick-up: the free mover leaves the nearest parked rail mount along the take-out axis -> weld to mover
                    indices_magbot_parked, indices_c_parked = np.nonzero(self.connections_parked)
                    if len(indices_c_parked) == 0:
                        continue
                    last_dists = np.linalg.norm(last_xy - rail_mount_xy[indices_magbot_parked, indices_c_parked], axis=1)
                    idx_nearest = int(np.argmin(last_dists))
                    idx_magbot, idx_c = int(indices_magbot_parked[idx_nearest]), int(indices_c_parked[idx_nearest])
                    last_dist = last_dists[idx_nearest]
                    curr_dist = np.linalg.norm(curr_xy - rail_mount_xy[idx_magbot, idx_c])
                    is_leaving = last_dist < self.switch_tol and curr_dist > last_dist
                    idx_station = self.connection_station_indices[idx_magbot, idx_c]
                    if not is_leaving or self.stations[idx_station].is_along_entry_axis(delta_xy=delta):
                        continue
                    # the mover adapter must point in the direction of the rail mount
                    mover_yaw = self.get_mover_yaw(data=data, idx_mover=idx_mover)
                    docking_yaw = self.magbots.get_docking_mover_yaw(data=data, idx_mover=idx_mover, idx_magbot=idx_magbot, idx_c=idx_c)
                    if abs(wrap_angle(mover_yaw - docking_yaw)) >= np.pi / 2:
                        continue
                    self.pick_up(data=data, idx_mover=idx_mover, idx_magbot=idx_magbot, idx_c=idx_c)
                else:
                    # put-back: the carried rail mount is at the nominal station position of its connection and the mover leaves along
                    # the entry axis -> weld to station
                    idx_magbot, idx_c = attachment
                    station_xy = self.station_mover_xy_pos[:, idx_c]
                    rail_dists = np.linalg.norm(rail_mount_xy[idx_magbot, idx_c] - station_xy, axis=1)
                    idx_station = int(np.argmin(rail_dists))
                    last_dist = np.linalg.norm(last_xy - station_xy[idx_station])
                    curr_dist = np.linalg.norm(curr_xy - station_xy[idx_station])
                    is_leaving = rail_dists[idx_station] < self.switch_tol and curr_dist > last_dist
                    if not is_leaving or not self.stations[idx_station].is_along_entry_axis(delta_xy=delta):
                        continue
                    self.put_back(model=model, data=data, idx_magbot=idx_magbot, idx_c=idx_c, idx_station=idx_station)

        self.last_mover_pos_d = mover_pos_d.copy()
