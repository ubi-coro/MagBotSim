import numpy as np

from magbotsim.magbots.sixD_platform import SixDPlatformMagBotsAPM4330
from magbotsim.reconfigurability.docking_station import DockingStationAPM4330


class SixDPlatformMagBotAPM4330DockingStation(DockingStationAPM4330):
    """A docking station for a 6D-Platform MagBot, allowing its movers to put it back, undock and leave, then dock again for pick-up.
    The station consists of two station parts (the same parts as the m0 and m1 parts of the ``GripperMagBotAPM4330DockingStation``), mounted
    directly to the extrusion. Their distance corresponds to the default distance between the rail mounts of the MagBot
    (``SixDPlatformMagBotsAPM4330.DEFAULT_MOVER_DIST``), i.e. the MagBot can be generated directly in the station.

    The anchor of the station (origin of the station body frame) is the middle point on the extrusion between both station parts, i.e.
    it corresponds to the m2 mount of the ``GripperMagBotAPM4330DockingStation``. Thus, a ``SixDPlatformMagBotAPM4330DockingStation`` and a
    ``GripperMagBotAPM4330DockingStation`` with the same pose occupy the same place on the extrusion. See ``DockingStationAPM4330`` for the
    entry and take-out axes and the collision proxies.

    The mover attached to connection 0 (rail mount 0, mover a) is located at -y of the station body frame, the mover attached to
    connection 1 (rail mount 1, mover b) at +y. Thus, the platform c-rotation (direction from mover a to mover b) is equal to the
    kinematic connection yaws in the station, i.e. the platform of a parked MagBot is not tilted. The mover docked at connection 0 is
    rotated by pi (see ``MOVER_YAW_OFFSETS``).

    :param pos: the (x, y, z) position of the station anchor in the world frame [m]
    :param yaw: the rotation of the whole station about the world z-axis [rad], defaults to 0.0
    :param name: the name of the station body in the MuJoCo model, defaults to 'station'
    """

    MAGBOT_MOVER_DIST = SixDPlatformMagBotsAPM4330.DEFAULT_MOVER_DIST  # [m] distance between mover a and mover b

    # mover positions at which the MagBot is located in the station relative to the anchor (station body frame)
    MOVER_REL_XY_POS = np.array(
        [
            [DockingStationAPM4330.MOVER_C0C1_REL_X_POS, -0.5 * MAGBOT_MOVER_DIST],  # connection 0 (mover a)
            [DockingStationAPM4330.MOVER_C0C1_REL_X_POS, 0.5 * MAGBOT_MOVER_DIST],  # connection 1 (mover b)
        ]
    )  # [m]
    # the flat sides of both rail mounts point outwards, i.e. the mover attached to connection 0 enters from -y, connection 1 from +y
    MOVER_ENTRY_SIGNS = np.array([-1.0, 1.0])
    # the mover docked at connection 0 (mover a) is rotated by pi (all movers carry the standard mover adapter, see CouplableMagBots)
    MOVER_YAW_OFFSETS = SixDPlatformMagBotsAPM4330.MOVER_YAW_OFFSETS
    MESH_ASSETS = {'station_m0m1_mesh': './misc/magbot_reconfigurability_APM4330/docking_station_m0m1.stl'}

    def _mesh_geoms_xml_str(self) -> list[str]:
        """Generate the XML strings of the (visual-only) station part geoms (one station part per connection).

        :return: a list of XML strings (one per geom)
        """
        return [
            self._station_m0m1_geom_xml_str(geom_name=f'{self.name}_p{idx_c}_geom', mover_y_pos=self.MOVER_REL_XY_POS[idx_c, 1])
            for idx_c in range(0, self.num_connections)
        ]
