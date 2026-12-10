.. _docking_stations_api_reference:

Docking Stations
================

A docking station holds the rail mounts of a parked MagBot while its movers undock and leave. Movers can dock again to pick up the
MagBot and carry it away. ``GripperMagBotDockingStation`` and ``SixDPlatformMagBotDockingStation`` provide the station geometry
(visual-only meshes) and nominal mover poses for their respective MagBots.

The following terms distinguish the mechanical movement from the simulated connections:

* **Docking / undocking:** A mover adapter mechanically engages with or disengages from a parked rail mount along the station's entry
  axis.
* **Pick-up / put-back:** Movers take the MagBot out of the station or return it along the station's take-out axis.
* **Handover:** A rail mount's weld changes from station to mover at pick-up, or from mover to station at put-back. Each connection is
  handed over individually.
* **Parked / carried:** A rail mount is welded to a station or to a mover adapter, respectively. A connection can also be neither
  parked nor carried.

``DockingCollisionProxies`` models the mechanical interface using rail rods, rail mount proxies and station pins. ``DockingHandover``
performs the handover explicitly or automatically based on mover set positions. The MagBots must use the dynamic mode of mover
coupling (see :ref:`mover_coupling_api_reference`).

.. autoclass:: magbotsim.reconfigurability.docking_station.DockingStation
  :members:
  :no-index:

.. autoclass:: magbotsim.reconfigurability.gripper_magbot_docking_station.GripperMagBotDockingStation
  :members:
  :no-index:
  :show-inheritance:

.. autoclass:: magbotsim.reconfigurability.sixD_platform_magbot_docking_station.SixDPlatformMagBotDockingStation
  :members:
  :no-index:
  :show-inheritance:

.. autoclass:: magbotsim.reconfigurability.docking_collision_proxies.DockingCollisionProxies
  :members:
  :no-index:

.. autoclass:: magbotsim.reconfigurability.docking_handover.DockingHandover
  :members:
  :no-index:
