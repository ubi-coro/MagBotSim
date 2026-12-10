.. _reconfigurability_api_reference:

Reconfigurability
=================

A docking station holds the rail mounts of a parked MagBot while its movers undock and leave. Movers can dock again to pick up the
MagBot and carry it away. Each rail mount is called a **connection**: a Gripper MagBot has three connections, and a 6D-Platform MagBot
has two.

Class responsibilities
----------------------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Class
     - Responsibility
   * - ``DockingStation``
     - Base class for station geometry. Stores the station's position and orientation, computes nominal mover poses with
       ``get_mover_poses()``, and generates station body and weld XML. Subclasses supply the layout and meshes for a specific MagBot.
   * - ``GripperMagBotDockingStation``
     - Concrete station for the three rail mounts of a Gripper MagBot in its default configuration. Defines the three station parts,
       their mounting geometry, and the entry side and mover pose for each connection.
   * - ``SixDPlatformMagBotDockingStation``
     - Concrete station for the two rail mounts of a 6D-Platform MagBot in its default configuration. Defines two station parts at the
       platform's default rail mount spacing, together with the entry sides and mover poses.
   * - ``DockingCollisionProxies``
     - Generates hidden collision geometry for mover adapter rails, rail mounts and station pins. The geometry models the channels,
       holes and stops that guide docking and removal. Its ``tol`` parameter sets the mechanical clearance.
   * - ``DockingHandover``
     - Tracks which station holds each parked connection and switches its weld between station and mover. Provides explicit
       ``pick_up()`` and ``put_back()`` calls, or automatic detection through ``update()``. When mover impedance controllers are
       supplied, it also switches responsibility for mover rotation control.

Create an instance of the concrete station class for each station in the environment. The station meshes provide the visual model;
``DockingCollisionProxies`` supplies the contact geometry. Pass the same proxy configuration to the MagBots through
``station_proxies`` and to the station's ``generate_body_xml_str()`` through ``proxies`` so that both sides of the interface match.

``DockingHandover`` manages the attachment state during the simulation. Its ``switch_tol`` is the distance threshold for automatic
handover detection, separate from the mechanical clearance ``DockingCollisionProxies.tol``. The environment supplies the mover
motion commands; the handover class switches attachments as those commands are executed.

Movement and attachment terms
-----------------------------

The following terms distinguish the mechanical movement from the simulated connections:

* **Docking / undocking:** A mover adapter mechanically engages with or disengages from a parked rail mount along the station's entry
  axis.
* **Pick-up / put-back:** Movers take the MagBot out of the station or return it along the station's take-out axis.
* **Handover:** A rail mount's weld changes from station to mover at pick-up, or from mover to station at put-back. Each connection is
  handed over individually.
* **Parked / carried:** A rail mount is welded to a station or to a mover adapter, respectively. A connection can also be neither
  parked nor carried.

Class reference
---------------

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
