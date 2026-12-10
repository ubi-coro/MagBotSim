.. _stations_api_reference:

Stations
========

A station holds the rail mounts of a parked MagBot, i.e. the movers can leave the MagBot in the station and pick it up again later. The
station classes generate the station geometry (visual-only meshes) and the nominal mover poses at which the rail mounts are switched
between the station and the movers. ``StationCollisionProxies`` adds hidden collision proxies, which model the mechanics of the
station (rail rods, rail mounts and station pins). ``StationHandover`` switches the rail mounts between the stations and the movers,
explicitly or automatically based on the mover set positions. The MagBots must use the dynamic mode of the mover coupling (see
:ref:`mover_coupling_api_reference`).

.. autoclass:: magbotsim.stations.station.Station
  :members:
  :no-index:

.. autoclass:: magbotsim.stations.gripper_station.GripperStation
  :members:
  :no-index:
  :show-inheritance:

.. autoclass:: magbotsim.stations.platform_station.PlatformStation
  :members:
  :no-index:
  :show-inheritance:

.. autoclass:: magbotsim.stations.station_collision_proxies.StationCollisionProxies
  :members:
  :no-index:

.. autoclass:: magbotsim.stations.station_handover.StationHandover
  :members:
  :no-index:
