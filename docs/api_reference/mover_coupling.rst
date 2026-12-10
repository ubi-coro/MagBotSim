.. _mover_coupling_api_reference:

Mover Coupling
==============

Movers carry and move a MagBot by attaching to its rail mounts, called connections. There are two ways to assign movers to these connections:

* **Static mode:** Specify the mover for each connection when creating the MagBot.
* **Dynamic mode:** Attach and detach movers during the simulation, for example to pick up a MagBot from a docking station and put it
  back later (see :ref:`reconfigurability_api_reference`).

All MagBot classes use the coupling API below.

.. autoclass:: magbotsim.magbots.mover_coupling.CouplableMagBots
  :members:
  :no-index:
