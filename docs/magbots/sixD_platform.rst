.. _sixD_platform_magbot:

6D-Platform MagBot
==================

.. raw:: html

   <div style="display: flex; gap: 15px; justify-content: center; flex-wrap: wrap;">

      <iframe width="888" height="500"
            src="https://www.youtube.com/embed/6XXB83qD3wI?autoplay=1&mute=1&loop=1&playlist=6XXB83qD3wI"
            frameborder="0"
            allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture"
            allowfullscreen></iframe>

   </div>
   <br>

.. raw:: html

   <div style="display: flex; gap: 15px; justify-content: center; flex-wrap: wrap;">

      <iframe width="640" height="360"
            src="https://www.youtube.com/embed/KYhGPoFNa4k?autoplay=1&mute=1&loop=1&playlist=KYhGPoFNa4k"
            frameborder="0"
            allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture"
            allowfullscreen></iframe>

      <iframe width="640" height="360"
            src="https://www.youtube.com/embed/lxLWz1KodkY?autoplay=1&mute=1&loop=1&playlist=lxLWz1KodkY"
            frameborder="0"
            allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture"
            allowfullscreen></iframe>

   </div>
   <br>

To expand the workspace of a MagLev system in all dimensions, payload and functional dexterity compared to
a single mover, the 6D-Platform MagBot has been developed - a low-cost parallel kinematic with six DoF that 
couples two movers into a composite robotic platform. The 6D-Platform MagBot is designed to be
compatible with all industrial MagLev systems. Additionally, the MagBot can be autonomously dropped off or 
picked up by the movers using a docking station. The platform of the MagBot is controlled by the x-, y-, and :math:`\gamma`-axes of the movers.
To enable the development of motion planning approaches for Magnetic Robotics, a MuJoCo model of the 6D-Platform MagBot 
is integrated in the MagBotSim together with the inverse kinematics controller and the forward kinematics.

The 6D-Platform MagBot was introduced in our paper `From Transportation to Manipulation: Transforming Magnetic Levitation to Magnetic Robotics <https://doi.org/10.48550/arXiv.2603.01982>`_.

Kinematics without an Environment
---------------------------------
The existing MagBot class can calculate forward and inverse kinematics (FK and IK) without creating an environment or a MuJoCo model:

.. code-block:: python

    import numpy as np
    from magbotsim import SixDPlatformMagBotsAPM4330

    platform = SixDPlatformMagBotsAPM4330(num_magbots=1, num_movers=2)
    # Rows: (x, y, z, a, b, c); positions in m, Euler angles in rad.
    desired = np.array([[0.48, 0.48, 0.24, 0.1, -0.1, 0.2]])
    movers = platform.platformSetPose2MoverSetPose(desired.copy(), mover_z_d=0.001)
    reconstructed = platform.moverSetPose2PlatformSetPose(movers)

The methods accept batches of poses: platform poses have shape ``(N, 6)`` and mover poses have shape ``(N, 2, 6)``.
Movers are ordered by the alpha and beta connections; no environment mover indices are needed. The batch size comes from the input
arrays. FK uses the mover heights supplied in those arrays; both movers in a pair must have equal heights within 1e-9 m.
The existing geometry parameters, angle conventions and clipping rules remain in effect.

API References
--------------
The API references can be found here: :ref:`sixD_platform_magbot_api_reference`.

.. note::
    This MagBots class assumes that the MagBot is used with a Beckhoff XPlanar system and two APM4330-0000-0000 movers, because 
    the holes for the screws of mesh files "mover_to_mount_a.STL" and "mover_to_mount_a.STL" are designed for these types of movers.
    However, the 6D-Platform MagBot can also be used with other MagLev systems provided the movers have a similar or larger payload 
    capacity. Only the holes for the screws of the aforementioned mesh files may need to be adjusted.


Component List, CAD Files, and Assembly Instructions
----------------------------------------------------
A complete list of all components, CAD files, and assembly instructions can be found on the `website <https://sites.google.com/view/6d-platform-magbot?usp=sharing>`_.
