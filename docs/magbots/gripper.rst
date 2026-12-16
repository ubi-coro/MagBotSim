.. _gripper_magbot:

Gripper MagBot
==============

.. image:: ../_static/magbots/img_gripper_magbot.jpg
    :width: 40%
    :align: center

To enable grasping based solely on the MagLev system without the need for additional, expensive handling equipment, such as robot arms,
the Gripper MagBot has been developed - a low-cost parallel 6-DoF manipulator with a 1-DoF gripper that couples three MagLev movers. 
The Gripper MagBot is designed to be compatible with all industrial MagLev systems. Additionally, the MagBot can be autonomously dropped off or 
picked up by the movers using a docking station. The gripper of the MagBot is controlled by the x-, y-, and :math:`\gamma`-axes of the movers.
To enable the development of motion planning approaches for Magnetic Robotics, a MuJoCo model of the Gripper MagBot 
is integrated in the MagBotSim together with the inverse kinematics controller and the forward kinematics.

Kinematics without an Environment
---------------------------------
The existing MagBot class can calculate forward and inverse kinematics (FK and IK) without creating an environment or MuJoCo model:

.. code-block:: python

    import numpy as np
    from magbotsim import GripperMagBotsAPM4330, GripperMagBotsAPM4330Params

    gripper = GripperMagBotsAPM4330(
        num_magbots=1,
        num_movers=3,
        magbot_params=GripperMagBotsAPM4330Params(),
    )
    # Rows: (x, y, z, a, b, c, finger_distance); positions in m, Euler angles in rad.
    desired = np.array([[0.48, 0.48, 0.38, -0.3, 0.2, 0.0, 0.01]])
    movers = gripper.gripperSetPose2MoverSetPose(desired, z_m=0.001)
    reconstructed = gripper.moverSetPose2GripperSetPose(movers)

The methods accept batches of poses: gripper poses have shape ``(N, 7)`` and mover poses have shape ``(N, 3, 6)``.
Movers are ordered by connections 0, 1 and 2; no environment mover indices are needed. The batch size comes from the input arrays.
FK requires continuous (unwrapped) mover c-rotations. For full gripper c-revolutions, pass ``c_turns`` as described in the API reference.

The first FK/IK call that needs a finger conversion builds a temporary one-gripper MuJoCo model using the existing XML generators
and ``magbot_params``. It runs the existing finger calibration routine and retains the splines for subsequent calls. No environment,
viewer, stored calibration samples or calibration argument is needed. The constructor itself does not build a model. Initial calibration
requires model compilation and, with the current defaults, 25 samples with 400 simulation steps each.

``finger_distance_min`` and ``finger_distance_max`` are ``None`` before the first successful calibration. Afterwards they contain the
calibrated pad-distance limits in meters. Reading these attributes does not trigger calibration; a finger conversion or FK/IK call does.
If re-calibration fails, the last complete calibration and its limits remain unchanged.

In a simulation, ``update_cached_mujoco_data(model)`` calibrates the actual model, so subsequent FK/IK calls need no temporary model.
Refreshing the simulation model also refreshes the calibration. The two interpolation directions are approximate inverses;
finger-distance round trip tests use an absolute tolerance of 0.05 mm within the calibrated range. Existing clipping rules still apply,
so unreachable targets need not be recovered by FK.

API References
--------------
The API references can be found here: :ref:`gripper_magbot_api_reference`.

.. note::
    This MagBots class assumes that the MagBot is used with a Beckhoff XPlanar system and two APM4330-0000-0000 movers, because 
    the screw holes in the mover adapters are designed for these types of movers. However, the Gripper MagBot can also be used 
    with other MagLev systems provided the movers have a similar or larger payload capacity. Only the position of the screw 
    holes in the mover adapters must be aligned with the movers' design.
