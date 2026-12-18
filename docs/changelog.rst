Changelog
=========

Pre-Release v1.6.0a7 (2026-12-18)
---------------------------------

General
^^^^^^^
1. Reuse object coverage across observation, info and reward calculations in ``StateBasedGlobalPushingEnv`` and its
   derived environments when the object pose, goal and geometry are unchanged.
2. Added ``LongHorizonGlobalTrajectoryPlanningEnvB0Relative`` (``LongHorizonGlobalTrajectoryPlanningEnvB0Relative-v0``): the
   planning environment on the B0 layout with a relative observation, one block of values per mover seen from that mover
   (for a shared actor). See :ref:`lh_global_trajectory_planning_env`.

Bug Fixes
^^^^^^^^^
1. Fixed inconsistent pose and velocity feedback in mover impedance control by updating MuJoCo kinematics before each control cycle. 
   This also improves reproducibility when restoring simulation states.
2. Fixed joint state access for hinge, slide, ball and free joints by consistently using ``get_joint_addrs_and_ndims()``. 
   Updated the Panda Box example and tutorials accordingly.
3. Unified goal hold duration and success timing in global pushing environments using ``early_termination_steps``.
4. Fixed energy tracking and jerk estimation in ``LongHorizonGlobalTrajectoryPlanningEnv``.
5. Fixed stale goal positions in observations after goal resampling.
6. Aligned the table top with the bottom of the tiles and added supports beneath the optional profile frame
   to keep its top 65 mm above the tile surface across different tile thicknesses.
7. Fixed incorrect dynamics limiting after physical contacts by using measured velocities and commanded accelerations for 
   XY motion and C-axis rotation. Retained analytical C-axis braking.
8. Optimized boundary ray computation by caching static tile geometry and ray directions.

Release v1.5.0 (2026-12-15)
---------------------------

General
^^^^^^^
1. Updated ``StateBasedGlobalPushingEnv`` and its derived environments:
    - Added ``get_mover_set_acc()`` to retrieve commanded mover accelerations.
    - Updated observations to include desired accelerations when ``learn_jerk=True``.
    - Updated dynamics limiting to use commanded velocities and accelerations.
    - Implemented analytical braking distance calculations for C-axis rotation.
    - Added ``get_boundary_rays()`` to expose unscaled, unclipped boundary distances in meters while preserving existing object-centric observations.
2. Updated ``StateBasedStaticObstaclePushingEnv`` and ``LongHorizonGlobalTrajectoryPlanningEnv``:
    - Use commanded velocities and accelerations for dynamics limiting.
    - Include desired accelerations in observations when ``learn_jerk=True``.
    - Added ``get_mover_set_acc()`` to retrieve commanded XY accelerations.

Bug Fixes
^^^^^^^^^
1. Fixed bugs in ``StateBasedGlobalPushingEnv`` and its derived environments:
    - Fixed incorrect C-axis actuator scaling and jerk integration in pushing environments.
    - Fixed mover instability during C-axis rotation by decoupling yaw from the impedance controller.
    - Fixed inconsistent object orientation measurements by applying the same yaw noise to both sine and cosine components.

Release v1.4.0 (2026-12-14)
---------------------------

General
^^^^^^^
1. Added optional, collision-enabled profile frames around exposed tile edges,
   including inner holes, through ``use_profile_frame``. The profile and cover tops are 0.065 m (6.5 cm) above the tile surface.
2. Updated ``StateBasedGlobalPushingEnv``:
    - Added H-, E-, and O-shaped objects and equilateral triangular prisms with configurable dimensions and mass.
    - Added random object type selection on reset from a configured list, with explicit reset overrides taking precedence.
    - Fixed pose reward calculations to use the geometry stored with each transition, independently of the current episode’s object type.
3. Added ``check_mover_rotation()`` and ``full_rotation_possible()`` to ``BasicMagBotEnv`` to check rotation limitations that some
   MagLev systems may have: a full 360° rotation is only possible within a tolerance ``tol`` around configurable rotation points
   (``rotation_points``). At all other positions, the yaw may deviate at most ``max_yaw_deviation`` (default: ±10°) from the nearest
   multiple of 90°. By default, ``get_default_tile_rotation_points()`` provides one possible variant of such a limitation 
   (Beckhoff XPlanar APS4322-0000-0000 tiles): the center, corners, and edge midpoints of a tile, if the mover fully covers existing tiles 
   there, i.e. not at the border of the tile layout or next to absent tiles. The rotation points can be specified via the 
   ``rotation_points`` parameter of ``BasicMagBotEnv``, ``BasicMagBotSingleAgentEnv``, and ``BasicMagBotMultiAgentEnv``.
4. Improved the stability of 6D-Platform MagBots during platform C-axis rotation.
5. Unified the coupling between mover rotation and end-effector motion across 6D-Platform and Gripper MagBots. Updated MagBot tutorial accordingly.
6. Gripper MagBot: Improve integral windup and mover actuator assignment. Add validation for non-finite pose inputs and unequal connection gear ratios.
7. Improve pushing environments:
    - Add optional object-centric observations and precision bonuses
    - Add HER-compatible goal-feature relabeling and a usage tutorial.
    - Optimize mover control, collision checks, rectangle vertex calculations, and dynamics limiting.
    - Prevent unintended changes to MuJoCo body positions.
    - Fix object coverage calculations and reset goal initialization.
    - Added ``require_mover_clearance`` to pushing environments. By default, sampled object start and goal poses leave conservative room for movers to pass. 
      Disabling it allows poses closer to outer boundaries and holes while keeping the full object footprint inside the system.
    - Explicit reset poses supplied through ``options`` override the additional clearance requirement while preserving collision checks, boundary containment, 
      and the minimum object–goal distance.
    - Added `mover_boundary_distances`, `object_boundary_distance`, and `object_goal_boundary_distance` to the info dictionary. 
      Values measure the minimum footprint-to-boundary distance, including holes, and return zero at contact or beyond the boundary.
    - Add ``precision_ramp_start`` (default: 0.8) and ``max_reset_attempts`` (default: 1000) as constructor arguments across pushing
      environments and their benchmark variants.
8. Added forward kinematics (purely geometric, assuming an ideal, rigid mechanism) for the Gripper and 6D-Platform MagBots:
    - ``GripperMagBotsAPM4330.moverSetPose2GripperSetPose()`` calculates the gripper pose, including finger distance, from mover poses
      with continuous (unwrapped) mover c-rotations. ``c_turns`` specifies full turns relative to the raw angle from the mover positions.
      ``finger_angle_to_distance()`` provides an approximate inverse of ``finger_distance_to_angle()`` using the finger calibration.
    - ``SixDPlatformMagBotsAPM4330.moverSetPose2PlatformSetPose()`` calculates the platform pose from the mover poses.
      ``moverDist2PlatformZPos()`` calculates platform heights from mover distances and heights. It clips distances to the allowed
      range and requires both input arrays to have the same shape.
9. Added flexible mover coupling for Gripper and 6D-Platform MagBots through the shared ``CouplableMagBots`` base class:
    - Movers can now be attached to or detached from a MagBot's rail mounts during the simulation using ``attach_mover()`` and
      ``detach_mover()``. Enable this dynamic mode by creating the MagBot without assigning movers. For a fixed assignment (static mode),
      specify the mover indices when creating the MagBot, as before. Only attached movers control the MagBot's end-effector motion.
    - Both MagBot constructors now require ``num_movers`` as their second argument.
    - Mover yaw actuators and welds are now named ``magbot_mover_actuator_c_{idx_mover}`` and
      ``mover_weld_m{idx_mover}_c{idx_c}_{idx_magbot}``; controller integral terms are stored per mover.

   See :ref:`mover_coupling_api_reference` for coupling modes and yaw conventions.
10. ``MoverImpedanceController.set_joint_mask()`` optionally sets the controls of disabled DoFs to zero (``data``)
11. 6D-Platform MagBot: Standardize platform connection order to A=0 and B=1
12. Added docking stations for MagBot pick-up and put-back (``GripperMagBotAPM4330DockingStation``, ``SixDPlatformMagBotAPM4330DockingStation``),
    handover between stations and movers via ``DockingHandover``, and optional collision proxies via ``station_proxies``.
    See :ref:`reconfigurability_api_reference`.
13. Enable forward and inverse kinematics without creating a ``BasicMagBotEnv`` instance using the existing MagBot classes, with automatic Gripper finger calibration.
14. Add model-free collision and rotation checks to ``BasicMagBotEnv``

Bug Fixes
^^^^^^^^^
1. Fixed initialization of ``BasicMagBotMultiAgentEnv``.
2. Fixed some minor discontinuity issues in edge cases:
    - Numerical rounding issue for z_p_min (in ``GripperMagBotsAPM4330Params``)
    - Finger distance to angle calculation now became c2 smooth (in ``GripperMagBotsAPM4330``)
3. Fixed stale rendering resources in ``MujocoViewerCollection`` after model reloads, which could
   cause missing objects or incorrectly displayed meshes.
4. Fix damping calculation for rotational component together with corresponding env examples (in ``MoverImpedanceController``)

Release v1.3.0 (2026-09-11)
---------------------------

General
^^^^^^^
1. Add Gripper MagBot including inverse kinematics controller
2. Update mujoco utils for compatibility with latest MuJoCo versions (3.12.0 and 3.13.0)

Release v1.2.0 (2026-07-18)
---------------------------

Bug Fixes
^^^^^^^^^
1. Fixed wrong joint position in 6D-Platform MagBot model.
2. Fixed wrong offset in 6D-Platform MagBot model.
3. Updated stl files for 6D-Platform MagBot model.

Release v1.1.0 (2026-05-08)
---------------------------

General
^^^^^^^
1. The ``_step_callback`` of the ``BasicMagBotSingleAgentEnv`` now returns the possibly modified action instead of None.
2. Added support for Python 3.14
3. The ``StateBasedGlobalPushingEnv`` and all related pushing environments, such as ``StateBasedPushBoxEnv``, ``StateBasedPushTEnv``,
   ``StateBasedPushLEnv``, and ``StateBasedPushXEnv`` now also support the rotation of the movers around the 
   z-axis (:math:`\gamma`-rotation) to establish more stable contacts with the object. It is possible, but not necessary, to specify 
   a limit for the :math:`\gamma`-rotation.

Performance
^^^^^^^^^^^
1. Added spatial hashing for mover-mover collision detection.
2. Precompute per-tile wall-segment lookup table for wall collision checks.
3. Added fast paths for uniform mover sizes and complete tile layouts in ``qpos_is_valid``.
4. Cached episode-level Shapely polygons in ``StateBasedGlobalPushingEnv`` to avoid rebuilding them on every step.
5. Removed ``scipy`` dependency and optimize rectangle vertex calculation in ``geometry_2D_utils``.

Bug Fixes
^^^^^^^^^
1. Fixed wrong mover bumper mass and corresponding examples in the documentation
2. Fixed wrong gainprm in all RL environments
3. Ensured correct maximum dynamics of the actions (RL environments). This is fixed by using the ``_step_callback``.

------------------------------------------------------------------------------------------------------------------------------------

Release v1.0.3 (2026-03-25)
---------------------------

General
^^^^^^^
1. Fixed bug in ``StateBasedGlobalPushingEnv-v0``
2. Updated RL examples

------------------------------------------------------------------------------------------------------------------------------------

Release v1.0.2 (2026-02-27)
---------------------------

General
^^^^^^^
1. Added the 6D-Platform MagBot (``SixDPlatformMagBotsAPM4330``)
2. Added tutorial on how to add MagBots to custom environments
3. Added example environments with MagBots (``SixDPlatformMagBotApplicationExampleEnv`` and ``SixDPlatformMagBotExampleEnv``)

------------------------------------------------------------------------------------------------------------------------------------

Release v1.0.1 (2025-11-24)
---------------------------

General
^^^^^^^
1. Used MuJoCo functions in ``MoverImpedanceController`` instead of ``scipy.spatial.transform.Rotation`` (better performance, but ``scipy.spatial.transform.Rotation`` is not completely replaced)
2. Added benchmark environments
3. Added ``StateBasedPushXEnv-v0`` and ``StateBasedPushLEnv-v0``
4. Updated throughput calculation in pushing environments and update benchmark results accordingly

------------------------------------------------------------------------------------------------------------------------------------

Release v1.0.0 (2025-11-08)
---------------------------

General
^^^^^^^
1.  Added the basic environments: ``BasicMagBotEnv``, ``BasicMagBotSingleAgentEnv``, ``BasicMagBotMultiAgentEnv``
2.  Added the following example environments for trajectory planning and object manipulation:
    ``LongHorizonGlobalTrajectoryPlanningEnv-v0``, ``StateBasedStaticObstaclePushingEnv-v0``, ``StateBasedGlobalPushingEnv-v0``,
    ``StateBasedPushBoxEnv-v0``, ``StateBasedPushTEnv-v0``
3.  Added a ``MoverImpedanceController`` that solves a position and orientation task
4.  Added the ``MujocoOffScreenViewer``: an extension of the Gymnasium OffScreenViewer that allows to also specify the groups
    of geoms to be rendered by the off-screen renderer
5.  Added the ``MujocoViewerCollection``: a manager for all renderers in a MuJoCo environment
6.  Added the ``Matplotlib2DViewer``: a simple viewer that displays the tile and mover configuration together with the mover
    collision offsets for debugging and analyzing planning tasks
7.  Added auxiliary functions for MuJoCo, collision checking and rotations
8.  Added benchmarks and latest results for trajectory planning and object pushing
9.  Added tutorials and examples on how to use MagBotSim
