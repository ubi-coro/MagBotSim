.. _state_based_global_pushing_env:

State-Based Global Pushing Environment
======================================

.. raw:: html

    <div style="display: flex; gap: 15px; justify-content: center; flex-wrap: wrap;">

      <iframe width="320" height="180"
            src="https://www.youtube.com/embed/Y0U1cEfCQ9A?autoplay=1&mute=1&loop=1&playlist=Y0U1cEfCQ9A"
            frameborder="0"
            allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture"
            allowfullscreen></iframe>

      <iframe width="320" height="180"
            src="https://www.youtube.com/embed/GEhNS9mKXW8?autoplay=1&mute=1&loop=1&playlist=GEhNS9mKXW8"
            frameborder="0"
            allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture"
            allowfullscreen></iframe>
    </div>
    <br>

The ``StateBasedGlobalPushingEnv`` is an object manipulation environment designed for reinforcement learning with MagLev systems.
This environment allows agents to learn pushing tasks with various object shapes and supports both position-only and pose learning modes.
The term 'global' indicates that a global rather than a local motion planning strategy is learned.

The aim is to push an object with one or more movers to the desired goal position and/or orientation without collisions. A collision is
detected, if any two movers collide or if at least one mover leaves the tiles (think of this as a collision with a wall). Starting
positions of movers and objects, as well as object properties and goal configurations, are randomized at the start of each episode to
ensure diverse training scenarios. The agent controls the movers by specifying either the jerk or acceleration. In this environment,
positions, velocities, accelerations, and jerks have the units m or rad, m/s or rad/s, m/s² or rad/s², and m/s³ or rad/s³, respectively.

The rotation around the z-axis is denoted with :math:`\gamma` in the documentation, but we use c instead of :math:`\gamma` in the code
to keep variable names simple.

Observation Space
-----------------

With ``object_centric_obs=False`` (the default), ``observation`` contains the poses of all movers,
followed by their velocities and, when ``learn_jerk=True``, their desired accelerations.
Each block follows mover order. Pose and velocity measurements include the noise configured
by ``std_noise``. Desired accelerations are provided without additional measurement noise.

================ =============================================================================================================
Key              Value
================ =============================================================================================================
observation      - if ``learn_jerk=True`` and ``learn_mover_c_rotation=False``:
                   a numpy array of shape (num_movers * 6,) containing the current (x,y)-position, (x,y)-velocities, and
                   desired (x,y)-accelerations of each mover
                 - if ``learn_jerk=True`` and ``learn_mover_c_rotation=True``:
                   a numpy array of shape (num_movers*10,) containing the current (x,y)-position, (sin(yaw), cos(yaw)),
                   (x,y, :math:`\gamma`)-velocities, and desired (x,y, :math:`\gamma`)-accelerations of the movers
                 - if ``learn_jerk=False`` and ``learn_mover_c_rotation=False``:
                   a numpy array of shape (num_movers * 4,) containing the current (x,y)-position and (x,y)-velocities of
                   each mover
                 - if ``learn_jerk=False`` and ``learn_mover_c_rotation=True``:
                   a numpy array of shape (num_movers*7,) containing the current (x,y)-position, (sin(yaw), cos(yaw)),
                   and (x,y, :math:`\gamma`)-velocities of the movers
achieved_goal    - if ``learn_pose=False``:
                   a numpy array of shape (2,) containing the current (x,y)-position of the object
                 - if ``learn_pose=True``:
                   a numpy array of shape (4,) containing the current (x,y)-position and the sine, cosine of the object's yaw
desired_goal     - if ``learn_pose=False``:
                   a numpy array of shape (2,) containing the desired (x,y)-position of the object
                 - if ``learn_pose=True``:
                   a numpy array of shape (4,) containing the desired (x,y)-position and the sine, cosine of the object's yaw
================ =============================================================================================================

With ``object_centric_obs=True``, the ``observation`` entry instead has shape
``(20 + 16 * num_movers,)``. The ``achieved_goal`` and ``desired_goal`` entries
remain unchanged. With ``object_centric_obs=True``, the observation contains:

- The object's yaw as sine and cosine, angular velocity about its local z-axis,
  and linear velocity expressed in the object frame.
- The goal position relative to the object, the sine and cosine of the yaw error,
  the distance to the goal, the absolute yaw error, and the coverage.
- Eight directional clearance features measured from the object's origin.
- For each mover: its world-frame velocity, object-frame position, distance to
  the object's origin, gap to the object, nearest object-boundary point expressed
  in the object frame, and eight directional clearance features accounting for
  an axis-aligned mover footprint.

The clearance directions are fixed in the world frame at 45-degree intervals.
Distances are capped at 1 m before scaling. The features are scaled, but the
observation is not strictly bounded to [-1, 1]. The current implementation supports ``object_centric_obs=True`` only with
``learn_pose=True``, ``learn_jerk=False``, and ``learn_mover_c_rotation=False``.

When using hindsight experience replay, the goal-dependent entries 5-11 must
be recomputed after changing the desired goal. See :ref:`her_goal_features`.
The provided relabeling method assumes the same object geometry across the
replayed episodes.

Action Space
------------

The action space is continuous and has dimensionality ``num_movers`` * 2 if ``learn_mover_c_rotation=False``, and ``num_movers`` * 3 otherwise. Actions directly specify the desired dynamic values
within the configured limits.

If ``learn_jerk=True`` and ``learn_mover_c_rotation=False``, an action

.. math::
    a_j = [a_{j1x}, a_{j1y}, ..., a_{jNx}, a_{jNy}]^T

represents the desired jerks for N movers in x- and y-directions (unit: m/s³).

If ``learn_jerk=True`` and ``learn_mover_c_rotation=True``, an action

.. math::
    a_j = [a_{j1x}, a_{j1y}, a_{j1\gamma}, ..., a_{jNx}, a_{jNy}, a_{jN\gamma}]^T

represents the desired jerks for N movers in x- and y-directions (unit: m/s³), as well as the :math:`\gamma`-rotation (unit: rad/s³).

If ``learn_jerk=False`` and ``learn_mover_c_rotation=False``, an action

.. math::
    a_a = [a_{a1x}, a_{a1y}, ..., a_{aNx}, a_{aNy}]^T

represents the desired accelerations for N movers in x- and y-directions (unit: m/s²).

If ``learn_jerk=False`` and ``learn_mover_c_rotation=True``, an action

.. math::
    a_a = [a_{a1x}, a_{a1y}, a_{a1\gamma}, ..., a_{aNx}, a_{aNy}, a_{aN\gamma}]^T

represents the desired accelerations for N movers in x- and y-directions (unit: m/s²), as well as the :math:`\gamma`-rotation (unit: rad/s²).

.. note::
   The x,y acceleration or jerk vector of each mover is limited by its Euclidean
   norm using ``a_max_xy`` or ``j_max_xy``. The rotational component is limited
   separately using ``a_max_c`` or ``j_max_c``.

   The environment may adjust commands to enforce velocity,
   acceleration, and optional :math:`\gamma`-position limits. Discrete integration
   and simulation dynamics can cause small deviations from the configured limits.

Immediate Rewards
-----------------

The reward is selected as follows:

- **Collision**: If a mover-mover or mover-wall collision occurs, the reward is
  ``collision_penalty`` (default: -10.0).
- **Position learning** (``learn_pose=False``) or **sparse pose learning**
  (``use_sparse_pose_reward=True``): Without a collision, the reward is
  ``object_at_goal_reward`` (default: +1.0) when the goal is reached and
  ``per_step_penalty`` (default: -0.01) otherwise.
- **Dense pose learning** (``learn_pose=True`` and
  ``use_sparse_pose_reward=False``): Without a collision, positive coverage is
  returned directly as the reward. If coverage is zero, the reward is
  ``per_step_penalty``. ``object_at_goal_reward`` is ignored.

The step penalty is therefore a fallback reward, not an additional penalty
subtracted from every reward.

An optional ``precision_bonus`` adds an extra reward in dense pose learning:

- No bonus is added at coverage <= ``precision_ramp_start`` (default: 0.8).
- Between ``precision_ramp_start`` and ``min_coverage``, the bonus increases linearly from
  zero to ``precision_bonus``.
- At coverage >= ``min_coverage``, the total additional bonus is
  ``2 * precision_bonus``.

The precision bonus defaults to 0.0, requires ``0 <= precision_ramp_start < min_coverage``, and is
never added when a collision occurs.

Goal achievement criteria:

- **Position mode** (``learn_pose=False``): Object position must be within ``max_position_err`` distance of the goal
- **Pose mode** (``learn_pose=True``): Object must achieve at least ``min_coverage`` overlap ratio with the desired pose

Episode Termination and Truncation
-----------------------------------

Episodes terminate under the following conditions:

1. **Early termination**: When ``early_termination_steps`` is set and the object remains at goal for the specified number of consecutive steps
2. **Time limit**: Episodes are truncated after reaching the maximum number of steps (typically managed by Gymnasium's TimeLimit wrapper)
3. **Collision**: Episodes terminate immediately when a collision occurs.

``info['steps_at_goal']`` counts consecutive collision-free steps that meet the goal criterion.
The count starts at zero on reset. With a positive ``early_termination_steps``, ``info['is_success']``
becomes true when the count reaches that threshold. With ``None``, each collision-free step at
the goal counts as a success and the episode continues. Rewards still use the current step's goal criterion.

``info['time_to_success_s']`` is -1 until the first success. It then reports the elapsed simulation
time in seconds, including the required hold time.

.. note::
    The term 'episode steps' refers to the number of calls to ``env.step()``. Each step consists of ``num_cycles`` MuJoCo
    simulation steps.

Environment Reset
-----------------

When the environment is reset, the following randomization occurs:

1. **Object properties**: A type is sampled when ``object_type`` is a list; a string keeps the type fixed.
   Dimensions and mass are sampled from ``object_ranges``; orientations are randomized. Reset options override these choices.
2. **Object placement**: Start and goal positions are randomly chosen within valid boundaries
3. **Mover placement**: Initial positions are sampled ensuring collision-free placement
4. **Collision avoidance**: The system ensures sufficient distance between movers and objects, and between object start/goal positions

All position inputs and samples are center coordinates. Reset checks the complete
footprints, including their orientations, against outer edges and holes caused by
missing tiles. It ensures:

- No initial collisions between movers and walls, i.e. each mover is above a tile
- No initial collisions between movers and the object
- Object start and goal footprints lie fully inside the system
- More than 0.15 m between object start and goal centers

``require_mover_clearance=True`` (default) additionally reserves conservative room
for the largest mover, including its safety margins, around both sampled object
and goal footprints. Set it to ``False`` to also allow near-edge poses; interior
poses remain possible in both modes. Mover boundary constraints stay unchanged.

``reset(options=...)`` accepts ``object_xy_start_pos``, ``object_xy_goal_pos``
(each shape ``(2,)``), and ``mover_xy_start_pos`` (shape ``(num_movers, 2)``).
Fixed object/goal positions override only the extra passage clearance. They must
still pass containment, collision and minimum start-to-goal distance checks;
missing positions are sampled. Movers may overlap the virtual goal footprint.
Invalid fixed poses or unsuccessful bounded sampling raise ``ValueError``.

Boundary Distances in Info
--------------------------

Both ``reset()`` and ``step()`` report these distances in meters:

- ``mover_boundary_distances``: one value per mover, in mover order.
- ``object_boundary_distance``: the current object's distance.
- ``object_goal_boundary_distance``: the object's distance at its goal pose.

Each value is the smallest distance from the actual footprint to any outer or
hole boundary, accounting for size and yaw, without observation noise or added
safety margins. These are **not center distances**. Contact or any part extending
outside the system gives ``0``. The goal uses the object footprint even when its
visible marker is a sphere.

Object Shapes
-------------

The environment supports ten different object shapes:

- **square_box**: Square box with equal width and height
- **box**: Rectangular box with different width and height
- **cylinder**: Cylindrical object
- **t_shape**: T-shaped object composed of multiple box segments
- **l_shape**: L-shaped object with vertical and horizontal segments
- **plus_shape**: Plus/X-shaped object with perpendicular segments
- **h_shape**: H-shaped object with two vertical bars and a central crossbar
- **e_shape**: E-shaped object with a left vertical bar and three horizontal bars
- **o_shape**: Rectangular frame with an open center
- **triangle**: Solid equilateral triangular prism, pointing along local +y

.. figure:: ../_static/envs/img_objects_isometric.png
   :align: center
   :width: 40%

   Overview of the ten object types.

By default, the object type is fixed to a square box, and its dimensions and mass
are fixed. Start and goal orientations are randomized at reset.
To use the environment with another fixed object shape, set ``object_type`` to one of the strings listed above.
Alternatively, pass a nonempty list such as ``object_type=['t_shape', 'e_shape', 'triangle']``.
Each reset samples uniformly over the list entries using the environment RNG; consecutive episodes may use the same type.

An explicit ``reset(options={'object_type': 'o_shape'})`` always takes precedence, even when the type is outside the list.
The override applies to that episode only. The next reset without a type override returns to the original fixed type or list.
Strings and single-entry lists use the same seeded sampling behavior. Empty lists, unsupported names, and non-string
reset overrides are rejected with assertions. The currently selected type is available as ``env.unwrapped.object_type``
when using Gymnasium wrappers.

These object shapes are parameterized with min and max values (min, max), and the environment automatically
selects new object parameters at random if min < max applies for a parameter range. The parameter ranges can
be changed by setting new values using ``object_ranges``.

The following object parameters can be configured:

- **w**: Width of the object (or object segments) in m (default: (0.06, 0.06))
- **h**: Height of the object (or object segments) in m (default: (0.06, 0.06))
- **r**: Radius for cylindrical objects in m (default: (0.02, 0.02))
- **s**: Segment width for composite shapes (T, L, plus) in m (default: (0.02, 0.02))
- **d**: Depth parameter for segment positioning in composite shapes in m (default: (0.05, 0.05))
- **mass**: Mass of the object in kg (default: (0.3, 0.3))

Without custom ``object_ranges``, H, E, and O use ``segment_width=(0.01, 0.01)``
for 2 cm thick bars; the other shapes keep their existing defaults.
Custom ranges are used as supplied. As before, supply all six keys when defining
custom ranges, for example by copying ``DEFAULT_OBJECT_RANGES``.
Reset options such as ``object_width``, ``object_height``, ``object_depth``,
``object_segment_width``, and ``object_mass`` override the corresponding sampled values.

For the triangle, the side length is ``2 * width`` and its full height is
``sqrt(3) * width``. Its half-height is derived automatically.
Letter bars must leave open gaps: H requires ``width > 2 * segment_width`` and ``height > segment_width``;
E requires ``width > segment_width`` and ``height > 3 * segment_width``; O requires
both ``width`` and ``height`` to exceed ``2 * segment_width``. Invalid samples or
reset overrides raise ``ValueError`` rather than resizing the bars automatically.

.. figure:: ../_static/envs/img_object_geometry_labeled.png
   :align: center
   :width: 40%

Basic Usage
-----------
The following example shows how to train an agent using `Stable-Baselines3 <https://stable-baselines3.readthedocs.io/en/master/>`_. To use the example, please install Stable-Baselines3 as
described in the `documentation <https://stable-baselines3.readthedocs.io/en/master/guide/install.html>`_.

.. note::
    This is a simplified example that is not guaranteed to converge, as the default parameters are used. However, it is important to note that
    the parameter ``copy_info_dict`` is set to ``True``. This way, it is not necessary to check for collision again to compute the reward when a
    transition is relabeled by HER, since the information is already available in the ``info``-dict.


.. code-block:: python

    import numpy as np
    import gymnasium as gym
    from stable_baselines3 import SAC, HerReplayBuffer
    import magbotsim

    gym.register_envs(magbotsim)

    render_mode = None
    mover_params = {'size': np.array([0.113 / 2, 0.113 / 2, 0.012 / 2]), 'mass': 0.628}
    collision_params = {'shape': 'box', 'size': np.array([0.113 / 2 + 1e-6, 0.113 / 2 + 1e-6]), 'offset': 0.0, 'offset_wall': 0.0}
    env_params = {'mover_params': mover_params, 'collision_params': collision_params, 'render_mode': render_mode}

    env = gym.make('StateBasedGlobalPushingEnv-v0', **env_params)
    # copy_info_dict=True, as information about collisions is stored in the info dictionary to avoid
    # computationally expensive collision checking calculations when the data is relabeled (HER)
    model = SAC(
        policy='MultiInputPolicy',
        env=env,
        replay_buffer_class=HerReplayBuffer,
        replay_buffer_kwargs={'copy_info_dict': True},
        verbose=1
    )
    try:
        model.learn(total_timesteps=int(1e6))
    finally:
        env.close()


Version History
---------------
- v0: initial version of the environment

Parameters
----------
.. automodule:: magbotsim.rl_envs.object_manipulation.pushing.state_based_global_pushing_env
  :members:
  :no-index:
  :show-inheritance:
