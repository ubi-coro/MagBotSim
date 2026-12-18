.. _lh_global_trajectory_planning_relative_env:

Long-Horizon Global Trajectory Planning with Relative Observations
==================================================================

``LongHorizonGlobalTrajectoryPlanningEnvRelative`` is a variant of the :ref:`lh_global_trajectory_planning_env`.
As in the original environment, each mover receives a new goal as soon as it reaches its current one.
The observation contains a separate set of features for each mover, describing its own state, its goal, and the other
movers and their goals from its perspective. This allows the same policy to be applied independently to each mover.
The variant uses acceleration commands only. By default, a step without a collision or a goal earns zero reward.
The goal timeout is disabled by default, and ``gym.make()`` limits episodes to 250 steps.

Observation Space
-----------------
For :math:`n` movers, ``reset()`` and ``step()`` return an observation dictionary with three flat arrays in mover order.

- ``achieved_goal`` contains the measured (x, y) positions of all movers in meters, with :math:`2n` values.
- ``desired_goal`` contains their absolute (x, y) goal positions in meters, also with :math:`2n` values.
  When a mover reaches its goal, the returned observation already contains its new goal.
- ``observation`` contains :math:`n` blocks of :math:`12 + 8(n - 1)` values each. All vectors use the x and y axes of the base frame.

**Own state (first 12 values)**

The indices below use Python indexing within the block for mover :math:`i`. Position and velocity measurements include
the noise set by ``std_noise``.

============ ============================================= ==================================================
Index        Quantity                                      Stored value
============ ============================================= ==================================================
``0:2``      Offset to the goal (x, y)                     ``(goal_i - position_i) / 0.5``
``2``        Distance to the goal                          Euclidean distance divided by 0.5 m
``3:5``      Velocity (x, y)                               ``velocity_i / v_max_xy``
``5:9``      Wall gaps in order −x, +x, −y, +y             ``tanh(gap / 0.1)`` for each direction
``9``        Smallest stopping margin across all walls     ``tanh(margin / 0.1)``
``10:12``    Previous action (x, y)                        ``clipped_action_i / a_max_xy``, zero at reset
============ ============================================= ==================================================

**Next 8 values per other mover**

Starting at index 12, each group of eight describes another mover :math:`j` relative to mover :math:`i`.
The groups follow cyclic order. For example, with four movers, mover 2 sees movers 3, 0 and 1 in that order.
The indices below start at zero within each group.

============ ============================================= ==================================================
Index        Quantity                                      Stored value
============ ============================================= ==================================================
``0:2``      Relative position (x, y)                      ``(position_j - position_i) / 0.5``
``2:4``      Relative velocity (x, y)                      ``(velocity_j - velocity_i) / v_max_xy``
``4``        Gap between the two collision boxes           ``tanh(gap / 0.05)``
``5``        Stopping margin for the pair                  ``tanh(margin / 0.1)``
``6:8``      Other mover's goal relative to mover i (x, y) ``(goal_j - position_i) / 0.5``
============ ============================================= ==================================================

Gaps and stopping margins are in meters before scaling. Wall gaps account for the collision box, ``offset_wall``
and missing tiles. The gap between two boxes is the larger of the signed x and y gaps. Zero means contact,
and a negative gap means overlap. A stopping margin estimates the gap left after braking at ``a_max_xy``.
For a pair, the estimate assumes both movers brake.

Basic Usage
-----------
The benchmarks B0 to B9 set the tile layout and number of movers. In B3, the 144 values in ``obs['observation']``
form four rows of 36 values each.

.. code-block:: python

    import gymnasium as gym
    import magbotsim

    gym.register_envs(magbotsim)

    with gym.make('LongHorizonGlobalTrajectoryPlanningEnvRelativeB3-v0', render_mode=None) as env:
        obs, _ = env.reset(seed=0)
        blocks = obs['observation'].reshape(env.unwrapped.num_movers, -1)
        own = blocks[0, :12]                     # Mover 0
        others = blocks[0, 12:].reshape(-1, 8)   # Movers 1, 2 and 3 as seen by mover 0

For a custom layout, use ``LongHorizonGlobalTrajectoryPlanningEnvRelative-v0`` and pass ``layout_tiles`` to ``gym.make()``.

.. note::
    Changing ``desired_goal`` during Hindsight Experience Replay (HER) leaves the original goal offsets and distances
    in ``observation``. After setting the new goals in both ``obs`` and ``next_obs``, recompute these features using
    the mover positions stored in each observation.

    .. code-block:: python

        for sample in (obs, next_obs):
            sample['observation'] = env.unwrapped.relabel_observation(
                sample['observation'], sample['achieved_goal'], sample['desired_goal']
            )

    The method accepts a single observation or a batch and returns a copy with only the goal features updated.
    It does not sample new goals. For a Stable-Baselines3 replay buffer example, see :ref:`her_goal_features`.

Version History
---------------
- v0: initial version of the environment

Parameters
----------
.. automodule:: magbotsim.rl_envs.trajectory_planning.long_horizon_global_trajectory_planning_relative_env
  :members:
  :no-index:
  :show-inheritance:
