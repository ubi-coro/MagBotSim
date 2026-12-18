############################################################
# Copyright (c) 2026 Cedric Grothues, Bielefeld University #
############################################################

from typing import Any

import gymnasium as gym
import numpy as np

from magbotsim.rl_envs.trajectory_planning.long_horizon_global_trajectory_planning_env import LongHorizonGlobalTrajectoryPlanningEnv


def _scale_position(offset: np.ndarray) -> np.ndarray:
    """Scale position offsets in meters by the reference distance of 0.5 m."""
    return offset / 0.5


def _goal_features(positions: np.ndarray, goals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute own goal features and other goal offsets for arrays of shape (..., num_movers, 2)."""
    error = goals - positions
    own = _scale_position(np.concatenate((error, np.linalg.norm(error, axis=-1, keepdims=True)), axis=-1))

    # Row i lists the other movers in cyclic order, starting with mover (i + 1) mod num_movers.
    num_movers = positions.shape[-2]
    others = (np.arange(num_movers)[:, None] + np.arange(1, num_movers)) % num_movers
    other_offsets = _scale_position(goals[..., others, :] - positions[..., :, None, :])
    return own, other_offsets


def relative_observation(
    positions: np.ndarray,
    velocities: np.ndarray,
    goals: np.ndarray,
    previous_actions: np.ndarray,
    table_size: np.ndarray,
    c_size: np.ndarray,
    a_max: float,
    v_max: float,
    layout_tiles: np.ndarray,
    offset_wall: float = 0.0,
) -> np.ndarray:
    """Compute one block of values per mover, each seen from that mover (see ``LongHorizonGlobalTrajectoryPlanningEnvRelative``).

    :param positions: a numpy array of shape (num_movers, 2) containing the (x,y)-positions of the movers
    :param velocities: a numpy array of shape (num_movers, 2) containing the (x,y)-velocities of the movers
    :param goals: a numpy array of shape (num_movers, 2) containing the (x,y) goal positions of the movers
    :param previous_actions: a numpy array of shape (num_movers, 2) containing the previous actions of the movers, in [-1, 1]
    :param table_size: a numpy array of shape (2,) containing the full grid dimensions in x and y [m], including missing tiles
    :param c_size: a numpy array of shape (2,) containing the x and y half-size of the collision box of a mover [m]
    :param a_max: the maximum acceleration [m/s²]
    :param v_max: the maximum velocity [m/s]
    :param layout_tiles: grid of present (1) and missing (0) tiles indexed by x and y
    :param offset_wall: inward offset of each wall used for wall collision detection [m]
    :return: a numpy array of shape ``(num_movers * (12 + 8 * (num_movers - 1)),)`` containing the blocks in mover order
    """
    # Observation scales [m]
    wall_scale = 0.1  # wall gaps
    pair_scale = 0.05  # gaps between movers
    margin_scale = 0.1  # stopping margins

    pos, vel = positions, velocities
    num_movers = pos.shape[0]
    own_goals, other_goals = _goal_features(pos, goals)
    # gaps between the collision box and the walls at -x, +x, -y, +y (0: touching)
    wall_clearance = c_size + offset_wall
    wall_gaps = np.concatenate([pos - wall_clearance, table_size - wall_clearance - pos], axis=1)[:, [0, 2, 1, 3]]
    if not layout_tiles.all():
        # A missing tile blocks motion along an axis if the mover overlaps it on the other axis.
        pitch = table_size / layout_tiles.shape
        missing_centers = (np.argwhere(layout_tiles == 0) + 0.5) * pitch
        delta = missing_centers - pos[:, None, :]
        gaps = np.abs(delta) - (pitch / 2 + wall_clearance)
        for axis in (0, 1):
            gap, cross_gap = gaps[:, :, axis], gaps[:, :, 1 - axis]
            # At contact or overlap, report penetration along the nearest face.
            blocked = (cross_gap <= 0) & (gap >= cross_gap)
            for side, sign in enumerate((-1, 1)):
                ahead = sign * delta[:, :, axis] > 0
                nearest = np.min(gap, axis=1, where=blocked & ahead, initial=np.inf)
                index = 2 * axis + side
                wall_gaps[:, index] = np.minimum(wall_gaps[:, index], nearest)

    # speed towards each wall and the smallest wall gap left after braking at a_max (negative: too late to stop)
    toward = np.maximum(vel[:, [0, 0, 1, 1]] * [-1, 1, -1, 1], 0.0)
    wall_margin = np.min(wall_gaps - toward**2 / (2 * a_max), axis=1, keepdims=True)
    parts = [
        own_goals,
        vel / v_max,
        np.tanh(wall_gaps / wall_scale),
        np.tanh(wall_margin / margin_scale),
        previous_actions,
    ]
    for k in range(1, num_movers):
        # the k-th next mover: mover (i + k) mod num_movers seen from mover i
        other_pos, other_vel = (np.roll(values, -k, axis=0) for values in (pos, vel))
        offset, rel_vel = other_pos - pos, other_vel - vel
        # two boxes overlap if they overlap along both axes: the gap is the larger axis gap
        axis_gaps = np.abs(offset) - 2 * c_size
        closing = np.maximum(-np.sign(offset) * rel_vel, 0.0)
        gap = np.max(axis_gaps, axis=1, keepdims=True)
        # the gap after both movers brake at a_max along each axis (optimistic: the norm of the acceleration is limited)
        margin = np.max(axis_gaps - closing**2 / (4 * a_max), axis=1, keepdims=True)
        parts += [
            _scale_position(offset),
            rel_vel / v_max,
            np.tanh(gap / pair_scale),
            np.tanh(margin / margin_scale),
            other_goals[:, k - 1],
        ]
    return np.concatenate(parts, axis=1).flatten()


class LongHorizonGlobalTrajectoryPlanningEnvRelative(LongHorizonGlobalTrajectoryPlanningEnv):
    """The LongHorizonGlobalTrajectoryPlanningEnv with one relative observation block per mover. A shared actor can control each mover
    from its own block.

    Each block contains 12 values for mover i and 8 values for each other mover, for a total of 36 values with 4 movers.

    - own values: goal error (goal - position) / 0.5 (2), goal distance / 0.5 (1), velocity / v_max (2), tanh(gap / 0.1) of
      the collision box to the walls at -x, +x, -y, +y (4), tanh(stopping margin / 0.1) to the walls (1), previous action (2);
    - per other mover j = (i + k) mod num_movers, k = 1, ..., num_movers - 1, in this order: offset / 0.5 (2), relative
      velocity / v_max (2), tanh(gap / 0.05) between the two collision boxes (1), tanh(stopping margin / 0.1) of the pair (1),
      goal of j relative to mover i / 0.5 (2).

    A stopping margin is the gap left after braking at a_max: from the wall gaps minus speed² / (2 a_max) towards each wall
    (the smallest), and from the axis gaps between two boxes minus closing speed² / (4 a_max) (both brake; the larger axis).
    The previous action is the action of the last step divided by a_max, in [-1, 1] (zero after a reset).

    The observation's 'observation' holds the blocks of all movers in mover order; 'achieved_goal' and 'desired_goal' are
    unchanged, so ``compute_reward()`` works as before. When relabeling goals with HER, call ``relabel_observation()``
    for both the current and next observations.

    Defaults (all others as in ``LongHorizonGlobalTrajectoryPlanningEnv``): 4 movers with a side length of 0.113 m and a mass
    of 0.63 kg, collision boxes of half-size 0.09 m (as benchmark B0), no reward per step (the default of -1 per step makes a
    collision (-20) better than a mover that waits longer than 20 steps), and no goal timeout. The collision shape must be a
    box of the same size for all movers. Both ``v_max_xy`` and ``a_max_xy`` must be finite and positive.

    :param layout_tiles: a numpy array of shape (num_tiles_x, num_tiles_y) with 1 for present tiles and 0 for missing tiles.
        Wall gaps include the edges of missing tiles.
    :param num_movers: the number of movers, defaults to 4
    :param kwargs: further parameters of ``LongHorizonGlobalTrajectoryPlanningEnv`` except ``learn_jerk``
    """

    def __init__(
        self,
        layout_tiles: np.ndarray,
        num_movers: int = 4,
        show_2D_plot: bool = False,
        mover_params: dict[str, Any] | None = None,
        collision_params: dict[str, Any] | None = None,
        reward_per_step: float = 0.0,
        timeout_steps: int | None = None,
        **kwargs: Any,
    ) -> None:
        if kwargs.get('learn_jerk', False):
            raise ValueError('The relative observation requires learn_jerk=False.')
        for name in ('v_max_xy', 'a_max_xy'):
            if name in kwargs and (not np.isfinite(kwargs[name]) or kwargs[name] <= 0):
                raise ValueError(f'{name} must be finite and positive for the relative observation, got {kwargs[name]}.')
        if mover_params is None:
            mover_params = {'size': np.array([0.113, 0.113, 0.012]) / 2, 'mass': 0.63}
        if collision_params is None:
            collision_params = {'shape': 'box', 'size': np.array([0.09, 0.09]), 'offset': 0.0, 'offset_wall': 0.0}
        super().__init__(
            layout_tiles=layout_tiles,
            num_movers=num_movers,
            show_2D_plot=show_2D_plot,
            mover_params=mover_params,
            collision_params=collision_params,
            reward_per_step=reward_per_step,
            timeout_steps=timeout_steps,
            **kwargs,
        )
        if self.c_shape != 'box' or np.shape(self.c_size) != (2,):
            raise ValueError('The relative observation requires a collision box of the same size for all movers.')
        self.table_size = np.array([np.max(self.x_pos_tiles) + self.tile_size[0], np.max(self.y_pos_tiles) + self.tile_size[1]])
        self.prev_action = np.zeros((self.num_movers, 2))
        self._own_dim = 12
        self._pair_dim = 8
        block_dim = self._own_dim + self._pair_dim * (self.num_movers - 1)
        self.observation_space = gym.spaces.Dict(
            {
                'observation': gym.spaces.Box(low=-np.inf, high=np.inf, shape=(self.num_movers * block_dim,), dtype=np.float64),
                'achieved_goal': self.observation_space['achieved_goal'],
                'desired_goal': self.observation_space['desired_goal'],
            }
        )

    def reset(self, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Reset the environment (see ``LongHorizonGlobalTrajectoryPlanningEnv.reset()``) and the previous actions."""
        self.prev_action = np.zeros((self.num_movers, 2))
        observation, info = super().reset(seed=seed, options=options)
        return self._relative(observation), info

    def step(self, action: np.ndarray) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        """Execute one step (see ``LongHorizonGlobalTrajectoryPlanningEnv.step()``) and store the action, clipped to the action
        space and divided by a_max, as the previous action.
        """
        action = np.clip(np.asarray(action, dtype=np.float64), -self.a_max_xy, self.a_max_xy)
        observation, reward, terminated, truncated, info = super().step(action)
        self.prev_action = action.reshape((self.num_movers, 2)) / self.a_max_xy
        return self._relative(observation), reward, terminated, truncated, info

    def relabel_observation(self, observation: np.ndarray, achieved_goal: np.ndarray, desired_goal: np.ndarray) -> np.ndarray:
        """Recompute the goal features of a stored relative observation or a batch of observations for HER.

        :param observation: the stored observation array of shape (observation_size,) or (batch_size, observation_size)
        :param achieved_goal: the stored mover positions of shape (2 * num_movers,) or (batch_size, 2 * num_movers)
        :param desired_goal: the new goal positions with the same shape as ``achieved_goal``
        :return: a copy of ``observation`` with the original shape and updated goal features
        """
        result = np.array(observation, copy=True, order='C')
        block_shape = (*result.shape[:-1], self.num_movers)
        blocks = result.reshape(*block_shape, result.shape[-1] // self.num_movers)
        positions = achieved_goal.reshape(*block_shape, 2)
        goals = desired_goal.reshape(*block_shape, 2)
        own_goals, other_goals = _goal_features(positions, goals)

        blocks[..., :3] = own_goals
        pairs = blocks[..., self._own_dim :].reshape(*block_shape, self.num_movers - 1, self._pair_dim)
        pairs[..., -2:] = other_goals
        return result

    def _relative(self, observation: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Replace the observation's 'observation' (the velocities) with the relative observation.

        :param observation: the observation of ``LongHorizonGlobalTrajectoryPlanningEnv``
        :return: the observation with the relative observation as 'observation'
        """
        observation['observation'] = relative_observation(
            positions=observation['achieved_goal'].reshape((self.num_movers, 2)),
            velocities=observation['observation'].reshape((self.num_movers, 2)),
            goals=observation['desired_goal'].reshape((self.num_movers, 2)),
            previous_actions=self.prev_action,
            table_size=self.table_size,
            c_size=self.c_size,
            a_max=self.a_max_xy,
            v_max=self.v_max_xy,
            layout_tiles=self.layout_tiles,
            offset_wall=self.c_size_offset_wall,
        )
        return observation
