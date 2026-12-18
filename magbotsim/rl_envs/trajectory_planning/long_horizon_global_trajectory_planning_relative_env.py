############################################################
# Copyright (c) 2026 Cedric Grothues, Bielefeld University #
############################################################

from typing import Any

import gymnasium as gym
import numpy as np

from magbotsim.rl_envs.trajectory_planning.long_horizon_global_trajectory_planning_env import LongHorizonGlobalTrajectoryPlanningEnv
from magbotsim.utils.benchmark_utils import BENCHMARK_PLANNING_LAYOUTS

# scales of the relative observation [m]; every value is about in [-1, 1]
POS_SCALE = 0.5  # positions, offsets and goals
WALL_SCALE = 0.1  # wall gaps, inside tanh: fine near a wall
PAIR_SCALE = 0.05  # gaps between two movers, inside tanh
MARGIN_SCALE = 0.1  # stopping margins, inside tanh
OWN_DIM, PAIR_DIM = 12, 8  # values per mover: own values, values per other mover


def relative_observation(
    positions: np.ndarray,
    velocities: np.ndarray,
    goals: np.ndarray,
    previous_actions: np.ndarray,
    table_size: np.ndarray,
    c_size: np.ndarray,
    a_max: float,
    v_max: float,
    offset_wall: float = 0.0,
) -> np.ndarray:
    """Compute one block of values per mover, each seen from that mover (see ``LongHorizonGlobalTrajectoryPlanningEnvB0Relative``).

    :param positions: a numpy array of shape (num_movers, 2) containing the (x,y)-positions of the movers
    :param velocities: a numpy array of shape (num_movers, 2) containing the (x,y)-velocities of the movers
    :param goals: a numpy array of shape (num_movers, 2) containing the (x,y) goal positions of the movers
    :param previous_actions: a numpy array of shape (num_movers, 2) containing the previous actions of the movers, in [-1, 1]
    :param table_size: a numpy array of shape (2,) containing the size of the rectangular tile layout in x and y [m]
    :param c_size: a numpy array of shape (2,) containing the x and y half-size of the collision box of a mover [m]
    :param a_max: the maximum acceleration [m/s²]
    :param v_max: the maximum velocity [m/s]
    :param offset_wall: inward offset of each wall used for wall collision detection [m]
    :return: a numpy array of shape (num_movers * (OWN_DIM + PAIR_DIM * (num_movers - 1)),), the blocks in mover order
    """
    pos, vel, goal = positions, velocities, goals
    num_movers = pos.shape[0]
    error = goal - pos
    # gaps between the collision box and the walls at -x, +x, -y, +y (0: touching)
    wall_clearance = c_size + offset_wall
    wall_gaps = np.concatenate([pos - wall_clearance, table_size - wall_clearance - pos], axis=1)[:, [0, 2, 1, 3]]
    # speed towards each wall and the smallest wall gap left after braking at a_max (negative: too late to stop)
    toward = np.maximum(vel[:, [0, 0, 1, 1]] * [-1, 1, -1, 1], 0.0)
    wall_margin = np.min(wall_gaps - toward**2 / (2 * a_max), axis=1, keepdims=True)
    parts = [
        error / POS_SCALE,
        np.linalg.norm(error, axis=1, keepdims=True) / POS_SCALE,
        vel / v_max,
        np.tanh(wall_gaps / WALL_SCALE),
        np.tanh(wall_margin / MARGIN_SCALE),
        previous_actions,
    ]
    for k in range(1, num_movers):
        # the k-th next mover: mover (i + k) mod num_movers seen from mover i
        other_pos, other_vel, other_goal = (np.roll(values, -k, axis=0) for values in (pos, vel, goal))
        offset, rel_vel = other_pos - pos, other_vel - vel
        # two boxes overlap if they overlap along both axes: the gap is the larger axis gap
        axis_gaps = np.abs(offset) - 2 * c_size
        closing = np.maximum(-np.sign(offset) * rel_vel, 0.0)
        gap = np.max(axis_gaps, axis=1, keepdims=True)
        # the gap after both movers brake at a_max along each axis (optimistic: the norm of the acceleration is limited)
        margin = np.max(axis_gaps - closing**2 / (4 * a_max), axis=1, keepdims=True)
        parts += [
            offset / POS_SCALE,
            rel_vel / v_max,
            np.tanh(gap / PAIR_SCALE),
            np.tanh(margin / MARGIN_SCALE),
            (other_goal - pos) / POS_SCALE,
        ]
    return np.concatenate(parts, axis=1).flatten()


class LongHorizonGlobalTrajectoryPlanningEnvB0Relative(LongHorizonGlobalTrajectoryPlanningEnv):
    """The planning environment on the layout of benchmark B0 (4x3 tiles) with a relative observation: one block of values
    per mover, each seen from that mover, so that one policy (a shared actor) can control every mover from its own block.

    Block of mover i (OWN_DIM + PAIR_DIM * (num_movers - 1) values; 36 for 4 movers):

    - own values: goal error (goal - position) / 0.5 (2), goal distance / 0.5 (1), velocity / v_max (2), tanh(gap / 0.1) of
      the collision box to the walls at -x, +x, -y, +y (4), tanh(stopping margin / 0.1) to the walls (1), previous action (2);
    - per other mover j = (i + k) mod num_movers, k = 1, ..., num_movers - 1, in this order: offset / 0.5 (2), relative
      velocity / v_max (2), tanh(gap / 0.05) between the two collision boxes (1), tanh(stopping margin / 0.1) of the pair (1),
      goal of j relative to mover i / 0.5 (2).

    A stopping margin is the gap left after braking at a_max: from the wall gaps minus speed² / (2 a_max) towards each wall
    (the smallest), and from the axis gaps between two boxes minus closing speed² / (4 a_max) (both brake; the larger axis).
    The previous action is the action of the last step divided by a_max, in [-1, 1] (zero after a reset).

    The observation's 'observation' holds the blocks of all movers in mover order; 'achieved_goal' and 'desired_goal' are
    unchanged, so ``compute_reward()`` works as before. The blocks contain the goals, so relabeling goals (HER) is not valid.

    Defaults (all others as in ``LongHorizonGlobalTrajectoryPlanningEnv``): 4 movers with a side length of 0.113 m and a mass
    of 0.63 kg, collision boxes of half-size 0.09 m (as benchmark B0), no reward per step (the default of -1 per step makes a
    collision (-20) better than a mover that waits longer than 20 steps), and no goal timeout. The collision shape must be a
    box of the same size for all movers. Both ``v_max_xy`` and ``a_max_xy`` must be finite and positive.

    :param num_movers: the number of movers, defaults to 4
    :param kwargs: further parameters of ``LongHorizonGlobalTrajectoryPlanningEnv`` (not ``layout_tiles``, ``num_movers`` or
        ``learn_jerk``)
    """

    def __init__(
        self,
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
            layout_tiles=BENCHMARK_PLANNING_LAYOUTS[0],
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
        block_dim = OWN_DIM + PAIR_DIM * (self.num_movers - 1)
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
            offset_wall=self.c_size_offset_wall,
        )
        return observation
