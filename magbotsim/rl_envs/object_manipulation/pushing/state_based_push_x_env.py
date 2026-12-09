############################################################################
# Copyright (c) 2024 Cedric Grothues & Lara Bergmann, Bielefeld University #
############################################################################

from typing import Any
from collections.abc import MutableMapping
import numpy as np

from magbotsim.rl_envs.object_manipulation.pushing.state_based_global_pushing_env import (
    DEFAULT_OBJECT_RANGES,
    StateBasedGlobalPushingEnv,
)
from magbotsim.utils.benchmark_utils import BENCHMARK_PUSHING_LAYOUTS, BENCHMARK_PUSHING_NUM_MOVERS


class StateBasedPushXEnv(StateBasedGlobalPushingEnv):
    """An environment for pushing an X shaped object, similar to :class:`StateBasedPushTEnv`.

    :param num_movers: the number of movers in the environment, defaults to 1
    :param mover_params: a dictionary that can be used to specify the mass and size of each mover using the keys 'mass' or 'size',
        defaults to None. To use the same mass and size for each mover, the mass can be specified as a single float value and the
        size as a numpy array of shape (3,). However, the movers can also be of different types, i.e. different masses and sizes.
        In this case, the mass and size should be specified as numpy arrays of shapes (num_movers,) and (num_movers,3),
        respectively. If set to None or only one key is specified, both mass and size or the missing value are set to the following
        default values:

        - mass: 1.24 [kg]
        - size: [0.155/2, 0.155/2, 0.012/2] (x,y,z) [m] (note: half-size)
    :param layout_tiles: a numpy array of shape (height, width) that specifies the layout of the tiles, defaults to None. If None, a
        4x3 grid of tiles is used.
    :param initial_mover_zpos: the initial distance between the bottom of the mover and the top of a tile, defaults to 0.003
    :param std_noise: the standard deviation of a Gaussian with zero mean used to add noise, defaults to 0.00001. The standard
        deviation can be used to add noise to the mover's position, velocity and acceleration. If you want to use different
        standard deviations for position, velocity and acceleration use a numpy array of shape (3,); otherwise use a single float
        value, meaning the same standard deviation is used for all three values.
    :param render_mode: the mode that is used to render the frames ('human', 'rgb_array' or None), defaults to 'human'. If set to
        None, no viewer is initialized and used, i.e. no rendering. This can be useful to speed up training.
    :param render_every_cycle: whether to call 'render' after each integrator step in the ``step()`` method, defaults to False.
        Rendering every cycle leads to a smoother visualization of the scene, but can also be computationally expensive. Thus, this
        parameter provides the possibility to speed up training and evaluation. Regardless of this parameter, the scene is always
        rendered after 'num_cycles' have been executed if ``render_mode != None``.
    :param num_cycles: the number of control cycles for which to apply the same action, defaults to 40
    :param collision_params: a dictionary that can be used to specify the following collision parameters, defaults to None:

        - collision shape (key: 'shape'): can be 'box' or 'circle', defaults to 'circle'
        - size of the collision shape (key: 'size'), defaults to 0.11 [m]:
            - collision shape 'circle':
                a single float value which corresponds to the radius of the circle, or a numpy array of shape (num_movers,) to specify
                individual values for each mover
            - collision shape 'box':
                a numpy array of shape (2,) to specify x and y half-size of the box, or a numpy array of shape (num_movers, 2) to
                specify individual sizes for each mover

        - additional size offset (key: 'offset'), defaults to 0.0 [m]: an additional safety offset that is added to the size of the
            collision shape. Think of this offset as increasing the size of a mover by a safety margin.
        - additional wall offset (key: 'offset_wall'), defaults to 0.0 [m]: an additional safety offset that is added to the size
            of the collision shape to detect wall collisions. Think of this offset as moving the wall, i.e. the edge of a tile
            without an adjacent tile, closer to the center of the tile.
    :param object_ranges: a dictionary that specifies the range of object parameters for random sampling, defaults to DEFAULT_OBJECT_RANGES.
        Keys can include 'width', 'height', 'depth', 'segment_width', 'radius', 'mass'. Each value is a tuple (min_value, max_value)
    :param v_max_xy: the maximum velocity in x- and y-direction, defaults to 2.0 [m/s]
    :param a_max_xy: the maximum acceleration in x- and y-direction, defaults to 10.0 [m/s²]
    :param j_max_xy: the maximum jerk in x- and y-direction (only used if ``learn_jerk=True``), defaults to 100.0 [m/s³]
    :param learn_mover_c_rotation: whether to learn the mover's c rotation, defaults to False. If False, the mover can only move
        in x- and y-direction.
    :param p_max_c: the maximum c-orientation of the mover in rad, defaults to None. The specified limit
        must satisfy :math:`0<p_{max_c}\\leq\\pi`, but the position limit is symmetric. If None, the mover rotates without position limits.
    :param v_max_c: the maximum velocity in c, defaults to 122.17305 [rad/s]
    :param a_max_c: the maximum acceleration in c, defaults to 122.17305 [rad/s²]
    :param j_max_c: the maximum jerk in c (only used if ``learn_jerk=True``), defaults to 610.86524 [rad/s³]
    :param object_sliding_friction: the sliding friction coefficient of the object, defaults to 0.6
    :param object_torsional_friction: the torsional friction coefficient of the object, defaults to 0.0001
    :param learn_jerk: whether to learn the jerk, defaults to False. If set to False, the acceleration is learned, i.e. the policy
        output.
    :param use_sparse_pose_reward: whether to use a sparse reward, defaults to False
    :param early_termination_steps: the number of consecutive steps at goal after which the episode terminates early, defaults to None
        (no early termination)
    :param max_position_err: the position threshold used to measure corrective movements, defaults to 0.05 [m]
    :param min_coverage: the minimum coverage ratio for goal achievement when ``learn_pose=True``, defaults to 0.95
    :param collision_penalty: the reward penalty applied when a collision occurs, defaults to -10.0
    :param per_step_penalty: the small negative reward applied at each time step to encourage efficiency, defaults to -0.01
    :param object_at_goal_reward: the positive reward given when the object reaches the goal without collisions, defaults to 1.0
    :param use_mj_passive_viewer: whether the MuJoCo passive_viewer should be used, defaults to False. If set to False, the Gymnasium
        MuJoCo WindowViewer with custom overlays is used.
    :param use_profile_frame: whether to add the collision-enabled profile frame, defaults to False
    :param precision_bonus: see :class:`StateBasedGlobalPushingEnv`, defaults to 0.0 (off)
    :param object_centric_obs: see :class:`StateBasedGlobalPushingEnv`, defaults to False
    :param require_mover_clearance: see :class:`StateBasedGlobalPushingEnv`, defaults to True
    """

    def __init__(
        self,
        num_movers: int = 1,
        mover_params: dict[str, Any] | None = None,
        layout_tiles: np.ndarray | None = None,
        initial_mover_zpos: float = 0.003,
        std_noise: np.ndarray | float = 0.00001,
        render_mode: str | None = 'human',
        render_every_cycle: bool = False,
        num_cycles: int = 40,
        collision_params: dict[str, Any] | None = None,
        object_ranges: MutableMapping[str, tuple[float, float]] = DEFAULT_OBJECT_RANGES,
        v_max_xy: float = 2.0,
        a_max_xy: float = 10.0,
        j_max_xy: float = 100.0,
        learn_mover_c_rotation: bool = False,
        p_max_c: float | None = None,
        v_max_c: float = 122.17305,
        a_max_c: float = 122.17305,
        j_max_c: float = 610.86524,
        object_sliding_friction: float = 0.6,
        object_torsional_friction: float = 0.0001,
        learn_jerk: bool = False,
        use_sparse_pose_reward: bool = False,
        early_termination_steps: int | None = None,
        max_position_err: float = 0.05,
        min_coverage: float = 0.95,
        collision_penalty: float = -10.0,
        per_step_penalty: float = -0.01,
        object_at_goal_reward: float = 1.0,
        use_mj_passive_viewer: bool = False,
        use_profile_frame: bool = False,
        precision_bonus: float = 0.0,
        object_centric_obs: bool = False,
        require_mover_clearance: bool = True,
    ) -> None:
        super().__init__(
            num_movers=num_movers,
            mover_params=mover_params,
            layout_tiles=layout_tiles,
            initial_mover_zpos=initial_mover_zpos,
            std_noise=std_noise,
            render_mode=render_mode,
            render_every_cycle=render_every_cycle,
            num_cycles=num_cycles,
            collision_params=collision_params,
            object_type='plus_shape',
            object_ranges=object_ranges,
            v_max_xy=v_max_xy,
            a_max_xy=a_max_xy,
            j_max_xy=j_max_xy,
            learn_mover_c_rotation=learn_mover_c_rotation,
            p_max_c=p_max_c,
            v_max_c=v_max_c,
            a_max_c=a_max_c,
            j_max_c=j_max_c,
            object_sliding_friction=object_sliding_friction,
            object_torsional_friction=object_torsional_friction,
            learn_jerk=learn_jerk,
            learn_pose=True,
            use_sparse_pose_reward=use_sparse_pose_reward,
            early_termination_steps=early_termination_steps,
            max_position_err=max_position_err,  # only used to measure corrective movements
            min_coverage=min_coverage,
            collision_penalty=collision_penalty,
            per_step_penalty=per_step_penalty,
            object_at_goal_reward=object_at_goal_reward,
            use_mj_passive_viewer=use_mj_passive_viewer,
            use_profile_frame=use_profile_frame,
            precision_bonus=precision_bonus,
            object_centric_obs=object_centric_obs,
            require_mover_clearance=require_mover_clearance,
        )


class StateBasedPushXEnvB0(StateBasedPushXEnv):
    """Benchmark 0 for the :class:`StateBasedPushXEnv` task."""

    def __init__(
        self,
        mover_params: dict[str, Any] | None = None,
        initial_mover_zpos: float = 0.003,
        std_noise: np.ndarray | float = 0.00001,
        render_mode: str | None = 'human',
        render_every_cycle: bool = False,
        num_cycles: int = 40,
        collision_params: dict[str, Any] | None = None,
        object_ranges: MutableMapping[str, tuple[float, float]] = DEFAULT_OBJECT_RANGES,
        v_max_xy: float = 2,
        a_max_xy: float = 10,
        j_max_xy: float = 100,
        learn_mover_c_rotation: bool = False,
        p_max_c: float | None = None,
        v_max_c: float = 122.17305,
        a_max_c: float = 122.17305,
        j_max_c: float = 610.86524,
        object_sliding_friction: float = 0.6,
        object_torsional_friction: float = 0.0001,
        learn_jerk: bool = False,
        use_sparse_pose_reward: bool = False,
        early_termination_steps: int | None = None,
        max_position_err: float = 0.05,
        min_coverage: float = 0.95,
        collision_penalty: float = -10,
        per_step_penalty: float = -0.01,
        object_at_goal_reward: float = 1,
        use_mj_passive_viewer: bool = False,
        use_profile_frame: bool = False,
        precision_bonus: float = 0.0,
        object_centric_obs: bool = False,
        require_mover_clearance: bool = True,
    ) -> None:
        super().__init__(
            num_movers=BENCHMARK_PUSHING_NUM_MOVERS[0],
            mover_params=mover_params,
            layout_tiles=BENCHMARK_PUSHING_LAYOUTS[0],
            initial_mover_zpos=initial_mover_zpos,
            std_noise=std_noise,
            render_mode=render_mode,
            render_every_cycle=render_every_cycle,
            num_cycles=num_cycles,
            collision_params=collision_params,
            object_ranges=object_ranges,
            v_max_xy=v_max_xy,
            a_max_xy=a_max_xy,
            j_max_xy=j_max_xy,
            learn_mover_c_rotation=learn_mover_c_rotation,
            p_max_c=p_max_c,
            v_max_c=v_max_c,
            a_max_c=a_max_c,
            j_max_c=j_max_c,
            object_sliding_friction=object_sliding_friction,
            object_torsional_friction=object_torsional_friction,
            learn_jerk=learn_jerk,
            use_sparse_pose_reward=use_sparse_pose_reward,
            early_termination_steps=early_termination_steps,
            max_position_err=max_position_err,
            min_coverage=min_coverage,
            collision_penalty=collision_penalty,
            per_step_penalty=per_step_penalty,
            object_at_goal_reward=object_at_goal_reward,
            use_mj_passive_viewer=use_mj_passive_viewer,
            use_profile_frame=use_profile_frame,
            precision_bonus=precision_bonus,
            object_centric_obs=object_centric_obs,
            require_mover_clearance=require_mover_clearance,
        )


class StateBasedPushXEnvB1(StateBasedPushXEnv):
    """Benchmark 1 for the :class:`StateBasedPushXEnv` task."""

    def __init__(
        self,
        mover_params: dict[str, Any] | None = None,
        initial_mover_zpos: float = 0.003,
        std_noise: np.ndarray | float = 0.00001,
        render_mode: str | None = 'human',
        render_every_cycle: bool = False,
        num_cycles: int = 40,
        collision_params: dict[str, Any] | None = None,
        object_ranges: MutableMapping[str, tuple[float, float]] = DEFAULT_OBJECT_RANGES,
        v_max_xy: float = 2,
        a_max_xy: float = 10,
        j_max_xy: float = 100,
        learn_mover_c_rotation: bool = False,
        p_max_c: float | None = None,
        v_max_c: float = 122.17305,
        a_max_c: float = 122.17305,
        j_max_c: float = 610.86524,
        object_sliding_friction: float = 0.6,
        object_torsional_friction: float = 0.0001,
        learn_jerk: bool = False,
        use_sparse_pose_reward: bool = False,
        early_termination_steps: int | None = None,
        max_position_err: float = 0.05,
        min_coverage: float = 0.95,
        collision_penalty: float = -10,
        per_step_penalty: float = -0.01,
        object_at_goal_reward: float = 1,
        use_mj_passive_viewer: bool = False,
        use_profile_frame: bool = False,
        precision_bonus: float = 0.0,
        object_centric_obs: bool = False,
        require_mover_clearance: bool = True,
    ) -> None:
        super().__init__(
            num_movers=BENCHMARK_PUSHING_NUM_MOVERS[1],
            mover_params=mover_params,
            layout_tiles=BENCHMARK_PUSHING_LAYOUTS[1],
            initial_mover_zpos=initial_mover_zpos,
            std_noise=std_noise,
            render_mode=render_mode,
            render_every_cycle=render_every_cycle,
            num_cycles=num_cycles,
            collision_params=collision_params,
            object_ranges=object_ranges,
            v_max_xy=v_max_xy,
            a_max_xy=a_max_xy,
            j_max_xy=j_max_xy,
            learn_mover_c_rotation=learn_mover_c_rotation,
            p_max_c=p_max_c,
            v_max_c=v_max_c,
            a_max_c=a_max_c,
            j_max_c=j_max_c,
            object_sliding_friction=object_sliding_friction,
            object_torsional_friction=object_torsional_friction,
            learn_jerk=learn_jerk,
            use_sparse_pose_reward=use_sparse_pose_reward,
            early_termination_steps=early_termination_steps,
            max_position_err=max_position_err,
            min_coverage=min_coverage,
            collision_penalty=collision_penalty,
            per_step_penalty=per_step_penalty,
            object_at_goal_reward=object_at_goal_reward,
            use_mj_passive_viewer=use_mj_passive_viewer,
            use_profile_frame=use_profile_frame,
            precision_bonus=precision_bonus,
            object_centric_obs=object_centric_obs,
            require_mover_clearance=require_mover_clearance,
        )


class StateBasedPushXEnvB2(StateBasedPushXEnv):
    """Benchmark 2 for the :class:`StateBasedPushXEnv` task."""

    def __init__(
        self,
        mover_params: dict[str, Any] | None = None,
        initial_mover_zpos: float = 0.003,
        std_noise: np.ndarray | float = 0.00001,
        render_mode: str | None = 'human',
        render_every_cycle: bool = False,
        num_cycles: int = 40,
        collision_params: dict[str, Any] | None = None,
        object_ranges: MutableMapping[str, tuple[float, float]] = DEFAULT_OBJECT_RANGES,
        v_max_xy: float = 2,
        a_max_xy: float = 10,
        j_max_xy: float = 100,
        learn_mover_c_rotation: bool = False,
        p_max_c: float | None = None,
        v_max_c: float = 122.17305,
        a_max_c: float = 122.17305,
        j_max_c: float = 610.86524,
        object_sliding_friction: float = 0.6,
        object_torsional_friction: float = 0.0001,
        learn_jerk: bool = False,
        use_sparse_pose_reward: bool = False,
        early_termination_steps: int | None = None,
        max_position_err: float = 0.05,
        min_coverage: float = 0.95,
        collision_penalty: float = -10,
        per_step_penalty: float = -0.01,
        object_at_goal_reward: float = 1,
        use_mj_passive_viewer: bool = False,
        use_profile_frame: bool = False,
        precision_bonus: float = 0.0,
        object_centric_obs: bool = False,
        require_mover_clearance: bool = True,
    ) -> None:
        super().__init__(
            num_movers=BENCHMARK_PUSHING_NUM_MOVERS[2],
            mover_params=mover_params,
            layout_tiles=BENCHMARK_PUSHING_LAYOUTS[2],
            initial_mover_zpos=initial_mover_zpos,
            std_noise=std_noise,
            render_mode=render_mode,
            render_every_cycle=render_every_cycle,
            num_cycles=num_cycles,
            collision_params=collision_params,
            object_ranges=object_ranges,
            v_max_xy=v_max_xy,
            a_max_xy=a_max_xy,
            j_max_xy=j_max_xy,
            learn_mover_c_rotation=learn_mover_c_rotation,
            p_max_c=p_max_c,
            v_max_c=v_max_c,
            a_max_c=a_max_c,
            j_max_c=j_max_c,
            object_sliding_friction=object_sliding_friction,
            object_torsional_friction=object_torsional_friction,
            learn_jerk=learn_jerk,
            use_sparse_pose_reward=use_sparse_pose_reward,
            early_termination_steps=early_termination_steps,
            max_position_err=max_position_err,
            min_coverage=min_coverage,
            collision_penalty=collision_penalty,
            per_step_penalty=per_step_penalty,
            object_at_goal_reward=object_at_goal_reward,
            use_mj_passive_viewer=use_mj_passive_viewer,
            use_profile_frame=use_profile_frame,
            precision_bonus=precision_bonus,
            object_centric_obs=object_centric_obs,
            require_mover_clearance=require_mover_clearance,
        )


class StateBasedPushXEnvB3(StateBasedPushXEnv):
    """Benchmark 3 for the :class:`StateBasedPushXEnv` task."""

    def __init__(
        self,
        mover_params: dict[str, Any] | None = None,
        initial_mover_zpos: float = 0.003,
        std_noise: np.ndarray | float = 0.00001,
        render_mode: str | None = 'human',
        render_every_cycle: bool = False,
        num_cycles: int = 40,
        collision_params: dict[str, Any] | None = None,
        object_ranges: MutableMapping[str, tuple[float, float]] = DEFAULT_OBJECT_RANGES,
        v_max_xy: float = 2,
        a_max_xy: float = 10,
        j_max_xy: float = 100,
        learn_mover_c_rotation: bool = False,
        p_max_c: float | None = None,
        v_max_c: float = 122.17305,
        a_max_c: float = 122.17305,
        j_max_c: float = 610.86524,
        object_sliding_friction: float = 0.6,
        object_torsional_friction: float = 0.0001,
        learn_jerk: bool = False,
        use_sparse_pose_reward: bool = False,
        early_termination_steps: int | None = None,
        max_position_err: float = 0.05,
        min_coverage: float = 0.95,
        collision_penalty: float = -10,
        per_step_penalty: float = -0.01,
        object_at_goal_reward: float = 1,
        use_mj_passive_viewer: bool = False,
        use_profile_frame: bool = False,
        precision_bonus: float = 0.0,
        object_centric_obs: bool = False,
        require_mover_clearance: bool = True,
    ) -> None:
        super().__init__(
            num_movers=BENCHMARK_PUSHING_NUM_MOVERS[3],
            mover_params=mover_params,
            layout_tiles=BENCHMARK_PUSHING_LAYOUTS[3],
            initial_mover_zpos=initial_mover_zpos,
            std_noise=std_noise,
            render_mode=render_mode,
            render_every_cycle=render_every_cycle,
            num_cycles=num_cycles,
            collision_params=collision_params,
            object_ranges=object_ranges,
            v_max_xy=v_max_xy,
            a_max_xy=a_max_xy,
            j_max_xy=j_max_xy,
            learn_mover_c_rotation=learn_mover_c_rotation,
            p_max_c=p_max_c,
            v_max_c=v_max_c,
            a_max_c=a_max_c,
            j_max_c=j_max_c,
            object_sliding_friction=object_sliding_friction,
            object_torsional_friction=object_torsional_friction,
            learn_jerk=learn_jerk,
            use_sparse_pose_reward=use_sparse_pose_reward,
            early_termination_steps=early_termination_steps,
            max_position_err=max_position_err,
            min_coverage=min_coverage,
            collision_penalty=collision_penalty,
            per_step_penalty=per_step_penalty,
            object_at_goal_reward=object_at_goal_reward,
            use_mj_passive_viewer=use_mj_passive_viewer,
            use_profile_frame=use_profile_frame,
            precision_bonus=precision_bonus,
            object_centric_obs=object_centric_obs,
            require_mover_clearance=require_mover_clearance,
        )


class StateBasedPushXEnvB4(StateBasedPushXEnv):
    """Benchmark 4 for the :class:`StateBasedPushXEnv` task."""

    def __init__(
        self,
        mover_params: dict[str, Any] | None = None,
        initial_mover_zpos: float = 0.003,
        std_noise: np.ndarray | float = 0.00001,
        render_mode: str | None = 'human',
        render_every_cycle: bool = False,
        num_cycles: int = 40,
        collision_params: dict[str, Any] | None = None,
        object_ranges: MutableMapping[str, tuple[float, float]] = DEFAULT_OBJECT_RANGES,
        v_max_xy: float = 2,
        a_max_xy: float = 10,
        j_max_xy: float = 100,
        learn_mover_c_rotation: bool = False,
        p_max_c: float | None = None,
        v_max_c: float = 122.17305,
        a_max_c: float = 122.17305,
        j_max_c: float = 610.86524,
        object_sliding_friction: float = 0.6,
        object_torsional_friction: float = 0.0001,
        learn_jerk: bool = False,
        use_sparse_pose_reward: bool = False,
        early_termination_steps: int | None = None,
        max_position_err: float = 0.05,
        min_coverage: float = 0.95,
        collision_penalty: float = -10,
        per_step_penalty: float = -0.01,
        object_at_goal_reward: float = 1,
        use_mj_passive_viewer: bool = False,
        use_profile_frame: bool = False,
        precision_bonus: float = 0.0,
        object_centric_obs: bool = False,
        require_mover_clearance: bool = True,
    ) -> None:
        super().__init__(
            num_movers=BENCHMARK_PUSHING_NUM_MOVERS[4],
            mover_params=mover_params,
            layout_tiles=BENCHMARK_PUSHING_LAYOUTS[4],
            initial_mover_zpos=initial_mover_zpos,
            std_noise=std_noise,
            render_mode=render_mode,
            render_every_cycle=render_every_cycle,
            num_cycles=num_cycles,
            collision_params=collision_params,
            object_ranges=object_ranges,
            v_max_xy=v_max_xy,
            a_max_xy=a_max_xy,
            j_max_xy=j_max_xy,
            learn_mover_c_rotation=learn_mover_c_rotation,
            p_max_c=p_max_c,
            v_max_c=v_max_c,
            a_max_c=a_max_c,
            j_max_c=j_max_c,
            object_sliding_friction=object_sliding_friction,
            object_torsional_friction=object_torsional_friction,
            learn_jerk=learn_jerk,
            use_sparse_pose_reward=use_sparse_pose_reward,
            early_termination_steps=early_termination_steps,
            max_position_err=max_position_err,
            min_coverage=min_coverage,
            collision_penalty=collision_penalty,
            per_step_penalty=per_step_penalty,
            object_at_goal_reward=object_at_goal_reward,
            use_mj_passive_viewer=use_mj_passive_viewer,
            use_profile_frame=use_profile_frame,
            precision_bonus=precision_bonus,
            object_centric_obs=object_centric_obs,
            require_mover_clearance=require_mover_clearance,
        )


class StateBasedPushXEnvB5(StateBasedPushXEnv):
    """Benchmark 5 for the :class:`StateBasedPushXEnv` task."""

    def __init__(
        self,
        mover_params: dict[str, Any] | None = None,
        initial_mover_zpos: float = 0.003,
        std_noise: np.ndarray | float = 0.00001,
        render_mode: str | None = 'human',
        render_every_cycle: bool = False,
        num_cycles: int = 40,
        collision_params: dict[str, Any] | None = None,
        object_ranges: MutableMapping[str, tuple[float, float]] = DEFAULT_OBJECT_RANGES,
        v_max_xy: float = 2,
        a_max_xy: float = 10,
        j_max_xy: float = 100,
        learn_mover_c_rotation: bool = False,
        p_max_c: float | None = None,
        v_max_c: float = 122.17305,
        a_max_c: float = 122.17305,
        j_max_c: float = 610.86524,
        object_sliding_friction: float = 0.6,
        object_torsional_friction: float = 0.0001,
        learn_jerk: bool = False,
        use_sparse_pose_reward: bool = False,
        early_termination_steps: int | None = None,
        max_position_err: float = 0.05,
        min_coverage: float = 0.95,
        collision_penalty: float = -10,
        per_step_penalty: float = -0.01,
        object_at_goal_reward: float = 1,
        use_mj_passive_viewer: bool = False,
        use_profile_frame: bool = False,
        precision_bonus: float = 0.0,
        object_centric_obs: bool = False,
        require_mover_clearance: bool = True,
    ) -> None:
        super().__init__(
            num_movers=BENCHMARK_PUSHING_NUM_MOVERS[5],
            mover_params=mover_params,
            layout_tiles=BENCHMARK_PUSHING_LAYOUTS[5],
            initial_mover_zpos=initial_mover_zpos,
            std_noise=std_noise,
            render_mode=render_mode,
            render_every_cycle=render_every_cycle,
            num_cycles=num_cycles,
            collision_params=collision_params,
            object_ranges=object_ranges,
            v_max_xy=v_max_xy,
            a_max_xy=a_max_xy,
            j_max_xy=j_max_xy,
            learn_mover_c_rotation=learn_mover_c_rotation,
            p_max_c=p_max_c,
            v_max_c=v_max_c,
            a_max_c=a_max_c,
            j_max_c=j_max_c,
            object_sliding_friction=object_sliding_friction,
            object_torsional_friction=object_torsional_friction,
            learn_jerk=learn_jerk,
            use_sparse_pose_reward=use_sparse_pose_reward,
            early_termination_steps=early_termination_steps,
            max_position_err=max_position_err,
            min_coverage=min_coverage,
            collision_penalty=collision_penalty,
            per_step_penalty=per_step_penalty,
            object_at_goal_reward=object_at_goal_reward,
            use_mj_passive_viewer=use_mj_passive_viewer,
            use_profile_frame=use_profile_frame,
            precision_bonus=precision_bonus,
            object_centric_obs=object_centric_obs,
            require_mover_clearance=require_mover_clearance,
        )


class StateBasedPushXEnvB6(StateBasedPushXEnv):
    """Benchmark 6 for the :class:`StateBasedPushXEnv` task."""

    def __init__(
        self,
        mover_params: dict[str, Any] | None = None,
        initial_mover_zpos: float = 0.003,
        std_noise: np.ndarray | float = 0.00001,
        render_mode: str | None = 'human',
        render_every_cycle: bool = False,
        num_cycles: int = 40,
        collision_params: dict[str, Any] | None = None,
        object_ranges: MutableMapping[str, tuple[float, float]] = DEFAULT_OBJECT_RANGES,
        v_max_xy: float = 2,
        a_max_xy: float = 10,
        j_max_xy: float = 100,
        learn_mover_c_rotation: bool = False,
        p_max_c: float | None = None,
        v_max_c: float = 122.17305,
        a_max_c: float = 122.17305,
        j_max_c: float = 610.86524,
        object_sliding_friction: float = 0.6,
        object_torsional_friction: float = 0.0001,
        learn_jerk: bool = False,
        use_sparse_pose_reward: bool = False,
        early_termination_steps: int | None = None,
        max_position_err: float = 0.05,
        min_coverage: float = 0.95,
        collision_penalty: float = -10,
        per_step_penalty: float = -0.01,
        object_at_goal_reward: float = 1,
        use_mj_passive_viewer: bool = False,
        use_profile_frame: bool = False,
        precision_bonus: float = 0.0,
        object_centric_obs: bool = False,
        require_mover_clearance: bool = True,
    ) -> None:
        super().__init__(
            num_movers=BENCHMARK_PUSHING_NUM_MOVERS[6],
            mover_params=mover_params,
            layout_tiles=BENCHMARK_PUSHING_LAYOUTS[6],
            initial_mover_zpos=initial_mover_zpos,
            std_noise=std_noise,
            render_mode=render_mode,
            render_every_cycle=render_every_cycle,
            num_cycles=num_cycles,
            collision_params=collision_params,
            object_ranges=object_ranges,
            v_max_xy=v_max_xy,
            a_max_xy=a_max_xy,
            j_max_xy=j_max_xy,
            learn_mover_c_rotation=learn_mover_c_rotation,
            p_max_c=p_max_c,
            v_max_c=v_max_c,
            a_max_c=a_max_c,
            j_max_c=j_max_c,
            object_sliding_friction=object_sliding_friction,
            object_torsional_friction=object_torsional_friction,
            learn_jerk=learn_jerk,
            use_sparse_pose_reward=use_sparse_pose_reward,
            early_termination_steps=early_termination_steps,
            max_position_err=max_position_err,
            min_coverage=min_coverage,
            collision_penalty=collision_penalty,
            per_step_penalty=per_step_penalty,
            object_at_goal_reward=object_at_goal_reward,
            use_mj_passive_viewer=use_mj_passive_viewer,
            use_profile_frame=use_profile_frame,
            precision_bonus=precision_bonus,
            object_centric_obs=object_centric_obs,
            require_mover_clearance=require_mover_clearance,
        )


class StateBasedPushXEnvB7(StateBasedPushXEnv):
    """Benchmark 7 for the :class:`StateBasedPushXEnv` task."""

    def __init__(
        self,
        mover_params: dict[str, Any] | None = None,
        initial_mover_zpos: float = 0.003,
        std_noise: np.ndarray | float = 0.00001,
        render_mode: str | None = 'human',
        render_every_cycle: bool = False,
        num_cycles: int = 40,
        collision_params: dict[str, Any] | None = None,
        object_ranges: MutableMapping[str, tuple[float, float]] = DEFAULT_OBJECT_RANGES,
        v_max_xy: float = 2,
        a_max_xy: float = 10,
        j_max_xy: float = 100,
        learn_mover_c_rotation: bool = False,
        p_max_c: float | None = None,
        v_max_c: float = 122.17305,
        a_max_c: float = 122.17305,
        j_max_c: float = 610.86524,
        object_sliding_friction: float = 0.6,
        object_torsional_friction: float = 0.0001,
        learn_jerk: bool = False,
        use_sparse_pose_reward: bool = False,
        early_termination_steps: int | None = None,
        max_position_err: float = 0.05,
        min_coverage: float = 0.95,
        collision_penalty: float = -10,
        per_step_penalty: float = -0.01,
        object_at_goal_reward: float = 1,
        use_mj_passive_viewer: bool = False,
        use_profile_frame: bool = False,
        precision_bonus: float = 0.0,
        object_centric_obs: bool = False,
        require_mover_clearance: bool = True,
    ) -> None:
        super().__init__(
            num_movers=BENCHMARK_PUSHING_NUM_MOVERS[7],
            mover_params=mover_params,
            layout_tiles=BENCHMARK_PUSHING_LAYOUTS[7],
            initial_mover_zpos=initial_mover_zpos,
            std_noise=std_noise,
            render_mode=render_mode,
            render_every_cycle=render_every_cycle,
            num_cycles=num_cycles,
            collision_params=collision_params,
            object_ranges=object_ranges,
            v_max_xy=v_max_xy,
            a_max_xy=a_max_xy,
            j_max_xy=j_max_xy,
            learn_mover_c_rotation=learn_mover_c_rotation,
            p_max_c=p_max_c,
            v_max_c=v_max_c,
            a_max_c=a_max_c,
            j_max_c=j_max_c,
            object_sliding_friction=object_sliding_friction,
            object_torsional_friction=object_torsional_friction,
            learn_jerk=learn_jerk,
            use_sparse_pose_reward=use_sparse_pose_reward,
            early_termination_steps=early_termination_steps,
            max_position_err=max_position_err,
            min_coverage=min_coverage,
            collision_penalty=collision_penalty,
            per_step_penalty=per_step_penalty,
            object_at_goal_reward=object_at_goal_reward,
            use_mj_passive_viewer=use_mj_passive_viewer,
            use_profile_frame=use_profile_frame,
            precision_bonus=precision_bonus,
            object_centric_obs=object_centric_obs,
            require_mover_clearance=require_mover_clearance,
        )


class StateBasedPushXEnvB8(StateBasedPushXEnv):
    """Benchmark 8 for the :class:`StateBasedPushXEnv` task."""

    def __init__(
        self,
        mover_params: dict[str, Any] | None = None,
        initial_mover_zpos: float = 0.003,
        std_noise: np.ndarray | float = 0.00001,
        render_mode: str | None = 'human',
        render_every_cycle: bool = False,
        num_cycles: int = 40,
        collision_params: dict[str, Any] | None = None,
        object_ranges: MutableMapping[str, tuple[float, float]] = DEFAULT_OBJECT_RANGES,
        v_max_xy: float = 2,
        a_max_xy: float = 10,
        j_max_xy: float = 100,
        learn_mover_c_rotation: bool = False,
        p_max_c: float | None = None,
        v_max_c: float = 122.17305,
        a_max_c: float = 122.17305,
        j_max_c: float = 610.86524,
        object_sliding_friction: float = 0.6,
        object_torsional_friction: float = 0.0001,
        learn_jerk: bool = False,
        use_sparse_pose_reward: bool = False,
        early_termination_steps: int | None = None,
        max_position_err: float = 0.05,
        min_coverage: float = 0.95,
        collision_penalty: float = -10,
        per_step_penalty: float = -0.01,
        object_at_goal_reward: float = 1,
        use_mj_passive_viewer: bool = False,
        use_profile_frame: bool = False,
        precision_bonus: float = 0.0,
        object_centric_obs: bool = False,
        require_mover_clearance: bool = True,
    ) -> None:
        super().__init__(
            num_movers=BENCHMARK_PUSHING_NUM_MOVERS[8],
            mover_params=mover_params,
            layout_tiles=BENCHMARK_PUSHING_LAYOUTS[8],
            initial_mover_zpos=initial_mover_zpos,
            std_noise=std_noise,
            render_mode=render_mode,
            render_every_cycle=render_every_cycle,
            num_cycles=num_cycles,
            collision_params=collision_params,
            object_ranges=object_ranges,
            v_max_xy=v_max_xy,
            a_max_xy=a_max_xy,
            j_max_xy=j_max_xy,
            learn_mover_c_rotation=learn_mover_c_rotation,
            p_max_c=p_max_c,
            v_max_c=v_max_c,
            a_max_c=a_max_c,
            j_max_c=j_max_c,
            object_sliding_friction=object_sliding_friction,
            object_torsional_friction=object_torsional_friction,
            learn_jerk=learn_jerk,
            use_sparse_pose_reward=use_sparse_pose_reward,
            early_termination_steps=early_termination_steps,
            max_position_err=max_position_err,
            min_coverage=min_coverage,
            collision_penalty=collision_penalty,
            per_step_penalty=per_step_penalty,
            object_at_goal_reward=object_at_goal_reward,
            use_mj_passive_viewer=use_mj_passive_viewer,
            use_profile_frame=use_profile_frame,
            precision_bonus=precision_bonus,
            object_centric_obs=object_centric_obs,
            require_mover_clearance=require_mover_clearance,
        )


class StateBasedPushXEnvB9(StateBasedPushXEnv):
    """Benchmark 9 for the :class:`StateBasedPushXEnv` task."""

    def __init__(
        self,
        mover_params: dict[str, Any] | None = None,
        initial_mover_zpos: float = 0.003,
        std_noise: np.ndarray | float = 0.00001,
        render_mode: str | None = 'human',
        render_every_cycle: bool = False,
        num_cycles: int = 40,
        collision_params: dict[str, Any] | None = None,
        object_ranges: MutableMapping[str, tuple[float, float]] = DEFAULT_OBJECT_RANGES,
        v_max_xy: float = 2,
        a_max_xy: float = 10,
        j_max_xy: float = 100,
        learn_mover_c_rotation: bool = False,
        p_max_c: float | None = None,
        v_max_c: float = 122.17305,
        a_max_c: float = 122.17305,
        j_max_c: float = 610.86524,
        object_sliding_friction: float = 0.6,
        object_torsional_friction: float = 0.0001,
        learn_jerk: bool = False,
        use_sparse_pose_reward: bool = False,
        early_termination_steps: int | None = None,
        max_position_err: float = 0.05,
        min_coverage: float = 0.95,
        collision_penalty: float = -10,
        per_step_penalty: float = -0.01,
        object_at_goal_reward: float = 1,
        use_mj_passive_viewer: bool = False,
        use_profile_frame: bool = False,
        precision_bonus: float = 0.0,
        object_centric_obs: bool = False,
        require_mover_clearance: bool = True,
    ) -> None:
        super().__init__(
            num_movers=BENCHMARK_PUSHING_NUM_MOVERS[9],
            mover_params=mover_params,
            layout_tiles=BENCHMARK_PUSHING_LAYOUTS[9],
            initial_mover_zpos=initial_mover_zpos,
            std_noise=std_noise,
            render_mode=render_mode,
            render_every_cycle=render_every_cycle,
            num_cycles=num_cycles,
            collision_params=collision_params,
            object_ranges=object_ranges,
            v_max_xy=v_max_xy,
            a_max_xy=a_max_xy,
            j_max_xy=j_max_xy,
            learn_mover_c_rotation=learn_mover_c_rotation,
            p_max_c=p_max_c,
            v_max_c=v_max_c,
            a_max_c=a_max_c,
            j_max_c=j_max_c,
            object_sliding_friction=object_sliding_friction,
            object_torsional_friction=object_torsional_friction,
            learn_jerk=learn_jerk,
            use_sparse_pose_reward=use_sparse_pose_reward,
            early_termination_steps=early_termination_steps,
            max_position_err=max_position_err,
            min_coverage=min_coverage,
            collision_penalty=collision_penalty,
            per_step_penalty=per_step_penalty,
            object_at_goal_reward=object_at_goal_reward,
            use_mj_passive_viewer=use_mj_passive_viewer,
            use_profile_frame=use_profile_frame,
            precision_bonus=precision_bonus,
            object_centric_obs=object_centric_obs,
            require_mover_clearance=require_mover_clearance,
        )
