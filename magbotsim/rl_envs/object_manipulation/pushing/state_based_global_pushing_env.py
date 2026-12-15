############################################################################
# Copyright (c) 2024 Cedric Grothues & Lara Bergmann, Bielefeld University #
############################################################################

from collections import OrderedDict
from collections.abc import MutableMapping
from typing import Any
from xml.etree import ElementTree

import gymnasium as gym
import mujoco
import numpy as np
import shapely
import shapely.geometry as sg
from shapely.ops import nearest_points

from magbotsim import BasicMagBotSingleAgentEnv, MoverImpedanceController
from magbotsim.utils import benchmark_utils, geometry_2D_utils, mujoco_utils

DEFAULT_OBJECT_TYPES = [
    'square_box',
    'box',
    'cylinder',
    't_shape',
    'l_shape',
    'plus_shape',
    'h_shape',
    'e_shape',
    'o_shape',
    'triangle',
]
DEFAULT_OBJECT_RANGES = {
    'width': (0.06, 0.06),  # [m]
    'height': (0.06, 0.06),  # [m]
    'depth': (0.02, 0.02),  # [m]
    'segment_width': (0.02, 0.02),  # [m]
    'radius': (0.05, 0.05),  # [m]
    'mass': (0.3, 0.3),  # [kg]
}


class StateBasedGlobalPushingEnv(BasicMagBotSingleAgentEnv):
    """An object pushing environment.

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
    :param std_noise: the standard deviation of a Gaussian with zero mean used to add noise, defaults to 1e-5. The standard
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

    :param object_type: a fixed object shape or a nonempty list sampled uniformly at each reset, defaults to 'square_box'.
        The reset option 'object_type' overrides the selection for one episode. Valid types are 'square_box', 'box', 'cylinder',
        't_shape', 'l_shape', 'plus_shape', 'h_shape', 'e_shape', 'o_shape', and 'triangle'.
    :param object_ranges: a dictionary that specifies the range of object parameters for random sampling, defaults to DEFAULT_OBJECT_RANGES.
        Keys are 'width', 'height', 'depth', 'segment_width', 'radius', 'mass'. Each value is a tuple (min_value, max_value).
        Dimensions are half-sizes. Without custom ranges, H/E/O use segment_width=(0.01, 0.01).
        The equilateral triangle derives its half-height as sqrt(3) * width / 2; height is ignored.
    :param object_sliding_friction: the sliding friction coefficient of the object, defaults to 1.0
    :param object_torsional_friction: the torsional friction coefficient of the object, defaults to 0.005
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
    :param learn_jerk: whether to learn the jerk, defaults to False. If set to False, the acceleration is learned, i.e. the policy
        output.
    :param learn_pose: whether to learn both position and orientation of the object, defaults to False. If set to False, only
        position is learned.
    :param use_sparse_pose_reward: whether to use a sparse reward, if ``learn_pose=True``, defaults to False
    :param early_termination_steps: the number of consecutive steps at goal after which the episode terminates early, defaults to None
        (no early termination)
    :param max_position_err: the position threshold used to determine whether the object has reached its goal position, defaults
        to 0.05 [m]
    :param min_coverage: the minimum coverage ratio for goal achievement when ``learn_pose=True``, defaults to 0.9
    :param collision_penalty: the reward penalty applied when a collision occurs, defaults to -10.0
    :param per_step_penalty: the small negative reward applied at each time step to encourage efficiency, defaults to -0.01
    :param object_at_goal_reward: the positive reward given when the object reaches the goal without collisions, defaults to 1.0 (not used
        if ``learn_pose=True`` and ``use_sparse_pose_reward=False``)
    :param use_mj_passive_viewer: whether the MuJoCo passive_viewer should be used, defaults to False. If set to False, the Gymnasium
        MuJoCo WindowViewer with custom overlays is used.
    :param use_profile_frame: whether to add the collision-enabled profile frame, defaults to False
    :param precision_bonus: an extra reward for precise poses (only if ``learn_pose=True`` and ``use_sparse_pose_reward=False``),
        defaults to 0.0 (off). Without a collision, the reward increases linearly from 0 at ``precision_ramp_start`` to
        ``precision_bonus`` at ``min_coverage``, plus another ``precision_bonus`` at coverage >= ``min_coverage``.
    :param object_centric_obs: whether the observation describes the object, its goal and each mover in the object's frame instead of
        the movers' positions and velocities, defaults to False. The observation then contains, scaled to about [-1, 1], the object's
        (sin(yaw), cos(yaw)), yaw rate and velocity (object frame); the goal position (object frame), (sin, cos) of the yaw error,
        the distance to the goal, the absolute yaw error and the coverage; the free distance to the walls from the object's
        position in 8 directions; then per mover: its velocity, position (object frame) and distance to the object's position, the
        gap between its collision shape and the object, the object's nearest outline point (object frame), and the free distance
        of its collision shape in 8 directions. Requires ``learn_pose=True``, ``learn_jerk=False`` and
        ``learn_mover_c_rotation=False``. Note: the goal features are computed from ``desired_goal``, so they must be recomputed
        if a transition is relabeled with another goal (hindsight experience replay).
    :param require_mover_clearance: reserve room for every mover around sampled object start and goal footprints, defaults to True.
        False also allows near-edge poses. Outer edges and missing tiles count as boundaries. Explicit center positions in reset
        options override this extra clearance, but must still satisfy collision, containment and object-to-goal distance checks.
    :param precision_ramp_start: coverage at which the precision bonus starts, defaults to 0.8. Must be in [0, 1) and below
        ``min_coverage`` when the bonus is enabled.
    :param max_reset_attempts: positive maximum number of attempts per reset sampling loop, defaults to 1000. Applies separately
        to individual object-pose sampling and the search for a complete collision-free reset configuration.
    """

    _RAY_DIRECTIONS = np.round(np.stack([np.cos(np.arange(8) * np.pi / 4), np.sin(np.arange(8) * np.pi / 4)], -1), 12)
    _RAY_MAX = 1.0  # [m]
    _RAY_SCALE = 0.2  # [m] observed: tanh(free distance / _RAY_SCALE)
    _GAP_SCALE = 0.02  # [m] observed: tanh(gap / _GAP_SCALE)
    _BOUNDARY_EPS = 1e-10  # [m] reject touching reset footprints despite floating-point roundoff

    def __init__(
        self,
        num_movers: int = 1,
        mover_params: dict[str, Any] | None = None,
        layout_tiles: np.ndarray | None = None,
        initial_mover_zpos: float = 0.003,
        std_noise: np.ndarray | float = 1e-5,
        render_mode: str | None = 'human',
        render_every_cycle: bool = False,
        num_cycles: int = 40,
        collision_params: dict[str, Any] | None = None,
        object_type: str | list[str] = 'square_box',
        object_ranges: MutableMapping[str, tuple[float, float]] = DEFAULT_OBJECT_RANGES,
        v_max_xy: float = 2.0,
        a_max_xy: float = 10.0,
        j_max_xy: float = 100.0,
        learn_mover_c_rotation: bool = False,
        p_max_c: float | None = None,
        v_max_c: float = 122.17305,
        a_max_c: float = 122.17305,
        j_max_c: float = 610.86524,
        object_sliding_friction: float = 1.0,
        object_torsional_friction: float = 0.005,
        learn_jerk: bool = False,
        learn_pose: bool = False,
        use_sparse_pose_reward: bool = False,
        early_termination_steps: int | None = None,
        max_position_err: float = 0.05,
        min_coverage: float = 0.9,
        collision_penalty: float = -10.0,
        per_step_penalty: float = -0.01,
        object_at_goal_reward: float = 1.0,
        use_mj_passive_viewer: bool = False,
        use_profile_frame: bool = False,
        precision_bonus: float = 0.0,
        object_centric_obs: bool = False,
        require_mover_clearance: bool = True,
        precision_ramp_start: float = 0.8,
        max_reset_attempts: int = 1000,
    ) -> None:
        self.num_movers = num_movers
        self.learn_jerk = learn_jerk
        self.learn_pose = learn_pose
        self.learn_mover_c_rotation = learn_mover_c_rotation
        self.early_termination_steps = early_termination_steps
        self.precision_bonus = precision_bonus
        self.precision_ramp_start = precision_ramp_start
        self.max_reset_attempts = max_reset_attempts
        self.object_centric_obs = object_centric_obs
        self.require_mover_clearance = require_mover_clearance
        assert precision_bonus >= 0
        if not 0 <= precision_ramp_start < 1:
            raise ValueError('precision_ramp_start must be in [0, 1).')
        if precision_bonus and not precision_ramp_start < min_coverage:
            raise ValueError('precision_ramp_start must be below min_coverage when precision_bonus is enabled.')
        if (
            isinstance(max_reset_attempts, (bool, np.bool_))
            or not isinstance(max_reset_attempts, (int, np.integer))
            or max_reset_attempts <= 0
        ):
            raise ValueError('max_reset_attempts must be a positive integer.')
        assert not precision_bonus or (learn_pose and not use_sparse_pose_reward)
        assert not object_centric_obs or (learn_pose and not (learn_jerk or learn_mover_c_rotation))

        # tile configuration
        if layout_tiles is None:
            layout_tiles = np.ones((4, 3))

        # position threshold in m
        self.max_position_err = max_position_err
        self.min_coverage = min_coverage

        # rewards
        self.collision_penalty = collision_penalty
        self.per_step_penalty = per_step_penalty
        self.object_at_goal_reward = object_at_goal_reward
        self.steps_at_goal = 0
        self.use_sparse_pose_reward = use_sparse_pose_reward

        # object parameters
        self.object_xy_start_pos = np.array([0.12, 0.36])
        self.object_xy_goal_pos = np.array([0.36, 0.36])
        self.object_noise_xy_pos = 1e-5
        self.object_noise_yaw = 1e-5
        self.object_start_yaw = 0.0
        self.object_goal_yaw = 0.0

        # Episode-level Shapely cache (learn_pose=True only).
        # Both the object shape and the desired-goal pose are fixed for the duration
        # of an episode, so we build these polygons in reload_model and reuse
        # them every step instead of rebuilding from scratch each time.
        self._episode_base_poly: sg.Polygon | sg.MultiPolygon | None = None
        self._episode_goal_poly: sg.Polygon | sg.MultiPolygon | None = None
        self._episode_desired_goal: np.ndarray | None = None
        self._episode_object_geoms: np.ndarray | None = None
        self._episode_outline: sg.Polygon | sg.MultiPolygon | None = None  # object_centric_obs: the object's outline

        self.object_sliding_friction = object_sliding_friction
        self.object_torsional_friction = object_torsional_friction

        self.impedance_controllers = None

        assert isinstance(object_type, (str, list))
        self.object_types = [object_type] if isinstance(object_type, str) else object_type.copy()
        assert self.object_types and all(isinstance(shape, str) and shape in DEFAULT_OBJECT_TYPES for shape in self.object_types)
        assert isinstance(object_ranges, MutableMapping) and all(len(value) == 2 for value in object_ranges.values())

        self.object_ranges = object_ranges

        self.object_width = 0
        self.object_height = 0
        self.object_depth = 0
        self.object_radius = 0
        self.object_segment_width = 0
        self.object_mass = 0

        self._sample_object_params(options={})

        self.continuous_layout = np.all(layout_tiles == 1)

        super().__init__(
            layout_tiles=layout_tiles,
            num_movers=num_movers,
            tile_params=None,
            mover_params=mover_params,
            initial_mover_zpos=initial_mover_zpos,
            std_noise=std_noise,
            render_mode=render_mode,
            default_cam_config=self._compute_default_cam_config(layout_tiles),
            render_every_cycle=render_every_cycle,
            num_cycles=num_cycles,
            collision_params=collision_params,
            custom_model_xml_strings=None,
            use_mj_passive_viewer=use_mj_passive_viewer,
            use_profile_frame=use_profile_frame,
        )

        # maximum velocity, acceleration and jerk
        self.v_max_xy = v_max_xy
        self.a_max_xy = a_max_xy
        self.j_max_xy = j_max_xy

        # commanded velocity
        self.set_vel_xy = np.zeros((self.num_movers, 2), dtype=np.float64)
        self.set_vel_c = np.zeros((self.num_movers, 1), dtype=np.float64)
        self._c_braking_direction = np.zeros(self.num_movers, dtype=np.int8)

        self.p_max_c = p_max_c
        if self.p_max_c is not None:
            assert self.p_max_c <= np.pi, 'p_max_c > pi'
            assert self.p_max_c >= 0, 'p_max_c < 0'
        self.v_max_c = v_max_c
        self.a_max_c = a_max_c
        self.j_max_c = j_max_c

        # mover control
        self._last_raw_yaw = None
        self._accumulated_yaw = 0.0

        # minimum and maximum possible mover (x,y)-positions
        if self.learn_mover_c_rotation:
            safety_margin = np.broadcast_to(np.atleast_2d(np.linalg.norm(np.atleast_2d(self.c_size), ord=2, axis=1)).T, (num_movers, 1))
        else:
            safety_margin = np.broadcast_to(np.atleast_2d(self.c_size), (num_movers, 2))
        safety_margin = np.max(safety_margin, axis=0) + self.c_size_offset_wall + self.c_size_offset + 0.03
        self.min_xy_pos = np.zeros(2) + safety_margin
        self.max_xy_pos = (
            np.array([np.max(self.x_pos_tiles) + (self.tile_size[0] / 2), np.max(self.y_pos_tiles) + (self.tile_size[1] / 2)])
            - safety_margin
        )

        self._cache_system_boundary()
        self._cache_mover_footprints()
        self._cache_object_footprint()

        # observation space
        if not self.learn_pose:
            low_goals = self._system_min_xy.copy()
            high_goals = self._system_max_xy.copy()
        else:
            low_goals = np.r_[self._system_min_xy, -1, -1]
            high_goals = np.r_[self._system_max_xy, 1, 1]

        self.observation_space = gym.spaces.Dict(
            {
                'observation': gym.spaces.Box(
                    low=-np.inf,
                    high=np.inf,
                    shape=(
                        (20 + 16 * self.num_movers)
                        if self.object_centric_obs
                        else self.num_movers
                        * (((2 + int(self.learn_jerk)) * (2 + int(self.learn_mover_c_rotation))) + int(self.learn_mover_c_rotation)),
                    ),
                    dtype=np.float64,
                ),
                'achieved_goal': gym.spaces.Box(low=low_goals, high=high_goals, dtype=np.float64),
                'desired_goal': gym.spaces.Box(low=low_goals, high=high_goals, dtype=np.float64),
            }
        )

        # action space
        max_xy_action = self.j_max_xy if self.learn_jerk else self.a_max_xy
        max_c_action = self.j_max_c if self.learn_jerk else self.a_max_c
        if self.learn_mover_c_rotation:
            self.action_space = gym.spaces.Box(
                low=np.array([-max_xy_action, -max_xy_action, -max_c_action] * self.num_movers),
                high=np.array([max_xy_action, max_xy_action, max_c_action] * self.num_movers),
                dtype=np.float64,
            )
        else:
            self.action_space = gym.spaces.Box(low=-max_xy_action, high=max_xy_action, shape=(self.num_movers * 2,), dtype=np.float64)

        # impedance controller
        hold_c = int(not self.learn_mover_c_rotation)
        self.impedance_controllers = [
            MoverImpedanceController(
                model=self.model,
                mover_joint_name=self.mover_joint_names[mover_idx],
                mover_half_height=self.mover_size[mover_idx, 2],
                joint_mask=np.array([0, 0, 1, 1, 1, hold_c]),
                translational_stiffness=np.array([1.0, 1.0, 100.0]),
                rotational_stiffness=np.array([0.1, 0.1, hold_c]),
            )
            for mover_idx in range(self.num_movers)
        ]

        self.reload_model()

        self.min_object_goal_dist = 0.15

        # corrective movements
        self.cm_measurement = benchmark_utils.CorrectiveMovementMeasurement(
            distance_func=self._calc_eucl_dist_xy, threshold=self.max_position_err
        )

        # throughput
        self.time_to_success_s = -1
        self.num_elapsed_cycles = 0
        self.success_counter = 0

    def _cache_system_boundary(self) -> None:
        """Cache the union of tiles, including holes, using shared grid edges to avoid numerical cracks."""
        origin = np.array([self.x_pos_tiles[0, 0], self.y_pos_tiles[0, 0]]) - self.tile_size[:2]
        x_edges = origin[0] + np.arange(self.layout_tiles.shape[0] + 1) * 2 * self.tile_size[0]
        y_edges = origin[1] + np.arange(self.layout_tiles.shape[1] + 1) * 2 * self.tile_size[1]
        i, j = np.nonzero(self.layout_tiles)
        self._system_surface = shapely.union_all(shapely.box(x_edges[i], y_edges[j], x_edges[i + 1], y_edges[j + 1])).simplify(0)
        self._system_boundary = self._system_surface.boundary
        shapely.prepare(self._system_surface)
        bounds = self._system_surface.bounds
        self._system_min_xy = np.array(bounds[:2])
        self._system_max_xy = np.array(bounds[2:])
        # Bound the scalar loop's cost; complex layouts retain the general geometry path.
        missing = [part for part in shapely.get_parts(sg.box(*bounds).difference(self._system_surface)) if not part.is_empty]
        self._missing_boundary_boxes = (
            [part.bounds for part in missing] if len(missing) <= 8 and all(part.equals(sg.box(*part.bounds)) for part in missing) else None
        )
        # Larger mover/region batches are faster with vectorized geometry than scalar Python loops.
        self._use_axis_aligned_mover_boundary = (
            self._missing_boundary_boxes is not None and self.num_movers * (1 + len(self._missing_boundary_boxes)) <= 24
        )

    @staticmethod
    def _yaw(qpos: np.ndarray) -> float:
        """Extract planar yaw from an unmodified simulation pose."""
        w, x, y, z = qpos[3:7]
        return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

    @staticmethod
    def _place_footprint(footprint: sg.base.BaseGeometry, xy: np.ndarray, yaw: float) -> sg.base.BaseGeometry:
        """Transform a cached footprint from body coordinates to world coordinates."""
        c, s = np.cos(yaw), np.sin(yaw)
        return shapely.affinity.affine_transform(footprint, [c, -s, s, c, *xy])

    def _object_footprint_key(self) -> tuple[str, float, float, float, float]:
        """Return the parameters that define the object's local planar geometry."""
        return (self.object_type, self.object_width, self.object_height, self.object_radius, self.object_segment_width)

    def _cache_object_footprint(self) -> None:
        """Build local geometry from the current object parameters and record its cache key."""
        self._object_footprint_radius = self.object_radius if self.object_type == 'cylinder' else 0.0
        self._object_box_half_size = (
            (self.object_width, self.object_width if self.object_type == 'square_box' else self.object_height)
            if self.object_type in {'square_box', 'box'}
            else None
        )
        if self.object_type == 'cylinder':
            self._object_footprint = sg.Point(0, 0)
        else:
            parts = []
            for geom in ElementTree.fromstring(f'<body>{self._object_geom_xml()}</body>'):
                if geom.get('type') == 'mesh':
                    parts.append(
                        sg.Polygon(
                            [
                                (-self.object_width, -self.object_height),
                                (self.object_width, -self.object_height),
                                (0, self.object_height),
                            ]
                        )
                    )
                else:
                    sx, sy = np.fromstring(geom.attrib['size'], sep=' ')[:2]
                    x, y = np.fromstring(geom.get('pos', '0 0 0'), sep=' ')[:2]
                    parts.append(sg.box(x - sx, y - sy, x + sx, y + sy))
            self._object_footprint = shapely.union_all(parts)
        self._object_footprint_vertices = shapely.get_coordinates(self._object_footprint)
        self._cached_object_footprint_key = self._object_footprint_key()

    def _cache_mover_footprints(self) -> None:
        """Cache physical mover footprints and conservative passage radii independently of collision shapes."""
        shapes = [self.mover_shape] * self.num_movers if isinstance(self.mover_shape, str) else self.mover_shape
        self._mover_footprint_radii = np.array([self.mover_size[i, 0] if shape == 'cylinder' else 0.0 for i, shape in enumerate(shapes)])
        self._circular_mover_indices = np.flatnonzero(self._mover_footprint_radii)
        self._mover_local_vertices = self.mover_size[:, None, :2] * np.array([[-1, -1], [-1, 1], [1, 1], [1, -1]])
        self._mover_mesh_footprints = {}
        physical_radii = np.linalg.norm(self.mover_size[:, :2], axis=1)
        for i, shape in enumerate(shapes):
            if shape == 'cylinder':
                physical_radii[i] = self.mover_size[i, 0]
            elif shape == 'mesh':
                parts = []
                body_id = self.model.joint(self.mover_joint_names[i]).bodyid[0]
                for geom_id in np.flatnonzero(self.model.geom_bodyid == body_id):
                    mesh_id = self.model.geom_dataid[geom_id]
                    start = self.model.mesh_vertadr[mesh_id]
                    vertices = self.model.mesh_vert[start : start + self.model.mesh_vertnum[mesh_id]]
                    rotation = np.empty(9)
                    mujoco.mju_quat2Mat(rotation, self.model.geom_quat[geom_id])
                    vertices = vertices @ rotation.reshape(3, 3).T + self.model.geom_pos[geom_id]
                    parts.append(sg.MultiPoint(vertices[:, :2]).convex_hull)
                footprint = shapely.union_all(parts)
                self._mover_mesh_footprints[i] = footprint
                physical_radii[i] = np.linalg.norm(shapely.get_coordinates(footprint), axis=1).max()
        c_size = self.get_c_size_arr(self.c_size, self.num_movers)
        object_radii = np.linalg.norm(c_size + self.c_size_offset, axis=1)
        wall_radii = np.linalg.norm(c_size + self.c_size_offset + self.c_size_offset_wall, axis=1)
        self._mover_passage_clearance = float(np.max(np.maximum(physical_radii, object_radii) + np.maximum(physical_radii, wall_radii)))

    def _footprint_boundary_distances(self, footprints: sg.base.BaseGeometry | np.ndarray, radii: float | np.ndarray = 0.0) -> np.ndarray:
        """Measure exact planar clearance; circles are represented by points plus analytic radii."""
        distances = shapely.distance(footprints, self._system_boundary) - radii
        return np.where(shapely.covers(self._system_surface, footprints), np.maximum(distances, 0.0), 0.0)

    def _axis_aligned_boundary_distance(self, x: float, y: float, hx: float, hy: float, radius: float = 0.0) -> float:
        """Measure an axis-aligned box or analytic circle against outer edges and rectangular missing regions."""
        distance = (
            min(
                x - self._system_min_xy[0] - hx,
                self._system_max_xy[0] - x - hx,
                y - self._system_min_xy[1] - hy,
                self._system_max_xy[1] - y - hy,
            )
            - radius
        )
        for xmin, ymin, xmax, ymax in self._missing_boundary_boxes:
            dx = max(xmin - x - hx, x - hx - xmax, 0.0)
            dy = max(ymin - y - hy, y - hy - ymax, 0.0)
            distance = min(distance, np.hypot(dx, dy) - radius)
        return float(max(0.0, distance))

    def _object_boundary_distance(self, xy: np.ndarray, yaw: float) -> float:
        """Return the minimum object-contour clearance, clamped to zero outside the system."""
        if self.continuous_layout:
            if self._object_footprint_radius or self._object_box_half_size is not None:
                if self._object_footprint_radius:
                    rx = ry = self._object_footprint_radius
                else:
                    c, s = abs(np.cos(yaw)), abs(np.sin(yaw))
                    hx, hy = self._object_box_half_size
                    rx, ry = c * hx + s * hy, s * hx + c * hy
                distance = min(
                    xy[0] - self._system_min_xy[0] - rx,
                    self._system_max_xy[0] - xy[0] - rx,
                    xy[1] - self._system_min_xy[1] - ry,
                    self._system_max_xy[1] - xy[1] - ry,
                )
                return float(max(0.0, distance))
            c, s = np.cos(yaw), np.sin(yaw)
            vertices = self._object_footprint_vertices @ np.array([[c, s], [-s, c]]) + xy
            distances = np.minimum(vertices.min(axis=0) - self._system_min_xy, self._system_max_xy - vertices.max(axis=0))
            return float(max(0.0, distances.min() - self._object_footprint_radius))
        if self._missing_boundary_boxes is not None:
            if self._object_footprint_radius:
                return self._axis_aligned_boundary_distance(*xy, 0.0, 0.0, self._object_footprint_radius)
            if self._object_box_half_size is not None:
                if yaw == 0.0:
                    return self._axis_aligned_boundary_distance(*xy, *self._object_box_half_size)
                if len(self._missing_boundary_boxes) == 1:
                    c, s = abs(np.cos(yaw)), abs(np.sin(yaw))
                    hx, hy = self._object_box_half_size
                    rx, ry = c * hx + s * hy, s * hx + c * hy
                    outer_distance = min(
                        xy[0] - self._system_min_xy[0] - rx,
                        self._system_max_xy[0] - xy[0] - rx,
                        xy[1] - self._system_min_xy[1] - ry,
                        self._system_max_xy[1] - xy[1] - ry,
                    )
                    # The enclosing box gives a lower bound on hole clearance. Only return the exact outer
                    # distance when that bound proves the hole cannot be closer; otherwise keep full geometry.
                    if outer_distance <= 0.0 or self._axis_aligned_boundary_distance(*xy, rx, ry) >= outer_distance:
                        return float(max(0.0, outer_distance))
        if self._object_footprint_radius:
            footprint = shapely.points(xy)
        else:
            c, s = np.cos(yaw), np.sin(yaw)
            x, y = self._object_footprint_vertices.T
            vertices = np.empty_like(self._object_footprint_vertices)
            vertices[:, 0] = c * x - s * y + xy[0]
            vertices[:, 1] = s * x + c * y + xy[1]
            # A scalar geometry produces a new geometry, preserving all rings and leaving the cached template intact.
            footprint = shapely.set_coordinates(self._object_footprint, vertices)
        if not shapely.covers(self._system_surface, footprint):
            return 0.0
        return float(max(0.0, shapely.distance(footprint, self._system_boundary) - self._object_footprint_radius))

    def _mover_footprints(self, qpos: np.ndarray) -> np.ndarray:
        """Return world-frame physical polygons, or centers for circular movers."""
        w, x, y, z = qpos[:, 3:7].T
        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        c, s = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
        lx, ly = self._mover_local_vertices[:, :, 0], self._mover_local_vertices[:, :, 1]
        vertices = np.empty_like(self._mover_local_vertices)
        vertices[:, :, 0] = c * lx - s * ly + qpos[:, 0, None]
        vertices[:, :, 1] = s * lx + c * ly + qpos[:, 1, None]
        footprints = shapely.polygons(vertices)
        circles = self._circular_mover_indices
        if circles.size:
            footprints[circles] = shapely.points(qpos[circles, :2])
        for i, footprint in self._mover_mesh_footprints.items():
            footprints[i] = self._place_footprint(footprint, qpos[i, :2], self._yaw(qpos[i]))
        return footprints

    def _mover_boundary_distances(self, qpos: np.ndarray) -> np.ndarray:
        """Measure physical mover outlines, using exact box/circle shortcuts where applicable."""
        if not self.continuous_layout or self._mover_mesh_footprints:
            if self._use_axis_aligned_mover_boundary and not self._mover_mesh_footprints:
                # Require exact alignment; rotated boxes keep the full geometry path, without an angular tolerance.
                if all(
                    radius > 0.0 or q[3] * q[6] + q[4] * q[5] == 0.0 for q, radius in zip(qpos, self._mover_footprint_radii, strict=True)
                ):
                    return np.array(
                        [
                            self._axis_aligned_boundary_distance(
                                *qpos[i, :2], *(self.mover_size[i, :2] if radius == 0.0 else (0.0, 0.0)), radius
                            )
                            for i, radius in enumerate(self._mover_footprint_radii)
                        ]
                    )
            return self._footprint_boundary_distances(self._mover_footprints(qpos), self._mover_footprint_radii)
        # A rotated rectangle's exact x/y extents avoid constructing and reducing four corners.
        if self.num_movers == 1:
            if self._mover_footprint_radii[0]:
                rx = ry = self._mover_footprint_radii[0]
            else:
                yaw = self._yaw(qpos[0])
                c, s = abs(np.cos(yaw)), abs(np.sin(yaw))
                hx, hy = self.mover_size[0, :2]
                rx, ry = c * hx + s * hy, s * hx + c * hy
            x, y = qpos[0, :2]
            distance = min(
                x - self._system_min_xy[0] - rx,
                self._system_max_xy[0] - x - rx,
                y - self._system_min_xy[1] - ry,
                self._system_max_xy[1] - y - ry,
            )
            return np.array([max(0.0, distance)])
        w, qx, qy, qz = qpos[:, 3:7].T
        yaw = np.arctan2(2 * (w * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
        c, s = np.abs(np.cos(yaw)), np.abs(np.sin(yaw))
        hx, hy = self.mover_size[:, :2].T
        rx, ry = c * hx + s * hy, s * hx + c * hy
        circles = self._circular_mover_indices
        rx[circles] = ry[circles] = self._mover_footprint_radii[circles]
        x, y = qpos[:, :2].T
        dx = np.minimum(x - self._system_min_xy[0], self._system_max_xy[0] - x) - rx
        dy = np.minimum(y - self._system_min_xy[1], self._system_max_xy[1] - y) - ry
        return np.maximum(0.0, np.minimum(dx, dy))

    def _reset_movers_valid(self, qpos: np.ndarray) -> bool:
        """Keep existing mover constraints and also exclude physical overlap with undersized collision shapes."""
        if not self.qpos_is_valid(qpos, self.c_size, add_safety_offset=True).all():
            return False
        if self.check_mover_collision(self.mover_names, self.c_size, add_safety_offset=True, mover_qpos=qpos):
            return False
        if np.any(self._mover_boundary_distances(qpos) <= self._BOUNDARY_EPS):
            return False
        footprints = self._mover_footprints(qpos)
        for i in range(self.num_movers):
            gaps = shapely.distance(footprints[i], footprints[i + 1 :])
            if np.any(gaps <= self._mover_footprint_radii[i] + self._mover_footprint_radii[i + 1 :] + self._BOUNDARY_EPS):
                return False
        return True

    def _reset_object_movers_valid(self, xy: np.ndarray, qpos: np.ndarray) -> bool:
        """Check physical mover-object separation and the configured mover collision envelopes."""
        footprint = self._place_footprint(self._object_footprint, xy, self.object_start_yaw)
        gaps = shapely.distance(footprint, self._mover_footprints(qpos))
        if np.any(gaps <= self._object_footprint_radius + self._mover_footprint_radii + self._BOUNDARY_EPS):
            return False
        c_size = self.get_c_size_arr(self.c_size + self.c_size_offset, self.num_movers)
        if self.c_shape == 'circle':
            gaps = shapely.distance(footprint, shapely.points(qpos[:, :2])) - c_size[:, 0]
        else:
            vertices = geometry_2D_utils.get_2D_rect_vertices(qpos, c_size).transpose(0, 2, 1)
            gaps = shapely.distance(footprint, shapely.polygons(vertices))
        return bool(np.all(gaps > self._object_footprint_radius + self._BOUNDARY_EPS))

    def _sample_object_position(self, yaw: float, clearance: float) -> np.ndarray:
        """Sample center coordinates and reject footprints too close to outer edges or holes."""
        c, s = np.cos(yaw), np.sin(yaw)
        vertices = self._object_footprint_vertices @ np.array([[c, s], [-s, c]])
        margin = self._object_footprint_radius + clearance + self._BOUNDARY_EPS
        low = self._system_min_xy - vertices.min(axis=0) + margin
        high = self._system_max_xy - vertices.max(axis=0) - margin
        if np.all(low < high):
            for _ in range(self.max_reset_attempts):
                xy = self.np_random.uniform(low, high)
                if self._object_boundary_distance(xy, yaw) > clearance + self._BOUNDARY_EPS:
                    return xy
        raise ValueError('No valid object pose found: increase the layout size, reduce the object, or disable require_mover_clearance.')

    def _compute_default_cam_config(
        self,
        layout_tiles: np.ndarray,
        tile_params: dict[str, Any] | None = None,
        factor: float = 1.1,
    ) -> dict[str, Any]:
        if tile_params and 'size' in tile_params:
            tile_size = tile_params['size'][:2]
        else:
            tile_size = np.array([0.12, 0.12])

        x, y = layout_tiles.shape * tile_size

        diag = np.sqrt(x**2 + y**2)
        distance = (diag * factor) / np.cos(np.radians(-65.0))

        return {
            'distance': distance,
            'azimuth': 90.0,
            'elevation': -65.0,
            'lookat': np.array([x, y, 0.067]),
        }

    def update_cached_actuator_mujoco_data(self) -> None:
        """Update all cached information about MuJoCo actuators, such as names and ids."""
        self.mover_actuator_x_names = mujoco_utils.get_mujoco_type_names(self.model, obj_type='actuator', name_pattern='mover_actuator_x')
        self.mover_actuator_y_names = mujoco_utils.get_mujoco_type_names(self.model, obj_type='actuator', name_pattern='mover_actuator_y')
        if self.learn_mover_c_rotation:
            self.mover_actuator_c_names = mujoco_utils.get_mujoco_type_names(
                self.model, obj_type='actuator', name_pattern='mover_actuator_c'
            )

        self.mover_actuator_x_ids = np.zeros((len(self.mover_actuator_x_names),), dtype=np.int32)
        self.mover_actuator_y_ids = np.zeros((len(self.mover_actuator_x_names),), dtype=np.int32)
        if self.learn_mover_c_rotation:
            self.mover_actuator_c_ids = np.zeros((len(self.mover_actuator_x_names),), dtype=np.int32)
        for idx_a, actuator_x_name in enumerate(self.mover_actuator_x_names):
            self.mover_actuator_x_ids[idx_a] = self.model.actuator(actuator_x_name).id
            self.mover_actuator_y_ids[idx_a] = self.model.actuator(self.mover_actuator_y_names[idx_a]).id
            if self.learn_mover_c_rotation:
                self.mover_actuator_c_ids[idx_a] = self.model.actuator(self.mover_actuator_c_names[idx_a]).id

        if self.learn_jerk:
            ids = [self.mover_actuator_x_ids, self.mover_actuator_y_ids]
            if self.learn_mover_c_rotation:
                ids.append(self.mover_actuator_c_ids)
            self.mover_actuator_actadr = self.model.actuator_actadr[np.column_stack(ids)]

        for mover_idx in range(self.num_movers):
            self.impedance_controllers[mover_idx].update_cached_mujoco_data(self.model)

        # object
        object_joint_name = mujoco_utils.get_mujoco_type_names(self.model, obj_type='joint', name_pattern='object')[0]
        self.object_joint_qpos_adr, self.object_joint_qvel_adr, self.object_joint_qpos_ndim, _ = mujoco_utils.get_joint_addrs_and_ndims(
            self.model, object_joint_name
        )

    def _object_geom_xml(self) -> str:
        """Generate MuJoCo XML geometry definition for the current object.

        :return: a string containing the MuJoCo XML geometry definition
        """

        def box_volume(width: float, height: float, depth: float) -> float:
            """Calculate the volume of a box geometry.

            :param width: the width (x-direction half-size) of the box
            :param height: the height (y-direction half-size) of the box
            :param depth: the depth (z-direction half-size) of the box
            :return: the volume of the box in cubic meters (accounts for half-sizes by factor of 8)
            """
            return 8 * width * height * depth

        def object_masses(shape: str) -> tuple[float, float]:
            """Calculate mass distribution for object components.

            For simple shapes (box, cylinder, triangle), returns all mass to the main component.
            For composite shapes, distributes mass proportionally based on volume and component counts.

            :param shape: the object shape type
            :return: a tuple of (mass_per_main_bar, mass_per_segment)
            """
            if shape in {'square_box', 'box', 'cylinder', 'triangle'}:
                return (self.object_mass, 0)

            b_volume = box_volume(self.object_segment_width, self.object_height, self.object_depth)
            if shape in {'h_shape', 'e_shape', 'o_shape'}:
                segment_half_width = self.object_width - (1 if shape == 'e_shape' else 2) * self.object_segment_width
                s_volume = box_volume(segment_half_width, self.object_segment_width, self.object_depth)
                main_count = 1 if shape == 'e_shape' else 2
                segment_count = {'h_shape': 1, 'e_shape': 3, 'o_shape': 2}[shape]
            else:
                s_volume = box_volume(segment_width_half, self.object_segment_width, self.object_depth)
                main_count = 1
                segment_count = {'t_shape': 2, 'plus_shape': 2, 'l_shape': 1}[shape]
            volume = main_count * b_volume + segment_count * s_volume

            return (
                self.object_mass * (b_volume / volume),
                self.object_mass * (s_volume / volume),
            )

        def box_geom(width: float, height: float, depth: float, mass: float, x: float = 0, y: float = 0, z: float = 0) -> str:
            """Generate XML for a box geometry.

            :param width: the width (half-size) of the box
            :param height: the height (half-size) of the box
            :param depth: the depth (half-size) of the box
            :param mass: the mass of the box
            :param x: the x-position offset from parent body center, defaults to 0
            :param y: the y-position offset from parent body center, defaults to 0
            :param z: the z-position offset from parent body center, defaults to 0
            :return: a string containing the MuJoCo XML for the box geometry
            """
            pos_str = f' pos="{x} {y} {z}"' if any([x, y, z]) else ''
            return f'\t\t\t<geom type="box" size="{width} {height} {depth}" mass="{mass}" {pos_str} />'

        def cylinder_geom(radius: float, depth: float, mass: float) -> str:
            """Generate XML for a cylinder geometry.

            :param radius: the radius of the cylinder
            :param depth: the height (half-size) of the cylinder
            :param mass: the mass of the cylinder
            :return: a string containing the MuJoCo XML for the cylinder geometry
            """
            return f'\t\t\t<geom type="cylinder" size="{radius} {depth}" mass="{mass}" />'

        segment_width_half = (self.object_width - self.object_segment_width) / 2
        segment_pos = segment_width_half + self.object_segment_width
        masses = object_masses(self.object_type)

        match self.object_type:
            case 'square_box':
                return box_geom(self.object_width, self.object_width, self.object_depth, masses[0])
            case 'box':
                return box_geom(self.object_width, self.object_height, self.object_depth, masses[0])
            case 'cylinder':
                return cylinder_geom(self.object_radius, self.object_depth, masses[0])
            case 't_shape':
                return '\n'.join(
                    [
                        box_geom(self.object_segment_width, self.object_height, self.object_depth, masses[0]),
                        box_geom(
                            segment_width_half,
                            self.object_segment_width,
                            self.object_depth,
                            masses[1],
                            -segment_pos,
                            self.object_height - self.object_segment_width,
                            0,
                        ),
                        box_geom(
                            segment_width_half,
                            self.object_segment_width,
                            self.object_depth,
                            masses[1],
                            segment_pos,
                            self.object_height - self.object_segment_width,
                            0,
                        ),
                    ]
                )
            case 'l_shape':
                return '\n'.join(
                    [
                        box_geom(self.object_segment_width, self.object_height, self.object_depth, masses[0]),
                        box_geom(
                            segment_width_half,
                            self.object_segment_width,
                            self.object_depth,
                            masses[1],
                            segment_pos,
                            -1 * (self.object_height - self.object_segment_width),
                            0,
                        ),
                    ]
                )
            case 'plus_shape':
                return '\n'.join(
                    [
                        box_geom(self.object_segment_width, self.object_height, self.object_depth, masses[0]),
                        box_geom(segment_width_half, self.object_segment_width, self.object_depth, masses[1], -segment_pos, 0, 0),
                        box_geom(segment_width_half, self.object_segment_width, self.object_depth, masses[1], segment_pos, 0, 0),
                    ]
                )
            case 'triangle':
                return f'\t\t\t<geom type="mesh" mesh="pushing_triangle" mass="{masses[0]}" />'
            case 'h_shape' | 'e_shape' | 'o_shape':
                w, h, s = self.object_width, self.object_height, self.object_segment_width
                if self.object_type == 'e_shape':
                    boxes = [(s, h, -w + s, 0)] + [(w - s, s, s, y) for y in (-h + s, 0, h - s)]
                else:
                    boxes = [(s, h, -w + s, 0), (s, h, w - s, 0)]
                    ys = [0] if self.object_type == 'h_shape' else [-h + s, h - s]
                    boxes += [(w - 2 * s, s, 0, y) for y in ys]
                main_count = 1 if self.object_type == 'e_shape' else 2
                return '\n'.join(
                    box_geom(bw, bh, self.object_depth, masses[0] if idx < main_count else masses[1], x, y)
                    for idx, (bw, bh, x, y) in enumerate(boxes)
                )
            case shape:
                raise ValueError(f'Unsupported object shape {shape}')

    @property
    def _object_xml(self) -> str:
        """Generate the complete MuJoCo XML definition for the object body.

        :return: a string containing the complete MuJoCo XML body definition including joint and geometry
        """
        geom_xml = self._object_geom_xml()
        goal_xml = geom_xml if self.learn_pose else '\n\t\t\t<geom name="object_goal" type="sphere" material="red" size="0.02" />'

        return (
            f'\n\t\t<!-- object -->\n\t\t<body name="object" '
            f'pos="{self.object_xy_start_pos[0]} {self.object_xy_start_pos[1]} {self.object_depth}" '
            f'euler="0 0 {self.object_start_yaw}" childclass="object">'
            f'\n\t\t\t<joint name="object_joint" type="free" damping="0.01" />'
            f'\n{geom_xml}\n\t\t</body>\n\t\t<body name="object_goal" '
            f'pos="{self.object_xy_goal_pos[0]} {self.object_xy_goal_pos[1]} {self.object_depth}" '
            f'euler="0 0 {self.object_goal_yaw}" childclass="object_goal">\n{goal_xml}\n\t\t</body>'
        )

    def _custom_xml_string_callback(self, custom_model_xml_strings: dict | None) -> dict[str, str]:
        """Generate custom XML strings for the environment model.
        This method is called during model initialization to add custom objects and modifications to the base MuJoCo model.

        :return: a dict of XML strings to be inserted into the model
        """
        if custom_model_xml_strings is None:
            custom_model_xml_strings = {}

        # actuators
        if self.impedance_controllers is not None:
            mover_actuator_list = ['\n\t<actuator>', '\t\t<!-- mover actuators -->']

            for idx_mover, impedance_controller in enumerate(self.impedance_controllers):
                joint_name = self.mover_joint_names[idx_mover]
                mover_mass = impedance_controller.mover_mass
                # The principal axes of a mesh need not coincide with the mover axes.
                mover_inertia_z = impedance_controller.mover_inertia[2]

                if self.learn_jerk:
                    mover_actuator_list.extend(
                        [
                            f'\t\t<general name="mover_actuator_x_{idx_mover}" joint="{joint_name}" gear="1 0 0 0 0 0" '
                            f'dyntype="integrator" gaintype="fixed" gainprm="{mover_mass} 0 0" biastype="none" actearly="true"/>',
                            f'\t\t<general name="mover_actuator_y_{idx_mover}" joint="{joint_name}" gear="0 1 0 0 0 0" '
                            f'dyntype="integrator" gaintype="fixed" gainprm="{mover_mass} 0 0" biastype="none" actearly="true"/>',
                        ]
                    )
                    if self.learn_mover_c_rotation:
                        mover_actuator_list.extend(
                            [
                                f'\t\t<general name="mover_actuator_c_{idx_mover}" joint="{joint_name}" gear="0 0 0 0 0 1" '
                                f'dyntype="integrator" gaintype="fixed" gainprm="{mover_inertia_z} 0 0" biastype="none" actearly="true"/>',
                            ]
                        )
                else:
                    mover_actuator_list.extend(
                        [
                            f'\t\t<general name="mover_actuator_x_{idx_mover}" joint="{joint_name}" gear="1 0 0 0 0 0" dyntype="none" '
                            f'gaintype="fixed" gainprm="{mover_mass} 0 0" biastype="none"/>',
                            f'\t\t<general name="mover_actuator_y_{idx_mover}" joint="{joint_name}" gear="0 1 0 0 0 0" '
                            f'dyntype="none" gaintype="fixed" gainprm="{mover_mass} 0 0" biastype="none"/>',
                        ]
                    )
                    if self.learn_mover_c_rotation:
                        mover_actuator_list.extend(
                            [
                                f'\t\t<general name="mover_actuator_c_{idx_mover}" joint="{joint_name}" gear="0 0 0 0 0 1" '
                                f'dyntype="none" gaintype="fixed" gainprm="{mover_inertia_z} 0 0" biastype="none"/>',
                            ]
                        )

                mover_actuator_list.append(impedance_controller.generate_actuator_xml_string(idx_mover=idx_mover))

            mover_actuator_list.append('\t</actuator>')

            custom_outworldbody_xml_str = custom_model_xml_strings.get('custom_outworldbody_xml_str', None)
            mover_actuator_xml_str = '\n'.join(mover_actuator_list)
            if custom_outworldbody_xml_str is not None:
                custom_outworldbody_xml_str += mover_actuator_xml_str
            else:
                custom_outworldbody_xml_str = mover_actuator_xml_str
            custom_model_xml_strings['custom_outworldbody_xml_str'] = custom_outworldbody_xml_str

        custom_model_xml_strings['custom_default_xml_str'] = (
            '\n\t\t<default class="object">\n\t\t\t<geom material="red" group="2" '
            f'friction="{self.object_sliding_friction} {self.object_torsional_friction} 0.0001" priority="1" />\n\t\t</default>'
            '\n\t\t<default class="object_goal">\n\t\t\t<geom material="red_transparent" contype="0" conaffinity="0" group="1" />'
            '\n\t\t</default>'
        )

        if self.object_type == 'triangle':
            w, h, d = self.object_width, self.object_height, self.object_depth
            vertices = ' '.join(f'{x} {y} {z}' for z in (-d, d) for x, y in [(-w, -h), (w, -h), (0, h)])
            custom_model_xml_strings['custom_assets_xml_str'] = (
                custom_model_xml_strings.get('custom_assets_xml_str', '') + f'\n\t\t<mesh name="pushing_triangle" vertex="{vertices}" />'
            )

        # object
        custom_worldbody_xml_str = custom_model_xml_strings.get('custom_worldbody_xml_str', None)
        if custom_worldbody_xml_str is not None:
            custom_worldbody_xml_str += self._object_xml
        else:
            custom_worldbody_xml_str = self._object_xml
        custom_model_xml_strings['custom_worldbody_xml_str'] = custom_worldbody_xml_str

        return custom_model_xml_strings

    def reload_model(self, mover_start_xy_pos: np.ndarray | None = None) -> None:
        """Generate a new model XML string with new start positions for mover and object and a new object goal position and reload the
        model. In this environment, it is necessary to reload the model to ensure that the actuators work as expected.
        Refresh geometry caches after direct parameter changes; reuse an up-to-date object footprint.

        :param mover_start_xy_pos: None or a numpy array of shape (num_movers,2) containing the (x,y) starting positions of each mover,
            defaults to None. If set to None, the movers will be placed in the center of the tiles that are added to the XML string first.
        """
        custom_model_xml_strings = self._custom_xml_string_callback(
            custom_model_xml_strings=self.custom_model_xml_strings_before_cb,
        )
        model_xml_str = self.generate_model_xml_string(
            mover_start_xy_pos=mover_start_xy_pos,
            mover_goal_xy_pos=None,
            custom_xml_strings=custom_model_xml_strings,
        )
        self.model = mujoco.MjModel.from_xml_string(model_xml_str)
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)

        # update cached mujoco data
        self.update_cached_mover_mujoco_data()
        self.update_cached_actuator_mujoco_data()

        if self._object_footprint_key() != getattr(self, '_cached_object_footprint_key', None):
            self._cache_object_footprint()
        self._object_goal_boundary_distance = self._object_boundary_distance(self.object_xy_goal_pos, self.object_goal_yaw)

        if self.learn_pose or self.object_centric_obs:
            episode_geoms = self._geoms(name='object')
            self._episode_object_geoms = episode_geoms.copy()
            self._episode_base_poly = sg.MultiPolygon(
                [self._geom_to_shapely(episode_geoms[i]) for i in range(episode_geoms.shape[0]) if episode_geoms[i].any()]
            )
            if self.object_type in {'h_shape', 'e_shape', 'o_shape'}:
                self._episode_base_poly = shapely.union_all(self._episode_base_poly.geoms)
            self._episode_desired_goal = np.array(
                [
                    self.object_xy_goal_pos[0],
                    self.object_xy_goal_pos[1],
                    np.sin(self.object_goal_yaw),
                    np.cos(self.object_goal_yaw),
                ]
            )
            self._episode_goal_poly = self._pose_poly(self._episode_base_poly, self._episode_desired_goal)
            self._episode_outline = shapely.unary_union(self._episode_base_poly)  # one polygon: no inner edges

        if self.render_mode is not None:
            self.viewer_collection.reload_model(self.model, self.data)
        self.render()

    def _sample_object_params(self, options: dict[str, Any]) -> None:
        """Sample random object parameters from the configured ranges.

        :param options: a dictionary of parameter overrides. Keys can include 'object_type', 'object_start_yaw',
            'object_goal_yaw', and any object property like 'object_width', 'object_height', etc.
            An explicit 'object_type' overrides the configured selection for this episode, including types outside its list.
        """
        if 'object_type' in options:
            object_type = options['object_type']
        else:
            object_type = self.object_types[0] if len(self.object_types) == 1 else str(self.np_random.choice(self.object_types))
        assert isinstance(object_type, str) and object_type in DEFAULT_OBJECT_TYPES
        self.object_type = object_type

        object_ranges = self.object_ranges
        if self.object_type in {'h_shape', 'e_shape', 'o_shape'} and object_ranges is DEFAULT_OBJECT_RANGES:
            object_ranges = {**object_ranges, 'segment_width': (0.01, 0.01)}

        self.object_start_yaw = options.get('object_start_yaw', self.np_random.uniform(low=-np.pi, high=np.pi))
        self.object_goal_yaw = options.get('object_goal_yaw', self.np_random.uniform(low=-np.pi, high=np.pi))

        for prop in ['width', 'height', 'depth', 'radius', 'segment_width', 'mass']:
            if self.object_type in {'h_shape', 'e_shape', 'o_shape', 'triangle'} and not np.all(np.isfinite(object_ranges[prop])):
                raise ValueError(f'{self.object_type}: {prop} range must be finite.')
            setattr(self, f'object_{prop}', options.get(f'object_{prop}', self.np_random.uniform(*object_ranges[prop])))

        if self.object_type in {'h_shape', 'e_shape', 'o_shape', 'triangle'}:
            if self.object_type == 'triangle':
                self.object_height = np.sqrt(3) * self.object_width / 2
            properties = ['width', 'height', 'depth', 'mass']
            if self.object_type != 'triangle':
                properties.append('segment_width')
            for prop in properties:
                value = getattr(self, f'object_{prop}')
                if not np.isfinite(value) or value <= 0:
                    raise ValueError(f'{self.object_type}: object_{prop} must be finite and positive.')
            if self.object_type != 'triangle':
                width_factor = 1 if self.object_type == 'e_shape' else 2
                height_factor = {'h_shape': 1, 'e_shape': 3, 'o_shape': 2}[self.object_type]
                if (
                    self.object_width <= width_factor * self.object_segment_width
                    or self.object_height <= height_factor * self.object_segment_width
                ):
                    raise ValueError(f'{self.object_type}: object_segment_width leaves no open gaps; increase width/height or reduce it.')

    def _reset_callback(self, options: dict[str, Any] | None = None) -> None:
        """Sample collision-free center positions; explicit poses override only optional passage clearance."""
        options = options or {}
        self._sample_object_params(options)
        self._cache_object_footprint()
        if not np.isfinite([self.object_start_yaw, self.object_goal_yaw]).all():
            raise ValueError('Object start and goal yaw must be finite.')

        fixed = {}
        for key, shape in (
            ('mover_xy_start_pos', (self.num_movers, 2)),
            ('object_xy_start_pos', (2,)),
            ('object_xy_goal_pos', (2,)),
        ):
            if key in options:
                value = np.asarray(options[key], dtype=np.float64)
                if value.shape != shape or not np.isfinite(value).all():
                    raise ValueError(f'{key} must contain finite center coordinates with shape {shape}.')
                fixed[key] = value.copy()

        start_qpos = np.zeros((self.num_movers, 7))
        start_qpos[:, 2] = self.initial_mover_zpos
        start_qpos[:, 3] = 1
        if 'mover_xy_start_pos' in fixed:
            start_qpos[:, :2] = fixed['mover_xy_start_pos']
            if not self._reset_movers_valid(start_qpos):
                raise ValueError('mover_xy_start_pos causes a mover collision or violates the system boundary clearance.')
        for key, yaw in (('object_xy_start_pos', self.object_start_yaw), ('object_xy_goal_pos', self.object_goal_yaw)):
            if key in fixed and self._object_boundary_distance(fixed[key], yaw) <= self._BOUNDARY_EPS:
                raise ValueError(f'{key} places the object footprint on or outside the system boundary, including missing tiles.')
        if 'object_xy_start_pos' in fixed and 'object_xy_goal_pos' in fixed:
            if np.linalg.norm(fixed['object_xy_start_pos'] - fixed['object_xy_goal_pos']) <= self.min_object_goal_dist:
                raise ValueError(f'Object start and goal centers must be more than {self.min_object_goal_dist} m apart.')
        if 'object_xy_start_pos' in fixed and 'mover_xy_start_pos' in fixed:
            if not self._reset_object_movers_valid(fixed['object_xy_start_pos'], start_qpos):
                raise ValueError('The fixed object and mover start poses collide.')

        clearance = self._mover_passage_clearance if self.require_mover_clearance else 0.0
        for _ in range(self.max_reset_attempts):
            object_xy = (
                fixed['object_xy_start_pos']
                if 'object_xy_start_pos' in fixed
                else self._sample_object_position(self.object_start_yaw, clearance)
            )
            goal_xy = (
                fixed['object_xy_goal_pos']
                if 'object_xy_goal_pos' in fixed
                else self._sample_object_position(self.object_goal_yaw, clearance)
            )
            if np.linalg.norm(object_xy - goal_xy) <= self.min_object_goal_dist:
                continue
            if 'mover_xy_start_pos' not in fixed:
                start_qpos[:, :2] = self.np_random.uniform(self.min_xy_pos, self.max_xy_pos, size=(self.num_movers, 2))
                if not self._reset_movers_valid(start_qpos):
                    continue
            if self._reset_object_movers_valid(object_xy, start_qpos):
                self.object_xy_start_pos = object_xy.copy()
                self.object_xy_goal_pos = goal_xy.copy()
                break
        else:
            raise ValueError(
                f'No collision-free reset configuration found after {self.max_reset_attempts} attempts; check layout and options.'
            )

        self.steps_at_goal = 0

        # reload model with new start pos and goal pos
        self.reload_model(mover_start_xy_pos=start_qpos[:, :2])

        # reset mover control vars
        self._last_raw_yaw = None
        self._accumulated_yaw = 0.0
        self.set_vel_xy.fill(0.0)
        self.set_vel_c.fill(0.0)
        self._c_braking_direction.fill(0)

        # reset corrective movement measurement
        self.cm_measurement.reset()

        # reset throughput measurement
        self.time_to_success_s = -1
        self.num_elapsed_cycles = 0
        self.success_counter = 0

    def _step_callback(self, action) -> np.ndarray:
        """Ensures the maximum dynamics of the actions (accelerations or jerks).

        :param action: a numpy array of shape (num_movers * 2,) if ``learn_mover_c_rotation=False`` else (num_movers * 3,), which
            specifies the next action (jerk or acceleration)
        :return: the possibly modified action (shape: (num_movers,2) if ``learn_mover_c_rotation=False`` else (num_movers,3))
        """
        action = action.reshape((self.num_movers, 3 if self.learn_mover_c_rotation else 2))

        def ensure_max_action_dynamics(action: np.ndarray, max_action_dyn: float) -> np.ndarray:
            action_norm_tmp = np.linalg.norm(action, ord=2, axis=1)
            action_norm = np.where(action_norm_tmp <= max_action_dyn, 1.0, action_norm_tmp)[:, None]
            action_max_vals = np.where(action_norm == 1.0, 1.0, max_action_dyn)
            action_new = np.divide(action, action_norm) * action_max_vals

            return action_new

        max_dyn_action = np.zeros(action.shape)
        # ensure maximum acceleration or jerk
        xy_action = action[:, :2]
        assert xy_action.shape == (self.num_movers, 2)
        max_xy_action_dyn = self.j_max_xy if self.learn_jerk else self.a_max_xy
        max_dyn_action[:, :2] = ensure_max_action_dynamics(xy_action, max_xy_action_dyn)

        if self.learn_mover_c_rotation:
            c_action = action[:, 2:]
            assert c_action.shape == (self.num_movers, 1)
            max_c_action_dyn = self.j_max_c if self.learn_jerk else self.a_max_c
            max_dyn_action[:, 2:] = ensure_max_action_dynamics(c_action, max_c_action_dyn)

        return max_dyn_action

    def _c_braking_profile(self, vel: float, acc: float) -> tuple[float, float, float]:
        """Return minimum/maximum yaw displacement and first braking acceleration until rest.

        Sum the discrete updates a += j*dt, v += a*dt, p += v*dt in closed form.
        Use one cycle as time unit and one maximum jerk increment as acceleration unit.
        """
        dt = float(self.cycle_time)
        da = float(self.j_max_c) * dt
        limit = float(self.a_max_c) / da
        a = acc / da
        v = vel / (da * dt)

        # Choose the braking direction after ramping the current acceleration to zero.
        n = np.floor(abs(a))
        direction = np.copysign(1, v + np.copysign(n * (abs(a) - (n + 1) / 2), a))
        a *= direction
        v *= direction

        # Full negative jerk until the acceleration limit or the final ramp.
        # The fractional part accounts for the switch between discrete cycles.
        fraction = a - np.floor(a)
        peak_sq = v + (a * (a - 1) - fraction * (1 - fraction)) / 2
        ramp = max(0, np.floor(a + min(limit, np.sqrt(max(0, peak_sq)))))

        # A reversal can reach the opposite angle limit before coming to rest.
        turning = 0.0
        if v < 0:
            k = np.floor(a - 0.5 - np.sqrt(max(0, (a - 0.5) ** 2 + 2 * v)))
            turning = k * (v + (k + 1) * (a - (k + 2) / 3) / 2)
        distance = ramp * (v + (ramp + 1) * (a - (ramp + 2) / 3) / 2)
        v += ramp * (a - (ramp + 1) / 2)

        # Hold maximum deceleration while leaving enough speed to ramp back to zero.
        n = np.floor(limit)
        tail = n * (limit - (n + 1) / 2)
        hold = max(0, np.floor((v - tail) / limit))
        distance += hold * (v - (hold + 1) * limit / 2)
        v -= hold * limit

        # Final ramp: choose its first acceleration so its sum cancels the residual speed.
        n = max(1, np.ceil((np.sqrt(1 + 8 * max(0, v)) - 1) / 2))
        decel = v / n + (n - 1) / 2
        distance += (n - 1) * (v / 2 - n * (n + 1) / 12)
        first_acc = a - 1 if ramp else (-limit if hold else -decel)
        scale = direction * da * dt**2
        turning *= scale
        distance *= scale
        return min(0.0, turning, distance), max(0.0, turning, distance), direction * first_acc * da

    def _limit_c_jerk(self, yaw: np.ndarray, acc: np.ndarray, action: np.ndarray, jerk: np.ndarray) -> None:
        """Limit jerk in place so the mover can still brake to rest within both angle limits."""
        dt = self.cycle_time
        for i in range(self.num_movers):
            v, a = float(self.set_vel_c[i, 0]), float(acc[i, 0])
            direction = self._c_braking_direction[i]
            # Complete the braking ramp unless the command points away from the limit.
            if not direction or direction * action[i, 0] < 0 or (abs(v) < 1e-12 and abs(a) < 1e-12):
                next_acc = a + float(jerk[i, 0]) * dt
                next_vel = v + next_acc * dt
                next_yaw = yaw[i, 0] + next_vel * dt
                low, high, _ = self._c_braking_profile(next_vel, next_acc)
                if next_yaw + high > self.p_max_c:
                    self._c_braking_direction[i] = 1
                elif next_yaw + low < -self.p_max_c:
                    self._c_braking_direction[i] = -1
                else:
                    self._c_braking_direction[i] = 0
                    continue

            _, _, brake_acc = self._c_braking_profile(v, a)
            jerk[i, 0] = max(-self.j_max_c, min(self.j_max_c, (brake_acc - a) / dt))

    def _before_mujoco_step_callback(self, action: np.ndarray) -> None:
        """Apply the next action, i.e. it sets the jerk or acceleration, ensuring the minimum and maximum velocity and acceleration
        (for one cycle).

        :param action: a numpy array of shape (num_movers * 2,) if ``learn_mover_c_rotation=False`` else (num_movers * 3,), which
            specifies the next action (jerk or acceleration)
        """
        action_shape = (self.num_movers, 3 if self.learn_mover_c_rotation else 2)
        if action.shape != action_shape:
            action = action.reshape(action_shape)

        xy_action = action[:, :2]
        if self.learn_mover_c_rotation:
            c_action = action[:, 2:]
            c_vel = self.set_vel_c
            if self.p_max_c is not None:
                mover_yaw = self._get_accumulated_mover_yaw()

        if self.learn_jerk:
            set_acc = self.get_mover_set_acc()

            # xy
            xy_acc = set_acc[:, :2]
            next_acc_xy_tmp, next_jerk_xy = self.ensure_max_dyn_val(current_values=xy_acc, max_value=self.a_max_xy, next_derivs=xy_action)
            self.set_vel_xy, next_acc_xy = self.ensure_max_dyn_val(
                current_values=self.set_vel_xy,
                max_value=self.v_max_xy,
                next_derivs=next_acc_xy_tmp,
            )
            if (next_acc_xy_tmp != next_acc_xy).any():
                next_jerk_xy = (next_acc_xy - xy_acc) / self.cycle_time
            xy_ctrl = next_jerk_xy.copy()

            # c
            if self.learn_mover_c_rotation:
                c_acc = set_acc[:, 2:3]

                next_acc_c_tmp = np.clip(c_acc + c_action * self.cycle_time, -self.a_max_c, self.a_max_c)
                v_pred = c_vel + next_acc_c_tmp * self.cycle_time
                next_vel_c = np.clip(v_pred, -self.v_max_c, self.v_max_c)

                next_acc_c = (next_vel_c - c_vel) / self.cycle_time

                next_jerk_c = np.clip((next_acc_c - c_acc) / self.cycle_time, -self.j_max_c, self.j_max_c)
                if self.p_max_c is not None and self.j_max_c > 0 and self.a_max_c > 0:
                    self._limit_c_jerk(mover_yaw, c_acc, c_action, next_jerk_c)

                # Jerk clipping can prevent reaching next_vel_c in this cycle.
                self.set_vel_c += (c_acc + next_jerk_c * self.cycle_time) * self.cycle_time
                c_ctrl = np.squeeze(next_jerk_c)
        else:
            # xy
            self.set_vel_xy, xy_ctrl = self.ensure_max_dyn_val(
                current_values=self.set_vel_xy, max_value=self.v_max_xy, next_derivs=xy_action
            )

            # c
            if self.learn_mover_c_rotation:
                dt = self.cycle_time
                a_max = self.a_max_c
                next_vel_c = np.clip(c_vel + c_action * dt, -self.v_max_c, self.v_max_c)
                if self.p_max_c is not None and a_max > 0:
                    # Invert the discrete stopping distance over n cycles, including this one.
                    dist = np.maximum(0.0, self.p_max_c - np.sign(next_vel_c) * mover_yaw)
                    n = 1 + np.floor((np.sqrt(1 + 8 * dist / (a_max * dt**2)) - 1) / 2)
                    v_safe_c = dist / (n * dt) + 0.5 * (n - 1) * a_max * dt
                    next_vel_c = np.clip(next_vel_c, -v_safe_c, v_safe_c)

                next_acc_c = np.clip((next_vel_c - c_vel) / dt, -a_max, a_max)
                self.set_vel_c = c_vel + next_acc_c * dt
                c_ctrl = np.squeeze(next_acc_c)

        self.data.ctrl[self.mover_actuator_x_ids] = xy_ctrl[:, 0]
        self.data.ctrl[self.mover_actuator_y_ids] = xy_ctrl[:, 1]
        if self.learn_mover_c_rotation:
            self.data.ctrl[self.mover_actuator_c_ids] = c_ctrl

        assert self.impedance_controllers is not None

        for mover_idx, controller in enumerate(self.impedance_controllers):
            if self.learn_mover_c_rotation:
                # Project onto the closest level orientation. The controller normalizes quat_d.
                quat_d = self.data.xquat[controller.mover_body_id].copy()
                quat_d[1:3] = 0.0
            else:
                quat_d = np.array([1, 0, 0, 0])
            controller.update(
                model=self.model,
                data=self.data,
                pos_d=np.array(
                    [0, 0, self.initial_mover_zpos + self.mover_size[mover_idx, 2] if self.mover_size.ndim == 2 else self.mover_size[2]]
                ),
                quat_d=quat_d,
            )

    def _after_mujoco_step_callback(self):
        """Check whether corrective movements (overshoot or distance corrections) occurred and increase the corresponding counter if
        necessary.
        """
        current_object_pose = self.data.qpos[self.object_joint_qpos_adr : self.object_joint_qpos_adr + self.object_joint_qpos_ndim]
        current_object_pose = self.data.qpos[self.object_joint_qpos_adr : self.object_joint_qpos_adr + self.object_joint_qpos_ndim]
        object_achieved_goal = current_object_pose[:2]
        object_desired_goal = self.object_xy_goal_pos.copy()

        # corrective movements
        self.cm_measurement.update_distance_corrections(current_object_pose=object_achieved_goal, object_target_pose=object_desired_goal)
        self.cm_measurement.update_overshoot_corrections(current_object_pose=object_achieved_goal, object_target_pose=object_desired_goal)

        # throughput
        if self.success_counter < 150:
            self.num_elapsed_cycles += 1
            object_geoms = None
            if self.learn_pose:
                object_geoms = self._geoms(name='object')[np.newaxis]
                w, x, y, z = current_object_pose[3:]
                object_yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
                object_achieved_goal = np.append(object_achieved_goal, [np.sin(object_yaw), np.cos(object_yaw)])
                object_desired_goal = np.append(object_desired_goal, [np.sin(self.object_goal_yaw), np.cos(self.object_goal_yaw)])
            goal_reached, _ = self._is_goal_reached(object_achieved_goal[np.newaxis], object_desired_goal[np.newaxis], object_geoms)
            if isinstance(goal_reached, np.ndarray):
                assert goal_reached.shape == (1,)
                goal_reached = goal_reached[0]
            if goal_reached:
                if self.success_counter == 0:
                    self.time_to_success_s = self.num_elapsed_cycles * (1 / 1000)  # in s
                self.success_counter += 1
            else:
                self.success_counter = 0

    def compute_terminated(
        self, achieved_goal: np.ndarray, desired_goal: np.ndarray, info: dict[str, Any] | None = None
    ) -> np.ndarray | bool:
        """Compute whether the episode should terminate.

        The episode terminates if there is a collision between movers, a collision with a wall, or if early termination conditions are
        met (when configured).

        :param achieved_goal: a numpy array of shape (batch_size, length achieved_goal) or (length achieved_goal,) containing the
            already achieved (x,y)-positions of an object
        :param desired_goal: a numpy array of shape (batch_size, length desired_goal) or (length desired_goal,) containing the
            (x,y) goal positions of an object
        :param info: a dictionary containing auxiliary information, defaults to None
        :return:

            - if batch_size > 1:
                a numpy array of shape (batch_size,). An entry is True if the state is terminal, False otherwise
            - if batch_size = 1:
                True if the state is terminal, False otherwise
        """
        assert info is not None

        early_termination = self.early_termination_steps is not None and info['steps_at_goal'] >= self.early_termination_steps

        return bool(info['mover_collision'] or info['wall_collision'] or early_termination)

    def compute_truncated(
        self, achieved_goal: np.ndarray, desired_goal: np.ndarray, info: dict[str, Any] | None = None
    ) -> np.ndarray | bool:
        """Check whether the truncation condition is satisfied. The truncation condition (a time limit in this environment) is
        automatically checked by the Gymnasium TimeLimit Wrapper, which is why this method always returns False.

        :param achieved_goal: a numpy array of shape (batch_size, length achieved_goal) or (length achieved_goal,) containing the
            already achieved (x,y)-positions of an object
        :param desired_goal: a numpy array of shape (batch_size, length desired_goal) or (length desired_goal,) containing the
            (x,y) goal positions of an object
        :param info: a dictionary containing auxiliary information, defaults to None
        :return:

            - if batch_size > 1:
                a numpy array of shape (batch_size,) in which all entries are False
            - if batch_size = 1:
                False
        """
        batch_size = achieved_goal.shape[0] if len(achieved_goal.shape) > 1 else 1
        return np.array([False] * batch_size) if batch_size > 1 else False

    def _geom_to_shapely(self, geom: np.ndarray) -> sg.Polygon:
        """Convert MuJoCo geometry data to a Shapely polygon.

        :param geom: a numpy array containing [type, size_x, size_y, pos_x, pos_y]. Shape: (5,).
            Geometry types: 6=box, 5=cylinder, 7=equilateral triangle mesh (logical half-width/height).
        :return: a Shapely Polygon representing the geometry
        """
        type, sx, sy, px, py = geom

        match np.int8(type):
            case mujoco.mjtGeom.mjGEOM_CYLINDER:  # type: ignore
                shape = sg.Polygon([(sx * np.cos(angle), sx * np.sin(angle)) for angle in np.linspace(0, 2 * np.pi, 32)])

            case mujoco.mjtGeom.mjGEOM_BOX:  # type: ignore
                shape = sg.box(-sx, -sy, sx, sy)

            case mujoco.mjtGeom.mjGEOM_MESH:  # type: ignore
                shape = sg.Polygon([(-sx, -sy), (sx, -sy), (0, sy)])

            case _:
                raise ValueError(f'Unsupported geometry type: {type}')

        return shapely.affinity.translate(shape, px, py)

    def _body_to_shapely(self, geoms: np.ndarray, pose: np.ndarray) -> sg.Polygon | sg.MultiPolygon:
        """Convert a MuJoCo body's geometry data to a Shapely polygon representation.

        :param geoms: the stored geometry data to convert, independently of the current episode's object type
        :param pose: object pose [x, y, sin(yaw), cos(yaw)]. Shape: (4,)
        :return: a Shapely Polygon representing the union of all geometries in the body
        """
        base_poly = sg.MultiPolygon([self._geom_to_shapely(geoms[i]) for i in range(geoms.shape[0]) if geoms[i].any()])
        if not base_poly.is_valid:
            base_poly = shapely.union_all(base_poly.geoms)
        return self._pose_poly(base_poly, pose)

    def _pose_poly(self, base_poly: sg.Polygon | sg.MultiPolygon, pose: np.ndarray) -> sg.Polygon | sg.MultiPolygon:
        """Apply a pose transformation to a base polygon.

        :param base_poly: polygon in the body's local frame (as returned by _body_to_shapely)
        :param pose: a numpy array containing [x, y, sin(yaw), cos(yaw)]. Shape: (4,)
        :return: the base polygon rotated and translated to the given world pose
        """
        x, y, sin_yaw, cos_yaw = pose.squeeze()
        yaw = np.arctan2(sin_yaw, cos_yaw)

        return shapely.affinity.translate(
            shapely.affinity.rotate(
                base_poly,
                yaw,
                origin=(0, 0),
                use_radians=True,
            ),
            x,
            y,
        )

    def _object_coverage(self, achieved_goal: np.ndarray, desired_goal: np.ndarray, object_geoms: np.ndarray) -> np.ndarray:
        """Calculate the coverage ratio between achieved and desired object poses.

        Used in pose learning mode to determine how well the object's current pose
        matches the desired pose by computing the intersection area ratio.

        :param achieved_goal: a numpy array containing the current object pose [x, y, sin(yaw), cos(yaw)]. Shape: (batch_size,4)
        :param desired_goal: a numpy array containing the target object pose [x, y, sin(yaw), cos(yaw)]. Shape: (batch_size,4)
        :param object_geoms: a numpy array containing geometry data for the object. Shape: (batch_size,max_num_geoms,5)
        :return: the coverage ratio between 0.0 and 1.0, where 1.0 means perfect overlap
        """
        # Fast path for single-step calls within the current episode.
        #
        # Both the object's base shape (geoms) and the desired-goal polygon are
        # episode-constant.  When this method is called with the episode's own goal
        # (batch_size == 1 and both desired_goal and geoms match the cached values) we can skip all
        # _geom_to_shapely construction and the full goal-polygon build entirely.
        #
        # HER compute_reward calls pass varied desired_goals (and potentially geoms
        # from past episodes), so they fall through to the general path below.
        if (
            self._episode_base_poly is not None
            and achieved_goal.shape[0] == 1
            and np.array_equal(desired_goal[0], self._episode_desired_goal)
            and np.array_equal(object_geoms[0], self._episode_object_geoms)
        ):
            object_poly = self._pose_poly(self._episode_base_poly, achieved_goal[0])
            return np.array(
                [
                    np.clip(
                        self._episode_goal_poly.intersection(object_poly).area / self._episode_goal_poly.area,
                        0,
                        1,
                    )
                ]
            )

        object_polys = [self._body_to_shapely(geoms, pose) for geoms, pose in zip(object_geoms, achieved_goal, strict=True)]
        goal_polys = [self._body_to_shapely(geoms, pose) for geoms, pose in zip(object_geoms, desired_goal, strict=True)]

        return np.array(
            [
                np.clip(goal_poly.intersection(object_poly).area / goal_poly.area, 0, 1)
                for object_poly, goal_poly in zip(object_polys, goal_polys, strict=True)
            ]
        )

    def _is_goal_reached(
        self,
        achieved_goal: np.ndarray,
        desired_goal: np.ndarray,
        object_geoms: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Check whether the object has reached its goal position or pose.

        The goal achievement condition depends on the learning mode:
        - Position mode (learn_pose=False): Uses Euclidean distance threshold
        - Pose mode (learn_pose=True): Uses coverage ratio threshold

        :param achieved_goal: a numpy array containing the current object state. For position mode,
            shape (batch_size,2) with [x, y]. For pose mode, shape (batch_size,4) with [x, y, sin(yaw), cos(yaw)]
        :param desired_goal: a numpy array containing the target object state. Same shape as achieved_goal
        :param object_geoms: a numpy array containing geometry data for the object, defaults to None.
            Required when learn_pose=True, ignored otherwise. Shape: (batch_size,max_num_geoms,5)
        :return: True if the goal is reached according to the current learning mode, False otherwise. Additionally, the coverage
            (if ``learn_pose=True``) or the distance to the goal (if ``learn_pose=False``) is returned.
        """
        if self.learn_pose:
            assert object_geoms is not None

            coverage = self._object_coverage(
                achieved_goal=achieved_goal,
                desired_goal=desired_goal,
                object_geoms=object_geoms,
            )
            return coverage >= self.min_coverage, coverage
        else:
            dist_goal = self._calc_eucl_dist_xy(
                achieved_goal=achieved_goal,
                desired_goal=desired_goal,
            )
            return dist_goal <= self.max_position_err, dist_goal

    def compute_reward(self, achieved_goal: np.ndarray, desired_goal: np.ndarray, info: dict[str, Any] | None = None) -> np.ndarray | float:
        """Compute the immediate reward.

        :param achieved_goal: a numpy array of shape (batch_size, length achieved_goal) or (length achieved_goal,) containing the
            already achieved (x,y)-positions of an object
        :param desired_goal: a numpy array of shape (batch_size, length desired_goal) or (length desired_goal,) containing the
            (x,y) goal positions of an object
        :param info: a dictionary containing auxiliary information, defaults to None
        :return: a single float value or a numpy array of shape (batch_size,) containing the immediate rewards
        """
        assert achieved_goal is not None and desired_goal is not None and info is not None

        batch_size, mover_collisions, wall_collisions, object_geoms = self._preprocess_info_dict(info=info)
        if batch_size == 1:
            achieved_goal = achieved_goal.reshape(batch_size, -1)
            desired_goal = desired_goal.reshape(batch_size, -1)

        has_collision = mover_collisions | wall_collisions
        goal_reached, dist_or_coverage = self._is_goal_reached(
            achieved_goal,
            desired_goal,
            object_geoms,
        )

        reward = self.per_step_penalty * np.ones(shape=goal_reached.shape)
        reward[has_collision] = self.collision_penalty
        if self.use_sparse_pose_reward or not self.learn_pose:
            reward[np.logical_and(goal_reached, np.logical_not(has_collision))] = self.object_at_goal_reward
        else:
            coverage_largerzero = np.logical_and(dist_or_coverage > 0, np.logical_not(has_collision))
            reward[coverage_largerzero] = dist_or_coverage[coverage_largerzero]
            if self.precision_bonus:
                ramp = np.clip((dist_or_coverage - self.precision_ramp_start) / (self.min_coverage - self.precision_ramp_start), 0, 1)
                reward += self.precision_bonus * (ramp + goal_reached) * np.logical_not(has_collision)

        return reward

    def _get_obs(self) -> dict[str, np.ndarray] | np.ndarray:
        """Return an observation based on the current state of the environment.

        With ``object_centric_obs=False``, the observation vector groups all mover poses first, then all velocities,
        then all commanded accelerations if ``learn_jerk=True``. Each block follows mover order. Pose and velocity
        measurements include the configured noise. ``get_mover_set_acc()`` reads commanded accelerations from
        ``data.act`` without adding noise.

        :return: a dictionary containing the following keys and values:

            - 'observation':

                - With ``object_centric_obs=True``, see ``_object_centric_observation()``.
                - Otherwise, without C rotation, each mover contributes (x, y) to each block.
                  The shape is ``(num_movers * 4,)`` or ``(num_movers * 6,)`` with jerk control.
                - With C rotation, each mover contributes (x, y, sin(yaw), cos(yaw)) to the pose block and (x, y, c)
                  to each subsequent block. The shape is ``(num_movers * 7,)`` or ``(num_movers * 10,)`` with jerk control.
            - 'achieved_goal':

                - if ``learn_pose=True``:
                    a numpy array of shape (4,) containing the current (x,y)-position of the object and the sine and cosine of the
                    object's yaw
                - else:
                    a numpy array of shape (2,) containing the current (x,y)-position of the object
            - 'desired_goal':

                - if ``learn_pose=True``:
                    a numpy array of shape (4,) containing the desired (x,y)-position of the object and the sine and cosine of the
                    desired object's yaw
                - else:
                    a numpy array of shape (2,) containing the desired (x,y)-position of the object
        """
        # observation
        mover_qpos = self.get_mover_qpos(mover_names=self.mover_names, add_noise=True)
        mover_qvel = self.get_mover_qvel(mover_names=self.mover_names, add_noise=True)

        if self.learn_mover_c_rotation:
            mover_yaw = self._get_yaw_from_qpos(qpos=mover_qpos)
            mover_pos = np.zeros((mover_qpos.shape[0], 4))
            mover_pos[:, :2] = mover_qpos[:, :2]
            mover_pos[:, 2] = np.sin(mover_yaw)
            mover_pos[:, 3] = np.cos(mover_yaw)

            mover_velos = np.zeros((mover_qpos.shape[0], 3))
            mover_velos[:, :2] = mover_qvel[:, :2]  # x,y
            mover_velos[:, 2] = mover_qvel[:, -1]  # c
        else:
            mover_pos = mover_qpos[:, :2]
            mover_velos = mover_qvel[:, :2]

        if self.learn_jerk:
            mover_accs = self.get_mover_set_acc()
            observation = np.concatenate((mover_pos.flatten(), mover_velos.flatten(), mover_accs.flatten()), axis=0)
        else:
            observation = np.concatenate((mover_pos.flatten(), mover_velos.flatten()), axis=0)

        # achieved goal
        object_qpos = self.data.qpos[self.object_joint_qpos_adr : self.object_joint_qpos_adr + self.object_joint_qpos_ndim]
        achieved_goal = object_qpos[:2] + self.rng_noise.normal(loc=0.0, scale=self.object_noise_xy_pos, size=2)
        object_yaw = np.squeeze(self._get_yaw_from_qpos(qpos=object_qpos))

        # desired goal
        desired_goal = self.object_xy_goal_pos.copy()

        if self.learn_pose:
            achieved_goal = np.append(
                achieved_goal,
                [
                    np.sin(object_yaw + self.rng_noise.normal(loc=0.0, scale=self.object_noise_yaw)),
                    np.cos(object_yaw + self.rng_noise.normal(loc=0.0, scale=self.object_noise_yaw)),
                ],
            )

            desired_goal = np.append(desired_goal, [np.sin(self.object_goal_yaw), np.cos(self.object_goal_yaw)])

        if self.object_centric_obs:
            observation = self._object_centric_observation(mover_pos, mover_velos, achieved_goal, desired_goal)

        return OrderedDict(
            [
                ('observation', observation.flatten()),
                ('achieved_goal', achieved_goal),
                ('desired_goal', desired_goal),
            ]
        )

    def _object_centric_observation(
        self, mover_pos: np.ndarray, mover_vel: np.ndarray, achieved_goal: np.ndarray, desired_goal: np.ndarray
    ) -> np.ndarray:
        """The observation if ``object_centric_obs=True`` (see the class docstring).

        :param mover_pos: the movers' (x,y)-positions. Shape: (num_movers,2)
        :param mover_vel: the movers' (x,y)-velocities. Shape: (num_movers,2)
        :param achieved_goal: the object's pose [x, y, sin(yaw), cos(yaw)]. Shape: (4,)
        :param desired_goal: the goal pose [x, y, sin(yaw), cos(yaw)]. Shape: (4,)
        :return: the observation. Shape: (20 + 16 * num_movers,)
        """
        object_xy, object_yaw = achieved_goal[:2], np.arctan2(achieved_goal[2], achieved_goal[3])
        s, c = np.sin(object_yaw), np.cos(object_yaw)

        def to_object(v: np.ndarray) -> np.ndarray:
            return np.array([c * v[0] + s * v[1], -s * v[0] + c * v[1]])

        object_vel = self.data.qvel[self.object_joint_qvel_adr : self.object_joint_qvel_adr + 6]  # linear (world), angular
        outline = shapely.affinity.translate(
            shapely.affinity.rotate(self._episode_outline, object_yaw, origin=(0, 0), use_radians=True), *object_xy
        )
        c_size = np.reshape(self.c_size, (-1, 1 if self.c_shape == 'circle' else 2))
        half_sizes = np.broadcast_to(c_size, (self.num_movers, 2)) + self.c_size_offset_wall

        parts = [
            [s, c, object_vel[5]],
            to_object(object_vel[:2]) / 0.3,
            self._goal_features(achieved_goal[None], desired_goal[None])[0],
            self._rays(object_xy, 0.0),
        ]
        for xy, half_size, vel in zip(mover_pos, half_sizes, mover_vel, strict=True):
            shape = sg.Point(xy).buffer(half_size[0]) if self.c_shape == 'circle' else sg.box(*(xy - half_size), *(xy + half_size))
            nearest = nearest_points(outline.boundary, sg.Point(xy))[0]
            in_object = to_object(xy - object_xy)
            parts += [
                vel / 0.5,
                in_object / 0.15,
                [np.linalg.norm(in_object) / 0.15 - 1],
                [np.tanh(outline.distance(shape) / self._GAP_SCALE)],  # 0 while they overlap
                to_object(np.array([nearest.x, nearest.y]) - object_xy) / 0.05,
                self._rays(xy, half_size),
            ]
        return np.concatenate(parts)

    def _goal_features(self, achieved_goal: np.ndarray, desired_goal: np.ndarray) -> np.ndarray:
        """The goal features of the observation if ``object_centric_obs=True`` (entries 5-11): the goal position (object frame),
        (sin, cos) of the yaw error, the distance to the goal, the absolute yaw error and the coverage, scaled.

        :param achieved_goal: the object's poses [x, y, sin(yaw), cos(yaw)]. Shape: (batch_size,4)
        :param desired_goal: the goal poses [x, y, sin(yaw), cos(yaw)]. Shape: (batch_size,4)
        :return: the goal features. Shape: (batch_size,7)
        """
        yaw = np.arctan2(achieved_goal[:, 2], achieved_goal[:, 3])
        s, c = np.sin(yaw), np.cos(yaw)
        offset = desired_goal[:, :2] - achieved_goal[:, :2]
        goal_in_object = np.stack([c * offset[:, 0] + s * offset[:, 1], -s * offset[:, 0] + c * offset[:, 1]], -1)
        goal_s, goal_c = (desired_goal[:, 2:4] / np.linalg.norm(desired_goal[:, 2:4], axis=1, keepdims=True)).T
        yaw_error = np.stack([goal_s * c - goal_c * s, goal_c * c + goal_s * s], -1)  # sin, cos of (goal yaw - object yaw)
        geoms = np.broadcast_to(self._episode_object_geoms, (len(achieved_goal), *self._episode_object_geoms.shape))
        coverage = self._object_coverage(achieved_goal, desired_goal, geoms)
        return np.concatenate(
            [
                goal_in_object / 0.15,
                yaw_error,
                np.linalg.norm(goal_in_object, axis=1, keepdims=True) / 0.15 - 1,
                np.abs(np.arctan2(yaw_error[:, :1], yaw_error[:, 1:])) / 1.5 - 1,
                coverage[:, None] / 0.5 - 1,
            ],
            axis=1,
        )

    def relabel_observation(self, observation: np.ndarray, achieved_goal: np.ndarray, desired_goal: np.ndarray) -> np.ndarray:
        """Recompute the goal features of observations for other goals, e.g. when hindsight experience replay relabels transitions
        (only if ``object_centric_obs=True``; otherwise, the observation does not depend on the goal and is returned unchanged).
        The result equals the observation the environment returns with that goal. The object is assumed to have the shape of the
        current episode, i.e. the same shape in every episode (as with a fixed object type and fixed ``object_ranges``).

        :param observation: the observations. Shape: (batch_size,observation size) or (observation size,)
        :param achieved_goal: the object's poses [x, y, sin(yaw), cos(yaw)] stored with the observations. Shape: (batch_size,4) or (4,)
        :param desired_goal: the new goal poses [x, y, sin(yaw), cos(yaw)]. Shape: (batch_size,4) or (4,)
        :return: a copy of the observations with the goal features (entries 5-11) recomputed
        """
        observation = np.array(observation)
        if not self.object_centric_obs:
            return observation
        batch = np.atleast_2d(observation)
        batch[:, 5:12] = self._goal_features(np.atleast_2d(achieved_goal), np.atleast_2d(desired_goal))
        return batch.reshape(observation.shape)

    def get_boundary_rays(self, xy: np.ndarray, half_size: np.ndarray | float) -> np.ndarray:
        """Return the free distances in meters an axis-aligned box centered at ``xy`` can travel in each of the eight ray directions while
        remaining on the tiles. Use ``half_size=0`` for a point.

        :param xy: the box's center. Shape: (2,)
        :param half_size: the box's (x,y) half-sizes, shape (2,), or a float
        :return: the free distances in meters, not scaled. Shape: (8,)
        """
        pitch = 2 * self.tile_size[:2]
        origin = np.array([self.x_pos_tiles[0, 0], self.y_pos_tiles[0, 0]]) - self.tile_size[:2]
        missing = np.argwhere(np.pad(self.layout_tiles, 1) == 0) - 1  # including a ring around the layout
        lo, hi = origin + missing * pitch - half_size, origin + (missing + 1) * pitch + half_size
        u = np.where(np.abs(self._RAY_DIRECTIONS) < 1e-12, 1e-12, self._RAY_DIRECTIONS)[:, None, :]
        t1, t2 = (lo - xy) / u, (hi - xy) / u  # (8, num missing, 2)
        enter, leave = np.minimum(t1, t2).max(-1), np.maximum(t1, t2).min(-1)
        dist = np.where((leave > enter) & (leave > 0), np.maximum(enter, 0.0), np.inf).min(-1)

        return dist

    def _rays(self, xy: np.ndarray, half_size: np.ndarray | float) -> np.ndarray:
        """Return the clipped and scaled boundary distances for object-centric observations.

        :param xy: the box's center. Shape: (2,)
        :param half_size: the box's (x,y) half-sizes, shape (2,), or a float
        :return: the free distances, scaled. Shape: (8,)
        """
        dist = self.get_boundary_rays(xy=xy, half_size=half_size).clip(max=self._RAY_MAX)
        return (np.tanh(dist / self._RAY_SCALE) - 0.5) / 0.5

    def _get_yaw_from_qpos(self, qpos: np.ndarray) -> np.ndarray:
        """Caluclate the yaw from a given qpos.

        :param qpos: a numpy array of shape (num_qpos,7) containing the qpos (x_p,y_p,z_p,w_o,x_o,y_o,z_o).
        :return: the yaw angles calculated from the qpos. Shape: (num_qpos,)
        """
        if len(qpos.shape) == 1:
            qpos = qpos[None, :]
        assert qpos.shape[1] == 7
        w, x, y, z = qpos[:, 3], qpos[:, 4], qpos[:, 5], qpos[:, 6]
        mover_yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        return mover_yaw

    def _get_accumulated_mover_yaw(self):
        """Calculate the accumulated mover yaw. This is mainly used to handle -pi <-> pi switches.

        :return: the accumulated mover yaw. Shape: (num_movers,1)
        """
        qpos = self.get_mover_qpos(mover_names=self.mover_names, add_noise=True)
        current_raw_yaw = self._get_yaw_from_qpos(qpos=qpos)

        if self._last_raw_yaw is None:
            self._accumulated_yaw = current_raw_yaw
        else:
            diff = current_raw_yaw - self._last_raw_yaw
            diff = (diff + np.pi) % (2 * np.pi) - np.pi
            self._accumulated_yaw += diff

        self._last_raw_yaw = current_raw_yaw
        return self._accumulated_yaw[:, None]

    def _geoms(self, name: str) -> np.ndarray:
        """Extract geometry information from a MuJoCo body.

        Iterates through all geometries in the model and collects those belonging to the
        specified body. For each geometry, extracts type, size, and position information.

        :param name: the name of the MuJoCo body to extract geometries from
        :return: a numpy array of shape (max_num_geoms, 5) containing geometry data.
            Each row contains [type, size_x, size_y, pos_x, pos_y]. Unused rows are zero-filled.
            Geometry types: 6=box, 5=cylinder, 7=triangle mesh. Triangle sizes/positions use the
            logical body frame, before MuJoCo centers and rotates the mesh during compilation.
        """
        body = self.model.body(name)

        max_num_geoms = max(3, int(body.geomnum[0]))
        geoms = np.zeros((max_num_geoms, 5))

        geom_idx = 0
        for geom_id in range(self.model.ngeom):
            if self.model.geom_bodyid[geom_id] == body.id:
                geom = self.model.geom(geom_id)
                if isinstance(geom.type, np.ndarray):
                    assert geom.type.shape == (1,)
                    geoms[geom_idx, 0] = geom.type[0]
                else:
                    geoms[geom_idx, 0] = geom.type
                geoms[geom_idx, 1:3] = geom.size[:2]
                geoms[geom_idx, 3:5] = geom.pos[:2]
                if self.object_type == 'triangle' and int(geoms[geom_idx, 0]) == mujoco.mjtGeom.mjGEOM_MESH:
                    geoms[geom_idx, 1:] = [self.object_width, self.object_height, 0, 0]
                geom_idx += 1

        return geoms

    def _get_info(
        self,
        mover_collision: bool,
        wall_collision: bool,
        other_collision: bool,
        achieved_goal: np.ndarray,
        desired_goal: np.ndarray,
        collision_info: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Return a dictionary that contains auxiliary information.

        :param mover_collision: whether there is a collision between two movers
        :param wall_collision: whether there is a collision between a mover and a wall
        :param other_collision: whether there are other collisions besides wall or mover collisions, e.g. collisions with an obstacle
            (not used in this environment)
        :param achieved_goal: a numpy array of shape (length achieved_goal,) containing the already achieved (x,y)-position (and
            information about c-orientation, if ``learn_pose=True``) of the object
        :param desired_goal: a numpy array of shape (length achieved_goal,) containing the desired (x,y)-position  (and
            the desired c-orientation, if ``learn_pose=True``) of the object
        :param collision_info: a dictionary that is intended to contain additional information about collisions, e.g.
            collisions with obstacles. Defaults to None (not used in this environment)
        :return: episode metrics and physical footprint-to-boundary distances in meters (zero at contact or crossing)
        """
        assert achieved_goal is not None and desired_goal is not None

        object_qpos = self.data.qpos[self.object_joint_qpos_adr : self.object_joint_qpos_adr + 7]
        info_dict: dict[str, bool | np.ndarray | int | float] = {
            'mover_collision': mover_collision,
            'wall_collision': wall_collision,
            'mover_boundary_distances': self._mover_boundary_distances(self.get_mover_qpos(self.mover_names)),
            'object_boundary_distance': self._object_boundary_distance(object_qpos[:2], self._yaw(object_qpos)),
            'object_goal_boundary_distance': self._object_goal_boundary_distance,
        }

        object_geoms = None
        if self.learn_pose:
            info_dict['object_geoms'] = self._geoms(name='object')
            object_geoms = info_dict['object_geoms'][np.newaxis]

        goal_reached, dist_goal_or_coverage = self._is_goal_reached(achieved_goal[np.newaxis], desired_goal[np.newaxis], object_geoms)
        if isinstance(goal_reached, np.ndarray):
            assert goal_reached.shape == (1,)
            goal_reached = goal_reached[0]
        self.steps_at_goal = self.steps_at_goal + 1 if goal_reached else 0
        is_success = bool(goal_reached) and not bool(mover_collision) and not bool(wall_collision)
        info_dict.update(
            {
                'is_success': is_success,
                'steps_at_goal': self.steps_at_goal,
                'num_overshoot_corrections': self.get_current_num_overshoot_corrections(),
                'num_distance_corrections': self.get_current_num_distance_corrections(),
                'time_to_success_s': self.time_to_success_s,
                'goal_metric': dist_goal_or_coverage,
            }
        )

        return info_dict

    def close(self) -> None:
        """Close the environment."""
        super().close()

    def get_mover_set_acc(self) -> np.ndarray:
        """Return commanded accelerations in mover order.

        :return: An array of shape (num_movers, 2) with X and Y in m/s².
            Enabling C rotation adds a third column in rad/s².
        """
        if not self.learn_jerk:
            raise ValueError('Requires learn_jerk=True')

        return self.data.act[self.mover_actuator_actadr]

    def ensure_max_dyn_val(self, current_values: np.ndarray, max_value: float, next_derivs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Ensure the minimum and maximum dynamic values per cycle.

        :param current_values: the current velocity or acceleration specified as a numpy array of shape (dim,) or
            (num_checks,dim), where dim is the dimension of the dynamic values
        :param max_value: the maximum velocity or acceleration (float)
        :param next_derivs: the next derivative (acceleration or jerk) used for one integrator step specified as a numpy array of
            shape (dim,) or (num_checks,dim)
        :return: the next velocity or acceleration and the next derivative (acceleration or jerk) corresponding to the next action
            that must be applied to ensure the minimum and maximum dynamics (each of shape (num_checks,dim))
        """
        if len(current_values.shape) == 1:
            current_values = current_values.reshape((1, -1))
        if len(next_derivs.shape) == 1:
            next_derivs = next_derivs.reshape((1, -1))
        assert current_values.shape == next_derivs.shape

        next_values_tmp = self.cycle_time * next_derivs + current_values

        norm_next_values_tmp = np.linalg.norm(next_values_tmp, ord=2, axis=1)
        mask_norm = norm_next_values_tmp >= max_value
        if not mask_norm.any():  # fast path: no limit reached
            return next_values_tmp.astype(np.float64), next_derivs.astype(np.float64)

        next_values = np.zeros((current_values.shape[0], next_derivs.shape[1]))
        next_derivs_new = np.zeros((current_values.shape[0], next_derivs.shape[1]))

        next_values[np.bitwise_not(mask_norm), :] = next_values_tmp[np.bitwise_not(mask_norm), :]
        next_derivs_new[np.bitwise_not(mask_norm), :] = next_derivs[np.bitwise_not(mask_norm), :]

        next_values[mask_norm] = max_value * np.divide(
            next_values_tmp[mask_norm],
            np.broadcast_to(norm_next_values_tmp[mask_norm, np.newaxis], (np.sum(mask_norm), next_derivs.shape[1])),
        )
        next_derivs_new[mask_norm] = (next_values[mask_norm] - current_values[mask_norm]) / self.cycle_time

        return next_values, next_derivs_new

    def _calc_eucl_dist_xy(self, achieved_goal: np.ndarray, desired_goal: np.ndarray) -> np.ndarray:
        """Calculate the Euclidean distance.

        :param achieved_goal: a numpy array of shape (batch_size, length achieved_goal) or (length achieved_goal,) containing the
            already achieved (x,y)-positions of an object
        :param desired_goal: a numpy array of shape (batch_size, length desired_goal) or (length desired_goal,) containing the
            (x,y) goal positions of an object
        :return: a numpy array of shape (batch_size,), which contains the distances between the achieved and the desired goals
        """
        batch_size = achieved_goal.shape[0] if len(achieved_goal.shape) > 1 else 1
        if batch_size == 1:
            achieved_goal = achieved_goal.reshape(batch_size, -1)
            desired_goal = desired_goal.reshape(batch_size, -1)

        return np.linalg.norm(achieved_goal - desired_goal, ord=2, axis=1)

    def _preprocess_info_dict(self, info: np.ndarray | dict[str, Any] | None) -> tuple[int, np.ndarray, np.ndarray, np.ndarray | None]:
        """Extract information about mover collisions, wall collisions and the batch size from the info dictionary.

        :param info: the info dictionary or an array of info dictionary to be preprocessed. All dictionaries must contain the keys
            'mover_collision' and 'wall_collision'.
        :return: the batch_size (int), a numpy array of shape (batch_size,) containing the mover collision values (bool),
            a numpy array of shape (batch_size,) containing the wall collision values (bool), information about object geoms (if pose
            task, else None)
        """
        if isinstance(info, np.ndarray):
            batch_size = info.shape[0]
            mover_collisions = np.zeros(batch_size).astype(bool)
            wall_collisions = np.zeros(batch_size).astype(bool)
            if self.learn_pose:
                max_num_geoms = max(item['object_geoms'].shape[0] for item in info)
                object_geoms = np.zeros((batch_size, max_num_geoms, 5), np.float32)

            for i in range(0, batch_size):
                mover_collisions[i] = info[i]['mover_collision']
                wall_collisions[i] = info[i]['wall_collision']
                if self.learn_pose:
                    geoms = info[i]['object_geoms']
                    object_geoms[i, : geoms.shape[0]] = geoms
        else:
            assert isinstance(info, dict)
            batch_size = 1
            mover_collisions = np.array([info['mover_collision']])
            wall_collisions = np.array([info['wall_collision']])
            if self.learn_pose:
                object_geoms = np.array([info['object_geoms']])

        return batch_size, mover_collisions, wall_collisions, object_geoms if self.learn_pose else None

    def get_current_num_overshoot_corrections(self) -> int:
        """Return the current number of overshoot corrections measured within the current episode.

        :return: the current number of overshoot corrections measured within the current episode
        """
        return self.cm_measurement.get_current_num_overshoot_corrections()

    def get_current_num_distance_corrections(self) -> int:
        """Return the current number of distance corrections measured within the current episode.

        :return: the current number of distance corrections measured within the current episode
        """
        return self.cm_measurement.get_current_num_distance_corrections()
