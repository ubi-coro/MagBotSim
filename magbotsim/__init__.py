__version__ = '1.6.0a7'

from gymnasium.envs.registration import register

from magbotsim.basic_magbot_env import BasicMagBotEnv
from magbotsim.magbots.mover_coupling import CouplableMagBots
from magbotsim.magbots.sixD_platform import SixDPlatformMagBotsAPM4330
from magbotsim.magbots.gripper import GripperMagBotsAPM4330, GripperMagBotsAPM4330Params
from magbotsim.reconfigurability.docking_station import DockingStationAPM4330
from magbotsim.reconfigurability.gripper_magbot_docking_station import GripperMagBotAPM4330DockingStation
from magbotsim.reconfigurability.sixD_platform_magbot_docking_station import SixDPlatformMagBotAPM4330DockingStation
from magbotsim.reconfigurability.docking_collision_proxies import DockingCollisionProxiesAPM4330
from magbotsim.reconfigurability.docking_handover import DockingHandover
from magbotsim.rl_envs.basic_multi_agent_env import BasicMagBotMultiAgentEnv
from magbotsim.rl_envs.basic_single_agent_env import BasicMagBotSingleAgentEnv
from magbotsim.utils.benchmark_utils import BENCHMARK_PLANNING_LAYOUTS, BENCHMARK_PLANNING_NUM_MOVERS
from magbotsim.utils.impedance_control import MoverImpedanceController
from magbotsim.utils.rendering import Matplotlib2DViewer, MujocoViewerCollection

__all__ = [
    'BasicMagBotEnv',
    'BasicMagBotMultiAgentEnv',
    'BasicMagBotSingleAgentEnv',
    'CouplableMagBots',
    'DockingCollisionProxiesAPM4330',
    'DockingHandover',
    'DockingStationAPM4330',
    'GripperMagBotAPM4330DockingStation',
    'GripperMagBotsAPM4330',
    'GripperMagBotsAPM4330Params',
    'Matplotlib2DViewer',
    'MoverImpedanceController',
    'MujocoViewerCollection',
    'SixDPlatformMagBotAPM4330DockingStation',
    'SixDPlatformMagBotsAPM4330',
]


def register_gymnasium_envs():
    #######################
    # Trajectory Planning #
    #######################
    register(
        id='LongHorizonGlobalTrajectoryPlanningEnv-v0',
        entry_point='magbotsim.rl_envs.trajectory_planning.long_horizon_global_trajectory_planning_env:LongHorizonGlobalTrajectoryPlanningEnv',
    )

    # Trajectory Planning Benchmarks
    for i in range(len(BENCHMARK_PLANNING_LAYOUTS)):
        register(
            id=f'LongHorizonGlobalTrajectoryPlanningEnvB{i}-v0',
            entry_point=f'magbotsim.rl_envs.trajectory_planning.long_horizon_global_trajectory_planning_env:LongHorizonGlobalTrajectoryPlanningEnvB{i}',
        )

    # Relative Trajectory Planning
    env_name = 'LongHorizonGlobalTrajectoryPlanningEnvRelative'
    entry_point = f'magbotsim.rl_envs.trajectory_planning.long_horizon_global_trajectory_planning_relative_env:{env_name}'
    register(id=f'{env_name}-v0', entry_point=entry_point, max_episode_steps=250)

    for i, (layout, num_movers) in enumerate(zip(BENCHMARK_PLANNING_LAYOUTS, BENCHMARK_PLANNING_NUM_MOVERS, strict=True)):
        register(
            id=f'{env_name}B{i}-v0',
            entry_point=entry_point,
            kwargs={'layout_tiles': layout, 'num_movers': num_movers},
            max_episode_steps=250,
        )

    #######################
    # Object Manipulation #
    #######################
    register(
        id='StateBasedStaticObstaclePushingEnv-v0',
        entry_point='magbotsim.rl_envs.object_manipulation.pushing.state_based_static_obstacle_env:StateBasedStaticObstaclePushingEnv',
        max_episode_steps=25,
    )

    register(
        id='StateBasedGlobalPushingEnv-v0',
        entry_point='magbotsim.rl_envs.object_manipulation.pushing.state_based_global_pushing_env:StateBasedGlobalPushingEnv',
        max_episode_steps=25,
    )

    register(
        id='StateBasedPushBoxEnv-v0',
        entry_point='magbotsim.rl_envs.object_manipulation.pushing.state_based_push_box_env:StateBasedPushBoxEnv',
        max_episode_steps=25,
    )

    # Push Box Benchmarks
    for i in range(len(BENCHMARK_PLANNING_LAYOUTS)):
        register(
            id=f'StateBasedPushBoxEnvB{i}-v0',
            entry_point=f'magbotsim.rl_envs.object_manipulation.pushing.state_based_push_box_env:StateBasedPushBoxEnvB{i}',
        )

    # Letter-Pushing Envs
    for letter in ['t', 'x', 'l']:
        env_name = f'StateBasedPush{letter.upper()}Env'
        path = f'magbotsim.rl_envs.object_manipulation.pushing.state_based_push_{letter}_env'

        # Base Environment
        register(
            id=f'{env_name}-v0',
            entry_point=f'{path}:{env_name}',
            max_episode_steps=50,
        )

        # Benchmark Environments
        for i in range(len(BENCHMARK_PLANNING_LAYOUTS)):
            register(
                id=f'{env_name}B{i}-v0',
                entry_point=f'{path}:{env_name}B{i}',
            )


register_gymnasium_envs()
