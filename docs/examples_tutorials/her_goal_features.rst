.. _her_goal_features:

Hindsight Experience Replay with Object-Centric Observations
=============================================================

With ``object_centric_obs=True``, the observation of the pushing environments (:ref:`state_based_global_pushing_env`) contains
features that depend on the goal: entries 5-11 describe the goal relative to the object (the goal position in the object's frame,
the yaw error, the distance to the goal, the absolute yaw error and the coverage). This also applies to
``StateBasedPushTEnvXPlanar-v0``, which uses these observations.

Hindsight experience replay (HER) relabels stored transitions with other goals. Stable-Baselines3's ``HerReplayBuffer`` replaces
only ``desired_goal`` and recomputes the reward; it does not change ``observation``. The goal features of a relabelled transition
would then still describe the goal the episode was collected with. To recompute them, the environment provides
``relabel_observation``:

.. code-block:: python

    observation = env.unwrapped.relabel_observation(observation, achieved_goal, desired_goal)

It takes a batch of observations (shape ``(batch_size, observation size)``, or a single observation), the object poses stored
with them (``achieved_goal``) and the new goals (``desired_goal``), and returns a copy in which entries 5-11 are recomputed. The
result equals the observation that the environment returns with that goal. The object is assumed to have the same shape in every
episode, which holds for the letter-pushing environments with fixed ``object_ranges``.

Using it with Stable-Baselines3
-------------------------------

``HerReplayBuffer`` sets the new ``desired_goal`` of a relabelled transition and then passes the observation and the next
observation through ``_normalize_obs``. A subclass that recomputes the goal features there is enough:

.. code-block:: python

    import gymnasium as gym
    from stable_baselines3 import SAC, HerReplayBuffer

    import magbotsim

    gym.register_envs(magbotsim)


    class GoalFeatureHerReplayBuffer(HerReplayBuffer):
        """HerReplayBuffer that recomputes the goal features of the observations for their (possibly relabelled) goals."""

        def _normalize_obs(self, obs, env=None):
            obs = dict(obs)
            obs['observation'] = self.env.env_method(
                'relabel_observation', obs['observation'], obs['achieved_goal'], obs['desired_goal'], indices=[0]
            )[0]
            return super()._normalize_obs(obs, env)


    env = gym.make('StateBasedPushTEnvXPlanar-v0', render_mode=None)
    # copy_info_dict=True: the collision information is taken from the info dict when a relabelled reward is computed
    model = SAC(
        policy='MultiInputPolicy',
        env=env,
        replay_buffer_class=GoalFeatureHerReplayBuffer,
        replay_buffer_kwargs={'copy_info_dict': True},
        verbose=1,
    )
    model.learn(total_timesteps=int(1e6))

``env_method`` is the same mechanism ``HerReplayBuffer`` uses to call ``compute_reward``, so the subclass also works with
vectorized environments such as ``SubprocVecEnv``.
