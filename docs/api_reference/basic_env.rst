.. _basic_magbot_env:

Basic Magnetic Robotics Environment
===================================

Checks without a MuJoCo model
-----------------------------

Use ``build_model=False`` to check external mover poses without constructing a MuJoCo model or viewer.

.. code-block:: python

    import numpy as np
    from magbotsim import BasicMagBotEnv

    checker = BasicMagBotEnv(
        layout_tiles=np.ones((2, 2)),
        num_movers=2,
        collision_params={'shape': 'circle', 'size': 0.11},
        build_model=False,
    )
    # One configuration: rows are movers, columns are (x, y, z, w, qx, qy, qz).
    qpos = np.array([[0.12, 0.12, 0.0, 1.0, 0.0, 0.0, 0.0],
                     [0.36, 0.36, 0.0, 1.0, 0.0, 0.0, 0.0]])
    walls = checker.check_wall_collision(checker.mover_names, checker.c_size, mover_qpos=qpos)
    movers = checker.check_mover_collision(checker.mover_names, checker.c_size, mover_qpos=qpos)
    rotations = checker.check_mover_rotation(checker.mover_names, mover_qpos=qpos)
    checker.close()

The existing 2D geometry checks are used: wall and rotation checks return one
result per mover, while the mover collision check reports whether any pair
collides. A wall result of ``1`` means collision; ``True`` means a rotation limit
violation. These checks do not evaluate contacts with MagBot links or other bodies.

Explicit poses are required and must contain finite values and unit quaternions
(norm tolerance ``1e-6``). Names label the rows; individual collision sizes must
follow the same order, including for subsets. Each call accepts at most
``num_movers`` poses. External poses are not modified
or given measurement noise. Physical mover parameters, including mesh files and
scaling, are ignored in this mode. Only the configured collision shapes and sizes
are used; mesh dimensions are not determined, and collision sizes are not compared
against physical mover dimensions. Mesh files need not be available.

State getters and MuJoCo cache updates raise ``RuntimeError``. Rendering is
disabled: ``render()`` returns ``None``, ``window_viewer_is_running()`` returns
``False``, and ``close()`` does nothing.

.. autoclass:: magbotsim.basic_magbot_env.BasicMagBotEnv
  :members:
  :inherited-members:
  :no-index:
  :show-inheritance:
