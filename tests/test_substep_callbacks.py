import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R

from magbotsim import BasicMagBotEnv
from magbotsim.rl_envs.object_manipulation.pushing.state_based_global_pushing_env import StateBasedGlobalPushingEnv


def _old_ctrl(c, model, data, pos_d, quat_d):
    """MoverImpedanceController.update before the quaternion error: orientation error via scipy's Rotation."""
    quat_d = quat_d.astype(np.float64)
    mujoco.mju_normalize4(quat_d)
    xmat_d = np.zeros(9)
    mujoco.mju_quat2Mat(xmat_d, quat_d)
    dq = data.qvel[c.mover_dofadr : c.mover_dofadr + c.mover_dofnum].reshape((-1, 1))
    jacp, jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    mujoco.mj_jacBody(model, data, jacp, jacr, c.mover_body_id)
    jac = np.vstack((jacp, jacr))[:, c.mover_dofadr : c.mover_dofadr + c.mover_dofnum]
    xpos = data.xpos[c.mover_body_id].copy()
    xpos[2] -= c.mover_half_height
    xmat = data.xmat[c.mover_body_id].reshape(3, 3)
    error = np.zeros((6, 1))
    error[:3, 0] = pos_d - xpos
    error[-3:, :] = xmat @ R.from_matrix(xmat.T @ xmat_d.reshape(3, 3)).as_rotvec().reshape((3, 1))
    ctrl = c.joint_mask * (jac.T @ (c.stiffness @ (c.pose_err_scale * error) - c.damping @ (jac @ dq))).flatten()
    return ctrl[c.joint_mask]


@pytest.mark.parametrize('tilt', [1e-3, 0.3, 2.5])  # small (normal operation) to large orientation errors [rad]
def test_impedance_controller_matches_rotation_matrix_error(tilt):
    env = StateBasedGlobalPushingEnv(num_movers=2)
    env.reset(seed=0)
    rng = np.random.default_rng(1)
    for c in env.impedance_controllers:
        for _ in range(20):
            qpos = env.data.qpos  # perturb the mover's orientation and velocity
            adr = env.model.jnt_qposadr[env.model.joint(c.mover_joint_name).id]
            quat = np.r_[1.0, rng.normal(scale=tilt, size=3)]
            qpos[adr + 3 : adr + 7] = quat / np.linalg.norm(quat)
            env.data.qvel[c.mover_dofadr : c.mover_dofadr + c.mover_dofnum] = rng.normal(scale=0.1, size=6)
            mujoco.mj_forward(env.model, env.data)
            pos_d, quat_d = rng.normal(scale=0.01, size=3) + env.data.xpos[c.mover_body_id], rng.normal(size=4)
            expected = _old_ctrl(c, env.model, env.data, pos_d, quat_d)
            c.update(env.model, env.data, pos_d, quat_d)
            np.testing.assert_allclose(env.data.ctrl[c.actuator_ids[c.joint_mask]], expected, rtol=1e-9, atol=1e-12)
    env.close()


def test_impedance_controller_leaves_mujoco_data_unchanged():
    env = StateBasedGlobalPushingEnv(num_movers=2)
    env.reset(seed=0)
    xpos = env.data.xpos.copy()
    for c in env.impedance_controllers:
        c.update(env.model, env.data, env.data.xpos[c.mover_body_id].copy(), np.array([1.0, 0, 0, 0]))
    np.testing.assert_array_equal(env.data.xpos, xpos)
    env.close()


@pytest.mark.parametrize('shape, size', [('circle', 0.11), ('box', np.array([0.08, 0.08]))])
def test_mover_collision_all_pairs_equals_spatial_hash(shape, size):
    env = BasicMagBotEnv(layout_tiles=np.ones((4, 4)), num_movers=6, collision_params={'shape': shape, 'size': size})
    hashed = BasicMagBotEnv(layout_tiles=np.ones((4, 4)), num_movers=6, collision_params={'shape': shape, 'size': size})
    hashed._ALL_PAIRS_MAX_MOVERS = 0
    rng = np.random.default_rng(0)
    results = []
    for _ in range(500):
        qpos = np.zeros((6, 7))
        qpos[:, :2] = rng.uniform(0.0, 0.96, size=(6, 2))
        yaw = rng.uniform(-np.pi, np.pi, size=6)
        qpos[:, 3], qpos[:, 6] = np.cos(yaw / 2), np.sin(yaw / 2)
        a = env.check_mover_collision(env.mover_names, env.c_size, mover_qpos=qpos)
        assert a == hashed.check_mover_collision(hashed.mover_names, hashed.c_size, mover_qpos=qpos)
        results.append(bool(a))
    assert 0 < sum(results) < len(results)  # both outcomes covered
