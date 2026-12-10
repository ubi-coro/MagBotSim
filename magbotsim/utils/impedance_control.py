##########################################################
# Copyright (c) 2024 Lara Bergmann, Bielefeld University #
##########################################################

import numpy as np
import mujoco
from mujoco import MjModel, MjData
from magbotsim.utils import mujoco_utils


class MoverImpedanceController:
    """A mover impedance controller which solves a position and orientation task for one mover.

    :param model: mjModel of the MuJoCo environment
    :param mover_joint_name: the name of the joint of the mover in the MuJoCo model
    :param mover_half_height: half the height of the mover
    :param joint_mask: None or a numpy array of shape (6,) which contains only 0 and 1, defaults to None.
        This array can be used to control only certain DoFs of a mover with this controller (1 for controlling a DoF).
        If set to None, all DoFs are controlled.
    :param translational_stiffness: a numpy array of shape (3,) or a single float value, defaults to 1.0.
        Use the numpy array to specify different stiffness values for x,y and z. If only a single float value is specified, the
        same stiffness value is used for all translational axes.
    :param rotational_stiffness: a numpy array of shape (3,) or a single float value, defaults to 0.1.
        Use the numpy array to specify different stiffness values for a (rotation about x-axis of the mover frame),
        b (rotation about y-axis of the mover frame) and c (rotation about z-axis of the mover frame). If only a single float value
        is specified, the same stiffness value is used for all rotational axes.
    :param pose_err_scale: the scaling factors for the pose error, can be either a single float (same values for all error dimensions)
            or a numpy array of shape (6,1) or (6,) containing values for each error dimension (order: pos error x,y,z, rot error a,b,c)

    The damping matrix is chosen such that all DoFs are critically damped (damping ratio = 1). The translational damping is computed
    from the mass of the mover (and an optional additional mass), whereas the rotational damping is computed from the moments of
    inertia of the mover body about the axes of the mover frame.
    """

    def __init__(
        self,
        model: MjModel,
        mover_joint_name: str,
        mover_half_height: float,
        joint_mask: np.ndarray | None = None,
        translational_stiffness: np.ndarray | float = 1.0,
        rotational_stiffness: np.ndarray | float = 0.1,
        pose_err_scale: np.ndarray | float = 1.0,
    ) -> None:
        # mover data
        self.mover_joint_name = mover_joint_name
        self.mover_body_id = model.joint(self.mover_joint_name).bodyid[0]
        self.mover_half_height = mover_half_height

        self.mover_dofadr = model.body(self.mover_body_id).dofadr[0]
        self.mover_dofnum = model.body(self.mover_body_id).dofnum[0]

        # configure stiffness matrix
        self.stiffness = np.zeros((6, 6))
        self.stiffness[:3, :3] = self._init_stiffness_mat(stiffness=translational_stiffness)
        self.stiffness[-3:, -3:] = self._init_stiffness_mat(stiffness=rotational_stiffness)
        # configure damping matrix (damping ratio = 1)
        self.mover_mass = model.body(self.mover_body_id).subtreemass[0]
        self.mover_inertia = self._get_mover_inertia(model)
        self._init_damping()
        self._cache_model_data(model)

        # enable/disable joints
        if joint_mask is None:
            self.joint_mask = np.ones(6).astype(np.bool)
        else:
            assert joint_mask.shape == (6,)
            assert (np.bitwise_or(joint_mask == 0, joint_mask == 1)).all()
            self.joint_mask = joint_mask.astype(np.bool)

        # error scaling
        self.set_pose_err_scale(pose_err_scale)

    def set_pose_err_scale(self, pose_err_scale: np.ndarray | float) -> None:
        """Set scaling factors for the pose error.

        :param pose_err_scale: the scaling factors, can be either a single float (same values for all error dimensions)
            or a numpy array of shape (6,1) or (6,) containing values for each error dimension (order: pos error x,y,z, rot error a,b,c)
        """
        if isinstance(pose_err_scale, np.ndarray):
            assert pose_err_scale.shape[0] == 6
            if pose_err_scale.shape == (6,):
                pose_err_scale = pose_err_scale.reshape((6, 1))
        self.pose_err_scale = pose_err_scale

    def _init_stiffness_mat(self, stiffness: np.ndarray | float) -> np.ndarray:
        """Initialize a stiffness matrix.

        :param stiffness: the stiffness values - either a numpy array of shape (3,) or a single float value
        :return: a numpy array of shape (3,3) which is a diagonal matrix with the stiffness values on its diagonal
        """
        if isinstance(stiffness, float):
            return np.eye(3, 3) * stiffness
        else:
            assert isinstance(stiffness, np.ndarray)
            assert stiffness.shape == (3,)
            return np.diag(stiffness)

    def _get_mover_inertia(self, model: MjModel) -> np.ndarray:
        """Return the moments of inertia of the mover body about the axes of the mover frame. MuJoCo stores the principal moments of
        inertia in the principal axes frame (body_iquat), which is not necessarily aligned with the mover frame.

        :param model: mjModel of the MuJoCo environment
        :return: the diagonal of the inertia tensor in the mover frame, i.e. a numpy array of shape (3,) (order: a, b, c)
        """
        rot_mat = np.zeros(9)
        mujoco.mju_quat2Mat(rot_mat, model.body_iquat[self.mover_body_id])
        rot_mat = rot_mat.reshape((3, 3))
        return np.diag(rot_mat @ np.diag(model.body_inertia[self.mover_body_id]) @ rot_mat.T).copy()

    def _init_damping(self) -> None:
        """Initialize the damping matrix (damping ratio = 1) based on the current stiffness matrix. The rotational damping is computed
        from the inertia of the mover. It is constant and therefore only computed here, i.e. this method must be called again if the
        rotational stiffness is changed.
        """
        self.damping = np.zeros((6, 6))
        self._update_translational_damping()
        self.damping[-3:, -3:] = 2 * np.sqrt(self.stiffness[-3:, -3:] * np.diag(self.mover_inertia))

    def _update_translational_damping(self, additional_mass: float = 0.0) -> None:
        """Update the mass-dependent (translational) part of the damping matrix (damping ratio = 1) based on the current stiffness
        matrix.

        :param additional_mass: any additional mass (float), e.g. the mass of an object the mover is transporting, defaults to 0.0
        """
        mass = self.mover_mass + additional_mass
        # only the translational damping depends on the (additional) mass
        self.damping[:3, :3] = 2 * np.sqrt(self.stiffness[:3, :3] * mass)

    def validate_joint_mask(self, new_joint_mask: np.ndarray) -> None:
        """Check a control mask without changing the mask or actuator commands.

        :param new_joint_mask: a numpy array of shape (6,) containing only 0 and 1 (1 for controlling a DoF).
        :raises ValueError: if the mask enables a DoF omitted from the generated actuator XML.
        """
        assert new_joint_mask.shape == (6,)
        assert (np.bitwise_or(new_joint_mask == 0, new_joint_mask == 1)).all()
        if hasattr(self, 'actuator_names'):
            missing_dofs = [
                dof
                for dof, enabled, name in zip(('x', 'y', 'z', 'a', 'b', 'c'), new_joint_mask, self.actuator_names, strict=True)
                if enabled and not name
            ]
            if missing_dofs:
                raise ValueError(
                    f'Cannot enable DoFs {missing_dofs} for {self.mover_joint_name}: no actuators were generated for them. '
                    'Generate actuator XML with all required DoFs enabled before restricting the control mask.'
                )

    def set_joint_mask(self, new_joint_mask: np.ndarray, data: MjData | None = None):
        """Set a new joint mask to control only specified DoFs of a mover with this controller. Note that actuators only exist for the DoFs
        that were controlled when the actuator XML string was generated (see ``generate_actuator_xml_string()``), i.e. the new joint mask
        must only enable DoFs with an actuator.

        :param new_joint_mask: the new joint mask - a numpy array of shape (6,) which contains only 0 and 1 (1 for controlling a DoF).
        :param data: mjData of the MuJoCo environment, defaults to None. If specified, the controls of the actuators of DoFs that are no
            longer controlled are set to zero, since ``update()`` only sets the controls of the controlled DoFs. Requires
            ``update_cached_mujoco_data()``.
        :raises ValueError: if the new mask enables a DoF omitted from the generated actuator XML. Generate actuators for all DoFs
            needed during operation before restricting the control mask.
        """
        self.validate_joint_mask(new_joint_mask)
        new_joint_mask = new_joint_mask.astype(np.bool)
        if data is not None:
            # the DoFs that were controlled so far have actuators (see above)
            data.ctrl[self.actuator_ids[self.joint_mask & ~new_joint_mask]] = 0.0
        self.joint_mask = new_joint_mask

    def generate_actuator_xml_string(self, idx_mover: int) -> str:
        """Generate an actuator XML string which can be added to the MuJoCo model XML string. Note that only actuators for DoFs that
        are controlled by this controller are added. This method must be called manually by the user after the controller has been
        initialized.

        :param idx_mover: the index of the mover (can be found in the body name of the mover, e.g. for a mover with index 0: 'mover_0')
        :return: the actuator XML string
        """
        names = ['x', 'y', 'z', 'a', 'b', 'c']
        actuator_xml_lines = []
        self.actuator_names = []

        for idx, (name, mask) in enumerate(zip(names, self.joint_mask, strict=True)):
            if mask:
                str_gear = ' '.join('1' if i == idx else '0' for i in range(6))
                actuator_name = f'mover_actuator_{name}_{idx_mover}'
                self.actuator_names.append(actuator_name)
                actuator_xml_lines.append(
                    f'\n\t\t<general name="{actuator_name}" joint="{self.mover_joint_name}" '
                    f'gear="{str_gear}" dyntype="none" gaintype="fixed" biastype="none"/>'
                )
            else:
                self.actuator_names.append('')

        return ''.join(actuator_xml_lines)

    def update_cached_mujoco_data(self, model: MjModel) -> None:
        """Update all cached information about MuJoCo actuators, such as names and ids.

        :param model: mjModel of the MuJoCo environment
        """
        # body
        self.mover_body_id = model.joint(self.mover_joint_name).bodyid[0]
        self.mover_dofadr = model.body(self.mover_body_id).dofadr[0]
        self.mover_dofnum = model.body(self.mover_body_id).dofnum[0]
        self.mover_mass = model.body(self.mover_body_id).subtreemass[0]
        self.mover_inertia = self._get_mover_inertia(model)
        self._init_damping()
        self._cache_model_data(model)
        # actuators
        self.actuator_ids = np.zeros((len(self.actuator_names),), dtype=np.int32)
        for idx_a, actuator_name in enumerate(self.actuator_names):
            if len(actuator_name) > 0:
                self.actuator_ids[idx_a] = model.actuator(actuator_name).id

    def _cache_model_data(self, model: MjModel) -> None:
        """Cache what ``update()`` needs from the model in every call: the joint's qvel addresses and Jacobian buffers."""
        joint = model.joint(self.mover_joint_name)
        ndim = {int(mujoco.mjtJoint.mjJNT_FREE): 6, int(mujoco.mjtJoint.mjJNT_BALL): 4}.get(int(joint.type[0]), 1)  # as get_joint_qvel
        self._qvel_slice = slice(joint.dofadr[0], joint.dofadr[0] + ndim)
        self._jacp, self._jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))  # mj_jacBody overwrites them

    def ctrl_callback(self, ctrl: np.ndarray):
        """A callback that can be used to modify the desired forces and torques computed by the ``update()`` method, e.g. to ensure
        minimum and maximum forces and torques.

        :param ctrl: the desired controls (forces, torques) computed by the 'update()' method, i.e. a numpy array of shape (6,) with
            the following order of DoFs: x,y,z,a,b,c.
        :return: the modified controls, i.e. a numpy array of shape (6,) with the following order of DoFs: x,y,z,a,b,c.
        """
        return ctrl

    def update(self, model: MjModel, data: MjData, pos_d: np.ndarray, quat_d: np.ndarray, additional_mass: float = 0.0) -> None:
        """Compute new controls based on the position and orientation error.

        :param model: mjModel of the MuJoCo environment
        :param data: mjData of the MuJoCo environment
        :param pos_d: the desired position (x_p,y_p,z_p) specified as a numpy array of shape (3,)
        :param quat_d: the desired orientation, specified as a quaternion (w_o,x_o,y_o,z_o), i.e. numpy array of shape (4,)
        :param additional_mass: any additional mass (float), e.g. the mass of an object the mover is transporting, defaults to 0.0
        """
        assert pos_d.shape == (3,)
        assert quat_d.shape == (4,)
        quat_d = quat_d.astype(np.float64)

        # update damping if required
        self._update_translational_damping(additional_mass=additional_mass)

        # desired orientation
        mujoco.mju_normalize4(quat_d)

        # joint velocities
        dq = data.qvel[self._qvel_slice].reshape((-1, 1))

        # Jacobians
        if self._jacp.shape[1] != model.nv:  # another model, without update_cached_mujoco_data()
            self._cache_model_data(model)
        jacp, jacr = self._jacp, self._jacr  # tanslational and rotational part of the Jacobian
        mujoco.mj_jacBody(model, data, jacp, jacr, self.mover_body_id)
        jac = np.vstack((jacp, jacr))
        jac = jac[:, self.mover_dofadr : self.mover_dofadr + self.mover_dofnum]

        # get Cartesian position and orientation of the mover
        xpos = data.xpos[self.mover_body_id, :].copy()  # copy so the next line must not modify data.xpos
        xpos[2] -= self.mover_half_height
        xmat = data.xmat[self.mover_body_id, :].reshape(3, 3)

        error = np.zeros((6, 1))
        # position error
        error[:3, 0] = pos_d - xpos
        # orientation error
        rot_vec = np.zeros(3)  # rotation vector of xmat.T @ xmat_d (in the mover frame)
        mujoco.mju_subQuat(rot_vec, quat_d, data.xquat[self.mover_body_id, :])
        error[-3:, :] = xmat @ rot_vec.reshape((3, 1))  # ee frame orientation -> base frame orientation

        # compute controls
        ctrl = (
            self.joint_mask.astype(np.int64)
            * (jac.T @ (self.stiffness @ (self.pose_err_scale * error) - self.damping @ (jac @ dq))).flatten()
        )

        # modify the computed controls, if desired
        ctrl = self.ctrl_callback(ctrl=ctrl.copy())

        # set controls
        if hasattr(self, 'actuator_ids'):
            data.ctrl[self.actuator_ids[self.joint_mask]] = ctrl[self.joint_mask]
        else:
            for idx in range(0, 6):
                if self.joint_mask[idx]:
                    mujoco_utils.set_actuator_ctrl(model, data, actuator_name=self.actuator_names[idx], value=ctrl[idx])
