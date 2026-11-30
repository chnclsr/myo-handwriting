"""Real-time QP muscle activation estimator & tendon visualizer for MyoArm's 62 tendons."""

import numpy as np
import mujoco
import osqp
import scipy.sparse as sp

from myo_handwriting.myohand.controller import get_independent_arm_joints


class MuscleActivationEstimator:
    """Solves instantaneous muscle allocation a in [0, 1]^ntendon from joint actuator torques."""

    def __init__(
        self,
        model: mujoco.MjModel,
        arm_v_idx: np.ndarray | None = None,
        force_scale_n: float = 250.0,
        torque_weight: float = 12.0,
        smooth_alpha: float = 0.25,
    ):
        self.model = model
        self.ntendon = int(model.ntendon)
        if arm_v_idx is None:
            _, arm_v_idx, _ = get_independent_arm_joints(model)
        self.arm_v_idx = np.asarray(arm_v_idx, dtype=int)
        self.force_scale_n = float(force_scale_n)
        self.torque_weight = float(torque_weight)
        self.smooth_alpha = float(smooth_alpha)

        self.ten_j_dense = np.zeros((self.ntendon, model.nv), dtype=float)
        self.activations = np.zeros(self.ntendon, dtype=float)
        self._eye_t = np.eye(self.ntendon, dtype=float)
        self._A_eq = sp.eye(self.ntendon, format="csc")
        self._lb = np.zeros(self.ntendon, dtype=float)
        self._ub = np.ones(self.ntendon, dtype=float)

    def step(self, data: mujoco.MjData) -> np.ndarray:
        """Estimate smooth muscle activations [0, 1] from current tendon moment arms & torques."""
        if self.ntendon == 0:
            return self.activations

        self.ten_j_dense[:] = 0.0
        mujoco.mju_sparse2dense(
            self.ten_j_dense,
            data.ten_J,
            self.model.ten_J_rownnz,
            self.model.ten_J_rowadr,
            self.model.ten_J_colind,
        )
        # Positive muscle tension shortens tendon length -> generalized torque = -ten_J^T * f
        M_arm = -self.force_scale_n * self.ten_j_dense[:, self.arm_v_idx].T  # (n_dof, n_tendon)
        tau_act = data.qfrc_actuator[self.arm_v_idx] + data.qfrc_applied[self.arm_v_idx]

        P_dense = self._eye_t + self.torque_weight * (M_arm.T @ M_arm)
        P_upper = sp.csc_matrix(np.triu(P_dense))
        q_vec = -self.torque_weight * (M_arm.T @ tau_act)

        prob = osqp.OSQP()
        prob.setup(P=P_upper, q=q_vec, A=self._A_eq, l=self._lb, u=self._ub, verbose=False, max_iter=120)
        res = prob.solve()
        if res.x is not None:
            raw = np.clip(res.x, 0.0, 1.0)
            self.activations = (1.0 - self.smooth_alpha) * self.activations + self.smooth_alpha * raw
        return self.activations.copy()


def update_tendon_colors(model: mujoco.MjModel, activations: np.ndarray) -> None:
    """Color each tendon smoothly from relaxed dark crimson to active glowing orange-red."""
    relaxed = np.array([0.42, 0.12, 0.12, 1.0], dtype=float)
    active = np.array([0.98, 0.24, 0.08, 1.0], dtype=float)
    a = np.clip(activations[:, None], 0.0, 1.0)
    # Slight gamma boost makes mid-range contractions clearly readable in 3D renders
    blend = np.power(a, 0.70)
    model.tendon_rgba[:] = (1.0 - blend) * relaxed[None, :] + blend * active[None, :]
