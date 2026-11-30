"""Coupled-Jacobian two-timescale operational-space impedance controller & anatomical tripod solver."""

import numpy as np
import mujoco

from myo_handwriting.myohand.scene_builder import NIB_RADIUS, PEN_GRIP_LOCAL

CONSTRAINED_PREFIXES = (
    "sternoclavicular",
    "unrotscap",
    "acromioclavicular",
    "unrothum",
    "shoulder1_r2",
)


def _enforce_joint_equalities(model: mujoco.MjModel, q: np.ndarray) -> None:
    """Enforce mjEQ_JOINT polynomial constraints (shoulder girdle coupling) on qpos."""
    for ei in range(model.neq):
        if model.eq_type[ei] == mujoco.mjtEq.mjEQ_JOINT:
            j1 = model.eq_obj1id[ei]
            j2 = model.eq_obj2id[ei]
            if j1 >= 0 and j2 >= 0:
                qa1 = model.jnt_qposadr[j1]
                qa2 = model.jnt_qposadr[j2]
                c = model.eq_data[ei, :5]
                x = q[qa2]
                val = c[0] + c[1] * x + c[2] * x**2 + c[3] * x**3 + c[4] * x**4
                lo, hi = model.jnt_range[j1]
                q[qa1] = np.clip(val, lo, hi)


def get_independent_arm_joints(model: mujoco.MjModel) -> tuple[list[int], np.ndarray, np.ndarray]:
    """Return (joint_ids, velocity_dof_indices, qpos_indices) for the 27 independent arm+hand DOFs."""
    act_jnts: list[int] = []
    for ji in range(model.njnt):
        if model.jnt_type[ji] == mujoco.mjtJoint.mjJNT_FREE:
            continue
        jn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, ji) or ""
        if any(jn.startswith(p) for p in CONSTRAINED_PREFIXES):
            continue
        act_jnts.append(ji)
    arm_v_idx = np.array([model.jnt_dofadr[ji] for ji in act_jnts], dtype=int)
    arm_q_idx = np.array([model.jnt_qposadr[ji] for ji in act_jnts], dtype=int)
    return act_jnts, arm_v_idx, arm_q_idx


def compute_coupled_jacobian_map(
    model: mujoco.MjModel,
    q: np.ndarray,
    arm_v_idx: np.ndarray,
) -> np.ndarray:
    """Build (nv, n_indep) mapping G propagating mjEQ_JOINT polynomial derivatives."""
    G = np.zeros((model.nv, len(arm_v_idx)), dtype=float)
    for i, v in enumerate(arm_v_idx):
        G[v, i] = 1.0
    # Two passes handle chained shoulder-girdle couplings cleanly
    for _ in range(2):
        for ei in range(model.neq):
            if model.eq_type[ei] == mujoco.mjtEq.mjEQ_JOINT:
                j1 = model.eq_obj1id[ei]
                j2 = model.eq_obj2id[ei]
                if j1 >= 0 and j2 >= 0:
                    v1 = model.jnt_dofadr[j1]
                    v2 = model.jnt_dofadr[j2]
                    qa1 = model.jnt_qposadr[j1]
                    qa2 = model.jnt_qposadr[j2]
                    lo, hi = model.jnt_range[j1]
                    if lo < q[qa1] < hi:
                        c = model.eq_data[ei, :5]
                        x = q[qa2]
                        deriv = c[1] + 2.0 * c[2] * x + 3.0 * c[3] * x**2 + 4.0 * c[4] * x**3
                        G[v1, :] = deriv * G[v2, :]
    return G


def build_joint_metric_weights(model: mujoco.MjModel, act_jnts: list[int]) -> np.ndarray:
    """Two-timescale inverse joint weighting: nimble fingers/wrist vs smooth arm glide."""
    W_inv = np.ones(len(act_jnts), dtype=float)
    for k, ji in enumerate(act_jnts):
        jn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, ji) or ""
        if any(p in jn for p in ("elv", "shoulder")):
            W_inv[k] = 0.15
        elif "elbow" in jn:
            W_inv[k] = 0.30
        elif any(p in jn for p in ("pro_sup", "deviation", "flexion_r")):
            W_inv[k] = 1.5
        else:
            W_inv[k] = 3.5
    return W_inv


ERGONOMIC_JOINT_TARGETS: dict[str, float] = {
    "elv_angle_r": 1.15,
    "shoulder_elv_r": 0.62,
    "shoulder_rot_r": -0.20,
    "elbow_flexion_r": 1.15,
    "pro_sup_r": 1.15,
    "deviation_r": -0.10,
    "flexion_r": -0.15,
    "cmc_flexion": -0.55,
    "cmc_abduction": 0.08,
    "mp_flexion_r": 0.32,
    "ip_flexion_r": -0.32,
    "mcp2_flexion_r": 0.72,
    "mcp2_abduction_r": -0.05,
    "pm2_flexion_r": 0.80,
    "md2_flexion_r": 0.45,
    "mcp3_flexion_r": 0.85,
    "mcp3_abduction_r": 0.05,
    "pm3_flexion_r": 0.90,
    "md3_flexion": 0.50,
    "mcp4_flexion_r": 1.35,
    "mcp4_abduction_r": 0.00,
    "pm4_flexion": 1.40,
    "md4_flexion_r": 1.10,
    "mcp5_flexion_r": 1.45,
    "mcp5_abduction_r": 0.00,
    "pm5_flexion_r": 1.45,
    "md5_flexion_r": 1.15,
}


def build_ergonomic_posture(model: mujoco.MjModel) -> np.ndarray:
    """Return full qpos vector set to a strain-free upright seated writing posture."""
    q = model.qpos0.copy()
    jnt_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(model.njnt)]
    jidx = {n: model.jnt_qposadr[i] for i, n in enumerate(jnt_names) if n}
    for name, val in ERGONOMIC_JOINT_TARGETS.items():
        if name in jidx:
            ji = jnt_names.index(name)
            lo, hi = model.jnt_range[ji]
            q[jidx[name]] = np.clip(val, lo + 0.01, hi - 0.01)
    _enforce_joint_equalities(model, q)
    return q


def find_writing_posture(
    model: mujoco.MjModel,
    start_tip: np.ndarray,
    pen_quat: np.ndarray,
    nib_radius: float = NIB_RADIUS,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve initial joint angles q (nq,) for a natural right-handed 4-point tripod pen grip."""
    data = mujoco.MjData(model)
    q = build_ergonomic_posture(model)
    act_jnts, arm_v_idx, arm_q_idx = get_independent_arm_joints(model)
    q_ergo = q[arm_q_idx].copy()

    pen_jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "pen_free")
    pen_qadr = model.jnt_qposadr[pen_jnt_id]
    q[pen_qadr + 3 : pen_qadr + 7] = pen_quat
    data.qpos[:] = q
    mujoco.mj_forward(model, data)

    s_thumb = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "thumb_tip")
    s_index = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "index_tip")
    s_middle = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "middle_tip")
    s_web = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "hand_web")
    s_wrist = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "wrist_site")

    s_g_thumb = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "pen_grip_thumb")
    s_g_index = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "pen_grip_index")
    s_g_middle = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "pen_grip_middle")
    s_g_web = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "pen_web_site")

    pen_rot = np.zeros(9)
    mujoco.mju_quat2Mat(pen_rot, pen_quat)
    pen_rot = pen_rot.reshape(3, 3)

    # Anchor initial homotopy at the guess hand pose so IK never bifurcates on target offsets
    p_anchor = data.site_xpos[s_middle] - pen_rot @ np.asarray(PEN_GRIP_LOCAL["middle_tip"], dtype=float)

    W_inv = np.ones(len(act_jnts), dtype=float)
    j_lo = np.array([model.jnt_range[ji, 0] for ji in act_jnts], dtype=float)
    j_hi = np.array([model.jnt_range[ji, 1] for ji in act_jnts], dtype=float)

    jacp = np.zeros((3, model.nv))
    site_pairs = (
        (s_thumb, s_g_thumb),
        (s_index, s_g_index),
        (s_middle, s_g_middle),
        (s_web, s_g_web),
    )

    def solve_target(tip_wp: np.ndarray, n_iter: int, lam_min: float, tol: float, use_wrist: bool = True) -> None:
        q[pen_qadr : pen_qadr + 3] = tip_wp
        data.qpos[:] = q
        wr_des = np.array([tip_wp[0] - 0.0587, tip_wp[1] - 0.1254, tip_wp[2] + 0.0433], dtype=float)
        for _ in range(n_iter):
            mujoco.mj_forward(model, data)
            max_gap = max(float(np.linalg.norm(data.site_xpos[sg] - data.site_xpos[s])) for s, sg in site_pairs)
            if max_gap < tol:
                break
            G = compute_coupled_jacobian_map(model, q, arm_v_idx)
            errs, J_blocks = [], []
            for s, sg in site_pairs:
                errs.append(data.site_xpos[sg] - data.site_xpos[s])
                jacp[:] = 0
                mujoco.mj_jacSite(model, data, jacp, None, s)
                J_blocks.append(jacp @ G)
            err = np.concatenate(errs)
            J = np.vstack(J_blocks)
            JW = J * W_inv[None, :]
            lam = float(np.clip(0.35 * max_gap, lam_min, 0.06))
            Jp = (W_inv[:, None] * J.T) @ np.linalg.solve(JW @ J.T + (lam**2) * np.eye(J.shape[0]), np.eye(J.shape[0]))
            N = np.eye(len(arm_v_idx)) - Jp @ J
            q_cur = q[arm_q_idx]
            dq_null = -0.12 * (q_cur - q_ergo)
            if use_wrist:
                jacp[:] = 0
                mujoco.mj_jacSite(model, data, jacp, None, s_wrist)
                J_wr = jacp @ G
                dq_null = dq_null + 0.25 * (J_wr.T @ (wr_des - data.site_xpos[s_wrist]))
            dq = Jp @ err + N @ dq_null
            inf_n = float(np.max(np.abs(dq)))
            if inf_n > 0.14:
                dq = dq * (0.14 / inf_n)
            q[arm_q_idx] = np.clip(q_cur + 0.65 * dq, j_lo + 0.008, j_hi - 0.008)
            _enforce_joint_equalities(model, q)
            data.qpos[:] = q

    solve_target(p_anchor, n_iter=60, lam_min=0.012, tol=0.001, use_wrist=False)
    n_wp = 18
    for k in range(1, n_wp + 1):
        u = k / n_wp
        wp = (1.0 - u) * p_anchor + u * start_tip
        solve_target(wp, n_iter=18, lam_min=0.008, tol=0.0005, use_wrist=True)
    solve_target(start_tip, n_iter=140, lam_min=0.0015, tol=1e-9, use_wrist=True)

    mujoco.mj_forward(model, data)
    return q, data.site_xpos[s_thumb].copy()


class TripodImpedanceController:
    """Closed-loop coupled-Jacobian IK + hybrid force/position controller for the 27 active DOFs."""

    def __init__(
        self,
        model: mujoco.MjModel,
        q_rest: np.ndarray,
        pen_quat_des: np.ndarray,
        nib_radius: float = NIB_RADIUS,
        paper_z: float | None = None,
    ):
        self.model = model
        self.q_rest = q_rest.copy()
        self.nib_radius = float(nib_radius)
        self.pen_quat_des = pen_quat_des.copy()
        self.pen_rot_des = np.zeros(9)
        mujoco.mju_quat2Mat(self.pen_rot_des, self.pen_quat_des)
        self.pen_rot_des = self.pen_rot_des.reshape(3, 3)

        self.act_jnts, self.arm_v_idx, self.arm_q_idx = get_independent_arm_joints(model)
        self.W_inv = build_joint_metric_weights(model, self.act_jnts)

        self.s_thumb = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "thumb_tip")
        self.s_index = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "index_tip")
        self.s_middle = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "middle_tip")
        self.s_web = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "hand_web")
        self.s_wrist = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "wrist_site")
        self.s_pen_tip = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "pen_tip_site")

        self.g_local = {
            self.s_thumb: np.asarray(PEN_GRIP_LOCAL["thumb_tip"], dtype=float),
            self.s_index: np.asarray(PEN_GRIP_LOCAL["index_tip"], dtype=float),
            self.s_middle: np.asarray(PEN_GRIP_LOCAL["middle_tip"], dtype=float),
            self.s_web: np.asarray(PEN_GRIP_LOCAL["hand_web"], dtype=float),
        }
        self.q_ergo = build_ergonomic_posture(model)[self.arm_q_idx].copy()

        self.nib_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "pen_nib")
        self.paper_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "paper_geom")
        if paper_z is None:
            self.paper_z = float(model.geom_pos[self.paper_geom_id, 2] + model.geom_size[self.paper_geom_id, 2])
        else:
            self.paper_z = float(paper_z)

        pen_jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "pen_free")
        pen_qadr = model.jnt_qposadr[pen_jnt_id]
        self.pen_vadr = int(model.jnt_dofadr[pen_jnt_id])

        self.d_ik = mujoco.MjData(model)
        self.q_ref = q_rest.copy()
        self.jacp = np.zeros((3, model.nv))
        self.cf_buf = np.zeros(6)

        self.j_lo = np.array([model.jnt_range[ji, 0] for ji in self.act_jnts], dtype=float)
        self.j_hi = np.array([model.jnt_range[ji, 1] for ji in self.act_jnts], dtype=float)
        self.j_mid = 0.5 * (self.j_lo + self.j_hi)
        self.j_span2 = np.maximum((self.j_hi - self.j_lo) ** 2, 1e-3)

        self.kp_vec = model.actuator_gainprm[:, 0].copy()
        self.kv_vec = -model.actuator_biasprm[:, 2].copy()

        self.z_smooth = float(q_rest[pen_qadr + 2])
        self.z_contact_bias = 0.00062
        self.z_int = 0.0
        self.xy_int = np.zeros(2, dtype=float)
        self.qdot_filt = np.zeros(len(self.arm_q_idx), dtype=float)
        self.qddot_filt = np.zeros(len(self.arm_q_idx), dtype=float)
        self.qacc_full = np.zeros(model.nv, dtype=float)
        self.tau_id = np.zeros(model.nv, dtype=float)

    def get_nib_contact(self, data: mujoco.MjData) -> tuple[bool, np.ndarray, float]:
        """Return (is_touching, contact_pos_world, normal_force_N) from MuJoCo contacts."""
        for ci in range(data.ncon):
            con = data.contact[ci]
            if {con.geom1, con.geom2} == {self.nib_geom_id, self.paper_geom_id}:
                self.cf_buf[:] = 0
                mujoco.mj_contactForce(self.model, data, ci, self.cf_buf)
                fn = abs(float(self.cf_buf[0]))
                return True, con.pos.copy(), fn
        return False, np.zeros(3), 0.0

    def apply_compensation(self, data: mujoco.MjData, down_force_n: float = 0.0) -> None:
        """Apply gravity/Coriolis/passive compensation plus optional torque-space writing force."""
        data.qfrc_applied[:] = data.qfrc_bias[:] - data.qfrc_passive[:]
        if down_force_n > 0.0:
            f_vec = np.array([0.0, 0.0, -float(down_force_n) / 3.0], dtype=float)
            for sid in (self.s_thumb, self.s_index, self.s_middle):
                self.jacp[:] = 0
                mujoco.mj_jacSite(self.model, data, self.jacp, None, sid)
                data.qfrc_applied[:] += self.jacp.T @ f_vec
        data.qfrc_applied[self.pen_vadr : self.pen_vadr + 6] = 0.0

    def apply_writing_pressure(self, data: mujoco.MjData, target_force_n: float, pen_down: bool) -> None:
        """Apply hybrid torque-space downward writing force when pen_down is active."""
        self.apply_compensation(data, down_force_n=(float(target_force_n) * 1.4 if pen_down else 0.0))

    def compute_ctrl(
        self,
        data: mujoco.MjData,
        tip_target: np.ndarray,
        pen_down: bool,
        target_force_n: float = 0.56,
    ) -> np.ndarray:
        """Solve warm-started coupled-Jacobian IK with hybrid kinematic-kiss & XY feedback."""
        dt = float(self.model.opt.timestep)
        tip_act = data.site_xpos[self.s_pen_tip]
        e_xy = tip_target[:2] - tip_act[:2]

        if pen_down:
            z_goal = float(tip_target[2]) + self.nib_radius - 0.00058 * (float(target_force_n) / 0.56)
            self.xy_int = np.clip(self.xy_int + 10.0 * dt * e_xy, -0.0025, 0.0025)
            xy_fb = 0.55 * e_xy + self.xy_int
            self.z_smooth += float(np.clip(z_goal - self.z_smooth, -0.30 * dt, 0.35 * dt))
            e_z = self.z_smooth - float(tip_act[2])
            self.z_int = float(np.clip(self.z_int + 8.0 * dt * e_z, -0.0009, 0.0005))
            z_fb = float(np.clip(0.55 * e_z + self.z_int, -0.0011, 0.0007))
        else:
            # Immediately clear negative contact bias on liftoff to eliminate drag tails
            self.z_smooth = max(self.z_smooth, self.paper_z + self.nib_radius + 0.0012)
            z_goal_raw = float(tip_target[2]) + self.nib_radius + 0.0014
            z_goal = z_goal_raw + 0.40 * (z_goal_raw - float(tip_act[2]))
            self.xy_int *= 0.90
            self.z_int *= 0.50
            xy_fb = 0.35 * e_xy
            self.z_smooth += float(np.clip(z_goal - self.z_smooth, -0.25 * dt, 0.42 * dt))
            z_fb = float(np.clip(0.45 * (self.z_smooth - float(tip_act[2])), -0.0008, 0.0018))

        tip_des = np.array([tip_target[0] + xy_fb[0], tip_target[1] + xy_fb[1], self.z_smooth + z_fb], dtype=float)

        q_prev = self.q_ref[self.arm_q_idx].copy()
        qdot_prev = self.qdot_filt.copy()
        wr_des = np.array([tip_target[0] - 0.0587, tip_target[1] - 0.1254, self.paper_z + 0.0445], dtype=float)
        grip_sites = (self.s_thumb, self.s_index, self.s_middle, self.s_web)

        for _ in range(3):
            self.d_ik.qpos[:] = self.q_ref
            mujoco.mj_forward(self.model, self.d_ik)
            G = compute_coupled_jacobian_map(self.model, self.q_ref, self.arm_v_idx)

            err_list, J_list = [], []
            for sid in grip_sites:
                p_nom = tip_des + self.pen_rot_des @ self.g_local[sid]
                err_list.append(p_nom - self.d_ik.site_xpos[sid])
                self.jacp[:] = 0
                mujoco.mj_jacSite(self.model, self.d_ik, self.jacp, None, sid)
                J_list.append(self.jacp @ G)

            err = np.concatenate(err_list)
            J = np.vstack(J_list)
            JW = J * self.W_inv[None, :]
            Jp = (self.W_inv[:, None] * J.T) @ np.linalg.solve(JW @ J.T + 1e-6 * np.eye(12), np.eye(12))
            N = np.eye(len(self.arm_v_idx)) - Jp @ J

            self.jacp[:] = 0
            mujoco.mj_jacSite(self.model, self.d_ik, self.jacp, None, self.s_wrist)
            J_wr = self.jacp @ G
            q_c = self.q_ref[self.arm_q_idx]
            dq_null = 0.05 * (J_wr.T @ (wr_des - self.d_ik.site_xpos[self.s_wrist])) - 0.04 * (q_c - self.q_ergo)

            self.q_ref[self.arm_q_idx] = np.clip(
                q_c + Jp @ err + N @ dq_null,
                self.j_lo + 0.005,
                self.j_hi - 0.005,
            )
            _enforce_joint_equalities(self.model, self.q_ref)

        qdot_raw = np.clip((self.q_ref[self.arm_q_idx] - q_prev) / dt, -5.0, 5.0)
        self.qdot_filt = 0.60 * self.qdot_filt + 0.40 * qdot_raw
        qddot_raw = np.clip((self.qdot_filt - qdot_prev) / dt, -35.0, 35.0)
        self.qddot_filt = 0.70 * self.qddot_filt + 0.30 * qddot_raw

        G_act = compute_coupled_jacobian_map(self.model, data.qpos, self.arm_v_idx)
        self.qacc_full[:] = G_act @ self.qddot_filt
        mujoco.mj_mulM(self.model, data, self.tau_id, self.qacc_full)
        data.qfrc_applied[:] += self.tau_id
        data.qfrc_applied[self.pen_vadr : self.pen_vadr + 6] = 0.0

        return np.clip(self.q_ref[self.arm_q_idx] + (self.kv_vec / self.kp_vec) * self.qdot_filt, self.j_lo, self.j_hi)

    def compute_torques(
        self,
        data: mujoco.MjData,
        tip_target: np.ndarray,
        pen_down: bool,
        tip_vel_ff: np.ndarray | None = None,
        target_force_n: float = 0.55,
    ) -> np.ndarray:
        """Backwards-compatible alias for compute_ctrl."""
        return self.compute_ctrl(data, tip_target, pen_down, target_force_n=target_force_n)
