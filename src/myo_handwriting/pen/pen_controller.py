"""Human-like 6-DOF physical pen impedance controller and posture model."""

import math
import numpy as np
import mujoco
from scipy.ndimage import gaussian_filter1d

from myo_handwriting.pen.pen_scene import NIB_RADIUS, pen_nominal_quat

_TWO_PI = 2.0 * math.pi
_DEG2RAD = math.pi / 180.0
_NOM_DIR_NORM = math.hypot(0.24, -0.57)
_NOM_DIR_X = 0.24 / _NOM_DIR_NORM
_NOM_DIR_Y = -0.57 / _NOM_DIR_NORM
_RAD_8_8 = 8.8 * _DEG2RAD
_RAD_18_0 = 18.0 * _DEG2RAD
_RAD_4_2 = 4.2 * _DEG2RAD
_RAD_2_8 = 2.8 * _DEG2RAD
_RAD_2_6 = 2.6 * _DEG2RAD
_RAD_1_8 = 1.8 * _DEG2RAD
_RAD_5_0 = 5.0 * _DEG2RAD
_RAD_1_1 = 1.1 * _DEG2RAD
_RAD_2_2 = 2.2 * _DEG2RAD
_RAD_1_6 = 1.6 * _DEG2RAD
_RAD_2_0 = 2.0 * _DEG2RAD
_RAD_0_38 = 0.38 * _DEG2RAD
_RAD_0_36 = 0.36 * _DEG2RAD
_RAD_0_32 = 0.32 * _DEG2RAD


def _cross3(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Fast 3D cross product avoiding NumPy's general-purpose axis-normalization overhead."""
    return np.array(
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ],
        dtype=float,
    )


def _quat_from_rotvec(rotvec: np.ndarray) -> np.ndarray:
    """Convert a 3D rotation vector (axis * angle) into unit quaternion (w, x, y, z)."""
    rx, ry, rz = float(rotvec[0]), float(rotvec[1]), float(rotvec[2])
    theta = math.sqrt(rx * rx + ry * ry + rz * rz)
    if theta < 1e-12:
        hx, hy, hz = 0.5 * rx, 0.5 * ry, 0.5 * rz
        inv = 1.0 / math.sqrt(1.0 + hx * hx + hy * hy + hz * hz)
        return np.array([inv, hx * inv, hy * inv, hz * inv], dtype=float)
    half_theta = 0.5 * theta
    s = math.sin(half_theta) / theta
    return np.array([math.cos(half_theta), rx * s, ry * s, rz * s], dtype=float)


def compute_trajectory_derivatives(targets: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Compute smoothed trajectory velocity and acceleration clipped around sharp cusps.

    Returns (vels [N, 3], accs [N, 3]).
    """
    pts = np.asarray(targets, dtype=float)
    n = len(pts)
    if n == 0:
        return np.zeros((0, 3), dtype=float), np.zeros((0, 3), dtype=float)
    if n == 1:
        return np.zeros((1, 3), dtype=float), np.zeros((1, 3), dtype=float)
    dt_safe = max(float(dt), 1e-6)
    if n == 2:
        v = (pts[1] - pts[0]) / dt_safe
        v_norm = float(np.linalg.norm(v))
        if v_norm > 0.75:
            v = v * (0.75 / v_norm)
        return np.vstack([v, v]), np.zeros((2, 3), dtype=float)

    v_raw = np.gradient(pts, dt_safe, axis=0)
    vels = gaussian_filter1d(v_raw, sigma=1.6, axis=0, mode="nearest")
    v_norms = np.linalg.norm(vels, axis=1, keepdims=True)
    vels = np.where(v_norms > 0.75, vels * (0.75 / np.maximum(v_norms, 1e-12)), vels)

    a_raw = np.gradient(vels, dt_safe, axis=0)
    accs = gaussian_filter1d(a_raw, sigma=2.2, axis=0, mode="nearest")
    a_norms = np.linalg.norm(accs, axis=1, keepdims=True)
    accs = np.where(a_norms > 10.0, accs * (10.0 / np.maximum(a_norms, 1e-12)), accs)
    return vels, accs


class HumanGripPostureModel:
    """Models natural human forearm sweep, velocity lead/drag tilt, liftoff pitch, and micro-tremor."""

    def __init__(self, paper_pos: np.ndarray, seed: int = 42):
        self.paper_pos = np.asarray(paper_pos, dtype=float).copy()
        px, py = float(self.paper_pos[0]), float(self.paper_pos[1])
        self.pivot_xy = np.array([px + 0.14, py - 0.20], dtype=float)

        v_tp_nom = self.pivot_xy - self.paper_pos[:2]
        self.nom_az = float(np.arctan2(v_tp_nom[1], v_tp_nom[0]))
        self.nom_reach = float(np.hypot(v_tp_nom[0], v_tp_nom[1]))

        rng = np.random.default_rng(seed)
        self._f_tremor = rng.uniform(7.1, 8.9, size=3)
        self._ph_tremor = rng.uniform(0.0, 2.0 * np.pi, size=4)
        self._sway_phase = rng.uniform(0.0, 2.0 * np.pi, size=3)

        self._q_filt: np.ndarray | None = None
        self._omega_filt = np.zeros(3, dtype=float)
        self._lift_blend = 1.0
        self._pause_blend = 0.0
        self._last_t: float | None = None
        self._rot_buf = np.zeros(9, dtype=float)
        self._q_tmp = np.zeros(4, dtype=float)
        self._e_local = np.zeros(3, dtype=float)

    def reset(self, tip_pos: np.ndarray, pen_down: bool = False) -> None:
        """Reset smooth posture filter state cleanly at start position."""
        self._q_filt = None
        self._omega_filt[:] = 0.0
        self._lift_blend = 0.0 if pen_down else 1.0
        self._pause_blend = 0.0
        self._last_t = None
        self.compute(tip_pos, np.zeros(3, dtype=float), pen_down, 0.0, 0.0, is_paused=False)

    def _raw_angles(
        self,
        tip_pos: np.ndarray,
        tip_vel: np.ndarray,
        pen_down: bool,
        target_force_n: float,
        t_sec: float,
    ) -> tuple[float, float, float]:
        vx_tp = float(self.pivot_xy[0]) - float(tip_pos[0])
        vy_tp = float(self.pivot_xy[1]) - float(tip_pos[1])
        reach = math.hypot(vx_tp, vy_tp)
        az_cur = math.atan2(vy_tp, vx_tp)
        diff_az = az_cur - self.nom_az
        d_az = math.atan2(math.sin(diff_az), math.cos(diff_az))

        # 1. Virtual right-handed forearm/wrist pivot azimuth & reach pitch sweep
        az_arm = _RAD_8_8 * math.tanh(d_az / _RAD_18_0)
        pitch_arm = _RAD_4_2 * math.tanh((reach - self.nom_reach) / 0.075)

        # 2. Stroke velocity lead/drag micro-tilt along and across barrel XY lean
        c_az, s_az = math.cos(az_arm), math.sin(az_arm)
        ub_x = c_az * _NOM_DIR_X - s_az * _NOM_DIR_Y
        ub_y = s_az * _NOM_DIR_X + c_az * _NOM_DIR_Y
        ur_x = -ub_y
        ur_y = ub_x

        v_scale = 1.0 if pen_down else 0.35
        vx = float(tip_vel[0]) * v_scale
        vy = float(tip_vel[1]) * v_scale
        v_along = vx * ub_x + vy * ub_y
        v_perp = vx * ur_x + vy * ur_y
        pitch_vel = _RAD_2_8 * math.tanh(v_along / 0.06)
        roll_vel = _RAD_2_6 * math.tanh(v_perp / 0.06)
        az_vel = _RAD_1_8 * math.tanh(v_perp / 0.08)

        # 3. Pen-up liftoff steeper tilt (+5 deg toward vertical = negative local-X rotation) & pause sway
        lift = self._lift_blend
        pitch_lift = -_RAD_5_0 * lift
        f_ratio = (target_force_n - 0.56) / 0.30
        if f_ratio < -1.0:
            f_ratio = -1.0
        elif f_ratio > 1.0:
            f_ratio = 1.0
        pitch_press = _RAD_1_1 * f_ratio * (1.0 - lift)

        pb = self._pause_blend
        if pb > 1e-9:
            sway_az = pb * _RAD_2_2 * math.sin(_TWO_PI * 0.55 * t_sec + float(self._sway_phase[0]))
            sway_pitch = pb * _RAD_1_6 * math.sin(_TWO_PI * 0.85 * t_sec + float(self._sway_phase[1]))
            sway_roll = pb * _RAD_2_0 * math.cos(_TWO_PI * 0.45 * t_sec + float(self._sway_phase[2]))
        else:
            sway_az = 0.0
            sway_pitch = 0.0
            sway_roll = 0.0

        # 4. Physiological 7-9 Hz micro-tremor (~0.35-0.45 deg)
        f0, f1, f2 = float(self._f_tremor[0]), float(self._f_tremor[1]), float(self._f_tremor[2])
        p0, p1, p2, p3 = (
            float(self._ph_tremor[0]),
            float(self._ph_tremor[1]),
            float(self._ph_tremor[2]),
            float(self._ph_tremor[3]),
        )
        t_2pi = _TWO_PI * t_sec
        tremor_pitch = _RAD_0_38 * (0.6 * math.sin(t_2pi * f0 + p0) + 0.4 * math.sin(t_2pi * f1 + p1))
        tremor_az = _RAD_0_36 * math.sin(t_2pi * f2 + p2)
        tremor_roll = _RAD_0_32 * math.cos(t_2pi * f1 + p3)

        az_total = az_arm + az_vel + sway_az + tremor_az
        pitch_total = pitch_arm + pitch_vel + pitch_lift + pitch_press + sway_pitch + tremor_pitch
        roll_total = roll_vel + sway_roll + tremor_roll
        return az_total, pitch_total, roll_total

    def compute(
        self,
        tip_pos: np.ndarray,
        tip_vel: np.ndarray,
        pen_down: bool,
        target_force_n: float,
        t_sec: float,
        is_paused: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return C1-smooth (quat_des [4], omega_des [3]) for the current writing state."""
        if self._last_t is None or t_sec <= self._last_t:
            dt_step = 0.002
        else:
            dt_step = t_sec - self._last_t
            if dt_step < 1e-4:
                dt_step = 1e-4
            elif dt_step > 0.05:
                dt_step = 0.05
        self._last_t = float(t_sec)

        lift_target = 0.0 if pen_down else 1.0
        self._lift_blend += (1.0 - math.exp(-dt_step / 0.032)) * (lift_target - self._lift_blend)
        pause_target = 1.0 if is_paused else 0.0
        self._pause_blend += (1.0 - math.exp(-dt_step / 0.070)) * (pause_target - self._pause_blend)

        az_tot, pitch_tot, roll_tot = self._raw_angles(tip_pos, tip_vel, pen_down, target_force_n, t_sec)
        q_raw = pen_nominal_quat(azimuth_rad=az_tot, pitch_delta_rad=pitch_tot, roll_rad=roll_tot)

        if self._q_filt is None:
            self._q_filt = q_raw.copy()
            self._omega_filt[:] = 0.0
            return self._q_filt.copy(), self._omega_filt.copy()

        qf = self._q_filt
        if (q_raw[0] * qf[0] + q_raw[1] * qf[1] + q_raw[2] * qf[2] + q_raw[3] * qf[3]) < 0.0:
            q_raw = -q_raw

        # Critically damped 2nd-order quaternion tracker (omega_n = 95 rad/s preserves 7-9 Hz tremor)
        mujoco.mju_subQuat(self._e_local, q_raw, qf)
        mujoco.mju_quat2Mat(self._rot_buf, qf)
        R_filt = self._rot_buf.reshape(3, 3)
        e_world = R_filt @ self._e_local

        wn = 95.0
        alpha_q = (wn * wn) * e_world - (2.0 * wn) * self._omega_filt
        w_new = self._omega_filt + alpha_q * dt_step
        self._omega_filt[0] = max(-4.0, min(4.0, float(w_new[0])))
        self._omega_filt[1] = max(-4.0, min(4.0, float(w_new[1])))
        self._omega_filt[2] = max(-4.0, min(4.0, float(w_new[2])))

        dq = _quat_from_rotvec(self._omega_filt * dt_step)
        mujoco.mju_mulQuat(self._q_tmp, dq, qf)
        qt = self._q_tmp
        norm = math.sqrt(float(qt[0] * qt[0] + qt[1] * qt[1] + qt[2] * qt[2] + qt[3] * qt[3]))
        inv = 1.0 / max(norm, 1e-12)
        if qt[0] < 0.0:
            inv = -inv
        self._q_filt = qt * inv

        return self._q_filt.copy(), self._omega_filt.copy()


class HumanPenImpedanceController:
    """Pure 6-DOF physical wrench impedance & contact-force controller for the arm-free pen."""

    def __init__(
        self,
        model: mujoco.MjModel,
        paper_pos: np.ndarray,
        nib_radius: float = NIB_RADIUS,
        seed: int = 42,
    ):
        self.model = model
        self.paper_pos = np.asarray(paper_pos, dtype=float).copy()
        self.nib_radius = float(nib_radius)

        self.s_pen_tip = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "pen_tip_site")
        self.nib_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "pen_nib")
        self.paper_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "paper_geom")
        self.pen_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pen")

        pen_jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "pen_free")
        self.pen_qadr = int(model.jnt_qposadr[pen_jnt_id])
        self.pen_vadr = int(model.jnt_dofadr[pen_jnt_id])

        self.paper_z = float(model.geom_pos[self.paper_geom_id, 2] + model.geom_size[self.paper_geom_id, 2])
        self.mass = float(model.body_mass[self.pen_body_id])
        self.inertia_local = np.diag(model.body_inertia[self.pen_body_id].astype(float))
        self.gravity = model.opt.gravity.astype(float).copy()

        self.posture_model = HumanGripPostureModel(self.paper_pos, seed=seed)

        self.xy_int = np.zeros(2, dtype=float)
        self.z_int = 0.0
        self.fn_int = 0.0
        self.fn_filt = 0.0
        self.fc_xy_filt = np.zeros(2, dtype=float)
        self.prev_omega_des = np.zeros(3, dtype=float)
        self.was_pen_down = False
        self.contact_ramp = 0.0
        self.cf_buf = np.zeros(6, dtype=float)
        self._e_local = np.zeros(3, dtype=float)

    def reset_pen_pose(self, data: mujoco.MjData, start_tip_target: np.ndarray) -> None:
        """Place pen cleanly above start_tip_target with zero velocity and reset integrators."""
        tgt = np.asarray(start_tip_target, dtype=float)
        self.posture_model.reset(tgt, pen_down=False)
        quat0, _ = self.posture_model.compute(tgt, np.zeros(3, dtype=float), False, 0.0, 0.0, is_paused=False)

        z_safe = max(float(tgt[2]), self.paper_z + self.nib_radius + 0.001)
        data.qpos[self.pen_qadr : self.pen_qadr + 3] = np.array([tgt[0], tgt[1], z_safe], dtype=float)
        data.qpos[self.pen_qadr + 3 : self.pen_qadr + 7] = quat0
        data.qvel[self.pen_vadr : self.pen_vadr + 6] = 0.0
        data.xfrc_applied[self.pen_body_id] = 0.0

        self.xy_int[:] = 0.0
        self.z_int = 0.0
        self.fn_int = 0.0
        self.fn_filt = 0.0
        self.fc_xy_filt[:] = 0.0
        self.prev_omega_des[:] = 0.0
        self.was_pen_down = False
        self.contact_ramp = 0.0

        mujoco.mj_forward(self.model, data)

    def get_nib_contact(self, data: mujoco.MjData) -> tuple[bool, np.ndarray, float]:
        """Return (is_touching, contact_pos_world, normal_force_N) from MuJoCo contacts."""
        for ci in range(data.ncon):
            con = data.contact[ci]
            if {con.geom1, con.geom2} == {self.nib_geom_id, self.paper_geom_id}:
                self.cf_buf[:] = 0.0
                mujoco.mj_contactForce(self.model, data, ci, self.cf_buf)
                fn = abs(float(self.cf_buf[0]))
                return True, con.pos.copy(), fn
        return False, np.zeros(3, dtype=float), 0.0

    def _get_nib_contact_wrench(self, data: mujoco.MjData) -> tuple[bool, np.ndarray, float, np.ndarray]:
        """Return (touching, contact_pos_world, normal_force_N, world_force_on_nib)."""
        for ci in range(data.ncon):
            con = data.contact[ci]
            if {con.geom1, con.geom2} == {self.nib_geom_id, self.paper_geom_id}:
                self.cf_buf[:] = 0.0
                mujoco.mj_contactForce(self.model, data, ci, self.cf_buf)
                R_con = con.frame.reshape(3, 3)
                f_world_on_g2 = R_con.T @ self.cf_buf[:3]
                f_on_nib = -f_world_on_g2 if con.geom1 == self.nib_geom_id else f_world_on_g2
                return True, con.pos.copy(), abs(float(self.cf_buf[0])), f_on_nib
        return False, np.zeros(3, dtype=float), 0.0, np.zeros(3, dtype=float)

    def step_control(
        self,
        data: mujoco.MjData,
        tip_target: np.ndarray,
        pen_down: bool,
        target_force_n: float = 0.56,
        tip_vel_ff: np.ndarray | None = None,
        tip_acc_ff: np.ndarray | None = None,
        t_sec: float = 0.0,
        is_paused: bool = False,
    ) -> None:
        """Compute and apply 6-DOF physical wrench at pen COM via data.xfrc_applied."""
        dt = float(self.model.opt.timestep)
        # Keep xpos/xipos/ximat/site_xpos synced to current qpos without mutating contact buffers
        mujoco.mj_kinematics(self.model, data)
        mujoco.mj_comPos(self.model, data)

        x_nib = data.site_xpos[self.s_pen_tip].copy()
        x_com = data.xipos[self.pen_body_id].copy()
        r_nib = x_nib - x_com

        R_body = data.xmat[self.pen_body_id].reshape(3, 3).copy()
        R_iner = data.ximat[self.pen_body_id].reshape(3, 3).copy()

        v_nib = data.qvel[self.pen_vadr : self.pen_vadr + 3].copy()
        omega = R_body @ data.qvel[self.pen_vadr + 3 : self.pen_vadr + 6]
        q_cur = data.qpos[self.pen_qadr + 3 : self.pen_qadr + 7].copy()

        touching, cpos, fn_meas, f_c_world = self._get_nib_contact_wrench(data)
        self.fn_filt = 0.65 * self.fn_filt + 0.35 * (fn_meas if touching else 0.0)
        self.fc_xy_filt = 0.65 * self.fc_xy_filt + 0.35 * (f_c_world[:2] if touching else np.zeros(2, dtype=float))

        v_posture = tip_vel_ff if tip_vel_ff is not None else v_nib
        quat_des, omega_des = self.posture_model.compute(
            tip_pos=x_nib,
            tip_vel=v_posture,
            pen_down=pen_down,
            target_force_n=target_force_n,
            t_sec=t_sec,
            is_paused=is_paused,
        )
        inv_dt = 1.0 / dt
        alpha_ff = np.array(
            [
                max(-40.0, min(40.0, float(omega_des[0] - self.prev_omega_des[0]) * inv_dt)),
                max(-40.0, min(40.0, float(omega_des[1] - self.prev_omega_des[1]) * inv_dt)),
                max(-40.0, min(40.0, float(omega_des[2] - self.prev_omega_des[2]) * inv_dt)),
            ],
            dtype=float,
        )
        self.prev_omega_des = omega_des.copy()

        mujoco.mju_subQuat(self._e_local, quat_des, q_cur)
        e_rot = R_body @ self._e_local
        alpha_des = alpha_ff + 2600.0 * e_rot + 102.0 * (omega_des - omega)

        # XY trajectory tracking impedance + feedforward
        tgt = tip_target
        v_des = tip_vel_ff if tip_vel_ff is not None else np.zeros(3, dtype=float)
        a_ff = tip_acc_ff if tip_acc_ff is not None else np.zeros(3, dtype=float)

        e_xy = tgt[:2] - x_nib[:2]
        ev_xy = v_des[:2] - v_nib[:2]
        if pen_down:
            self.xy_int[0] = max(-0.0025, min(0.0025, float(self.xy_int[0] + e_xy[0] * dt)))
            self.xy_int[1] = max(-0.0025, min(0.0025, float(self.xy_int[1] + e_xy[1] * dt)))
        else:
            self.xy_int *= 0.90
        a_xy_des = a_ff[:2] + 6400.0 * e_xy + 160.0 * ev_xy + 24000.0 * self.xy_int

        # Compliant Z impedance & closed-loop downward writing pressure
        fn_cmd = 0.0
        if pen_down:
            z_kiss = float(tgt[2]) + self.nib_radius
            near_paper = float(x_nib[2]) <= (self.paper_z + self.nib_radius + 0.00014)
            if touching or near_paper:
                a_z_des = float(a_ff[2]) + 3200.0 * (z_kiss - float(x_nib[2])) + 115.0 * (float(v_des[2]) - float(v_nib[2]))
                self.contact_ramp = min(1.0, max(0.70, self.contact_ramp + dt / 0.008))
                if touching:
                    self.fn_int = max(-0.35, min(0.35, self.fn_int + 12.0 * dt * (float(target_force_n) - fn_meas)))
                    fn_trim = 0.25 * (float(target_force_n) - self.fn_filt) + self.fn_int
                else:
                    fn_trim = self.fn_int
                fn_cmd = max(0.08, float(target_force_n) * self.contact_ramp + fn_trim)
            else:
                # Smooth brisk approach during initial ~0.45 mm descent before touching paper
                z_approach = z_kiss - 0.00018
                a_z_des = float(a_ff[2]) + 9500.0 * (z_approach - float(x_nib[2])) + 195.0 * (v_des[2] - float(v_nib[2]))
        else:
            # Clear Z & force integrators immediately on liftoff for ~0% hover grazing
            self.z_int = 0.0
            self.fn_int = 0.0
            self.contact_ramp = 0.0
            z_hover = max(float(tgt[2]) + self.nib_radius, self.paper_z + self.nib_radius + 0.00045)
            a_z_des = float(a_ff[2]) + 10000.0 * (z_hover - float(x_nib[2])) + 200.0 * (v_des[2] - float(v_nib[2]))

        self.was_pen_down = bool(pen_down)

        # Map nib kinematics to COM linear force and rotational torque
        a_nib_des = np.array([a_xy_des[0], a_xy_des[1], a_z_des], dtype=float)
        a_com_des = a_nib_des - _cross3(alpha_des, r_nib) - _cross3(omega, _cross3(omega, r_nib))

        I_world = R_iner @ self.inertia_local @ R_iner.T
        F_com = self.mass * (a_com_des - self.gravity)
        tau_com = I_world @ alpha_des + _cross3(omega, I_world @ omega)

        if pen_down and fn_cmd > 0.0:
            # Apply downward pressure & friction cancellation AT the nib so lever-arm torque cancels instantly
            F_nib_press = np.array([-self.fc_xy_filt[0], -self.fc_xy_filt[1], -fn_cmd], dtype=float)
            F_com += F_nib_press
            r_c = (cpos - x_com) if touching else r_nib
            tau_com += _cross3(r_c, F_nib_press)

        data.xfrc_applied[self.pen_body_id, :3] = F_com
        data.xfrc_applied[self.pen_body_id, 3:] = tau_com
