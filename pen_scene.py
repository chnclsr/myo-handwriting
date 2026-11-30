"""Standalone arm-free MuJoCo scene for autonomous 6-DOF human-like pen handwriting."""

import math
import numpy as np
import mujoco

NIB_RADIUS = 0.0012
PAPER_DEFAULT_POS = (0.10, -0.42, 1.00)
PAPER_DEFAULT_HALF = (0.148, 0.105)  # Landscape A4: 296 mm x 210 mm
PEN_GRIP_Z = 0.036


def _normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm < 1e-12:
        return vec.copy()
    return vec / norm


def _camera_lookat_xyaxes(
    pos: tuple[float, float, float],
    target: tuple[float, float, float],
) -> str:
    """Compute orthonormal MuJoCo camera xyaxes string looking from pos toward target."""
    fwd = _normalize(np.asarray(target, dtype=float) - np.asarray(pos, dtype=float))
    up = np.array([0.0, 0.0, 1.0], dtype=float)
    if abs(float(np.dot(fwd, up))) > 0.999:
        up = np.array([0.0, 1.0, 0.0], dtype=float)
    x_ax = _normalize(np.cross(fwd, up))
    y_ax = _normalize(np.cross(x_ax, fwd))
    return (
        f"{x_ax[0]:.6f} {x_ax[1]:.6f} {x_ax[2]:.6f} "
        f"{y_ax[0]:.6f} {y_ax[1]:.6f} {y_ax[2]:.6f}"
    )


def _rot_x(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=float)


def _rot_z(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


_PEN_Z_AXIS = _normalize(np.array([0.24, -0.57, 0.785], dtype=float))
_PEN_UP_REF = np.array([0.0, 0.35, 0.94], dtype=float)
_PEN_Y_AXIS = _normalize(_PEN_UP_REF - float(np.dot(_PEN_UP_REF, _PEN_Z_AXIS)) * _PEN_Z_AXIS)
_PEN_X_AXIS = _normalize(np.cross(_PEN_Y_AXIS, _PEN_Z_AXIS))
_PEN_R0 = np.column_stack([_PEN_X_AXIS, _PEN_Y_AXIS, _PEN_Z_AXIS])
_PEN_Q0 = np.zeros(4, dtype=float)
mujoco.mju_mat2Quat(_PEN_Q0, np.ascontiguousarray(_PEN_R0.reshape(-1)))
_PEN_Q0 = _normalize(_PEN_Q0)


def _qmul(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def pen_nominal_quat(
    azimuth_rad: float = 0.0,
    pitch_delta_rad: float = 0.0,
    roll_rad: float = 0.0,
) -> np.ndarray:
    """Return unit MuJoCo quaternion (w, x, y, z) for natural right-handed pen lean.

    At (0, 0, 0) this matches scene_builder.pen_writing_quat() exactly.
    Applies world-Z azimuth, local-X barrel pitch delta, and local-Z axial roll.
    """
    ha = 0.5 * azimuth_rad
    hp = 0.5 * pitch_delta_rad
    hr = 0.5 * roll_rad
    qz = (math.cos(ha), 0.0, 0.0, math.sin(ha))
    q0 = (float(_PEN_Q0[0]), float(_PEN_Q0[1]), float(_PEN_Q0[2]), float(_PEN_Q0[3]))
    qx = (math.cos(hp), math.sin(hp), 0.0, 0.0)
    qr = (math.cos(hr), 0.0, 0.0, math.sin(hr))
    qw, qxi, qyi, qzi = _qmul(_qmul(_qmul(qz, q0), qx), qr)
    inv = 1.0 / max(math.sqrt(qw * qw + qxi * qxi + qyi * qyi + qzi * qzi), 1e-12)
    return np.array([qw * inv, qxi * inv, qyi * inv, qzi * inv], dtype=float)


def build_pen_only_xml(
    paper_pos: tuple[float, float, float] = PAPER_DEFAULT_POS,
    paper_size: tuple[float, float] = PAPER_DEFAULT_HALF,
) -> str:
    """Generate standalone arm-free MJCF XML with A4 desk scene and multi-part 3D pen."""
    px, py, pz = paper_pos
    sx, sy = paper_size
    pq = pen_nominal_quat()
    pq_str = f"{pq[0]:.6f} {pq[1]:.6f} {pq[2]:.6f} {pq[3]:.6f}"

    # Camera framing: reader_cam shows full A4 sheet cleanly inside margins + crisp 3D pen lean & shadow
    reader_pos = (px - 0.068, py - 0.285, pz + 0.312)
    reader_xyaxes = _camera_lookat_xyaxes(reader_pos, (px + 0.002, py - 0.009, pz + 0.010))

    left_q_pos = (px - 0.21, py - 0.32, pz + 0.37)
    left_q_xyaxes = _camera_lookat_xyaxes(left_q_pos, (px + 0.012, py - 0.016, pz + 0.010))

    closeup_pos = (px - 0.068, py - 0.145, pz + 0.118)
    closeup_xyaxes = _camera_lookat_xyaxes(closeup_pos, (px + 0.008, py - 0.010, pz + 0.032))

    follow_pos = (px - 0.078, py - 0.195, pz + 0.185)
    follow_xyaxes = _camera_lookat_xyaxes(follow_pos, (px + 0.006, py - 0.010, pz + 0.042))

    # Smooth lathe-turned metallic cone from nib radius (1.2 mm) at z=0.8 mm to 4.5 mm at z=21.5 mm
    cone_slices = []
    n_cone = 18
    z0, z1 = 0.0008, 0.0215
    r0, r1 = 0.00122, 0.00450
    for idx in range(n_cone):
        u0 = idx / n_cone
        u1 = (idx + 1) / n_cone
        za = z0 + u0 * (z1 - z0)
        zb = z0 + u1 * (z1 - z0)
        rmid = r0 + 0.5 * (u0 + u1) * (r1 - r0)
        cone_slices.append(
            f'      <geom name="pen_cone_{idx}" type="cylinder" fromto="0 0 {za:.5f} 0 0 {zb:.5f}" '
            f'size="{rmid:.5f}" material="pen_tip_mat" contype="0" conaffinity="0"/>'
        )
    cone_xml = "\n".join(cone_slices)

    return f"""<mujoco model="pen_only_handwriting">
  <visual>
    <global offwidth="1280" offheight="720"/>
    <quality shadowsize="2048"/>
    <map znear="0.01" zfar="10" shadowclip="0.85"/>
  </visual>

  <option timestep="0.002" integrator="implicitfast"/>

  <statistic center="{px:.4f} {py:.4f} {pz + 0.03:.4f}" extent="0.65"/>

  <asset>
    <texture name="desk_tex" type="2d" builtin="flat" rgb1="0.23 0.17 0.12" width="128" height="128"/>
    <material name="desk_mat" texture="desk_tex" roughness="0.72" specular="0.12"/>
    <texture name="paper_tex" type="2d" builtin="flat" rgb1="0.97 0.96 0.93" width="1480" height="1050"/>
    <material name="paper_mat" texture="paper_tex" roughness="0.90" specular="0.02"/>
    <material name="pen_tip_mat" rgba="0.82 0.84 0.88 1" roughness="0.18" specular="0.95" shininess="0.85"/>
    <material name="pen_grip_mat" rgba="0.10 0.11 0.14 1" roughness="0.74" specular="0.14"/>
    <material name="pen_trim_mat" rgba="0.88 0.90 0.93 1" roughness="0.15" specular="0.95" shininess="0.90"/>
    <material name="pen_barrel_mat" rgba="0.08 0.17 0.42 1" roughness="0.25" specular="0.58" shininess="0.62"/>
    <material name="pen_clip_mat" rgba="0.85 0.88 0.92 1" roughness="0.14" specular="0.95" shininess="0.92"/>
  </asset>

  <worldbody>
    <!-- Studio key light casting crisp realistic shadow onto A4 sheet + soft fill (balanced exposure) -->
    <light name="key_light" directional="false" pos="{px - 0.32:.4f} {py + 0.28:.4f} {pz + 1.05:.4f}"
           dir="0.28 -0.24 -0.93" diffuse="0.72 0.71 0.68" specular="0.24 0.24 0.24" castshadow="true"/>
    <light name="fill_light" directional="false" pos="{px + 0.35:.4f} {py - 0.45:.4f} {pz + 0.85:.4f}"
           dir="-0.25 0.20 -1.0" diffuse="0.28 0.29 0.33" specular="0.06 0.06 0.06" castshadow="false"/>

    <!-- Desk & Writing Cameras -->
    <camera name="reader_cam" pos="{reader_pos[0]:.6f} {reader_pos[1]:.6f} {reader_pos[2]:.6f}" xyaxes="{reader_xyaxes}" fovy="38"/>
    <camera name="writing_cam" pos="{px - 0.01:.6f} {py - 0.32:.6f} {pz + 0.36:.6f}" xyaxes="1 0 0 0 0.72 0.69" fovy="40"/>
    <camera name="top_cam" pos="{px:.6f} {py:.6f} {pz + 0.40:.6f}" xyaxes="1 0 0 0 1 0" fovy="36"/>
    <camera name="left_quarter_cam" pos="{left_q_pos[0]:.6f} {left_q_pos[1]:.6f} {left_q_pos[2]:.6f}" xyaxes="{left_q_xyaxes}" fovy="40"/>
    <camera name="closeup_cam" pos="{closeup_pos[0]:.6f} {closeup_pos[1]:.6f} {closeup_pos[2]:.6f}" xyaxes="{closeup_xyaxes}" fovy="34"/>
    <camera name="follow_cam" pos="{follow_pos[0]:.6f} {follow_pos[1]:.6f} {follow_pos[2]:.6f}" xyaxes="{follow_xyaxes}" fovy="36"/>

    <!-- Desk & Solid 20 mm Compliant A4 Paper Pad (top surface at z = pz) -->
    <geom name="desk_geom" type="box" pos="{px:.6f} {py:.6f} {pz - 0.042:.6f}" size="0.85 0.70 0.02"
          material="desk_mat" contype="2" conaffinity="2"/>
    <geom name="paper_geom" type="box" pos="{px:.6f} {py:.6f} {pz - 0.010:.6f}" size="{sx:.6f} {sy:.6f} 0.010"
          material="paper_mat" friction="0.03 0.002 0.0001" solref="0.028 1.35" solimp="0.80 0.92 0.002"
          contype="2" conaffinity="2"/>
    <site name="paper_origin" pos="{px:.6f} {py:.6f} {pz:.6f}" size="0.003" rgba="0 0 1 0" group="3"/>

    <!-- 3D Physical Pen: spherical nib centered at local (0,0,0), barrel along +Z -->
    <body name="pen" pos="{px:.6f} {py:.6f} {pz + 0.01:.6f}" quat="{pq_str}">
      <freejoint name="pen_free"/>
      <inertial pos="0 0 0.065" mass="0.018" diaginertia="5e-5 5e-5 1e-5"/>
      <geom name="pen_nib" type="sphere" pos="0 0 0" size="{NIB_RADIUS}" material="pen_tip_mat"
            friction="0.03 0.002 0.0001" solref="0.028 1.35" solimp="0.80 0.92 0.002" contype="2" conaffinity="2"/>
{cone_xml}
      <geom name="pen_collar_ring" type="cylinder" fromto="0 0 0.0215 0 0 0.0235" size="0.0046"
            material="pen_trim_mat" contype="0" conaffinity="0"/>
      <geom name="pen_grip_zone" type="cylinder" fromto="0 0 0.0235 0 0 0.0600" size="0.00475"
            material="pen_grip_mat" contype="0" conaffinity="0"/>
      <geom name="pen_trim_ring" type="cylinder" fromto="0 0 0.0600 0 0 0.0645" size="0.00495"
            material="pen_trim_mat" contype="0" conaffinity="0"/>
      <geom name="pen_barrel" type="cylinder" fromto="0 0 0.0645 0 0 0.1410" size="0.00480"
            material="pen_barrel_mat" contype="0" conaffinity="0"/>
      <geom name="pen_tail_ring" type="cylinder" fromto="0 0 0.1410 0 0 0.1432" size="0.00480"
            material="pen_trim_mat" contype="0" conaffinity="0"/>
      <geom name="pen_end_cap" type="capsule" fromto="0 0 0.1432 0 0 0.1462" size="0.00440"
            material="pen_barrel_mat" contype="0" conaffinity="0"/>
      <geom name="pen_finial" type="sphere" pos="0 0 0.1502" size="0.0024"
            material="pen_trim_mat" contype="0" conaffinity="0"/>
      <geom name="pen_clip_mount" type="box" pos="0 0.0054 0.137" size="0.0012 0.0016 0.0022"
            material="pen_clip_mat" contype="0" conaffinity="0"/>
      <geom name="pen_clip_spine" type="capsule" fromto="0 0.0066 0.137 0 0.0062 0.097" size="0.0010"
            material="pen_clip_mat" contype="0" conaffinity="0"/>
      <geom name="pen_clip_tip" type="sphere" pos="0 0.0058 0.096" size="0.0013"
            material="pen_clip_mat" contype="0" conaffinity="0"/>
      <site name="pen_tip_site" pos="0 0 0" size="0.0015" rgba="1 0 0 0" group="3"/>
      <site name="pen_grip_site" pos="0 0 {PEN_GRIP_Z}" size="0.0025" rgba="0.2 0.8 0.2 0" group="3"/>
    </body>
  </worldbody>

  <sensor>
    <touch name="nib_touch" site="pen_tip_site"/>
  </sensor>
</mujoco>"""


def prepare_pen_model(model: mujoco.MjModel) -> None:
    """Verify pen freejoint and keep exact rigid-body inertia without artificial damping."""
    pen_jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "pen_free")
    if pen_jnt_id < 0:
        raise ValueError("Model does not contain expected freejoint 'pen_free'.")
    pen_vadr = int(model.jnt_dofadr[pen_jnt_id])
    model.dof_armature[pen_vadr : pen_vadr + 6] = 0.0
    model.dof_damping[pen_vadr : pen_vadr + 6] = 0.0


if __name__ == "__main__":
    xml = build_pen_only_xml()
    m = mujoco.MjModel.from_xml_string(xml)
    prepare_pen_model(m)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    print(f"Compiled pen-only scene: nq={m.nq}, nv={m.nv}, nbody={m.nbody}, ncam={m.ncam}")
