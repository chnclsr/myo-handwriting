"""Build a MuJoCo handwriting scene around MyoSuite's 38-DoF MyoArm + MyoHand model.

Includes MyoSuite's full musculoskeletal tendon visualization (myoarm_r_tendon.xml),
seated right-handed writer geometry (arm entering from bottom-right facing +Y),
4-point anatomical tripod+web pen grip, and compliant notebook paper contact.
"""

import os
import xml.etree.ElementTree as ET
import numpy as np
import mujoco
import myo_sim

NIB_RADIUS = 0.0012
PAPER_DEFAULT_POS = (0.10, -0.42, 1.00)
PAPER_DEFAULT_HALF = (0.148, 0.105)  # Landscape A4: 296 mm x 210 mm
PEN_GRIP_LOCAL: dict[str, tuple[float, float, float]] = {
    "thumb_tip": (-0.0029, 0.0020, 0.0344),
    "index_tip": (0.0037, 0.0045, 0.0293),
    "middle_tip": (-0.0009, -0.0066, 0.0323),
    "hand_web": (0.0000, 0.0000, 0.1064),
}


def get_myo_sim_dir() -> str:
    return os.path.dirname(myo_sim.__file__).replace("\\", "/")


def _camera_lookat_xyaxes(
    pos: tuple[float, float, float],
    target: tuple[float, float, float],
) -> str:
    """Compute orthonormal MuJoCo camera xyaxes string looking from pos toward target."""
    fwd = np.asarray(target, dtype=float) - np.asarray(pos, dtype=float)
    fwd /= np.linalg.norm(fwd)
    up = np.array([0.0, 0.0, 1.0], dtype=float)
    x_ax = np.cross(fwd, up)
    x_ax /= np.linalg.norm(x_ax)
    y_ax = np.cross(x_ax, fwd)
    y_ax /= np.linalg.norm(y_ax)
    return (
        f"{x_ax[0]:.6f} {x_ax[1]:.6f} {x_ax[2]:.6f} "
        f"{y_ax[0]:.6f} {y_ax[1]:.6f} {y_ax[2]:.6f}"
    )


def pen_writing_quat() -> np.ndarray:
    """Return quaternion (w, x, y, z) so pen +Z barrel leans back into right thumb-index web (-X, -Y, +Z)."""
    z_axis = np.array([-0.3664, -0.6078, 0.7045], dtype=float)
    z_axis /= np.linalg.norm(z_axis)
    up_ref = np.array([0.0, 0.35, 0.94], dtype=float)
    y_axis = up_ref - np.dot(up_ref, z_axis) * z_axis
    y_axis /= np.linalg.norm(y_axis)
    x_axis = np.cross(y_axis, z_axis)
    x_axis /= np.linalg.norm(x_axis)
    R = np.column_stack([x_axis, y_axis, z_axis]).reshape(-1)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, R)
    return quat


def build_handwriting_xml(
    paper_pos: tuple[float, float, float] = PAPER_DEFAULT_POS,
    paper_size: tuple[float, float] = PAPER_DEFAULT_HALF,
) -> str:
    """Generate MJCF XML for the MyoArm+MyoHand handwriting simulation."""
    ms = get_myo_sim_dir()

    with open(os.path.join(ms, "models/arm/assets/myoarm_r_assets.xml"), "r", encoding="utf-8") as f:
        assets_xml = f.read()
    assets_xml = assets_xml.replace('meshdir=".."', f'meshdir="{ms}/models"')
    assets_xml = assets_xml.replace('texturedir=".."', f'texturedir="{ms}/models"')
    assets_inner = assets_xml[assets_xml.find(">") + 1 : assets_xml.rfind("</mujocoinclude>")]

    with open(os.path.join(ms, "models/arm/assets/myoarm_r_chain.xml"), "r", encoding="utf-8") as f:
        chain_inner = f.read()
    if "<mujocoinclude" in chain_inner:
        chain_inner = chain_inner[chain_inner.find(">") + 1 : chain_inner.rfind("</mujocoinclude>")]

    with open(os.path.join(ms, "models/arm/assets/myoarm_r_tendon.xml"), "r", encoding="utf-8") as f:
        tendon_inner = f.read()
    if "<mujocoinclude" in tendon_inner:
        tendon_inner = tendon_inner[tendon_inner.find(">") + 1 : tendon_inner.rfind("</mujocoinclude>")]

    # Keep all arm+hand tendons whose referenced sites and geoms exist in chain_inner
    chain_root = ET.fromstring(f"<root>{chain_inner}</root>")
    valid_sites = {s.attrib["name"] for s in chain_root.findall(".//site") if "name" in s.attrib}
    valid_geoms = {g.attrib["name"] for g in chain_root.findall(".//geom") if "name" in g.attrib}
    tendon_root = ET.fromstring(f"<root>{tendon_inner}</root>")
    tendon_elem = tendon_root.find("tendon")
    if tendon_elem is not None:
        for sp in list(tendon_elem):
            ok = True
            for child in sp:
                if "site" in child.attrib and child.attrib["site"] not in valid_sites:
                    ok = False
                if "sidesite" in child.attrib and child.attrib["sidesite"] not in valid_sites:
                    ok = False
                if "geom" in child.attrib and child.attrib["geom"] not in valid_geoms:
                    ok = False
            if not ok:
                tendon_elem.remove(sp)
            else:
                sp.attrib.pop("springlength", None)
                sp.attrib.pop("stiffness", None)
                sp.attrib["width"] = "0.0012"
    tendon_clean = "\n".join(ET.tostring(child, encoding="unicode") for child in tendon_root)

    # Inject anatomical fingertip + web-space sites onto distal phalanges / metacarpal
    site_injections = {
        'body name="distal_thumb_r"': '<site name="thumb_tip" pos="0.004 -0.022 -0.004" size="0.003" rgba="1 0.2 0.2 0" group="3"/>',
        'body name="distph2_r"': '<site name="index_tip" pos="0.002 -0.018 -0.004" size="0.003" rgba="0.2 1 0.2 0" group="3"/>',
        'body name="distph3_r"': '<site name="middle_tip" pos="0.002 -0.016 -0.004" size="0.003" rgba="0.2 0.6 1 0" group="3"/>',
        'body name="secondmc_r"': '<site name="hand_web" pos="0.014 -0.010 0.002" size="0.004" rgba="1 1 0 0" group="3"/>',
        'body name="lunate_r"': '<site name="wrist_site" pos="0 0 0" size="0.004" rgba="1 1 0 0" group="3"/>',
    }
    for marker, site_xml in site_injections.items():
        idx = chain_inner.find(marker)
        if idx != -1:
            gt = chain_inner.find(">", idx)
            chain_inner = chain_inner[: gt + 1] + "\n" + site_xml + chain_inner[gt + 1 :]

    # Add implicit joint-impedance (<position>) actuators ONLY on the 27 independent DOFs
    constrained_prefixes = ("sternoclavicular", "unrotscap", "acromioclavicular", "unrothum", "shoulder1_r2")
    act_lines = []
    root_chain = ET.fromstring(f"<root>{chain_inner}</root>")
    for j in root_chain.findall(".//joint"):
        jn = j.attrib.get("name", "")
        if not jn or any(jn.startswith(p) for p in constrained_prefixes):
            continue
        rng = j.attrib.get("range", "-3.14 3.14")
        if any(k in jn for k in ("elv", "shoulder")):
            kp, kv = 1600.0, 105.0
        elif "elbow" in jn:
            kp, kv = 700.0, 48.0
        elif any(k in jn for k in ("pro_sup", "deviation", "flexion_r")):
            kp, kv = 260.0, 18.0
        else:
            kp, kv = 90.0, 6.5
        act_lines.append(
            f'    <position name="act_{jn}" joint="{jn}" kp="{kp}" kv="{kv}" ctrllimited="true" ctrlrange="{rng}"/>'
        )
    actuators_xml = "\n".join(act_lines)

    px, py, pz = paper_pos
    sx, sy = paper_size
    pq = pen_writing_quat()
    pq_str = f"{pq[0]:.6f} {pq[1]:.6f} {pq[2]:.6f} {pq[3]:.6f}"

    left_q_pos = (px - 0.23, py - 0.36, pz + 0.41)
    left_q_xyaxes = _camera_lookat_xyaxes(left_q_pos, (px + 0.015, py - 0.020, pz + 0.010))
    over_sh_pos = (px - 0.14, py - 0.24, pz + 0.44)
    over_sh_xyaxes = _camera_lookat_xyaxes(over_sh_pos, (px + 0.015, py - 0.01, pz + 0.005))

    gt_s = " ".join(f"{v:.4f}" for v in PEN_GRIP_LOCAL["thumb_tip"])
    gi_s = " ".join(f"{v:.4f}" for v in PEN_GRIP_LOCAL["index_tip"])
    gm_s = " ".join(f"{v:.4f}" for v in PEN_GRIP_LOCAL["middle_tip"])
    gw_s = " ".join(f"{v:.4f}" for v in PEN_GRIP_LOCAL["hand_web"])

    return f"""<mujoco model="myoarm_handwriting">
  {assets_inner}

  <visual>
    <global offwidth="1280" offheight="720"/>
    <quality shadowsize="2048"/>
    <map znear="0.01" zfar="10"/>
  </visual>

  <option timestep="0.002" integrator="implicitfast"/>

  <asset>
    <texture name="desk_tex" type="2d" builtin="flat" rgb1="0.22 0.17 0.13" width="128" height="128"/>
    <material name="desk_mat" texture="desk_tex" roughness="0.7" specular="0.1"/>
    <texture name="paper_tex" type="2d" builtin="flat" rgb1="0.97 0.96 0.93" width="1480" height="1050"/>
    <material name="paper_mat" texture="paper_tex" roughness="0.9" specular="0.02"/>
    <material name="pen_barrel_mat" rgba="0.12 0.22 0.55 1" roughness="0.3" specular="0.5"/>
    <material name="pen_grip_mat" rgba="0.10 0.12 0.16 1" roughness="0.6" specular="0.2"/>
    <material name="pen_tip_mat" rgba="0.78 0.80 0.84 1" roughness="0.2" specular="0.9"/>
  </asset>

  <worldbody>
    <light pos="0.05 -0.25 1.75" dir="0.05 -0.10 -1" diffuse="0.95 0.94 0.90" specular="0.25 0.25 0.25" castshadow="true"/>
    <light pos="0.45 -0.75 1.55" dir="-0.25 0.20 -1" diffuse="0.40 0.40 0.45" specular="0.08 0.08 0.08" castshadow="false"/>

    <!-- Reader/student perspective camera looking down at the desk -->
    <camera name="writing_cam" pos="{px - 0.01} {py - 0.32} {pz + 0.36}" xyaxes="1 0 0 0 0.72 0.69" fovy="40"/>
    <camera name="left_quarter_cam" pos="{left_q_pos[0]:.6f} {left_q_pos[1]:.6f} {left_q_pos[2]:.6f}" xyaxes="{left_q_xyaxes}" fovy="40"/>
    <camera name="over_shoulder_cam" pos="{over_sh_pos[0]:.6f} {over_sh_pos[1]:.6f} {over_sh_pos[2]:.6f}" xyaxes="{over_sh_xyaxes}" fovy="38"/>
    <camera name="grip_cam" pos="{px - 0.18} {py - 0.12} {pz + 0.14}" xyaxes="0.55 -0.83 0 0.45 0.30 0.84" fovy="38"/>
    <camera name="top_cam" pos="{px} {py} {pz + 0.46}" xyaxes="1 0 0 0 1 0" fovy="42"/>

    <!-- Desk & Solid 20mm Compliant Notebook Paper Pad (top surface at z = pz) -->
    <geom name="desk_geom" type="box" pos="{px} {py} {pz - 0.042}" size="0.85 0.70 0.02" material="desk_mat" contype="2" conaffinity="2"/>
    <geom name="paper_geom" type="box" pos="{px} {py} {pz - 0.010}" size="{sx} {sy} 0.010" material="paper_mat"
          friction="0.03 0.002 0.0001" solref="0.028 1.35" solimp="0.80 0.92 0.002" contype="2" conaffinity="2"/>
    <site name="paper_origin" pos="{px} {py} {pz}" size="0.003" rgba="0 0 1 0" group="3"/>

    <!-- 3D Physical Pen: tilt-invariant spherical nib centered at local (0,0,0), barrel along +Z -->
    <body name="pen" pos="{px} {py} {pz + 0.01}" quat="{pq_str}">
      <freejoint name="pen_free"/>
      <inertial pos="0 0 0.065" mass="0.018" diaginertia="5e-5 5e-5 1e-5"/>
      <geom name="pen_nib" type="sphere" pos="0 0 0" size="{NIB_RADIUS}" material="pen_tip_mat"
            friction="0.03 0.002 0.0001" solref="0.028 1.35" solimp="0.80 0.92 0.002" contype="2" conaffinity="2"/>
      <geom name="pen_cone" type="capsule" fromto="0 0 {NIB_RADIUS} 0 0 0.018" size="0.0030" material="pen_tip_mat" contype="0" conaffinity="0"/>
      <geom name="pen_grip_zone" type="capsule" fromto="0 0 0.018 0 0 0.055" size="0.0046" material="pen_grip_mat" contype="0" conaffinity="0"/>
      <geom name="pen_barrel" type="capsule" fromto="0 0 0.055 0 0 0.150" size="0.0044" material="pen_barrel_mat" contype="0" conaffinity="0"/>
      <site name="pen_tip_site" pos="0 0 0" size="0.0015" rgba="1 0 0 0" group="3"/>
      <!-- Anatomical right-hand tripod grip + web-space rest points -->
      <site name="pen_grip_thumb" pos="{gt_s}" size="0.0025" rgba="1 0.2 0.2 0" group="3"/>
      <site name="pen_grip_index" pos="{gi_s}" size="0.0025" rgba="0.2 1 0.2 0" group="3"/>
      <site name="pen_grip_middle" pos="{gm_s}" size="0.0025" rgba="0.2 0.6 1 0" group="3"/>
      <site name="pen_web_site" pos="{gw_s}" size="0.003" rgba="1 1 0 0" group="3"/>
    </body>

    <!-- Upright seated right-handed human writer (SW-to-NE forearm approach, -20 deg natural torso angle) -->
    <body name="full_body" pos="{px - 0.365:.6f} {py - 0.335:.6f} {pz + 0.255:.6f}" xyaxes="0.342020 0.939693 0.000000 0.000000 0.000000 1.000000">
      {chain_inner}
    </body>
  </worldbody>

  {tendon_clean}

  <actuator>
{actuators_xml}
  </actuator>

  <equality>
    <connect name="grip_thumb" site1="thumb_tip" site2="pen_grip_thumb" solref="0.008 1" solimp="0.95 0.99 0.001"/>
    <connect name="grip_index" site1="index_tip" site2="pen_grip_index" solref="0.008 1" solimp="0.95 0.99 0.001"/>
    <connect name="grip_middle" site1="middle_tip" site2="pen_grip_middle" solref="0.008 1" solimp="0.95 0.99 0.001"/>
    <connect name="grip_web" site1="hand_web" site2="pen_web_site" solref="0.008 1" solimp="0.95 0.99 0.001"/>
  </equality>

  <sensor>
    <touch name="nib_touch" site="pen_tip_site"/>
  </sensor>
</mujoco>"""


def prepare_model(model: mujoco.MjModel) -> None:
    """Apply numerical armature and moderate passive damping on arm/hand DOFs for chatter-free control."""
    pen_jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "pen_free")
    pen_vadr = model.jnt_dofadr[pen_jnt_id]
    for v in range(model.nv):
        if not (pen_vadr <= v < pen_vadr + 6):
            model.dof_armature[v] = max(model.dof_armature[v], 0.004)
            model.dof_damping[v] = min(model.dof_damping[v], 0.05)


if __name__ == "__main__":
    xml = build_handwriting_xml()
    m = mujoco.MjModel.from_xml_string(xml)
    prepare_model(m)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    print(f"Compiled MyoSuite handwriting scene: nq={m.nq}, nv={m.nv}, nu={m.nu}, ntendon={m.ntendon}")
