"""Run physical MuJoCo handwriting problem-solving simulation with MyoArm+MyoHand."""

import argparse
import os
import time
import numpy as np
import mujoco
import imageio
from PIL import Image, ImageDraw, ImageFont

from myo_handwriting.writing.allograph_engine import HumanStyleAllographProvider, TimedTrajectory
from myo_handwriting.writing.math_composer import PageComposer
from myo_handwriting.writing.neural_allograph import NeuralAllographProvider
from myo_handwriting.brain.problem_solver import solve_math_problem, solve_with_llm


def _world_to_pixel(
    xy: np.ndarray,
    paper_pos: np.ndarray,
    paper_half: tuple[float, float],
    canvas_w: int,
    canvas_h: int,
) -> tuple[float, float]:
    """Map world (x, y) coordinates on the paper surface to image pixel (px_x, px_y)."""
    u = (float(xy[0]) - (float(paper_pos[0]) - paper_half[0])) / (2.0 * paper_half[0])
    v = 1.0 - (float(xy[1]) - (float(paper_pos[1]) - paper_half[1])) / (2.0 * paper_half[1])
    return (u * canvas_w, v * canvas_h)


def _load_header_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for fname in ("segoeui.ttf", "arial.ttf", "consola.ttf"):
        try:
            return ImageFont.truetype(fname, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _draw_printed_header(
    paper_img: Image.Image,
    question_text: str,
    paper_pos: np.ndarray,
    paper_half: tuple[float, float],
) -> None:
    """Render printed exam prompt and subtle rule line in the top band of the A4 sheet."""
    w, h = paper_img.size
    draw = ImageDraw.Draw(paper_img)
    scale = w / 1480.0
    font = _load_header_font(int(round(32 * scale)))
    sub_font = _load_header_font(int(round(18 * scale)))

    hx, hy = _world_to_pixel(np.array([paper_pos[0] - 0.095, paper_pos[1] + 0.094]), paper_pos, paper_half, w, h)
    draw.text((hx, hy), question_text, fill=(38, 42, 52), font=font)

    rx0, ry = _world_to_pixel(np.array([paper_pos[0] - 0.098, paper_pos[1] + 0.075]), paper_pos, paper_half, w, h)
    rx1, _ = _world_to_pixel(np.array([paper_pos[0] + 0.110, paper_pos[1] + 0.075]), paper_pos, paper_half, w, h)
    draw.line([(rx0, ry), (rx1, ry)], fill=(185, 185, 195), width=max(1, int(round(2 * scale))))

    tx, ty = _world_to_pixel(np.array([paper_pos[0] + 0.044, paper_pos[1] + 0.056]), paper_pos, paper_half, w, h)
    draw.text((tx, ty), "Graph / Notes", fill=(135, 140, 152), font=sub_font)


def _preflight_reachability_check(
    model: mujoco.MjModel,
    q_init: np.ndarray,
    pen_quat: np.ndarray,
    traj: TimedTrajectory,
    stride: int = 35,
) -> tuple[float, list[str]]:
    """Verify full-trajectory kinematic reachability via coupled-Jacobian IK before simulation."""
    from myo_handwriting.myohand.controller import (
        _enforce_joint_equalities,
        build_joint_metric_weights,
        compute_coupled_jacobian_map,
        get_independent_arm_joints,
    )
    from myo_handwriting.myohand.scene_builder import NIB_RADIUS, PEN_GRIP_LOCAL

    act_jnts, arm_v_idx, arm_q_idx = get_independent_arm_joints(model)
    W_inv = np.ones(len(act_jnts), dtype=float)
    j_lo = np.array([model.jnt_range[ji, 0] for ji in act_jnts], dtype=float)
    j_hi = np.array([model.jnt_range[ji, 1] for ji in act_jnts], dtype=float)

    pen_rot = np.zeros(9)
    mujoco.mju_quat2Mat(pen_rot, pen_quat)
    pen_rot = pen_rot.reshape(3, 3)

    s_t = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "thumb_tip")
    s_i = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "index_tip")
    s_m = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "middle_tip")
    s_w = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "hand_web")
    g_loc = {
        s_t: np.asarray(PEN_GRIP_LOCAL["thumb_tip"], dtype=float),
        s_i: np.asarray(PEN_GRIP_LOCAL["index_tip"], dtype=float),
        s_m: np.asarray(PEN_GRIP_LOCAL["middle_tip"], dtype=float),
        s_w: np.asarray(PEN_GRIP_LOCAL["hand_web"], dtype=float),
    }

    d_ik = mujoco.MjData(model)
    q_chk = q_init.copy()
    jacp = np.zeros((3, model.nv))
    max_gap_mm = 0.0
    sat_joints: set[str] = set()

    indices = list(range(0, len(traj.targets), stride))
    if indices[-1] != len(traj.targets) - 1:
        indices.append(len(traj.targets) - 1)

    for idx in indices:
        tip_des = traj.targets[idx] + np.array([0.0, 0.0, NIB_RADIUS])
        for _ in range(10):
            d_ik.qpos[:] = q_chk
            mujoco.mj_forward(model, d_ik)
            G = compute_coupled_jacobian_map(model, q_chk, arm_v_idx)
            errs, Js = [], []
            for s in (s_t, s_i, s_m, s_w):
                errs.append((tip_des + pen_rot @ g_loc[s]) - d_ik.site_xpos[s])
                jacp[:] = 0
                mujoco.mj_jacSite(model, d_ik, jacp, None, s)
                Js.append(jacp @ G)
            J = np.vstack(Js)
            JW = J * W_inv[None, :]
            Jp = (W_inv[:, None] * J.T) @ np.linalg.solve(JW @ J.T + 1e-6 * np.eye(12), np.eye(12))
            q_chk[arm_q_idx] = np.clip(q_chk[arm_q_idx] + Jp @ np.concatenate(errs), j_lo + 0.002, j_hi - 0.002)
            _enforce_joint_equalities(model, q_chk)

        d_ik.qpos[:] = q_chk
        mujoco.mj_forward(model, d_ik)
        gap_mm = max(float(np.linalg.norm((tip_des + pen_rot @ g_loc[s]) - d_ik.site_xpos[s])) for s in (s_t, s_i, s_m, s_w)) * 1000.0
        max_gap_mm = max(max_gap_mm, gap_mm)
        for k, ji in enumerate(act_jnts):
            v = q_chk[arm_q_idx[k]]
            if abs(v - j_lo[k]) < 0.003 or abs(v - j_hi[k]) < 0.003:
                sat_joints.add(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, ji) or f"j{ji}")

    return max_gap_mm, sorted(sat_joints)


def run_simulation(
    problem: str = "x^2 - 5x + 6 = 0",
    include_diagram: bool = True,
    render_video: bool = True,
    seed: int = 42,
    out_dir: str | None = None,
    style_mode: str = "auto",
    style_temp: float = 0.25,
    llm_url: str | None = None,
    llm_model: str | None = None,
    llm_key: str | None = None,
    show_muscles: bool = True,
    camera: str = "top_cam",
) -> dict[str, float]:
    """Execute the full cognitive -> 2D math AST -> MuJoCo physics handwriting run."""
    from myo_handwriting.myohand.controller import TripodImpedanceController, find_writing_posture
    from myo_handwriting.myohand.muscle_visualizer import MuscleActivationEstimator, update_tendon_colors
    from myo_handwriting.myohand.scene_builder import (
        NIB_RADIUS,
        PAPER_DEFAULT_HALF,
        PAPER_DEFAULT_POS,
        build_handwriting_xml,
        pen_writing_quat,
        prepare_model,
    )

    from myo_handwriting.paths import MODELS_DIR, PROJECT_ROOT, RUNS_DIR

    proj_dir = str(PROJECT_ROOT)
    if out_dir is None:
        out_dir = str(RUNS_DIR / "myohand")
    os.makedirs(out_dir, exist_ok=True)

    ckpt_path = str(MODELS_DIR / "neural_allograph.pt")
    use_neural = (style_mode == "neural") or (style_mode == "auto" and os.path.exists(ckpt_path))
    if use_neural and os.path.exists(ckpt_path):
        provider = NeuralAllographProvider(checkpoint_path=ckpt_path, style_seed=seed, style_temp=style_temp)
        active_style = f"neural (temp={style_temp:.2f})"
    else:
        provider = HumanStyleAllographProvider()
        active_style = "procedural"

    paper_pos = np.array(PAPER_DEFAULT_POS, dtype=float)
    paper_half = PAPER_DEFAULT_HALF

    xml = build_handwriting_xml(paper_pos=tuple(paper_pos), paper_size=paper_half)
    model = mujoco.MjModel.from_xml_string(xml)
    prepare_model(model)
    if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera) < 0:
        valid_cams = [
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, i) or f"cam_{i}"
            for i in range(model.ncam)
        ]
        raise ValueError(f"Unknown camera '{camera}'. Available cameras: {', '.join(valid_cams)}")
    data = mujoco.MjData(model)
    pen_quat = pen_writing_quat()

    if llm_url and llm_model:
        plan = solve_with_llm(problem, api_url=llm_url, model=llm_model, api_key=llm_key)
    else:
        plan = solve_math_problem(problem, include_diagram=include_diagram)

    latex_lines = [st.latex for st in plan.steps]
    composer = PageComposer(
        paper_pos=paper_pos,
        dt=float(model.opt.timestep),
        provider=provider,
        seed=seed,
    )
    traj = composer.compose(
        latex_lines=latex_lines,
        diagram=plan.diagram if include_diagram else None,
        char_h=0.010,
        start_hover_z=0.004,
    )
    n_steps = len(traj.targets)
    print(f"Problem: {plan.question_text} | Style: {active_style} | Camera: {camera}")
    print(f"Steps ({len(latex_lines)}): {latex_lines}")
    print(f"Planned {n_steps} physics steps ({n_steps * model.opt.timestep:.2f} s).")

    start_tip = np.array([traj.targets[0, 0], traj.targets[0, 1], traj.targets[0, 2] + NIB_RADIUS], dtype=float)
    q_init, _ = find_writing_posture(model, start_tip, pen_quat, nib_radius=NIB_RADIUS)

    preflight_gap_mm, preflight_sat = _preflight_reachability_check(model, q_init, pen_quat, traj)
    print(f"Preflight reachability: max_IK_gap={preflight_gap_mm:.4f} mm | saturated_joints={preflight_sat}")

    data.qpos[:] = q_init
    mujoco.mj_forward(model, data)
    ctrl = TripodImpedanceController(model, q_init, pen_quat, nib_radius=NIB_RADIUS, paper_z=float(paper_pos[2]))
    muscle_est = MuscleActivationEstimator(model, ctrl.arm_v_idx) if (render_video and show_muscles) else None

    tex_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TEXTURE, "paper_tex")
    tex_w, tex_h = int(model.tex_width[tex_id]), int(model.tex_height[tex_id])
    tex_adr = int(model.tex_adr[tex_id])
    canvas_w, canvas_h = tex_w * 2, tex_h * 2

    paper_canvas = Image.new("RGB", (canvas_w, canvas_h), (247, 245, 237))
    _draw_printed_header(paper_canvas, plan.question_text, paper_pos, paper_half)
    draw = ImageDraw.Draw(paper_canvas)

    # Brief 60 ms settle at initial hover target
    for _ in range(30):
        ctrl.apply_compensation(data)
        data.ctrl[:] = ctrl.compute_ctrl(data, traj.targets[0], pen_down=False)
        mujoco.mj_step(model, data)

    renderer = mujoco.Renderer(model, height=720, width=1280) if render_video else None
    writer = None
    video_path = os.path.join(out_dir, "handwriting_sim.mp4")
    if render_video:
        writer = imageio.get_writer(video_path, fps=30, codec="libx264", quality=8)

    render_every = int(round(1.0 / (30.0 * model.opt.timestep)))
    mid_step = n_steps // 2
    final_frame_step = max(n_steps - render_every, 0)
    mid_saved = False
    final_saved = False

    prev_px: tuple[float, float] | None = None
    down_contacts_fn = 0
    down_contacts_touch = 0
    active_down_steps = 0
    active_down_touch = 0
    hover_contacts = 0
    cur_hover_run: list[np.ndarray] = []
    max_hover_drag_mm = 0.0
    tip_errors: list[float] = []
    forces_down: list[float] = []
    muscle_acts: list[float] = []
    max_qvel = 0.0

    t0 = time.time()
    for step in range(n_steps):
        pen_down = bool(traj.pen_down[step])
        ctrl.apply_writing_pressure(data, float(traj.forces[step]), pen_down)
        data.ctrl[:] = ctrl.compute_ctrl(
            data,
            traj.targets[step],
            pen_down=pen_down,
            target_force_n=float(traj.forces[step]),
        )
        mujoco.mj_step(model, data)
        max_qvel = max(max_qvel, float(np.max(np.abs(data.qvel))))

        is_active_stroke = bool(
            pen_down
            and step > 0
            and traj.pen_down[step - 1]
            and np.linalg.norm(traj.targets[step, :2] - traj.targets[step - 1, :2]) > 1e-7
        )
        if is_active_stroke:
            active_down_steps += 1

        touching, cpos, fn = ctrl.get_nib_contact(data)
        if pen_down and touching:
            down_contacts_touch += 1
            if is_active_stroke:
                active_down_touch += 1

        # Physical contact ink deposition ONLY from genuine MuJoCo nib-to-paper contact
        if touching and fn > 0.05:
            if pen_down:
                if len(cur_hover_run) >= 2:
                    run_arr = np.asarray(cur_hover_run)
                    max_hover_drag_mm = max(
                        max_hover_drag_mm,
                        float(np.sum(np.linalg.norm(np.diff(run_arr, axis=0), axis=1))) * 1000.0,
                    )
                cur_hover_run.clear()
                down_contacts_fn += 1
                forces_down.append(fn)
            else:
                hover_contacts += 1
                cur_hover_run.append(cpos[:2].copy())

            px_coord = _world_to_pixel(cpos[:2], paper_pos, paper_half, canvas_w, canvas_h)
            width_px = max(3, int(round(3.8 + 1.8 * min(fn, 1.5))))
            ink_rgb = (22, 42, 118)
            if prev_px is not None and np.hypot(px_coord[0] - prev_px[0], px_coord[1] - prev_px[1]) < 40.0:
                draw.line([prev_px, px_coord], fill=ink_rgb, width=width_px)
                r = width_px * 0.45
                draw.ellipse([px_coord[0] - r, px_coord[1] - r, px_coord[0] + r, px_coord[1] + r], fill=ink_rgb)
            else:
                r = max(2.0, width_px * 0.5)
                draw.ellipse([px_coord[0] - r, px_coord[1] - r, px_coord[0] + r, px_coord[1] + r], fill=ink_rgb)
            prev_px = px_coord
        else:
            if len(cur_hover_run) >= 2:
                run_arr = np.asarray(cur_hover_run)
                max_hover_drag_mm = max(
                    max_hover_drag_mm,
                    float(np.sum(np.linalg.norm(np.diff(run_arr, axis=0), axis=1))) * 1000.0,
                )
            cur_hover_run.clear()
            prev_px = None

        if pen_down:
            tip_pos = data.site_xpos[ctrl.s_pen_tip]
            tip_errors.append(float(np.linalg.norm(tip_pos[:2] - traj.targets[step, :2])))

        if render_video and renderer is not None and writer is not None and (step % render_every == 0 or step == n_steps - 1):
            if muscle_est is not None:
                act = muscle_est.step(data)
                update_tendon_colors(model, act)
                muscle_acts.append(float(np.mean(act)))

            tex_img = paper_canvas.resize((tex_w, tex_h), Image.Resampling.BILINEAR)
            arr = np.asarray(tex_img, dtype=np.uint8)
            model.tex_data[tex_adr : tex_adr + tex_w * tex_h * 3] = arr.reshape(-1)
            mujoco.mjr_uploadTexture(model, renderer._mjr_context, tex_id)

            renderer.update_scene(data, camera=camera)
            frame = renderer.render()
            writer.append_data(frame)

            if not mid_saved and step >= mid_step:
                Image.fromarray(frame).save(os.path.join(out_dir, "preview_mid.png"))
                mid_saved = True
            if not final_saved and step >= final_frame_step:
                Image.fromarray(frame).save(os.path.join(out_dir, "preview_final.png"))
                final_saved = True

    if len(cur_hover_run) >= 2:
        run_arr = np.asarray(cur_hover_run)
        max_hover_drag_mm = max(
            max_hover_drag_mm,
            float(np.sum(np.linalg.norm(np.diff(run_arr, axis=0), axis=1))) * 1000.0,
        )
    cur_hover_run.clear()

    if writer is not None:
        writer.close()
    if renderer is not None:
        renderer.close()

    ink_img = paper_canvas.resize((tex_w, tex_h), Image.Resampling.LANCZOS)
    ink_path = os.path.join(out_dir, "physical_ink.png")
    ink_img.save(ink_path)

    elapsed = time.time() - t0
    n_down = max(int(np.sum(traj.pen_down)), 1)
    n_up = max(int(np.sum(~traj.pen_down)), 1)
    err_arr_mm = np.asarray(tip_errors, dtype=float) * 1000.0 if tip_errors else np.array([0.0])
    mean_err_mm = float(np.mean(err_arr_mm))
    median_err_mm = float(np.median(err_arr_mm))
    p95_err_mm = float(np.percentile(err_arr_mm, 95))
    cov_fn = 100.0 * down_contacts_fn / n_down
    cov_touch = 100.0 * down_contacts_touch / n_down
    active_cov = 100.0 * active_down_touch / max(active_down_steps, 1)
    hover_drag = 100.0 * hover_contacts / n_up
    mean_fn = float(np.mean(forces_down)) if forces_down else 0.0
    mean_m_act = float(np.mean(muscle_acts)) if muscle_acts else 0.0

    msg = (
        f"Done in {elapsed:.1f}s | "
        f"Mean XY err: {mean_err_mm:.3f} mm | Median: {median_err_mm:.3f} mm | P95: {p95_err_mm:.3f} mm | "
        f"Contact fn>0.05: {cov_fn:.1f}% | Contact touch: {cov_touch:.1f}% | Active-stroke touch: {active_cov:.1f}% | "
        f"Hover grazing: {hover_drag:.2f}% | Max hover drag: {max_hover_drag_mm:.2f} mm | "
        f"Mean Fn: {mean_fn:.2f} N | Max |qvel|: {max_qvel:.2f} rad/s"
    )
    if muscle_acts:
        msg += f" | Mean muscle act: {mean_m_act:.3f}"
    print(msg)
    print(f"Saved ink image: {ink_path}")
    if render_video:
        print(f"Saved 3D video:  {video_path}")

    return {
        "mean_xy_err_mm": mean_err_mm,
        "median_xy_err_mm": median_err_mm,
        "p95_xy_err_mm": p95_err_mm,
        "contact_cov_fn_pct": cov_fn,
        "contact_cov_touch_pct": cov_touch,
        "active_stroke_touch_pct": active_cov,
        "hover_grazing_pct": hover_drag,
        "max_hover_drag_mm": max_hover_drag_mm,
        "mean_fn_n": mean_fn,
        "max_qvel_rad_s": max_qvel,
        "preflight_ik_gap_mm": preflight_gap_mm,
        "mean_muscle_act": mean_m_act,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run physical MuJoCo handwriting, writing, and sketching simulation.")
    parser.add_argument("--mode", choices=["pen", "arm"], default="pen", help="Simulation mode: arm-free pen (default) or legacy MyoArm.")
    parser.add_argument("--booklet", metavar="FILE", help="UTF-8 question file, one question per nonempty line (pen mode).")
    parser.add_argument("--problem", type=str, default=None, help="Math equation, integral, geometry, or plot prompt.")
    parser.add_argument("--ask", type=str, default=None, help="A question to solve or a subject to sketch (pen mode).")
    parser.add_argument("--brain", choices=["auto", "llm", "vibe", "offline"], default="auto", help="Cognitive brain mode (pen mode).")
    parser.add_argument("--check-brain", action="store_true", help="Inspect available local/cloud LLM brain backends and exit.")
    parser.add_argument("--draw", type=str, default=None, help="Freehand drawing preset name (pen mode).")
    parser.add_argument("--draw-json", type=str, default=None, help="Custom drawing JSON path or inline JSON string (pen mode).")
    parser.add_argument("--showcase", action="store_true", help="Run full mixed-page showcase (pen mode).")
    parser.add_argument("--list-drawings", action="store_true", help="List available drawing presets and exit.")
    parser.add_argument("--no-diagram", action="store_true", help="Disable right-column vector diagram.")
    live_modes = parser.add_mutually_exclusive_group()
    live_modes.add_argument("--live", action="store_true", help="Watch the selected camera in a 2D window (pen mode).")
    live_modes.add_argument("--live-3d", action="store_true", help="Explore the live MuJoCo scene with a mouse-controlled camera (pen mode).")
    parser.add_argument("--no-video", action="store_true", help="Skip saving an MP4.")
    parser.add_argument("--pacing", choices=["adaptive", "fixed"], default="adaptive", help="Pen stroke timing: wait for nib feedback or follow the original schedule.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for handwriting style variation.")
    parser.add_argument("--out-dir", type=str, default=None, help="Output directory for artifacts.")
    parser.add_argument(
        "--out-video",
        type=str,
        default=None,
        help="Output video filename or path (pen mode; default: auto-named from task).",
    )
    parser.add_argument("--style", choices=["auto", "neural", "procedural"], default="auto", help="Allograph provider style.")
    parser.add_argument("--style-temp", type=float, default=0.25, help="Per-glyph neural style variation std.")
    parser.add_argument("--llm-url", type=str, default=None, help="OpenAI-compatible LLM chat completions URL.")
    parser.add_argument("--llm-model", type=str, default=None, help="LLM model name for --llm-url.")
    parser.add_argument("--llm-key", type=str, default=None, help="Optional API key for --llm-url.")
    parser.add_argument("--no-muscles", action="store_true", help="Disable live QP muscle activation coloring (arm mode).")
    parser.add_argument("--camera", type=str, default=None, help="MuJoCo camera name (defaults: reader_cam for pen, top_cam for arm).")
    parser.add_argument(
        "--paper-style",
        choices=["auto", "exam", "ruled", "sketch", "blank"],
        default="auto",
        help="Printed paper stationary layout (pen mode).",
    )
    args = parser.parse_args()

    if args.check_brain:
        from myo_handwriting.brain.pen_brain import format_brain_status

        print(format_brain_status(llm_url=args.llm_url, llm_model=args.llm_model, llm_key=args.llm_key))
        return

    if args.list_drawings:
        from myo_handwriting.writing.drawing_engine import list_drawing_presets

        print("Available drawing presets:")
        for name in list_drawing_presets():
            print(f"  - {name}")
        return

    if args.mode == "pen":
        from myo_handwriting.cli.run_pen import run_pen_cli

        run_pen_cli(args, parser)
        return

    if args.booklet is not None or args.ask is not None or args.live or args.live_3d:
        parser.error("Question booklets and the live viewer use --mode pen.")
    cam = args.camera if args.camera is not None else "top_cam"
    run_simulation(
        problem=args.problem or "x^2 - 5x + 6 = 0",
        include_diagram=not args.no_diagram,
        render_video=not args.no_video,
        seed=args.seed,
        out_dir=args.out_dir,
        style_mode=args.style,
        style_temp=args.style_temp,
        llm_url=args.llm_url,
        llm_model=args.llm_model,
        llm_key=args.llm_key,
        show_muscles=not args.no_muscles,
        camera=cam,
    )


if __name__ == "__main__":
    main()
