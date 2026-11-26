"""Run unified arm-free MuJoCo physical pen handwriting, writing, and sketching simulation."""

import argparse
import json
import os
import re
import time
import imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

_TR_SLUG_MAP = str.maketrans("çÇğĞıİöÖşŞüÜ²³−", "cCgGiIoOsSuU23-")


def _slugify_task(text: str, max_len: int = 44) -> str:
    """Convert an arbitrary Turkish/English task description into a safe filename slug."""
    s = (text or "").translate(_TR_SLUG_MAP).lower()
    s = re.sub(r"\^(\d+)", r"\1", s)
    s = s.replace("=", "_eq_").replace("+", "_plus_")
    s = re.sub(r"[^a-z0-9]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    if len(s) > max_len:
        s = s[:max_len].rstrip("_")
    return s or "task"


def _auto_video_filename(
    *,
    problem: str | None = None,
    ask: str | None = None,
    ask_task_type: str | None = None,
    write_text: str | None = None,
    draw_preset: str | None = None,
    draw_title: str | None = None,
    showcase: bool = False,
) -> str:
    """Build a descriptive .mp4 filename from the active task mode and prompt/title."""
    if ask is not None:
        prefix = f"ask_{ask_task_type}" if ask_task_type else "ask"
        slug = _slugify_task(ask)
    elif showcase:
        prefix = "showcase"
        slug = _slugify_task(problem or "demo")
    elif write_text is not None:
        prefix = "write"
        slug = _slugify_task(write_text)
    elif draw_preset is not None or draw_title is not None:
        prefix = "draw"
        slug = _slugify_task(draw_preset or draw_title or "sketch")
    else:
        prefix = "problem"
        slug = _slugify_task(problem or "x2_5x_6_0")
    return f"{prefix}_{slug}.mp4"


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
    """Load a crisp TrueType font for printed paper headers with clean fallbacks."""
    for fname in ("segoeui.ttf", "arial.ttf", "consola.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(fname, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _load_style_provider(proj_dir: str, style_mode: str, seed: int, style_temp: float):
    """Load NeuralAllographProvider when available/requested, else procedural HumanStyleAllographProvider."""
    from allograph_engine import HumanStyleAllographProvider
    from neural_allograph import NeuralAllographProvider

    ckpt_path = os.path.join(proj_dir, "models", "neural_allograph.pt")
    use_neural = (style_mode == "neural") or (style_mode == "auto" and os.path.exists(ckpt_path))
    if use_neural and os.path.exists(ckpt_path):
        provider = NeuralAllographProvider(checkpoint_path=ckpt_path, style_seed=seed, style_temp=style_temp)
        return provider, f"neural (temp={style_temp:.2f})"
    return HumanStyleAllographProvider(), "procedural"


def _resolve_paper_style(
    paper_style: str,
    showcase: bool,
    write_text: str | None,
    draw_preset: str | None,
    draw_json: str | None,
) -> str:
    """Resolve 'auto' paper_style to mode-appropriate stationary layout."""
    if paper_style != "auto":
        return paper_style
    if showcase:
        return "exam"
    if write_text is not None:
        return "ruled"
    if draw_preset is not None or draw_json is not None:
        return "sketch"
    return "exam"


def _draw_paper_background(
    paper_img: Image.Image,
    style: str,
    header_text: str,
    paper_pos: np.ndarray,
    paper_half: tuple[float, float],
    show_graph_label: bool = False,
) -> None:
    """Render subtle exam, ruled notebook, or sketchbook markings onto the A4 canvas."""
    if style == "blank":
        return

    w, h = paper_img.size
    draw = ImageDraw.Draw(paper_img)
    scale = w / 1480.0
    font = _load_header_font(int(round(30 * scale)))
    sub_font = _load_header_font(int(round(18 * scale)))
    px, py = float(paper_pos[0]), float(paper_pos[1])

    if style == "ruled":
        # Faint vertical left margin rule and light horizontal notebook lines
        mx0, my0 = _world_to_pixel(np.array([px - 0.123, py + 0.076]), paper_pos, paper_half, w, h)
        mx1, my1 = _world_to_pixel(np.array([px - 0.123, py - 0.090]), paper_pos, paper_half, w, h)
        draw.line([(mx0, my0), (mx1, my1)], fill=(228, 194, 198), width=max(1, int(round(2 * scale))))

        lx0, _ = _world_to_pixel(np.array([px - 0.132, py]), paper_pos, paper_half, w, h)
        lx1, _ = _world_to_pixel(np.array([px + 0.132, py]), paper_pos, paper_half, w, h)
        y_m = py + 0.052
        while y_m >= py - 0.088:
            _, ly = _world_to_pixel(np.array([px, y_m]), paper_pos, paper_half, w, h)
            draw.line([(lx0, ly), (lx1, ly)], fill=(214, 224, 238), width=max(1, int(round(1.5 * scale))))
            y_m -= 0.017

        hx, hy = _world_to_pixel(np.array([px - 0.115, py + 0.093]), paper_pos, paper_half, w, h)
        draw.text((hx, hy), header_text, fill=(45, 52, 68), font=font)
        _, ry = _world_to_pixel(np.array([px, py + 0.076]), paper_pos, paper_half, w, h)
        draw.line([(lx0, ry), (lx1, ry)], fill=(182, 194, 212), width=max(1, int(round(2 * scale))))
        return

    if style == "sketch":
        hx, hy = _world_to_pixel(np.array([px - 0.118, py + 0.093]), paper_pos, paper_half, w, h)
        draw.text((hx, hy), header_text, fill=(40, 44, 54), font=font)

        bx0, by1 = _world_to_pixel(np.array([px - 0.124, py - 0.088]), paper_pos, paper_half, w, h)
        bx1, by0 = _world_to_pixel(np.array([px + 0.124, py + 0.068]), paper_pos, paper_half, w, h)
        draw.rectangle([(bx0, by0), (bx1, by1)], outline=(198, 200, 208), width=max(1, int(round(2 * scale))))
        return

    # Default: "exam" style header matching run_writing.py aesthetics
    hx, hy = _world_to_pixel(np.array([px - 0.115, py + 0.094]), paper_pos, paper_half, w, h)
    draw.text((hx, hy), header_text, fill=(38, 42, 52), font=font)

    rx0, ry = _world_to_pixel(np.array([px - 0.120, py + 0.075]), paper_pos, paper_half, w, h)
    rx1, _ = _world_to_pixel(np.array([px + 0.122, py + 0.075]), paper_pos, paper_half, w, h)
    draw.line([(rx0, ry), (rx1, ry)], fill=(185, 185, 195), width=max(1, int(round(2 * scale))))

    if show_graph_label:
        tx, ty = _world_to_pixel(np.array([px + 0.044, py + 0.064]), paper_pos, paper_half, w, h)
        draw.text((tx, ty), "Graph / Notes", fill=(135, 140, 152), font=sub_font)


def _load_custom_draw_spec(draw_json: str) -> dict:
    """Load declarative drawing spec from an inline JSON string or a JSON file path."""
    raw = draw_json.strip()
    if raw.startswith("{"):
        spec = json.loads(raw)
    else:
        with open(raw, "r", encoding="utf-8") as f:
            spec = json.load(f)
    if not isinstance(spec, dict):
        raise ValueError("Custom drawing JSON must decode to a JSON object/dict.")
    return spec


def _flush_hover_run(cur_hover_run: list[np.ndarray], max_hover_drag_mm: float) -> float:
    """Compute cumulative XY path length (mm) for a contiguous hover contact run and clear it."""
    if len(cur_hover_run) >= 2:
        run_arr = np.asarray(cur_hover_run)
        run_mm = float(np.sum(np.linalg.norm(np.diff(run_arr, axis=0), axis=1))) * 1000.0
        max_hover_drag_mm = max(max_hover_drag_mm, run_mm)
    cur_hover_run.clear()
    return max_hover_drag_mm


def _compute_pen_tilt_range_deg(barrel_axes: list[np.ndarray]) -> float:
    """Compute maximum 3D angular excursion (degrees) of the pen barrel Z-axis across the run."""
    if len(barrel_axes) < 2:
        return 0.0
    axes = np.asarray(barrel_axes, dtype=float)
    norms = np.linalg.norm(axes, axis=1, keepdims=True)
    axes = axes / np.maximum(norms, 1e-12)
    # Subsample uniformly for fast exact pairwise max angle across all phases
    if len(axes) > 240:
        idx = np.linspace(0, len(axes) - 1, 240, dtype=int)
        axes = axes[idx]
    dots = np.clip(axes @ axes.T, -1.0, 1.0)
    min_dot = float(np.min(dots))
    return float(np.degrees(np.arccos(min_dot)))


def _compute_initial_cam_offset(
    model: mujoco.MjModel,
    cam_id: int,
    paper_z: float,
    fallback_target: np.ndarray,
) -> np.ndarray:
    """Compute initial camera position offset relative to its focal point on the paper plane."""
    cam_pos = model.cam_pos[cam_id].copy()
    cam_quat = model.cam_quat[cam_id].copy()
    rot_flat = np.zeros(9, dtype=float)
    mujoco.mju_quat2Mat(rot_flat, cam_quat)
    rot = rot_flat.reshape(3, 3)
    # MuJoCo cameras look along local -Z axis
    fwd = -rot[:, 2]
    if abs(float(fwd[2])) > 1e-4:
        t = (paper_z - float(cam_pos[2])) / float(fwd[2])
        if t > 0.0:
            aim_pt = cam_pos + t * fwd
            return cam_pos - aim_pt
    return cam_pos - fallback_target


def run_pen_simulation(
    problem: str | None = "x^2 - 5x + 6 = 0",
    ask: str | None = None,
    brain_mode: str = "auto",
    write_text: str | None = None,
    draw_preset: str | None = None,
    draw_json: str | None = None,
    showcase: bool = False,
    include_diagram: bool = True,
    render_video: bool = True,
    seed: int = 42,
    out_dir: str | None = None,
    out_video: str | None = None,
    style_mode: str = "auto",
    style_temp: float = 0.25,
    llm_url: str | None = None,
    llm_model: str | None = None,
    llm_key: str | None = None,
    camera: str = "reader_cam",
    paper_style: str = "auto",
) -> dict[str, float]:
    """Execute an arm-free 6-DOF physical pen simulation in MuJoCo and return tracking/contact metrics."""
    from drawing_engine import compose_custom_drawing, compose_drawing_preset
    from math_composer import PageComposer
    from pen_brain import PenBrain
    from pen_controller import HumanPenImpedanceController, compute_trajectory_derivatives
    from pen_scene import NIB_RADIUS, PAPER_DEFAULT_HALF, PAPER_DEFAULT_POS, build_pen_only_xml, prepare_pen_model
    from problem_solver import solve_math_problem

    proj_dir = os.path.dirname(os.path.abspath(__file__))
    if out_dir is None:
        out_dir = proj_dir
    os.makedirs(out_dir, exist_ok=True)

    provider, active_style = _load_style_provider(proj_dir, style_mode, seed, style_temp)

    paper_pos = np.array(PAPER_DEFAULT_POS, dtype=float)
    paper_half = PAPER_DEFAULT_HALF
    px, py, _ = float(paper_pos[0]), float(paper_pos[1]), float(paper_pos[2])

    xml = build_pen_only_xml(paper_pos=tuple(paper_pos), paper_size=paper_half)
    model = mujoco.MjModel.from_xml_string(xml)
    prepare_pen_model(model)

    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
    if cam_id < 0:
        valid_cams = [
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, i) or f"cam_{i}"
            for i in range(model.ncam)
        ]
        raise ValueError(f"Unknown camera '{camera}'. Available cameras: {', '.join(valid_cams)}")

    data = mujoco.MjData(model)
    dt = float(model.opt.timestep)
    rng = np.random.default_rng(seed)
    composer = PageComposer(paper_pos=paper_pos, dt=dt, provider=provider, seed=seed)

    # Compose mode-specific trajectory & header
    resolved_paper_style = _resolve_paper_style(paper_style, showcase, write_text, draw_preset, draw_json)
    show_graph_label = False
    ask_task_type: str | None = None
    resolved_draw_title: str | None = None
    resolved_prob_str: str | None = None

    if ask is not None:
        brain = PenBrain(mode=brain_mode, llm_url=llm_url, llm_model=llm_model, llm_key=llm_key)
        page_plan = brain.plan(ask, include_diagram=include_diagram)
        ask_task_type = page_plan.task_type
        print(f"Brain: {page_plan.brain_source} | Task: {page_plan.task_type}")
        for vnote in page_plan.verification_notes:
            print(f"Brain note: {vnote}")

        resolved_paper_style = page_plan.paper_style if paper_style == "auto" else paper_style
        draw_box = (px - 0.11, py - 0.08, px + 0.11, py + 0.055)
        drawing_strokes = None
        if page_plan.drawing_spec is not None:
            _, drawing_strokes = compose_custom_drawing(page_plan.drawing_spec, draw_box, provider, rng)
        elif page_plan.drawing_preset is not None:
            _, drawing_strokes = compose_drawing_preset(page_plan.drawing_preset, draw_box, provider, rng)

        if (
            page_plan.task_type == "solve"
            and not page_plan.text_blocks
            and not drawing_strokes
            and not page_plan.heading_text
        ):
            traj = composer.compose(
                latex_lines=page_plan.latex_lines,
                diagram=page_plan.diagram if include_diagram else None,
                char_h=0.010,
                start_hover_z=0.004,
            )
            show_graph_label = bool(include_diagram and page_plan.diagram is not None)
        elif (
            page_plan.task_type == "write"
            and not page_plan.latex_lines
            and not drawing_strokes
            and page_plan.diagram is None
            and not page_plan.heading_text
        ):
            traj = composer.compose_text(
                "\n".join(page_plan.text_blocks),
                char_h=0.0095,
                line_spacing=0.017,
                start_hover_z=0.004,
                thinking_pause_s=0.16,
                box_xy=None,
            )
        elif (
            page_plan.task_type == "draw"
            and drawing_strokes
            and not page_plan.text_blocks
            and not page_plan.latex_lines
            and page_plan.diagram is None
            and not page_plan.heading_text
        ):
            traj = composer.compose_drawing(drawing_strokes, start_hover_z=0.004, section_pause_s=0.12)
        else:
            traj = composer.compose_mixed_page(
                heading_text=page_plan.heading_text,
                text_blocks=page_plan.text_blocks,
                latex_lines=page_plan.latex_lines,
                diagram=page_plan.diagram if include_diagram else None,
                drawing_strokes=drawing_strokes,
                char_h=0.0092,
                start_hover_z=0.004,
                thinking_pause_s=0.22,
            )
        header_text = page_plan.header_text
        mode_desc = f"Ask ({page_plan.task_type} via {page_plan.brain_source})"
    elif showcase:
        showcase_prob = "int_0^2 x^2 dx" if (not problem or problem == "x^2 - 5x + 6 = 0") else problem
        resolved_prob_str = showcase_prob
        if (llm_url and llm_model) or brain_mode in ("llm", "vibe"):
            b_mode = brain_mode if brain_mode in ("llm", "vibe") else "llm"
            brain = PenBrain(mode=b_mode, llm_url=llm_url, llm_model=llm_model, llm_key=llm_key)
            p_plan = brain.plan(showcase_prob, include_diagram=include_diagram)
            latex_lines = p_plan.latex_lines
            diagram_obj = p_plan.diagram if include_diagram else None
            header_prob = p_plan.header_text
        else:
            plan = solve_math_problem(showcase_prob, include_diagram=include_diagram)
            latex_lines = [st.latex for st in plan.steps]
            diagram_obj = plan.diagram if include_diagram else None
            header_prob = plan.question_text
        sketch_box = (px + 0.042, py - 0.085, px + 0.122, py - 0.015)
        sketch_title, sketch_strokes = compose_drawing_preset("house", sketch_box, provider, rng)
        traj = composer.compose_mixed_page(
            heading_text="Autonomous Pen Demo",
            text_blocks=["Kalem kendi kendine yaziyor.", "Integral + sketch:"],
            latex_lines=latex_lines,
            diagram=diagram_obj,
            drawing_strokes=sketch_strokes,
            char_h=0.0092,
            start_hover_z=0.004,
            thinking_pause_s=0.22,
        )
        header_text = f"Showcase:  {header_prob}  &  {sketch_title}"
        mode_desc = f"Showcase ({showcase_prob} + house)"
    elif write_text is not None:
        clean_text = write_text.replace("\\n", "\n")
        traj = composer.compose_text(
            clean_text,
            char_h=0.0095,
            line_spacing=0.017,
            start_hover_z=0.004,
            thinking_pause_s=0.16,
            box_xy=None,
        )
        header_text = "Notes  —  Autonomous Physical Pen Writing"
        mode_desc = f"Write ({len(clean_text)} chars)"
    elif draw_preset is not None or draw_json is not None:
        draw_box = (px - 0.11, py - 0.08, px + 0.11, py + 0.055)
        if draw_json is not None:
            spec = _load_custom_draw_spec(draw_json)
            title, strokes = compose_custom_drawing(spec, draw_box, provider, rng)
        else:
            assert draw_preset is not None
            title, strokes = compose_drawing_preset(draw_preset, draw_box, provider, rng)
        resolved_draw_title = title
        traj = composer.compose_drawing(strokes, start_hover_z=0.004, section_pause_s=0.12)
        header_text = f"Sketch:  {title}"
        mode_desc = f"Drawing ({title})"
    else:
        prob_str = problem if (problem and problem.strip()) else "x^2 - 5x + 6 = 0"
        resolved_prob_str = prob_str
        if (llm_url and llm_model) or brain_mode in ("llm", "vibe"):
            b_mode = brain_mode if brain_mode in ("llm", "vibe") else "llm"
            brain = PenBrain(mode=b_mode, llm_url=llm_url, llm_model=llm_model, llm_key=llm_key)
            p_plan = brain.plan(prob_str, include_diagram=include_diagram)
            for vnote in p_plan.verification_notes:
                print(f"Brain note: {vnote}")
            latex_lines = p_plan.latex_lines
            diagram_obj = p_plan.diagram if include_diagram else None
            header_text = p_plan.header_text
        else:
            plan = solve_math_problem(prob_str, include_diagram=include_diagram)
            latex_lines = [st.latex for st in plan.steps]
            diagram_obj = plan.diagram if include_diagram else None
            header_text = plan.question_text
        traj = composer.compose(
            latex_lines=latex_lines,
            diagram=diagram_obj,
            char_h=0.010,
            start_hover_z=0.004,
        )
        show_graph_label = bool(include_diagram and diagram_obj is not None)
        mode_desc = f"Problem ({header_text})"

    n_steps = len(traj.targets)
    print(f"Mode: {mode_desc} | Style: {active_style} | Camera: {camera} | Paper: {resolved_paper_style}")
    print(f"Planned {n_steps} physics steps ({n_steps * dt:.2f} s).")

    ctrl = HumanPenImpedanceController(model, paper_pos, nib_radius=NIB_RADIUS, seed=seed)
    start_tip = np.array(
        [traj.targets[0, 0], traj.targets[0, 1], traj.targets[0, 2] + NIB_RADIUS],
        dtype=float,
    )
    ctrl.reset_pen_pose(data, start_tip)
    mujoco.mj_forward(model, data)

    # Brief 60 ms settle at initial hover target
    n_settle = max(1, int(round(0.060 / dt)))
    zero_vec = np.zeros(3, dtype=float)
    for _ in range(n_settle):
        ctrl.step_control(
            data,
            traj.targets[0],
            pen_down=False,
            target_force_n=0.0,
            tip_vel_ff=zero_vec,
            tip_acc_ff=zero_vec,
            t_sec=0.0,
            is_paused=True,
        )
        mujoco.mj_step(model, data)

    vels, accs = compute_trajectory_derivatives(traj.targets, dt)
    vel_norms = np.linalg.norm(vels, axis=1)

    # Precompute ±50 ms windows around trajectory pause markers
    near_pause_event = np.zeros(n_steps, dtype=bool)
    pause_half_win = max(1, int(round(0.050 / dt)))
    for ev_step, ev_label in traj.events:
        if "pause" in ev_label.lower():
            lo = max(0, int(ev_step) - pause_half_win)
            hi = min(n_steps, int(ev_step) + pause_half_win + 1)
            near_pause_event[lo:hi] = True

    tex_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TEXTURE, "paper_tex")
    tex_w, tex_h = int(model.tex_width[tex_id]), int(model.tex_height[tex_id])
    tex_adr = int(model.tex_adr[tex_id])
    canvas_w, canvas_h = tex_w * 2, tex_h * 2

    paper_canvas = Image.new("RGB", (canvas_w, canvas_h), (247, 245, 237))
    _draw_paper_background(
        paper_canvas,
        style=resolved_paper_style,
        header_text=header_text,
        paper_pos=paper_pos,
        paper_half=paper_half,
        show_graph_label=show_graph_label,
    )
    draw = ImageDraw.Draw(paper_canvas)

    is_follow_cam = camera == "follow_cam"
    follow_offset = (
        _compute_initial_cam_offset(model, cam_id, float(paper_pos[2]), start_tip)
        if is_follow_cam
        else None
    )
    follow_target = data.site_xpos[ctrl.s_pen_tip].copy()

    renderer = mujoco.Renderer(model, height=720, width=1280) if render_video else None
    writer = None
    if out_video is None or not str(out_video).strip() or str(out_video).strip().lower() == "auto":
        resolved_out_video = _auto_video_filename(
            problem=resolved_prob_str or problem,
            ask=ask,
            ask_task_type=ask_task_type,
            write_text=write_text,
            draw_preset=draw_preset,
            draw_title=resolved_draw_title,
            showcase=showcase,
        )
    else:
        resolved_out_video = str(out_video).strip()
    video_path = resolved_out_video if os.path.isabs(resolved_out_video) else os.path.join(out_dir, resolved_out_video)
    if render_video:
        video_parent = os.path.dirname(os.path.abspath(video_path))
        if video_parent:
            os.makedirs(video_parent, exist_ok=True)
        writer = imageio.get_writer(video_path, fps=30, codec="libx264", quality=8)

    render_every = max(1, int(round(1.0 / (30.0 * dt))))
    mid_step = n_steps // 2
    mid_saved = False
    final_frame: np.ndarray | None = None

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
    barrel_axes: list[np.ndarray] = []
    max_qvel = 0.0

    t0 = time.time()
    for step in range(n_steps):
        pen_down = bool(traj.pen_down[step])
        is_paused = (not pen_down) and (vel_norms[step] < 1e-4 or bool(near_pause_event[step]))

        ctrl.step_control(
            data,
            traj.targets[step],
            pen_down=pen_down,
            target_force_n=float(traj.forces[step]),
            tip_vel_ff=vels[step],
            tip_acc_ff=accs[step],
            t_sec=step * dt,
            is_paused=is_paused,
        )
        mujoco.mj_step(model, data)

        if not np.all(np.isfinite(data.qpos)) or not np.all(np.isfinite(data.qvel)):
            raise FloatingPointError(f"Non-finite MuJoCo state encountered at step {step}.")

        max_qvel = max(max_qvel, float(np.max(np.abs(data.qvel))))
        barrel_axes.append(data.xmat[ctrl.pen_body_id].reshape(3, 3)[:, 2].copy())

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
                max_hover_drag_mm = _flush_hover_run(cur_hover_run, max_hover_drag_mm)
                down_contacts_fn += 1
                forces_down.append(fn)
            else:
                hover_contacts += 1
                cur_hover_run.append(cpos[:2].copy())

            px_coord = _world_to_pixel(cpos[:2], paper_pos, paper_half, canvas_w, canvas_h)
            width_px = max(3, int(round(3.6 + 1.8 * min(fn, 1.5))))
            shade = int(np.clip(round(12.0 * min(fn, 1.2)), 0, 14))
            ink_rgb = (24 - shade // 2, 44 - shade // 2, 124 - shade)
            if prev_px is not None and np.hypot(px_coord[0] - prev_px[0], px_coord[1] - prev_px[1]) < 40.0:
                draw.line([prev_px, px_coord], fill=ink_rgb, width=width_px)
                r = width_px * 0.45
                draw.ellipse([px_coord[0] - r, px_coord[1] - r, px_coord[0] + r, px_coord[1] + r], fill=ink_rgb)
            else:
                r = max(2.0, width_px * 0.5)
                draw.ellipse([px_coord[0] - r, px_coord[1] - r, px_coord[0] + r, px_coord[1] + r], fill=ink_rgb)
            prev_px = px_coord
        else:
            max_hover_drag_mm = _flush_hover_run(cur_hover_run, max_hover_drag_mm)
            prev_px = None

        if pen_down:
            tip_pos = data.site_xpos[ctrl.s_pen_tip]
            tip_errors.append(float(np.linalg.norm(tip_pos[:2] - traj.targets[step, :2])))

        if render_video and renderer is not None and writer is not None and (step % render_every == 0 or step == n_steps - 1):
            if is_follow_cam and follow_offset is not None and int(model.cam_mode[cam_id]) == 0:
                nib_now = data.site_xpos[ctrl.s_pen_tip]
                follow_target = 0.78 * follow_target + 0.22 * nib_now
                model.cam_pos[cam_id] = follow_target + follow_offset

            tex_img = paper_canvas.resize((tex_w, tex_h), Image.Resampling.BILINEAR)
            arr = np.asarray(tex_img, dtype=np.uint8)
            model.tex_data[tex_adr : tex_adr + tex_w * tex_h * 3] = arr.reshape(-1)
            mujoco.mjr_uploadTexture(model, renderer._mjr_context, tex_id)

            renderer.update_scene(data, camera=camera)
            frame = renderer.render()
            writer.append_data(frame)
            final_frame = frame

            if not mid_saved and step >= mid_step:
                Image.fromarray(frame).save(os.path.join(out_dir, "preview_mid.png"))
                mid_saved = True

    max_hover_drag_mm = _flush_hover_run(cur_hover_run, max_hover_drag_mm)

    if final_frame is not None:
        Image.fromarray(final_frame).save(os.path.join(out_dir, "preview_final.png"))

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
    pen_tilt_range_deg = _compute_pen_tilt_range_deg(barrel_axes)

    print(
        f"Done in {elapsed:.1f}s | "
        f"Mean XY err: {mean_err_mm:.3f} mm | Median: {median_err_mm:.3f} mm | P95: {p95_err_mm:.3f} mm | "
        f"Contact fn>0.05: {cov_fn:.1f}% | Contact touch: {cov_touch:.1f}% | Active-stroke touch: {active_cov:.1f}% | "
        f"Hover grazing: {hover_drag:.2f}% | Max hover drag: {max_hover_drag_mm:.2f} mm | "
        f"Mean Fn: {mean_fn:.2f} N | Max |qvel|: {max_qvel:.2f} rad/s | Tilt range: {pen_tilt_range_deg:.2f} deg"
    )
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
        "pen_tilt_range_deg": pen_tilt_range_deg,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run arm-free physical MuJoCo pen handwriting & sketching simulation.")
    parser.add_argument("--problem", type=str, default="x^2 - 5x + 6 = 0", help="Math equation, integral, geometry, or plot prompt.")
    parser.add_argument("--ask", type=str, default=None, help="Free-form Turkish/English prompt routed via hybrid PenBrain.")
    parser.add_argument("--brain", choices=["auto", "llm", "vibe", "offline"], default="auto", help="Cognitive brain backend mode.")
    parser.add_argument("--check-brain", action="store_true", help="Inspect available local/cloud LLM brain backends and exit.")
    parser.add_argument("--write", type=str, default=None, help="Free-form English/Turkish prose text to write.")
    parser.add_argument("--draw", type=str, default=None, help="Freehand drawing preset name (see --list-drawings).")
    parser.add_argument("--draw-json", type=str, default=None, help="Custom drawing JSON file path or inline JSON string.")
    parser.add_argument("--showcase", action="store_true", help="Run full mixed-page showcase (bilingual text + calculus + sketch).")
    parser.add_argument("--list-drawings", action="store_true", help="List available drawing presets and exit.")
    parser.add_argument("--no-diagram", action="store_true", help="Disable right-column vector diagram in problem mode.")
    parser.add_argument("--no-video", action="store_true", help="Skip 3D video rendering for fast physics verification.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for handwriting & posture variation.")
    parser.add_argument("--out-dir", type=str, default=None, help="Output directory for video and PNG artifacts.")
    parser.add_argument(
        "--out-video",
        type=str,
        default=None,
        help="Output video filename or path (default: auto-named from task).",
    )
    parser.add_argument("--style", choices=["auto", "neural", "procedural"], default="auto", help="Allograph provider style.")
    parser.add_argument("--style-temp", type=float, default=0.25, help="Per-glyph neural style variation std.")
    parser.add_argument("--llm-url", type=str, default=None, help="OpenAI-compatible LLM chat completions URL.")
    parser.add_argument("--llm-model", type=str, default=None, help="LLM model name for --llm-url.")
    parser.add_argument("--llm-key", type=str, default=None, help="Optional API key for --llm-url.")
    parser.add_argument("--camera", type=str, default="reader_cam", help="MuJoCo camera name (e.g. reader_cam, follow_cam, top_cam).")
    parser.add_argument(
        "--paper-style",
        choices=["auto", "exam", "ruled", "sketch", "blank"],
        default="auto",
        help="Printed paper stationary layout.",
    )
    return parser


def main() -> None:
    parser = _build_arg_parser()
    args = parser.parse_args()

    if args.check_brain:
        from pen_brain import format_brain_status

        print(format_brain_status(llm_url=args.llm_url, llm_model=args.llm_model, llm_key=args.llm_key))
        return

    if args.list_drawings:
        from drawing_engine import list_drawing_presets

        print("Available drawing presets:")
        for name in list_drawing_presets():
            print(f"  - {name}")
        return

    run_pen_simulation(
        problem=args.problem,
        ask=args.ask,
        brain_mode=args.brain,
        write_text=args.write,
        draw_preset=args.draw,
        draw_json=args.draw_json,
        showcase=args.showcase,
        include_diagram=not args.no_diagram,
        render_video=not args.no_video,
        seed=args.seed,
        out_dir=args.out_dir,
        out_video=args.out_video,
        style_mode=args.style,
        style_temp=args.style_temp,
        llm_url=args.llm_url,
        llm_model=args.llm_model,
        llm_key=args.llm_key,
        camera=args.camera,
        paper_style=args.paper_style,
    )


if __name__ == "__main__":
    main()
