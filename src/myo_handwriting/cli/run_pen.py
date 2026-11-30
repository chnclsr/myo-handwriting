"""Run unified arm-free MuJoCo physical pen handwriting, writing, and sketching simulation."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
import re
import sys
import time
from pathlib import Path
import imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from myo_handwriting.pen.live_pen_view import LivePenScene, LivePenView, LiveViewClosed
from myo_handwriting.writing.pen_art import board_ink_map, pen_paths_to_strokes
from myo_handwriting.writing.stroke_pacing import INK_FORCE_N, StrokePacer

for _stream in (sys.stdout, sys.stderr):
    # Math output (Sigma, lambda, ...) must survive non-UTF Windows console code pages.
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass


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
    from myo_handwriting.writing.allograph_engine import HumanStyleAllographProvider
    from myo_handwriting.writing.neural_allograph import NeuralAllographProvider

    ckpt_path = os.path.join(proj_dir, "models", "neural_allograph.pt")
    use_neural = (style_mode == "neural") or (style_mode == "auto" and os.path.exists(ckpt_path))
    if use_neural and os.path.exists(ckpt_path):
        provider = NeuralAllographProvider(checkpoint_path=ckpt_path, style_seed=seed, style_temp=style_temp)
        return provider, f"neural (temp={style_temp:.2f})"
    return HumanStyleAllographProvider(), "procedural"


def _resolve_paper_style(
    paper_style: str,
    showcase: bool,
    draw_preset: str | None,
    draw_json: str | None,
) -> str:
    """Resolve 'auto' paper_style to mode-appropriate stationary layout."""
    if paper_style != "auto":
        return paper_style
    if showcase:
        return "exam"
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
    page_number: int = 1,
    page_count: int = 1,
) -> None:
    """Render subtle exam, ruled notebook, or sketchbook markings onto the A4 canvas."""
    if style in ("blank", "whiteboard"):
        return

    w, h = paper_img.size
    draw = ImageDraw.Draw(paper_img)
    scale = w / 1480.0
    font = _load_header_font(int(round(30 * scale)))
    sub_font = _load_header_font(int(round(18 * scale)))
    px, py = float(paper_pos[0]), float(paper_pos[1])

    if style == "booklet":
        left, right = int(w * 0.06), int(w * 0.94)
        top, divider = int(h * 0.055), int(h * 0.18)
        draw.text((left, int(h * 0.018)), f"Question {page_number} / {page_count}", font=sub_font, fill=(75, 86, 100))
        words = header_text.split()
        for size in range(int(31 * scale), int(14 * scale) - 1, -1):
            font = _load_header_font(size)
            lines = []
            line = ""
            for word in words:
                candidate = f"{line} {word}" if line else word
                if line and draw.textlength(candidate, font=font) > right - left:
                    lines.append(line)
                    line = word
                else:
                    line = candidate
            lines.append(line)
            label = "\n".join(lines)
            bounds = draw.multiline_textbbox((left, top), label, font=font)
            if bounds[2] <= right and bounds[3] < divider - 4:
                draw.multiline_text((left, top), label, font=font, fill=(30, 35, 44))
                break
        else:
            raise ValueError("The printed question is too long to fit in the page header.")
        draw.line((left, divider, right, divider), fill=(200, 205, 212), width=max(1, round(scale)))
        return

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
    pacing: str = "adaptive",
    play_speed: float = 1.0,
    page_number: int = 1,
    page_count: int = 1,
    live_view: LivePenView | None = None,
    live_scene: LivePenScene | None = None,
) -> dict[str, float]:
    """Execute an arm-free 6-DOF physical pen simulation in MuJoCo and return tracking/contact metrics."""
    from myo_handwriting.writing.drawing_engine import compose_custom_drawing, compose_drawing_preset
    from myo_handwriting.writing.math_composer import PageComposer
    from myo_handwriting.brain.pen_brain import PenBrain
    from myo_handwriting.pen.pen_controller import HumanPenImpedanceController, compute_trajectory_derivatives
    from myo_handwriting.pen.pen_scene import NIB_RADIUS, PAPER_DEFAULT_HALF, PAPER_DEFAULT_POS, build_pen_only_xml, prepare_pen_model
    from myo_handwriting.brain.problem_solver import solve_math_problem

    if write_text is not None:
        raise ValueError("Dictation is disabled. Supply a question with --ask or --booklet.")
    from myo_handwriting.paths import PROJECT_ROOT

    proj_dir = str(PROJECT_ROOT)
    if out_dir is None:
        out_dir = str(PROJECT_ROOT / "runs")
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
    if pacing not in ("adaptive", "fixed"):
        raise ValueError(f"Unknown pen pacing mode: {pacing}")
    if play_speed <= 0.0:
        raise ValueError("Playback speed must be a positive multiplier.")
    pacer = StrokePacer(dt) if pacing == "adaptive" else None
    rng = np.random.default_rng(seed)
    composer = PageComposer(paper_pos=paper_pos, dt=dt, provider=provider, seed=seed)

    # Compose mode-specific trajectory & header
    resolved_paper_style = _resolve_paper_style(paper_style, showcase, draw_preset, draw_json)
    show_graph_label = False
    ask_task_type: str | None = None
    resolved_draw_title: str | None = None
    resolved_prob_str: str | None = None
    sketch = None

    if showcase:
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
        question = ask if ask is not None else problem
        if question is None or not question.strip():
            raise ValueError("A question page needs a question.")
        brain = PenBrain(mode=brain_mode, llm_url=llm_url, llm_model=llm_model, llm_key=llm_key)
        plan = brain.solve_question(question, include_diagram=include_diagram, allow_drawing=ask is not None)
        header_text = question
        resolved_prob_str = question
        ask_task_type = plan.task_type
        resolved_paper_style = plan.paper_style
        print(question)
        if plan.task_type == "draw":
            sketch = plan.sketch
            draw_box = (px - 0.082, py - 0.082, px + 0.082, py + 0.082)
            strokes = pen_paths_to_strokes(sketch.paths, draw_box)
            traj = composer.compose_drawing(strokes)
            mode_desc = f"Model-controlled drawing ({plan.brain_source})"
            print(f"Drawing pass 1/3: {len(sketch.paths)} outline strokes.")
            upper_ink_limit = paper_half[1]
        else:
            status = "Unsolved question" if plan.task_type == "unsolved" else "Question"
            mode_desc = f"{status} {page_number}/{page_count} ({plan.brain_source})"
            for line in plan.text_blocks:
                print(line)
            drawing_strokes = None
            if plan.drawing_spec:
                box = (px + 0.016, py - 0.088, px + 0.130, py + 0.060)
                _, drawing_strokes = compose_custom_drawing(plan.drawing_spec, box, provider, rng)
            traj = composer.compose_mixed_page(text_blocks=plan.text_blocks, drawing_strokes=drawing_strokes,
                                              char_h=0.0065, thinking_pause_s=0.25)
            upper_ink_limit = 0.065
        written = traj.targets[traj.pen_down, :2] - paper_pos[:2]
        if (not len(written) or np.any(np.abs(written[:, 0]) > paper_half[0])
                or np.any(written[:, 1] > upper_ink_limit) or np.any(written[:, 1] < -paper_half[1])):
            raise ValueError("The pen plan has no strokes or extends outside its writing area.")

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

    def motion_inputs(trajectory):
        vels, accs = compute_trajectory_derivatives(trajectory.targets, dt)
        pause_windows = np.zeros(len(trajectory.targets), dtype=bool)
        pause_half_win = max(1, int(round(0.050 / dt)))
        for event_step, label in trajectory.events:
            if "pause" in label.lower():
                lo = max(0, event_step - pause_half_win)
                hi = event_step + pause_half_win + 1
                pause_windows[lo:hi] = True
        return vels, accs, np.linalg.norm(vels, axis=1), pause_windows

    vels, accs, vel_norms, near_pause_event = motion_inputs(traj)

    tex_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TEXTURE, "paper_tex")
    tex_w, tex_h = int(model.tex_width[tex_id]), int(model.tex_height[tex_id])
    tex_adr = int(model.tex_adr[tex_id])
    tex_view = model.tex_data[tex_adr : tex_adr + tex_w * tex_h * 3].reshape(tex_h, tex_w, 3)
    canvas_w, canvas_h = tex_w * 2, tex_h * 2

    white_surface = resolved_paper_style in ("booklet", "whiteboard")
    paper_canvas = Image.new("RGB", (canvas_w, canvas_h), "white" if white_surface else (247, 245, 237))
    _draw_paper_background(
        paper_canvas,
        style=resolved_paper_style,
        header_text=header_text,
        paper_pos=paper_pos,
        paper_half=paper_half,
        show_graph_label=show_graph_label,
        page_number=page_number, page_count=page_count,
    )
    draw = ImageDraw.Draw(paper_canvas)
    if sketch is not None:
        x0, y1 = _world_to_pixel(np.array(draw_box[:2]), paper_pos, paper_half, canvas_w, canvas_h)
        x1, y0 = _world_to_pixel(np.array(draw_box[2:]), paper_pos, paper_half, canvas_w, canvas_h)
        sketch_crop = tuple(round(value) for value in (x0, y0, x1, y1))

    is_follow_cam = camera == "follow_cam"
    follow_offset = (
        _compute_initial_cam_offset(model, cam_id, float(paper_pos[2]), start_tip)
        if is_follow_cam
        else None
    )
    follow_target = data.site_xpos[ctrl.s_pen_tip].copy()

    renderer = None
    writer = None
    if out_video is None or not str(out_video).strip() or str(out_video).strip().lower() == "auto":
        resolved_out_video = _auto_video_filename(
            problem=resolved_prob_str or problem,
            ask=ask,
            ask_task_type=ask_task_type,
            draw_preset=draw_preset,
            draw_title=resolved_draw_title,
            showcase=showcase,
        )
    else:
        resolved_out_video = str(out_video).strip()
    video_path = resolved_out_video if os.path.isabs(resolved_out_video) else os.path.join(out_dir, resolved_out_video)
    frame_dt = 1.0 / 30.0
    live_title = f"MuJoCo · Canlı kamera · {page_number}/{page_count} · {camera}"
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
    step = 0  # Planned sample. Physics time advances even while a sample is held.
    tick = 0
    holding = False
    down_ticks = 0
    paper_full_dirty = True
    dirty_box: list[int] | None = None
    live_display = live_scene if live_scene is not None else live_view
    try:
        if render_video or live_view is not None:
            renderer = mujoco.Renderer(model, height=720, width=1280)
        if render_video:
            os.makedirs(os.path.dirname(os.path.abspath(video_path)), exist_ok=True)
            writer = imageio.get_writer(video_path, fps=30, codec="libx264", quality=8)
        if live_scene is not None:
            live_scene.begin_page(model, data, paper_pos)
        live_start = time.monotonic()
        current_speed = float(live_scene.speed if live_scene is not None else play_speed)
        playback_t = 0.0
        next_frame_t = 0.0
        while True:
            if step == n_steps:
                if sketch is None or sketch.completed_passes == 3:
                    break
                print(f"Model reviewing board for pass {sketch.completed_passes + 1}/3.", flush=True)
                ink_map = board_ink_map(paper_canvas.crop(sketch_crop))
                if live_display is None:
                    paths = brain.continue_sketch(question, sketch, ink_map)
                else:
                    with ThreadPoolExecutor(max_workers=1) as executor:
                        response = executor.submit(brain.continue_sketch, question, sketch, ink_map)
                        while not response.done():
                            live_display.poll()
                            time.sleep(0.05)
                        paths = response.result()
                sketch.completed_passes += 1
                if not paths:
                    break
                strokes = pen_paths_to_strokes(paths, draw_box)
                sketch.paths.extend(paths)
                print(f"Drawing pass {sketch.completed_passes}/3: {len(paths)} strokes.", flush=True)
                hover = data.site_xpos[ctrl.s_pen_tip].copy()
                hover[2] -= NIB_RADIUS
                traj = composer.compose_drawing(strokes, from_hover=hover)
                n_steps = len(traj.targets)
                vels, accs, vel_norms, near_pause_event = motion_inputs(traj)
                step = 0
                live_start = time.monotonic() - playback_t

            if live_scene is not None and live_scene.speed != current_speed:
                current_speed = live_scene.speed
                print(f"[speed] {round(current_speed, 2):g}x", flush=True)

            pen_down = bool(traj.pen_down[step])
            is_paused = (not pen_down) and (vel_norms[step] < 1e-4 or bool(near_pause_event[step]))

            ctrl.step_control(
                data,
                traj.targets[step],
                pen_down=pen_down,
                target_force_n=float(traj.forces[step]),
                tip_vel_ff=zero_vec if holding else vels[step],
                tip_acc_ff=zero_vec if holding else accs[step],
                t_sec=tick * dt,
                is_paused=is_paused,
            )
            mujoco.mj_step(model, data)

            if not np.all(np.isfinite(data.qpos)) or not np.all(np.isfinite(data.qvel)):
                raise FloatingPointError(f"Non-finite MuJoCo state encountered at step {step}.")

            max_qvel = max(max_qvel, float(np.max(np.abs(data.qvel))))
            barrel_axes.append(data.xmat[ctrl.pen_body_id].reshape(3, 3)[:, 2].copy())

            is_active_stroke = bool(
                pen_down
                and not holding
                and step > 0
                and traj.pen_down[step - 1]
                and math.hypot(
                    float(traj.targets[step, 0] - traj.targets[step - 1, 0]),
                    float(traj.targets[step, 1] - traj.targets[step - 1, 1]),
                ) > 1e-7
            )
            if is_active_stroke:
                active_down_steps += 1

            touching, cpos, fn = ctrl.get_nib_contact(data)
            if pen_down and touching:
                down_contacts_touch += 1
                if is_active_stroke:
                    active_down_touch += 1

            # Physical contact ink deposition ONLY from genuine MuJoCo nib-to-paper contact
            if touching and fn > INK_FORCE_N:
                if pen_down:
                    max_hover_drag_mm = _flush_hover_run(cur_hover_run, max_hover_drag_mm)
                    down_contacts_fn += 1
                    forces_down.append(fn)
                else:
                    hover_contacts += 1
                    cur_hover_run.append(cpos[:2].copy())

                px_coord = _world_to_pixel(cpos[:2], paper_pos, paper_half, canvas_w, canvas_h)
                width_px = max(3, int(round(3.6 + 1.8 * min(fn, 1.5))))
                shade = max(0, min(14, int(round(12.0 * min(fn, 1.2)))))
                ink_rgb = (24 - shade // 2, 44 - shade // 2, 124 - shade)
                connected = prev_px is not None and math.hypot(px_coord[0] - prev_px[0], px_coord[1] - prev_px[1]) < 40.0
                if connected:
                    draw.line([prev_px, px_coord], fill=ink_rgb, width=width_px)
                    r = width_px * 0.45
                    draw.ellipse([px_coord[0] - r, px_coord[1] - r, px_coord[0] + r, px_coord[1] + r], fill=ink_rgb)
                else:
                    r = max(2.0, width_px * 0.5)
                    draw.ellipse([px_coord[0] - r, px_coord[1] - r, px_coord[0] + r, px_coord[1] + r], fill=ink_rgb)
                pad = max(width_px, r) + 4.0
                if connected and prev_px is not None:
                    cx0 = min(prev_px[0], px_coord[0]) - pad
                    cy0 = min(prev_px[1], px_coord[1]) - pad
                    cx1 = max(prev_px[0], px_coord[0]) + pad
                    cy1 = max(prev_px[1], px_coord[1]) + pad
                else:
                    cx0 = px_coord[0] - pad
                    cy0 = px_coord[1] - pad
                    cx1 = px_coord[0] + pad
                    cy1 = px_coord[1] + pad
                tx0 = max(0, int(cx0 // 2))
                ty0 = max(0, int(cy0 // 2))
                tx1 = min(tex_w, int(cx1 // 2) + 2)
                ty1 = min(tex_h, int(cy1 // 2) + 2)
                if tx1 > tx0 and ty1 > ty0:
                    if dirty_box is None:
                        dirty_box = [tx0, ty0, tx1, ty1]
                    else:
                        if tx0 < dirty_box[0]:
                            dirty_box[0] = tx0
                        if ty0 < dirty_box[1]:
                            dirty_box[1] = ty0
                        if tx1 > dirty_box[2]:
                            dirty_box[2] = tx1
                        if ty1 > dirty_box[3]:
                            dirty_box[3] = ty1
                prev_px = px_coord
            else:
                max_hover_drag_mm = _flush_hover_run(cur_hover_run, max_hover_drag_mm)
                prev_px = None

            tip_pos = data.site_xpos[ctrl.s_pen_tip]
            xy_error_m = math.hypot(
                float(tip_pos[0] - traj.targets[step, 0]),
                float(tip_pos[1] - traj.targets[step, 1]),
            )
            if pen_down:
                down_ticks += 1
                tip_errors.append(xy_error_m)

            holding = pacer.needs_hold(step, pen_down, xy_error_m, fn) if pacer else False
            last_tick = step == n_steps - 1 and not holding

            if (renderer is not None or live_scene is not None) and (playback_t >= next_frame_t - 1e-9 or last_tick):
                texture_updated = False
                if paper_full_dirty:
                    tex_img = paper_canvas.resize((tex_w, tex_h), Image.Resampling.BILINEAR)
                    tex_view[:] = np.asarray(tex_img, dtype=np.uint8)
                    paper_full_dirty = False
                    dirty_box = None
                    texture_updated = True
                elif dirty_box is not None:
                    tx0, ty0, tx1, ty1 = dirty_box
                    tex_patch = paper_canvas.crop((tx0 * 2, ty0 * 2, tx1 * 2, ty1 * 2)).resize(
                        (tx1 - tx0, ty1 - ty0), Image.Resampling.BILINEAR
                    )
                    tex_view[ty0:ty1, tx0:tx1] = np.asarray(tex_patch, dtype=np.uint8)
                    dirty_box = None
                    texture_updated = True

                if texture_updated and renderer is not None:
                    mujoco.mjr_uploadTexture(model, renderer._mjr_context, tex_id)

                if renderer is not None:
                    if is_follow_cam and follow_offset is not None and int(model.cam_mode[cam_id]) == 0:
                        nib_now = data.site_xpos[ctrl.s_pen_tip]
                        follow_target = 0.78 * follow_target + 0.22 * nib_now
                        model.cam_pos[cam_id] = follow_target + follow_offset

                    renderer.update_scene(data, camera=camera)
                    frame = renderer.render()
                    if writer is not None:
                        writer.append_data(frame)
                        final_frame = frame
                        if not mid_saved and step >= mid_step:
                            Image.fromarray(frame).save(os.path.join(out_dir, "preview_mid.png"))
                            mid_saved = True
                    if live_view is not None:
                        live_view.show(frame, live_title)

                if live_scene is not None:
                    live_scene.show(tex_id if texture_updated else None)

                while next_frame_t <= playback_t + 1e-9:
                    next_frame_t += frame_dt

                if live_display is not None:
                    now = time.monotonic()
                    remaining = live_start + playback_t - now
                    if remaining > 0:
                        time.sleep(remaining)
                    elif remaining < -0.1:
                        live_start = now - playback_t

            playback_t += dt / current_speed
            tick += 1
            if not holding:
                step += 1
    except (ValueError, RuntimeError, LiveViewClosed):
        if sketch is not None and down_contacts_fn:
            partial_path = os.path.join(out_dir, "partial_ink.png")
            paper_canvas.resize((tex_w, tex_h), Image.Resampling.LANCZOS).save(partial_path)
            print(f"Saved unfinished drawing: {partial_path}")
        raise
    finally:
        if writer is not None:
            writer.close()
        if renderer is not None:
            renderer.close()

    max_hover_drag_mm = _flush_hover_run(cur_hover_run, max_hover_drag_mm)

    if final_frame is not None:
        Image.fromarray(final_frame).save(os.path.join(out_dir, "preview_final.png"))

    ink_img = paper_canvas.resize((tex_w, tex_h), Image.Resampling.LANCZOS)
    ink_path = os.path.join(out_dir, "physical_ink.png")
    ink_img.save(ink_path)

    elapsed = time.time() - t0
    n_down = max(down_ticks, 1)
    n_up = max(tick - down_ticks, 1)
    correction_count = pacer.corrections if pacer else 0
    correction_time = pacer.extra_steps * dt if pacer else 0.0
    print(f"Stroke pacing: {pacing} | Holds: {correction_count} | Extra time: {correction_time:.3f} s")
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
        "pacing_holds": correction_count,
        "pacing_extra_s": correction_time,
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
    parser.add_argument("--booklet", metavar="FILE", help="UTF-8 question file, one question per nonempty line.")
    parser.add_argument("--problem", type=str, default=None, help="Math equation, integral, geometry, or plot prompt.")
    parser.add_argument("--ask", type=str, default=None, help="A question to solve or a subject to sketch.")
    parser.add_argument("--brain", choices=["auto", "llm", "vibe", "offline"], default="auto", help="Cognitive brain backend mode.")
    parser.add_argument("--check-brain", action="store_true", help="Inspect available local/cloud LLM brain backends and exit.")
    parser.add_argument("--draw", type=str, default=None, help="Freehand drawing preset name (see --list-drawings).")
    parser.add_argument("--draw-json", type=str, default=None, help="Custom drawing JSON file path or inline JSON string.")
    parser.add_argument("--showcase", action="store_true", help="Run full mixed-page showcase (bilingual text + calculus + sketch).")
    parser.add_argument("--list-drawings", action="store_true", help="List available drawing presets and exit.")
    parser.add_argument("--no-diagram", action="store_true", help="Disable right-column vector diagram in problem mode.")
    live_modes = parser.add_mutually_exclusive_group()
    live_modes.add_argument("--live", action="store_true", help="Watch the selected camera in a 2D window.")
    live_modes.add_argument("--live-3d", action="store_true", help="Explore the live MuJoCo scene with a mouse-controlled camera.")
    parser.add_argument("--no-video", action="store_true", help="Skip saving an MP4.")
    parser.add_argument("--pacing", choices=["adaptive", "fixed"], default="adaptive", help="Pen stroke timing: wait for nib feedback or follow the original schedule.")
    parser.add_argument("--speed", type=float, default=1.0, help="Playback and video speed multiplier (e.g. 2 = pen writes twice as fast).")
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
        from myo_handwriting.brain.pen_brain import format_brain_status

        print(format_brain_status(llm_url=args.llm_url, llm_model=args.llm_model, llm_key=args.llm_key))
        return

    if args.list_drawings:
        from myo_handwriting.writing.drawing_engine import list_drawing_presets

        print("Available drawing presets:")
        for name in list_drawing_presets():
            print(f"  - {name}")
        return

    run_pen_cli(args, parser)


def run_pen_cli(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    tasks = [args.booklet, args.ask, args.problem, args.draw, args.draw_json]
    if sum(item is not None for item in tasks) + int(args.showcase) > 1:
        parser.error("Choose one question, booklet, drawing, or showcase.")
    from myo_handwriting.paths import EXAMPLES_DIR, PROJECT_ROOT, RUNS_DIR

    is_booklet = args.booklet is not None or not (any(t is not None for t in tasks) or args.showcase)
    if is_booklet:
        if args.booklet is not None:
            source = Path(args.booklet)
        elif (EXAMPLES_DIR / "questions.txt").exists():
            source = EXAMPLES_DIR / "questions.txt"
        else:
            source = PROJECT_ROOT / "questions.txt"
        try:
            questions = [line.strip() for line in source.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
        except (OSError, UnicodeError) as exc:
            parser.error(str(exc))
        if not questions:
            parser.error("The booklet contains no questions.")
        if len(questions) > 1 and args.out_video and Path(args.out_video).name != args.out_video:
            parser.error("For a booklet, use a video filename and choose the directory with --out-dir.")
    else:
        questions = [args.ask if args.ask is not None else args.problem]

    live_view = LivePenView() if args.live else None
    live_scene = LivePenScene(initial_speed=args.speed) if args.live_3d else None
    try:
        for number, question in enumerate(questions, start=1):
            directory = args.out_dir
            if is_booklet:
                root = Path(directory) if directory else RUNS_DIR / source.stem
                directory = str(root / f"page_{number:03d}")
            elif question and directory is None:
                directory = str(RUNS_DIR / ("question_" + _slugify_task(question)))
            try:
                run_pen_simulation(
                    problem=question, ask=args.ask, brain_mode=args.brain, draw_preset=args.draw,
                    draw_json=args.draw_json, showcase=args.showcase, include_diagram=not args.no_diagram,
                    render_video=not args.no_video, seed=args.seed, out_dir=directory,
                    out_video=args.out_video, style_mode=args.style, style_temp=args.style_temp,
                    llm_url=args.llm_url, llm_model=args.llm_model, llm_key=args.llm_key,
                    camera=args.camera or "reader_cam", paper_style=args.paper_style, pacing=args.pacing,
                    play_speed=args.speed,
                    page_number=number, page_count=len(questions), live_view=live_view, live_scene=live_scene,
                )
            except (ValueError, RuntimeError) as exc:
                parser.exit(1, f"Page {number} failed: {exc}\n")
        active_view = live_scene if live_scene is not None else live_view
        if active_view is not None:
            active_view.wait_until_closed()
    except LiveViewClosed:
        print("Live viewer closed. Simulation stopped.")
    finally:
        if live_view is not None:
            live_view.close()
        if live_scene is not None:
            live_scene.close()


if __name__ == "__main__":
    main()
