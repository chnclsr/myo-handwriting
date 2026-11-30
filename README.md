<div align="center">

# 🖋️ Myo-Handwriting

### *Where language models pick up the pen.*

**From tokens to torque — LLMs controlling a physical pen on a 500 Hz MuJoCo whiteboard.**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776ab?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![MuJoCo 3](https://img.shields.io/badge/Physics-MuJoCo%203-2d3142?style=flat-square)](https://github.com/google-deepmind/mujoco)
[![MyoSuite](https://img.shields.io/badge/Biomechanics-MyoSuite-bf4520?style=flat-square)](https://github.com/MyoHub/myosuite)
[![PyTorch](https://img.shields.io/badge/Neural%20Allographs-PyTorch-ee4c2c?style=flat-square&logo=pytorch&logoColor=white)](https://github.com/pytorch/pytorch)
[![Control Rate](https://img.shields.io/badge/Simulation-500%20Hz%20Closed--Loop-4f5d75?style=flat-square)](#step-by-step-engineering-walkthrough)

</div>

<p align="center">
  <img src="assets/images/hero_demo.gif" alt="Autonomous 6-DOF MuJoCo pen reading a printed question and writing the step-by-step solution" width="960" />
</p>

> **Not a GenAI video.** Every frame above is a direct virtual-camera recording from a real-time 500 Hz **MuJoCo** rigid-body physics simulation—no video generation or diffusion model is used. The LLM only plans the reasoning in text; a physical 6-DOF pen applies real forces and deposits ink onto the A4 surface only when nib-to-paper contact exceeds `0.05 N`, enabling arbitrary 3D camera angles and distances at near-zero cost.

`myo-handwriting` bridges cognitive reasoning, neural handwriting synthesis, and contact-rich rigid-body physics in a single end-to-end pipeline. Given a math equation, word problem, multi-page question booklet, or sketching prompt, the system solves or plans the page via symbolic math (`SymPy`) and/or LLMs (`PenBrain`), synthesizes writer-consistent glyph strokes with a GPU-trained Conditional Variational Autoencoder (`NeuralAllographCVAE`), times the strokes at 500 Hz using human motor-control laws, and physically writes ink onto an A4 sheet inside **MuJoCo**—either with an **arm-free 6-DOF human-grip pen** (`run_pen.py`) or a **biomechanical MyoArm + MyoHand musculoskeletal model** (`run_writing.py`).

---

## Table of Contents

- [System Architecture](#system-architecture)
- [Multi-Camera 3D Capture & Cost Efficiency](#multi-camera-3d-capture--cost-efficiency)
- [Showcase](#showcase)
- [Step-by-Step Engineering Walkthrough](#step-by-step-engineering-walkthrough)
- [Repository Structure](#repository-structure)
- [Installation & Setup](#installation--setup)
- [Usage & CLI Reference](#usage--cli-reference)
- [Credits, Upstream Repositories & Citations](#credits-upstream-repositories--citations)

---

## System Architecture

![Myo-Handwriting System Architecture](docs/system-architecture.svg)

> Open [docs/system-architecture.html](docs/system-architecture.html) in any browser for the full editorial architecture document with detailed tier notes.

---

## Multi-Camera 3D Capture & Cost Efficiency

Generative video models (diffusion and autoregressive video generators) are ill-suited for long-form educational math and handwriting videos: generating a 1–3 minute clip requires expensive GPU clusters, text and equations frequently hallucinate or melt across frames, and every render is locked to a single baked camera perspective.

`myo-handwriting` takes a fundamentally different, **physics-first** approach:

1. **Reason once in text** — a single lightweight text-only LLM call (or `$0` offline SymPy) produces a verified step-by-step page plan.
2. **Simulate once in 3D physics** — one deterministic 500 Hz MuJoCo rollout runs on a standard CPU (~30–45 s) with sub-millimeter tracking (`~0.14 mm` mean XY error) and genuine contact-gated ink deposition.
3. **Record from arbitrary 3D angles & distances for free** — because the pen, paper, ink texture, and shadows live in a true 3D scene, any number of calibrated cameras (`top_cam`, `reader_cam`, `left_quarter_cam`, `closeup_cam`, `follow_cam`, `writing_cam`, or an interactive 3D free camera) can capture the exact same solution simultaneously—with zero extra LLM tokens, zero physics re-simulation, and perfect multi-view geometric consistency.

### 3D Camera Rig & Simultaneous Multi-Distance Captures

<p align="center">
  <img src="assets/images/multicam_rig_3d.png" alt="3D MuJoCo multi-camera rig showing 4 calibrated virtual cameras and their synchronized captures" width="960" />
</p>

### Synchronized 4-Camera Recording From a Single Rollout

<p align="center">
  <img src="assets/images/multicam_sync.gif" alt="Four synchronized MuJoCo cameras recording the same 500 Hz handwriting rollout simultaneously" width="960" />
</p>

### Interactive Live 3D Free-Camera Orbit (`--live-3d`)

Because the entire writing session runs live inside MuJoCo, you can freely orbit, pan, and zoom right onto the pen nib in real time while the pen continues writing—something impossible in pre-baked or generative videos. ([Watch full 30 FPS recording](assets/videos/live_3d_camera_orbit.mp4))

<p align="center">
  <img src="assets/images/live_3d_orbit.gif" alt="Interactive live 3D camera orbit and macro zoom while the MuJoCo pen writes in real time" width="840" />
</p>

### Why Physics-Driven Rendering Beats Generative Video Models Here

| Dimension | Generative Video Models | `myo-handwriting` (LLM + 500 Hz MuJoCo) |
| --- | --- | --- |
| **Cost per 2-min solution video** | High (GPU-minutes / API video billing per attempt) | Near-zero (`< 1` text-only LLM request or `$0` offline SymPy + local CPU render) |
| **Multi-angle & multi-distance capture** | Single fixed view; regenerating another angle breaks geometry | Arbitrary synchronized 3D cameras (`19 cm` macro to `53 cm` wide + overhead) from **one** rollout |
| **Math & handwriting legibility** | Prone to garbled symbols, drifting ink, and arithmetic errors | 100% deterministic, crisp, verified formulas and permanent physical ink |
| **3D consistency & lighting** | Approximate temporal coherence | Exact rigid-body pose, cast shadows, and contact-gated ink (`fn > 0.05 N`) |
| **Editability & dataset generation** | Stochastic re-rolls per change | Deterministic seeded replay (`--seed`), instant camera/speed/stationery switches, ideal for synthetic multi-view datasets |

---

## Showcase

### Sample Renders & Physical Ink Sheets

| 6-DOF Physical Pen — Word Problem (`run_pen.py`) | Step-by-Step Probability Ink Output |
| :---: | :---: |
| ![Word problem solving in MuJoCo](assets/images/pump_word_problem.png) | ![Probability step-by-step ink output](assets/images/probability_ink.png) |

| Full Handwritten Poisson Solution (Physical Ink) | Biomechanical MyoArm + MyoHand Tripod Grip (`run_writing.py`) |
| :---: | :---: |
| ![Poisson probability handwritten solution](assets/images/poisson_proof_ink.png) | ![MyoHand tripod grip writing](assets/images/myohand_grip.png) |

### Simulation Demo Videos

- [Live 3D Interactive Camera Orbit & Macro Zoom (MP4)](assets/videos/live_3d_camera_orbit.mp4) — Real-time `--live-3d` session moving and zooming the MuJoCo camera freely while the pen writes.
- [Cubic Equation Solution & Graph (MP4)](assets/videos/cubic_equation_graph.mp4) — Full-speed arm-free 6-DOF pen solving `(x − 3)(x − 2)(x − 1) = 0` and plotting its curve.
- [Word Problem Step-by-Step Solve (MP4)](assets/videos/word_problem_solve.mp4) — Arm-free 6-DOF pen solving a rate problem with closed-loop nib pacing.
- [Adaptive Pen Writing Demo (MP4)](assets/videos/adaptive_pen_demo.mp4) — Contact-force gated ink deposition on ruled stationery.

---

## Step-by-Step Engineering Walkthrough

This project was engineered across seven progressive stages, moving from musculoskeletal grasping and neural stroke generation to autonomous cognitive problem-solving and closed-loop physical pen control:

### Stage 1 — Biomechanical MyoArm + MyoHand Scene & Coupled-Jacobian Tripod IK
- **Modules:** `src/myo_handwriting/myohand/scene_builder.py`, `src/myo_handwriting/myohand/controller.py`, `src/myo_handwriting/myohand/motor_planner.py`
- Integrated the right-arm and hand MJCF meshes, kinematic chain, and 62-tendon musculature from **MyoSuite / `myo_sim`** into a custom A4 desk writing environment (`296 mm × 210 mm` landscape sheet).
- Built a coupled-Jacobian map (`nv × 27`) that differentiates MuJoCo's polynomial `mjEQ_JOINT` shoulder-girdle equality constraints across two passes so inverse kinematics respects anatomical clavicle/scapula/humerus coupling.
- Formulated a two-timescale operational-space tripod controller (`TripodImpedanceController`) with inverse joint metric weighting—allocating fine, nimble adjustments to fingers and wrist while keeping proximal shoulder/elbow motion smooth—plus preflight reachability verification before simulation.

### Stage 2 — Real-Time QP Muscle Allocation & Tendon Visualization
- **Module:** `src/myo_handwriting/myohand/muscle_visualizer.py`
- Implemented `MuscleActivationEstimator`, which reads MuJoCo's sparse tendon Jacobian `data.ten_J` at each step to compute tendon moment arms and solves a bounded quadratic program (`a ∈ [0, 1]` across all 62 tendons) via **OSQP**, balancing minimum muscle effort against actuator torque matching.
- Smoothed instantaneous muscle activations and mapped them dynamically onto `model.tendon_rgba` (dark crimson when relaxed → bright orange-red under contraction) for live biomechanical inspection.

### Stage 3 — Style-Conditioned Neural Allograph CVAE (Google MathWriting)
- **Modules:** `scripts/train_allograph_net.py`, `src/myo_handwriting/writing/neural_allograph.py`, `src/myo_handwriting/writing/allograph_engine.py`
- Built a streaming ETL pipeline over **Google Research's MathWriting dataset** (`mathwriting-2024.tgz`) to extract real human online InkML symbol trajectories and pair them with procedural structural anchors across a deterministic **110-symbol vocabulary** (Latin, Greek, digits, operators, and mathematical symbols).
- Trained `NeuralAllographCVAE` in **PyTorch** (2-layer BiGRU encoder → 16-D latent style space → sinusoidal positional 2-layer GRU decoder over `SEQ_LEN = 40` points predicting `(x, y, pen_down_logit, end_logit)` and glyph aspect ratio), saved to `models/neural_allograph.pt`.
- Sampled a persistent page-level writer identity vector (`z_writer`) perturbed by configurable per-glyph temperature (`--style-temp`) so every repeated letter and equation looks organically written by the same human hand, with automatic fallback to `HumanStyleAllographProvider`.

### Stage 4 — 2D LaTeX Math AST, Page Composition & 500 Hz Motor Timing
- **Modules:** `src/myo_handwriting/writing/math_composer.py`, `src/myo_handwriting/writing/drawing_engine.py`, `src/myo_handwriting/writing/pen_art.py`
- Implemented a recursive-descent 2D math AST parser supporting fractions, roots, superscripts/subscripts, cancellations, summation/integral notation, and boxed final answers.
- Composed multi-section A4 stationery (`exam`, `ruled`, `sketch`, `blank`), right-column plots/vector diagrams, and multi-pass Bézier freehand sketches (`PenPath`) onto world coordinates.
- Applied the **Two-Thirds Power Law** curvilinear velocity profile and smooth ballistic air-travel arcs between pen-up transitions to emit a 500 Hz `TimedTrajectory`.

### Stage 5 — Cognitive Problem Solver & Board-Aware Sketching (`PenBrain`)
- **Modules:** `src/myo_handwriting/brain/pen_brain.py`, `src/myo_handwriting/brain/problem_solver.py`
- Built an offline symbolic solver powered by **SymPy** for equations, derivatives, integrals, probability/algebra word problems, geometry, and function plots.
- Unified symbolic solving with pluggable LLM backends—**Mistral Vibe CLI**, local **Ollama** / **LM Studio**, and any **OpenAI-compatible** endpoint—returning structured JSON page plans (`PenPagePlan`).
- Added iterative visual feedback (`board_ink_map`) so multi-pass drawing prompts can inspect what ink has already been physically deposited on the page before planning the next strokes.

### Stage 6 — Arm-Free 6-DOF Physical Pen, Human Grip Model & Adaptive Stroke Pacing
- **Modules:** `src/myo_handwriting/pen/pen_scene.py`, `src/myo_handwriting/pen/pen_controller.py`, `src/myo_handwriting/writing/stroke_pacing.py`
- Built a standalone, lightweight arm-free MuJoCo scene (`18 g` multi-part 3D pen on a `freejoint`, `NIB_RADIUS = 1.2 mm`, and a `nib_touch` contact sensor) to achieve high-precision full-page writing without arm workspace bottlenecks.
- Modeled natural right-handed pen posture in `HumanGripPostureModel`—combining forearm pivot azimuth sweep, velocity lead/drag tilt, pen-lift pitch transitions, and 7.1–8.9 Hz physiological micro-tremor—driven by a 6-DOF Cartesian impedance wrench controller (`HumanPenImpedanceController`) with Gaussian-smoothed velocity/acceleration feedforward.
- Engineered closed-loop `StrokePacer` (`--pacing adaptive`, default): the pen pauses target advancement whenever normal contact force drops to `<= 0.05 N` or planar tracking lag exceeds `1.0 mm`, and resumes once contact exceeds `0.05 N` and nib error settles within `0.4 mm` (hysteresis).

### Stage 7 — Physical Ink Rendering, Interactive Live Viewers & Packaging
- **Modules:** `src/myo_handwriting/cli/run_pen.py`, `src/myo_handwriting/cli/run_writing.py`, `src/myo_handwriting/pen/live_pen_view.py`
- Coupled MuJoCo contact mechanics directly to ink deposition: ink pixels appear on the live A4 paper texture only when physical normal contact force exceeds `0.05 N`, exporting high-resolution PNG sheets and 30 FPS H.264 MP4 videos.
- Added `--live` (2D camera window) and `--live-3d` (interactive MuJoCo free-camera viewer paired with an always-on-top Tkinter **Pen Controls** panel supporting live playback speed scaling and pen visibility toggling).
- Packaged the codebase into a modular `src/myo_handwriting/` layout with root CLI launchers, `pyproject.toml`, curated English showcase media, and a validated SVG/HTML architecture diagram.

---

## Repository Structure

```text
myo-handwriting/
├── run_pen.py                        # Root CLI launcher for arm-free 6-DOF pen mode
├── run_writing.py                    # Root CLI launcher for MyoArm+MyoHand / pen mode
├── pyproject.toml                    # Package metadata and console scripts (myo-pen, myo-writing)
├── requirements.txt                  # Python dependencies
├── src/myo_handwriting/
│   ├── paths.py                      # Canonical project paths (models, examples, runs)
│   ├── brain/
│   │   ├── pen_brain.py              # Cognitive planner & LLM/Vibe/offline router
│   │   └── problem_solver.py         # Symbolic SymPy & LLM math problem solver
│   ├── writing/
│   │   ├── allograph_engine.py       # Procedural human-style allograph engine
│   │   ├── neural_allograph.py       # Style-conditioned NeuralAllographCVAE provider
│   │   ├── math_composer.py          # 2D LaTeX AST, A4 layout & 500 Hz 2/3 power-law composer
│   │   ├── drawing_engine.py         # Procedural & custom vector sketching engine
│   │   ├── pen_art.py                # PenPath / Bézier parser & board ink feedback map
│   │   └── stroke_pacing.py          # Closed-loop adaptive nib-force stroke pacer
│   ├── pen/
│   │   ├── pen_scene.py              # Arm-free MuJoCo pen + A4 desk MJCF builder
│   │   ├── pen_controller.py         # 6-DOF impedance controller & HumanGripPostureModel
│   │   └── live_pen_view.py          # Live 2D/3D viewers with speed & pen-visibility controls
│   ├── myohand/
│   │   ├── scene_builder.py          # MyoArm + MyoHand MuJoCo scene builder
│   │   ├── controller.py             # Coupled-Jacobian tripod IK impedance controller
│   │   ├── motor_planner.py          # Biomechanical trajectory planning helpers
│   │   └── muscle_visualizer.py      # OSQP real-time muscle allocation & tendon coloring
│   └── cli/
│       ├── run_pen.py                # Arm-free pen simulation loop & CLI
│       └── run_writing.py            # Biomechanical hand simulation loop & CLI
├── scripts/
│   └── train_allograph_net.py        # GPU training script for NeuralAllographCVAE
├── examples/
│   └── questions.txt                 # Sample multi-question booklet
├── models/
│   ├── neural_allograph.pt           # Pretrained CVAE weights (110 symbols)
│   └── mathwriting_symbols_cache.pt  # Cached MathWriting InkML symbol subset
├── docs/
│   ├── system-architecture.html      # Full editorial system architecture page
│   └── system-architecture.svg       # Standalone SVG diagram embedded in README
└── assets/
    ├── images/                       # Curated showcase renders & physical ink sheets
    └── videos/                       # Curated simulation demo videos
```

---

## Installation & Setup

Python **3.11+** is recommended (tested on Python 3.13).

```bash
git clone https://github.com/chnclsr/myo-handwriting.git
cd myo-handwriting

python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt

# Optional: install as an editable package to expose `myo-pen` and `myo-writing` commands
pip install -e . --no-deps
```

> **GPU Acceleration:** To train `NeuralAllographCVAE` on CUDA, install the matching CUDA-enabled PyTorch wheel from [pytorch.org/get-started](https://pytorch.org/get-started/locally/). Inference runs smoothly on CPU as well.

> **Optional LLM Backends:** `PenBrain` automatically checks for a local [Ollama](https://github.com/ollama/ollama) server (`127.0.0.1:11434`), LM Studio (`127.0.0.1:1234`), [Mistral Vibe CLI](https://github.com/mistralai/mistral-vibe), or custom OpenAI-compatible credentials passed via `--llm-url`, `--llm-model`, and `--llm-key`. Run `python run_pen.py --check-brain` to inspect active backends; offline symbolic math solving via SymPy works without any LLM configured.

---

## Usage & CLI Reference

### Common Workflows

```bash
# 1. Solve a math equation with offline symbolic verification and export PNG + MP4 under runs/
python run_pen.py --problem "x^2 - 5x + 6 = 0"

# 2. Ask a word problem, proof, or sketching prompt via PenBrain
python run_pen.py --ask "A pump fills 7 liters every 4 minutes. How long will it take to fill 21 liters?"

# 3. Process a multi-question exam booklet (defaults to examples/questions.txt)
python run_pen.py --booklet examples/questions.txt

# 4. List and draw built-in vector sketching presets
python run_pen.py --list-drawings
python run_pen.py --draw unit_circle

# 5. Explore interactively in 3D with live speed & pen-toggle controls (skip MP4 export)
python run_pen.py --problem "x^2 - 5x + 6 = 0" --live-3d --no-video

# 6. Run the biomechanical MyoArm + MyoHand simulation with QP muscle shading
python run_writing.py --mode arm --problem "x^2 - 5x + 6 = 0"

# 7. Retrain NeuralAllographCVAE from Google's MathWriting dataset
python scripts/train_allograph_net.py
```

### Key CLI Flags (`run_pen.py`)

| Flag | Default | Description |
| --- | --- | --- |
| `--problem TEXT` | — | Math equation, derivative, integral, geometry, or plot prompt |
| `--ask TEXT` | — | Natural-language question to solve or subject to sketch |
| `--booklet FILE` | `examples/questions.txt` | UTF-8 file with one question per non-empty line |
| `--draw PRESET` | — | Built-in vector drawing preset (`--list-drawings` to list) |
| `--brain {auto,llm,vibe,offline}` | `auto` | Cognitive backend selection (`--check-brain` to inspect) |
| `--style {auto,neural,procedural}` | `auto` | Handwriting stroke synthesizer (`--style-temp` sets variation) |
| `--pacing {adaptive,fixed}` | `adaptive` | Closed-loop nib-force pacing vs. open-loop replay |
| `--speed FLOAT` | `1.0` | Playback and video speed multiplier |
| `--live` / `--live-3d` | off | Open live 2D camera view or interactive 3D MuJoCo scene |
| `--paper-style {auto,exam,ruled,sketch,blank}` | `auto` | Printed A4 stationery layout |
| `--no-video` | off | Skip MP4 encoding (keep rendered physical ink PNG) |

---

## Credits, Upstream Repositories & Citations

`myo-handwriting` builds directly on the following open-source repositories, datasets, and scientific works:

### Upstream Repositories & Datasets

| Project / Dataset | Repository / Source | Role in `myo-handwriting` |
| --- | --- | --- |
| **MuJoCo** | [google-deepmind/mujoco](https://github.com/google-deepmind/mujoco) | 500 Hz rigid-body contact physics, `nib_touch` force sensing, offscreen rendering, and interactive 3D viewer |
| **MyoSuite** & **MyoSim** | [MyoHub/myosuite](https://github.com/MyoHub/myosuite) · [MyoHub/myo_sim](https://github.com/MyoHub/myo_sim) | Biomechanical MyoArm + MyoHand anatomical XML meshes, coupled shoulder-girdle constraints, and 62-tendon musculature |
| **Google Research MathWriting** | [google-research/mathwriting](https://github.com/google-research/google-research/tree/master/mathwriting) | Real human online InkML handwritten mathematical symbol trajectories used to train `NeuralAllographCVAE` |
| **PyTorch** | [pytorch/pytorch](https://github.com/pytorch/pytorch) | Implementation and GPU training of the style-conditioned BiGRU/GRU `NeuralAllographCVAE` |
| **SymPy** | [sympy/sympy](https://github.com/sympy/sympy) | Offline symbolic algebra, calculus, and analytical solution verification |
| **OSQP** | [osqp/osqp](https://github.com/osqp/osqp) | Real-time quadratic programming solver for bounded muscle activation estimation |
| **NumPy** & **SciPy** | [numpy/numpy](https://github.com/numpy/numpy) · [scipy/scipy](https://github.com/scipy/scipy) | Vectorized kinematics, spline evaluation, Gaussian trajectory differentiation, and sparse QP matrices |
| **Pillow** & **ImageIO** | [python-pillow/Pillow](https://github.com/python-pillow/Pillow) · [imageio/imageio](https://github.com/imageio/imageio) | Dynamic A4 paper textures, physical ink rasterization, and MP4 video encoding (`imageio-ffmpeg`) |
| **Mistral Vibe** & **Ollama** | [mistralai/mistral-vibe](https://github.com/mistralai/mistral-vibe) · [ollama/ollama](https://github.com/ollama/ollama) | Optional CLI and local LLM backends for `PenBrain` multi-step reasoning and iterative sketching |

### Academic References

- **MuJoCo:** Todorov, E., Erez, T., & Tassa, Y. (2012). *MuJoCo: A physics engine for model-based control.* IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS), 5026–5033.
- **MyoSuite:** Caggiano, V., Wang, H., Durandau, G., Sartori, M., & Kumar, V. (2022). *MyoSuite — A contact-rich simulation suite for musculoskeletal motor control.* Learning for Dynamics & Control (L4DC), PMLR 168.
- **MathWriting:** Gervais, P., Deselaers, T., & Keysers, D. (2024). *MathWriting: A Dataset For Handwritten Mathematical Expression Recognition.* arXiv:2404.10690.
- **OSQP:** Stellato, B., Banjac, G., Goulart, P., Bemporad, A., & Boyd, S. (2020). *OSQP: An operator splitting solver for quadratic programs.* Mathematical Programming Computation, 12(4), 637–672.
- **Two-Thirds Power Law:** Lacquaniti, F., Terzuolo, C., & Viviani, P. (1983). *The law relating the kinematic and figural aspects of drawing movements.* Acta Psychologica, 54(1–3), 115–130.
- **Operational-Space Control:** Khatib, O. (1987). *A unified approach for motion and force control of robot manipulators: The operational space formulation.* IEEE Journal on Robotics and Automation, 3(1), 43–53.
