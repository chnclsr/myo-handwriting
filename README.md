# Myo-Handwriting

Physics-based MuJoCo handwriting, mathematical problem-solving, and freehand sketching simulator.

`myo-handwriting` combines symbolic and LLM-assisted problem solving (`PenBrain`), neural and procedural human-style allograph synthesis, 2D page layout composition, and physically simulated ink deposition on A4 stationery. It supports both an arm-free 6-DOF human-like physical pen simulator (`run_pen.py`) and a biomechanical MyoArm + MyoHand simulation (`run_writing.py`).

## Features

- **Physical Pen & Biomechanical Hand Modes**:
  - `run_pen.py`: Unified arm-free 6-DOF physical pen simulation with realistic grip tilt, nib contact force, adaptive stroke pacing, and live 2D/3D viewers.
  - `run_writing.py`: Biomechanical MyoArm + MyoHand handwriting simulation using coupled-Jacobian IK and muscle control.
- **Cognitive Problem Solving (`pen_brain.py`, `problem_solver.py`)**:
  - Solves equations, calculus, probability/statistics, geometry, and plotting prompts in English and Turkish.
  - Supports offline symbolic solving (`sympy`), local/cloud OpenAI-compatible LLMs, and Mistral Vibe CLI backends.
- **Neural & Procedural Handwriting (`neural_allograph.py`, `allograph_engine.py`, `train_allograph_net.py`)**:
  - Generates natural stroke trajectories with configurable style variation (`--style auto|neural|procedural`, `--style-temp`), including Greek and mathematical symbols.
- **Page Composition & Drawing (`math_composer.py`, `drawing_engine.py`, `pen_art.py`)**:
  - Composes structured exam pages, ruled/sketch/blank sheets, multi-question booklets (`--booklet`), and vector diagrams/sketches.
- **Interactive & Video Output (`live_pen_view.py`)**:
  - Exports high-resolution rendered ink sheets (PNG) and simulation videos (MP4), or displays live 2D (`--live`) and interactive 3D (`--live-3d`) views with speed and pen-visibility controls.

## Repository Structure

| File / Directory | Purpose |
| --- | --- |
| `run_pen.py` | Main CLI entrypoint for the arm-free 6-DOF physical pen simulator |
| `pen_scene.py`, `pen_controller.py` | MuJoCo pen scene builder and human-grip 6-DOF pen controller |
| `live_pen_view.py`, `stroke_pacing.py` | Live 2D/3D MuJoCo viewer with control panel and adaptive nib-force pacing |
| `pen_brain.py`, `problem_solver.py` | Cognitive task router (LLM / Vibe / offline symbolic math solver) |
| `math_composer.py`, `drawing_engine.py`, `pen_art.py` | Page layout, math typesetting, and freehand vector drawing |
| `allograph_engine.py`, `neural_allograph.py`, `train_allograph_net.py` | Procedural and neural handwriting stroke synthesis and training |
| `run_writing.py`, `scene_builder.py`, `controller.py`, `motor_planner.py`, `muscle_visualizer.py` | MyoArm + MyoHand biomechanical handwriting pipeline |
| `models/` | Pretrained neural allograph weights and MathWriting symbol cache |
| `system_architecture.html` | Interactive system architecture diagram |

## Setup

Python 3.11+ is recommended (tested on Python 3.13).

```bash
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

> **Note:** For GPU acceleration with the neural allograph model, install the CUDA-enabled PyTorch build matching your system from [pytorch.org](https://pytorch.org/get-started/locally/).

## Usage

### Arm-Free Physical Pen Simulator (`run_pen.py`)

```bash
# Solve a math problem and save video + rendered ink PNG
python run_pen.py --problem "x^2 - 5x + 6 = 0"

# Ask an open-ended question or drawing prompt
python run_pen.py --ask "Solve x^3 - 4x = 0 and sketch its graph"

# Run a freehand drawing preset (list presets first)
python run_pen.py --list-drawings
python run_pen.py --draw rocket

# Run a multi-question booklet from a UTF-8 text file
python run_pen.py --booklet questions.txt

# Watch interactively in 3D without writing an MP4
python run_pen.py --problem "x^2 - 5x + 6 = 0" --live-3d --no-video

# Inspect available LLM / brain backends
python run_pen.py --check-brain
```

### Biomechanical MyoHand Simulator (`run_writing.py`)

```bash
python run_writing.py --help
```

## Branches

- `control_pen`: Active development branch for the arm-free 6-DOF physical pen simulator, cognitive brain, live viewers, and drawing engine.
- `gelistirme`: Earlier biomechanical MyoHand development baseline.
