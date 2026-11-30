# Myo-Handwriting

Physics-based MuJoCo handwriting, mathematical problem-solving, and freehand sketching simulator.

`myo-handwriting` combines symbolic and LLM-assisted problem solving (`PenBrain`), style-conditioned neural and procedural allograph synthesis (`NeuralAllographCVAE`), 500 Hz A4 page composition, and closed-loop physical ink deposition in MuJoCo. It supports both an **arm-free 6-DOF human-like physical pen simulator** (`run_pen.py`) and a **biomechanical MyoArm + MyoHand simulator** (`run_writing.py`).

## System Architecture

![Myo-Handwriting System Architecture](docs/system-architecture.svg)

> Open [docs/system-architecture.html](docs/system-architecture.html) in a browser for the full editorial architecture view with tier notes.

## Showcase

### Sample Renders & Physical Ink

| Word Problem Solving (`run_pen.py`) | Probability Proof — Physical Ink |
| :---: | :---: |
| ![Word problem solving in MuJoCo](assets/images/pump_word_problem.png) | ![Probability step-by-step ink output](assets/images/probability_ink.png) |

| Full Handwritten Poisson Proof (Physical Ink) | Biomechanical MyoArm + MyoHand Grip (`run_writing.py`) |
| :---: | :---: |
| ![Poisson MGF handwritten proof](assets/images/poisson_proof_ink.png) | ![MyoHand tripod grip writing](assets/images/myohand_grip.png) |

### Demo Videos

- [Word Problem Step-by-Step Solve (MP4)](assets/videos/word_problem_solve.mp4)
- [Adaptive Pen Writing Demo (MP4)](assets/videos/adaptive_pen_demo.mp4)
- [Biomechanical MyoHand Writing Simulation (MP4)](assets/videos/handwriting_myohand.mp4)

## Features

- **Dual MuJoCo Physics Backends**:
  - **Arm-free 6-DOF pen** (`src/myo_handwriting/pen/`): 18 g freejoint pen with human grip tilt, micro-tremor, contact-force ink deposition (`fn > 0.05 N`), adaptive stroke pacing, and interactive 2D/3D live viewers (`--live`, `--live-3d`).
  - **Biomechanical MyoHand** (`src/myo_handwriting/myohand/`): MyoArm + MyoHand coupled-Jacobian tripod IK controller with muscle activation tendon visualization.
- **Cognitive Problem Solving** (`src/myo_handwriting/brain/`):
  - Solves equations, calculus, probability/statistics, geometry, and plotting prompts from natural language.
  - Supports offline symbolic solving (`sympy`), Mistral Vibe CLI, Ollama, and OpenAI-compatible LLM endpoints.
- **Neural & Procedural Allographs** (`src/myo_handwriting/writing/`):
  - Pretrained `NeuralAllographCVAE` (`models/neural_allograph.pt`) covering 110 Latin, Greek, and mathematical symbols with configurable writer style variation (`--style auto|neural|procedural`, `--style-temp`).
  - `PageComposer` applies the 2/3 Power Law velocity profile to generate smooth 500 Hz `TimedTrajectory` curves.

## Repository Structure

```text
myo-handwriting/
├── run_pen.py                        # Root CLI launcher for arm-free 6-DOF pen mode
├── run_writing.py                    # Root CLI launcher for MyoArm+MyoHand / pen mode
├── pyproject.toml                    # Package metadata and console scripts
├── requirements.txt                  # Python dependencies
├── src/myo_handwriting/
│   ├── paths.py                      # Canonical project paths (models, examples, runs)
│   ├── brain/
│   │   ├── pen_brain.py              # LLM/Vibe/offline cognitive planner & task router
│   │   └── problem_solver.py         # Symbolic sympy & LLM math solver
│   ├── writing/
│   │   ├── allograph_engine.py       # Procedural human-style allograph engine
│   │   ├── neural_allograph.py       # Style-conditioned NeuralAllographCVAE provider
│   │   ├── math_composer.py          # A4 page layout & 500 Hz 2/3 power-law composer
│   │   ├── drawing_engine.py         # Procedural & custom vector sketching engine
│   │   ├── pen_art.py                # Pen path / Bézier parser & board ink map
│   │   └── stroke_pacing.py          # Closed-loop adaptive nib-force stroke pacer
│   ├── pen/
│   │   ├── pen_scene.py              # Arm-free MuJoCo pen + A4 desk scene builder
│   │   ├── pen_controller.py         # 6-DOF impedance controller & grip posture model
│   │   └── live_pen_view.py          # Live 2D/3D viewer with speed & pen visibility controls
│   ├── myohand/
│   │   ├── scene_builder.py          # MyoArm + MyoHand MuJoCo scene builder
│   │   ├── controller.py             # Coupled-Jacobian tripod IK impedance controller
│   │   ├── motor_planner.py          # Trajectory planning helpers
│   │   └── muscle_visualizer.py      # QP muscle activation tendon coloring
│   └── cli/
│       ├── run_pen.py                # Arm-free pen simulation pipeline & CLI
│       └── run_writing.py            # Biomechanical hand simulation pipeline & CLI
├── scripts/
│   └── train_allograph_net.py        # GPU training script for NeuralAllographCVAE
├── examples/
│   └── questions.txt                 # Sample multi-question booklet
├── models/
│   ├── neural_allograph.pt           # Pretrained CVAE weights
│   └── mathwriting_symbols_cache.pt  # Cached MathWriting InkML symbol dataset
├── docs/
│   ├── system-architecture.html      # Full editorial system architecture diagram
│   └── system-architecture.svg       # Standalone SVG diagram embedded above
└── assets/
    ├── images/                       # Curated showcase renders & ink sheets
    └── videos/                       # Curated simulation demo videos
```

## Setup

Python 3.11+ is recommended (tested on Python 3.13).

```bash
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
# Optional: install as an editable package to expose `myo-pen` and `myo-writing` CLI commands
pip install -e . --no-deps
```

> **Note:** For GPU acceleration when training or running the neural allograph model, install the CUDA-enabled PyTorch build matching your system from [pytorch.org](https://pytorch.org/get-started/locally/).

## Usage

### Arm-Free 6-DOF Physical Pen (`run_pen.py`)

```bash
# Solve a math problem and save physical ink PNG + MP4 video under runs/
python run_pen.py --problem "x^2 - 5x + 6 = 0"

# Ask an open-ended question or freehand drawing prompt
python run_pen.py --ask "Solve x^3 - 4x = 0 and sketch its graph"

# List and run freehand drawing presets
python run_pen.py --list-drawings
python run_pen.py --draw sine_wave

# Run a multi-question booklet (defaults to examples/questions.txt)
python run_pen.py --booklet examples/questions.txt

# Watch interactively in 3D without writing an MP4
python run_pen.py --problem "x^2 - 5x + 6 = 0" --live-3d --no-video

# Inspect available LLM / brain backends
python run_pen.py --check-brain
```

### Biomechanical MyoHand (`run_writing.py`)

```bash
python run_writing.py --mode arm --problem "x^2 - 5x + 6 = 0"
```

### Retraining the Neural Allograph Model

```bash
python scripts/train_allograph_net.py
```
