"""Canonical project paths independent of current working directory."""

from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
MODELS_DIR: Path = PROJECT_ROOT / "models"
EXAMPLES_DIR: Path = PROJECT_ROOT / "examples"
RUNS_DIR: Path = PROJECT_ROOT / "runs"
