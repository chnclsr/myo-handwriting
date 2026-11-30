"""Root CLI launcher for the arm-free 6-DOF physical pen simulator."""

from pathlib import Path
import sys

_SRC_DIR = str(Path(__file__).resolve().parent / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from myo_handwriting.cli.run_pen import main

if __name__ == "__main__":
    main()
