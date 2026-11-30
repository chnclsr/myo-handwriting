"""Root CLI launcher for the biomechanical MyoArm+MyoHand / pen simulator."""

from pathlib import Path
import sys

_SRC_DIR = str(Path(__file__).resolve().parent / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from myo_handwriting.cli.run_writing import main

if __name__ == "__main__":
    main()
