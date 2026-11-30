"""Pen commands for a model that draws in several passes over the same board."""

import numpy as np
from PIL import Image

from myo_handwriting.writing.math_composer import WorldStroke


PenPath = list[list]
_ARG_COUNT = {"M": 2, "L": 2, "Q": 4, "C": 6, "Z": 0}


def parse_pen_paths(raw: object) -> list[PenPath]:
    """Accept small batches of finite, bounded pen commands."""
    if not isinstance(raw, list) or len(raw) > 14:
        raise ValueError("Expected an array of at most 14 pen paths.")
    paths = []
    for path in raw:
        if isinstance(path, list) and path and isinstance(path[0], str):
            # Some models serialize the same commands in a flat array.
            commands = []
            index = 0
            while index < len(path):
                op = path[index]
                if not isinstance(op, str) or op not in _ARG_COUNT:
                    raise ValueError("Expected a pen command before its coordinates.")
                stop = index + 1 + _ARG_COUNT[op]
                commands.append(path[index:stop])
                index = stop
            path = commands
        if not isinstance(path, list) or not 2 <= len(path) <= 34:
            raise ValueError("A pen path needs a move and 1 to 33 drawing commands.")
        commands = []
        for index, command in enumerate(path):
            if not isinstance(command, list) or not command or not isinstance(command[0], str):
                raise ValueError("Write commands as arrays such as [\"M\", 20, 30].")
            op, *points = command
            allowed = ("M",) if index == 0 else ("L", "Q", "C", "Z")
            if op not in allowed or len(points) != _ARG_COUNT[op] or (op == "Z" and index != len(path) - 1):
                raise ValueError(f"Invalid {op} command. Start each path with M and only use Z at its end.")
            if not all(type(value) in (float, int) and 0 <= value <= 100 for value in points):
                raise ValueError("Pen coordinates must be finite numbers between 0 and 100.")
            commands.append([op, *points])
        if len(commands) == 2 and commands[1][0] == "Z":
            raise ValueError("A closed path needs a segment before Z.")
        paths.append(commands)
    return paths


def pen_paths_to_strokes(paths: list[PenPath], box_xy: tuple[float, float, float, float]) -> list[WorldStroke]:
    """Turn each move and its line or Bezier segments into one pen-down stroke."""
    left, bottom, right, top = box_xy
    width, height = right - left, top - bottom
    strokes = []
    t = np.linspace(0.0, 1.0, 21)[1:, None]
    for path in paths:
        start = np.asarray(path[0][1:], dtype=float)
        current = start
        chunks = [start[None, :]]
        for op, *coords in path[1:]:
            points = np.asarray(coords, dtype=float).reshape(-1, 2)
            if op == "Z":
                segment = start[None, :]
            elif op == "L":
                segment = points
            elif op == "Q":
                control, end = points
                segment = (1 - t)**2 * current + 2 * (1 - t) * t * control + t**2 * end
            else:
                control1, control2, end = points
                segment = (
                    (1 - t)**3 * current + 3 * (1 - t)**2 * t * control1
                    + 3 * (1 - t) * t**2 * control2 + t**3 * end
                )
            chunks.append(segment)
            current = segment[-1]
        points = np.concatenate(chunks)
        if np.linalg.norm(np.diff(points, axis=0), axis=1).sum() < 0.3:
            raise ValueError("A pen path must make a visible mark.")
        xy = np.column_stack((left + points[:, 0] * width / 100, top - points[:, 1] * height / 100))
        strokes.append(WorldStroke(xy))
    return strokes


def board_ink_map(board_crop: Image.Image) -> str:
    """Summarize the actual ink from the drawing area for a text-only model."""
    ink = board_crop.getchannel("R").point(lambda value: 255 if value < 160 else 0)
    # Max-pool so that thin individual strokes survive the reduction.
    rows, cols = 10, 25
    pixels = np.asarray(ink.resize((cols * 12, rows * 12), Image.Resampling.BOX))
    occupied = pixels.reshape(rows, 12, cols, 12).max(axis=(1, 3)) > 0
    bands = []
    for index, row in enumerate(occupied):
        edges = np.flatnonzero(np.diff(np.r_[False, row, False]))
        if len(edges):
            spans = ",".join(f"{left * 4}-{right * 4}" for left, right in zip(edges[::2], edges[1::2]))
            bands.append(f"y{index * 10}-{index * 10 + 10}:x{spans}")
    return " ".join(bands) or "blank"
