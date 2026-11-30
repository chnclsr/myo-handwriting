"""Hybrid LLM + SymPy-verified cognitive planner for the autonomous physical pen.

Supports Mistral Vibe CLI (auto-discovered, e.g. mistral-medium-3.5), local
OpenAI-compatible servers (Ollama / LM Studio), env-configured cloud APIs
(OpenAI / Gemini), and Turkish/English offline routing backed by SymPy verification.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
import re
import shutil
import subprocess
import tempfile
import numpy as np
import requests

from myo_handwriting.writing.math_composer import DiagramSpec, parse_latex_math
from myo_handwriting.writing.pen_art import PenPath, parse_pen_paths
from myo_handwriting.brain.problem_solver import (
    SolutionPlan,
    _clean_latex_str,
    _normalize_input,
    _turkish_lower,
    solve_math_problem,
)


@dataclass
class LLMConfig:
    """Resolved LLM backend configuration (Vibe CLI or OpenAI-compatible HTTP endpoint)."""

    api_url: str
    model: str
    api_key: str | None = None
    provider_name: str = "custom"
    backend: str = "http"  # "vibe" | "http"
    executable: str | None = None


@dataclass
class PenSketch:
    config: LLMConfig
    paths: list[PenPath]
    completed_passes: int = 1


@dataclass
class PenPagePlan:
    """Unified cognitive output driving solving, writing, drawing, or mixed pages."""

    task_type: str  # "solve" | "write" | "draw" | "mixed"
    header_text: str
    paper_style: str  # "exam" | "ruled" | "sketch" | "blank"
    heading_text: str | None = None
    text_blocks: list[str] = field(default_factory=list)
    latex_lines: list[str] = field(default_factory=list)
    diagram: DiagramSpec | None = None
    drawing_spec: dict | None = None
    drawing_preset: str | None = None
    brain_source: str = "offline"
    verification_notes: list[str] = field(default_factory=list)
    sketch: PenSketch | None = None


_PRESET_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("unit_circle", ("unit circle", "birim cember", "birim çember")),
    ("parabola_area", ("parabola area", "parabol alani", "parabol alanı")),
    ("sine_wave", ("sine wave", "sinus dalgasi", "sinüs dalgası", "sin wave")),
    ("house", ("house", "cottage", "ev ", "bir ev", "kulube", "kulübe")),
    ("cube", ("cube", "isometric cube", "küp", "kup")),
    ("star_spiral", ("star", "spiral", "yildiz", "yıldız", "altin oran", "altın oran")),
    ("geometry", ("geometry", "geometri")),
)

_PREFERRED_LOCAL_PREFIXES = ("qwen", "llama", "mistral", "gemma", "deepseek", "phi")
_DEFAULT_VIBE_MODEL = "mistral-medium-3.5"

_BRAIN_SYSTEM_PROMPT = """You are the cognitive brain of an autonomous physical pen writing on a landscape A4 sheet in MuJoCo.
Given ANY user prompt (Turkish or English), decide what the pen should do on paper and reply ONLY with ONE valid JSON object (no markdown prose outside the JSON).

Allowed task_type values:
- "solve": mathematical equation, derivative, integral, geometry, or function plot (compact left-column LaTeX steps + optional diagram).
- "write": free-form prose, notes, explanations, short answers, poems, or Turkish/English writing (keep total text under ~240 characters across 1-4 concise lines so handwriting fits neatly on A4).
- "draw": freehand vector illustration/sketch using drawing_spec.
- "mixed": title + short note + math derivation and/or drawing_spec.

JSON Schema:
{
  "task_type": "solve" | "write" | "draw" | "mixed",
  "header_text": "short printed header on top margin",
  "paper_style": "exam" | "ruled" | "sketch" | "blank",
  "heading_text": null | "short handwritten title",
  "text_blocks": ["short natural line/paragraph (max 1-3 short lines)"],
  "latex_lines": ["LaTeX math lines using ONLY: \\frac, \\sqrt, \\cancel, \\boxed, \\text, \\pm, \\pi, \\infty, \\int, \\sum, ^, _, \\left(...\\right), abs(...)"],
  "sympy_verify": {
    "kind": "none" | "plot" | "equation" | "integral" | "derivative" | "triangle",
    "problem": "canonical ASCII math prompt for SymPy verification, e.g. 'plot arccos(x)', 'int_0^2 x^2 dx', 'x^2 - 5x + 6 = 0', 'd/dx ln(x)', 'triangle a=3 b=4'"
  },
  "drawing_preset": null | "house" | "unit_circle" | "cube" | "star_spiral" | "sine_wave" | "geometry" | "parabola_area",
  "drawing_spec": null | {
    "title": "Short Sketch Title",
    "bounds": [0, 0, 1, 1],
    "lines": [{"p0": [x0, y0], "p1": [x1, y1], "arrow": false}],
    "polylines": [{"points": [[x, y], ...], "closed": false}],
    "polygons": [{"points": [[x, y], ...]}],
    "circles": [{"center": [cx, cy], "radius": r}],
    "arcs": [{"center": [cx, cy], "radius": r, "theta0_deg": 0, "theta1_deg": 180}],
    "curves": [{"points": [[x, y], ...]}],
    "labels": [{"text": "label", "pos": [x, y], "scale": 0.9}]
  }
}

CRITICAL RULES:
1. Never use unsupported LaTeX macros (avoid \\in, \\mathbb, \\begin, \\cdot inside prose, or |bars| — write abs(x) instead of |x|, and D: [-1, 1] instead of x \\in [-1, 1]).
2. When asked to draw ANY arbitrary object (cat, rocket, tree, flower, car, circuit, person, robot, etc.), set task_type="draw" (or "mixed" if text/title also requested), drawing_preset=null, and build a rich, recognizable vector drawing_spec inside bounds [0, 0, 1, 1] using 10-30 clean strokes (circles, arcs, polygons, curves, lines, optional short 1-2 word label).
3. Whenever the prompt asks to solve, differentiate, integrate, plot a function, or solve geometry:
   - Set sympy_verify with kind != "none" and canonical ASCII problem starting with the exact prefix when applicable ('plot ...' for plots, 'd/dx ...' for derivatives, 'int_a^b ... dx' for integrals, 'triangle a=... b=...' for triangles).
   - ALWAYS set drawing_spec=null and drawing_preset=null when sympy_verify.kind != "none" because SymPy automatically renders the exact mathematical curve/diagram!"""


_QUESTION_PROMPT = """Write the worked solution a good teacher would leave on a whiteboard.
The user message is the question printed above the solution. Write in the question's
language and at the level suggested by the question.

Look for the clearest short method before writing. When a fixed number of items belong
to two groups with different unit values, first consider the total if every item had
the lower value. Each item in the higher-value group increases that total by the same
amount. Use that reasoning directly if it solves the problem in fewer steps and the
question leaves the method open. For example, 14 carts have either 2 or 4 wheels and
there are 40 wheels total. If every cart had 2 wheels, there would be 28. The extra
12 wheels come in pairs, so there are 6 four-wheel carts and 8 two-wheel carts.
Explain the baseline and the per-item change in words. For other word problems, look
for a unit rate, a useful comparison, or a way to work backwards. Use algebra, a proof,
or a diagram when it makes the argument clearer or the question asks for it.

Return only JSON: {"steps":[{"why":"the fact or insight behind this step","work":"calculation or inference"}],
"answer":"complete final answer including any units", "drawing_spec":null}.
Use 2 to 5 steps. Each "why" should be a short, natural sentence about the problem itself,
like "The two trains cover the distance together, so we add their speeds." Avoid narrating
actions with lines like "Defines the variables and sets up the equation." Each "work"
shows the figures, arithmetic, or concrete inference that follows from the sentence.
Write complete sentences with punctuation. For money and measurements, label the
quantities so the student can tell what each number means.
Carry intermediate results forward. When a calculation needs several equations, use
line breaks instead of making a long chain. For non-numerical questions, connect evidence
to the conclusion in the same way.
Check the answer against the question. Show a short numerical or logical check when it
helps the student. Give the complete answer at the end. Use plain text and simple inline
math. Leave step numbering to the renderer. Keep the whole solution on one page.
If a sketch is needed, drawing_spec may contain bounds [0,0,1,1], polylines with points,
circles with center and radius, and labels with text and pos. If this is dictation, missing
information, or a question you cannot solve, return {"unsolved":"brief specific reason"}."""

_STANDALONE_DRAWING_PROMPT = """
This input can also be an explicit request to sketch an object or scene. If so, start a
three-pass pen drawing. Return JSON with "task_type":"draw" and "paths". For this first
pass draw only the main visible outlines. Leave interior structure and texture for later.
For a broadleaf tree, draw a rounded canopy with several distinct lobes and a tapered
trunk with two visible sides. Join the base of the canopy to the trunk and leave room
for branches inside the crown and roots below.
For a question that needs a worked solution, including a request for a mathematical plot,
use the worked solution format.
"""

_PEN_COMMANDS = """
You control a pen on a 100 by 100 drawing area. Origin is top left, y increases down.
"paths" is an array of strokes. Each stroke starts with ["M",x,y] (lift and move), then
one or more ["L",x,y] (line), ["Q",cx,cy,x,y] (quadratic Bezier), or
["C",cx1,cy1,cx2,cy2,x,y] (cubic Bezier). End optionally with ["Z"] to close the shape.
For example {"paths":[[["M",20,45],["C",20,22,80,22,80,45],["L",80,60]]]}.
Use 1 to 14 strokes per pass, at most 34 commands per stroke. For an organic subject,
use smooth curves that enclose visible volume. Keep coordinates in 3..97.
"""

_DRAWING_CONTINUATION_PROMPT = """
Output a compact JSON object {"paths":[...]} with two to four new short strokes.
A stroke starts ["M",x,y], followed by ["Q",cx,cy,x,y] or ["L",x,y].
Coordinates are 0–100. The y axis increases down.
"""


def find_vibe_executable() -> str | None:
    """Locate the Mistral Vibe CLI executable on PATH or under ~/.local/bin."""
    for name in ("vibe", "vibe.exe"):
        found = shutil.which(name)
        if found:
            return found
    for cand in ("~/.local/bin/vibe.exe", "~/.local/bin/vibe"):
        path = os.path.expanduser(cand)
        if os.path.isfile(path):
            return path
    return None


def normalize_chat_url(url: str) -> str:
    """Normalize an OpenAI-compatible base or completions URL to .../chat/completions."""
    u = url.strip().rstrip("/")
    if u.endswith("/chat/completions"):
        return u
    if u.endswith("/v1"):
        return f"{u}/chat/completions"
    if re.search(r"/v\d+(?:beta\d*)?$", u):
        return f"{u}/chat/completions"
    return f"{u}/v1/chat/completions"


def _models_url_from_chat(chat_url: str) -> str:
    u = chat_url.strip().rstrip("/")
    if u.endswith("/chat/completions"):
        return u[: -len("/chat/completions")] + "/models"
    return f"{u}/models"


def _probe_models(models_url: str, api_key: str | None = None, timeout_s: float = 0.8) -> list[str]:
    headers: dict[str, str] = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    try:
        resp = requests.get(models_url, headers=headers, timeout=timeout_s)
        if resp.status_code != 200:
            return []
        payload = resp.json()
        data = payload.get("data", [])
        if isinstance(data, list):
            ids = [str(item.get("id", "")).strip() for item in data if isinstance(item, dict)]
            return [mid for mid in ids if mid]
    except Exception:
        return []
    return []


def _pick_best_model(model_ids: list[str]) -> str | None:
    if not model_ids:
        return None
    for pref in _PREFERRED_LOCAL_PREFIXES:
        for mid in model_ids:
            if pref in mid.lower():
                return mid
    return model_ids[0]


def _make_vibe_config(vibe_exe: str, requested_model: str) -> LLMConfig:
    vibe_model = requested_model or os.environ.get("PEN_VIBE_MODEL", "").strip() or _DEFAULT_VIBE_MODEL
    return LLMConfig(
        api_url="vibe://cli",
        model=vibe_model,
        api_key=None,
        provider_name="vibe",
        backend="vibe",
        executable=vibe_exe,
    )


def discover_llm_config(
    llm_url: str | None = None,
    llm_model: str | None = None,
    llm_key: str | None = None,
    timeout_s: float = 0.8,
    prefer_backend: str | None = None,
) -> LLMConfig | None:
    """Discover the active LLM backend (Vibe CLI, explicit URL, local Ollama/LM Studio, or cloud env)."""
    env_url = os.environ.get("PEN_LLM_URL", "").strip()
    env_model = os.environ.get("PEN_LLM_MODEL", "").strip()
    env_key = os.environ.get("PEN_LLM_API_KEY", "").strip()

    explicit_url = (llm_url or env_url or "").strip()
    requested_model = (llm_model or env_model or "").strip()
    resolved_key = llm_key or env_key or None

    if prefer_backend == "vibe":
        vibe_exe = find_vibe_executable()
        return _make_vibe_config(vibe_exe, requested_model) if vibe_exe else None

    if explicit_url:
        if explicit_url.lower() in ("vibe", "vibe://cli"):
            vibe_exe = find_vibe_executable()
            return _make_vibe_config(vibe_exe, requested_model) if vibe_exe else None
        chat_url = normalize_chat_url(explicit_url)
        model = requested_model
        if not model:
            model = _pick_best_model(_probe_models(_models_url_from_chat(chat_url), resolved_key, timeout_s)) or "local-model"
        return LLMConfig(
            api_url=chat_url,
            model=model,
            api_key=resolved_key,
            provider_name="explicit" if llm_url else "env",
            backend="http",
        )

    # Primary local agentic CLI backend: Mistral Vibe (keyring-backed mistral-medium-3.5)
    vibe_exe = find_vibe_executable()
    if vibe_exe:
        return _make_vibe_config(vibe_exe, requested_model)

    # Probe local Ollama and LM Studio servers cleanly with a short timeout
    local_candidates = (
        ("ollama", "http://127.0.0.1:11434/v1/chat/completions", "http://127.0.0.1:11434/v1/models"),
        ("lmstudio", "http://127.0.0.1:1234/v1/chat/completions", "http://127.0.0.1:1234/v1/models"),
    )
    for pname, chat_url, models_url in local_candidates:
        models = _probe_models(models_url, resolved_key, timeout_s=timeout_s)
        if models:
            chosen = requested_model if requested_model else _pick_best_model(models)
            if chosen:
                return LLMConfig(api_url=chat_url, model=chosen, api_key=resolved_key, provider_name=pname, backend="http")

    # Cloud API fallbacks via environment variables
    openai_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if openai_key:
        model = requested_model or os.environ.get("OPENAI_MODEL", "").strip() or "gpt-4o-mini"
        return LLMConfig(
            api_url="https://api.openai.com/v1/chat/completions",
            model=model,
            api_key=openai_key,
            provider_name="openai",
            backend="http",
        )

    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if gemini_key:
        model = requested_model or os.environ.get("GEMINI_MODEL", "").strip() or "gemini-2.5-flash"
        return LLMConfig(
            api_url="https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
            model=model,
            api_key=gemini_key,
            provider_name="gemini",
            backend="http",
        )

    return None


def format_brain_status(
    llm_url: str | None = None,
    llm_model: str | None = None,
    llm_key: str | None = None,
) -> str:
    """Return a diagnostic report of available LLM and SymPy brain backends."""
    lines = ["=== PenBrain Backend Check ==="]
    vibe_exe = find_vibe_executable()
    vibe_model = llm_model or os.environ.get("PEN_VIBE_MODEL", "").strip() or _DEFAULT_VIBE_MODEL
    lines.append(
        f"- Vibe CLI: {'ONLINE (' + vibe_exe + ', default model=' + vibe_model + ')' if vibe_exe else 'not detected'}"
    )
    ollama_models = _probe_models("http://127.0.0.1:11434/v1/models", timeout_s=0.8)
    lms_models = _probe_models("http://127.0.0.1:1234/v1/models", timeout_s=0.8)
    lines.append(f"- Ollama (127.0.0.1:11434): {'ONLINE ' + str(ollama_models[:4]) if ollama_models else 'not detected'}")
    lines.append(f"- LM Studio (127.0.0.1:1234): {'ONLINE ' + str(lms_models[:4]) if lms_models else 'not detected'}")
    lines.append(f"- PEN_LLM_URL: {'set' if os.environ.get('PEN_LLM_URL') else 'unset'}")
    lines.append(f"- OPENAI_API_KEY: {'set' if os.environ.get('OPENAI_API_KEY') else 'unset'}")
    lines.append(f"- GEMINI_API_KEY: {'set' if os.environ.get('GEMINI_API_KEY') else 'unset'}")

    active = discover_llm_config(llm_url=llm_url, llm_model=llm_model, llm_key=llm_key)
    if active:
        lines.append(f"Active LLM backend: {active.provider_name} | model={active.model} | url={active.api_url}")
    else:
        lines.append("Active LLM backend: none (question pages require a model)")
        lines.append(
            "To enable arbitrary LLM reasoning/drawing, install Vibe CLI, start Ollama/LM Studio, or set OPENAI_API_KEY / GEMINI_API_KEY / PEN_LLM_URL."
        )
    return "\n".join(lines)


def _extract_json_object(raw_text: str) -> dict:
    """Extract the first/best valid JSON object from raw, fenced, or CLI-prefixed text."""
    txt = raw_text.strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt, flags=re.DOTALL).strip()

    try:
        obj = json.loads(txt)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    # Prefer fenced ```json blocks anywhere in the output (e.g. after Vibe keyring/config warnings)
    for m in re.finditer(r"```(?:json)?\s*(\{.*?\})\s*```", raw_text, flags=re.DOTALL):
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue

    # Robustly scan balanced JSON objects so stray '{...}' in CLI warnings never break parsing
    decoder = json.JSONDecoder()
    candidates: list[dict] = []
    pos = 0
    while pos < len(txt):
        idx = txt.find("{", pos)
        if idx == -1:
            break
        try:
            obj, end = decoder.raw_decode(txt, idx)
            if isinstance(obj, dict):
                candidates.append(obj)
                pos = end
                continue
        except json.JSONDecodeError:
            pass
        pos = idx + 1

    for cand in candidates:
        if "task_type" in cand:
            return cand
    if candidates:
        return candidates[-1]
    raise ValueError("LLM response did not contain a valid JSON object.")


def _extract_boxed_core(latex_lines: list[str]) -> str | None:
    """Extract normalized inner text of the last \\boxed{...} expression if present."""
    for line in reversed(latex_lines):
        idx = line.rfind(r"\boxed{")
        if idx == -1:
            continue
        pos = idx + len(r"\boxed{")
        depth = 1
        start = pos
        while pos < len(line) and depth > 0:
            if line[pos] == "{":
                depth += 1
            elif line[pos] == "}":
                depth -= 1
            pos += 1
        if depth == 0:
            inner = line[start : pos - 1]
            return re.sub(r"[\s\\,;]+", "", inner).lower()
    return None


def _latex_lines_parse_cleanly(lines: list[str]) -> bool:
    if not lines:
        return False
    for line in lines:
        if not line or not line.strip():
            return False
        try:
            parse_latex_math(line)
        except Exception:
            return False
    return True


def _clean_pt2(raw_pt: object) -> list[float] | None:
    if not isinstance(raw_pt, (list, tuple, np.ndarray)) or len(raw_pt) < 2:
        return None
    try:
        x, y = float(raw_pt[0]), float(raw_pt[1])
    except (TypeError, ValueError):
        return None
    if not (np.isfinite(x) and np.isfinite(y)):
        return None
    return [x, y]


def _clean_pts_list(raw_pts: object, min_len: int = 2) -> list[list[float]]:
    if not isinstance(raw_pts, (list, tuple, np.ndarray)):
        return []
    out: list[list[float]] = []
    for p in raw_pts:
        cp = _clean_pt2(p)
        if cp is not None:
            out.append(cp)
    return out if len(out) >= min_len else []


def _sanitize_drawing_spec(raw_spec: object) -> dict | None:
    """Validate and sanitize an LLM-emitted declarative drawing_spec dictionary."""
    if not isinstance(raw_spec, dict):
        return None

    clean: dict[str, object] = {"title": str(raw_spec.get("title", "AI Sketch"))[:60]}
    bounds = raw_spec.get("bounds", [0.0, 0.0, 1.0, 1.0])
    try:
        arr = np.asarray(bounds, dtype=float).reshape(-1)
        if arr.size == 4 and np.all(np.isfinite(arr)) and arr[2] > arr[0] and arr[3] > arr[1]:
            clean["bounds"] = [float(v) for v in arr]
        else:
            clean["bounds"] = [0.0, 0.0, 1.0, 1.0]
    except Exception:
        clean["bounds"] = [0.0, 0.0, 1.0, 1.0]

    def _parse_seg(item: object) -> tuple[list[float], list[float], bool, float] | None:
        if isinstance(item, dict):
            p0 = _clean_pt2(item.get("p0"))
            p1 = _clean_pt2(item.get("p1"))
            if p0 is None or p1 is None:
                return None
            return p0, p1, bool(item.get("arrow", False)), float(item.get("bow", 0.0005))
        if isinstance(item, (list, tuple)):
            if len(item) == 4 and not isinstance(item[0], (list, tuple, np.ndarray)):
                p0 = _clean_pt2(item[:2])
                p1 = _clean_pt2(item[2:4])
                if p0 is not None and p1 is not None:
                    return p0, p1, False, 0.0005
            elif len(item) >= 2:
                p0 = _clean_pt2(item[0])
                p1 = _clean_pt2(item[1])
                if p0 is not None and p1 is not None:
                    return p0, p1, False, 0.0005
        return None

    lines_clean: list[dict] = []
    for item in raw_spec.get("lines", []) or []:
        seg = _parse_seg(item)
        if seg is not None:
            p0, p1, is_arrow, bow = seg
            if not np.isfinite(bow):
                bow = 0.0005
            lines_clean.append({"p0": p0, "p1": p1, "arrow": is_arrow, "bow": bow})
    if lines_clean:
        clean["lines"] = lines_clean

    arrows_clean: list[dict] = []
    for item in raw_spec.get("arrows", []) or []:
        seg = _parse_seg(item)
        if seg is not None:
            p0, p1, _, _ = seg
            arrows_clean.append({"p0": p0, "p1": p1})
    if arrows_clean:
        clean["arrows"] = arrows_clean

    for key, default_closed, min_pts in (("polylines", False, 2), ("polygons", True, 3)):
        cleaned_polys: list[dict] = []
        for item in raw_spec.get(key, []) or []:
            if isinstance(item, dict):
                pts = _clean_pts_list(item.get("points"), min_len=min_pts)
                if pts:
                    cleaned_polys.append(
                        {
                            "points": pts,
                            "closed": bool(item.get("closed", default_closed)),
                            "separate_edges": bool(item.get("separate_edges", True)),
                        }
                    )
            else:
                pts = _clean_pts_list(item, min_len=min_pts)
                if pts:
                    cleaned_polys.append({"points": pts, "closed": default_closed, "separate_edges": True})
        if cleaned_polys:
            clean[key] = cleaned_polys

    circles_clean: list[dict] = []
    for item in raw_spec.get("circles", []) or []:
        try:
            if isinstance(item, dict):
                c = _clean_pt2(item.get("center"))
                r = float(item.get("radius", 0.0))
                n_pts = max(8, int(item.get("n_pts", 24)))
            elif isinstance(item, (list, tuple)) and len(item) >= 3:
                c = _clean_pt2(item[:2])
                r = float(item[2])
                n_pts = 24
            else:
                c, r, n_pts = None, 0.0, 24
            if c is not None and np.isfinite(r) and r > 1e-5:
                circles_clean.append({"center": c, "radius": r, "n_pts": n_pts})
        except (TypeError, ValueError):
            continue
    if circles_clean:
        clean["circles"] = circles_clean

    arcs_clean: list[dict] = []
    for item in raw_spec.get("arcs", []) or []:
        try:
            if isinstance(item, dict):
                c = _clean_pt2(item.get("center"))
                r = float(item.get("radius", 0.0))
                if c is None or not np.isfinite(r) or r <= 1e-5:
                    continue
                if "theta0_deg" in item or "theta1_deg" in item:
                    t0 = float(item.get("theta0_deg", 0.0))
                    t1 = float(item.get("theta1_deg", 90.0))
                    if np.isfinite(t0) and np.isfinite(t1):
                        arcs_clean.append({"center": c, "radius": r, "theta0_deg": t0, "theta1_deg": t1})
                else:
                    t0 = float(item.get("theta0", 0.0))
                    t1 = float(item.get("theta1", np.pi / 2))
                    if np.isfinite(t0) and np.isfinite(t1):
                        arcs_clean.append({"center": c, "radius": r, "theta0": t0, "theta1": t1})
            elif isinstance(item, (list, tuple)) and len(item) >= 5:
                c = _clean_pt2(item[:2])
                r = float(item[2])
                t0, t1 = float(item[3]), float(item[4])
                if c is not None and np.isfinite(r) and r > 1e-5 and np.isfinite(t0) and np.isfinite(t1):
                    arcs_clean.append({"center": c, "radius": r, "theta0": t0, "theta1": t1})
        except (TypeError, ValueError):
            continue
    if arcs_clean:
        clean["arcs"] = arcs_clean

    curves_clean: list[dict] = []
    for item in raw_spec.get("curves", []) or []:
        if isinstance(item, dict):
            pts = _clean_pts_list(item.get("points"), min_len=2)
            if pts:
                cusps = [int(i) for i in (item.get("cusps") or ()) if isinstance(i, (int, float)) and 0 <= int(i) < len(pts)]
                curves_clean.append({"points": pts, "cusps": cusps})
        else:
            pts = _clean_pts_list(item, min_len=2)
            if pts:
                curves_clean.append({"points": pts, "cusps": []})
    if curves_clean:
        clean["curves"] = curves_clean

    shaded_clean: list[dict] = []
    for item in raw_spec.get("shaded_regions", []) or []:
        try:
            if isinstance(item, dict):
                poly = _clean_pts_list(item.get("polygon"), min_len=3)
                ang = float(item.get("angle_deg", 45.0))
            elif isinstance(item, (list, tuple)) and len(item) >= 1:
                poly = _clean_pts_list(item[0], min_len=3)
                ang = float(item[1]) if len(item) > 1 else 45.0
            else:
                poly, ang = [], 45.0
            if poly and np.isfinite(ang):
                shaded_clean.append({"polygon": poly, "angle_deg": ang})
        except (TypeError, ValueError):
            continue
    if shaded_clean:
        clean["shaded_regions"] = shaded_clean

    labels_clean: list[dict] = []
    for item in raw_spec.get("labels", []) or []:
        try:
            if isinstance(item, dict):
                txt = str(item.get("text", "")).strip()
                pos = _clean_pt2(item.get("pos"))
                scale_fac = float(item.get("scale", 1.0))
                align = str(item.get("align", "center"))
            elif isinstance(item, (list, tuple)) and len(item) >= 3 and isinstance(item[2], str):
                pos = _clean_pt2(item[:2])
                txt = item[2].strip()
                scale_fac, align = 1.0, "center"
            elif isinstance(item, (list, tuple)) and len(item) >= 3:
                txt = str(item[0]).strip()
                pos = _clean_pt2(item[1:3])
                scale_fac, align = 1.0, "center"
            else:
                txt, pos, scale_fac, align = "", None, 1.0, "center"
            if txt and pos is not None and np.isfinite(scale_fac):
                labels_clean.append({"text": txt, "pos": pos, "scale": float(np.clip(scale_fac, 0.4, 2.0)), "align": align})
        except (TypeError, ValueError):
            continue
    if labels_clean:
        clean["labels"] = labels_clean

    geom_keys = ("lines", "arrows", "polylines", "polygons", "circles", "arcs", "curves", "shaded_regions", "labels")
    return clean if any(k in clean for k in geom_keys) else None


def _looks_like_math_prompt(prompt: str) -> bool:
    """Heuristic check deciding whether a prompt is mathematical vs general prose."""
    norm = _normalize_input(prompt)
    low = _turkish_lower(norm)
    if ";" in norm or "=" in norm:
        return True
    if re.search(r"\b(?:d\s*/\s*d[a-z]|int(?:egral|egrate)?|turev|türev|pythagoras|pisagor|triangle|dik\s+[uü][cç]gen|hipoten[uü]s)\b", low):
        return True
    if re.search(r"\b(?:plot|graph|grafik|grafi[gğ]ini)\b", low):
        return True
    if re.search(r"\b(?:arccos|arcsin|arctan|sin|cos|tan|cot|sqrt|ln|log|exp)\s*\(", low):
        return True
    if re.search(r"[xyt]\s*\^\s*\d|\d\s*[xyt]", low):
        return True
    return False


class PenBrain:
    """Hybrid LLM + SymPy-verified cognitive planner for autonomous writing, drawing, and solving."""

    def __init__(
        self,
        mode: str = "auto",
        llm_url: str | None = None,
        llm_model: str | None = None,
        llm_key: str | None = None,
        timeout_s: float = 60.0,
    ):
        self.mode = mode
        self.llm_url = llm_url
        self.llm_model = llm_model
        self.llm_key = llm_key
        self.timeout_s = float(timeout_s)

    def _offline_plan(self, prompt: str, include_diagram: bool = True) -> PenPagePlan:
        """Intelligently route Turkish/English prompts offline using SymPy + preset sketchers."""
        raw = prompt.strip()
        low = _turkish_lower(raw)

        # 1. Explicit writing prefix ("yaz:", "write:", "not al:")
        m_write = re.match(r"^(?:yaz|not\s+al|write|note)\s*:\s*(.+)$", low, re.DOTALL)
        if m_write:
            body = raw[m_write.start(1) :].strip()
            return PenPagePlan(
                task_type="write",
                header_text="Notes  —  Autonomous Pen Writing",
                paper_style="ruled",
                text_blocks=[body],
                brain_source="offline-write",
            )

        # 2. Function plot or math problem (checked before generic drawing presets so "plot sin(x)" plots mathematically)
        if _looks_like_math_prompt(raw):
            try:
                sol: SolutionPlan = solve_math_problem(raw, include_diagram=include_diagram)
                return PenPagePlan(
                    task_type="solve",
                    header_text=sol.question_text,
                    paper_style="exam",
                    latex_lines=[st.latex for st in sol.steps],
                    diagram=sol.diagram,
                    brain_source="offline-sympy",
                    verification_notes=["Solved & verified symbolically with SymPy"],
                )
            except Exception:
                pass

        # 3. Built-in drawing presets (e.g., "draw house", "sketch unit circle", "draw cube")
        draw_intent = bool(re.search(r"(?:[cç]iz|draw|sketch)", low))
        if draw_intent:
            padded_low = f" {low} "
            for preset, kws in _PRESET_KEYWORDS:
                if any(kw in padded_low for kw in kws):
                    return PenPagePlan(
                        task_type="draw",
                        header_text=f"Sketch:  {preset.replace('_', ' ').title()}",
                        paper_style="sketch",
                        drawing_preset=preset,
                        brain_source="offline-drawing",
                    )

        # 4. General prose fallback
        return PenPagePlan(
            task_type="write",
            header_text="Notes  —  Autonomous Pen Writing",
            paper_style="ruled",
            text_blocks=[raw],
            brain_source="offline-write",
        )

    def _call_vibe(self, cfg: LLMConfig, prompt: str, system_prompt: str = _BRAIN_SYSTEM_PROMPT) -> dict:
        """Invoke headless Mistral Vibe CLI hidden with temp system/user prompt files."""
        sys_path: str | None = None
        usr_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", suffix="_sys.txt", encoding="utf-8", delete=False
            ) as sf:
                sf.write(system_prompt)
                sys_path = sf.name
            with tempfile.NamedTemporaryFile(
                mode="w", suffix="_usr.txt", encoding="utf-8", delete=False
            ) as uf:
                uf.write(prompt)
                usr_path = uf.name

            cmd = [
                cfg.executable or "vibe",
                "--system-prompt-file",
                sys_path,
                "--prompt-file",
                usr_path,
                "--workdir",
                tempfile.gettempdir(),
                "--model",
                cfg.model,
                "--max-turns",
                "1",
                "--enabled-tools",
                "no_tools",  # This backend returns commands as JSON for the simulator to execute.
                "--output",
                "text",
                "--time-limit",
                str(max(15, int(round(self.timeout_s)))),
            ]
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.timeout_s + 15.0,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        finally:
            for tmp_p in (sys_path, usr_path):
                if tmp_p and os.path.exists(tmp_p):
                    try:
                        os.unlink(tmp_p)
                    except OSError:
                        pass

        combined = "\n".join(part for part in (proc.stdout, proc.stderr) if part).strip()
        if proc.returncode != 0 and "{" not in proc.stdout:
            if proc.returncode == 3 and "deadline" in combined.lower():
                raise TimeoutError("Vibe reached its response deadline.")
            raise RuntimeError(f"Vibe CLI failed (rc={proc.returncode}): {combined[-400:]}")
        try:
            return _extract_json_object(proc.stdout)
        except ValueError:
            return _extract_json_object(combined)

    def _call_http(self, cfg: LLMConfig, prompt: str, system_prompt: str = _BRAIN_SYSTEM_PROMPT) -> dict:
        headers = {"Content-Type": "application/json"}
        if cfg.api_key:
            headers["Authorization"] = f"Bearer {cfg.api_key}"
        payload = {
            "model": cfg.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.2,
        }
        resp = requests.post(cfg.api_url, headers=headers, json=payload, timeout=self.timeout_s)
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]
        return _extract_json_object(content)

    def _call_llm(self, cfg: LLMConfig, prompt: str, system_prompt: str = _BRAIN_SYSTEM_PROMPT) -> dict:
        if cfg.backend == "vibe":
            return self._call_vibe(cfg, prompt, system_prompt)
        return self._call_http(cfg, prompt, system_prompt)

    def _verify_and_ground_plan(
        self,
        raw_prompt: str,
        data: dict,
        cfg: LLMConfig,
        include_diagram: bool,
    ) -> PenPagePlan:
        notes: list[str] = []
        task_type = str(data.get("task_type", "write")).strip().lower()
        if task_type not in ("solve", "write", "draw", "mixed"):
            task_type = "mixed"

        text_blocks = [str(t).strip() for t in (data.get("text_blocks") or []) if str(t).strip()]
        raw_latex = [str(ln).strip() for ln in (data.get("latex_lines") or []) if str(ln).strip()]
        clean_latex = [_clean_latex_str(ln) for ln in raw_latex]

        heading_text = data.get("heading_text")
        heading_text = str(heading_text).strip() if heading_text else None
        drawing_spec = _sanitize_drawing_spec(data.get("drawing_spec"))
        drawing_preset = data.get("drawing_preset")
        drawing_preset = str(drawing_preset).strip() if drawing_preset else None

        raw_header = str(data.get("header_text") or "").strip()
        if raw_header:
            header_text = raw_header
        elif heading_text:
            header_text = heading_text
        elif drawing_spec is not None and drawing_spec.get("title"):
            header_text = f"Sketch:  {drawing_spec['title']}"
        else:
            header_text = raw_prompt[:60]
        paper_style = str(data.get("paper_style") or "").strip().lower()

        diagram: DiagramSpec | None = None
        sym_info = data.get("sympy_verify")
        sym_kind = str(sym_info.get("kind", "none")).strip().lower() if isinstance(sym_info, dict) else "none"
        canon_prob: str | None = None
        if sym_kind != "none":
            cand = str(sym_info.get("problem", "")).strip()
            if cand:
                if sym_kind == "plot" and not re.match(r"^\s*(?:plot|graph|sketch|grafik|[cç]iz)\b", _turkish_lower(cand)):
                    cand = f"plot {cand}"
                elif sym_kind == "derivative" and not re.match(r"^\s*(?:d\s*/\s*d[a-zA-Z]|t[uü]rev|diff|deriv)", _turkish_lower(cand)):
                    cand = f"d/dx ({cand})"
                elif sym_kind == "integral" and not re.match(r"^\s*(?:\\?int|∫)", _turkish_lower(cand)):
                    cand = f"int {cand}"
                canon_prob = cand
        if canon_prob is None and (task_type == "solve" or _looks_like_math_prompt(raw_prompt)):
            canon_prob = raw_prompt

        if canon_prob:
            try:
                sym_plan = solve_math_problem(canon_prob, include_diagram=include_diagram)
                sym_latex = [st.latex for st in sym_plan.steps]
                diagram = sym_plan.diagram
                if diagram is not None and sym_kind in ("plot", "triangle", "integral", "equation", "none"):
                    # Keep SymPy's exact mathematical graph instead of an approximate LLM hand-sketch
                    if drawing_spec is not None or drawing_preset is not None:
                        drawing_spec = None
                        drawing_preset = None
                        notes.append("Replaced LLM sketch with exact SymPy diagram")
                if not raw_header or header_text == raw_prompt[:60]:
                    header_text = sym_plan.question_text

                llm_valid = _latex_lines_parse_cleanly(clean_latex)
                llm_box = _extract_boxed_core(clean_latex) if llm_valid else None
                sym_box = _extract_boxed_core(sym_latex)

                if not llm_valid:
                    clean_latex = sym_latex
                    notes.append("SymPy supplied verified LaTeX steps (LLM lines missing or unparseable)")
                elif sym_box and (llm_box is None or sym_box != llm_box):
                    clean_latex = sym_latex
                    if llm_box is None:
                        notes.append("SymPy completed full boxed solution steps")
                    else:
                        notes.append(f"SymPy corrected final answer ('{llm_box}' -> '{sym_box}')")
                else:
                    notes.append("SymPy verified steps and grounded exact diagram")
            except Exception as exc:
                notes.append(f"SymPy verification skipped ({exc})")

        # Ensure remaining LLM latex lines actually parse without crashing PageComposer
        if clean_latex and not _latex_lines_parse_cleanly(clean_latex):
            clean_latex = []
            notes.append("Dropped unparseable LaTeX lines")

        if not paper_style or paper_style not in ("exam", "ruled", "sketch", "blank"):
            if task_type == "draw":
                paper_style = "sketch"
            elif task_type == "write":
                paper_style = "ruled"
            else:
                paper_style = "exam"

        # If task ended up empty (e.g. draw failed), fall back cleanly
        if not text_blocks and not clean_latex and diagram is None and drawing_spec is None and drawing_preset is None:
            fallback = self._offline_plan(raw_prompt, include_diagram=include_diagram)
            fallback.verification_notes.append("LLM returned empty plan; used offline fallback")
            return fallback

        return PenPagePlan(
            task_type=task_type,
            header_text=header_text,
            paper_style=paper_style,
            heading_text=heading_text,
            text_blocks=text_blocks,
            latex_lines=clean_latex,
            diagram=diagram,
            drawing_spec=drawing_spec,
            drawing_preset=drawing_preset,
            brain_source=f"llm:{cfg.provider_name}({cfg.model})+sympy",
            verification_notes=notes,
        )

    def solve_question(
        self, question: str, include_diagram: bool = True, *, allow_drawing: bool = False
    ) -> PenPagePlan:
        """Plan a worked solution or, for an explicit CLI request, a standalone sketch."""
        if not question.strip():
            raise ValueError("The question is empty.")
        if self.mode == "offline":
            raise ValueError("Question pages need a language model. Select auto, llm, or vibe.")
        cfg = discover_llm_config(self.llm_url, self.llm_model, self.llm_key,
                                  prefer_backend="vibe" if self.mode == "vibe" else None)
        if cfg is None:
            raise RuntimeError("No question-solving model found. Use --check-brain or configure --llm-url and --llm-model.")
        instructions = _QUESTION_PROMPT
        if not include_diagram:
            instructions += " For worked solutions, omit optional diagrams."
        if allow_drawing:
            instructions += _STANDALONE_DRAWING_PROMPT + _PEN_COMMANDS
            prompt = f"Solve a question step by step or sketch the requested subject.\n\nInput:\n{question}"
        else:
            prompt = f"Choose the shortest clear method and show why it works.\n\nQuestion:\n{question}"
        source = f"{cfg.provider_name}/{cfg.model}"
        for attempt in range(2):
            try:
                reply = self._call_llm(cfg, prompt, instructions)
                if allow_drawing and reply.get("task_type") == "draw":
                    paths = parse_pen_paths(reply.get("paths"))
                    if not paths:
                        raise ValueError("The first drawing pass needs a visible outline.")
                    return PenPagePlan(
                        task_type="draw", header_text=question, paper_style="whiteboard",
                        sketch=PenSketch(cfg, paths), brain_source=source,
                    )
                if isinstance(reply.get("unsolved"), str) and reply["unsolved"].strip():
                    return PenPagePlan(
                        task_type="unsolved", header_text=question, paper_style="booklet",
                        text_blocks=[reply["unsolved"].strip()], brain_source=source,
                    )
                steps, answer = reply.get("steps"), reply.get("answer")
                if not isinstance(steps, list) or not 2 <= len(steps) <= 5:
                    raise ValueError("Expected 2 to 5 solution steps in order.")
                if not isinstance(answer, str) or not answer.strip():
                    raise ValueError("Expected a final answer.")
                answer = " ".join(answer.split())
                worked_steps = []
                seen_work = set()
                for number, step in enumerate(steps, start=1):
                    if not isinstance(step, dict):
                        raise ValueError(f"Step {number} must be an object with why and work fields.")
                    why, work = step.get("why"), step.get("work")
                    if not isinstance(why, str) or not why.strip() or not isinstance(work, str) or not work.strip():
                        raise ValueError(f"Step {number} needs both a reason and the calculation or inference.")
                    why = " ".join(why.split())
                    work_lines = [" ".join(line.split()) for line in work.splitlines() if line.strip()]
                    work_key = " ".join(work_lines).rstrip(".").casefold()
                    if work_key == why.rstrip(".").casefold() or work_key in seen_work:
                        raise ValueError(f"Step {number} needs distinct working that follows its reason.")
                    seen_work.add(work_key)
                    worked_steps.append("\n".join([f"{number}. {why}", *(f"   {line}" for line in work_lines)]))
                return PenPagePlan(
                    task_type="solve", header_text=question, paper_style="booklet",
                    text_blocks=[*worked_steps, f"\n{answer}"],
                    drawing_spec=_sanitize_drawing_spec(reply.get("drawing_spec")) if include_diagram else None,
                    brain_source=source,
                )
            except (requests.RequestException, subprocess.SubprocessError, OSError) as exc:
                raise RuntimeError(f"Question model {cfg.provider_name}/{cfg.model} failed: {exc}") from exc
            except (ValueError, KeyError, IndexError, TypeError) as exc:
                if attempt:
                    raise ValueError(f"Invalid board plan: {exc}") from exc
                instructions += f" Return the required JSON object. Previous format error: {exc}"

    def continue_sketch(self, question: str, sketch: PenSketch, ink_map: str) -> list[PenPath]:
        """Ask the model for a new drawing pass after observing measured ink."""
        stage = (
            "Add the main interior lines. For a tree, add curved branches."
            if sketch.completed_passes == 1 else "Add a few small finishing details in the empty areas."
        )
        endpoints = []
        for path in sketch.paths[-6:]:
            end = path[-1] if path[-1][0] != "Z" else path[0]
            endpoints.append([path[0][-2:], end[-2:]])
        prompt = (
            f"Continue this sketch: {question}. {stage} "
            f"Earlier stroke endpoints: {json.dumps(endpoints, separators=(',', ':'))}. "
            f"Measured ink, x spans by y band: {ink_map}."
        )
        for attempt in range(2):
            try:
                reply = self._call_llm(sketch.config, prompt, _DRAWING_CONTINUATION_PROMPT)
                paths = parse_pen_paths(reply.get("paths"))
                if not paths and sketch.completed_passes == 1:
                    raise ValueError("The second pass needs at least one structural stroke.")
                return paths
            except (TimeoutError, subprocess.TimeoutExpired, requests.Timeout) as exc:
                if attempt:
                    raise RuntimeError(f"Drawing pass {sketch.completed_passes + 1} timed out twice.") from exc
                prompt += "\nKeep this pass to a few short, distinct paths."
            except (requests.RequestException, subprocess.SubprocessError, OSError) as exc:
                raise RuntimeError(f"Drawing model failed during pass {sketch.completed_passes + 1}: {exc}") from exc
            except (ValueError, KeyError, IndexError, TypeError) as exc:
                if attempt:
                    raise ValueError(f"Invalid drawing pass {sketch.completed_passes + 1}: {exc}") from exc
                prompt += f"\nCorrect the previous format problem: {exc}"

    def plan(self, prompt: str, include_diagram: bool = True) -> PenPagePlan:
        """Plan an autonomous pen page from any natural-language prompt."""
        if self.mode == "offline":
            return self._offline_plan(prompt, include_diagram=include_diagram)

        prefer = "vibe" if self.mode == "vibe" else None
        cfg = discover_llm_config(
            llm_url=self.llm_url,
            llm_model=self.llm_model,
            llm_key=self.llm_key,
            prefer_backend=prefer,
        )
        if cfg is None:
            if self.mode in ("llm", "vibe"):
                raise RuntimeError(
                    f"Backend '{self.mode}' requested (--brain {self.mode}) but no matching Vibe CLI, Ollama/LM Studio server, or API key was detected."
                )
            return self._offline_plan(prompt, include_diagram=include_diagram)

        try:
            llm_data = self._call_llm(cfg, prompt)
            return self._verify_and_ground_plan(prompt, llm_data, cfg, include_diagram=include_diagram)
        except Exception as exc:
            if self.mode in ("llm", "vibe"):
                raise
            fallback = self._offline_plan(prompt, include_diagram=include_diagram)
            fallback.verification_notes.append(f"LLM fallback triggered ({exc})")
            return fallback
