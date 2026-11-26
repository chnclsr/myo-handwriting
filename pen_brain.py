"""Hybrid LLM + SymPy-verified cognitive planner for the autonomous physical pen.

Supports local OpenAI-compatible servers (Ollama / LM Studio), env-configured cloud
APIs (OpenAI / Gemini), and intelligent Turkish/English offline routing backed by
SymPy verification.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
import re
import numpy as np
import requests

from math_composer import DiagramSpec, parse_latex_math
from problem_solver import (
    SolutionPlan,
    _clean_latex_str,
    _normalize_input,
    _turkish_lower,
    solve_math_problem,
)


@dataclass
class LLMConfig:
    """Resolved OpenAI-compatible chat completions endpoint configuration."""

    api_url: str
    model: str
    api_key: str | None = None
    provider_name: str = "custom"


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

_BRAIN_SYSTEM_PROMPT = """You are the cognitive brain of an autonomous physical fountain/ballpoint pen writing on a landscape A4 sheet in MuJoCo.
Given ANY user prompt (Turkish or English), decide what the pen should do on paper and respond ONLY with a valid JSON object (no markdown commentary outside JSON).

Allowed task_type values:
- "solve": mathematical equation, derivative, integral, geometry, or function plot (compact left-column LaTeX steps + optional diagram).
- "write": free-form prose, notes, explanations, short answers, poems, or Turkish/English writing (keep under ~240 characters so handwriting fits neatly on A4).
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
2. When drawing ANY custom object (cat, rocket, tree, circuit, person, star, car, diagram), build a rich, recognizable vector drawing_spec inside bounds [0, 0, 1, 1] using 8-30 clean strokes (circles, arcs, polygons, curves, lines, short labels).
3. Whenever the prompt asks to solve, differentiate, integrate, plot a function, or solve geometry, populate sympy_verify with kind != "none" and canonical ASCII problem so SymPy verifies your answer and generates the exact mathematical curve."""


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


def discover_llm_config(
    llm_url: str | None = None,
    llm_model: str | None = None,
    llm_key: str | None = None,
    timeout_s: float = 0.8,
) -> LLMConfig | None:
    """Discover the active OpenAI-compatible LLM backend (explicit, local server, or cloud env)."""
    env_url = os.environ.get("PEN_LLM_URL", "").strip()
    env_model = os.environ.get("PEN_LLM_MODEL", "").strip()
    env_key = os.environ.get("PEN_LLM_API_KEY", "").strip()

    explicit_url = (llm_url or env_url or "").strip()
    requested_model = (llm_model or env_model or "").strip()
    resolved_key = llm_key or env_key or None

    if explicit_url:
        chat_url = normalize_chat_url(explicit_url)
        model = requested_model
        if not model:
            model = _pick_best_model(_probe_models(_models_url_from_chat(chat_url), resolved_key, timeout_s)) or "local-model"
        return LLMConfig(
            api_url=chat_url,
            model=model,
            api_key=resolved_key,
            provider_name="explicit" if llm_url else "env",
        )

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
                return LLMConfig(api_url=chat_url, model=chosen, api_key=resolved_key, provider_name=pname)

    # Cloud API fallbacks via environment variables
    openai_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if openai_key:
        model = requested_model or os.environ.get("OPENAI_MODEL", "").strip() or "gpt-4o-mini"
        return LLMConfig(
            api_url="https://api.openai.com/v1/chat/completions",
            model=model,
            api_key=openai_key,
            provider_name="openai",
        )

    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if gemini_key:
        model = requested_model or os.environ.get("GEMINI_MODEL", "").strip() or "gemini-2.5-flash"
        return LLMConfig(
            api_url="https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
            model=model,
            api_key=gemini_key,
            provider_name="gemini",
        )

    return None


def format_brain_status(
    llm_url: str | None = None,
    llm_model: str | None = None,
    llm_key: str | None = None,
) -> str:
    """Return a diagnostic report of available LLM and SymPy brain backends."""
    lines = ["=== PenBrain Backend Check ==="]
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
        lines.append("Active LLM backend: none (using upgraded SymPy + Turkish/English offline brain)")
        lines.append("To enable arbitrary LLM reasoning/drawing, start Ollama or LM Studio, or set OPENAI_API_KEY / GEMINI_API_KEY / PEN_LLM_URL.")
    return "\n".join(lines)


def _extract_json_object(raw_text: str) -> dict:
    """Parse JSON from a raw or markdown-fenced LLM response."""
    txt = raw_text.strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt, flags=re.DOTALL).strip()
    try:
        obj = json.loads(txt)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    first = txt.find("{")
    last = txt.rfind("}")
    if first != -1 and last > first:
        obj = json.loads(txt[first : last + 1])
        if isinstance(obj, dict):
            return obj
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


def _sanitize_drawing_spec(raw_spec: object) -> dict | None:
    """Validate and sanitize an LLM-emitted declarative drawing_spec dictionary."""
    if not isinstance(raw_spec, dict):
        return None
    keys_of_interest = ("lines", "arrows", "polylines", "polygons", "circles", "arcs", "curves", "shaded_regions", "labels")
    has_geom = any(bool(raw_spec.get(k)) for k in keys_of_interest)
    if not has_geom:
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

    for k in keys_of_interest:
        val = raw_spec.get(k)
        if isinstance(val, list) and val:
            clean[k] = val
    return clean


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

        # 2. Function plot or math problem (checked before generic drawing presets so "sin(x) çiz" plots mathematically)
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

        # 3. Built-in drawing presets ("ev çiz", "birim çember çiz", "draw cube")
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

    def _call_llm(self, cfg: LLMConfig, prompt: str) -> dict:
        headers = {"Content-Type": "application/json"}
        if cfg.api_key:
            headers["Authorization"] = f"Bearer {cfg.api_key}"
        payload = {
            "model": cfg.model,
            "messages": [
                {"role": "system", "content": _BRAIN_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.2,
        }
        resp = requests.post(cfg.api_url, headers=headers, json=payload, timeout=self.timeout_s)
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]
        return _extract_json_object(content)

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

        text_blocks = [str(t).strip() for t in data.get("text_blocks", []) if str(t).strip()]
        raw_latex = [str(ln).strip() for ln in data.get("latex_lines", []) if str(ln).strip()]
        clean_latex = [_clean_latex_str(ln) for ln in raw_latex]

        heading_text = data.get("heading_text")
        heading_text = str(heading_text).strip() if heading_text else None
        header_text = str(data.get("header_text") or heading_text or raw_prompt[:60]).strip()
        paper_style = str(data.get("paper_style") or "").strip().lower()

        drawing_spec = _sanitize_drawing_spec(data.get("drawing_spec"))
        drawing_preset = data.get("drawing_preset")
        drawing_preset = str(drawing_preset).strip() if drawing_preset else None

        diagram: DiagramSpec | None = None
        sym_info = data.get("sympy_verify")
        canon_prob: str | None = None
        if isinstance(sym_info, dict) and str(sym_info.get("kind", "none")).lower() != "none":
            cand = str(sym_info.get("problem", "")).strip()
            if cand:
                canon_prob = cand
        if canon_prob is None and (task_type == "solve" or _looks_like_math_prompt(raw_prompt)):
            canon_prob = raw_prompt

        if canon_prob:
            try:
                sym_plan = solve_math_problem(canon_prob, include_diagram=include_diagram)
                sym_latex = [st.latex for st in sym_plan.steps]
                diagram = sym_plan.diagram
                if not header_text or header_text == raw_prompt[:60]:
                    header_text = sym_plan.question_text

                llm_valid = _latex_lines_parse_cleanly(clean_latex)
                llm_box = _extract_boxed_core(clean_latex) if llm_valid else None
                sym_box = _extract_boxed_core(sym_latex)

                if not llm_valid:
                    clean_latex = sym_latex
                    notes.append("SymPy supplied verified LaTeX steps (LLM lines missing or unparseable)")
                elif sym_box and llm_box and sym_box != llm_box:
                    clean_latex = sym_latex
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

    def plan(self, prompt: str, include_diagram: bool = True) -> PenPagePlan:
        """Plan an autonomous pen page from any natural-language prompt."""
        if self.mode == "offline":
            return self._offline_plan(prompt, include_diagram=include_diagram)

        cfg = discover_llm_config(llm_url=self.llm_url, llm_model=self.llm_model, llm_key=self.llm_key)
        if cfg is None:
            if self.mode == "llm":
                raise RuntimeError(
                    "LLM mode requested (--brain llm) but no Ollama/LM Studio server or API key was detected."
                )
            return self._offline_plan(prompt, include_diagram=include_diagram)

        try:
            llm_data = self._call_llm(cfg, prompt)
            return self._verify_and_ground_plan(prompt, llm_data, cfg, include_diagram=include_diagram)
        except Exception as exc:
            if self.mode == "llm":
                raise
            fallback = self._offline_plan(prompt, include_diagram=include_diagram)
            fallback.verification_notes.append(f"LLM fallback triggered ({exc})")
            return fallback
