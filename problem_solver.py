"""Symbolic & LLM-ready math problem solver producing structured 2D SolutionPlans.

Supports quadratic/cubic/linear equations, 2x2 linear systems, symbolic derivatives,
definite & indefinite integrals, right-triangle Pythagorean geometry, function plots,
Turkish/English question prompts, general SymPy equations, and OpenAI-compatible LLMs.
"""

from dataclasses import dataclass, field, fields
import json
import re
import numpy as np
import requests
import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

from math_composer import DiagramSpec


@dataclass
class StepAction:
    """One handwritten line/step in a student-style derivation."""

    latex: str
    pause_s: float = 0.24
    note: str = ""


@dataclass
class SolutionPlan:
    """Complete structured output from the cognitive problem-solving layer."""

    question_text: str
    steps: list[StepAction] = field(default_factory=list)
    diagram: DiagramSpec | None = None


DEMO_PROBLEMS: list[str] = [
    "x^2 - 5x + 6 = 0",
    "int_0^2 x^2 dx",
    "triangle a=3 b=4",
    "x + y = 7; 2x - y = 2",
    "d/dx (x^3 - 3x)",
    "plot sin(x)",
]

_TRANSFORMS = standard_transformations + (implicit_multiplication_application, convert_xor)

_NAMED_FUNCS = (
    "arcsin",
    "arccos",
    "arctan",
    "sinh",
    "cosh",
    "tanh",
    "sin",
    "cos",
    "tan",
    "cot",
    "sec",
    "csc",
    "log",
    "ln",
    "exp",
)
_FUNC_CMD_RE = re.compile(r"\\(" + "|".join(_NAMED_FUNCS) + r")\b")
_FUNC_BRACE_RE = re.compile(r"\b(" + "|".join(_NAMED_FUNCS) + r")\{(\([^}]*\))\}")

_PREFIX_COLON_RE = re.compile(
    r"^(?:coz|çöz|cozum|çözüm|solve|hesapla|bul|find|calculate|compute|evaluate|eval|soru|problem)\s*:\s*",
    re.IGNORECASE,
)
_PREFIX_SPACE_RE = re.compile(
    r"^(?:coz|çöz|cozum|çözüm|solve|hesapla|bul|find|calculate|compute|evaluate)\s+(?![=+\-*/^])",
    re.IGNORECASE,
)


def _make_diagram_spec(**kwargs: object) -> DiagramSpec:
    """Construct DiagramSpec while gracefully ignoring fields not yet defined on DiagramSpec."""
    valid_fields = {f.name for f in fields(DiagramSpec)}
    filtered = {k: v for k, v in kwargs.items() if k in valid_fields}
    return DiagramSpec(**filtered)  # type: ignore[arg-type]


def _turkish_lower(s: str) -> str:
    """Lowercase string safely handling Turkish dotted capital I without combining marks."""
    return s.replace("İ", "i").replace("\u0307", "").lower()


def _normalize_input(problem_str: str) -> str:
    """Trim whitespace, normalize Unicode math shorthands, and strip Turkish/English prefixes."""
    s = problem_str.strip()
    s = s.replace("\u2212", "-").replace("²", "^2").replace("³", "^3")
    # Strip command prefixes such as "coz:", "çöz:", "solve:", "hesapla:", "bul:", "find:"
    for _ in range(3):
        s_low = _turkish_lower(s)
        m_col = _PREFIX_COLON_RE.match(s_low)
        if m_col:
            s = s[m_col.end() :].strip()
            continue
        m_sp = _PREFIX_SPACE_RE.match(s_low)
        if m_sp:
            s = s[m_sp.end() :].strip()
            continue
        break
    return s


def _clean_latex_str(txt: str) -> str:
    """Sanitize SymPy LaTeX output so every command maps to supported allograph glyphs."""
    # Convert \sin, \cos, \ln, etc. into plain letters since unknown \cmd renders as a dash
    txt = _FUNC_CMD_RE.sub(r"\1", txt)
    txt = re.sub(r"\\operatorname\{([^}]+)\}", r"\1", txt)
    txt = re.sub(r"\\mathrm\{([^}]+)\}", r"\1", txt)
    txt = re.sub(r"\\sqrt\[([^\]]+)\]\{([^}]+)\}", r"(\2)^{1/\1}", txt)
    txt = txt.replace(r"\left(", "(").replace(r"\right)", ")")
    txt = txt.replace(r"\left|", "|").replace(r"\right|", "|")
    txt = txt.replace(r"\cdot", r" \cdot ")
    txt = _FUNC_BRACE_RE.sub(r"\1\2", txt)
    txt = re.sub(r"^- ", "-", txt)
    txt = re.sub(r"\s+\)", ")", txt)
    return txt.strip()


def _clean_math_latex(expr: sp.Expr) -> str:
    """Convert a SymPy expression into clean LaTeX compatible with math_composer._LatexParser."""
    return _clean_latex_str(sp.latex(expr))


def _fmt_sym(val: sp.Expr) -> str:
    """Format a SymPy scalar/rational/radical cleanly for our LaTeX math AST."""
    val = sp.simplify(val)
    if val.is_Integer:
        return str(int(val))
    if val.is_Rational:
        return rf"\frac{{{val.p}}}{{{val.q}}}"
    return _clean_latex_str(sp.latex(val))


def _clean_poly_latex(expr: sp.Expr) -> str:
    """Convert a SymPy polynomial or factored expression into clean compact LaTeX."""
    txt = sp.latex(expr)
    txt = txt.replace(r"\left(", "(").replace(r"\right)", ")")
    txt = txt.replace(r"\cdot", "")
    txt = txt.replace(") (", ")(")
    return txt


def _paren_if_compound(expr: sp.Expr) -> str:
    """Wrap compound/negative/fractional expressions in parentheses before squaring."""
    tex = _fmt_sym(expr)
    if expr.is_Integer and expr >= 0:
        return tex
    if expr.is_Float and expr >= 0:
        return tex
    return rf"({tex})"


def _format_question_header(problem_str: str, verb: str = "Solve") -> str:
    """Render a clean human-readable ASCII/Unicode header string for printed exam paper."""
    s = problem_str.strip()
    s = re.sub(r"\^2\b", "²", s)
    s = re.sub(r"\^3\b", "³", s)
    return f"Problem:  {verb}   {s}"


def _parse_math_expr(expr_str: str, prefer_euler_e: bool = False) -> sp.Expr:
    """Parse an ASCII math expression with implicit multiplication and '^' exponentiation."""
    local_dict: dict[str, object] = {}
    if prefer_euler_e:
        local_dict["e"] = sp.E
    return parse_expr(expr_str, transformations=_TRANSFORMS, local_dict=local_dict)


def _solve_linear_system(raw: str, include_diagram: bool) -> SolutionPlan | None:
    """Solve a 2x2 linear system separated by ';' (e.g. 'x + y = 7; 2x - y = 2')."""
    parts = [p.strip() for p in raw.split(";") if p.strip()]
    if len(parts) != 2:
        return None

    eq_exprs: list[sp.Expr] = []
    for part in parts:
        lhs_s, rhs_s = part.split("=", 1) if "=" in part else (part, "0")
        eq_exprs.append(sp.expand(parse_expr(lhs_s, transformations=_TRANSFORMS) - parse_expr(rhs_s, transformations=_TRANSFORMS)))

    syms = sorted(eq_exprs[0].free_symbols | eq_exprs[1].free_symbols, key=lambda s: s.name)
    if len(syms) != 2:
        return None
    v1, v2 = (sp.Symbol("x"), sp.Symbol("y")) if {sp.Symbol("x"), sp.Symbol("y")} == set(syms) else (syms[0], syms[1])

    sol = sp.solve(eq_exprs, [v1, v2], dict=True)
    if not sol:
        return SolutionPlan(
            question_text=_format_question_header(raw),
            steps=[StepAction(latex=r"\boxed{\text{No unique solution}}")],
            diagram=None,
        )

    sol_map = sol[0]
    x_val, y_val = sp.simplify(sol_map[v1]), sp.simplify(sol_map[v2])

    a1 = sp.simplify(eq_exprs[0].coeff(v1))
    b1 = sp.simplify(eq_exprs[0].coeff(v2))
    c1 = sp.simplify(-eq_exprs[0].subs({v1: 0, v2: 0}))
    a2 = sp.simplify(eq_exprs[1].coeff(v1))
    b2 = sp.simplify(eq_exprs[1].coeff(v2))
    c2 = sp.simplify(-eq_exprs[1].subs({v1: 0, v2: 0}))

    steps: list[StepAction] = []
    # Elimination step when opposite or equal y-coefficients simplify immediately
    if b1 + b2 == 0 and (a1 + a2) != 0:
        a_sum = sp.simplify(a1 + a2)
        c_sum = sp.simplify(c1 + c2)
        prefix = "" if a_sum == 1 else _fmt_sym(a_sum)
        steps.append(
            StepAction(
                latex=rf"{prefix}{v1.name} \cancel{{+ {v2.name} - {v2.name}}} = {_fmt_sym(c1)} + {_fmt_sym(c2)}",
                pause_s=0.15,
                note="Add equations to eliminate second variable",
            )
        )
        if a_sum != 1:
            steps.append(
                StepAction(
                    latex=rf"{v1.name} = \frac{{{_fmt_sym(c_sum)}}}{{{_fmt_sym(a_sum)}}} = {_fmt_sym(x_val)}",
                    pause_s=0.24,
                )
            )
        else:
            steps.append(StepAction(latex=rf"{v1.name} = {_fmt_sym(x_val)}", pause_s=0.24))
    else:
        steps.append(
            StepAction(
                latex=rf"{v1.name} = {_fmt_sym(x_val)}, \; {v2.name} = {_fmt_sym(y_val)}",
                pause_s=0.18,
            )
        )

    # Back-substitution step
    steps.append(
        StepAction(
            latex=rf"{v2.name} = {_fmt_sym(y_val)}",
            pause_s=0.22,
            note="Substitute to find second variable",
        )
    )
    steps.append(
        StepAction(
            latex=rf"\boxed{{{v1.name} = {_fmt_sym(x_val)}, \; {v2.name} = {_fmt_sym(y_val)}}}",
            pause_s=0.25,
            note="Final boxed solution",
        )
    )

    diagram: DiagramSpec | None = None
    if include_diagram and all(val.is_number for val in (a1, b1, c1, a2, b2, c2, x_val, y_val)):
        fx, fy = float(x_val.evalf()), float(y_val.evalf())
        xmin, xmax = min(-0.5, fx - 2.5), max(1.0, fx + 2.5)
        ymin, ymax = min(-0.5, fy - 2.5), max(1.0, fy + 2.5)
        curves: list[np.ndarray] = []
        for ca, cb, cc in ((a1, b1, c1), (a2, b2, c2)):
            fa, fb, fc = float(ca.evalf()), float(cb.evalf()), float(cc.evalf())
            if abs(fb) > 1e-6:
                xs = np.linspace(xmin + 0.1, xmax - 0.1, 25)
                ys = (fc - fa * xs) / fb
                mask = (ys >= ymin + 0.05) & (ys <= ymax - 0.05)
                if np.sum(mask) >= 2:
                    curves.append(np.column_stack([xs[mask], ys[mask]]))
            elif abs(fa) > 1e-6:
                xv = fc / fa
                curves.append(np.array([[xv, ymin + 0.1], [xv, ymax - 0.1]]))
        diagram = DiagramSpec(
            x_range=(xmin, xmax),
            y_range=(ymin, ymax),
            curves=curves,
            dots=[(fx, fy, f"({_fmt_sym(x_val)},{_fmt_sym(y_val)})")],
            x_label=v1.name,
            y_label=v2.name,
        )

    return SolutionPlan(question_text=_format_question_header(raw), steps=steps, diagram=diagram)


def _solve_derivative(raw: str, include_diagram: bool) -> SolutionPlan | None:
    """Differentiate expressions of the form 'd/dx (...)' step by step."""
    m = re.match(r"^\s*d\s*/\s*d([a-zA-Z])\s*(.+)$", raw)
    if not m:
        return None
    vname, body = m.group(1), m.group(2).strip()
    var = sp.Symbol(vname)
    expr = sp.expand(_parse_math_expr(body, prefer_euler_e=(vname != "e")))
    deriv = sp.diff(expr, var)

    terms = expr.as_ordered_terms()
    term_steps: list[str] = []
    for t in terms:
        dt = sp.diff(t, var)
        if dt == 0:
            term_steps.append(r"\cancel{0}")
        else:
            term_steps.append(_fmt_sym(dt))

    steps = [
        StepAction(latex=rf"f({vname}) = {_clean_math_latex(expr)}", pause_s=0.15),
        StepAction(latex=rf"f'({vname}) = {' + '.join(term_steps).replace('+ -', '- ')}", pause_s=0.24),
        StepAction(latex=rf"\boxed{{f'({vname}) = {_clean_math_latex(deriv)}}}", pause_s=0.25),
    ]
    return SolutionPlan(question_text=_format_question_header(raw, verb="Find"), steps=steps, diagram=None)


def _read_script_token(s: str, pos: int) -> tuple[str, int]:
    """Read one LaTeX subscript/superscript token starting after '_' or '^'."""
    n = len(s)
    while pos < n and s[pos].isspace():
        pos += 1
    if pos >= n:
        return "", pos
    if s[pos] == "{":
        depth = 1
        start = pos + 1
        pos += 1
        while pos < n and depth > 0:
            if s[pos] == "{":
                depth += 1
            elif s[pos] == "}":
                depth -= 1
            pos += 1
        end = pos - 1 if depth == 0 else pos
        return s[start:end].strip(), pos
    if s[pos] == "(":
        depth = 1
        start = pos + 1
        pos += 1
        while pos < n and depth > 0:
            if s[pos] == "(":
                depth += 1
            elif s[pos] == ")":
                depth -= 1
            pos += 1
        end = pos - 1 if depth == 0 else pos
        return s[start:end].strip(), pos
    start = pos
    while pos < n and not s[pos].isspace() and s[pos] not in ("^", "_"):
        pos += 1
    return s[start:pos].strip(), pos


def _solve_integral(raw: str, include_diagram: bool) -> SolutionPlan | None:
    """Solve definite and indefinite integrals symbolically with SymPy."""
    m = re.match(r"^\s*(?:\\?int(?:egrate|egral)?|∫)(?=$|[\s_^{(])\s*(.*)$", raw, re.IGNORECASE)
    if not m:
        return None
    rest = m.group(1).strip()
    if not rest:
        return None

    a_str: str | None = None
    b_str: str | None = None

    # Parse optional _a^b or ^b_a bounds directly attached to int/integral
    pos = 0
    while pos < len(rest):
        while pos < len(rest) and rest[pos].isspace():
            pos += 1
        if pos < len(rest) and rest[pos] in ("_", "^"):
            kind = rest[pos]
            tok, pos = _read_script_token(rest, pos + 1)
            if kind == "_":
                a_str = tok
            else:
                b_str = tok
        else:
            break
    body = rest[pos:].strip()

    # Check trailing/embedded d<var> (e.g. "x^2 dx" or "(x^2 + 1)dx")
    var_name: str | None = None
    # Handle "from a to b" either before or after dx
    from_match = re.search(r"\s+from\s+(.+?)\s+to\s+(.+?)\s*$", body, re.IGNORECASE)
    if from_match and a_str is None and b_str is None:
        a_str = from_match.group(1).strip()
        b_str = from_match.group(2).strip()
        body = body[: from_match.start()].strip()
        # Allow "from 0 to 2 dx"
        b_dx = re.match(r"^(.+?)(?:^|[\s\)\d])d([a-zA-Z])\s*$", b_str)
        if b_dx:
            b_str = b_dx.group(1).strip()
            var_name = b_dx.group(2)

    dx_match = re.search(r"(?:^|[\s\)\d])d([a-zA-Z])\s*$", body)
    if dx_match:
        var_name = var_name or dx_match.group(1)
        # Keep closing ')' or digit before 'dx' while removing 'dx'
        cut_idx = dx_match.start(1) - 1
        body = body[:cut_idx].strip()
        if not body:
            body = "1"

    # Also handle "from a to b" if it appeared before dx (e.g. "integrate x^2 from 0 to 2 dx")
    if a_str is None and b_str is None:
        from_match2 = re.search(r"\s+from\s+(.+?)\s+to\s+(.+?)\s*$", body, re.IGNORECASE)
        if from_match2:
            a_str = from_match2.group(1).strip()
            b_str = from_match2.group(2).strip()
            body = body[: from_match2.start()].strip()

    if not body:
        return None

    prefer_e = var_name != "e"
    f_expr = _parse_math_expr(body, prefer_euler_e=prefer_e)
    if var_name is None:
        free_syms = sorted(f_expr.free_symbols, key=lambda sym: sym.name)
        var = sp.Symbol("x") if sp.Symbol("x") in free_syms else (free_syms[0] if free_syms else sp.Symbol("x"))
    else:
        var = sp.Symbol(var_name)
    vname = var.name

    f_tex = _clean_math_latex(f_expr)
    if isinstance(f_expr, sp.Add):
        f_disp = f"({f_tex})"
    else:
        f_disp = f_tex

    raw_anti = sp.integrate(f_expr, var)
    has_symbolic_anti = not raw_anti.has(sp.Integral) and not raw_anti.has(sp.Piecewise)
    if has_symbolic_anti:
        antideriv = sp.expand(raw_anti) if raw_anti.is_polynomial(var) else sp.simplify(raw_anti)
    else:
        antideriv = raw_anti
    anti_tex = _clean_math_latex(antideriv) if has_symbolic_anti else r"\text{F}(x)"

    # Definite integral
    if a_str is not None and b_str is not None:
        a_expr = sp.simplify(_parse_math_expr(a_str, prefer_euler_e=True))
        b_expr = sp.simplify(_parse_math_expr(b_str, prefer_euler_e=True))
        a_tex = _fmt_sym(a_expr)
        b_tex = _fmt_sym(b_expr)

        if has_symbolic_anti:
            fb = sp.simplify(antideriv.subs(var, b_expr))
            fa = sp.simplify(antideriv.subs(var, a_expr))
            val = sp.simplify(fb - fa)
        else:
            val = sp.simplify(sp.integrate(f_expr, (var, a_expr, b_expr)))
            if val.has(sp.Integral):
                val = sp.Float(float(sp.N(val)), 4)
            fb, fa = val, sp.Integer(0)

        if val.is_finite is False or val in (sp.oo, -sp.oo, sp.zoo, sp.nan):
            return SolutionPlan(
                question_text=_format_question_header(raw, verb="Integrate"),
                steps=[
                    StepAction(latex=rf"\int_{{{a_tex}}}^{{{b_tex}}} {f_disp} d{vname}", pause_s=0.20),
                    StepAction(latex=r"\boxed{\text{Divergent}}", pause_s=0.25),
                ],
                diagram=None,
            )

        if fa.is_real and fa.is_number and fa < 0:
            eval_line = rf"= {_fmt_sym(fb)} - ({_fmt_sym(fa)})"
        else:
            eval_line = rf"= {_fmt_sym(fb)} - {_fmt_sym(fa)}"

        steps = [
            StepAction(
                latex=rf"\int_{{{a_tex}}}^{{{b_tex}}} {f_disp} d{vname} = \left[ {anti_tex} \right]_{{{a_tex}}}^{{{b_tex}}}",
                pause_s=0.20,
                note="Antiderivative with evaluation bounds",
            ),
            StepAction(
                latex=eval_line,
                pause_s=0.22,
                note="Evaluate F(b) - F(a)",
            ),
            StepAction(
                latex=rf"\boxed{{Area = {_fmt_sym(val)}}}",
                pause_s=0.25,
                note="Final boxed integral value",
            ),
        ]

        diagram: DiagramSpec | None = None
        if include_diagram and a_expr.is_number and b_expr.is_number and not f_expr.free_symbols - {var}:
            fa_num = float(sp.N(a_expr))
            fb_num = float(sp.N(b_expr))
            lo, hi = min(fa_num, fb_num), max(fa_num, fb_num)
            span_x = max(hi - lo, 1.0)
            xmin = lo - 0.38 * span_x if lo > 1.8 * span_x else min(-0.30 * span_x, lo - 0.35 * span_x)
            xmax = hi + 0.35 * span_x if hi >= 0.0 else max(0.30 * span_x, hi + 0.35 * span_x)

            f_num = sp.lambdify(var, f_expr, modules=["numpy"])
            xs_fill = np.linspace(lo, hi, 55)
            xs_curve = np.linspace(xmin + 0.04 * (xmax - xmin), xmax - 0.04 * (xmax - xmin), 90)
            with np.errstate(all="ignore"):
                ys_fill = np.broadcast_to(np.asarray(f_num(xs_fill), dtype=float), xs_fill.shape).copy()
                ys_curve = np.broadcast_to(np.asarray(f_num(xs_curve), dtype=float), xs_curve.shape).copy()

            valid_fill = np.isfinite(ys_fill)
            if np.sum(valid_fill) >= 2:
                ys_f_ok = ys_fill[valid_fill]
                xs_f_ok = xs_fill[valid_fill]
                y_vals_ref = np.concatenate([[0.0], ys_f_ok])
                y_span = max(float(np.max(y_vals_ref) - np.min(y_vals_ref)), 1.5)
                y_lo = min(-0.22 * y_span, float(np.min(y_vals_ref)) - 0.18 * y_span)
                y_hi = max(0.25 * y_span, float(np.max(y_vals_ref)) + 0.30 * y_span)

                mask_c = np.isfinite(ys_curve) & (ys_curve >= y_lo + 0.02 * (y_hi - y_lo)) & (ys_curve <= y_hi - 0.02 * (y_hi - y_lo))
                curves = [np.column_stack([xs_curve[mask_c], ys_curve[mask_c]])] if np.sum(mask_c) >= 2 else []

                poly_pts = np.vstack(
                    [
                        np.array([[xs_f_ok[0], 0.0]]),
                        np.column_stack([xs_f_ok, ys_f_ok]),
                        np.array([[xs_f_ok[-1], 0.0]]),
                    ]
                )
                segments: list[tuple[tuple[float, float], tuple[float, float]]] = []
                for bx, by in ((xs_f_ok[0], float(ys_f_ok[0])), (xs_f_ok[-1], float(ys_f_ok[-1]))):
                    if abs(by) > 1e-6 and y_lo <= by <= y_hi:
                        segments.append(((float(bx), 0.0), (float(bx), by)))

                dots = [(fa_num, 0.0, a_tex)]
                if abs(fb_num - fa_num) > 1e-9:
                    dots.append((fb_num, 0.0, b_tex))

                diagram = _make_diagram_spec(
                    x_range=(xmin, xmax),
                    y_range=(y_lo, y_hi),
                    curves=curves,
                    dots=dots,
                    segments=segments,
                    shaded_regions=[(poly_pts, 45.0)],
                    x_label=vname,
                    y_label="y",
                )

        return SolutionPlan(
            question_text=_format_question_header(raw, verb="Integrate"),
            steps=steps,
            diagram=diagram,
        )

    # Indefinite integral
    if not has_symbolic_anti:
        return SolutionPlan(
            question_text=_format_question_header(raw, verb="Integrate"),
            steps=[StepAction(latex=rf"\boxed{{\int {f_disp} d{vname}}}", pause_s=0.25)],
            diagram=None,
        )

    steps = [
        StepAction(
            latex=rf"\int {f_disp} d{vname} = {anti_tex} + C",
            pause_s=0.22,
            note="Indefinite antiderivative",
        ),
        StepAction(
            latex=rf"\boxed{{\int {f_disp} d{vname} = {anti_tex} + C}}",
            pause_s=0.25,
            note="Final boxed antiderivative",
        ),
    ]
    return SolutionPlan(question_text=_format_question_header(raw, verb="Integrate"), steps=steps, diagram=None)


def _solve_right_triangle(raw: str, include_diagram: bool) -> SolutionPlan | None:
    """Solve right-triangle sides and area using the Pythagorean theorem."""
    low = _turkish_lower(raw)
    m = re.match(
        r"^\s*(?:right\s+triangle|triangle|dik\s+[uü][cç]gen|[uü][cç]gen|pythagoras|pisagor|hypotenuse|hipoten[uü]s)\b\s*(.*)$",
        low,
    )
    if not m:
        return None

    # Slice the original string at the matched length to preserve expressions accurately
    rem = raw[m.start(1) :].strip()
    if not rem:
        return None

    sides: dict[str, sp.Expr] = {}
    kv_matches = re.findall(r"\b([abc])\s*=\s*([^\s,;]+)", rem, re.IGNORECASE)
    if kv_matches:
        for k, v_str in kv_matches:
            sides[k.lower()] = sp.simplify(_parse_math_expr(v_str))
    else:
        tokens = [t.strip() for t in re.split(r"[\s,;]+", rem) if t.strip() and t.lower() not in ("and", "ve")]
        if len(tokens) == 2:
            sides["a"] = sp.simplify(_parse_math_expr(tokens[0]))
            sides["b"] = sp.simplify(_parse_math_expr(tokens[1]))

    if len(sides) < 2:
        return None

    a_val = sides.get("a")
    b_val = sides.get("b")
    c_val = sides.get("c")

    # Validate positivity
    for s_val in (a_val, b_val, c_val):
        if s_val is not None and (not s_val.is_real or s_val <= 0):
            return SolutionPlan(
                question_text=_format_question_header(raw, verb="Solve"),
                steps=[StepAction(latex=r"\boxed{\text{Invalid triangle side}}", pause_s=0.25)],
                diagram=None,
            )

    steps: list[StepAction] = [StepAction(latex=r"a^{2} + b^{2} = c^{2}", pause_s=0.18, note="Pythagorean theorem")]
    if a_val is not None and b_val is not None and c_val is None:
        c_val = sp.simplify(sp.sqrt(a_val**2 + b_val**2))
        missing_name, missing_val = "c", c_val
        steps.append(
            StepAction(
                latex=rf"c = \sqrt{{{_paren_if_compound(a_val)}^{{2}} + {_paren_if_compound(b_val)}^{{2}}}} = {_fmt_sym(c_val)}",
                pause_s=0.22,
                note="Solve for hypotenuse",
            )
        )
    elif a_val is not None and c_val is not None and b_val is None:
        if c_val <= a_val:
            return SolutionPlan(
                question_text=_format_question_header(raw, verb="Solve"),
                steps=[StepAction(latex=r"\boxed{\text{Invalid: } c \le a}", pause_s=0.25)],
                diagram=None,
            )
        b_val = sp.simplify(sp.sqrt(c_val**2 - a_val**2))
        missing_name, missing_val = "b", b_val
        steps.append(
            StepAction(
                latex=rf"b = \sqrt{{{_paren_if_compound(c_val)}^{{2}} - {_paren_if_compound(a_val)}^{{2}}}} = {_fmt_sym(b_val)}",
                pause_s=0.22,
                note="Solve for leg b",
            )
        )
    elif b_val is not None and c_val is not None and a_val is None:
        if c_val <= b_val:
            return SolutionPlan(
                question_text=_format_question_header(raw, verb="Solve"),
                steps=[StepAction(latex=r"\boxed{\text{Invalid: } c \le b}", pause_s=0.25)],
                diagram=None,
            )
        a_val = sp.simplify(sp.sqrt(c_val**2 - b_val**2))
        missing_name, missing_val = "a", a_val
        steps.append(
            StepAction(
                latex=rf"a = \sqrt{{{_paren_if_compound(c_val)}^{{2}} - {_paren_if_compound(b_val)}^{{2}}}} = {_fmt_sym(a_val)}",
                pause_s=0.22,
                note="Solve for leg a",
            )
        )
    else:
        assert a_val is not None and b_val is not None and c_val is not None
        missing_name, missing_val = "c", c_val

    area = sp.simplify(sp.Rational(1, 2) * a_val * b_val)
    steps.append(
        StepAction(
            latex=rf"A = \frac{{1}}{{2}} \cdot {_fmt_sym(a_val)} \cdot {_fmt_sym(b_val)} = {_fmt_sym(area)}",
            pause_s=0.20,
            note="Triangle area",
        )
    )
    steps.append(
        StepAction(
            latex=rf"\boxed{{{missing_name} = {_fmt_sym(missing_val)}, \; A = {_fmt_sym(area)}}}",
            pause_s=0.25,
            note="Final boxed triangle answer",
        )
    )

    diagram: DiagramSpec | None = None
    if include_diagram and all(v.is_number for v in (a_val, b_val, c_val)):
        fa = float(sp.N(a_val))
        fb = float(sp.N(b_val))
        fc = float(np.hypot(fa, fb))
        side_max = max(fa, fb, 1e-6)
        x_range = (-0.44 * side_max, fa + 0.36 * side_max)
        y_range = (-0.28 * side_max, fb + 0.30 * side_max)
        segments = [
            ((0.0, 0.0), (fa, 0.0)),
            ((fa, 0.0), (0.0, fb)),
            ((0.0, 0.0), (0.0, fb)),
        ]
        right_angles = [((fa * 0.2, 0.0), (0.0, 0.0), (0.0, fb * 0.2))]
        # Offset c= label cleanly outward along the hypotenuse normal under center_xy=True
        nx, ny = fb / max(fc, 1e-6), fa / max(fc, 1e-6)
        annotations = [
            (0.50 * fa, -0.14 * side_max, f"a={_fmt_sym(a_val)}"),
            (-0.22 * side_max, 0.50 * fb, f"b={_fmt_sym(b_val)}"),
            (0.50 * fa + 0.26 * side_max * nx, 0.50 * fb + 0.26 * side_max * ny, f"c={_fmt_sym(c_val)}"),
        ]
        diagram = _make_diagram_spec(
            x_range=x_range,
            y_range=y_range,
            segments=segments,
            right_angles=right_angles,
            annotations=annotations,
            show_axes=False,
            x_label="",
            y_label="",
        )

    return SolutionPlan(
        question_text=_format_question_header(raw, verb="Solve"),
        steps=steps,
        diagram=diagram,
    )


def _solve_function_plot(raw: str, include_diagram: bool) -> SolutionPlan | None:
    """Analyze intercepts/zeros of a 1D function and build a smooth plot DiagramSpec."""
    low = _turkish_lower(raw)
    m = re.match(r"^\s*(?:plot|graph|sketch|grafik(?:\s+[cç]iz)?|[cç]iz(?:im)?)\s*:?\s+(.+)$", low)
    if not m:
        return None

    plot_subject = raw[m.start(1) :].strip()
    expr_str = plot_subject
    # Allow optional "y = ..." or "f(x) = ..."
    lhs_match = re.match(r"^(?:y|[a-zA-Z]\s*\(\s*[a-zA-Z]\s*\))\s*=\s*(.+)$", expr_str)
    if lhs_match:
        expr_str = lhs_match.group(1).strip()
    if not expr_str:
        return None

    expr = _parse_math_expr(expr_str, prefer_euler_e=True)
    free_syms = sorted(expr.free_symbols, key=lambda sym: sym.name)
    var = sp.Symbol("x") if sp.Symbol("x") in free_syms else (free_syms[0] if free_syms else sp.Symbol("x"))
    vname = var.name

    has_trig = any(expr.has(fn) for fn in (sp.sin, sp.cos, sp.tan, sp.cot, sp.sec, sp.csc))
    if has_trig:
        xmin, xmax = -3.6, 3.6
    else:
        try:
            raw_roots = [r for r in sp.solve(expr, var) if r.is_real and r.is_number]
        except Exception:
            raw_roots = []
        r_nums = sorted(float(sp.N(r)) for r in raw_roots)
        if r_nums:
            span = max(r_nums[-1] - r_nums[0], 2.5)
            xmin = min(-0.6, r_nums[0] - 0.45 * span)
            xmax = max(0.6, r_nums[-1] + 0.45 * span)
        else:
            xmin, xmax = -3.0, 3.0

    # Find zeros cleanly within the plot window
    zeros: list[sp.Expr] = []
    try:
        ss = sp.solveset(expr, var, sp.Interval(xmin, xmax))
        if isinstance(ss, sp.FiniteSet):
            zeros = sorted([z for z in ss if z.is_real], key=lambda z: float(sp.N(z)))
    except Exception:
        pass
    if not zeros:
        try:
            sols = sp.solve(expr, var)
            zeros = sorted(
                [z for z in sols if z.is_real and z.is_number and xmin <= float(sp.N(z)) <= xmax],
                key=lambda z: float(sp.N(z)),
            )
        except Exception:
            zeros = []

    # Compute y-intercept safely
    y0: sp.Expr | None = None
    try:
        cand_y0 = sp.simplify(expr.subs(var, 0))
        if cand_y0.is_finite is not False and cand_y0 not in (sp.oo, -sp.oo, sp.zoo, sp.nan):
            y0 = cand_y0
    except Exception:
        y0 = None

    steps: list[StepAction] = [
        StepAction(latex=rf"f({vname}) = {_clean_math_latex(expr)}", pause_s=0.18, note="Function definition")
    ]
    if y0 is not None:
        steps.append(StepAction(latex=rf"f(0) = {_fmt_sym(y0)}", pause_s=0.20, note="y-intercept"))
    else:
        steps.append(StepAction(latex=rf"{vname} \neq 0", pause_s=0.20, note="Undefined at origin"))

    if len(zeros) == 1:
        steps.append(StepAction(latex=rf"\boxed{{{vname} = {_fmt_sym(zeros[0])}}}", pause_s=0.25, note="x-intercept"))
    elif len(zeros) >= 2:
        roots_str = r", \; ".join(rf"{vname}_{i + 1} = {_fmt_sym(z)}" for i, z in enumerate(zeros[:3]))
        steps.append(StepAction(latex=rf"\boxed{{{roots_str}}}", pause_s=0.25, note="x-intercepts"))
    else:
        steps.append(StepAction(latex=r"\boxed{\text{No real roots}}", pause_s=0.25))

    diagram: DiagramSpec | None = None
    if include_diagram and not expr.free_symbols - {var}:
        f_num = sp.lambdify(var, expr, modules=["numpy"])
        xs = np.linspace(xmin + 0.03 * (xmax - xmin), xmax - 0.03 * (xmax - xmin), 110)
        with np.errstate(all="ignore"):
            ys = np.broadcast_to(np.asarray(f_num(xs), dtype=float), xs.shape).copy()

        finite_mask = np.isfinite(ys)
        if np.any(finite_mask):
            ys_fin = ys[finite_mask]
            # Use robust bounds when asymptotes exist (e.g. tan(x), 1/x)
            q_lo = float(np.percentile(ys_fin, 5))
            q_hi = float(np.percentile(ys_fin, 95))
            core_span = max(q_hi - q_lo, 2.0)
            y_lo = max(q_lo - 0.35 * core_span, -10.0)
            y_hi = min(q_hi + 0.35 * core_span, 10.0)
            if y_lo > -0.5 and y_hi > 0.5:
                y_lo = min(y_lo, -0.5)
            if y_hi < 0.5 and y_lo < -0.5:
                y_hi = max(y_hi, 0.5)

            in_bounds = finite_mask & (ys >= y_lo + 0.02 * (y_hi - y_lo)) & (ys <= y_hi - 0.02 * (y_hi - y_lo))
            curves: list[np.ndarray] = []
            cur_branch: list[tuple[float, float]] = []
            jump_limit = 0.65 * (y_hi - y_lo)
            for idx in range(len(xs)):
                if in_bounds[idx]:
                    if cur_branch and abs(float(ys[idx]) - cur_branch[-1][1]) > jump_limit:
                        if len(cur_branch) >= 2:
                            curves.append(np.asarray(cur_branch, dtype=float))
                        cur_branch = []
                    cur_branch.append((float(xs[idx]), float(ys[idx])))
                else:
                    if len(cur_branch) >= 2:
                        curves.append(np.asarray(cur_branch, dtype=float))
                    cur_branch = []
            if len(cur_branch) >= 2:
                curves.append(np.asarray(cur_branch, dtype=float))

            dots: list[tuple[float, float, str]] = []
            for z in zeros[:4]:
                zx = float(sp.N(z))
                dots.append((zx, 0.0, _fmt_sym(z)))
            if y0 is not None and y0.is_real and y0.is_number:
                fy0 = float(sp.N(y0))
                if abs(fy0) > 1e-6 and y_lo <= fy0 <= y_hi:
                    dots.append((0.0, fy0, _fmt_sym(y0)))

            diagram = _make_diagram_spec(
                x_range=(xmin, xmax),
                y_range=(y_lo, y_hi),
                curves=curves,
                dots=dots,
                x_label=vname,
                y_label="y",
            )

    return SolutionPlan(
        question_text=_format_question_header(plot_subject, verb="Plot"),
        steps=steps,
        diagram=diagram,
    )


def solve_with_llm(
    question: str,
    api_url: str,
    model: str,
    api_key: str | None = None,
    timeout_s: float = 60.0,
) -> SolutionPlan:
    """Query an OpenAI-compatible LLM chat endpoint for structured 2D SolutionPlan JSON."""
    system_prompt = (
        "You are a math tutor producing concise handwritten notebook steps. "
        "Reply ONLY with valid JSON matching: "
        '{"question_text": str, "steps": [{"latex": str, "pause_s": float, "note": str}], '
        '"diagram": null | {"x_range": [min,max], "y_range": [min,max], "curves": [[[x,y],...]], "dots": [[x,y,label]], "x_label": "x", "y_label": "y"}}. '
        "Use standard LaTeX (\\frac, \\sqrt, \\cancel, \\boxed, \\pm, \\implies, subscripts/superscripts)."
    )
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ],
        "temperature": 0.2,
    }
    resp = requests.post(api_url, headers=headers, json=payload, timeout=timeout_s)
    resp.raise_for_status()
    content = resp.json()["choices"][0]["message"]["content"].strip()
    if content.startswith("```"):
        content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.DOTALL)
    data = json.loads(content)

    steps = [
        StepAction(latex=s["latex"], pause_s=float(s.get("pause_s", 0.24)), note=str(s.get("note", "")))
        for s in data["steps"]
    ]
    diag = None
    if data.get("diagram"):
        d = data["diagram"]
        diag = _make_diagram_spec(
            x_range=(float(d["x_range"][0]), float(d["x_range"][1])),
            y_range=(float(d["y_range"][0]), float(d["y_range"][1])),
            curves=[np.asarray(c, dtype=float) for c in d.get("curves", [])],
            dots=[(float(pt[0]), float(pt[1]), str(pt[2])) for pt in d.get("dots", [])],
            segments=[((float(s[0][0]), float(s[0][1])), (float(s[1][0]), float(s[1][1]))) for s in d.get("segments", [])],
            shaded_regions=[(np.asarray(r[0], dtype=float), float(r[1])) for r in d.get("shaded_regions", [])],
            circles=[(float(c[0]), float(c[1]), float(c[2])) for c in d.get("circles", [])],
            right_angles=[
                ((float(ra[0][0]), float(ra[0][1])), (float(ra[1][0]), float(ra[1][1])), (float(ra[2][0]), float(ra[2][1])))
                for ra in d.get("right_angles", [])
            ],
            annotations=[(float(a[0]), float(a[1]), str(a[2])) for a in d.get("annotations", [])],
            show_axes=bool(d.get("show_axes", True)),
            x_label=str(d.get("x_label", "x")),
            y_label=str(d.get("y_label", "y")),
        )
    return SolutionPlan(question_text=str(data.get("question_text", question)), steps=steps, diagram=diag)


def solve_math_problem(problem_str: str, include_diagram: bool = True) -> SolutionPlan:
    """Solve algebra, 2x2 systems, derivatives, integrals, right triangles, or function plots."""
    raw = _normalize_input(problem_str)

    if ";" in raw:
        sys_plan = _solve_linear_system(raw, include_diagram=include_diagram)
        if sys_plan is not None:
            return sys_plan

    integral_plan = _solve_integral(raw, include_diagram=include_diagram)
    if integral_plan is not None:
        return integral_plan

    tri_plan = _solve_right_triangle(raw, include_diagram=include_diagram)
    if tri_plan is not None:
        return tri_plan

    plot_plan = _solve_function_plot(raw, include_diagram=include_diagram)
    if plot_plan is not None:
        return plot_plan

    if re.match(r"^\s*d\s*/\s*d[a-zA-Z]\b", raw, re.IGNORECASE):
        deriv_plan = _solve_derivative(raw, include_diagram=include_diagram)
        if deriv_plan is not None:
            return deriv_plan

    question_text = _format_question_header(raw)

    if "=" in raw:
        lhs_str, rhs_str = raw.split("=", 1)
    else:
        lhs_str, rhs_str = raw, "0"

    lhs = parse_expr(lhs_str, transformations=_TRANSFORMS)
    rhs = parse_expr(rhs_str, transformations=_TRANSFORMS)
    expr = sp.expand(lhs - rhs)

    free_syms = sorted(expr.free_symbols, key=lambda s: s.name)
    var = sp.Symbol("x") if sp.Symbol("x") in free_syms else (free_syms[0] if free_syms else sp.Symbol("x"))
    vname = var.name

    try:
        poly = sp.Poly(expr, var)
        deg = poly.degree()
    except Exception:
        poly = None
        deg = -1

    # 0. Cubic equation: a x^3 + b x^2 + c x + d = 0
    if poly is not None and deg == 3:
        a, b, c, d = [sp.simplify(coef) for coef in poly.all_coeffs()]
        if a.is_real and a < 0:
            a, b, c, d = -a, -b, -c, -d
            expr = -expr

        roots = sp.solve(expr, var)
        real_roots = sorted([r for r in roots if r.is_real], key=lambda r: float(r.evalf()))

        steps: list[StepAction] = []
        if d == 0:
            inner_quad = sp.expand(expr / var)
            steps.append(
                StepAction(
                    latex=rf"{vname}({_clean_poly_latex(inner_quad)}) = 0",
                    pause_s=0.18,
                    note="Factor out common variable",
                )
            )
        elif b != 0 and c != 0 and sp.simplify(a * d - b * c) == 0:
            g_lin = sp.simplify(var + b / a)
            q1 = sp.simplify(a * var**2)
            q2 = sp.simplify(c)
            if q2 == 1:
                q2_str = "+ "
            elif q2 == -1:
                q2_str = "- "
            elif q2.is_real and q2 > 0:
                q2_str = f"+ {_fmt_sym(q2)}"
            else:
                q2_str = f"- {_fmt_sym(-q2)}"
            lin_s = _clean_poly_latex(g_lin)
            steps.append(
                StepAction(
                    latex=rf"{_clean_poly_latex(q1)}({lin_s}) {q2_str}({lin_s}) = 0",
                    pause_s=0.18,
                    note="Factor by grouping",
                )
            )

        factored = sp.factor(expr)
        if factored != expr:
            fac_latex = rf"{_clean_poly_latex(factored)} = 0"
            if not steps or steps[-1].latex != fac_latex:
                steps.append(StepAction(latex=fac_latex, pause_s=0.24, note="Complete factorization"))

        if len(real_roots) >= 2:
            roots_str = r", \; ".join(rf"{vname}_{i + 1} = {_fmt_sym(r)}" for i, r in enumerate(real_roots))
            steps.append(StepAction(latex=rf"\boxed{{{roots_str}}}", pause_s=0.25, note="Final boxed roots"))
        elif len(real_roots) == 1:
            steps.append(StepAction(latex=rf"\boxed{{{vname} = {_fmt_sym(real_roots[0])}}}", pause_s=0.25, note="Real root"))
        else:
            steps.append(StepAction(latex=r"\boxed{\text{No real root}}", pause_s=0.25))

        diagram = None
        if include_diagram and all(val.is_number for val in (a, b, c, d)):
            fa, fb, fc, fd = float(a.evalf()), float(b.evalf()), float(c.evalf()), float(d.evalf())
            r_vals = [float(r.evalf()) for r in real_roots]
            xmin = min(-0.8, min(r_vals) - 1.2) if r_vals else -3.0
            xmax = max(0.8, max(r_vals) + 1.2) if r_vals else 3.0

            y_ext = [0.0, fd]
            crit_disc = (2.0 * fb) ** 2 - 12.0 * fa * fc
            if crit_disc >= 0.0 and abs(fa) > 1e-12:
                sqrt_cd = float(np.sqrt(crit_disc))
                for xc in ((-2.0 * fb - sqrt_cd) / (6.0 * fa), (-2.0 * fb + sqrt_cd) / (6.0 * fa)):
                    if xmin <= xc <= xmax:
                        y_ext.append(fa * xc**3 + fb * xc**2 + fc * xc + fd)
            span = max(max(y_ext) - min(y_ext), 4.0)
            pad = 0.25 * span
            y_lo = min(y_ext) - pad
            y_hi = max(y_ext) + pad

            xs = np.linspace(xmin + 0.05 * (xmax - xmin), xmax - 0.05 * (xmax - xmin), 90)
            ys = fa * xs**3 + fb * xs**2 + fc * xs + fd
            mask = (ys >= y_lo + 0.02 * (y_hi - y_lo)) & (ys <= y_hi - 0.02 * (y_hi - y_lo))
            curve_pts = np.column_stack([xs[mask], ys[mask]]) if np.sum(mask) >= 2 else np.column_stack([xs, ys])
            dots = [(float(r.evalf()), 0.0, _fmt_sym(r)) for r in real_roots]
            diagram = DiagramSpec(
                x_range=(xmin, xmax),
                y_range=(y_lo, y_hi),
                curves=[curve_pts],
                dots=dots,
                x_label=vname,
                y_label="y",
            )

        return SolutionPlan(question_text=question_text, steps=steps, diagram=diagram)

    # 1. Quadratic equation: a x^2 + b x + c = 0
    if poly is not None and deg == 2:
        a, b, c = [sp.simplify(coef) for coef in poly.all_coeffs()]
        if a.is_real and a < 0:
            a, b, c = -a, -b, -c

        disc = sp.simplify(b**2 - 4 * a * c)
        neg_b = sp.simplify(-b)
        b_sq = sp.simplify(b**2)
        four_ac = sp.simplify(4 * a * c)
        two_a = sp.simplify(2 * a)

        if four_ac >= 0:
            rad_inner = f"{_fmt_sym(b_sq)} - {_fmt_sym(four_ac)}"
        else:
            rad_inner = f"{_fmt_sym(b_sq)} + {_fmt_sym(-four_ac)}"
        step1 = StepAction(
            latex=rf"{vname} = \frac{{{_fmt_sym(neg_b)} \pm \sqrt{{{rad_inner}}}}}{{{_fmt_sym(two_a)}}}",
            pause_s=0.15,
            note="Quadratic formula",
        )

        steps = [step1]
        roots = sp.solve(expr, var)
        real_roots = sorted([r for r in roots if r.is_real], key=lambda r: float(r.evalf()))

        if disc.is_real and disc >= 0:
            sqrt_disc = sp.simplify(sp.sqrt(disc))
            steps.append(
                StepAction(
                    latex=rf"{vname} = \frac{{{_fmt_sym(neg_b)} \pm {_fmt_sym(sqrt_disc)}}}{{{_fmt_sym(two_a)}}}",
                    pause_s=0.25,
                    note="Simplify discriminant",
                )
            )
            if len(real_roots) == 2:
                r1, r2 = real_roots
                steps.append(
                    StepAction(
                        latex=rf"\boxed{{{vname}_1 = {_fmt_sym(r1)}, \; {vname}_2 = {_fmt_sym(r2)}}}",
                        pause_s=0.25,
                        note="Final boxed roots",
                    )
                )
            elif len(real_roots) == 1:
                r1 = real_roots[0]
                steps.append(
                    StepAction(
                        latex=rf"\boxed{{{vname} = {_fmt_sym(r1)}}}",
                        pause_s=0.25,
                        note="Double root",
                    )
                )
        else:
            steps.append(StepAction(latex=rf"\Delta = {_fmt_sym(disc)} < 0", pause_s=0.24))
            steps.append(StepAction(latex=r"\boxed{\text{No real root}}", pause_s=0.25))

        diagram: DiagramSpec | None = None
        if include_diagram and a.is_number and b.is_number and c.is_number:
            fa, fb, fc = float(a.evalf()), float(b.evalf()), float(c.evalf())
            xv = -fb / (2.0 * fa)
            yv = fa * xv * xv + fb * xv + fc
            if len(real_roots) >= 1:
                r_vals = [float(r.evalf()) for r in real_roots]
                xmin = min(0.0, min(r_vals) - 1.2, xv - 1.5)
                xmax = max(0.0, max(r_vals) + 1.2, xv + 1.5)
            else:
                xmin, xmax = min(0.0, xv - 2.0), max(0.0, xv + 2.0)

            xs = np.linspace(xmin + 0.1, xmax - 0.1, 60)
            ys = fa * xs * xs + fb * xs + fc
            y_lo = min(-1.2, yv - 0.8)
            y_hi = max(3.5, yv + 4.0)
            mask = (ys >= y_lo + 0.1) & (ys <= y_hi - 0.1)
            curve_pts = np.column_stack([xs[mask], ys[mask]]) if np.any(mask) else np.column_stack([xs, ys])

            dots = [(float(r.evalf()), 0.0, _fmt_sym(r)) for r in real_roots]
            diagram = DiagramSpec(
                x_range=(xmin, xmax),
                y_range=(y_lo, y_hi),
                curves=[curve_pts],
                dots=dots,
                x_label=vname,
                y_label="y",
            )

        return SolutionPlan(question_text=question_text, steps=steps, diagram=diagram)

    # 2. Linear equation: a x + b = c
    if poly is not None and deg == 1:
        a_coef, const_net = [sp.simplify(coef) for coef in poly.all_coeffs()]
        lhs_poly = sp.Poly(sp.expand(lhs), var)
        rhs_const = sp.simplify(rhs)
        lhs_a = sp.simplify(lhs_poly.coeff_monomial(var))
        lhs_b = sp.simplify(lhs_poly.coeff_monomial(1))

        steps = []
        if lhs_b != 0 and rhs_const.is_number:
            rhs_moved = sp.simplify(rhs_const - lhs_b)
            sign_b = "+" if lhs_b > 0 else "-"
            abs_b = sp.simplify(abs(lhs_b))
            a_prefix = "" if lhs_a == 1 else ("-" if lhs_a == -1 else _fmt_sym(lhs_a))
            steps.append(
                StepAction(
                    latex=rf"{a_prefix}{vname} \cancel{{{sign_b} {_fmt_sym(abs_b)}}} = {_fmt_sym(rhs_const)} {'-' if lhs_b > 0 else '+'} {_fmt_sym(abs_b)}",
                    pause_s=0.15,
                    note="Isolate variable term",
                )
            )
            steps.append(StepAction(latex=rf"{a_prefix}{vname} = {_fmt_sym(rhs_moved)}", pause_s=0.24))
            if lhs_a != 1:
                steps.append(
                    StepAction(
                        latex=rf"\frac{{\cancel{{{_fmt_sym(lhs_a)}}}{vname}}}{{\cancel{{{_fmt_sym(lhs_a)}}}}} = \frac{{{_fmt_sym(rhs_moved)}}}{{{_fmt_sym(lhs_a)}}}",
                        pause_s=0.24,
                    )
                )
        else:
            steps.append(StepAction(latex=rf"{_fmt_sym(a_coef)}{vname} = {_fmt_sym(-const_net)}", pause_s=0.15))

        sol = sp.simplify(-const_net / a_coef)
        steps.append(StepAction(latex=rf"\boxed{{{vname} = {_fmt_sym(sol)}}}", pause_s=0.25, note="Final boxed solution"))

        diagram = None
        if include_diagram and a_coef.is_number and const_net.is_number:
            fa, fb = float(a_coef.evalf()), float(const_net.evalf())
            r_val = float(sol.evalf())
            xmin, xmax = min(-0.5, r_val - 2.0), max(1.0, r_val + 2.0)
            xs = np.linspace(xmin + 0.1, xmax - 0.1, 30)
            ys = fa * xs + fb
            y_lo, y_hi = min(-2.0, float(np.min(ys)) - 0.5), max(2.5, float(np.max(ys)) + 0.5)
            diagram = DiagramSpec(
                x_range=(xmin, xmax),
                y_range=(y_lo, y_hi),
                curves=[np.column_stack([xs, ys])],
                dots=[(r_val, 0.0, _fmt_sym(sol))],
                x_label=vname,
                y_label="y",
            )

        return SolutionPlan(question_text=question_text, steps=steps, diagram=diagram)

    # 3. General symbolic fallback
    sols = sp.solve(expr, var)
    sol_strs = ", ".join(rf"{vname} = {_fmt_sym(s)}" for s in sols[:3]) if sols else r"\text{Solved}"
    steps = [
        StepAction(latex=rf"{raw}"),
        StepAction(latex=rf"\boxed{{{sol_strs}}}", pause_s=0.25),
    ]
    return SolutionPlan(question_text=question_text, steps=steps, diagram=None)
