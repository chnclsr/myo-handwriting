"""Symbolic & LLM-ready math problem solver producing structured 2D SolutionPlans.

Supports quadratic equations, linear equations, 2x2 linear systems, symbolic derivatives,
general SymPy equations, and pluggable OpenAI-compatible LLM reasoning endpoints.
"""

from dataclasses import dataclass, field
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


_TRANSFORMS = standard_transformations + (implicit_multiplication_application, convert_xor)


def _fmt_sym(val: sp.Expr) -> str:
    """Format a SymPy scalar/rational/radical cleanly for our LaTeX math AST."""
    val = sp.simplify(val)
    if val.is_Integer:
        return str(int(val))
    if val.is_Rational:
        return rf"\frac{{{val.p}}}{{{val.q}}}"
    txt = sp.latex(val)
    txt = txt.replace(r"\cdot", r" \cdot ")
    return txt


def _clean_poly_latex(expr: sp.Expr) -> str:
    """Convert a SymPy polynomial or factored expression into clean compact LaTeX."""
    txt = sp.latex(expr)
    txt = txt.replace(r"\left(", "(").replace(r"\right)", ")")
    txt = txt.replace(r"\cdot", "")
    txt = txt.replace(") (", ")(")
    return txt


def _format_question_header(problem_str: str) -> str:
    """Render a clean human-readable ASCII/Unicode header string for printed exam paper."""
    s = problem_str.strip()
    s = re.sub(r"\^2\b", "²", s)
    s = re.sub(r"\^3\b", "³", s)
    return f"Problem:  Solve   {s}"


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
    expr = sp.expand(parse_expr(body, transformations=_TRANSFORMS))
    deriv = sp.diff(expr, var)

    terms = expr.as_ordered_terms()
    term_steps: list[str] = []
    for t in terms:
        dt = sp.diff(t, var)
        if dt == 0:
            term_steps.append(r"\cancel{0}")
        else:
            term_steps.append(_fmt_sym(dt))

    q_disp = re.sub(r"\^2\b", "²", re.sub(r"\^3\b", "³", raw.strip()))
    steps = [
        StepAction(latex=rf"f({vname}) = {sp.latex(expr)}", pause_s=0.15),
        StepAction(latex=rf"f'({vname}) = {' + '.join(term_steps).replace('+ -', '- ')}", pause_s=0.24),
        StepAction(latex=rf"\boxed{{f'({vname}) = {sp.latex(deriv)}}}", pause_s=0.25),
    ]
    return SolutionPlan(question_text=f"Problem:  Find   {q_disp}", steps=steps, diagram=None)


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
        diag = DiagramSpec(
            x_range=(float(d["x_range"][0]), float(d["x_range"][1])),
            y_range=(float(d["y_range"][0]), float(d["y_range"][1])),
            curves=[np.asarray(c, dtype=float) for c in d.get("curves", [])],
            dots=[(float(pt[0]), float(pt[1]), str(pt[2])) for pt in d.get("dots", [])],
            x_label=str(d.get("x_label", "x")),
            y_label=str(d.get("y_label", "y")),
        )
    return SolutionPlan(question_text=str(data.get("question_text", question)), steps=steps, diagram=diag)


def solve_math_problem(problem_str: str, include_diagram: bool = True) -> SolutionPlan:
    """Solve an algebraic equation, 2x2 system, or derivative symbolically with SymPy."""
    raw = problem_str.strip()

    if ";" in raw:
        sys_plan = _solve_linear_system(raw, include_diagram=include_diagram)
        if sys_plan is not None:
            return sys_plan

    if raw.lower().startswith("d/d"):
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
