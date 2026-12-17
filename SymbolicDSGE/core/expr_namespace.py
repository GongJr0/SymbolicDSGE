# SPDX-FileCopyrightText: 2026 Ege Güney Kıymaç
#
# SPDX-License-Identifier: MIT

"""Symbol table and string parsers shared by the YAML parser and config edits."""

from __future__ import annotations

import re
from typing import Any, Callable, Iterable, TypeAlias

import sympy as sp
from sympy import Eq, Expr, Function, Symbol
from sympy.core.basic import Basic
from sympy.core.relational import Relational
from sympy.logic.boolalg import And, Not, Or
from sympy.parsing.sympy_parser import (
    convert_xor,
    factorial_notation,
    standard_transformations,
)

#: The time index every model variable is a function of.
TIME = Symbol("t", integer=True)

#: Sympy types accepted as a regime entry/exit condition.
_REGIME_SHIFT_CONDITIONAL: TypeAlias = Relational | And | Or | Not

_GLOBAL_TRANSFORMATIONS = tuple(
    t for t in standard_transformations if t is not factorial_notation
) + (convert_xor,)

# fmt: off
_GLOBALS = {
    # User symbols
    "Symbol":   sp.Symbol,

    # Numbers
    "Integer":  sp.Integer,
    "Float":    sp.Float,
    "Rational": sp.Rational,

    # Variables: fn(time)
    "Function": sp.Function,

    # Printer supported operators
    "exp":      sp.exp,
    "log":      sp.log,
    "sqrt":     sp.sqrt,

    # Relationals for conditions
    "Lt":       sp.Lt, "Le": sp.Le,
    "Gt":       sp.Gt, "Ge": sp.Ge,

    # Logicals for conditions
    "And":      sp.And,
    "Or":       sp.Or,
    "Not":      sp.Not,

    # block builtins. `eval=True` injects it to globals.
    # Changes nothing for the allowlist, having the key here
    # prevents the dict from mutating mid-parse.
    "__builtins__": {},
}
# fmt: on


def _namespace(
    variables: Iterable[Function],
    params: Iterable[Symbol],
    shocks: Iterable[Symbol],
    observables: Iterable[Symbol],
) -> dict[str, Any]:
    """Name-to-atom table the string parsers resolve against, ``t`` as :data:`TIME`."""
    return {
        "t": TIME,
        **{var.name: var for var in variables},  # pyright: ignore
        **{param.name: param for param in params},
        **{shock.name: shock for shock in shocks},
        **{obs.name: obs for obs in observables},
    }


def _parse_in(text: str, _LOCALS: dict[str, Any]) -> Basic:
    """Parse ``text`` against the config namespace and safe globals."""
    return sp.parse_expr(
        text,
        local_dict=_LOCALS,
        global_dict=_GLOBALS,
        evaluate=True,
        transformations=_GLOBAL_TRANSFORMATIONS,
    )


def _check_connective_parens(expr: str) -> None:
    """Require each ``&``/``|`` in a condition to join parenthesized relations.

    Python binds ``&``/``|`` tighter than the comparisons, so ``x > 0 | y < 1``
    parses as ``And(x > y, y < 1)``: a valid condition that tests something the
    user never wrote. No inspection of the parsed tree can detect that, so the
    raw text is the only place to catch it.
    """
    for match in re.finditer(r"[&|]", expr):
        before = expr[: match.start()].rstrip()
        after = expr[match.end() :].lstrip()
        if not before.endswith(")") or not after.startswith("("):
            raise ValueError(
                f"Condition {expr!r} uses '{match.group()}' outside parentheses. "
                f"'&' and '|' bind tighter than the comparisons, so each relation "
                f"must be parenthesized: '(x > 0) {match.group()} (y < 1)'."
            )


def _sympy_parsers(
    _LOCALS: dict[str, Any],
    local_subs: dict[Symbol, Expr],
) -> tuple[
    Callable[[str], Expr],
    Callable[[str], _REGIME_SHIFT_CONDITIONAL],
    Callable[[str], Eq],
]:
    """Parsing helpers bound to the config namespace.

    ``local_subs`` maps each derived calibration entry to its formula over
    base parameters. Applying it here is what keeps derived names out of
    the parsed config: every symbolic field the parser builds passes
    through one of these three.
    """

    def _get_expr(expr: str) -> Expr:
        out = _parse_in(expr, _LOCALS).xreplace(local_subs)
        if not isinstance(out, Expr):
            raise TypeError(f"Expression is not a valid SymPy Expr: {expr!r}")
        return out

    def _get_relational(expr: str) -> _REGIME_SHIFT_CONDITIONAL:
        _check_connective_parens(expr)
        out = _parse_in(expr, _LOCALS).xreplace(local_subs)
        if not isinstance(out, _REGIME_SHIFT_CONDITIONAL):
            raise TypeError(f"Constraint is not a valid SymPy Relational: {expr!r}")
        return out

    def _get_eq(expr: str | None) -> Eq:
        if expr is None:
            raise ValueError("Equation string cannot be None.")

        parts = [p.strip() for p in expr.split("=", maxsplit=2)]
        if len(parts) != 2:
            raise ValueError(f"Equation must contain exactly one '=': {expr!r}")
        lhs = _parse_in(parts[0], _LOCALS).xreplace(local_subs)
        rhs = _parse_in(parts[1], _LOCALS).xreplace(local_subs)
        out = sp.Eq(lhs, rhs)
        if not isinstance(out, Eq):
            raise TypeError(f"Not a valid equality: {expr!r}")
        return out

    return _get_expr, _get_relational, _get_eq
