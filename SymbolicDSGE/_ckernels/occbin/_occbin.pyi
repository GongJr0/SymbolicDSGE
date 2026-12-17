# SPDX-FileCopyrightText: 2026 Ege Güney Kıymaç
#
# SPDX-License-Identifier: MIT

"""Type stubs for the compiled ``_occbin`` extension.

The native kernels carry no inspectable type information (the type checker never
parses ``_occbin.pyx`` nor introspects the compiled object), so these signatures
exist solely to give the LSP and mypy the shapes of the exported functions. They
must stay in sync with ``_occbin.pyx`` / ``occbin.c``; the tests guard the
runtime behavior, not this stub.
"""

from collections.abc import Sequence

from numpy import complex128, float64, int8, int64
from numpy.typing import NDArray

_F64 = NDArray[float64]
_C128 = NDArray[complex128]
_I8 = NDArray[int8]
_I64 = NDArray[int64]

def constraint_path(
    cond_addr: int,
    path: _F64,
    par: _F64,
    regime_in: _I8,
    n_constraint: int,
    inclusive: int,
    out: _I8 | None = ...,
) -> tuple[_I64, int, float]:
    """(regime_out, changed, max_err) <- latched mask over a (T, n_var) path.

    ``out`` may alias ``regime_in`` to latch in place; ``changed`` counts the
    periods whose mask moved and ``max_err`` is the largest distance that moved
    one. ``inclusive`` is ``ConstraintFunc.inclusive``, which decides a distance
    of exactly zero.
    """

def regime_pencil(
    pencil_addr: int,
    rows: _I64,
    ss: _F64,
    par: _F64,
    a_ref: _F64,
    b_ref: _F64,
    c_ref: _F64,
    d_ref: _F64,
) -> tuple[_F64, _F64, _F64, _F64, _F64]:
    """(a, b, c, d, cst) <- the reference pencil with ``rows`` patched by one regime.

    ``pencil_addr`` of 0 is the reference regime: the copy alone, ``cst`` zero.
    ``cst`` is ``(n_var,)`` and zero off ``rows``.
    """

def occbin_recursion_arena_size(
    n_var: int,
    n_state: int,
    n_exog: int,
) -> tuple[int, int]:
    """(n_float, n_int) scratch ``occbin_recursion`` needs for a shape."""

def occbin_recursion(
    a: _F64,
    b: _F64,
    c: _F64,
    d: _F64,
    cst: _F64,
    mask: _I8,
    ghx_ref: _F64,
    out: _F64 | None = ...,
    arena: _F64 | None = ...,
    iarena: _I64 | None = ...,
) -> _F64:
    """(T, n_var, n_state + n_exog + 1) rules <- pencils and a guess.

    Block ``t`` is the affine map from ``y_{t-1}`` to ``y_t``: the leading
    ``n_state`` columns act on the lagged state, the next ``n_exog`` on that
    date's innovation, the last is the constant. ``ghx_ref`` is ``(n_var,
    n_state)`` and closes the recursion past the last date.
    """

def occbin_forward(
    rule: _F64, x0: _F64, eps0: _F64 | None = ..., out: _F64 | None = ...
) -> _F64:
    """(T, n_var) path in deviations <- a rule stack, a lagged state, a shock.

    Row ``t`` is the whole of ``y_t``; ``x0`` is the state block at ``t - 1`` so
    the seed is not itself a row. ``eps0`` lands on date 0 alone, since a shock
    later in a projection is unforeseen. Row ``t`` is ``[x_t; u_t]``'s successor
    under the same layout, the state half from date ``t - 1``'s block and
    the control half from date ``t``'s.
    """

def occbin_solve1(
    residual_addr: int,
    seed: _F64,
    params: _F64,
    incidence: _I8,
    n_state: int,
    pencil_addrs: Sequence[int],
    rows: Sequence[_I64],
    n_constraint: int,
    n_exog: int = ...,
) -> tuple[int, _F64, _F64, int, _C128, _F64, _F64, _F64, _F64, _F64, _F64, _F64]:
    """(err, ss, ghx, stab, eig, A, B, a, b, c, d, cst) <- reference solve and every pencil.

    ``pencil_addrs`` and ``rows`` are indexed by binding bitmask and dense over
    ``0..2 ** n_constraint - 1``, slot 0 the reference with address 0 and no
    rows. ``ghx`` is ``(n_var, n_state)`` and ``A``/``B`` are the reference
    regime's state space. ``a``/``b``/``c`` come back
    ``(n_regime, n_var, n_var)``, ``d`` ``(n_regime, n_var, n_exog)`` and
    ``cst`` ``(n_regime, n_var)``, shaped for ``occbin_sim``.
    """

def occbin_sim_arena_size(
    n_var: int,
    n_state: int,
    n_ctrl: int,
    n_exog: int,
    T_cap: int,
    max_iter: int,
) -> tuple[int, int]:
    """(n_float, n_int) scratch ``occbin_sim`` needs for a shape."""

def occbin_sim(
    a: _F64,
    b: _F64,
    c: _F64,
    d: _F64,
    cst: _F64,
    ghx_ref: _F64,
    ss: _F64,
    par: _F64,
    cond_addr: int,
    n_constraint: int,
    inclusive: int,
    shocks: _F64,
    x_init: _F64,
    *,
    check_ahead_periods: int = 200,
    max_check_ahead_periods: int = -1,
    n_periods: int | None = None,
    max_iter: int = 30,
    init_regime: _I64 | None = None,
    periodic_solution: bool = False,
    periodic_threshold: int = 1,
    periodic_strict: bool = True,
    curb_retrench: bool = False,
    reset_regime: bool = False,
    reset_check_ahead: bool = False,
    algo_truncation: int = 1,
) -> tuple[_F64, _I64, dict[str, _F64 | _I64]]:
    """(out, regimes, diag) <- pencils, a constraint and a shock sequence.

    ``out`` is the ``(n_periods, n_var)`` piecewise path in deviations,
    ``regimes`` the ``(S, T_cap)`` accepted guess per shock period, and ``diag``
    holds ``T_used``, ``iters``, ``max_err`` and ``periodic``, one entry per
    period. ``init_regime`` is ``(n_init, T_cap)`` in that same layout, covering
    the leading ``n_init <= S`` periods, where ``T_cap`` is the buffer width the
    horizons below imply. The pencil stack must cover every mask over
    ``n_constraint`` constraints.

    ``check_ahead_periods`` is how far ahead a guess looks and
    ``max_check_ahead_periods`` how far it may grow, ``-1`` taking the default
    budget. Every default here is Dynare's ``occbin.simul`` default, except
    ``max_check_ahead_periods``, which is ``inf`` there and cannot be here:
    growth is reserved up front, so it is always bounded.
    """
