# SPDX-FileCopyrightText: 2026 Ege Güney Kıymaç
#
# SPDX-License-Identifier: MIT

"""Type stubs for the compiled ``_moments`` extension.

Signatures only, for the LSP and mypy; they must stay in sync with
``_moments.pyx`` / ``moments.c`` / ``lyapunov.c``.
"""

from numpy import bool_, float64, int64
from numpy.typing import NDArray

_F64 = NDArray[float64]

CLASSIFICATION_TOL: float = ...

def lyapunov(A: _F64, W: _F64) -> tuple[int, _F64, _F64]:
    """Lyapunov solve.

    ``X = A X A.T + W`` on the stable subspace of ``A`` and return ``(status, X, U1)``.
    """

def lyapunov3(A: _F64, R: _F64) -> tuple[int, _F64]:
    """``X = X x1 A x2 A x3 A + R`` on the stable subspace of ``A``.

    Returns ``(status, X)``.
    """

def fo_nonstationary(p: _F64, H: _F64) -> NDArray[bool_]:
    """(n_o,) True where the output loads on a unit root of ``p``."""

def fo_cov(
    p: _F64,
    Bs: _F64,
    Q: _F64,
    H: _F64,
    J: _F64,
    R: _F64 | None,
    normalize: bool,
) -> _F64:
    """(n_o, n_o) ``Cov(y_t)``, or the correlation with ``normalize``."""

def fo_autocov(
    p: _F64,
    Bs: _F64,
    Q: _F64,
    H: _F64,
    J: _F64,
    n_lags: int,
) -> _F64:
    """(n_lags, n_o, n_o) ``Cov(y_t, y_{t-k})`` for ``k = 1..n_lags``."""

def fo_autocorr(
    p: _F64,
    Bs: _F64,
    Q: _F64,
    H: _F64,
    J: _F64,
    R: _F64 | None,
    n_lags: int,
) -> _F64:
    """(n_o, n_lags) ``Corr(y_t, y_{t-k})`` of each output with itself."""

def fo_variance_decomposition(
    p: _F64,
    Bs: _F64,
    Q: _F64,
    H: _F64,
    J: _F64,
    R: _F64 | None,
) -> _F64:
    """(n_o, n_e [+ 1]) unconditional variance shares."""

def fo_conditional_variance_decomposition(
    p: _F64,
    Bs: _F64,
    Q: _F64,
    H: _F64,
    J: _F64,
    R: _F64 | None,
    horizons: NDArray[int64],
) -> _F64:
    """(n_h, n_o, n_e [+ 1]) h-step forecast error variance shares."""

def so_mean(
    hx: _F64,
    hu: _F64,
    hxx: _F64,
    hxu: _F64,
    huu: _F64,
    hss: _F64,
    Q: _F64,
    G: _F64,
    Gu: _F64,
    Gxx: _F64,
    Gxu: _F64,
    Guu: _F64,
    Gss: _F64,
) -> _F64:
    """(n_o,) pruned second-order ``E[y_t]``, as a deviation from the steady state."""

def so_cov(
    hx: _F64,
    hu: _F64,
    hxx: _F64,
    hxu: _F64,
    huu: _F64,
    hss: _F64,
    Q: _F64,
    G: _F64,
    Gu: _F64,
    Gxx: _F64,
    Gxu: _F64,
    Guu: _F64,
    Gss: _F64,
    R: _F64 | None,
    normalize: bool,
) -> _F64:
    """(n_o, n_o) pruned second-order ``Cov(y_t)``, or the correlation with ``normalize``."""

def so_autocov(
    hx: _F64,
    hu: _F64,
    hxx: _F64,
    hxu: _F64,
    huu: _F64,
    hss: _F64,
    Q: _F64,
    G: _F64,
    Gu: _F64,
    Gxx: _F64,
    Gxu: _F64,
    Guu: _F64,
    Gss: _F64,
    n_lags: int,
) -> _F64:
    """(n_lags, n_o, n_o) pruned second-order ``Cov(y_t, y_{t-k})`` for ``k = 1..n_lags``."""

def so_autocorr(
    hx: _F64,
    hu: _F64,
    hxx: _F64,
    hxu: _F64,
    huu: _F64,
    hss: _F64,
    Q: _F64,
    G: _F64,
    Gu: _F64,
    Gxx: _F64,
    Gxu: _F64,
    Guu: _F64,
    Gss: _F64,
    R: _F64 | None,
    n_lags: int,
) -> _F64:
    """(n_o, n_lags) pruned second-order ``Corr(y_t, y_{t-k})`` of each output with itself."""
