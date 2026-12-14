"""Type stubs for the compiled ``_moments`` extension.

Signatures only, for the LSP and mypy; they must stay in sync with
``_moments.pyx`` / ``moments.c`` / ``lyapunov.c``.
"""

from typing import Sequence

from numpy import float64, int64
from numpy.typing import NDArray

_F64 = NDArray[float64]

def lyapunov(A: _F64, W: _F64) -> tuple[int, _F64, _F64]:
    """Lyapunov solve.

    ``X = A X A.T + W`` on the stable subspace of ``A`` and return ``(status, X, U1)``.
    """

def autocov(
    p: _F64,
    Bs: _F64,
    Q: _F64,
    G: _F64,
    R: _F64 | None,
    lag: int,
    normalize: bool,
) -> _F64:
    """(n_o, n_o) ``Cov(x_t, x_{t-lag})``, or the correlation with ``normalize``."""

def autocorr(
    p: _F64,
    Bs: _F64,
    Q: _F64,
    G: _F64,
    R: _F64 | None,
    n_lags: int,
) -> _F64:
    """(n_o, n_lags) ``Corr(x_t, x_{t-k})`` of each output with itself."""

def variance_decomposition(
    p: _F64,
    Bs: _F64,
    Q: _F64,
    G: _F64,
    R: _F64 | None,
) -> _F64:
    """(n_o, n_e [+ 1]) unconditional variance shares."""

def conditional_variance_decomposition(
    p: _F64,
    Bs: _F64,
    Q: _F64,
    G: _F64,
    R: _F64 | None,
    horizons: Sequence[int] | NDArray[int64],
) -> _F64:
    """(n_o, n_h, n_e [+ 1]) h-step forecast error variance shares."""
