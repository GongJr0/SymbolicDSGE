# SPDX-FileCopyrightText: 2026 Ege Güney Kıymaç
#
# SPDX-License-Identifier: MIT

"""Type stubs for the compiled ``_kalman`` extension."""

from numpy import float64
from numpy.typing import NDArray

_F64 = NDArray[float64]

CLASSIFICATION_TOL: float = ...

KF_OK: int = ...
KF_ERR_SHAPE_MISMATCH: int = ...
KF_ERR_ALLOC: int = ...
KF_ERR_LYAPUNOV_CONVERGENCE: int = ...
KF_ERR_P_FACTORIZATION: int = ...
KF_ERR_Q_FACTORIZATION: int = ...
KF_ERR_S_FACTORIZATION: int = ...
KF_ERR_BAD_HYPERPARAMS: int = ...

def kf_forward(
    T: int,
    nmk: tuple[int, int, int],
    A: _F64,
    B: _F64,
    C: _F64,
    d: _F64,
    Q: _F64,
    R: _F64,
    steady_state: _F64,
    y: _F64,
    x0: _F64,
    P0: _F64,
    symmetrize: bool,
    joseph_cov: bool,
    jitter: float,
    store_history: bool = True,
) -> tuple[
    int,
    tuple[_F64, _F64, _F64, _F64, _F64, _F64, _F64, _F64, _F64, _F64, float64],
]:
    """Run the linear Kalman filter."""

def kf_smooth(
    T: int,
    nmk: tuple[int, int, int],
    A: _F64,
    B: _F64,
    C: _F64,
    d: _F64,
    Q: _F64,
    R: _F64,
    steady_state: _F64,
    y: _F64,
    x0: _F64,
    P0: _F64,
    symmetrize: bool,
    joseph_cov: bool,
    jitter: float,
) -> tuple[
    int,
    tuple[_F64, _F64, _F64, _F64, _F64, _F64, _F64, _F64, _F64, _F64, float64],
    tuple[_F64, _F64, _F64],
]:
    """Run the linear Kalman filter and smoother."""
    ...

def stationary_covariance(
    A: _F64,
    B: _F64,
    Q: _F64,
    tolerance: float = ...,
    max_iterations: int = ...,
) -> tuple[int, _F64]:
    """Solve ``P = A P A.T + B Q B.T`` and return ``(status, P)``."""
    ...

def ekf_forward(
    meas_addr: int,
    jac_addr: int,
    A: _F64,
    B: _F64,
    calib_params: _F64,
    Q: _F64,
    R: _F64,
    steady_state: _F64,
    y: _F64,
    x0: _F64,
    P0: _F64,
    symmetrize: bool,
    joseph_cov: bool,
    jitter: float,
    store_history: bool = True,
) -> tuple[
    int,
    tuple[_F64, _F64, _F64, _F64, _F64, _F64, _F64, _F64, _F64, _F64, float64],
]:
    """Run the native extended Kalman filter (nonlinear measurement via the
    meas/jac @cfunc addresses).
    """
    ...

def ekf_smooth(
    meas_addr: int,
    jac_addr: int,
    A: _F64,
    B: _F64,
    calib_params: _F64,
    Q: _F64,
    R: _F64,
    steady_state: _F64,
    y: _F64,
    x0: _F64,
    P0: _F64,
    symmetrize: bool,
    joseph_cov: bool,
    jitter: float,
) -> tuple[
    int,
    tuple[_F64, _F64, _F64, _F64, _F64, _F64, _F64, _F64, _F64, _F64, float64],
    tuple[_F64, _F64, _F64],
]:
    """Run the native extended Kalman filter and smoother (nonlinear measurement
    via the meas/jac @cfunc addresses).
    """
    ...

def ukf_forward(
    meas_addr: int,
    hx: _F64,
    gx: _F64,
    bu: _F64,
    hxx: _F64,
    gxx: _F64,
    hxu: _F64,
    gxu: _F64,
    huu: _F64,
    guu: _F64,
    hss: _F64,
    gss: _F64,
    steady_state: _F64,
    params: _F64,
    Q: _F64,
    R: _F64,
    obs: _F64,
    z0: _F64,
    P0: _F64,
    alpha: float,
    beta: float,
    kappa: float,
    jitter: float,
    symmetrize: bool = True,
    store_history: bool = True,
) -> tuple[
    int,
    tuple[
        _F64,
        _F64,
        _F64,
        _F64,
        _F64,
        _F64,
        _F64,
        _F64,
        _F64,
        _F64,
        _F64,
        _F64,
        _F64,
        _F64,
        float64,
    ],
]:
    """Run the native second-order UKF hot loop."""
    ...

def ukf_smooth(
    meas_addr: int,
    hx: _F64,
    gx: _F64,
    bu: _F64,
    hxx: _F64,
    gxx: _F64,
    hxu: _F64,
    gxu: _F64,
    huu: _F64,
    guu: _F64,
    hss: _F64,
    gss: _F64,
    steady_state: _F64,
    params: _F64,
    Q: _F64,
    R: _F64,
    obs: _F64,
    z0: _F64,
    P0: _F64,
    alpha: float,
    beta: float,
    kappa: float,
    jitter: float,
    symmetrize: bool = True,
) -> tuple[
    int,
    tuple[
        _F64,
        _F64,
        _F64,
        _F64,
        _F64,
        _F64,
        _F64,
        _F64,
        _F64,
        _F64,
        _F64,
        _F64,
        _F64,
        _F64,
        float64,
    ],
    tuple[_F64, _F64, _F64, _F64, _F64],
]:
    """Run the unscented Kalman filter and smoother."""
    ...
