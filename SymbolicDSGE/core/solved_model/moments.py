"""Theoretical moments of a first-order solution."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from numpy import float64
from numpy.typing import NDArray

from ..._ckernels.core import moments as m
from ..compiled_model import CompiledModel
from ..config import ModelConfig
from ..resolvers import measurement_covariance, shock_covariance
from ..solver_backend import FirstOrderSolution

NDF = NDArray[float64]


def _labels(compiled: CompiledModel) -> list[str]:
    return [*compiled.var_names, *compiled.observable_names]


def _measurement(
    policy: FirstOrderSolution, config: ModelConfig, compiled: CompiledModel
) -> tuple[NDF, NDF]:
    """``(C, d)``: the measurement's Jacobian and value at the steady state."""
    params = np.fromiter(
        config.calibration.parameters.values(), dtype=float64, count=compiled.n_par
    )
    return compiled.build_affine_measurement_matrices(
        params, compiled.observable_names, policy.steady_state
    )


def _fo_args(
    policy: FirstOrderSolution,
    config: ModelConfig,
    compiled: CompiledModel,
    measurement_noise: bool = False,
) -> tuple[NDF, NDF, NDF, NDF, NDF, NDF | None]:
    """``(p, Bs, Q, H, J, R | None)`` in the kernels' argument order."""
    n_s = compiled.n_state
    ghx = policy.A[:, :n_s]
    C, _ = _measurement(policy, config, compiled)
    H = np.vstack((ghx, C @ ghx))
    J = np.vstack((policy.B, C @ policy.B))

    if not measurement_noise:
        R = None
    else:
        if config.calibration.measurement_noise is None:
            R = np.zeros((compiled.n_obs, compiled.n_obs), dtype=float64)
        else:
            R = measurement_covariance(config, observables=compiled.observable_names)

    return policy.p, policy.B[:n_s], shock_covariance(config), H, J, R


def fo_mean(
    policy: FirstOrderSolution, config: ModelConfig, compiled: CompiledModel
) -> pd.Series:
    """
    Steady-state values of model variables and observables.

    NaN where the output loads on a unit root.
    """
    C, d = _measurement(policy, config, compiled)
    values = np.concatenate((policy.steady_state, d))
    n_s = compiled.n_state
    if np.abs(policy.eig[:n_s]).max() >= 1.0 - m.CLASSIFICATION_TOL:
        ghx = policy.A[:, :n_s]
        H = np.vstack((ghx, C @ ghx))
        values[m.fo_nonstationary(policy.p, H)] = np.nan
    return pd.Series(values, index=_labels(compiled), name="mean")


def fo_std(
    policy: FirstOrderSolution,
    config: ModelConfig,
    compiled: CompiledModel,
    measurement_noise: bool,
) -> pd.Series:
    cov = m.fo_cov(
        *_fo_args(policy, config, compiled, measurement_noise),
        False,
    )
    return pd.Series(np.sqrt(np.diag(cov)), index=_labels(compiled), name="std")


def fo_cov(
    policy: FirstOrderSolution,
    config: ModelConfig,
    compiled: CompiledModel,
    measurement_noise: bool,
) -> pd.DataFrame:
    out = m.fo_cov(
        *_fo_args(policy, config, compiled, measurement_noise),
        False,
    )
    names = _labels(compiled)
    return pd.DataFrame(out, index=names, columns=names)


def fo_corr(
    policy: FirstOrderSolution,
    config: ModelConfig,
    compiled: CompiledModel,
    measurement_noise: bool,
) -> pd.DataFrame:
    out = m.fo_cov(
        *_fo_args(policy, config, compiled, measurement_noise),
        True,
    )
    names = _labels(compiled)
    return pd.DataFrame(out, index=names, columns=names)


def fo_autocov(
    policy: FirstOrderSolution,
    config: ModelConfig,
    compiled: CompiledModel,
    n_lags: int,
) -> pd.DataFrame:
    """Long form: row ``(k, i)``, column ``j`` is ``Cov(y_{i,t}, y_{j,t-k})``."""
    out = m.fo_autocov(*_fo_args(policy, config, compiled)[:5], n_lags)
    names = _labels(compiled)
    index = pd.MultiIndex.from_product(
        [range(1, n_lags + 1), names], names=["lag", "variable"]
    )
    return pd.DataFrame(out.reshape(-1, len(names)), index=index, columns=names)


def fo_autocorr(
    policy: FirstOrderSolution,
    config: ModelConfig,
    compiled: CompiledModel,
    n_lags: int,
    measurement_noise: bool,
) -> pd.DataFrame:
    out = m.fo_autocorr(
        *_fo_args(policy, config, compiled, measurement_noise),
        n_lags,
    )
    columns = pd.Index(range(1, n_lags + 1), name="lag")
    return pd.DataFrame(out, index=_labels(compiled), columns=columns)


def fo_variance_decomposition(
    policy: FirstOrderSolution,
    config: ModelConfig,
    compiled: CompiledModel,
    measurement_noise: bool,
) -> pd.DataFrame:
    """Unconditional variance decomposition."""
    args = _fo_args(policy, config, compiled, measurement_noise)
    names = _labels(compiled)
    columns = [
        *compiled.shock_names,
        *(["measurement_noise"] if measurement_noise else []),
    ]
    out = m.fo_variance_decomposition(*args)
    return pd.DataFrame(out, index=names, columns=columns)


def fo_fevd(
    policy: FirstOrderSolution,
    config: ModelConfig,
    compiled: CompiledModel,
    horizon: int | Sequence[int],
    measurement_noise: bool,
) -> pd.DataFrame:
    """
    Variance decomposition over ``horizon``.

    Long form over ``(horizon, variable)`` rows,
    a single horizon included.
    """
    args = _fo_args(policy, config, compiled, measurement_noise)
    names = _labels(compiled)
    columns = [
        *compiled.shock_names,
        *(["measurement_noise"] if measurement_noise else []),
    ]

    horizons = np.atleast_1d(np.asarray(horizon, dtype=np.int64))
    out = m.fo_conditional_variance_decomposition(*args, horizons)
    index = pd.MultiIndex.from_product(
        [horizons.tolist(), names], names=["horizon", "variable"]
    )
    return pd.DataFrame(out.reshape(-1, len(columns)), index=index, columns=columns)
