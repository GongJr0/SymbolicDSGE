# SPDX-FileCopyrightText: 2026 Ege Güney Kıymaç
#
# SPDX-License-Identifier: MIT

"""Backend native entry points and estimation kernels."""

from __future__ import annotations

from dataclasses import dataclass
from typing import (
    NamedTuple,
    Any,
    Mapping,
    Sequence,
)


import numpy as np
import pandas as pd
from numpy import asarray, float64
from numpy.typing import NDArray

from .._ckernels.estimation import (
    cov_from_unconstrained,
    unconstrained_from_corr_chol,
)
from ..bayesian.priors import Prior
from .prior_program import (
    build_prior_tables,
    PyPriorTables,
)
from . import resolvers as r
from ..core.compiled_model import CompiledModel
from ..core.config import ModelConfig
from ..core.types import SymbolGetterDict
from ..core.resolvers import (
    VariableLayout,
    resolve_ss_seed,
    shock_covariance,
    measurement_covariance,
)
from ..filters.base import Filter
from ..filters.gaussian import (
    LinearKalman,
    ExtendedKalman,
    UnscentedKalman,
)
from ..filters.resolvers import _resolve_P0

NDF = NDArray[np.float64]
NDI = NDArray[np.int64]


class MatrixPriorBlock(NamedTuple):
    """Minimal per-matrix LKJ metadata.

    ``positions`` is an ``(n_members, 2)`` int array of ``(row, col)`` targets in
    the correlation matrix, parallel to ``member_names``. The block's members
    occupy a contiguous theta run, so ``theta_slice`` (a plain ``slice``) covers
    them all: ``theta[theta_slice]`` is the block's unconstrained z with no gather.
    Resolution yields a partial block (``theta_slice`` empty, ``prior`` ``None``);
    it is completed via ``_replace`` once the theta layout is known. The reserved
    matrix key ("R_corr"/"Q_corr") is the dict key the block is stored under in
    ``_matrix_blocks``, so it is not repeated on the block itself.
    """

    K: int
    labels: list[str]
    member_names: list[str]
    positions: NDArray[np.int64]
    theta_slice: slice


class PyParamMap(NamedTuple):
    """Gather of base model parameters and theta->param order resolution."""

    base_params: NDF  # n_par, calib_params order
    param_slot: NDI  # n_theta, theta -> params scatter


class PyCovSpec(NamedTuple):
    """Mirror of ``sdsge_cov_spec``: a Q or R covariance build spec.

    ``is_constant`` picks a loop-invariant ``constant`` (K*K, resolved once in
    prep) over the per-eval rebuild. When rebuilt, ``std_slots`` gives the K
    diagonal param slots; the correlation comes either from a CPC block
    (``corr_from_block`` with ``block_theta_off``/``block_theta_len`` into theta)
    or from the ``pair_i``/``pair_j``/``pair_slot`` triples
    (``n_pairs`` = ``len(pair_i)``).
    """

    K: int  # n_exog (Q) or n_obs (R)
    is_constant: bool
    constant: NDF | None  # K*K, or None
    std_slots: NDI  # K
    corr_from_block: bool
    block_theta_off: int
    block_theta_len: int
    pair_i: NDI  # n_pairs
    pair_j: NDI  # n_pairs
    pair_slot: NDI  # n_pairs


@dataclass(frozen=True)
class FilterDTO:

    observables: list[str]
    # None when y arrives per replication from an MC input lane.
    y_reordered: NDF | None
    mode: str
    meas_addr: int
    # Allocation dimensions for filters
    T: int
    n_obs: int


@dataclass(frozen=True)
class GaussianFilterDTO(FilterDTO):
    P0: NDF | None
    jitter: float
    symmetrize: bool


@dataclass(frozen=True)
class LinearKalmanDTO(GaussianFilterDTO):
    joseph_cov: bool
    jac_addr: int


@dataclass(frozen=True)
class ExtendedKalmanDTO(GaussianFilterDTO):
    joseph_cov: bool
    jac_addr: int


@dataclass(frozen=True)
class UnscentedKalmanDTO(GaussianFilterDTO):
    alpha: float
    beta: float
    kappa: float


class SolveDTO(NamedTuple):
    residual_addr: int
    bc_residual_addr: int
    ss_seed: NDF
    incidence: NDArray[np.int8]
    n_var: int
    n_state: int
    n_ctrl: int
    n_exog: int
    n_par: int


class EstimDTO(NamedTuple):
    """Mirror of ``sdsge_obj_common``: the mode-independent objective inputs.

    Runtime addresses arrive as ``int`` (cfunc ``.address`` / capsule pointer);
    ``zgges`` is absent because the composer pulls it from the scipy cython_lapack
    capsule, not from Python. The scratch fields on the C struct (``params``,
    ``Q``, ``R``, ``corr_q``, ``corr_r``, ``std_q``, ``std_r``) and the
    ``bk_violations`` output are composer-owned and omitted here.
    """

    solve_ctx: SolveDTO
    filter_ctx: FilterDTO
    pmap: PyParamMap
    q_spec: PyCovSpec
    r_spec: PyCovSpec
    prior: PyPriorTables
    n_theta: int


def q_is_constant(
    config: ModelConfig,
    param_names: Sequence[str],
    matrix_blocks: Mapping[str, MatrixPriorBlock],
) -> bool:
    """Whether no part of Q is estimated."""
    if "Q_corr" in matrix_blocks:
        return False
    std, corr = r.active_Q(param_names, config)
    return not (std or corr)


def r_is_constant(
    config: ModelConfig,
    observables: Sequence[str],
    param_names: Sequence[str],
    matrix_blocks: Mapping[str, MatrixPriorBlock],
    R_override: NDF | None,
) -> bool:
    """Whether no part of R is estimated. An ``R_override`` fixes R outright."""
    if R_override is not None:
        return True
    if "R_corr" in matrix_blocks:
        return False
    std, corr = r.active_R(param_names, config, observables)
    return not (std or corr)


# ---------------------------------------------------------------------------
# Native estimation context DTOs (issue #330).
#
# Struct-shaped mirrors of the C context in
# ``_ckernels/estimation/estimation.h``: one dataclass per C struct, fields in
# struct order so the C header reads as the checklist. The Python producer fills
# these once per run (all name->index resolution and table flattening); the
# Cython composer maps them field-for-field onto the C structs, allocates the
# scratch buffers, and makes the single native call.
#
# Contract at this seam:
#   * Python pins DTYPE only. Every int64 array is ``np.int64`` and every
#     float64 array is ``np.float64``; contiguity is NOT guaranteed here.
#   * Cython enforces C-contiguity at the transmission layer (the deterministic
#     final cast), pins the arrays, and holds the keepalive across the ``nogil``
#     call. No defensive re-cast on the Python side.
#   * Count fields on the C structs (``n_scalars``, ``n_pairs``, ``n_scalar``,
#     ``n_blocks``) are NOT carried here: the composer derives each from its
#     array length, so length is the single source of truth and a count/array
#     mismatch is unrepresentable.
#   * Scratch buffers (``solve1``/``solve2``, ``Q``/``R``/``corr_*``/``std_*``,
#     ``params``, linear ``C``/``d``) have no Python source; the composer
#     allocates them from ``dims`` and they are intentionally absent from these
#     DTOs.
#   * Native outputs (``bk_violations``, the result struct) are absent too.
# ---------------------------------------------------------------------------


def build_calib_index(compiled: CompiledModel) -> dict[str, int]:
    """Name -> slot in ``calib_params`` order.

    The single origin of the calib ordering shared by ``base_params``, the scalar
    scatter's ``param_slot``, and the cov specs' ``std_slots``/``pair_slot``; build
    once at the composer and thread it into each builder.
    """
    return {str(p): i for i, p in enumerate(compiled.calib_params)}


def build_param_map(
    *,
    config: ModelConfig,
    compiled: CompiledModel,
    param_names: Sequence[str],
    calib_index: Mapping[str, int] | None = None,
) -> PyParamMap:
    """Assemble the theta->params resolution tables (``sdsge_param_map``).

    ``base_params`` (the calibrated baseline the estimated slots scatter over at
    eval time) and the scalar scatter's ``param_slot`` share one ``calib_index``
    so the calib ordering has a single origin. Pass ``calib_index`` from the
    composer when other builders (the cov specs) need the same map; it defaults
    to :func:`build_calib_index`. Both outputs are in ``calib_params`` order.
    """
    if calib_index is None:
        calib_index = build_calib_index(compiled)

    base_params = np.empty(len(calib_index), dtype=float64)

    for name, idx in calib_index.items():
        base_params[idx] = config.calibration.parameters[name]

    return PyParamMap(
        base_params=base_params,
        param_slot=np.asarray(
            [calib_index[name] for name in param_names], dtype=np.int64
        ),
    )


def _build_q_spec(
    *,
    config: ModelConfig,
    layout: VariableLayout,
    calib_index: Mapping[str, int],
    param_index: Mapping[str, int],
    matrix_blocks: Mapping[str, MatrixPriorBlock],
    base_dict: SymbolGetterDict[float],
) -> PyCovSpec:
    """Covariance spec for Q (shock covariance), mirroring :func:`build_Q`.

    Members are the shocks in ``shocks`` order; each std is
    ``shock_std[shock]`` and each off-diagonal correlation is the ``shock_corr``
    symbol for that shock pair (absent pairs stay zero). A ``Q_corr`` CPC block
    takes the ``corr_from_block`` regime.
    """
    calib = config.calibration
    shock_std = calib.shocks.std
    shock_corr = calib.shocks.corr
    std_names = [shock_std[s] for s in config.shocks]

    corr_pairs: list[tuple[int, int, str]] = []
    for pair, pname in shock_corr.items():
        if pname is None:
            continue
        i, j = (layout.shock_idx[s.name] for s in pair)
        corr_pairs.append((i, j, pname))

    block = matrix_blocks.get("Q_corr")
    is_constant = q_is_constant(config, list(param_index), matrix_blocks)
    theta_slice = block.theta_slice if block is not None else slice(0, 0)

    return PyCovSpec(
        K=layout.n_exog,
        is_constant=is_constant,
        constant=(shock_covariance(config, params=base_dict) if is_constant else None),
        std_slots=np.asarray([calib_index[n] for n in std_names], dtype=np.int64),
        corr_from_block=block is not None,
        block_theta_off=int(theta_slice.start),
        block_theta_len=int(theta_slice.stop - theta_slice.start),
        pair_i=np.asarray([i for i, _, _ in corr_pairs], dtype=np.int64),
        pair_j=np.asarray([j for _, j, _ in corr_pairs], dtype=np.int64),
        pair_slot=np.asarray(
            [calib_index[pn] for _, _, pn in corr_pairs], dtype=np.int64
        ),
    )


def _build_r_spec(
    *,
    config: ModelConfig,
    observables: Sequence[str],
    calib_index: Mapping[str, int],
    param_index: Mapping[str, int],
    matrix_blocks: Mapping[str, Any],
    base_dict: SymbolGetterDict[float],
    R_override: NDF | None = None,
) -> PyCovSpec:
    """Covariance spec for R (measurement covariance), mirroring :func:`_build_R`.

    Members are the active ``observables``; each std is ``R_std_param_map[obs]``
    and each off-diagonal correlation is the ``R_corr_param_map`` name for that
    observable pair. An ``R_corr`` CPC block takes the ``corr_from_block``
    regime. An ``R_override`` outranks both: it forces the constant regime
    whatever the config names, which is the precedence the branch order used to
    carry. A config with no named std map has nothing to estimate, so it reaches
    the constant regime on the same test, and ``_build_R`` resolves all three
    constant sources (override, named map at base calibration, fixed
    ``kalman.R``) behind one call.
    """
    n_obs = len(observables)
    obs_list = list(observables)

    meas_noise = config.calibration.measurement_noise

    std_map = meas_noise.std if meas_noise is not None else None
    corr_map: Mapping[Any, str | None] | None = (
        meas_noise.corr if meas_noise is not None else None
    )

    std_names: list[str] = [] if std_map is None else [std_map[o] for o in obs_list]
    corr_pairs: list[tuple[int, int, str]] = []
    if std_map is not None and corr_map is not None:
        for i in range(n_obs):
            for j in range(i + 1, n_obs):
                pname = corr_map[obs_list[i], obs_list[j]]
                if pname is not None:
                    corr_pairs.append((i, j, pname))

    block = matrix_blocks.get("R_corr")
    is_constant = r_is_constant(
        config, obs_list, list(param_index), matrix_blocks, R_override
    )
    theta_slice = block.theta_slice if block is not None else slice(0, 0)

    return PyCovSpec(
        K=n_obs,
        is_constant=is_constant,
        constant=(
            _build_R(config, obs_list, base_dict, R_override=R_override)
            if is_constant
            else None
        ),
        std_slots=np.asarray([calib_index[n] for n in std_names], dtype=np.int64),
        corr_from_block=block is not None,
        block_theta_off=int(theta_slice.start),
        block_theta_len=int(theta_slice.stop - theta_slice.start),
        pair_i=np.asarray([i for i, _, _ in corr_pairs], dtype=np.int64),
        pair_j=np.asarray([j for _, j, _ in corr_pairs], dtype=np.int64),
        pair_slot=np.asarray(
            [calib_index[pn] for _, _, pn in corr_pairs], dtype=np.int64
        ),
    )


def estim_context(
    *,
    config: ModelConfig,
    compiled: CompiledModel,
    prepared: FilterDTO,
    param_names: Sequence[str],
    param_index: Mapping[str, int],
    matrix_blocks: Mapping[str, MatrixPriorBlock],
    priors: Mapping[str, Prior] | None,
    ss_seed: Any,
    R_override: NDF | None,
    theta0: Mapping[str, float] | None = None,
    bounds: Mapping[str, tuple[float | None, float | None]] | None = None,
) -> tuple[EstimDTO, NDF, NDF, NDF]:
    """Assemble one estimation call's inputs around ``sdsge_obj_common``.

    The single orchestration point: it builds one ``calib_index`` and threads it
    through the param map and both cov specs so the calib ordering has one
    origin, and lowers ``priors`` to the packed log-prior program here rather
    than taking pre-built tables, so every table the native objective reads is
    produced in one place. The transforms that program resolves never leave:
    they map ``theta0`` and ``bounds`` out of parameter space here, which is the
    only way the box and the density cannot disagree about a slot.

    ``priors is None`` is the transform-free leg, and the only one that
    generates a box of its own, over the standard deviations and correlations
    its roles name. Runtime addresses: ``residual`` from the objective cfunc,
    ``bc_residual`` only for the unscented (second-order) path, ``meas``/``jac``
    off the prepared run. ``ss_seed`` is resolved to canonical variable order by
    the solver's authority. Scratch buffers and the ``bk_violations`` output are
    the composer's job, not here.
    """
    calib_index = build_calib_index(compiled)

    bc_residual_addr = (
        compiled.construct_objective_cfunc_bicomplex().address
        if prepared.mode == "unscented"
        else 0
    )
    ss_vec = resolve_ss_seed(config, compiled.layout, ss_seed=ss_seed)
    pt, transforms = build_prior_tables(
        param_index=param_index,
        priors=priors,
        matrix_blocks=matrix_blocks,
        config=config,
        observables=prepared.observables,
    )

    base_dict = config.calibration.parameters
    theta = r.theta_from_params(
        _seed_params(theta0, param_names, base_dict),
        param_names,
        matrix_blocks,
        transforms,
    )

    roles = None
    if priors is None:
        stdQ, corrQ = r.active_Q(param_names, config)
        stdR, corrR = r.active_R(param_names, config, prepared.observables)
        roles = (stdQ | stdR, corrQ | corrR)
    lo, hi = r.resolve_bounds(bounds, param_index, matrix_blocks, transforms, roles)

    solve = SolveDTO(
        residual_addr=int(compiled.construct_objective_cfunc().address),
        bc_residual_addr=int(bc_residual_addr),
        ss_seed=ss_vec,
        incidence=compiled._incidence,
        n_var=compiled.n_var,
        n_state=compiled.n_state,
        n_ctrl=compiled.n_ctrl,
        n_exog=compiled.n_exog,
        n_par=compiled.n_par,
    )

    dto = EstimDTO(
        solve_ctx=solve,
        filter_ctx=prepared,
        pmap=build_param_map(
            config=config,
            compiled=compiled,
            param_names=param_names,
            calib_index=calib_index,
        ),
        q_spec=_build_q_spec(
            config=config,
            layout=compiled.layout,
            calib_index=calib_index,
            param_index=param_index,
            matrix_blocks=matrix_blocks,
            base_dict=base_dict,
        ),
        r_spec=_build_r_spec(
            config=config,
            observables=prepared.observables,
            calib_index=calib_index,
            param_index=param_index,
            matrix_blocks=matrix_blocks,
            base_dict=base_dict,
            R_override=R_override,
        ),
        prior=pt,
        n_theta=len(param_names),
    )
    return dto, theta, lo, hi


def _seed_params(
    theta0: Mapping[str, float] | None,
    param_names: Sequence[str],
    base_dict: SymbolGetterDict[float],
) -> NDF:
    """The parameter-space seed in theta order.

    ``None`` takes the model calibration.
    Mappings fill in their values on top of the base calibration.
    """
    if theta0 is None:
        return asarray([base_dict[name] for name in param_names], dtype=float64)

    if not isinstance(theta0, Mapping):
        raise TypeError(
            f"theta0 must be a mapping of parameter names to values, not {type(theta0).__name__}."
        )

    unknown = [key for key in theta0 if key not in param_names]
    missing = [name for name in theta0 if name not in base_dict]
    if missing:
        raise ValueError(
            f"theta0 names parameters that are not in the model calibration: {missing}"
        )
    if unknown:
        raise ValueError(f"theta0 names parameters that are not estimated: {unknown}")
    return asarray(
        [
            float64(theta0[name]) if name in theta0 else base_dict[name]
            for name in param_names
        ],
        dtype=float64,
    )


def resolve_observables(
    compiled: CompiledModel,
    observables: Sequence[str] | None,
) -> tuple[list[str], NDI]:
    canon = compiled.observable_names
    canon_idx = {name: i for i, name in enumerate(canon)}

    if observables is None:
        obs_given = list(canon)
    else:
        obs_given = list(observables)

    if len(obs_given) == 0:
        raise ValueError("Observable list is empty.")
    if len(set(obs_given)) != len(obs_given):
        raise ValueError("Observable list contains duplicates.")

    missing = [n for n in obs_given if n not in canon_idx]
    if missing:
        raise ValueError(f"Unknown observables not in compiled model: {missing}")

    obs_canonical = sorted(obs_given, key=lambda n: canon_idx[n])
    pos_in_given = {name: j for j, name in enumerate(obs_given)}
    columns = np.array([pos_in_given[name] for name in obs_canonical], dtype=np.int64)
    return obs_canonical, columns


def reorder_observables(
    compiled: CompiledModel,
    observables: Sequence[str] | None,
    y: NDF | pd.DataFrame,
) -> tuple[list[str], NDF]:
    obs, col = resolve_observables(compiled, observables)
    if isinstance(y, pd.DataFrame):
        missing_cols = [n for n in obs if n not in y.columns]
        if missing_cols:
            raise ValueError(f"DataFrame is missing observable columns: {missing_cols}")
        # copy=True: pandas can hand back a read-only view under copy-on-write,
        # which the UKF hot loop (writable memoryview) rejects.
        y_reordered = y.loc[:, obs].to_numpy(dtype=float64, copy=True)
    else:
        y_arr = asarray(y, dtype=float64)
        if y_arr.ndim != 2:
            raise ValueError(
                f"Observation data must be 2D. Shape (T,m) expected, got {y_arr.shape}."
            )
        _, m = y_arr.shape
        if m != col.shape[0]:
            raise ValueError(
                f"y has {m} columns but observable list has {col.shape[0]} names."
            )
        y_reordered = y_arr[:, col]

    if np.isnan(y_reordered).any():
        raise ValueError("Observation data contains NaN values.")

    return obs, y_reordered


def _build_R(
    config: ModelConfig,
    observables: list[str],
    params: SymbolGetterDict[float],
    *,
    R_override: NDF | None = None,
) -> NDF:
    """Assemble the measurement covariance for a likelihood eval, mirroring :func:`build_Q`.

    Priority: a user-supplied ``R_override`` wins (validated to the observable
    count); else, if the config carries parser-generated std/correlation maps, R is
    rebuilt from the current ``params`` every eval exactly as Q is; else a fixed
    ``kalman.R`` (a directly-configured constant with no named params) is sliced to
    the observables as-is.
    """
    if R_override is not None:
        R = asarray(R_override, dtype=float64)
        m = len(observables)
        if R.shape != (m, m):
            raise ValueError(f"Provided R has shape {R.shape}, expected ({m}, {m}).")
        return R

    meas_noise = config.calibration.measurement_noise
    if not meas_noise or not meas_noise.std:
        raise ValueError(
            "`calibration.measurement_noise` is required to build R from config parameters."
            "Supply an R override or add a measurement noise block to the model specification."
        )

    return measurement_covariance(
        config,
        params,
        observables=observables,
    )


def prepare_linear(
    *,
    compiled: CompiledModel,
    obs: list[str],
    filter: LinearKalman,
    T: int,
    y_reordered: NDF | None,
    P0: NDF | None = None,
) -> LinearKalmanDTO:
    return LinearKalmanDTO(
        observables=obs,
        y_reordered=y_reordered,
        mode=filter.mode.value,
        meas_addr=compiled.construct_measurement_cfunc(obs).address,
        P0=_resolve_P0(filter.mode, compiled.n_state, compiled.n_var, P0),
        jac_addr=compiled.construct_measurement_jacobian_cfunc(obs).address,
        jitter=filter.jitter,
        symmetrize=filter.symmetrize,
        joseph_cov=bool(filter.joseph_cov),
        T=T,
        n_obs=len(obs),
    )


def prepare_extended(
    *,
    compiled: CompiledModel,
    obs: list[str],
    filter: ExtendedKalman,
    T: int,
    y_reordered: NDF | None,
    P0: NDF | None = None,
) -> ExtendedKalmanDTO:
    return ExtendedKalmanDTO(
        observables=obs,
        y_reordered=y_reordered,
        mode=filter.mode.value,
        meas_addr=compiled.construct_measurement_cfunc(obs).address,
        T=T,
        n_obs=len(obs),
        P0=_resolve_P0(filter.mode, compiled.n_state, compiled.n_var, P0),
        jitter=filter.jitter,
        symmetrize=filter.symmetrize,
        joseph_cov=bool(filter.joseph_cov),
        jac_addr=compiled.construct_measurement_jacobian_cfunc(obs).address,
    )


def prepare_unscented(
    *,
    compiled: CompiledModel,
    obs: list[str],
    filter: UnscentedKalman,
    T: int,
    y_reordered: NDF | None,
    P0: NDF | None = None,
) -> UnscentedKalmanDTO:
    return UnscentedKalmanDTO(
        observables=obs,
        y_reordered=y_reordered,
        mode=filter.mode.value,
        meas_addr=compiled.construct_measurement_cfunc(obs).address,
        T=T,
        n_obs=len(obs),
        P0=_resolve_P0(filter.mode, compiled.n_state, compiled.n_var, P0),
        jitter=filter.jitter,
        symmetrize=filter.symmetrize,
        alpha=filter.alpha,
        beta=filter.beta,
        kappa=filter.kappa,
    )


def prepare_filter_run(
    *,
    compiled: CompiledModel,
    obs: list[str],
    filter: Filter,
    T: int,
    y_reordered: NDF | None,
    P0: NDF | None = None,
) -> FilterDTO:
    """Filter inputs for canonical ``observables``.

    ``y_reordered`` is ``None`` when the observations are bound later.
    """
    match filter:
        case LinearKalman():
            return prepare_linear(
                compiled=compiled,
                obs=obs,
                filter=filter,
                T=T,
                y_reordered=y_reordered,
                P0=P0,
            )
        case ExtendedKalman():
            return prepare_extended(
                compiled=compiled,
                obs=obs,
                filter=filter,
                T=T,
                y_reordered=y_reordered,
                P0=P0,
            )
        case UnscentedKalman():
            return prepare_unscented(
                compiled=compiled,
                obs=obs,
                filter=filter,
                T=T,
                y_reordered=y_reordered,
                P0=P0,
            )
        case _:
            raise ValueError(f"Unknown filter type: {type(filter).__name__}.")


def _corr_chol_from_unconstrained(z: NDF, K: int) -> NDF:
    """Map unconstrained z in R^(K(K-1)/2) -> valid corr Cholesky factor."""
    expected = (K * (K - 1)) // 2
    if z.shape[0] != expected:
        raise ValueError(
            f"Expected {expected} unconstrained CPC elements, got {z.shape[0]}."
        )
    # std = ones -> the returned covariance is the correlation; L is its factor.
    _, L = cov_from_unconstrained(z, np.ones(K, dtype=float64))
    return L


def _unconstrained_from_corr_chol(L: NDF) -> NDF:
    L = asarray(L, dtype=float64)
    if L.ndim != 2 or L.shape[0] != L.shape[1]:
        raise ValueError("Input must be a square lower-triangular correlation factor.")
    if not np.allclose(L, np.tril(L), atol=1e-12, rtol=0.0):
        raise ValueError("Input must be lower triangular.")
    if np.any(np.diag(L) <= 0.0):
        raise ValueError("Diagonal of a correlation Cholesky factor must be positive.")
    for i in range(L.shape[0]):
        row = L[i, : i + 1]
        if not np.allclose(np.dot(row, row), 1.0, atol=1e-10, rtol=0.0):
            raise ValueError(
                "Each row of a correlation Cholesky factor must have unit norm."
            )
    return unconstrained_from_corr_chol(L)


def _unconstrained_from_corr(corr: NDF) -> NDF:
    corr = asarray(corr, dtype=float64)
    if corr.ndim != 2 or corr.shape[0] != corr.shape[1]:
        raise ValueError("Correlation matrix must be square.")
    if not np.allclose(corr, corr.T, atol=1e-10, rtol=0.0):
        raise ValueError("Correlation matrix must be symmetric.")
    if not np.allclose(np.diag(corr), np.ones(corr.shape[0]), atol=1e-10, rtol=0.0):
        raise ValueError("Correlation matrix must have unit diagonal.")
    try:
        L = np.linalg.cholesky(corr).astype(float64)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Correlation matrix must be positive definite.") from exc
    return _unconstrained_from_corr_chol(L)
