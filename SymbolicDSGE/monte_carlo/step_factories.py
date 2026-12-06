"""Public constructors for native Monte Carlo pipeline steps."""

from __future__ import annotations

from typing import Any, Callable, Literal, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from ..core.shock import Shock, ShockPath
from ..core.shock.spec import _normalized_spec
from ..filters.base import Filter
from ..filters.gaussian import LinearKalman
from ..estimation.optimizers import Optimizer, LBFGSB
from ..estimation.spec import PriorSpec
from ..bayesian.priors import Prior

from .custom_op import NumbaCustomFunc
from .mc_constructs import ColumnSelector, MCStep, OpType, _compile_source_args

NDF = NDArray[np.float64]


def simulation_step(
    name: str = "datagen",
    n_retain: int = -1,
    *,
    target: str,
    T: int,
    shocks: (
        Mapping[str | Sequence[str], Shock | NDF] | Sequence[Shock | ShockPath] | None
    ) = None,
    shock_scale: float = 1.0,
    x0: list[float] | NDF | None = None,
    observables: bool = True,
) -> MCStep:
    """A simulation DATAGEN step, producing a sample of the target model's path.

    Parameters
    ----------
    T : int
        Periods to simulate.
    name : str
        Step name, used to reference the step in later steps and results.
    n_retain : int
        Number of samples to retain. -1 means all, 0 means none.
    target : str
        Model role to simulate; the selected model must be supplied to the run.
    shocks : Mapping[str | Sequence[str], Shock | NDF] | Sequence[Shock | ShockPath] | None
        Shock specification for the simulation. Mirrors :meth:`SolvedModel.sim`.
    shock_scale : float
        Scale factor to multply the shocks by.
    x0 : list[float] | NDF | None
        Initial state for the simulation.
    observables : bool
        Whether to return the observables in the sample.

    Returns
    -------
    MCStep
        Step object to include in a :class:`MCPipeline`.

    """
    return MCStep(
        name=name,
        op_type=OpType.DATAGEN,
        kwargs={
            "target": target,
            "T": T,
            "shocks": _normalized_spec(shocks),
            "shock_scale": shock_scale,
            "x0": x0,
            "observables": observables,
        },
        step_type="simulation",
        n_retain=n_retain,
    )


def raw_model_data_step(
    name: str = "datagen",
    n_retain: int = -1,
    *,
    states: NDF | Sequence[float] | Sequence[Sequence[float]] | None = None,
    shocks: NDF | Sequence[float] | Sequence[Sequence[float]] | None = None,
    observables: NDF | Sequence[float] | Sequence[Sequence[float]] | None = None,
    state_names: Sequence[str] = (),
    shock_names: Sequence[str] = (),
    observable_names: Sequence[str] = (),
) -> MCStep:
    """DATAGEN step to include raw data as model output.

    Parameters
    ----------
    name : str
        Step name, used to reference the step in later steps and results.
    n_retain : int
        Number of samples to retain. -1 means all, 0 means none.
    states : NDF | Sequence[float] | Sequence[Sequence[float]] | None
        State vector data. (T, n_var) for single source, and (n_rep, T, n_var) for per-rep dispatch.
    shocks : NDF | Sequence[float] | Sequence[Sequence[float]] | None
        Shock vector data. (T, n_shock) for single source, and (n_rep, T, n_shock) for per-rep dispatch.
    observables : NDF | Sequence[float] | Sequence[Sequence[float]] | None
        Observable vector data. (T, n_obs) for single source, and (n_rep, T, n_obs) for per-rep dispatch.
    state_names : Sequence[str]
        Names of the state variables, in order. Used to label the output columns.
    shock_names : Sequence[str]
        Names of the shock variables, in order. Used to label the output columns.
    observable_names : Sequence[str]
        Names of the observable variables, in order. Used to label the output columns.

    Returns
    -------
    MCStep
        Step object to include in a :class:`MCPipeline`.

    """
    return MCStep(
        name=name,
        op_type=OpType.DATAGEN,
        kwargs={
            "states": states,
            "shocks": shocks,
            "observables": observables,
            "state_names": state_names,
            "shock_names": shock_names,
            "observable_names": observable_names,
        },
        step_type="raw_model_data",
        n_retain=n_retain,
    )


def filter_step(
    name: str = "filter",
    n_retain: int = -1,
    *,
    target: str,
    obs_source: str,
    obs_field: str,
    obs_columns: ColumnSelector = None,
    filter: Filter = LinearKalman(),
    observables: list[str] | None = None,
    x0: dict[str, float] | list[float] | NDArray[np.float64] | None = None,
    P0: NDF | None = None,
    R: NDF | None = None,
) -> MCStep:
    """FILTER step to run a Kalman filter on the target model.

    Parameters
    ----------
    name : str
        Step name, used to reference the step in later steps and results.
    n_retain : int
        Number of samples to retain. -1 means all, 0 means none.
    target : str
        Model role supplying filter components; the selected model must be supplied to the run.
    obs_source : str
        Producer step supplying the observed data.
    obs_field : str
        Two-dimensional output field to read from the producer.
    obs_columns : ColumnSelector
        Columns to select from that field; ``None`` selects all columns.
    filter : Filter
        Filter object to use for the filtering step. Can be any subclass of :class:`Filter` that's compatible with the target model.
    observables : list[str] | None
        Target-model observable names corresponding to the selected data columns, in order; ``None`` uses the model's full observation order.
    x0 : dict[str, float | np.float64] | list[float | np.float64] | NDF | None
        Initial state for the filter.
    P0 : NDF | None
        Initial state covariance matrix for the filter. If ``None``, the steady-state covariance is used.
    R : NDArray | None
        Measurement noise covariance matrix for the Kalman filter. If None, the `calibration.measurement_noise`
        is used. If both are omitted, the call will raise.

    Returns
    -------
    MCStep
        Step object to include in a :class:`MCPipeline`.

    """
    filter_kwargs = {
        "observables": observables,
        "x0": x0,
        "P0": P0,
        "R": R,
    } | filter.to_spec()
    return MCStep(
        name=name,
        op_type=OpType.FILTER,
        kwargs={
            "target": target,
            "filter_mode": filter.mode.value,
            **filter_kwargs,
        },
        step_type="filter",
        n_retain=n_retain,
        source_args=(
            _compile_source_args(
                arg="observables",
                source=obs_source,
                field=obs_field,
                columns=obs_columns,
            ),
        ),
    )


def _estimation_step(
    name: str,
    n_retain: int = -1,
    kind: Literal["mle", "map"] = "mle",
    *,
    target: str,
    obs_source: str,
    obs_field: str,
    obs_columns: ColumnSelector = None,
    observables: list[str] | None = None,
    estimated_params: Sequence[str] | Mapping[str, Prior] | None = None,
    filter: Filter = LinearKalman(),
    ss_seed: Sequence[float] | NDF | Mapping[str, float] | None = None,
    R: NDF | None = None,
    P0: NDF | None = None,
    theta0: Mapping[str, float] | None = None,
    bounds: Mapping[str, tuple[float | None, float | None]] | None = None,
    optimizer: Optimizer = LBFGSB(),
    cov_fd_step_scale: float = 1.0,
    cov_fd_absolute_floor: float = 0.1,
) -> MCStep:
    filt = filter.to_spec()
    opt = optimizer.to_spec()
    est: Mapping[str, PriorSpec] | Sequence[str] | None
    if isinstance(estimated_params, Mapping):
        est = {k: v.to_spec() for k, v in estimated_params.items()}
    else:
        est = estimated_params
    return MCStep(
        name=name,
        op_type=OpType.ESTIMATION,
        kwargs={
            "target": target,
            "estimated_params": est,
            "observables": observables,
            "filter_mode": filter.mode.value,
            "filter": filt,
            "R": R,
            "P0": P0,
            "ss_seed": ss_seed,
            "theta0": theta0,
            "bounds": bounds,
            "optimizer": opt,
            "cov_fd_step_scale": cov_fd_step_scale,
            "cov_fd_absolute_floor": cov_fd_absolute_floor,
        },
        step_type=kind,
        n_retain=n_retain,
        source_args=(
            _compile_source_args(
                arg="observables",
                source=obs_source,
                field=obs_field,
                columns=obs_columns,
            ),
        ),
    )


def mle_step(
    name: str = "mle",
    n_retain: int = -1,
    *,
    target: str,
    obs_source: str,
    obs_field: str,
    obs_columns: ColumnSelector = None,
    observables: list[str] | None = None,
    estimated_params: Sequence[str] | None = None,
    filter: Filter = LinearKalman(),
    ss_seed: Sequence[float] | NDF | Mapping[str, float] | None = None,
    R: NDF | None = None,
    P0: NDF | None = None,
    theta0: Mapping[str, float] | None = None,
    bounds: Mapping[str, tuple[float | None, float | None]] | None = None,
    optimizer: Optimizer = LBFGSB(),
    cov_fd_step_scale: float = 1.0,
    cov_fd_absolute_floor: float = 0.1,
) -> MCStep:
    """ESTIMATION step to run a maximum likelihood estimation on the target model and parameters.

    Parameters
    ----------
    name : str
        Step name, used to reference the step in later steps and results.
    n_retain : int
        Number of samples to retain. -1 means all, 0 means none.
    target : str
        Model role supplying filter components; the selected model must be supplied to the run.
    obs_source : str
        Producer step supplying the observed data.
    obs_field : str
        Two-dimensional output field to read from the producer.
    obs_columns : ColumnSelector
        Columns to select from that field; ``None`` selects all columns.
    observables : list[str] | None
        Target-model observable names corresponding to the selected data columns, in order; ``None`` uses the model's full observation order.
    estimated_params : Sequence[str] | None
        Names of the parameters to be estimated. ``None`` uses all parameters.
    filter : Filter
        Filter to use for likelihood evaluation.
        Can be any subclass of :class:`Filter` that's compatible with the target model.
    ss_seed : Sequence[float] | NDF | Mapping[str, float] | None
        Initial guess for the Newton steady state solver.
    R : NDF | None
        Measurement noise covariance matrix. If ``None`` the model's configuration must provide it.
    P0 : NDF | None
        Initial state covariance matrix for the filter. ``None`` uses the model's stationary covariance.
    theta0 : Mapping[str, float] | None
        Initial guess for the estimated parameters. ``None`` uses the model's calibration values.
    bounds : Mapping[str, tuple[float | None, float | None]] | None
        Bounds to restrict the parameter search space. Specified as ``(lower, upper)`` tuples per bounded parameter. ``None`` on either end means unbounded in that direction.
    optimizer : Optimizer
        Optimizer to use for the estimation. Can be any subclass of :class:`Optimizer`.
    cov_fd_step_scale : float
        Scale factor for the finite difference step used in computing the covariance of the estimated parameters.
    cov_fd_absolute_floor : float
        Absolute floor for the finite difference step used in computing the covariance of the estimated parameters.

    Returns
    -------
    MCStep
        Step object to include in a :class:`MCPipeline`.

    """
    return _estimation_step(
        name=name,
        n_retain=n_retain,
        kind="mle",
        target=target,
        obs_source=obs_source,
        obs_field=obs_field,
        obs_columns=obs_columns,
        observables=observables,
        estimated_params=estimated_params,
        filter=filter,
        ss_seed=ss_seed,
        R=R,
        P0=P0,
        theta0=theta0,
        bounds=bounds,
        optimizer=optimizer,
        cov_fd_step_scale=cov_fd_step_scale,
        cov_fd_absolute_floor=cov_fd_absolute_floor,
    )


def map_step(
    name: str = "map",
    n_retain: int = -1,
    *,
    target: str,
    obs_source: str,
    obs_field: str,
    obs_columns: ColumnSelector = None,
    observables: list[str] | None = None,
    estimated_params: Mapping[str, Prior],
    filter: Filter = LinearKalman(),
    ss_seed: Sequence[float] | NDF | Mapping[str, float] | None = None,
    R: NDF | None = None,
    P0: NDF | None = None,
    theta0: Mapping[str, float] | None = None,
    bounds: Mapping[str, tuple[float | None, float | None]] | None = None,
    optimizer: Optimizer = LBFGSB(),
    cov_fd_step_scale: float = 1.0,
    cov_fd_absolute_floor: float = 0.1,
) -> MCStep:
    """ESTIMATION step to run a maximum a posteriori estimation on the target model and parameters.

    Parameters
    ----------
    name : str
        Step name, used to reference the step in later steps and results.
    n_retain : int
        Number of samples to retain. -1 means all, 0 means none.
    target : str
        Model role supplying filter components; the selected model must be supplied to the run.
    obs_source : str
        Producer step supplying the observed data.
    obs_field : str
        Two-dimensional output field to read from the producer.
    obs_columns : ColumnSelector
        Columns to select from that field; ``None`` selects all columns.
    observables : list[str] | None
        Target-model observable names corresponding to the selected data columns, in order; ``None`` uses the model's full observation order.
    estimated_params : Mapping[str, Prior]
        Names of the parameters to be estimated and the associated priors.
    filter : Filter
        Filter to use for likelihood evaluation.
        Can be any subclass of :class:`Filter` that's compatible with the target model.
    ss_seed : Sequence[float] | NDF | Mapping[str, float] | None
        Initial guess for the Newton steady state solver.
    R : NDF | None
        Measurement noise covariance matrix. If ``None`` the model's configuration must provide it.
    P0 : NDF | None
        Initial state covariance matrix for the filter. ``None`` uses the model's stationary covariance.
    theta0 : Mapping[str, float] | None
        Initial guess for the estimated parameters. ``None`` uses the model's calibration values.
    bounds : Mapping[str, tuple[float | None, float | None]] | None
        Bounds to restrict the parameter search space. Specified as ``(lower, upper)`` tuples per bounded parameter. ``None`` on either end means unbounded in that direction.
    optimizer : Optimizer
        Optimizer to use for the estimation. Can be any subclass of :class:`Optimizer`.
    cov_fd_step_scale : float
        Scale factor for the finite difference step used in computing the covariance of the estimated parameters.
    cov_fd_absolute_floor : float
        Absolute floor for the finite difference step used in computing the covariance of the estimated parameters.

    Returns
    -------
    MCStep
        Step object to include in a :class:`MCPipeline`.

    """
    return _estimation_step(
        name=name,
        n_retain=n_retain,
        kind="map",
        target=target,
        obs_source=obs_source,
        obs_field=obs_field,
        obs_columns=obs_columns,
        observables=observables,
        estimated_params=estimated_params,
        filter=filter,
        ss_seed=ss_seed,
        R=R,
        P0=P0,
        theta0=theta0,
        bounds=bounds,
        optimizer=optimizer,
        cov_fd_step_scale=cov_fd_step_scale,
        cov_fd_absolute_floor=cov_fd_absolute_floor,
    )


def smoother_step(
    name: str = "smoother",
    n_retain: int = -1,
    *,
    target: str,
    obs_source: str,
    obs_field: str,
    obs_columns: ColumnSelector = None,
    filter: Filter = LinearKalman(),
    observables: list[str] | None = None,
    x0: dict[str, float] | list[float] | NDArray[np.float64] | None = None,
    P0: NDF | None = None,
    R: NDF | None = None,
) -> MCStep:
    """SMOOTHER step to run a Kalman smoother on the target model.

    Parameters
    ----------
    name : str
        Step name, used to reference the step in later steps and results.
    n_retain : int
        Number of samples to retain. -1 means all, 0 means none.
    target : str
        Model role supplying filter components; the selected model must be supplied to the run.
    obs_source : str
        Producer step supplying the observed data.
    obs_field : str
        Two-dimensional output field to read from the producer.
    obs_columns : ColumnSelector
        Columns to select from that field; ``None`` selects all columns.
    filter : Filter
        Filter object to use for the smoothing step. Can be any subclass of :class:`Filter` that's compatible with the target model.
    observables : list[str] | None
        Target-model observable names corresponding to the selected data columns, in order; ``None`` uses the model's full observation order.
    x0 : dict[str, float | np.float64] | list[float | np.float64] | NDF | None
        Initial state for the filter.
    P0 : NDF | None
        Initial state covariance matrix for the filter. If ``None``, the steady-state covariance is used.
    R : NDArray | None
        Measurement noise covariance matrix for the Kalman filter. If None, the `calibration.measurement_noise`
        is used. If both are omitted, the call will raise.

    Returns
    -------
    MCStep
        Step object to include in a :class:`MCPipeline`.

    """
    filter_kwargs = {
        "observables": observables,
        "x0": x0,
        "P0": P0,
        "R": R,
    } | filter.to_spec()
    return MCStep(
        name=name,
        op_type=OpType.SMOOTHER,
        kwargs={
            "target": target,
            "filter_mode": filter.mode.value,
            **filter_kwargs,
        },
        step_type="smoother",
        n_retain=n_retain,
        source_args=(
            _compile_source_args(
                arg="observables",
                source=obs_source,
                field=obs_field,
                columns=obs_columns,
            ),
        ),
    )


def add_payload_step(
    name: str,
    payload: (
        NDF
        | Sequence[float]
        | Sequence[Sequence[float]]
        | Sequence[Sequence[Sequence[float]]]
    ),
    n_retain: int = -1,
) -> MCStep:
    """TRANSFORM step to add arbitrary data as a payload to the pipeline.
    The payload is stored in the step's output.

    Parameters
    ----------
    name : str
        Step name, used to reference the step in later steps and results.
    payload : NDF | Sequence[float] | Sequence[Sequence[float]] | Sequence[Sequence[Sequence[float]]]
        Arbitrary data as 1D, 2D, or 3D array-like. The data is stored in the step's output.
    n_retain : int
        Number of samples to retain. -1 means all, 0 means none.

    Returns
    -------
    MCStep
        Step object to include in a :class:`MCPipeline`.

    """
    return MCStep(
        name=name,
        op_type=OpType.TRANSFORM,
        kwargs={"value": payload},
        step_type="payload",
        n_retain=n_retain,
    )


def passthrough_step(
    name: str,
    n_retain: int = -1,
    *,
    source: str,
    field: str,
    columns: ColumnSelector,
    burn_in: int = 0,
) -> MCStep:
    """TRANSFORM step to passthrough a specific output column from a step in the pipeline.
    Allows choosing specific steps to be retained; it's useful for memory management
    in high-replication and/or high-dimensional pipelines.

    Parameters
    ----------
    name : str
        Step name, used to reference the step in later steps and results.
    source : str
        Source step name to passthrough from.
    field : str
        Field to passthrough from the source step.
    columns : ColumnSelector
        Columns of the the field to passthrough. Can be a single column index,
        a ``Sequence`` of indices, a ``slice`` object, or ``None``.
        ``None`` means all columns.
    n_retain : int
        Number of samples to retain. -1 means all, 0 means none.
    burn_in : int
        Number of initial samples to discard from the source step before passthrough.

    Returns
    -------
    MCStep
        Step object to include in a :class:`MCPipeline`.

    """
    return MCStep(
        name=name,
        op_type=OpType.TRANSFORM,
        kwargs={},
        source_args=(
            _compile_source_args(
                arg="sample",
                source=source,
                field=field,
                columns=columns,
                burn_in=burn_in,
            ),
        ),
        step_type="passthrough",
        n_retain=n_retain,
    )


def _one_source_step(
    name: str,
    op_type: OpType,
    step_type: str,
    n_retain: int = -1,
    *,
    source: str,
    field: str,
    columns: ColumnSelector,
    burn_in: int,
    kwargs: Mapping[str, Any],
) -> MCStep:
    return MCStep(
        name=name,
        op_type=op_type,
        kwargs=kwargs,
        source_args=(
            _compile_source_args(
                arg="sample",
                source=source,
                field=field,
                columns=columns,
                burn_in=burn_in,
            ),
        ),
        step_type=step_type,
        n_retain=n_retain,
    )


def transform_step(
    name: str,
    func: Callable[..., Any] | NumbaCustomFunc,
    n_retain: int = -1,
    *,
    source: str,
    field: str,
    output_shape: tuple[int, int],
    columns: ColumnSelector = None,
    burn_in: int = 0,
) -> MCStep:
    """Custom TRANSFORM step with a user-defined callable.
    The callable accepts (input: NDF, output: NDF) and returns
    an integer status. Non-zero means the step failed.
    The function has namespace restrictions through :class:`NumbaCustomFunc`
    and is compiled with ``@numba.cfunc``. See :class:`NumbaCustomFunc` for details.


    Parameters
    ----------
    name : str
        Step name, used to reference the step in later steps and results.
    func : Callable[..., Any] | NumbaCustomFunc
        Callable to apply to the input data.
        If a bare callable is provided, it is wrapped in a :class:`NumbaCustomFunc`.
    source : str
        Source step name to input from.
    field : str
        Field to input from the source step.
    output_shape : tuple[int, int]
        Shape of the output array the transform will populate per-replication.
    n_retain : int
        Number of samples to retain. -1 means all, 0 means none.
    columns : ColumnSelector
        Columns of the the field to input. Can be a single column index,
        a ``Sequence`` of indices, a ``slice`` object, or ``None``.
        ``None`` means all columns.
    burn_in : int
        Number of initial samples to discard from the source step before applying the transform.

    Returns
    -------
    MCStep
        Step object to include in a :class:`MCPipeline`.

    """
    n_out, p_out = output_shape
    if n_out < 0 or p_out < 0:
        raise ValueError("output_shape dimensions must be non-negative.")
    wrapped = func if isinstance(func, NumbaCustomFunc) else NumbaCustomFunc(func)
    return MCStep(
        name=name,
        op_type=OpType.TRANSFORM,
        func=wrapped,
        kwargs={"output_shape": (n_out, p_out)},
        source_args=(
            _compile_source_args(
                arg="sample",
                source=source,
                field=field,
                columns=columns,
                burn_in=burn_in,
            ),
        ),
        step_type="transform:custom",
        n_retain=n_retain,
    )


def standardize_step(
    name: str,
    n_retain: int = -1,
    *,
    source: str,
    field: str,
    columns: ColumnSelector = None,
    burn_in: int = 0,
    ddof: int = 0,
) -> MCStep:
    """TRANSFORM step to standardize an input sample.

    Parameters
    ----------
    name : str
        Step name, used to reference the step in later steps and results.
    source : str
        Source step name to input from.
    field : str
        Field to input from the source step.
    n_retain : int
        Number of samples to retain. -1 means all, 0 means none.
    columns : ColumnSelector
        Columns of the the field to input. Can be a single column index,
        a ``Sequence`` of indices, a ``slice`` object, or ``None``.
        ``None`` means all columns.
    burn_in : int
        Number of initial samples to discard from the source step before applying the transform.
    ddof : int
        Delta degrees of freedom for the standard deviation calculation. ``0`` divides by ``n``, ``1`` by ``n - 1``.

    Returns
    -------
    MCStep
        Step object to include in a :class:`MCPipeline`.
    """
    return _one_source_step(
        name,
        OpType.TRANSFORM,
        "standardize",
        source=source,
        field=field,
        columns=columns,
        burn_in=burn_in,
        kwargs={"ddof": ddof},
        n_retain=n_retain,
    )


def log_step(
    name: str,
    n_retain: int = -1,
    *,
    source: str,
    field: str,
    columns: ColumnSelector = None,
    burn_in: int = 0,
    offset: float = 0.0,
) -> MCStep:
    """TRANSFORM step to take the logarithm of an input sample, with an optional offset.

    Parameters
    ----------
    name : str
        Step name, used to reference the step in later steps and results.
    source : str
        Source step name to input from.
    field : str
        Field to input from the source step.
    n_retain : int
        Number of samples to retain. -1 means all, 0 means none.
    columns : ColumnSelector
        Columns of the the field to input. Can be a single column index,
        a ``Sequence`` of indices, a ``slice`` object, or ``None``.
        ``None`` means all columns.
    burn_in : int
        Number of initial samples to discard from the source step before applying the transform.
    offset : float
        Additive offset to apply before taking the logarithm.

    Returns
    -------
    MCStep
        Step object to include in a :class:`MCPipeline`.
    """
    return _one_source_step(
        name,
        OpType.TRANSFORM,
        "log",
        source=source,
        field=field,
        columns=columns,
        burn_in=burn_in,
        kwargs={"offset": offset},
        n_retain=n_retain,
    )


def log_diff_step(
    name: str,
    n_retain: int = -1,
    *,
    source: str,
    field: str,
    columns: ColumnSelector = None,
    burn_in: int = 0,
    offset: float = 0.0,
) -> MCStep:
    """TRANSFORM step to take the logarithmic difference of an input sample, with an optional offset.

    Parameters
    ----------
    name : str
        Step name, used to reference the step in later steps and results.
    source : str
        Source step name to input from.
    field : str
        Field to input from the source step.
    n_retain : int
        Number of samples to retain. -1 means all, 0 means none.
    columns : ColumnSelector
        Columns of the the field to input. Can be a single column index,
        a ``Sequence`` of indices, a ``slice`` object, or ``None``.
        ``None`` means all columns.
    burn_in : int
        Number of initial samples to discard from the source step before applying the transform.
    offset : float
        Additive offset to apply before taking the logarithmic difference.

    Returns
    -------
    MCStep
        Step object to include in a :class:`MCPipeline`.
    """
    return _one_source_step(
        name,
        OpType.TRANSFORM,
        "log_diff",
        source=source,
        field=field,
        columns=columns,
        burn_in=burn_in,
        kwargs={"offset": offset},
        n_retain=n_retain,
    )


def diff_step(
    name: str,
    n_retain: int = -1,
    *,
    source: str,
    field: str,
    columns: ColumnSelector = None,
    burn_in: int = 0,
    order: int = 1,
) -> MCStep:
    """TRANSFORM step to take the difference of an input sample, with a specified order.

    Parameters
    ----------
    name : str
        Step name, used to reference the step in later steps and results.
    source : str
        Source step name to input from.
    field : str
        Field to input from the source step.
    n_retain : int
        Number of samples to retain. -1 means all, 0 means none.
    columns : ColumnSelector
        Columns of the the field to input. Can be a single column index,
        a ``Sequence`` of indices, a ``slice`` object, or ``None``.
        ``None`` means all columns.
    burn_in : int
        Number of initial samples to discard from the source step before applying the transform.
    order : int
        Order of differencing to apply. Must be a positive integer.

    Returns
    -------
    MCStep
        Step object to include in a :class:`MCPipeline`.
    """
    return _one_source_step(
        name,
        OpType.TRANSFORM,
        "diff",
        source=source,
        field=field,
        columns=columns,
        burn_in=burn_in,
        kwargs={"order": order},
        n_retain=n_retain,
    )


def rolling_mean_step(
    name: str,
    n_retain: int = -1,
    *,
    source: str,
    field: str,
    columns: ColumnSelector = None,
    burn_in: int = 0,
    window: int = 10,
) -> MCStep:
    """TRANSFORM step to compute the rolling mean of an input sample over a specified window.

    Parameters
    ----------
    name : str
        Step name, used to reference the step in later steps and results.
    source : str
        Source step name to input from.
    field : str
        Field to input from the source step.
    n_retain : int
        Number of samples to retain. -1 means all, 0 means none.
    columns : ColumnSelector
        Columns of the the field to input. Can be a single column index,
        a ``Sequence`` of indices, a ``slice`` object, or ``None``.
        ``None`` means all columns.
    burn_in : int
        Number of initial samples to discard from the source step before applying the transform.
    window : int
        Rolling window size for computing the mean. Must be a positive integer.

    Returns
    -------
    MCStep
        Step object to include in a :class:`MCPipeline`.
    """
    return _one_source_step(
        name,
        OpType.TRANSFORM,
        "rolling_mean",
        source=source,
        field=field,
        columns=columns,
        burn_in=burn_in,
        kwargs={"window": window},
        n_retain=n_retain,
    )


def rolling_std_step(
    name: str,
    n_retain: int = -1,
    *,
    source: str,
    field: str,
    columns: ColumnSelector = None,
    burn_in: int = 0,
    window: int = 10,
    ddof: int = 0,
) -> MCStep:
    """TRANSFORM step to compute the rolling standard deviation of an input sample over a specified window.

    Parameters
    ----------
    name : str
        Step name, used to reference the step in later steps and results.
    source : str
        Source step name to input from.
    field : str
        Field to input from the source step.
    n_retain : int
        Number of samples to retain. -1 means all, 0 means none.
    columns : ColumnSelector
        Columns of the the field to input. Can be a single column index,
        a ``Sequence`` of indices, a ``slice`` object, or ``None``.
        ``None`` means all columns.
    burn_in : int
        Number of initial samples to discard from the source step before applying the transform.
    window : int
        Rolling window size for computing the standard deviation. Must be a positive integer.
    ddof : int
        Delta degrees of freedom for the standard deviation calculation. ``0`` divides by ``n``, ``1`` by ``n - 1``.

    Returns
    -------
    MCStep
        Step object to include in a :class:`MCPipeline`.
    """
    return _one_source_step(
        name,
        OpType.TRANSFORM,
        "rolling_std",
        source=source,
        field=field,
        columns=columns,
        burn_in=burn_in,
        kwargs={"window": window, "ddof": ddof},
        n_retain=n_retain,
    )


def rolling_var_step(
    name: str,
    n_retain: int = -1,
    *,
    source: str,
    field: str,
    columns: ColumnSelector = None,
    burn_in: int = 0,
    window: int = 10,
    ddof: int = 0,
) -> MCStep:
    """TRANSFORM step to compute the rolling variance of an input sample over a specified window.

    Parameters
    ----------
    name : str
        Step name, used to reference the step in later steps and results.
    source : str
        Source step name to input from.
    field : str
        Field to input from the source step.
    n_retain : int
        Number of samples to retain. -1 means all, 0 means none.
    columns : ColumnSelector
        Columns of the the field to input. Can be a single column index,
        a ``Sequence`` of indices, a ``slice`` object, or ``None``.
        ``None`` means all columns.
    burn_in : int
        Number of initial samples to discard from the source step before applying the transform.
    window : int
        Rolling window size for computing the variance. Must be a positive integer.
    ddof : int
        Delta degrees of freedom for the variance calculation. ``0`` divides by ``n``, ``1`` by ``n - 1``.

    Returns
    -------
    MCStep
        Step object to include in a :class:`MCPipeline`.
    """
    return _one_source_step(
        name,
        OpType.TRANSFORM,
        "rolling_var",
        source=source,
        field=field,
        columns=columns,
        burn_in=burn_in,
        kwargs={"window": window, "ddof": ddof},
        n_retain=n_retain,
    )


def regression_step(
    name: str,
    n_retain: int = -1,
    *,
    y_source: str,
    y_field: str,
    X_source: str,
    X_field: str,
    y_column: ColumnSelector = None,
    X_columns: ColumnSelector = None,
    burn_in: int = 0,
    kind: Literal[
        "ols", "ridge", "lasso", "elastic_net", "ridge_gs", "lasso_gs", "elastic_net_gs"
    ] = "ols",
    intercept: bool = True,
    variables: list[str] | None = None,
    **kind_kwargs: Any,
) -> MCStep:
    """REGRESSION step to perform the speified regression of y on X, with optional hyperparameter tuning.

    Parameters
    ----------
    name : str
        Step name, used to reference the step in later steps and results.
    y_source : str
        Source step name for the dependent variable.
    y_field : str
        Field name for the dependent variable in the source step.
    X_source : str
        Source step name for the regressors variables.
    X_field : str
        Field name for the regressors in the source step.
    n_retain : int
        Number of samples to retain. -1 means all, 0 means none.
    y_column : ColumnSelector
        Column selector for the dependent variable in the source step. Can be a single column index.
    X_columns : ColumnSelector
        Columns of the regressors in the source field.
        Can be a single column index, a ``Sequence`` of indices, a ``slice`` object, or ``None``.
        ``None`` means all columns.
    burn_in : int
        Number of initial samples to discard from the source steps before applying the regression.
    kind : Literal["ols", "ridge", "lasso", "elastic_net", "ridge_gs", "lasso_gs", "elastic_net_gs"]
        Regression type to perform.
    intercept : bool
        Whether to include an intercept in the regression.
    variables : list[str] | None
        Names of the regressors, in order. If ``None``, default names are used.
    **kind_kwargs : Any
        Additional keyword arguments specific to the regression kind.
        See the documentation for the specific regression type for details.

    Returns
    -------
    MCStep
        Step object to include in a :class:`MCPipeline`.
    """
    return MCStep(
        name=name,
        op_type=OpType.REGRESSION,
        kwargs={
            "kind": kind,
            "intercept": intercept,
            "variables": variables,
            **kind_kwargs,
        },
        source_args=(
            _compile_source_args(
                arg="y",
                source=y_source,
                field=y_field,
                columns=y_column,
                burn_in=burn_in,
            ),
            _compile_source_args(
                arg="X",
                source=X_source,
                field=X_field,
                columns=X_columns,
                burn_in=burn_in,
            ),
        ),
        step_type="regression",
        n_retain=n_retain,
    )


def _two_source_test(
    name: str,
    step_type: str,
    n_retain: int = -1,
    *,
    first_source: str,
    first_field: str,
    first_arg: str,
    first_columns: ColumnSelector,
    second_source: str,
    second_field: str,
    second_arg: str,
    second_columns: ColumnSelector,
    burn_in: int,
    kwargs: Mapping[str, Any],
) -> MCStep:
    return MCStep(
        name=name,
        op_type=OpType.TEST,
        kwargs=kwargs,
        source_args=(
            _compile_source_args(
                arg=first_arg,
                source=first_source,
                field=first_field,
                columns=first_columns,
                burn_in=burn_in,
            ),
            _compile_source_args(
                arg=second_arg,
                source=second_source,
                field=second_field,
                columns=second_columns,
                burn_in=burn_in,
            ),
        ),
        step_type=step_type,
        n_retain=n_retain,
    )


def wald_test_step(
    name: str,
    n_retain: int = -1,
    *,
    source: str,
    field: str,
    columns: ColumnSelector = None,
    burn_in: int = 0,
    kind: Literal["mean", "covariance", "second_moment"] = "mean",
    target: NDF,
    kernel: Literal["bartlett", "parzen", "qs"] = "bartlett",
    bandwidth: int | Literal["andrews", "wooldridge", "auto"] | None = "auto",
    alpha: float = 0.05,
) -> MCStep:
    """TEST step to perform a Wald test on the specified input sample against a target value.

    Parameters
    ----------
    name : str
        Step name, used to reference the step in later steps and results.
    source : str
        Source step name to input from.
    field : str
        Field to input from the source step.
    target : NDF
        Target value, vector, or matrix to test against. Must be compatible with the input sample shape.
    n_retain : int
        Number of samples to retain. -1 means all, 0 means none.
    columns : ColumnSelector
        Columns of the the field to input. Can be a single column index,
        a ``Sequence`` of indices, a ``slice`` object, or ``None``.
        ``None`` means all columns.
    burn_in : int
        Number of initial samples to discard from the source step before applying the test.
    kind : Literal["mean", "covariance", "second_moment"]
        Kind of wald test to perform.
    kernel : Literal["bartlett", "parzen", "qs"]
        Kernel type for the long-run covariance estimation.
    bandwidth : int | Literal["andrews", "wooldridge", "auto"] | None
        Kernel bandwidth for the long-run covariance estimation.
        ``None`` uses the wooldridge textbook heuristic.
    alpha : float
        Significance level for the test.

    Returns
    -------
    MCStep
        Step object to include in a :class:`MCPipeline`.
    """
    return _one_source_step(
        name,
        OpType.TEST,
        "wald",
        source=source,
        field=field,
        columns=columns,
        burn_in=burn_in,
        kwargs={
            "kind": kind,
            "target": target,
            "kernel": kernel,
            "bandwidth": bandwidth,
            "alpha": alpha,
        },
        n_retain=n_retain,
    )


def ljung_box_test_step(
    name: str,
    n_retain: int = -1,
    *,
    source: str,
    field: str,
    column: ColumnSelector = None,
    burn_in: int = 0,
    lags: int = 10,
    alpha: float = 0.05,
) -> MCStep:
    """TEST step to perform a Ljung-Box test on the specified input sample.

    Parameters
    ----------
    name : str
        Step name, used to reference the step in later steps and results.
    source : str
        Source step name to input from.
    field : str
        Field to input from the source step.
    n_retain : int
        Number of samples to retain. -1 means all, 0 means none.
    column : ColumnSelector
        Columns of the the field to input. Can be a single column index,
        a ``Sequence`` of indices, a ``slice`` object, or ``None``.
        ``None`` means all columns.
    burn_in : int
        Number of initial samples to discard from the source step before applying the test.
    lags : int
        Number of lags to include in the test. Must be a positive integer.
    alpha : float
        Significance level for the test.

    Returns
    -------
    MCStep
        Step object to include in a :class:`MCPipeline`.
    """
    return _one_source_step(
        name,
        OpType.TEST,
        "ljung_box",
        source=source,
        field=field,
        columns=column,
        burn_in=burn_in,
        kwargs={"lags": lags, "alpha": alpha},
        n_retain=n_retain,
    )


def jarque_bera_test_step(
    name: str,
    n_retain: int = -1,
    *,
    source: str,
    field: str,
    column: ColumnSelector = None,
    burn_in: int = 0,
    alpha: float = 0.05,
) -> MCStep:
    """TEST step to perform a Jarque-Bera test on the specified input sample.

    Parameters
    ----------
    name : str
        Step name, used to reference the step in later steps and results.
    source : str
        Source step name to input from.
    field : str
        Field to input from the source step.
    n_retain : int
        Number of samples to retain. -1 means all, 0 means none.
    column : ColumnSelector
        Columns of the the field to input. Can be a single column index,
        a ``Sequence`` of indices, a ``slice`` object, or ``None``.
        ``None`` means all columns.
    burn_in : int
        Number of initial samples to discard from the source step before applying the test.
    alpha : float
        Significance level for the test.

    Returns
    -------
    MCStep
        Step object to include in a :class:`MCPipeline`.
    """
    return _one_source_step(
        name,
        OpType.TEST,
        "jarque_bera",
        source=source,
        field=field,
        columns=column,
        burn_in=burn_in,
        kwargs={"alpha": alpha},
        n_retain=n_retain,
    )


def breusch_pagan_test_step(
    name: str,
    n_retain: int = -1,
    *,
    residuals_source: str,
    residuals_field: str,
    X_source: str,
    X_field: str,
    residual_col: ColumnSelector = None,
    X_columns: ColumnSelector = None,
    burn_in: int = 0,
    robust: bool = False,
    alpha: float = 0.05,
) -> MCStep:
    """TEST step to perform a Breusch-Pagan test for heteroskedasticity on the specified residuals and regressors.

    Parameters
    ----------
    name : str
        Step name, used to reference the step in later steps and results.
    residuals_source : str
        Source step name for the residuals.
    residuals_field : str
        Field name for the residuals in the source step.
    X_source : str
        Source step name for the regressors.
    X_field : str
        Field name for the regressors in the source step.
    n_retain : int
        Number of samples to retain. -1 means all, 0 means none.
    residual_col : ColumnSelector
        Column selector for the residuals in the source step. Can be a single column index.
    X_columns : ColumnSelector
        Columns of the regressors in the source field.
        Can be a single column index, a ``Sequence`` of indices, a ``slice`` object, or ``None``.
        ``None`` means all columns.
    burn_in : int
        Number of initial samples to discard from the source steps before applying the test.
    robust : bool
        Whether to use a robust version of the Breusch-Pagan test.
    alpha : float
        Significance level for the test.

    Returns
    -------
    MCStep
        Step object to include in a :class:`MCPipeline`.
    """
    return _two_source_test(
        name,
        "breusch_pagan",
        first_source=residuals_source,
        first_field=residuals_field,
        first_arg="residuals",
        first_columns=residual_col,
        second_source=X_source,
        second_field=X_field,
        second_arg="X",
        second_columns=X_columns,
        burn_in=burn_in,
        kwargs={"robust": robust, "alpha": alpha},
        n_retain=n_retain,
    )


def breusch_godfrey_test_step(
    name: str,
    n_retain: int = -1,
    *,
    residuals_source: str,
    residuals_field: str,
    X_source: str,
    X_field: str,
    residual_col: ColumnSelector = None,
    X_columns: ColumnSelector = None,
    burn_in: int = 0,
    lags: int = 1,
    alpha: float = 0.05,
) -> MCStep:
    """TEST step to perform a Breusch-Godfrey test for autocorrelation on the specified residuals and independent variables.

    Parameters
    ----------
    name : str
        Step name, used to reference the step in later steps and results.
    residuals_source : str
        Source step name for the residuals.
    residuals_field : str
        Field name for the residuals in the source step.
    X_source : str
        Source step name for the regressors.
    X_field : str
        Field name for the regressors in the source step.
    n_retain : int
        Number of samples to retain. -1 means all, 0 means none.
    residual_col : ColumnSelector
        Column selector for the residuals in the source step. Can be a single column index.
    X_columns : ColumnSelector
        Columns of the regressors in the source field.
        Can be a single column index, a ``Sequence`` of indices, a ``slice`` object, or ``None``.
        ``None`` means all columns.
    burn_in : int
        Number of initial samples to discard from the source steps before applying the test.
    lags : int
        Number of lags to include in the test. Must be a positive integer.
    alpha : float
        Significance level for the test.

    Returns
    -------
    MCStep
        Step object to include in a :class:`MCPipeline`.
    """
    return _two_source_test(
        name,
        "breusch_godfrey",
        first_source=residuals_source,
        first_field=residuals_field,
        first_arg="residuals",
        first_columns=residual_col,
        second_source=X_source,
        second_field=X_field,
        second_arg="X",
        second_columns=X_columns,
        burn_in=burn_in,
        kwargs={"lags": lags, "alpha": alpha},
        n_retain=n_retain,
    )


def cusum_test_step(
    name: str,
    n_retain: int = -1,
    *,
    y_source: str,
    y_field: str,
    X_source: str,
    X_field: str,
    y_column: ColumnSelector = None,
    X_columns: ColumnSelector = None,
    burn_in: int = 0,
    alpha: float = 0.05,
) -> MCStep:
    """TEST step to perform a CUSUM test on the specified dependent variable and regressors.

    Parameters
    ----------
    name : str
        Step name, used to reference the step in later steps and results.
    y_source : str
        Source step name for the dependent variable.
    y_field : str
        Field name for the dependent variable in the source step.
    X_source : str
        Source step name for the regressors.
    X_field : str
        Field name for the regressors in the source step.
    n_retain : int
        Number of samples to retain. -1 means all, 0 means none.
    y_column : ColumnSelector
        Column selector for the dependent variable in the source step. Can be a single column index.
    X_columns : ColumnSelector
        Columns of the regressors in the source field.
        Can be a single column index, a ``Sequence`` of indices, a ``slice`` object, or ``None``.
        ``None`` means all columns.
    burn_in : int
        Number of initial samples to discard from the source steps before applying the test.
    alpha : float
        Significance level for the test.

    Returns
    -------
    MCStep
        Step object to include in a :class:`MCPipeline`.
    """
    return _two_source_test(
        name,
        "cusum",
        first_source=y_source,
        first_field=y_field,
        first_arg="y",
        first_columns=y_column,
        second_source=X_source,
        second_field=X_field,
        second_arg="X",
        second_columns=X_columns,
        burn_in=burn_in,
        kwargs={"alpha": alpha},
        n_retain=n_retain,
    )


def cusumsq_test_step(
    name: str,
    n_retain: int = -1,
    *,
    y_source: str,
    y_field: str,
    X_source: str,
    X_field: str,
    y_column: ColumnSelector = None,
    X_columns: ColumnSelector = None,
    burn_in: int = 0,
    alpha: float = 0.05,
) -> MCStep:
    """TEST step to perform a CUSUM of squares test on the specified dependent variable and regressors.

    Parameters
    ----------
    name : str
        Step name, used to reference the step in later steps and results.
    y_source : str
        Source step name for the dependent variable.
    y_field : str
        Field name for the dependent variable in the source step.
    X_source : str
        Source step name for the regressors.
    X_field : str
        Field name for the regressors in the source step.
    n_retain : int
        Number of samples to retain. -1 means all, 0 means none.
    y_column : ColumnSelector
        Column selector for the dependent variable in the source step. Can be a single column index.
    X_columns : ColumnSelector
        Columns of the regressors in the source field.
        Can be a single column index, a ``Sequence`` of indices, a ``slice`` object, or ``None``.
        ``None`` means all columns.
    burn_in : int
        Number of initial samples to discard from the source steps before applying the test.
    alpha : float
        Significance level for the test.

    Returns
    -------
    MCStep
        Step object to include in a :class:`MCPipeline`.
    """
    return _two_source_test(
        name,
        "cusumsq",
        first_source=y_source,
        first_field=y_field,
        first_arg="y",
        first_columns=y_column,
        second_source=X_source,
        second_field=X_field,
        second_arg="X",
        second_columns=X_columns,
        burn_in=burn_in,
        kwargs={"alpha": alpha},
        n_retain=n_retain,
    )


def chow_test_step(
    name: str,
    n_retain: int = -1,
    *,
    y_source: str,
    y_field: str,
    X_source: str,
    X_field: str,
    y_column: ColumnSelector = None,
    X_columns: ColumnSelector = None,
    burn_in: int = 0,
    t_break: int = 10,
    alpha: float = 0.05,
) -> MCStep:
    """TEST step to perform a Chow test for structural breaks on the specified dependent variable and regressors.

    Parameters
    ----------
    name : str
        Step name, used to reference the step in later steps and results.
    y_source : str
        Source step name for the dependent variable.
    y_field : str
        Field name for the dependent variable in the source step.
    X_source : str
        Source step name for the regressors.
    X_field : str
        Field name for the regressors in the source step.
    n_retain : int
        Number of samples to retain. -1 means all, 0 means none.
    y_column : ColumnSelector
        Column selector for the dependent variable in the source step. Can be a single column index.
    X_columns : ColumnSelector
        Columns of the regressors in the source field.
        Can be a single column index, a ``Sequence`` of indices, a ``slice`` object, or ``None``.
        ``None`` means all columns.
    burn_in : int
        Number of initial samples to discard from the source steps before applying the test.
    t_break : int
        Index of the suspected structural break point in the sample. Must be a positive integer.
    alpha : float
        Significance level for the test.

    Returns
    -------
    MCStep
        Step object to include in a :class:`MCPipeline`.
    """
    return _two_source_test(
        name,
        "chow",
        first_source=y_source,
        first_field=y_field,
        first_arg="y",
        first_columns=y_column,
        second_source=X_source,
        second_field=X_field,
        second_arg="X",
        second_columns=X_columns,
        burn_in=burn_in,
        kwargs={"t_break": t_break, "alpha": alpha},
        n_retain=n_retain,
    )
