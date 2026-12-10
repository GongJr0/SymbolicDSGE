"""Native estimation step lowering."""

from __future__ import annotations

from typing import Mapping, cast

from ..._ckernels.monte_carlo import _offsets as o
from ..._ckernels.monte_carlo._runner import NativeStep, estimation_step
from ...core.solved_model import SolvedModel
from ...estimation import backend as b, resolvers as r
from ...estimation.optimizers import Optimizer
from ..spec import MCEstimationResultMeta
from ..allocation import (
    BufferPlan,
    _estimation_layout_args,
    _estimation_setup,
    get_target_model,
)
from ..mc_constructs import MCStep
from .filters import _filter_observable_names, _filter_source_columns, _filter_y_binding
from .utils import FloatInputBinding, _source_binding


def lower_estimation_step(
    step: MCStep,
    source_indices: tuple[int, ...],
    steps: tuple[MCStep, ...],
    plan: BufferPlan,
    models: Mapping[str, SolvedModel] | None,
) -> tuple[NativeStep, tuple[FloatInputBinding, ...]]:
    """Compile an MLE or MAP whose observations are staged per replication.

    The observations are the only input the runner copies in. Everything else
    the objective reads lives in the step's template.
    """
    if len(source_indices) != 1 or len(step.source_args) != 1:
        raise ValueError(f"Step {step.name!r} must have one source argument.")
    source_names, _ = _filter_observable_names(step, models)
    source_binding = _source_binding(
        source_indices[0],
        steps,
        plan,
        step.source_args[0],
        target_offset=0,
        target_row_stride=len(source_names),
    )
    T = source_binding.n_rows
    model = get_target_model(step, models)
    setup = _estimation_setup(step, model, T)
    priors, prepared, param_index, matrix_blocks = setup

    n_obs = len(prepared.observables)
    offsets = o.estimation_offsets(
        **_estimation_layout_args(step, model, setup, T, n_obs)
    )
    y_binding = _filter_y_binding(
        source_binding,
        source_binding.columns[
            _filter_source_columns(source_names, tuple(prepared.observables))
        ],
        offsets.foffset[0],
        n_obs,
    )
    param_names = list(param_index)
    dto, theta0, lo, hi = b.estim_context(
        config=model.config,
        compiled=model.compiled,
        prepared=prepared,
        param_names=param_names,
        param_index=param_index,
        matrix_blocks=matrix_blocks,
        priors=priors,
        ss_seed=step.kwargs["ss_seed"],
        R_override=step.kwargs["R"],
        theta0=step.kwargs["theta0"],
        bounds=step.kwargs["bounds"],
    )
    native = estimation_step(
        step.name,
        dto,
        theta0,
        lo,
        hi,
        step.step_type == "map",
        Optimizer.from_spec(step.kwargs["optimizer"]),
        step.kwargs["cov_fd_step_scale"],
        step.kwargs["cov_fd_absolute_floor"],
        param_names,
    )
    return native, (y_binding,)


def estimation_result_meta(
    step: MCStep,
    native: NativeStep,
    n_rep: int,
    n_retained: int,
) -> MCEstimationResultMeta:
    """Result metadata for an estimation step, all of it resolved before the run."""
    theta0 = step.kwargs["theta0"]
    return MCEstimationResultMeta(
        kind=cast(str, step.step_type),
        param_names=list(cast(tuple[str, ...], native.param_names)),
        optimizer_config={
            "theta0": dict(theta0) if theta0 is not None else None,
            "bounds": r.serialize_bounds(step.kwargs["bounds"]),
            "optimizer": step.kwargs["optimizer"],
            "cov": True,
            "cov_fd_step_scale": step.kwargs["cov_fd_step_scale"],
            "cov_fd_absolute_floor": step.kwargs["cov_fd_absolute_floor"],
        },
        n_retained=n_retained,
        n_rep=n_rep,
    )
