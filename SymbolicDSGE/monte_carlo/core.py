"""Monte Carlo pipeline construction, validation and execution."""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from .._ckernels.monte_carlo._status import MCStatus
from .._ckernels.monte_carlo._arenas import StepArenas
from .._ckernels.monte_carlo._runner import NativeRunResult, run
from .._diag_tests.result import MCTestResult
from ..core.solved_model import SolvedModel
from ..regression.result import MCRegressionResult
from ..filters.resolvers import FilterMode

from .allocation import (
    FieldLayout,
    _filter_mode,
    get_target_model,
    is_empty,
    resolve_output_specs,
)
from .defaults import DEFAULT_SIMULATION_OBSERVABLES
from .memory import MCMemoryProfiler, MCMemoryReport
from .native_lowering import LoweredMCRun, lower_native_run
from .spec import PipelineSpec
from .mc_constructs import (
    MCDataGenResult,
    MCEstimationResult,
    MCFilterResult,
    MCSmootherResult,
    MCFailure,
    MCPipelineResult,
    MCMeta,
    MCStep,
    OpType,
    failed_step_counts,
    report_mc_performance,
    report_mc_step_performance,
)

NDF = NDArray[np.float64]
NDI = NDArray[np.int64]

#: Characters a step name may not contain. A step name is written into bundle
#: member paths and prefixes its trace columns as ``{step}.{field}``, so path
#: separators and the column separator are spoken for.
_RESERVED_NAME_CHARS = frozenset(".:/\\")


def is_failed(native_run: NativeRunResult) -> bool:
    """Whether the native runner stopped with a non-success status."""
    return native_run.status != 0


class MCPipeline:
    """A Monte Carlo experiment represented as a pipeline; resolving to a Direct Acyclic Graph (DAG) of steps.

    Parameters
    ----------
    *steps : MCStep
        Per-replication step specifications. Must contain exactly one DATAGEN step
        and may contain any number of FILTER, TRANSFORM, TEST, and REGRESSION steps.

    Attributes
    ----------
    steps : tuple[MCStep, ...]
        The per-replication steps in resolved execution order.
    """

    def __init__(
        self,
        *steps: MCStep,
    ) -> None:
        _validate_steps(steps)
        ordered = _order_steps(steps)
        source_indices = _resolve_source_indices(ordered)

        self.steps = ordered
        self._source_indices = source_indices

    def run(
        self,
        models: Mapping[str, SolvedModel] | None = None,
        *,
        n_rep: int,
        fail_fast: bool = False,
        verbosity: int = 1,
        n_jobs: int | None = None,
        check_memory_availability: bool = True,
    ) -> MCPipelineResult:
        """Run a Monte carlo pipeine with the specified per-replication steps.

        Parameters
        ----------
        n_rep : int
            Total number of replications to run. Must be positive.
            Steps do not necessarily keep the data from all replications.
            Refer to documentation on the monte_carlo module to learn about specifying
            high-rep runs with controlled memory usage.
        reference : SolvedModel | None
            The primary model being tested against raw data or a DGP model.
        dgp : SolvedModel | None
            Model to use as the Data Generating Process (DGP) for simulation DATAGEN steps.
            A simulation step defaults to DGP as the target but it is possible to override it to
            use the reference model instead.
        fail_fast : bool
            Whether to raise an exception immediately when any step fails. Set it to ``False`` if you expect
            occasional failures and want to keep collecting results regardless.
        verbosity : int
            Reporting granularity of performance metrics.
            0: silent, 1: report aggregate run performance, 2: report per-step, per-worker performance.
        n_jobs : int | None
            joblib-style parallelism control.
            ``None`` (default) means to use all available cores. A positive integer limits the number of workers.
            -1 means to use all available cores minus one, leaving one core free for other tasks.
        check_memory_availability : bool
            Whether to check if a run and its retainment specifications fit in available memory and swap space.
            A run will warn if it exceeds physical memory, and raise a ``MemoryError`` if it exceeds all available memory (physical + swap).
            It's not recommended to disable this check. A raise will enumerate all steps' memory usage. Use the message to trim out steps that
            are not instrumental to your results.

        Returns
        -------
        MCPipelineResult
            Result object containing run metadata, retained outputs for all step types, and the record of failures collected during the run.
            Step result accessors:
            - :attr:`MCPipelineResult.datagen_outputs`
            - :attr:`MCPipelineResult.filter_outputs`
            - :attr:`MCPipelineResult.transform_outputs`
            - :attr:`MCPipelineResult.test_summaries`
            - :attr:`MCPipelineResult.regression_summaries`

        """
        if n_rep <= 0:
            raise ValueError("n_rep must be positive.")
        if verbosity not in (0, 1, 2):
            raise ValueError("verbosity must be 0, 1, or 2.")

        prep = lower_native_run(
            self,
            models=models,
            n_rep=n_rep,
            n_jobs=n_jobs,
            check_memory_availability=check_memory_availability,
        )
        native_res = run(
            prep.allocation,
            prep.steps,
            prep.input_bindings,
            fail_fast=fail_fast,
            profile_steps=verbosity == 2,
        )
        elapsed_s = native_res.wall_elapsed_s
        if fail_fast and is_failed(native_res):
            step_name = (
                self.steps[native_res.halt_step_idx].name
                if 0 <= native_res.halt_step_idx < len(self.steps)
                else "<runner>"
            )
            status = MCStatus(native_res.halt_status)
            raise RuntimeError(
                f"Monte Carlo run failed at replication "
                f"{native_res.halt_rep_idx}, step {step_name!r}, with status "
                f"{status.name} ({status.value}): {status.message}"
            )
        failures = _resolve_failures(prep)
        rr = native_res.retained_reps
        by_kind: dict[OpType, list[MCStep]] = {kind: [] for kind in OpType}
        for step in self.steps:
            by_kind[step.op_type].append(step)

        datagen_result = _compile_datagen(by_kind[OpType.DATAGEN], prep, n_rep, rr)
        test_summaries = _compile_tests(by_kind[OpType.TEST], prep, n_rep, rr)
        regression_summaries = _compile_regressions(
            by_kind[OpType.REGRESSION], prep, n_rep, rr
        )
        payload_columns = _resolve_payloads(by_kind[OpType.TRANSFORM], prep, rr)
        filter_outputs = _compile_filters(by_kind[OpType.FILTER], prep, n_rep, rr)
        smoother_outputs = _compile_smoothers(by_kind[OpType.SMOOTHER], prep, n_rep, rr)
        estimation_outputs = _compile_estimations(
            by_kind[OpType.ESTIMATION], prep, n_rep, rr
        )

        step_names = tuple(step.name for step in prep.steps)
        if verbosity == 2:
            if (
                native_res.step_elapsed_s_by_worker is None
                or native_res.step_counts_by_worker is None
                or native_res.step_failures_by_worker is None
            ):
                raise RuntimeError("Native step profiling was not collected.")
            step_elapsed_s = {
                name: float(elapsed)
                for name, elapsed in zip(
                    step_names,
                    native_res.step_elapsed_s_by_worker.sum(axis=0),
                    strict=True,
                )
            }
            step_counts = {
                name: int(count)
                for name, count in zip(
                    step_names,
                    native_res.step_counts_by_worker.sum(axis=0),
                    strict=True,
                )
            }
            step_failures = {
                name: int(count)
                for name, count in zip(
                    step_names,
                    native_res.step_failures_by_worker.sum(axis=0),
                    strict=True,
                )
            }
        else:
            step_elapsed_s = {}
            step_counts = {}
            step_failures = {}

        meta = MCMeta(
            n_rep=n_rep,
            n_retained_by_step={
                n: int(native_res.retained_reps[n].size) for n in step_names
            },
            elapsed_s=elapsed_s,
            step_elapsed_s=step_elapsed_s,
            step_counts=step_counts,
            step_failures=step_failures,
            failed_steps=failed_step_counts(failures),
        )
        result = MCPipelineResult(
            n_rep=n_rep,
            meta=meta,
            datagen_outputs=datagen_result,
            filter_outputs=filter_outputs,
            smoother_outputs=smoother_outputs,
            estimation_outputs=estimation_outputs,
            n_successful=int(
                np.count_nonzero((prep.allocation.step_status_by_rep == 0).all(axis=1))
            ),
            test_summaries=test_summaries,
            transform_outputs=payload_columns,
            failures=tuple(failures),
            regression_summaries=regression_summaries,
            run_config={
                "n_rep": int(n_rep),
                "fail_fast": bool(fail_fast),
                "verbosity": int(verbosity),
                "n_jobs": int(n_jobs) if n_jobs is not None else None,
                "check_memory_availability": bool(check_memory_availability),
            },
        )
        if verbosity == 1:
            report_mc_performance(meta)
        elif verbosity == 2:
            report_mc_step_performance(meta)
        return result

    def validate_memory_requirements(
        self,
        *,
        models: Mapping[str, SolvedModel] | None = None,
        n_rep: int,
        n_jobs: int | None = None,
    ) -> "MCMemoryReport":
        """Report what these run arguments would allocate, before running them.

        Takes the arguments :meth:`run` takes, since the buffer plan they size
        does not exist without them. Warns when the run spills past physical
        memory, which costs throughput and nothing else, and raises
        :class:`MemoryError` only when it does not fit with swap counted too.
        The breakdown is printed before the raise so the numbers land above the
        traceback rather than after it. The returned report carries that same
        breakdown, naming no step as the one to shrink: which traces are worth
        their memory is not a question the step graph can answer.
        """
        plan = resolve_output_specs(self.steps, self._source_indices, models)
        return MCMemoryProfiler(
            plan,
            self.steps,
            models=models,
            n_rep=n_rep,
            n_jobs=n_jobs,
        ).validate()

    def to_spec(self) -> PipelineSpec:
        return PipelineSpec(
            steps=[s.to_spec() for s in self.steps],
        )

    @classmethod
    def from_spec(cls, spec: PipelineSpec) -> "MCPipeline":
        return cls(*[MCStep.from_spec(s) for s in spec.steps])


def _order_steps(
    steps: Sequence[MCStep],
) -> tuple[MCStep, ...]:
    """Kahn-walk the steps to sort them in source dependecy order."""
    names = {step.name for step in steps}
    remaining = list(steps)
    ordered: list[MCStep] = []
    placed: set[str] = set()
    while remaining:
        progress = False
        next_remaining: list[MCStep] = []
        for step in remaining:
            deps = {
                selector.source_step
                for selector in step.source_args
                if selector.source_step in names
            }
            if deps <= placed:
                ordered.append(step)
                placed.add(step.name)
                progress = True
            else:
                next_remaining.append(step)
        if not progress:
            stuck = [step.name for step in next_remaining]
            raise ValueError(f"Step source dependency cycle among {stuck}.")
        remaining = next_remaining
    return tuple(ordered)


def _validate_steps(steps: Sequence[MCStep]) -> None:
    if not steps:
        raise ValueError("MCPipeline requires at least one per-replication step.")
    names = [step.name for step in steps]
    if len(set(names)) != len(names):
        raise ValueError("MCPipeline step names must be unique.")
    for name in names:
        bad = sorted(set(name) & _RESERVED_NAME_CHARS)
        if bad:
            raise ValueError(
                f"MCPipeline step name {name!r} uses reserved characters "
                f"{''.join(bad)!r}. A step name becomes a bundle member path "
                f"and a trace column qualifier, which reserve them."
            )


def _resolve_source_indices(
    steps: tuple[MCStep, ...],
) -> tuple[tuple[int, ...], ...]:
    index_by_name = {step.name: index for index, step in enumerate(steps)}

    resolved: list[tuple[int, ...]] = []
    for step_index, step in enumerate(steps):
        step_indices: list[int] = []
        for selector in step.source_args:
            source_name = selector.source_step
            source_idx = index_by_name.get(source_name)
            if source_idx is None:
                raise ValueError(
                    f"Step {step.name!r} depends on unknown producer {source_name!r}."
                )
            producer_step = steps[source_idx]
            if source_idx >= step_index:
                raise ValueError(
                    f"Step {step.name!r} depends on {producer_step.name!r}, which does not "
                    "appear earlier in the pipeline."
                )
            step_indices.append(source_idx)
        resolved.append(tuple(step_indices))
    return tuple(resolved)


def _compile_tests(
    test_steps: Sequence[MCStep],
    lowered: LoweredMCRun,
    n_rep: int,
    retained_reps: dict[str, NDI],
) -> dict[str, MCTestResult]:
    summaries: dict[str, MCTestResult] = {}
    arenas = lowered.allocation.steps
    metas = lowered.test_result_specs

    for step in test_steps:
        name = step.name
        layout = lowered.plan[name].out_fields
        arena = arenas[name]
        spec = metas[name]
        rr = retained_reps[step.name]
        n_retained = int(rr.size)

        status = arena.int_retained[:, layout["status"].offset]
        statistic = _read_float_field(arena, layout, "statistic", n_retained)

        summaries[name] = MCTestResult(
            test_name=spec.name,
            dist=spec.dist,
            df=spec.df,
            pval_method=spec.pval_method,
            alpha=spec.alpha,
            statistic_trace=statistic,
            n_retained=n_retained,
            n_rep=n_rep,
            retained_reps=rr,
            _raw_status=status,
        )
    return summaries


def _datagen_names(
    step: MCStep, models: Mapping[str, SolvedModel] | None
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """The variable, shock and observable names of one datagen's columns."""
    if step.step_type == "raw_model_data":
        return (
            tuple(step.kwargs.get("state_names") or ()),
            tuple(step.kwargs.get("shock_names") or ()),
            tuple(step.kwargs.get("observable_names") or ()),
        )
    if step.step_type != "simulation":
        raise NotImplementedError(
            f"Result semantics are not resolved for datagen step type "
            f"{step.step_type!r}."
        )
    model = get_target_model(step, models)
    comp = model.compiled
    return (
        tuple(comp.var_names),
        tuple(comp.shock_names),
        (
            tuple(comp.observable_names)
            if step.kwargs.get("observables", DEFAULT_SIMULATION_OBSERVABLES)
            else ()
        ),
    )


def _compile_datagen(
    datagen_steps: Sequence[MCStep],
    lowered: LoweredMCRun,
    n_rep: int,
    retained_reps: dict[str, NDI],
) -> dict[str, MCDataGenResult]:
    """Read each datagen step's retained fields out of its arena."""
    results: dict[str, MCDataGenResult] = {}
    for step in datagen_steps:
        layout = lowered.plan[step.name].out_fields
        arena = lowered.allocation.steps[step.name]
        rr = retained_reps[step.name]
        n_retained = int(rr.size)

        def read(field: str, width: int) -> NDF:
            if not _has_field(layout, field):
                return np.full((n_retained, T, width), np.nan)
            return _read_float_field(arena, layout, field, n_retained)

        # Every field shares its leading axis, so any one of them dates the run.
        T = next(
            (
                entry.shape[0]
                for name, entry in layout.items()
                if entry.dtype == np.float64 and _has_field(layout, name)
            ),
            0,
        )
        var_names, shock_names, observable_names = _datagen_names(step, lowered.models)

        results[step.name] = MCDataGenResult(
            n_rep=n_rep,
            n_retained=n_retained,
            retained_reps=rr,
            var_names=var_names,
            X=read("states", len(var_names)),
            shock_names=shock_names,
            eps=read("shocks", len(shock_names)),
            observable_names=observable_names,
            y=read("observables", len(observable_names)),
        )

    return results


def _build_filter_result(
    step: MCStep,
    arena: StepArenas,
    layout: Mapping[str, FieldLayout],
    n_rep: int,
    retained_reps: dict[str, NDI],
) -> MCFilterResult:
    mode = _filter_mode(step)
    rr = retained_reps[step.name]
    n_retained = int(rr.size)

    x_pred = _read_float_field(arena, layout, "x_pred", n_retained)
    x_filt = _read_float_field(arena, layout, "x_filt", n_retained)
    y_pred = _read_float_field(arena, layout, "y_pred", n_retained)
    y_filt = _read_float_field(arena, layout, "y_filt", n_retained)

    P_pred = _read_float_field(arena, layout, "P_pred", n_retained)
    P_filt = _read_float_field(arena, layout, "P_filt", n_retained)

    S = _read_float_field(arena, layout, "S", n_retained)
    eps_hat = _read_float_field(arena, layout, "eps_hat", n_retained)

    innov = _read_float_field(arena, layout, "innov", n_retained)
    std_innov = _read_float_field(arena, layout, "std_innov", n_retained)

    loglik = _read_float_field(arena, layout, "loglik", n_retained)

    if mode == "unscented":
        x1_pred = _read_float_field(arena, layout, "x1_pred", n_retained)
        x2_pred = _read_float_field(arena, layout, "x2_pred", n_retained)
        x1_filt = _read_float_field(arena, layout, "x1_filt", n_retained)
        x2_filt = _read_float_field(arena, layout, "x2_filt", n_retained)
    else:
        x1_pred = None
        x2_pred = None
        x1_filt = None
        x2_filt = None

    return MCFilterResult(
        n_rep=n_rep,
        n_retained=n_retained,
        retained_reps=rr,
        mode=FilterMode(mode),
        x_pred=x_pred,
        x_filt=x_filt,
        y_pred=y_pred,
        y_filt=y_filt,
        P_pred=P_pred,
        P_filt=P_filt,
        S=S,
        innov=innov,
        std_innov=std_innov,
        loglik=loglik,
        eps_hat=eps_hat,
        _x1_pred=x1_pred,
        _x2_pred=x2_pred,
        _x1_filt=x1_filt,
        _x2_filt=x2_filt,
    )


def _compile_filters(
    filter_steps: Sequence[MCStep],
    lowered: LoweredMCRun,
    n_rep: int,
    retained_reps: dict[str, NDI],
) -> dict[str, MCFilterResult]:
    """Read each filter step's retained fields out of its arena."""
    summaries: dict[str, MCFilterResult] = {}
    arenas = lowered.allocation.steps

    for step in filter_steps:
        name = step.name
        layout = lowered.plan[name].out_fields
        arena = arenas[name]
        summaries[name] = _build_filter_result(
            step, arena, layout, n_rep, retained_reps
        )
    return summaries


def _compile_smoothers(
    smoother_steps: Sequence[MCStep],
    lowered: LoweredMCRun,
    n_rep: int,
    retained_reps: dict[str, NDI],
) -> dict[str, MCSmootherResult]:
    """Read each smoother step's retained fields out of its arena."""
    summaries: dict[str, MCSmootherResult] = {}
    arenas = lowered.allocation.steps

    for step in smoother_steps:
        name = step.name
        mode = _filter_mode(step)
        layout = lowered.plan[name].out_fields
        arena = arenas[name]
        fwd_res = _build_filter_result(step, arena, layout, n_rep, retained_reps)
        n_retained = fwd_res.n_retained
        x_smooth = _read_float_field(arena, layout, "x_smooth", n_retained)
        P_smooth = _read_float_field(arena, layout, "P_smooth", n_retained)
        eps_smooth = _read_float_field(arena, layout, "eps_smooth", n_retained)
        if mode == "unscented":
            x1_smooth = _read_float_field(arena, layout, "x1_smooth", n_retained)
            x2_smooth = _read_float_field(arena, layout, "x2_smooth", n_retained)
        else:
            x1_smooth = None
            x2_smooth = None

        summaries[name] = MCSmootherResult(
            filter_result=fwd_res,
            x_smooth=x_smooth,
            P_smooth=P_smooth,
            eps_smooth=eps_smooth,
            _x1_smooth=x1_smooth,
            _x2_smooth=x2_smooth,
        )
    return summaries


def _resolve_payloads(
    transform_steps: Sequence[MCStep],
    lowered: LoweredMCRun,
    retained_reps: dict[str, NDI],
) -> dict[str, NDF]:
    payloads: dict[str, NDF] = {}
    arenas = lowered.allocation.steps
    for step in transform_steps:
        name = step.name
        layout = lowered.plan[name].out_fields
        arena = arenas[name]
        payloads[name] = _read_float_field(
            arena, layout, "payload", int(retained_reps[name].size)
        )
    return payloads


def _compile_regressions(
    regression_steps: Sequence[MCStep],
    lowered: LoweredMCRun,
    n_rep: int,
    retained_reps: dict[str, NDI],
) -> dict[str, MCRegressionResult]:
    summaries: dict[str, MCRegressionResult] = {}
    arenas = lowered.allocation.steps
    metas = lowered.regression_result_specs

    for step in regression_steps:
        name = step.name
        layout = lowered.plan[name].out_fields
        arena = arenas[name]
        spec = metas[name]
        rr = retained_reps[step.name]
        n_retained = int(rr.size)

        status = arena.int_retained[:, layout["status"].offset]
        coef_trace = _read_float_field(arena, layout, "coef", n_retained)
        ssr_trace = _read_float_field(arena, layout, "ssr", n_retained)
        sst_trace = _read_float_field(arena, layout, "sst", n_retained)

        if not is_empty(layout["se"]):
            se_trace = _read_float_field(arena, layout, "se", n_retained)
        else:
            se_trace = None

        summaries[name] = MCRegressionResult(
            kind=spec.kind,
            variables=spec.variables,
            coef_trace=coef_trace,
            ssr_trace=ssr_trace,
            sst_trace=sst_trace,
            _se_trace=se_trace,
            n_retained=n_retained,
            retained_reps=rr,
            n_rep=n_rep,
            n=spec.n,
            k=spec.k,
            _raw_status=status,
        )
    return summaries


def _compile_estimations(
    estimation_steps: Sequence[MCStep],
    lowered: LoweredMCRun,
    n_rep: int,
    retained_reps: dict[str, NDI],
) -> dict[str, MCEstimationResult]:
    summaries: dict[str, MCEstimationResult] = {}
    arenas = lowered.allocation.steps
    metas = lowered.estimation_result_metas

    for step in estimation_steps:
        name = step.name
        layout = lowered.plan[name].out_fields
        arena = arenas[name]
        meta = metas[name]
        rr = retained_reps[step.name]
        n_retained = int(rr.size)
        ints = arena.int_retained

        summaries[name] = MCEstimationResult(
            n_rep=n_rep,
            n_retained=n_retained,
            retained_reps=rr,
            kind=meta["kind"],
            param_names=meta["param_names"],
            theta=_read_float_field(arena, layout, "params", n_retained),
            vcov=_read_float_field(arena, layout, "vcov", n_retained),
            logpost=_read_float_field(arena, layout, "logpost", n_retained),
            logprior=_read_float_field(arena, layout, "logprior", n_retained),
            nfev=ints[:, layout["nfev"].offset],
            nit=ints[:, layout["nit"].offset],
            bk_violations=ints[:, layout["bk_violations"].offset],
            _raw_status=ints[:, layout["status"].offset],
            _raw_cov_status=ints[:, layout["cov_status"].offset],
            _optimizer_config=meta["optimizer_config"],
        )
    return summaries


def _resolve_failures(lowered: LoweredMCRun) -> list[MCFailure]:
    """Project native per-replication runner failures onto public failures.

    The runner records one status per step per replication, so a replication
    reports every step that did not produce output rather than only the first.
    A step the runner declined for reading from a failed source records
    ``MC_NOT_RUN``, which distinguishes a casualty from the failure that
    originated it.

    The record covers every replication, including those the plan did not
    retain, whose statuses reach nowhere else.
    """
    statuses = lowered.allocation.step_status_by_rep
    step_names = [step.name for step in lowered.steps]
    failures: list[MCFailure] = []

    for rep_idx, row in enumerate(statuses):
        failed = {
            name: MCStatus(status)
            for name, status in zip(step_names, row, strict=True)
            if status != 0
        }
        if not failed:
            continue
        failures.append(MCFailure(rep_idx=rep_idx, failures=failed))
    return failures


def _has_field(layout: Mapping[str, FieldLayout], field: str) -> bool:
    """Whether a step's layout reserved a non-empty buffer for a field."""
    entry = layout.get(field)
    return entry is not None and not is_empty(entry)


def _read_float_field(
    arena: StepArenas,
    layout: Mapping[str, FieldLayout],
    field: str,
    n_retained: int,
) -> NDF:
    """One retained float field, shaped ``(n_retained, *entry.shape)``.

    The arena lane is flat, so the field's planned shape is what restores its
    axes. A scalar field lands as ``(n_retained,)``. The lane is sized for every
    planned row, and the run fills only the first ``n_retained``.
    """
    entry = layout[field]
    flat = arena.float_retained[
        :n_retained, entry.offset : entry.offset + entry.flat_count
    ]
    return flat.reshape(n_retained, *entry.shape)
