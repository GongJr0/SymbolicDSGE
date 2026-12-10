"""Reconstruct in-code objects from a ``.sdsge`` bundle.

:func:`load_bundle` opens a bundle and rebuilds what it carries: the
:class:`SolvedModel`(s) (re-parsed and re-solved from the stored YAML using the
recorded compile/solve options), the estimation artifacts, the Monte-Carlo
pipeline/result, and the simulation prefill. The read counterpart to
:class:`SymbolicDSGE.bundle.builder.BundleBuilder`.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypedDict, cast

import numpy as np
from numpy.typing import NDArray

from SymbolicDSGE import estimation
from SymbolicDSGE.core.shock.spec import deserialize_shocks

from ..core.model_parser import ModelParser
from ..core.solved_model import SolvedModel
from ..core.solver import solve_model
from ..core.shock import Shock, ShockPath
from ..filters.resolvers import FilterMode
from ..estimation.estimator import Estimator
from ..estimation.results import MCMCResult, MLEResult, MAPResult
from ..estimation.spec import (
    EstimatorParams,
    EstimatorSpec,
    MLEResultSpec,
    MAPResultSpec,
    MCMCResultMeta,
    MCMCResultSpec,
)
from .._diag_tests.result import MCTestResult
from ..regression.result import MCRegressionResult
from ..monte_carlo.spec import (
    MCFilterResultMeta,
    MCEstimationResultMeta,
    MCRegressionResultMeta,
    MCRegressionResultSpec,
    MCTestResultMeta,
    MCTestResultSpec,
    PipelineMeta,
    PipelineSpec,
    StepMeta,
    StepSpec,
)
from ..monte_carlo.mc_constructs import (
    MCDataGenResult,
    MCEstimationResult,
    MCFailure,
    MCFilterResult,
    MCMeta,
    MCPipelineResult,
    MCSmootherResult,
    failed_step_counts,
)
from .container import BundleArchive
from .manifest import Manifest, Member, SimSpec
from .parquet import collapse_columns, columns_from_parquet, csv_to_columns

if TYPE_CHECKING:
    from ..monte_carlo.core import MCPipeline

NDF = NDArray[np.float64]
NDI = NDArray[np.int64]


class SimulationPrefill(TypedDict):
    """Argument set for :meth:`SolvedModel.sim`.

    Attributes
    ----------
    T : int
        Periods to simulate.
    shocks : Mapping[str | Sequence[str], Shock | NDF] | Sequence[Shock | ShockPath] | None
        Shock specification for the simulation.
    shock_scale : float
        Scaling factor to apply to shocks, independent of their distribution.
        Shocks are multiplied by this factor after they are drawn.
    x0 : Mapping[str, float] | Sequence[float] | NDF | None
        Initial state for the simulation.
    observables : bool
        Whether to include the observables in the simulation output.
        Defaults to false.

    Notes
    -----
    See `SolvedModel.sim` for details on each simulation parameter. All parameters
    except the model name and `as_parquet` behave exactly as they would in a live simulation call.

    """

    T: int
    x0: Mapping[str, float] | list[float] | np.ndarray | None
    observables: bool
    shock_scale: float
    shocks: list[Shock | ShockPath] | None


@dataclass
class LoadedEstimation:
    """Estimation artifacts recovered from a bundle.

    ``estimator`` is the bundled :class:`Estimator` instance.
    ``result``, if present, is the run result bundled with the estimator.
    """

    estimator: Estimator
    result: MLEResult | MAPResult | MCMCResult | None = None


@dataclass
class LoadedMC:
    """Monte-Carlo pipeline + (optional) run result recovered from a bundle.

    ``pipeline`` is the live, runnable :class:`MCPipeline`, rebuilt eagerly at
    load with its bulk side-channels reattached.

    ``result`` is the run the bundle recorded, rebuilt as the same
    :class:`MCPipelineResult` the run returned, or ``None`` when the bundle
    carries a pipeline alone.
    """

    pipeline: MCPipeline
    result: MCPipelineResult | None = None


@dataclass
class LoadedBundle:
    """Everything reconstructed from a ``.sdsge`` bundle."""

    manifest: Manifest
    models: Mapping[str, SolvedModel] | None = None
    estimation: LoadedEstimation | None = None
    mc: LoadedMC | None = None
    #: ``SolvedModel.sim`` keywords per model, ready to unpack into a run.
    simulation: dict[str, SimulationPrefill] | None = None


def load_bundle(path: str | Path) -> LoadedBundle:
    """Open a ``.sdsge`` bundle and rebuild its in-code objects."""
    archive = BundleArchive.open(path)
    manifest = archive.manifest
    models = _load_models(archive, manifest)
    paths = _load_shock_pool(archive, manifest, "shock_path")
    tables = _load_shock_pool(archive, manifest, "shock_table")
    return LoadedBundle(
        manifest=manifest,
        models=models,
        estimation=_load_estimation(archive, manifest, models),
        mc=_load_mc(archive, manifest, paths, tables),
        simulation=_load_simulation(archive, manifest, paths, tables),
    )


def _load_models(
    archive: BundleArchive, manifest: Manifest
) -> Mapping[str, SolvedModel] | None:
    models = manifest.members_by_kind("model_config")
    if not models:
        return None

    out: dict[str, SolvedModel] = {}
    for member in models:
        if not member.model_name:
            raise ValueError(
                f"Bundle member {member.path!r} is a model_config but has no "
                "model_name; cannot load it."
            )
        parser = ModelParser.from_string(archive.read_text(member.path), member.path)
        model = parser.get()
        solve_kwargs = dict(member.options.get("solve_kwargs", {}))
        out[member.model_name] = solve_model(model, **solve_kwargs)
    return out


def _load_shock_pool(
    archive: BundleArchive, manifest: Manifest, kind: str
) -> dict[str, NDF]:
    """One pool of shock arrays, keyed by the content id it is stored under.

    Read whole rather than per consumer: a pool belongs to the bundle, so a
    prefill and a Monte-Carlo step over one table read it once between them.
    """
    return {
        str(member.options["name"]): _load_columns(archive, member)["value"]
        for member in manifest.members_by_kind(kind)
    }


def _load_simulation(
    archive: BundleArchive,
    manifest: Manifest,
    paths: Mapping[str, NDF],
    tables: Mapping[str, NDF],
) -> dict[str, SimulationPrefill] | None:
    """Each model's prefill as the ``sim`` keywords it replays through.

    A stored :class:`SimSpec` references its shock arrays by content id. The
    pools stop here and are not carried any further, so what a caller receives
    stands on its own and ``model.sim(**loaded.simulation[name])`` is the whole
    of replaying one.
    """
    members = manifest.members_by_kind("simulation")
    if not members:
        return None
    stored = cast(dict[str, SimSpec], json.loads(archive.read_text(members[0].path)))
    return {
        name: SimulationPrefill(
            T=int(spec["T"]),
            x0=spec["x0"],
            observables=bool(spec["observables"]),
            shock_scale=float(spec["shock_scale"]),
            shocks=(
                deserialize_shocks(spec["shocks"], paths, tables)
                if spec["shocks"]
                else None
            ),
        )
        for name, spec in stored.items()
    }


def _load_columns(archive: BundleArchive, member: Member) -> dict[str, NDArray[Any]]:
    """Format-agnostic column read: dispatch on ``member.format`` (#142).

    Both branches land on arrays. Parquet reads its columns as typed buffers;
    CSV parses cells and is normalized here, so a caller sees one shape whatever
    the member was written as.
    """
    raw = archive.read(member.path)
    if member.format == "parquet":
        return columns_from_parquet(raw)
    if member.format == "csv":
        return {
            name: _csv_column(values) for name, values in csv_to_columns(raw).items()
        }
    raise ValueError(
        f"Cannot load member {member.path!r} as columns: format "
        f"{member.format!r} is neither 'parquet' nor 'csv'."
    )


def _csv_column(values: list[Any]) -> NDArray[Any]:
    """One parsed CSV column as an array, empty cells becoming NaN.

    ``csv_to_columns`` types a column by what parses, so a numeric one arrives
    as numbers with ``None`` where a cell was empty. An all-integer column with
    no gaps stays integral, since that is what a status or rep-index column is;
    a gap forces floats, which is the only type that can carry one.
    """
    present = [value for value in values if value is not None]
    if any(not isinstance(value, (int, float)) for value in present):
        return np.asarray(values)
    if len(present) == len(values) and all(
        isinstance(value, int) and not isinstance(value, bool) for value in present
    ):
        return np.asarray(values, dtype=np.int64)
    return np.asarray(
        [np.nan if value is None else value for value in values], dtype=np.float64
    )


def _stack_observed(
    cols: Mapping[str, NDArray[Any]], member: Member
) -> list[list[float]]:
    """Reconstruct the observed ``(n, k)`` matrix from CSV or Parquet columns.

    Handles both the mechanical ``y.{j}`` layout (Parquet path and CSV without
    ``observable_names``) and the semantic-header CSV layout (columns named by
    ``Member.columns``).
    """
    collapsed = collapse_columns(cols)
    y = collapsed.get("y")
    if isinstance(y, np.ndarray) and y.ndim == 2:
        return cast(list[list[float]], y.tolist())
    if member.columns:
        return cast(
            list[list[float]],
            np.column_stack(
                [np.asarray(cols[name], dtype=np.float64) for name in member.columns]
            ).tolist(),
        )
    raise ValueError(
        f"Cannot reconstruct observed matrix from {member.path!r}: no 'y.*' "
        f"columns and no Member.columns metadata to stack semantic headers."
    )


def _load_estimation(
    archive: BundleArchive, manifest: Manifest, models: Mapping[str, SolvedModel] | None
) -> LoadedEstimation | None:
    param_members = manifest.members_by_kind("estimation_spec")
    if not param_members:
        return None
    model_name = param_members[0].model_name
    if model_name is None:
        model_name = "reference"
    if (models is None) or (model_name not in models):
        raise ValueError(
            "Bundle carries an estimation section but the model associated with it "
            f"({model_name!r}) is not present in the bundle's models."
        )
    model = models[model_name]
    data_members = manifest.members_by_kind("estimation_data")
    if not data_members:
        raise ValueError(
            "Bundle carries an estimation section but no 'estimation_data' member; "
            "an estimator is not defined without the data it conditions on."
        )

    params = cast(EstimatorParams, json.loads(archive.read_text(param_members[0].path)))
    y = _stack_observed(_load_columns(archive, data_members[0]), data_members[0])
    spec = EstimatorSpec(y=y, params=params)
    estimator = Estimator.from_spec(spec, config=model.config, compiled=model.compiled)
    # Load the posterior first: the MCMC result is rebuilt from metadata + these
    # traces (the optimization result needs no traces).
    posterior: dict[str, NDArray[Any]] | None = None
    trace_members = manifest.members_by_kind("estimation_trace")
    if trace_members:
        posterior = collapse_columns(_load_columns(archive, trace_members[0]))

    result: MLEResult | MAPResult | MCMCResult | None = None
    result_members = manifest.members_by_kind("estimation_result")
    if result_members:
        payload = json.loads(archive.read_text(result_members[0].path))
        data = payload["data"]
        if (typ := payload.get("type")) == "mcmc":
            result = _rebuild_mcmc_result(data, posterior)
        elif typ == "mle":
            result = MLEResult.from_spec(cast(MLEResultSpec, data))
        elif typ == "map":
            result = MAPResult.from_spec(cast(MAPResultSpec, data))

    return LoadedEstimation(estimator=estimator, result=result)


def _rebuild_mcmc_result(
    data: dict[str, Any], posterior: dict[str, NDArray[Any]] | None
) -> MCMCResult:
    """Recombine MCMC metadata with its posterior traces into a live result.

    The Meta/trace split is the designed inverse (see ``MCMCResultMeta``): the
    scalar metadata rides the JSON member, the ``samples``/``logpost`` columns
    ride the parquet trace member.
    """
    meta = cast(MCMCResultMeta, data)
    if (
        posterior is None
        or "samples" not in posterior
        or "logpost" not in posterior
        or "logjac" not in posterior
    ):
        raise ValueError(
            "MCMC bundle result requires an 'estimation_trace' member carrying "
            "'samples', 'logpost', and 'logjac' columns."
        )
    spec = MCMCResultSpec(
        samples=posterior["samples"].tolist(),
        logpost_trace=posterior["logpost"].tolist(),
        logjac_trace=posterior["logjac"].tolist(),
        meta=meta,
    )
    return MCMCResult.from_spec(spec)


def _load_mc(
    archive: BundleArchive,
    manifest: Manifest,
    paths: Mapping[str, NDF],
    tables: Mapping[str, NDF],
) -> LoadedMC | None:
    """Rebuild the pipeline a bundle recorded, side-channels reattached.

    The spec member holds the steps as data; the arrays and callables each step
    lifted out of itself ride their own members, keyed by step name. Pairing the
    three is all this does, since a step knows how to rebuild itself from them.
    """
    pipeline_members = manifest.members_by_kind("mc_pipeline")
    if not pipeline_members:
        return None
    from ..monte_carlo.core import MCPipeline

    doc = cast(PipelineMeta, json.loads(archive.read_text(pipeline_members[0].path)))
    arrays = _mc_step_arrays(archive, manifest)
    funcs = _mc_step_funcs(archive, manifest)

    def step_spec(meta: StepMeta) -> StepSpec:
        name = meta["name"]
        shocks = meta["kwargs"].get("shocks")
        # `raw_model_data` carries bulk arrays under the same kwarg name, so the
        # step kind selects here rather than the key.
        if meta["step_type"] == "simulation" and shocks:
            meta["kwargs"]["shocks"] = deserialize_shocks(shocks, paths, tables)
        return StepSpec(meta=meta, func=funcs.get(name), arrays=arrays.get(name, {}))

    spec = PipelineSpec(
        steps=[step_spec(meta) for meta in doc["steps"]],
    )
    result = _load_mc_result(archive, manifest)
    return LoadedMC(pipeline=MCPipeline.from_spec(spec), result=result)


def _mc_json(archive: BundleArchive, manifest: Manifest, kind: str) -> dict[str, Any]:
    """One JSON member's object, or ``{}`` when the kind is absent.

    A step kind with no steps writes no member, so absence is emptiness.
    """
    members = manifest.members_by_kind(kind)
    if not members:
        return {}
    return cast(dict[str, Any], json.loads(archive.read_text(members[0].path)))


def _mc_block(
    archive: BundleArchive, manifest: Manifest, kind: str
) -> dict[str, NDArray[Any]]:
    """One shared column block's raw columns, keyed ``{step}.{field}[.{idx}]``."""
    members = manifest.members_by_kind(kind)
    if not members:
        return {}
    return _load_columns(archive, members[0])


def _mc_array_columns(
    archive: BundleArchive, manifest: Manifest, kind: str
) -> dict[tuple[str, str], dict[str, NDArray[Any]]]:
    """Each one-array member's raw columns, keyed by its ``(name, field)``."""
    return {
        (str(member.options["name"]), str(member.options["field"])): _load_columns(
            archive, member
        )
        for member in manifest.members_by_kind(kind)
    }


def _float_trace(cols: Mapping[str, NDArray[Any]], key: str, rows: int) -> NDF:
    """One float column, or a NaN column of ``rows`` when the encoder dropped it.

    A float column that is null in every row carries no values, so Parquet drops
    it. The author saw NaNs there and so does the reader.
    """
    values = cols.get(key)
    if values is None:
        return np.full(rows, np.nan)
    return np.asarray(values, dtype=np.float64)[:rows]


def _int_trace(cols: Mapping[str, NDArray[Any]], key: str, rows: int) -> NDI:
    """One integer column. Integers are never null, so absence is corruption.

    Except at zero rows: a step that retained nothing has no values to write, so
    the writer emits no member for it and absence is what the run recorded.
    """
    if rows == 0:
        return np.empty((0,), dtype=np.int64)
    return np.asarray(cols[key], dtype=np.int64)[:rows]


def _float_matrix(
    cols: Mapping[str, NDArray[Any]], key: str, rows: int, width: int
) -> NDF:
    """A 2-D float trace from its ``{key}.{j}`` columns, NaN-filling dropped ones."""
    if width == 0:
        return np.empty((rows, 0), dtype=np.float64)
    return np.column_stack(
        [_float_trace(cols, f"{key}.{j}", rows) for j in range(width)]
    )


def _mc_array(
    cols: Mapping[str, NDArray[Any]], key: str, shape: tuple[int, ...]
) -> NDF:
    """Restore one member's array from its columns, using the meta's shape.

    The writer flattened anything above 2-D to ``(-1, last)``, so the row count
    is the product of the leading axes and the width is the last one.
    """
    if len(shape) < 2:
        return _float_trace(cols, key, int(shape[0]) if shape else 1).reshape(shape)
    rows = int(np.prod(shape[:-1]))
    return _float_matrix(cols, key, rows, int(shape[-1])).reshape(shape)


def _load_mc_tests(
    archive: BundleArchive, manifest: Manifest
) -> dict[str, MCTestResult]:
    metas = _mc_json(archive, manifest, "mc_test_steps")
    if not metas:
        return {}
    cols = _mc_block(archive, manifest, "mc_test_traces")
    return {
        name: MCTestResult.from_spec(
            MCTestResultSpec(
                meta=cast(MCTestResultMeta, meta),
                statistic_trace=_float_trace(
                    cols, f"{name}.statistic_trace", int(meta["n_retained"])
                ),
                _raw_status=_int_trace(
                    cols, f"{name}.status_trace", int(meta["n_retained"])
                ),
                retained_reps=_int_trace(
                    cols, f"{name}.retained_reps", int(meta["n_retained"])
                ),
            )
        )
        for name, meta in metas.items()
    }


def _load_mc_regressions(
    archive: BundleArchive, manifest: Manifest
) -> dict[str, MCRegressionResult]:
    metas = _mc_json(archive, manifest, "mc_regression_steps")
    if not metas:
        return {}
    cols = _mc_block(archive, manifest, "mc_regression_traces")
    out: dict[str, MCRegressionResult] = {}
    for name, meta in metas.items():
        rows = int(meta["n_retained"])
        width = int(meta["k"])
        out[name] = MCRegressionResult.from_spec(
            MCRegressionResultSpec(
                meta=cast(MCRegressionResultMeta, meta),
                coef_trace=_float_matrix(cols, f"{name}.coef_trace", rows, width),
                ssr_trace=_float_trace(cols, f"{name}.ssr_trace", rows),
                sst_trace=_float_trace(cols, f"{name}.sst_trace", rows),
                retained_reps=_int_trace(cols, f"{name}.retained_reps", rows),
                _raw_status=_int_trace(cols, f"{name}.status_trace", rows),
                _se_trace=(
                    _float_matrix(cols, f"{name}.se_trace", rows, width)
                    if meta["kind"] == "ols"
                    else None
                ),
            )
        )
    return out


def _load_mc_transforms(archive: BundleArchive, manifest: Manifest) -> dict[str, NDF]:
    metas = _mc_json(archive, manifest, "mc_transform_steps")
    if not metas:
        return {}
    columns = _mc_array_columns(archive, manifest, "mc_transform_trace")
    return {
        name: _mc_array(
            columns.get((name, "value"), {}),
            f"{name}.value",
            tuple(int(d) for d in meta["shape"]),
        )
        for name, meta in metas.items()
    }


#: The filter fields every mode records, in the order the result declares them.
#: Absent from a step's ``shapes`` means the run never produced it, which is how
#: the writer says "not requested" and how the pruned-state block is spelled.
_FILTER_FIELDS = (
    "x_pred",
    "x_filt",
    "P_pred",
    "P_filt",
    "y_pred",
    "y_filt",
    "S",
    "eps_hat",
    "innov",
    "std_innov",
    "loglik",
)
_FILTER_OPTIONAL_FIELDS = (
    "_x1_pred",
    "_x2_pred",
    "_x1_filt",
    "_x2_filt",
)

_SMOOTHER_FIELDS = (
    "x_smooth",
    "P_smooth",
    "eps_smooth",
)

_SMOOTHER_OPTIONAL_FIELDS = (
    "_x1_smooth",
    "_x2_smooth",
)


def _load_mc_filter(
    name: str,
    meta: MCFilterResultMeta,
    columns: dict[tuple[str, str], dict[str, NDArray[Any]]],
) -> MCFilterResult:
    """Rebuild one filter step's result from its meta and its columns."""
    shapes = meta["shapes"]
    fields = {
        key: _mc_array(
            columns.get((name, key), {}),
            f"{name}.{key}",
            tuple(int(size) for size in shapes[key]),
        )
        for key in (*_FILTER_FIELDS, *_FILTER_OPTIONAL_FIELDS)
        if key in shapes
    }
    missing = [key for key in _FILTER_FIELDS if key not in fields]
    if missing:
        raise ValueError(f"Step {name!r} is missing required fields {missing!r}.")
    return MCFilterResult(
        n_rep=int(meta["n_rep"]),
        n_retained=int(meta["n_retained"]),
        retained_reps=_int_trace(
            columns.get((name, "retained_reps"), {}),
            f"{name}.retained_reps",
            int(meta["n_retained"]),
        ),
        mode=FilterMode(meta["mode"]),
        **fields,
    )


def _load_mc_filters(
    archive: BundleArchive, manifest: Manifest
) -> dict[str, MCFilterResult]:
    """Each filter step's arrays, rebuilt at the shapes its meta recorded."""
    metas = _mc_json(archive, manifest, "mc_filter_steps")
    if not metas:
        return {}
    columns = _mc_array_columns(archive, manifest, "mc_filter_trace")
    out: dict[str, MCFilterResult] = {}
    for name, meta in metas.items():
        out[name] = _load_mc_filter(name, cast(MCFilterResultMeta, meta), columns)
    return out


def _load_mc_smoother(
    name: str,
    meta: MCFilterResultMeta,
    columns: dict[tuple[str, str], dict[str, NDArray[Any]]],
) -> MCSmootherResult:
    """Rebuild one smoother step's result from its meta and its columns."""
    shapes = meta["shapes"]
    fields = {
        key: _mc_array(
            columns.get((name, key), {}),
            f"{name}.{key}",
            tuple(int(size) for size in shapes[key]),
        )
        for key in (*_SMOOTHER_FIELDS, *_SMOOTHER_OPTIONAL_FIELDS)
        if key in shapes
    }
    missing = [key for key in _SMOOTHER_FIELDS if key not in fields]
    if missing:
        raise ValueError(f"Step {name!r} is missing required fields {missing!r}.")

    fwd_res = _load_mc_filter(name, meta, columns)
    return MCSmootherResult(
        filter_result=fwd_res,
        **fields,
    )


def _load_mc_smoothers(
    archive: BundleArchive, manifest: Manifest
) -> dict[str, MCSmootherResult]:
    """Each smoother step's arrays, rebuilt at the shapes its meta recorded."""
    metas = _mc_json(archive, manifest, "mc_smoother_steps")
    if not metas:
        return {}
    columns = _mc_array_columns(archive, manifest, "mc_smoother_trace")
    out: dict[str, MCSmootherResult] = {}
    for name, meta in metas.items():
        out[name] = _load_mc_smoother(name, cast(MCFilterResultMeta, meta), columns)
    return out


def _load_mc_estimation(
    name: str,
    meta: MCEstimationResultMeta,
    columns: dict[tuple[str, str], dict[str, NDArray[Any]]],
) -> MCEstimationResult:
    """Rebuild one estimation step's result from its meta and its columns."""
    n = int(meta["n_retained"])
    k = len(meta["param_names"])

    def fget(key: str, shape: tuple[int, ...]) -> NDF:
        return _mc_array(columns.get((name, key), {}), f"{name}.{key}", shape)

    def iget(key: str) -> NDI:
        return _int_trace(columns.get((name, key), {}), f"{name}.{key}", n)

    return MCEstimationResult(
        n_rep=int(meta["n_rep"]),
        n_retained=n,
        retained_reps=iget("retained_reps"),
        kind=meta["kind"],
        param_names=tuple(meta["param_names"]),
        theta=fget("theta", (n, k)),
        vcov=fget("vcov", (n, k, k)),
        logprior=fget("logprior", (n,)),
        logpost=fget("logpost", (n,)),
        nfev=iget("nfev"),
        nit=iget("nit"),
        bk_violations=iget("bk_violations"),
        _raw_status=iget("status"),
        _raw_cov_status=iget("cov_status"),
        _optimizer_config=meta["optimizer_config"],
    )


def _load_mc_estimations(
    archive: BundleArchive, manifest: Manifest
) -> dict[str, MCEstimationResult]:
    metas = _mc_json(archive, manifest, "mc_estimation_steps")
    if not metas:
        return {}
    columns = _mc_array_columns(archive, manifest, "mc_estimation_trace")
    out: dict[str, MCEstimationResult] = {}
    for name, meta in metas.items():
        out[name] = _load_mc_estimation(
            name, cast(MCEstimationResultMeta, meta), columns
        )
    return out


def _load_mc_datagen(
    archive: BundleArchive, manifest: Manifest
) -> dict[str, MCDataGenResult]:
    """Restore datagen outputs by step name, or an empty mapping when absent.

    Field widths come from stored shapes because raw arrays may be unnamed.
    Missing observables are restored as an array with zero columns.
    """
    metas = _mc_json(archive, manifest, "mc_datagen_steps")
    if not metas:
        return {}

    columns = _mc_array_columns(archive, manifest, "mc_datagen_trace")
    results: dict[str, MCDataGenResult] = {}
    for name, meta in metas.items():
        shapes = meta["shapes"]

        def field(key: str) -> NDF:
            shape = tuple(int(size) for size in shapes[key])
            return _mc_array(columns.get((name, key), {}), f"{name}.{key}", shape)

        states = field("states")
        results[name] = MCDataGenResult(
            n_rep=int(meta["n_rep"]),
            n_retained=int(meta["n_retained"]),
            retained_reps=_int_trace(
                columns.get((name, "retained_reps"), {}),
                f"{name}.retained_reps",
                int(meta["n_retained"]),
            ),
            var_names=tuple(meta["var_names"]),
            X=states,
            shock_names=tuple(meta["shock_names"]),
            eps=field("shocks"),
            observable_names=tuple(meta["observable_names"]),
            y=(
                field("observables")
                if "observables" in shapes
                else np.empty((*states.shape[:2], 0), dtype=np.float64)
            ),
        )

    return results


def _load_mc_result(
    archive: BundleArchive, manifest: Manifest
) -> MCPipelineResult | None:
    """Rebuild the run result from its meta member and each kind's traces."""
    run = _mc_json(archive, manifest, "mc_result_meta")
    if not run:
        return None
    failures = [MCFailure.from_meta(f) for f in run["failures"]]
    meta = MCMeta(
        n_rep=int(run["n_rep"]),
        n_retained_by_step={
            name: int(value) for name, value in run["n_retained_by_step"].items()
        },
        elapsed_s=float(run["elapsed_s"]),
        step_elapsed_s={
            name: float(value) for name, value in run["step_elapsed_s"].items()
        },
        step_counts={name: int(value) for name, value in run["step_counts"].items()},
        step_failures={
            name: int(value) for name, value in run["step_failures"].items()
        },
        # Derived from the failures on the write side too, so never stored.
        failed_steps=failed_step_counts(failures),
    )
    return MCPipelineResult(
        meta=meta,
        n_rep=int(run["n_rep"]),
        n_successful=int(run["n_successful"]),
        datagen_outputs=_load_mc_datagen(archive, manifest),
        filter_outputs=_load_mc_filters(archive, manifest),
        smoother_outputs=_load_mc_smoothers(archive, manifest),
        estimation_outputs=_load_mc_estimations(archive, manifest),
        test_summaries=_load_mc_tests(archive, manifest),
        transform_outputs=_load_mc_transforms(archive, manifest),
        regression_summaries=_load_mc_regressions(archive, manifest),
        failures=tuple(failures),
        run_config=dict(run["run_config"]),
    )


def _mc_step_arrays(
    archive: BundleArchive, manifest: Manifest
) -> dict[str, dict[str, NDArray[Any]]]:
    """Each step's lifted array kwargs, keyed by step name then kwarg name.

    A member packs one step's arrays into a single column block, so each was
    folded to ``(-1, last)`` and padded to the tallest. The filler sits at the
    end of the row axis, which is why the recorded shape is enough: take the
    array's own rows back, then restore its rank.
    """
    out: dict[str, dict[str, NDArray[Any]]] = {}
    for member in manifest.members_by_kind("mc_data"):
        columns = collapse_columns(_load_columns(archive, member))
        shapes = cast(Mapping[str, Sequence[int]], member.options.get("shapes", {}))
        out[str(member.options["name"])] = {
            key: _restore_array(columns[key], shape) for key, shape in shapes.items()
        }
    return out


def _restore_array(column: NDArray[Any], shape: Sequence[int]) -> NDArray[Any]:
    """One column group as the array it was written from."""
    dims = tuple(int(size) for size in shape)
    rows = int(np.prod(dims[:-1])) if len(dims) > 1 else dims[0]  # pyright: ignore
    return np.asarray(column, dtype=np.float64)[:rows].reshape(dims)


def _mc_step_funcs(archive: BundleArchive, manifest: Manifest) -> dict[str, Any]:
    """Each step's callable, keyed by step name.

    A user op unpickles as its authoring wrapper and a built-in as the library
    function itself; a step takes either as it finds it.
    """
    members = manifest.members_by_kind("mc_func")
    if not members:
        return {}
    import cloudpickle

    return {
        str(member.options["name"]): cloudpickle.loads(archive.read(member.path))
        for member in members
    }
