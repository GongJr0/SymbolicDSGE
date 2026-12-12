---
tags:
    - doc
---
# Monte Carlo Results

```python
@dataclass(frozen=True)
class MCDataGenResult(
    n_rep: int,
    n_retained: int,
    retained_reps: ndarray,
    var_names: Sequence[str],
    X: ndarray,
    shock_names: Sequence[str],
    eps: ndarray,
    observable_names: Sequence[str] = (),
    y: ndarray = np.empty((0, 0, 0)),
    _regimes: ndarray | None = None,
    _diagnostics: Sequence[OccBinDiagnostics] | None = None,
)
```

`MCDataGenResult` stacks the `SimResult` a datagen step produces on each replication into one container, adding a leading replication axis to every path. `MCPipelineResult.datagens` holds the a `MCDataGenResult` for each datagen step name.

__Fields and Properties:__

| __Name__ | __Type__ | __Description__ |
|:---------|:--------:|----------------:|
| n_rep | `int` | Total number of replications. |
| n_retained | `int` | Number of successful replications in the retained set. |
| retained_reps | `ndarray` | Replication indices behind each row of the stacked paths, so a row can be mapped back to its replication. |
| var_names | `Sequence[str]` | Names of the state-path columns, in compiled canonical order. |
| X | `ndarray` | Full state paths. Shape `(n_retained, T, n_var)`. |
| shock_names | `Sequence[str]` | Names of the shock columns, in canonical order. |
| eps | `ndarray` | Shock paths. Shape `(n_retained, T, n_shock)`. |
| observable_names | `Sequence[str]` | Names of the observable-path columns, in observable order. Empty when the step produced no observables. |
| y | `ndarray` | Observable paths. Shape `(n_retained, T, n_obs)`. |
| states | `dict[str, ndarray]` | State paths keyed by `var_names`. Each value is a `(n_retained, T)` column view of `X`. |
| shocks | `dict[str, ndarray]` | Shock paths keyed by `shock_names`. Each value is a `(n_retained, T)` column view of `eps`. |
| observables | `dict[str, ndarray]` | Observable paths keyed by `observable_names`. Each value is a `(n_retained, T)` column view of `y`. |
| regimes | `ndarray` | Accepted regime guess per period, per replication. Shape `(n_retained, T, H)`, where `H` is the longest check-ahead horizon any period used and column 0 is the regime realized at that date. |
| diagnostics | `Sequence[OccBinDiagnostics]` | Each replication's per-period convergence record behind `regimes`. |
| `replication(idx)` | `SimResult` | One retained replication's paths as a single-run result. |

???+ note "Retained indexing"
    `idx` counts the retained replications, which are stored compactly, so it is not the replication's index in the run. `retained_reps[idx]` is that index; the two coincide only when the run retained everything.

???+ note "Fields the step never produced"
    A datagen step declares what it writes: raw data may carry any of states, shocks and observables, and a simulation omits observables when it was built without them. An undeclared field still reports a block, filled with `NaN` at the width its names imply.

???+ warning "Piecewise Simulation"
    Datagen steps for MC pipelines currently do not support piecewise simulation. A OccBin model will use the reference regime (state where no constraint binds) for all periods. `regimes` and `diagnostics` currently raise `AttributeError` on access to reflect that.

&nbsp;

```python
@dataclass(frozen=True)
class MCFilterResult(
    n_rep: int,
    n_retained: int,
    retained_reps: ndarray,
    mode: FilterMode,
    x_pred: ndarray,
    x_filt: ndarray,
    P_pred: ndarray,
    P_filt: ndarray,
    y_pred: ndarray,
    y_filt: ndarray,
    S: ndarray,
    eps_hat: ndarray,
    innov: ndarray,
    std_innov: ndarray,
    loglik: ndarray,
    _x1_pred: ndarray | None = None,
    _x2_pred: ndarray | None = None,
    _x1_filt: ndarray | None = None,
    _x2_filt: ndarray | None = None,
)
```

`MCFilterResult` stacks the `FilterResult` or `UnscentedFilterResult` a filter step produces on each replication into one container, adding a leading replication axis to every history. `MCPipelineResult.filters` maps each filter step name to one.

__Fields and Properties:__

| __Name__ | __Type__ | __Description__ |
|:---------|:--------:|----------------:|
| n_rep | `int` | Total number of replications. |
| n_retained | `int` | Number of successful replications in the retained set. |
| retained_reps | `ndarray` | Replication indices behind each row of the stacked histories. |
| mode | `FilterMode` | Kernel the step ran: enum of `"linear"`, `"extended"` or `"unscented"`. |
| x_pred | `ndarray` | Predicted $x$ states over time. Shape `(n_retained, T, n_var)`. |
| x_filt | `ndarray` | Filtered $x$ states over time. Shape `(n_retained, T, n_var)`. |
| P_pred | `ndarray` | Predicted state covariance $P$ over time. Shape `(n_retained, T, n_var, n_var)` or `(n_retained, T, 2*n_state, 2*n_state)` for unscented filters. |
| P_filt | `ndarray` | Filtered state covariance $P$ over time. Shape `(n_retained, T, n_var, n_var)` or `(n_retained, T, 2*n_state, 2*n_state)` for unscented filters. |
| y_pred | `ndarray` | Predicted observables over time. Shape `(n_retained, T, n_obs)`. |
| y_filt | `ndarray` | Filtered observables over time. Shape `(n_retained, T, n_obs)`. |
| S | `ndarray` | Innovation covariance over time. Shape `(n_retained, T, n_obs, n_obs)`. |
| eps_hat | `ndarray` | Conditional estimates of structural shocks given observed data, shape `(n_retained, T, n_shock)`. |
| innov | `ndarray` | Observable innovations $y_t - y_{t\mid t-1}$. Shape `(n_retained, T, n_obs)`. |
| std_innov | `ndarray` | Innovations standardized by their covariance. Shape `(n_retained, T, n_obs)`. |
| loglik | `ndarray` | Per-replication log likelihood ($\boldsymbol{\ell}$) of measurements. Shape `(n_retained,)`. |
| `replication(idx)` | `FilterResult \| UnscentedFilterResult` | One retained replication's filter output as a single-run result. |

__Unscented-Only Fields:__

| __Name__ | __Type__ | __Description__ |
|:---------|:--------:|----------------:|
| x1_pred | `ndarray` | First-order component of the predicted state over time. Shape `(n_retained, T, n_state)`. |
| x2_pred | `ndarray` | Second-order component of the predicted state over time. Shape `(n_retained, T, n_state)`. |
| x1_filt | `ndarray` | First-order component of the filtered state over time. Shape `(n_retained, T, n_state)`. |
| x2_filt | `ndarray` | Second-order component of the filtered state over time. Shape `(n_retained, T, n_state)`. |

???+ note "Retained indexing"
    `idx` counts the retained replications, which are stored compactly; it is not the replication's index in the run. `retained_reps[idx]` is that index; the two coincide only when the run retained everything.

???+ warning "Unscented only fields"
    The pruned-state fields are only recorded under `mode="unscented"`; reading one off a linear or extended result raises `AttributeError`.

&nbsp;

```python
@dataclass(frozen=True)
class MCSmootherResult(
    filter_result: MCFilterResult,
    x_smooth: ndarray,
    P_smooth: ndarray,
    eps_smooth: ndarray,
    _x1_smooth: ndarray | None = None,
    _x2_smooth: ndarray | None = None,
)
```

`MCSmootherResult` stacks the `SmootherResult` or `UnscentedSmootherResult` a smoother step produces on each retained replication into one container, adding a leading replication axis to every history. The smoother outputs contain a full filter result and add the smoothed counterparts on top. `MCPipelineResult.smoothers` maps each smoother step name to one.

__Fields and Properties:__

| __Name__ | __Type__ | __Description__ |
|:---------|:--------:|----------------:|
| n_rep | `int` | Total number of replications. |
| n_retained | `int` | Number of successful replications in the retained set. |
| retained_reps | `ndarray` | Replication indices behind each row of the stacked histories. |
| mode | `FilterMode` | Kernel the step ran: enum of `"linear"`, `"extended"` or `"unscented"`. |
| filter_result | `MCFilterResult` | Filter result the smoother contains. |
| x_smooth | `ndarray` | Smoothed state estimates over time. Shape `(n_retained, T, n_var)`. |
| P_smooth | `ndarray` | Smoothed state covariance over time. Shape `(n_retained, T, n_var, n_var)` or `(n_retained, T, 2*n_state, 2*n_state)` for unscented filters. |
| eps_smooth | `ndarray` | Smoothed shock estimates over time. Shape `(n_retained, T, n_shock)`. |
| `replication(idx)` | `SmootherResult \| UnscentedSmootherResult` | One retained replication's smoother output as a single-run result. |

__Unscented-Only Fields:__

| __Name__ | __Type__ | __Description__ |
|:---------|:--------:|----------------:|
| x1_smooth | `ndarray` | First-order component of the smoothed state over time. Shape `(n_retained, T, n_state)`. |
| x2_smooth | `ndarray` | Second-order component of the smoothed state over time. Shape `(n_retained, T, n_state)`. |

???+ note "Retained indexing"
    `idx` counts the retained replications, which are stored compactly; it is not the replication's index in the run. `retained_reps[idx]` is that index; the two coincide only when the run retained everything.

???+ warning "Unscented only fields"
    The pruned-state fields are only recorded under `mode="unscented"`; reading one off a linear or extended result raises `AttributeError`.

&nbsp;

```python
@dataclass(frozen=True)
class MCEstimationResult(
    n_rep: int,
    n_retained: int,
    retained_reps: ndarray,
    kind: str,
    param_names: Sequence[str],
    theta: ndarray,
    vcov: ndarray,
    logprior: ndarray,
    logpost: ndarray,
    nfev: ndarray,
    nit: ndarray,
    bk_violations: ndarray,
    _raw_cov_status: ndarray,
    _optimizer_config: Mapping[str, Any],
)
```

`MCEstimationResult` stacks the `MLEResult` or `MAPResult` an estimation step produces on each replication into one container, adding a leading replication axis to every output. `MCPipelineResult.estimations` maps each estimation step name to one.

__Fields and Properties:__

| __Name__ | __Type__ | __Description__ |
|:---------|:--------:|----------------:|
| n_rep | `int` | Total number of replications. |
| n_retained | `int` | Number of successful replications in the retained set. |
| retained_reps | `ndarray` | Replication indices behind each row of the stacked outputs. |
| kind | `str` | Estimation kind, `"mle"` or `"map"`. |
| param_names | `Sequence[str]` | Names of the estimated parameters, in `theta` column order. |
| theta | `ndarray` | Estimated parameters. Shape `(n_retained, n_params)`. |
| vcov | `ndarray` | Covariance matrix of the estimated parameters. Shape `(n_retained, n_params, n_params)`. |
| se | `ndarray` | Standard errors from the diagonal of `vcov`. Shape `(n_retained, n_params)`. |
| cov_status | `tuple[EstimStatus, ...]` | Covariance status of each retained replication. |
| loglik | `ndarray` | Log likelihood at the estimate. Shape `(n_retained,)`. |
| logprior | `ndarray` | Log prior at the estimate. Shape `(n_retained,)`. |
| logpost | `ndarray` | Log posterior at the estimate. Shape `(n_retained,)`. |
| nfev | `ndarray` | Objective evaluations per replication. Shape `(n_retained,)`. |
| nit | `ndarray` | Optimizer iterations per replication. Shape `(n_retained,)`. |
| bk_violations | `ndarray` | Blanchard-Kahn violations the optimizer met per replication. Shape `(n_retained,)`. |
| `summary()` | `pandas.DataFrame` | One row per parameter: `mean`, `std`, `mcse`, `se`. |
| `intervals(confidence_level=0.95, t_interval=False)` | `pandas.DataFrame` | Bounds for `mean`, indexed by `(parameter, quantity)`. |
| `replication(idx)` | `MLEResult \| MAPResult` | One retained replication's estimation output as a single-run result. |

???+ note "Retained indexing"
    `idx` counts the retained replications, which are stored compactly; it is not the replication's index in the run. `retained_reps[idx]` is that index; the two coincide only when the run retained everything.

???+ note "Summary columns"
    `std` is the spread of `theta` across retained replications and `mcse` the Monte Carlo standard error of `mean`. `se` averages the per-replication standard errors, so it is the column to compare against `std`. `mean` intervals come off `mcse`, normal by default and Student-t under `t_interval`.

???+ note "Failed covariance"
    A replication whose covariance step fails keeps its estimate and records the failure in `cov_status`. Its `vcov` and `se` rows are `NaN`, and the `se` column of `summary()` averages over the remaining replications.

???+ warning "Measures of spread"
    All measures of spread reported throughout the result and its methods require at least two retained replications.
    The measures are reported as `NaN` if the step retained a single replication.

&nbsp;

```python
@dataclass(frozen=True)
class MCTestResult(
    test_name: str,
    dist: ReferenceDistribution,
    df: DistributionParameter | Sequence[DistributionParameter],
    pval_method: PvalMethod,
    statistic_trace: ndarray,
    n_retained: int,
    retained_reps: ndarray,
    n_rep: int,
)
```

`MCTestResult` aggregates the per-replication statistic a Monte Carlo diagnostic-test step produces. `MCPipelineResult.tests` maps each test step name to one.

__Fields and Properties:__

| __Name__ | __Type__ | __Description__ |
|:---------|:--------:|----------------:|
| test_name | `str` | Name of the test being executed. |
| dist | `ReferenceDistribution` | Reference distribution the statistic is read against. |
| df | `DistributionParameter \| Sequence[DistributionParameter]` | Degrees of freedom parameterizing `dist`. |
| pval_method | `PvalMethod` | Tail convention turning a statistic into a p-value. |
| frozen_dist | `FrozenDistribution` | `dist` frozen at `df`, shared by every p-value in the run. |
| statistic_trace | `ndarray` | Test statistic from each retained replication. Shape `(n_retained,)`. |
| pval_trace | `ndarray` | Vectorized p-values for `statistic_trace`. |
| n_rep | `int` | Total number of replications. |
| n_retained | `int` | Number of successful replications in the retained set. |
| retained_reps | `ndarray` | Replication indices behind each row of the traces, so a trace entry can be mapped back to its replication. |
| mean_statistic | `float64` | Mean test statistic across retained replications. |
| statistic_se | `float64` | Monte Carlo standard error of `mean_statistic`. |
| mean_pval | `float64` | Mean p-value across retained replications. |
| pval_se | `float64` | Monte Carlo standard error of `mean_pval`. |
| `rejection_rate(alpha=0.05)` | `float64` | Share of retained replications rejecting at `alpha`. |
| `rejection_rate_se(alpha=0.05)` | `float64` | Binomial standard error of `rejection_rate`. |
| `summary(alpha=0.05)` | `pandas.DataFrame` | One row, indexed by `test_name`: `statistic`, `statistic_se`, `pval`, `reject_rate`. |
| `intervals(alpha=0.05, confidence_level=0.95, t_interval=False, wilson=True)` | `pandas.DataFrame` | Bounds for every quantity `summary()` reports, indexed by `quantity`. |
| `statistic_confidence_interval(confidence_level=0.95, t_interval=False)` | `tuple[float64, float64]` | Interval for `mean_statistic`. |
| `pval_confidence_interval(confidence_level=0.95, t_interval=False)` | `tuple[float64, float64]` | Interval for `mean_pval`. |
| `rejection_rate_confidence_interval(alpha=0.05, confidence_level=0.95, wilson=True)` | `tuple[float64, float64]` | Interval for `rejection_rate`. |

???+ note "Interval kinds"
    `statistic` and `pval` intervals come off the spread of their trace, normal by default and Student-t under `t_interval`. `reject_rate` is a proportion and takes a Wilson interval unless `wilson` is off. `pval` and `reject_rate` bounds clamp to `[0, 1]`.

???+ warning "Monte Carlo standard errors need two replications"
    `statistic_se` and `pval_se` are the spread of a trace around its own mean, so a step retaining a single replication reports `NaN` for both, and every interval built on them is `NaN` wide.

&nbsp;

```python
@dataclass(frozen=True)
class MCRegressionResult(
    kind: Literal["ols", "ridge", "lasso", "elastic_net"],
    variables: list[str],
    coef_trace: ndarray,
    ssr_trace: ndarray,
    sst_trace: ndarray,
    _se_trace: ndarray | None,
    n_retained: int,
    retained_reps: ndarray,
    n_rep: int,
    n: int,
    k: int,
)
```

`MCRegressionResult` aggregates the per-replication fits a Monte Carlo regression step produces. `MCPipelineResult.regressions` maps each regression step name to one.

__Fields and Properties:__

| __Name__ | __Type__ | __Description__ |
|:---------|:--------:|----------------:|
| kind | `Literal["ols", "ridge", "lasso", "elastic_net"]` | Regression method. |
| variables | `list[str]` | Shared variable ordering across replications. |
| coef_trace | `ndarray` | Coefficients stacked by retained replication. Shape `(n_retained, k)`. |
| coefficients | `ndarray` | Alias for `coef_trace`. |
| n_rep | `int` | Total number of replications. |
| n_retained | `int` | Number of successful replications in the retained set. |
| retained_reps | `ndarray` | Indices of retained replications relative to the complete run. |
| n | `int` | Shared number of observations per replication. |
| k | `int` | Shared number of design columns. |
| ssr_trace | `ndarray` | Per-replication SSR values. |
| sst_trace | `ndarray` | Per-replication SST values. |
| mse_trace | `ndarray` | Per-replication MSE values. |
| rmse_trace | `ndarray` | Per-replication RMSE values. |
| r2_trace | `ndarray` | Per-replication R-squared values. |
| r2_adj_trace | `ndarray` | Per-replication adjusted R-squared values. |
| mean_coef | `ndarray` | Mean coefficient across retained replications. Shape `(k,)`. |
| coef_se | `ndarray` | Monte Carlo standard error of `mean_coef`. Not a per-fit standard error; those are `se_trace`. |
| `summary(alpha=0.05)` | `pandas.DataFrame` | One row per variable: `coef`, `coef_se`, `t_stat`, `pval`, `reject_rate`. |
| `intervals(alpha=0.05, confidence_level=0.95, t_interval=False, wilson=True)` | `pandas.DataFrame` | Bounds for every quantity `summary()` reports, indexed by `(variable, quantity)`. |
| `trace_frame(alpha=0.05)` | `pandas.DataFrame` | The retained replications in long form, one row per replication and variable. |

__OLS-Only Aggregate Diagnostics:__

| __Name__ | __Type__ | __Description__ |
|:---------|:--------:|----------------:|
| se_trace | `ndarray` | OLS standard-error trace. |
| t_stat_trace | `ndarray` | OLS t-statistic trace. |
| partial_r2_trace | `ndarray` | OLS partial R-squared trace. |
| pval_trace | `ndarray` | OLS coefficient p-value trace. |
| F_stat_trace | `ndarray` | OLS F-statistic trace. |
| F_pval_trace | `ndarray` | OLS F-test p-value trace. |
| mean_t_stat | `ndarray` | Mean t-statistic across retained replications. |
| t_stat_se | `ndarray` | Monte Carlo standard error of `mean_t_stat`. |
| mean_pval | `ndarray` | Mean coefficient p-value across retained replications. |
| pval_se | `ndarray` | Monte Carlo standard error of `mean_pval`. |
| F_test | `MCTestResult` | Aggregate F-test result container. |
| `rejection_rate(alpha=0.05)` | `ndarray` | Share of retained replications rejecting at `alpha`, per coefficient. |
| `rejection_rate_se(alpha=0.05)` | `ndarray` | Binomial standard error of `rejection_rate`. |

???+ note "OLS-Specific Diagnostics"
    OLS aggregate diagnostics require every stored result to be an `OLSResult`. Ridge, lasso, and elastic-net aggregates have no unbiased standard errors, so `se_trace` warns and every quantity derived from it is `NaN`. `summary()` and `intervals()` keep those columns and fill them with `NaN` rather than dropping them.

???+ note "Interval kinds"
    `coef`, `t_stat`, and `pval` intervals come off the spread of their trace, normal by default and Student-t under `t_interval`. `reject_rate` is a proportion and takes a Wilson interval unless `wilson` is off. `pval` and `reject_rate` bounds clamp to `[0, 1]`.

&nbsp;

__Transform Output:__

`MCPipelineResult.transforms` maps each transform step name to its output stacked across retained replications, shaped `(n_retained, *output_shape)`. A transform writing `(T, p)` per replication appears as `(n_retained, T, p)`. The mapping is empty (`{}`) when the pipeline has no transform steps. Retention follows the step's `n_retain`.

__Performance Reporting:__

| __Name__ | __Description__ |
|:---------|----------------:|
| `MCPipelineResult.report_performance()` | Print the aggregate pipeline throughput report. |
| `MCPipelineResult.report_step_performance()` | Print one throughput report line per pipeline step. |
| `MCPipelineResult.meta` | `MCMeta` object containing elapsed time, step timings, retention counts, failure counts, and throughput properties. |

???+ warning "Retention and Memory Use"
    Retained output is allocated up front, so a step's arena is sized before the loop runs. A transform retaining every replication of a large array is the dominant cost in a big run. Cap it with `n_retain` on the step when only the aggregate summaries matter; the run then keeps an evenly spaced subset of replications, and `retained_reps` records which ones.
