---
tags:
    - doc
---

# Estimation Results

### MLEResult

| __Name__ | __Type__ | __Description__ |
|:---------|:--------:|----------------:|
| theta | `dict[str, float]` | The estimated parameters at the optimum, in constrained space, keyed by `estimated_params`. Parameters that were not estimated are not included: they stay at the model's calibration. |
| success | `bool` | Optimizer convergence flag |
| message | `str` | Optimizer status message |
| loglik | `float` | Log-likelihood at optimum |
| vcov | `np.ndarray | None` | Covariance of the estimated parameters at the optimum, or `None` if `cov=False` was passed to the estimator. |
| se | `dict[str, float] | None` | Standard errors of the estimated parameters at the optimum, or `None` if `cov=False` was passed to the estimator. |
| nfev | `int` | Objective evaluations |
| nit | `int | None` | Iterations |
| optimizer_config | `dict[str, Any]` | Optimizer method, bounds, and options the run was called with |
| cov_status | `int` | `0` when the covariance was produced, otherwise why it was not |

__Methods:__

```python
MLEResult.apply_to(
    config: ModelConfig,
) -> ModelConfig
```

Copy of `config` with the estimated parameters written in at their optimum values.

__Inputs:__

| __Name__ | __Description__ |
|:---------|----------------:|
| config | Config to copy. Must declare every name in `theta`. |

__Returns:__

| __Type__ | __Description__ |
|:---------|----------------:|
| `ModelConfig` | Copy of `config` carrying `theta`. Parameters that were not estimated keep their calibration values. |

### MAPResult

| __Name__ | __Type__ | __Description__ |
|:---------|:--------:|----------------:|
| theta | `dict[str, float]` | The estimated parameters at the optimum, in constrained space, keyed by `estimated_params`. Parameters that were not estimated are not included: they stay at the model's calibration. |
| success | `bool` | Optimizer convergence flag |
| message | `str` | Optimizer status message |
| logprior | `float` | Log-prior at optimum |
| logpost | `float` | Log-posterior at optimum |
| vcov | `np.ndarray | None` | Covariance of the estimated parameters at the optimum, or `None` if `cov=False` was passed to the estimator. |
| se | `dict[str, float] | None` | Standard errors of the estimated parameters at the optimum, or `None` if `cov=False` was passed to the estimator. |
| nfev | `int` | Objective evaluations |
| nit | `int | None` | Iterations |
| optimizer_config | `dict[str, Any]` | Optimizer method, bounds, and options the run was called with |
| cov_status | `int` | `0` when the covariance was produced, otherwise why it was not |

__Methods:__

```python
MAPResult.apply_to(
    config: ModelConfig,
) -> ModelConfig
```

Identical to [`MLEResult.apply_to`](#mleresult).

### MCMCResult

| __Name__ | __Type__ | __Description__ |
|:---------|:--------:|----------------:|
| param_names | `tuple[str, ...]` | Parameter order for samples. |
| samples | `np.ndarray` | Retained posterior samples as `(n_chains, n_draws, n_params)`. |
| logpost_trace | `np.ndarray` | Posterior trace for retained samples, as a density over the parameters. Shaped `(n_chains, n_draws)`. |
| logjac_trace | `np.ndarray` | Log-jacobian of the prior transforms at each retained draw; add it to `logpost_trace` for the unconstrained density the sampler walked. Shaped `(n_chains, n_draws)`. |
| accepted_burn_in | `np.ndarray` | Proposals accepted during burn-in per chain. |
| accepted_in_sample | `np.ndarray` | Proposals accepted after burn-in per chain. |
| wall_seconds | `float` | Wall-clock of the sampler. Excludes initialization. |
| init_seconds | `float` | Time spent on initialization, including the MAP and inverse Hessian computations if applicable. |
| burn_in_seconds | `np.ndarray` | Seconds spent on burn-in per chain. |
| in_sample_seconds | `np.ndarray` | Seconds spent on the retained phase per chain. |
| n_chains | `int` | Number of chains. |
| n_draws | `int` | Retained draw count per chain. |
| burn_in | `int` | Burn-in iterations per chain. |
| thin | `int` | Thinning interval. |
| sampler_config | `dict[str, Any]` | The sampler configuration used to produce the result. |

__Properties:__

| __Name__ | __Type__ | __Description__ |
|:---------|:--------:|----------------:|
| accept_rate | `list[float]` | Accepted proposals per chain over every step the sampler took, burn-in included. |
| accept_rate_burn_in | `list[float]` | Acceptance rate per chain over burn-in alone, or NaN when `burn_in` is `0`. |
| accept_rate_in_sample | `list[float]` | Acceptance rate per chain over the retained phase alone. |
| split_rhat | `dict[str, float]` | Split R-hat convergence diagnostic for each parameter, keyed by parameter name. |
| rhat | `dict[str, float]` | Maximum of bulk and folded rank-normalized R-hat convergence diagnostic for each parameter, keyed by parameter name. NaN if either is NaN. |
| ess | `dict[str, float]` | Effective sample size of each parameter's posterior mean, keyed by parameter name. |
| ess_per_second | `dict[str, float]` | `ess` divided by `wall_seconds`. |
| ess_tail | `dict[str, float]` | Tail effective sample size, the minimum of `ess_quantile(0.05)` and `ess_quantile(0.95)`, keyed by parameter name. NaN if either is NaN. |
| ess_bulk | `dict[str, float]` | Bulk effective sample size of each parameter, keyed by parameter name. |
| mcse | `dict[str, float]` | Monte Carlo standard error of each parameter's posterior mean, $\mathrm{sd}/\sqrt{\mathrm{ESS}}$. |

???+ note "Effective Sample Size"
    ESS is computed with the integrated autocorrelation time under Geyer's initial monotone sequence. Reported values are capped at `S * log10(S)` where `S` is `n_chains * n_draws`. A parameter whose chain never moved, or whose autocorrelation has not decayed within the retained draws, reports NaN rather than raising, and that NaN carries through `ess_per_second`, `mcse`, and `mcse_quantile`.

__Methods:__

```python
MCMCResult.summary(
    alpha: float = 0.05, # (1)!
    digits: int | None = None,
) -> pd.DataFrame
```

1. Significance level for the highest-posterior-density (HPD) intervals.

Return a summary table reporting:

- posterior means and standard deviations
- R-hat (maximum of bulk and folded rank-normalized R-hat)
- bulk/tail ESS and ESS/s
- MCSE for the mean
- HPD intervals for each parameter.

__Inputs:__

| __Name__ | __Description__ |
|:---------|----------------:|
| alpha | Significance level used to determine the empirical HPD coverage. |
| digits | Number of decimal places to round the summary table to. `None` does not apply rounding. |

__Returns:__

| __Type__ | __Description__ |
|:---------|----------------:|
| `pd.DataFrame` | Summary table with one row per parameter and columns per sample diagnostic/descriptor. |

```python
MCMCResult.hpd_intervals(
    alpha: float = 0.05, # (1)!
    digits: int | None = None,
) -> dict[str, tuple[float, float]]
```

1. Significance level. Must satisfy `0 <= alpha < 1`; each interval covers approximately `1 - alpha` of the retained marginal draws.

Compute marginal highest-posterior-density (HPD) intervals for each parameter column.

__Inputs:__

| __Name__ | __Description__ |
|:---------|----------------:|
| alpha | Significance level used to determine the empirical HPD coverage. |
| digits | Number of decimal places to round the HPD intervals to. `None` does not apply rounding. |

__Returns:__

| __Type__ | __Description__ |
|:---------|----------------:|
| `dict[str, tuple[float, float]]` | Shortest empirical marginal interval containing approximately `1 - alpha` of the retained posterior draws per parameter. |

&nbsp;

```python
MCMCResult.ess_quantile(
    q: float, # (1)!
    digits: int | None = None,
) -> dict[str, float]
```

1. Quantile whose effective sample size is reported. Must satisfy `0 < q < 1`.

Compute the effective sample size of the `q` quantile for each parameter column, taken as the ESS of the indicator chain $\mathbf{1}\{x_t \le \hat{x}_q\}$.
Errors are reported as NaN where a split half of the indicator chain is constant.

__Inputs:__

| __Name__ | __Description__ |
|:---------|----------------:|
| q | Quantile whose effective sample size is reported. |
| digits | Number of decimal places to round the ESS to. `None` does not apply rounding. |

__Returns:__

| __Type__ | __Description__ |
|:---------|----------------:|
| `dict[str, float]` | Effective sample size of each parameter's `q` quantile, keyed by parameter name. |

&nbsp;

```python
MCMCResult.mcse_quantile(
    q: float, # (1)!
    digits: int | None = None,
) -> dict[str, float]
```

1. Quantile whose error is reported. Must satisfy `0 < q < 1`.

Compute the Monte Carlo standard error of the `q` quantile for each parameter column.
Errors arising at ESS computations report as NaN per parameter.

???+ note "Indicator-Chain Estimator"
    The error is taken on the probability scale from the effective sample size of the indicator chain $\mathbf{1}\{x_t \le \hat{x}_q\}$, then carried back to the parameter scale through the empirical quantile function, which needs no density estimate at $\hat{x}_q$. Reading discrete order statistics leaves the result mildly conservative.

__Inputs:__

| __Name__ | __Description__ |
|:---------|----------------:|
| q | Quantile whose Monte Carlo standard error is reported. |
| digits | Number of decimal places to round the MCSE to. `None` does not apply rounding. |

__Returns:__

| __Type__ | __Description__ |
|:---------|----------------:|
| `dict[str, float]` | Monte Carlo standard error of each parameter's `q` quantile. |

&nbsp;

```python
MCMCResult.posterior_point(
    point: Literal["mean", "map"] = "mean", # (1)!
    digits: int | None = None,
) -> dict[str, float]
```

1. `"mean"` averages the retained draws, and `"map"` takes the draw maximizing `logpost_trace`.

Reduce the retained posterior draws to a single parameter vector.

__Inputs:__

| __Name__ | __Description__ |
|:---------|----------------:|
| point | Which summary of the retained draws to return. |
| digits | Number of decimal places to round the returned parameter vector to. `None` does not apply rounding. |

__Returns:__

| __Type__ | __Description__ |
|:---------|----------------:|
| `dict[str, float]` | Parameter values at the selected point, keyed by parameter name. |

&nbsp;

```python
MCMCResult.apply_to(
    config: ModelConfig,
    point: Literal["mean", "map"] = "mean",
) -> ModelConfig
```

Copy of `config` with a posterior point estimate written in.

__Inputs:__

| __Name__ | __Description__ |
|:---------|----------------:|
| config | Config to copy. Must declare every name in `param_names`. |
| point | Which posterior summary to write in, as taken by `posterior_point`. |

__Returns:__

| __Type__ | __Description__ |
|:---------|----------------:|
| `ModelConfig` | Copy of `config` carrying the selected point. Parameters that were not estimated keep their calibration values. |

&nbsp;

```python
MCMCResult.posterior_kde_plot(grid_points: int = 1000) -> None
```

Plot marginal posterior kernel-density estimates for each retained parameter column. Warns and skips parameters with zero or undefined variance.

This is a quick visual diagnostic for posterior shape. It is useful for checking skewness, heavy tails, and obvious multimodality in the retained draws. A separate subplot is produced for each parameter and displayed immediately with `matplotlib.pyplot.show()`.

__Inputs:__

| __Name__ | __Description__ |
|:---------|----------------:|
| grid_point | Number of even-spaced points spanning each parameter's range, at least 2. The resulting grid is equivalent to a `np.linspace` call. |

__Returns:__

| __Type__ | __Description__ |
|:---------|----------------:|
| `None` | Displays a Matplotlib figure of marginal KDE curves and returns nothing. |

&nbsp;

```python
MCMCResult.logpost_trace_plot() -> None
```

Plot the retained log-posterior sequence across MCMC iterations.

This diagnostic helps identify abrupt changes in posterior fit, long stretches of poor exploration, or chains that remain unstable even after burn-in and thinning have been applied. The plot is generated from `MCMCResult.logpost_trace`, which stores one log-posterior value per retained draw, and is displayed immediately with `matplotlib.pyplot.show()`.

__Inputs:__

| __Name__ | __Description__ |
|:---------|----------------:|
| None | This method uses the retained log-posterior trace already stored on the result object. |

__Returns:__

| __Type__ | __Description__ |
|:---------|----------------:|
| `None` | Displays a Matplotlib figure of the retained log-posterior trace and returns nothing. |
