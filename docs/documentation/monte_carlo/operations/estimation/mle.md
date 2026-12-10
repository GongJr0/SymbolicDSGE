---
tags:
    - doc
---
# MLE

```python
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
) -> MCStep
```

`mle_step` executes a maximum likelihood estimation of the specified parameters in the target model. The step configuration includes fields from the [`Estimator`](../../../estimation/Estimator.md) constructor and arguments from `Estimator.mle(...)`. The MC step and one-shot estimator share the resolution logic; specification of one can translate to the other.

__Inputs:__

| __Name__ | __Default__ | __Description__ |
|:---------|:-----------:|----------------:|
| name | `"mle"` | Runtime step name. Downstream steps use this as `source`. |
| n_retain | `-1` | Number of replications to retain. `-1` retains all replications. |
| target | Required | Model name supplying the estimated model. Must be supplied to `MCPipeline.run(...)`. |
| obs_source | Required | Producer step supplying observed data. |
| obs_field | Required | Two-dimensional output field to read from the producer. |
| obs_columns | `None` | Column index, sequence of indices, or slice; `None` selects all columns. |
| observables | `None` | Target-model observable names corresponding to the selected columns, in order. |
| estimated_params | `None` | Names of the parameters to estimate. `None` estimates all parameters. |
| filter | `LinearKalman()` | Filter evaluating the likelihood. Can be any `Filter` subclass that's suitable with the target model. |
| ss_seed | `None` | Initial guess for the Newton steady state solver. |
| R | `None` | Measurement error covariance override. `None` uses the calibration's `measurement_noise` block to build `R`. |
| P0 | `None` | Initial state covariance override. `None` uses the stationary state covariance. |
| theta0 | `None` | Optimizer starting point per estimated parameter. `None` uses the calibration values. |
| bounds | `None` | `(lower, upper)` bounds per parameter; `None` on either end leaves that side unbounded. |
| optimizer | `LBFGSB()` | [`Optimizer`](../../../estimation/Optimizers.md) running the search. |
| cov_fd_step_scale | `1.0` | Scale of the finite difference step for the parameter covariance. |
| cov_fd_absolute_floor | `0.1` | Absolute floor of the finite difference step for the parameter covariance. |

__Downstream Fields:__

| __Field__ | __Description__ |
|:----------|----------------:|
| `params` | Estimated parameters in `estimated_params` order, or calibration order with `None`, read as one column. |
| `vcov` | Parameter covariance matrix. |
| `logpost` | Log likelihood at the estimate. |
| `logprior` | Always `0.0`; MLE carries no priors. |
