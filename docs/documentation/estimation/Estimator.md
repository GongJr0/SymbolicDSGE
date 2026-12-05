---
tags:
    - doc
---
# Estimator

```python
from SymbolicDSGE import Estimator
```

```python
Estimator(
    *,
    config: ModelConfig,
    estimated_params: Sequence[str] | Mapping[str, Prior] | None = None, # (1)!
    y: np.ndarray | pd.DataFrame, # (2)!
    compiled: CompiledModel, # (3)!
    observables: list[str] | None = None,
    filter: Filter = LinearKalman(), # (4)!
    ss_seed: np.ndarray | dict[str, float] | None = None,
    R: np.ndarray | None = None, # (5)!
    P0: np.ndarray | None = None, # (6)!
)
```
1. Parameter names to estimate, or a mapping from parameter name to `Prior` object. If `None`, all parameters are estimated with uniform priors. `map()` and `mcmc()` require priors to be specified and `mle()` ignores them.
2. Measurement data for Kalman likelihood.
3. Compiled model from `compile_model(...)`.
4. Filter algorithm for the likelihood can be any of the [`Filter`](../filters/index.md) subclasses.
5. Optional constant observation-covariance override. If omitted, `R` is built from the calibration's `measurement_noise` block.
6. Optional initial state-covariance override. If omitted, the stationary state-space covariance is used. Supply a full `(n_var, n_var)` matrix in compiled variable order; for `unscented` mode its state block is embedded automatically.

???+ info "Filter Initial Conditions"
    In linear and extended likelihoods, `P0` is the prior covariance for the first observation. In unscented likelihoods, it's the covariance before the first observation.

## Likelihood / Posterior Evaluation

```python
Estimator.loglik(params: Mapping[str, float] | None = None) -> float
Estimator.logprior(params: Mapping[str, float] | None = None) -> float
Estimator.logpost(params: Mapping[str, float] | None = None) -> float
```

???+ note "Optimization Space"
    `params` are passed in constrained space (i.e. the values that estimation outputs and the model's calibration uses).
    If any `prior`s imply a transformation to unconstrained space, the said transformation is executed before the objective is evaluated.

## MLE

```python
Estimator.mle(
    *,
    theta0: Mapping[str, float] | None = None, # (1)!
    bounds: Mapping[str, tuple[float | None, float | None]] | None = None,
    optimizer: Optimizer = LBFGSB(),
    cov: bool = True,  # (2)!
    cov_fd_step_scale: float = 1.0,
    cov_fd_absolute_floor: float = 0.1,
) -> MLEResult
```

1. If `None`, uses calibration defaults.
2. Compute the covariance of the estimated parameters at the optimum by finite-difference Hessian of the log-likelihood.
If `False`, the returned result will not include a covariance.
Enabling this will also compute the standard errors of the estimated parameters, which are returned in the result object.


## MAP

```python
Estimator.map(
    *,
    theta0: Mapping[str, float] | None = None,
    bounds: Mapping[str, tuple[float | None, float | None]] | None = None,
    optimizer: Optimizer = LBFGSB(),
    cov: bool = True, # (1)!
    cov_fd_step_scale: float = 1.0,
    cov_fd_absolute_floor: float = 0.1,
) -> MAPResult
```

1. Compute the covariance of the estimated parameters at the optimum by finite-difference Hessian of the log-posterior.
If `False`, the returned result will not include a covariance.
Enabling this will also compute the standard errors of the estimated parameters, which are returned in the result object.

???+ note "Native optimizer set"
    `mle` and `map` run entirely in the native backend, which ships a curated set of optimizers with no scipy fallback. Optimizer implementations are subclasses of `Optimizer` and are documented with their available options in [Optimizers](./Optimizers.md).

## MCMC

```python
Estimator.mcmc(
    *,
    n_draws: int, # (1)!
    n_chains: int = 1,  # (2)!
    burn_in: int = 1000, # (3)!
    thin: int = 1, # (4)!
    theta0: Mapping[str, float] | None = None, # (5)!
    random_state: int | None = None,
    adapt: bool = True,
    adapt_start: int | None = None,  # (6)!
    adapt_end: int | Literal["burn_in"] | None = "burn_in",  # (7)!
    adapt_interval: int = 1, # (8)!
    adapt_epsilon: float = 1e-8,  # (9)!
    init_scale: float = 1, # (10)!
    proposal_scale: float = 1,  # (11)!
    init_at_map: bool = True,
    map_optimizer: Optimizer = LBFGSB(),  # (12)!
    cov_fd_step_scale: float = 1.0,
    cov_fd_absolute_floor: float = 0.1,
    n_jobs: int | None = None,
) -> MCMCResult
```

1. Number of retained posterior draws.
2. Number of independent chains to run.
3. Number of initial iterations discarded.
4. Retain every `thin`-th iteration after burn-in.
5. `None` uses calibration defaults. When `init_at_map=True`, the MAP estimate is computed first and used as the starting point for the chain.
The proposal covariance will use the MAP point to compute the Hessian if `init_at_map=True`.
6. `None` defaults to half-way between `0` and `adapt_end` and cannot exceed `1000`.
Integer iteration indices must be greater than `0`, the adaptation algorithm requires at least one sample to be collected.
7. `None` continues adaptation until the end of the chain, `"burn_in"` stops adaptation
after the burn-in phase, and integer values are the iteration at which adaptation stops.
8. Number of iterations between adaptation steps. Must be at least 1.
9. Small constant added to the diagonal of the proposal covariance during adaptation to ensure positive definiteness.
10. Scaling factor for the proposal **standard deviation** used to sample initial theta points for multiple chains. The first chain starts at `theta0` or the MAP estimate; subsequent chains are a Gaussian random sample around that point with `init_scale * proposal_std`.
11. Scaling factor for proposal **standard deviation**: `2.38/sqrt(d) * proposal_scale`. The default of 1 corresponds to the standard "optimal" point for a Gaussian random-walk MH.
12. Optimizer to be used during mode-finding for the MAP starting point. Only used if `init_at_map=True`.

???+ note "Thinning Semantics"
    Thinning is applied after burn-in using `(t - burn_in) % thin == 0`.

???+ note "MCMC Sample Space"
    `MCMCResult.samples` are returned in constrained parameter space (parameter names), not raw unconstrained `theta`.
