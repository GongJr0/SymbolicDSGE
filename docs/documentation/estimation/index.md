---
tags:
    - doc
---
# Estimation

```python
from SymbolicDSGE import Estimator, LBFGSB, NelderMead
```
All parameter estimation and sampling routines available in SymbolicDSGE are implemented in the [`Estimator`](./Estimator.md) class.
Likelihoods are evaluated through an appropriate [`Filter`](../filters/index.md) and point estimation uses an [`Optimizer`](./Optimizers.md) to execute the search.

## Available Routines

| __Routine__ | __Method__ | __Priors__ |  __Result__ |
|:------------|:----------:|:----------:|:-----------:|
| Maximum likelihood   | [`Estimator.mle`](./Estimator.md#mle)   | Ignored  | [`MLEResult`](./Results.md#mleresult)   |
| Maximum a posteriori | [`Estimator.map`](./Estimator.md#map)   | Required | [`MAPResult`](./Results.md#mapresult)   |
| Posterior sampling   | [`Estimator.mcmc`](./Estimator.md#mcmc) | Required | [`MCMCResult`](./Results.md#mcmcresult) |

## Optimizers

Each optimizer is a configuration object passed to the routine. Their options are documented in [Optimizers](./Optimizers.md).

__Hierarchy and Available Options:__

```text
Optimizer           maxiter, maxfun
├── LBFGSB          + maxcor, maxls, ftol, gtol, fd_step
└── NelderMead      + xatol, fatol
```
