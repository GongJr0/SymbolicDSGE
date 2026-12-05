---
tags:
    - doc
---
# Optimizers

```python
from SymbolicDSGE import LBFGSB, NelderMead
```

Optimizer configurations for [`Estimator.mle`](./Estimator.md#mle) and [`Estimator.map`](./Estimator.md#map) through `optimizer`, and for the MAP starting point of [`Estimator.mcmc`](./Estimator.md#mcmc) through `map_optimizer`.

???+ note "Optimization Space"
    Optimizers iterate on the parameters after any transform to unconstrained space. `fd_step` and `xatol` are measured in that space, not in parameter units.

## LBFGSB

```python
@dataclass
class LBFGSB(Optimizer)
```

Limited-memory BFGS with a forward finite-difference gradient.

__Fields:__

| __Name__ | __Type__ | __Default__ | __Description__ |
|:---------|:--------:|:-----------:|----------------:|
| maxiter | `int` | `15000` | Iteration cap. `0` removes it. |
| maxfun | `int` | `15000` | Objective evaluation cap, finite-difference evaluations included. `0` removes it. |
| maxcor | `int` | `10` | Correction pairs stored for the inverse Hessian approximation. |
| maxls | `int` | `20` | Line search steps allowed per iteration. |
| ftol | `float` | `2.22e-9` | Tolerance on the relative objective reduction. |
| gtol | `float` | `1e-5` | Tolerance on the projected gradient. |
| fd_step | `float | None` | `None` | Forward difference step. `None` uses $\sqrt{\varepsilon}\max(1, \lvert x_i \rvert)$ for each coordinate. |

???+ note "Stopping Rules"
    The run stops at `maxiter`, at `maxfun`, or once either tolerance holds:

    $$
    \frac{f_k - f_{k+1}}{\max(|f_k|, |f_{k+1}|, 1)} \le \texttt{ftol}
    \qquad
    \max_i \left| (\operatorname{proj} g)_i \right| \le \texttt{gtol}
    $$

    A line search that does not succeed within `maxls` steps discards the stored correction pairs and restarts the iteration. A failure with no pairs stored ends the run.

## NelderMead

```python
@dataclass
class NelderMead(Optimizer)
```

Gradient-free simplex search.

__Fields:__

| __Name__ | __Type__ | __Default__ | __Description__ |
|:---------|:--------:|:-----------:|----------------:|
| maxiter | `int` | `15000` | Iteration cap. `0` uses `200 * n` for `n` estimated parameters. |
| maxfun | `int` | `15000` | Objective evaluation cap. `0` uses `200 * n`. |
| xatol | `float` | `1e-4` | Tolerance on the simplex spread. |
| fatol | `float` | `1e-4` | Tolerance on the objective spread. |

???+ note "Stopping Rule"
    With $x_0$ the best vertex and $f_0$ its objective, the run stops at `maxiter`, at `maxfun`, or once both hold:

    $$
    \max_{k,j} \left| x_{k,j} - x_{0,j} \right| \le \texttt{xatol}
    \qquad
    \max_k \left| f_k - f_0 \right| \le \texttt{fatol}
    $$
