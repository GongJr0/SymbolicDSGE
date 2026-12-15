---
tags:
    - doc
---
# SolvedModel

```python
FirstOrderSolvedModel(SolvedModel[FirstOrderSolution])
SecondOrderSolvedModel(SolvedModel[SecondOrderSolution])
PiecewiseSolvedModel(SolvedModel[PiecewiseSolution])
```

`SolvedModel` instances contain a compiled model, its typed policy solution, and the methods that operate on that policy.

???+ info "Type Parameterization"
    `SolvedModel` is a generic class parameterized by the solution type.
    The `SolvedModel` interface is implemented in full by the three concrete classes above.

__Fields:__

| __Name__ | __Type__ | __Description__ |
|:---------|:--------:|----------------:|
| compiled | `CompiledModel` | The compiled model object that resulted in the current solution. |
| policy | `FirstOrderSolution | SecondOrderSolution | PiecewiseSolution` | Solver output containing the policy data for this model. |

&nbsp;

__Properties:__

| __Name__ | __Type__ | __Description__ |
|:---------|:--------:|----------------:|
| is_determinate | `bool` | Whether the model solution is unique and stable. Reports for the reference regime in piecewise models. |
| stab | `BKStatus` | The Blanchard-Kahn stability status of the model solution. `stab.message` explains any failure. Reports for the reference regime in piecewise models. |
| config | `ModelConfig` | Parsed model configuration object. |


__Methods:__
<a id="solvedModelSim"></a>

```python
SolvedModel.sim(
    T: int,
    shocks: Mapping[str | Sequence[str], Shock | np.ndarray] | Sequence[Shock | ShockPath] | None = None, # (1)!
    shock_scale: float = 1.0, # (2)!
    x0: dict[str, float] | list[float] | np.ndarray | None = None,
    observables: bool = False
) -> SimResult
```

 1. Two shapes are accepted. The preferred one is a sequence of entries that name their own targets:
   - A [`Shock`](./Shock.md) bound by `.joint(...)` or `.independent(...)`. `sim` materializes it into a `T` period draw at call time.
   - A [`ShockPath`](./Shock.md) carrying a materialized array, `(T,)` or `(T, 1)` for one shock and `(T, k)` for a group.

   A mapping is also accepted, keyed from the outside: an innovation symbol, or a tuple of them for a joint draw, against an __unbound__ `Shock` or a bare array. See the deprecation note below.

   When omitted (or `None`), all shocks are zero.
2. Shocks are drawn from the specified distribution and all elements in the arrays are scaled by this parameter.

 Returns the simulated path defined by the given inputs.

???+ info "Univariate Shock Syntax"
    A univariate entry names one innovation symbol. For a model with a variable `x` and a shock symbol `e_x`:

    ```python
    sol.sim(T=10, shocks=[Shock(dist="norm").joint("e_x")])
    sol.sim(T=10, shocks=[ShockPath(path, "e_x")])            # path shaped (10,) or (10, 1)
    ```

    `.independent("e_x", "e_y")` returns one such entry per symbol, each drawn from its own calibrated standard deviation. Splice the list into the spec.

???+ info "Correlated Shock Syntax"
    To draw innovations with nonzero covariance, one entry names the whole group:

    ```python
    sol.sim(T=10, shocks=[Shock(dist="norm").joint("e_x", "e_y")])
    sol.sim(T=10, shocks=[ShockPath(path, "e_x", "e_y")])      # path shaped (10, 2)
    ```

    Details regarding grouped entries:

    - A group may name any number of symbols. Each shock may appear in at most one entry across the whole spec.
    - For a drawn entry, the ordering of symbols does __not__ affect simulation results.
    - For a `ShockPath`, the ordering __is__ meaningful: it says which column of `path` drives which shock. `ShockPath(arr, "e_y", "e_x")` means `arr[:, 0]` is `e_y`, whichever order the model declares the two in.
    - Shock realizations are always aligned with the innovation ordering defined at model configuration or compilation (`B` matrix order).

??? info "Multivariate Shock Canonicalization and Reproducibility"
    When a grouped `Shock` entry is drawn, variables are __internally reordered to a canonical model-defined order before sampling__.
    This ensures that simulations are __reproducible under a fixed random seed__, regardless of the order in which variables are specified
    in a grouped entry (e.g. `.joint("e_g", "e_z")` vs `.joint("e_z", "e_g")`).

    This behavior is required because multivariate sampling methods (e.g. Cholesky-based Gaussian draws) are __order-dependent at the
    realization level__, even when the underlying covariance structure is permutation-invariant.

    Concretely:

    - Correlation and covariance matrices are constructed **after** canonicalizing variable order.
    - Sampling is performed in this canonical order.
    - Shock realizations are then mapped to the correct innovation indices used by the model.

    As a result, variable ordering in a grouped entry does **not** affect either the statistical properties
    *or the realized sample paths* of the simulation when the random seed is fixed.

???+ warning "Mapping Specs Are Deprecated"
    The mapping shape predates entries that name themselves. It is kept for compatibility and gives identical results; prefer the sequence.
    `Shock`s must be unbound in the deprecated spec and `ShockPath`s are not accepted.

__Inputs:__

| __Name__ | __Description__ |
|:---------|----------------:|
| T | Number of periods to simulate. The result has `T` rows. |
| shocks | A sequence of bound `Shock` or `ShockPath` entries, or a mapping keyed by innovation symbol or tuple of symbols. |
| shock_scale | Scaling factor for the shocks. |
| x0 | Initial level state at `t - 1`. A dense sequence covers all compiled variables in declaration order, including generated lags. A mapping may specify only selected variables; omitted variables start at their steady state. |
| observables | Include observable paths in the result if `True`. |

__Returns:__

| __Type__ | __Description__ |
|:---------|----------------:|
| `SimResult` | Simulated level paths. `states` maps variable names to columns of `X`; `observables` and `y` are available when requested. |

&nbsp;


```python
SolvedModel.sim_reference(
    T: int,
    shocks: Mapping[str | Sequence[str], Shock | np.ndarray] | Sequence[Shock | ShockPath] | None = None,
    shock_scale: float = 1.0,
    x0: dict[str, float] | list[float] | np.ndarray | None = None,
    observables: bool = False,
) -> SimResult
```

Simulate the unconstrained reference policy of a model. For `FirstOrderSolvedModel` and `SecondOrderSolvedModel`, which do not define OBCs, this is equivalent to `SolvedModel.sim`.
For `PiecewiseSolvedModel`, the underlying relaxed regime is treated as a [`FirstOrderSolution`](./model_solutions/FirstOrderSolution.md) and the simulation runs on that subset of the model.

The result contains the reference policy's level path. It has no `regimes` or `diagnostics`, because it is an ordinary simulation. See [`SolvedModel.sim`](#solvedModelSim) for the full description of the simulation interface.

&nbsp;

```python
SolvedModel.irf(
    shocks: list[str],
    T: int,
    scale: float = 1.0,
    observables: bool = False
    ) -> dict[str, np.ndarray[float]]
```

Returns the IRF paths with shocks to specified variable(s).

__Inputs:__

| __Name__ | __Description__ |
|:---------|----------------:|
| shocks | List of variables to receive shocks.|
| T | Time period of the IRF. |
| scale | Shock scaling factor. |
| observables | Include observables in the output if `True`.

__Returns:__

| __Type__ | __Description__ |
|:---------|----------------:|
| `dict[str, np.ndarray[float]]` | The paths simulated for the IRF. Mirrors the return of `SolvedModel.sim` with a specific shock configuration. |

&nbsp;

```python
SolvedModel.transition_plot(
    T: int,
    shocks: list[str],
    scale: float = 1.0,
    observables: bool = False
    ) -> None
```

Display the plot of transition paths generated by the specified shocks.

__Inputs:__

| __Name__ | __Description__ |
|:---------|----------------:|
| T | Time index to simulate. |
| shocks | List of variables to shock.|
| scale | Shock scaling factor. |
| observables | Include observables in the plot if `True`. |

__Returns:__

| __Type__ | __Description__ |
|:---------|----------------:|
| `None` | Displays a plot of the paths created by a given config. |

&nbsp;
<a id="solvedModelMoments"></a>

## Theoretical Moments

```python
SolvedModel.mean() -> pd.Series
SolvedModel.std(measurement_noise: bool = False) -> pd.Series
SolvedModel.cov(measurement_noise: bool = False) -> pd.DataFrame
SolvedModel.corr(measurement_noise: bool = False) -> pd.DataFrame
SolvedModel.autocov(n_lags: int) -> pd.DataFrame
SolvedModel.autocorr(n_lags: int, measurement_noise: bool = False) -> pd.DataFrame
```

Unconditional moments of the solved policy, computed in closed form. Every result is labeled by variable and observable name, in canonical order.

__Inputs:__

| __Name__ | __Description__ |
|:---------|----------------:|
| measurement_noise | Include measurement noise in the observables if `True`. |
| n_lags | Number of lags $K$, at least 1. |

__Returns:__

| __Method__ | __Return__ |
|:-----------|-----------:|
| `mean` | `pd.Series` of means in levels; at second order, these include the risk correction. |
| `std` | `pd.Series` of standard deviations. |
| `cov` | `pd.DataFrame` $\mathrm{Cov}(y_t)$, with variables and observables as rows and columns. |
| `corr` | `pd.DataFrame` $\mathrm{Corr}(y_t)$, with variables and observables as rows and columns; `NaN` for a zero-variance output. |
| `autocov` | `pd.DataFrame` with a `(lag, variable)` MultiIndex; row $(k, i)$, column $j$ is $\mathrm{Cov}(y_{i,t}, y_{j,t-k})$ for $k = 1, \dots, K$. |
| `autocorr` | `pd.DataFrame` with variables and observables as rows and one `lag` column per lag; entry $(i, k)$ is $\mathrm{Corr}(y_{i,t}, y_{i,t-k})$. |

???+ info "Solution Order"
    - First-order models report the moments of the linear solution.
    - Second-order models report the moments of the pruned state space under Gaussian innovations.
    - Piecewise models report the moments of the reference regime, the same policy `SolvedModel.sim_reference` simulates.

???+ warning "Unit Roots"
    At first order, outputs that load on a unit root of the state transition have `NaN` moments and unconditional decompositions.
    Forecast error variances stay finite at every horizon.
    At second order, a unit root raises a `ValueError`.

???+ info "Non-Affine Measurements"
    Observables enter at the solution's order: linearized at the steady state for first-order models, and expanded to second order for second-order models.
    Simulated observables apply the exact measurement and the resulting empirical moments differ from theoretical ones through the measurement's higher-order curvature.

???+ info "Measurement Noise"
    With `measurement_noise=True`, the measurement noise covariance $R$ is added to the observables' contemporaneous covariance.
    Note that (i.i.d.) measurement noise does not change the autocovariance; autocorrelations change only through the variance.
    A model without a `measurement_noise` block is treated as $R = 0$.

&nbsp;
<a id="solvedModelVarDecomp"></a>

## Variance Decompositions

```python
SolvedModel.var_decomp(measurement_noise: bool = False) -> pd.DataFrame
SolvedModel.fevd(
    horizon: int | Sequence[int],
    measurement_noise: bool = False,
) -> pd.DataFrame
```

Unconditional and forecast error variance decompositions by shock.

__Inputs:__

| __Name__ | __Description__ |
|:---------|----------------:|
| measurement_noise | Add a `measurement_noise` column holding the noise share if `True`. |
| horizon | Forecast horizon, or a strictly increasing sequence of them. Horizon 1 is the impact period. |

__Returns:__

| __Method__ | __Return__ |
|:-----------|-----------:|
| `var_decomp` | `pd.DataFrame` with variables and observables as rows and shocks as columns; each row holds fractions summing to one. |
| `fevd` | `pd.DataFrame` with a `(horizon, variable)` MultiIndex, also for a single horizon, and shocks as columns; each row holds fractions summing to one. |

???+ info "Variance Decompositions"
    Shocks are orthogonalized in declaration order by the lower Cholesky factor of their covariance.
    With correlated shocks, the shares depend on that order.
    Second-order models decompose the first-order part of the solution.
    Shares are of the first-order variance and no attribution of shock interactions is attempted.

&nbsp;
<a id="solvedModelSaveSdsge"></a>

## `SolvedModel.save_sdsge`

```python
SolvedModel.save_sdsge(
    path: str | Path,
    *,
    name: str = "reference",
    compile_kwargs: Mapping[str, Any] | None = None,
    solve_kwargs: Mapping[str, Any] | None = None,
) -> Path
```

Write a model-only `.sdsge` bundle around this `SolvedModel`. For bundles that also carry estimation, Monte Carlo, or simulation members, use [`SolvedModel.to_bundle_builder`](#solvedmodelto_bundle_builder) and chain the additions before calling `.write()`.

__Inputs:__

| __Name__       |                                                                                               __Description__ |
|:---------------|--------------------------------------------------------------------------------------------------------------:|
| path           |                                                                                         Output `.sdsge` path. |
| name           |                                                                              Name of the model in the bundle. |
| compile_kwargs |                                                      Kwargs the loader will use to rebuild the `SolvedModel`. |
| solve_kwargs   |                                                                 Kwargs the loader will use at the solve step. |

__Returns:__

| __Type__ | __Description__ |
|:---------|----------------:|
| `Path` | The path the bundle was written to. |

&nbsp;
<a id="solvedModelToBundleBuilder"></a>

## `SolvedModel.to_bundle_builder`

```python
SolvedModel.to_bundle_builder(
    *,
    name: str = "reference",
    compile_kwargs: Mapping[str, Any] | None = None,
    solve_kwargs: Mapping[str, Any] | None = None,
    created_by: str | None = None, # (1)!
) -> BundleBuilder
```

1. Defaults to `"SymbolicDSGE <version>"` when omitted.

Return a [`BundleBuilder`](./bundle/BundleBuilder.md) pre-seeded with this model's YAML. Chain estimation, Monte Carlo, or simulation members and then call `.write()` to materialize the archive.

```python
sol.to_bundle_builder() \
    .add_estimation(spec) \
    .add_mc(pipeline) \
    .write("experiment-1.sdsge")
```

__Inputs:__

| __Name__       |                                                                                               __Description__ |
|:---------------|--------------------------------------------------------------------------------------------------------------:|
| name           |                                                                              Name of the model in the bundle. |
| compile_kwargs |                                                      Kwargs the loader will use to rebuild the `SolvedModel`. |
| solve_kwargs   |                                                                 Kwargs the loader will use at the solve step. |
| created_by     |                                                                                 Manifest `created_by` string. |

__Returns:__

| __Type__                 |                                          __Description__ |
|:-------------------------|---------------------------------------------------------:|
| `BundleBuilder` | A fluent builder with the model member already attached. |

See the [`bundle` module documentation](./bundle/index.md) and the [Bundle Authoring Guide](../guides/bundle_authoring_guide.md) for the complete picture.
