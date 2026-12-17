# SPDX-FileCopyrightText: 2026 Ege Güney Kıymaç
#
# SPDX-License-Identifier: MIT

"""Symbolic representation of a parsed DSGE model configuration."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Mapping, Sequence
from sympy import Symbol, Function, Eq, Expr, And, Or, Not
from sympy.core.relational import Relational
from numpy import array, eye, float64, ix_, outer
from numpy.typing import NDArray

from pathlib import Path
from .config_emitter import write_config_yaml
from .expr_namespace import _namespace, _sympy_parsers
from .types import (
    _Lockable,
    LockableDict,
    SymbolGetterDict,
    PairGetterDict,
    FunctionGetterDict,
    RegimeGetterDict,
)


@dataclass
class CovarianceSpec(_Lockable):
    """Specification of a covariance matrix in terms of standard deviations and correlations."""

    std: SymbolGetterDict[str]
    corr: PairGetterDict[str | None]

    @property
    def param_names(self) -> set[str]:
        """Parameter names used in the covariance specification."""
        std_params = list(self.std.values())
        corr_params = [v for v in self.corr.values() if v is not None]
        return set(std_params + corr_params)

    def _freeze(self) -> None:
        self.std.lock()
        self.corr.lock()

    def _thaw(self) -> None:
        self.std.unlock()
        self.corr.unlock()


@dataclass
class Constraint(_Lockable):
    """Constrants that can bind and relax on separate conditions, allowing for regime switching in the model.

    Attributes
    ----------
    bind : Relational | And | Or | Not
        Binding condition for the constraint. A regime is entered when this is
        satisfied.
    relax : Relational | And | Or | Not
        Relaxing condition for the constraint. A bound regime is exited when this is
        satisfied.
    """

    # SymPy expressions are unmutable, super's lock/unlock is enough
    bind: Relational | And | Or | Not
    relax: Relational | And | Or | Not


@dataclass
class Equations(_Lockable):
    """Equations defining the transitions, policy, and observables of the model.

    Attributes
    ----------
    model : Dict[str, Eq]
        The reference state-space model equations. This is the base (and only) set
        of equations for perturbation models. OccBin takes it as the reference state
        and any binding constraint replaces the relevant equations.
    constraints : Dict[str, Constraint] | None
        Constraints that can bind the model equations. Each constraint can declare a
        binding and relaxing condition separately.
    regimes : RegimeGetterDict | None
        Regime to apply when the relevant constraint is binding. The regime is a
        mapping of model equation names to replacement equations.
    observables : SymbolGetterDict[Expr]
        Mapping of observable names to their symbolic expressions in terms of the
        model's variables.
    obs_is_affine : SymbolGetterDict[bool]
        Mapping of observable names to boolean values indicating whether the
        observable is affine (linear) in the model's variables. This information can
        be used to optimize computations and simplify analysis of the model's
        observables.
    """

    model: LockableDict[str, Eq]
    constraints: LockableDict[str, Constraint] | None  # {constraint_name: Constraint}
    regimes: RegimeGetterDict | None  # {binding_set: Regime}
    observables: SymbolGetterDict[Expr]
    obs_is_affine: SymbolGetterDict[bool]

    def _freeze(self) -> None:
        self.model = LockableDict(self.model)
        self.model.lock()

        if self.constraints is not None:
            self.constraints = LockableDict(
                {n: c.lock() for n, c in self.constraints.items()}
            ).lock()

        if self.regimes is not None:
            self.regimes = RegimeGetterDict(
                {k: LockableDict(r).lock() for k, r in self.regimes.items()}
            ).lock()

        self.observables.lock()
        self.obs_is_affine.lock()

    def _thaw(self) -> None:

        self.model.unlock()
        self.observables.unlock()
        self.obs_is_affine.unlock()

        if self.constraints is not None:
            for c in self.constraints.values():
                c.unlock()
            self.constraints.unlock()
        if self.regimes is not None:
            for r in self.regimes.values():
                r.unlock()
            self.regimes.unlock()


@dataclass
class Calib(_Lockable):
    """Calibration of the model configuration, including parameter values, shock standard deviations, and shock correlations.

    Attributes
    ----------
    parameters : SymbolGetterDict[float64]
        Mapping of parameter names to their calibrated values.
    shocks : CovarianceSpec
        Specification of the shock covariance matrix in terms of standard deviations and correlations.
    measurement_noise : CovarianceSpec
        Specification of the measurement noise covariance matrix in terms of standard deviations and correlations.

    """

    parameters: SymbolGetterDict[float]
    shocks: CovarianceSpec
    measurement_noise: CovarianceSpec | None
    _local_parameters: SymbolGetterDict[Expr] = field(
        default_factory=lambda: SymbolGetterDict({}), repr=False
    )

    def _freeze(self) -> None:
        self.parameters.lock()
        self.shocks.lock()
        self._local_parameters.lock()
        if self.measurement_noise is not None:
            self.measurement_noise.lock()

    def _thaw(self) -> None:
        self.parameters.unlock()
        self.shocks.unlock()
        self._local_parameters.unlock()
        if self.measurement_noise is not None:
            self.measurement_noise.unlock()


def cov_from_spec(
    order: Sequence[Symbol],
    spec: CovarianceSpec,
    params: Mapping[str, float] | SymbolGetterDict[float],
    *,
    subset: Sequence[str] | None = None,
) -> NDArray[float64]:
    """Assemble a covariance ``outer(sig, sig) * rho`` from a named spec.

    Serves Q and R alike: the spec carries parameter *names* and ``params``
    resolves each to a value, so one call covers a calibration and an estimation
    draw. ``order`` fixes the row and column order. A pair mapped to ``None``
    stays at zero correlation, and the diagonal is one.

    ``subset`` subsets the result. The matrix is assembled over the whole
    ``order`` and sliced afterwards, since a correlation pair may name a member
    the subset leaves out.

    Every member of ``order`` needs a standard deviation. Both parsers enforce
    that, so this repeats it for a spec that was built or edited in code and
    never passed through one.
    """
    n = len(order)
    pos = {str(m): i for i, m in enumerate(order)}

    if missing := pos.keys() - {str(name) for name in spec.std}:
        raise ValueError(
            "Covariance spec names no standard deviation parameter for: "
            f"{sorted(missing)!r}"
        )

    def _param(name: str) -> float64:
        if name not in params:
            raise KeyError(
                f"Missing covariance parameter '{name}' in the supplied parameters."
            )
        return float64(params[name])

    sig_vec = array([_param(spec.std[m]) for m in order], dtype=float64)

    rho = eye(n, dtype=float64)
    for pair, param_name in spec.corr.items():
        if param_name is None:
            continue

        i, j = (pos[str(member)] for member in pair)
        rho_ij = _param(param_name)
        rho[i, j] = rho_ij
        rho[j, i] = rho_ij

    cov = outer(sig_vec, sig_vec) * rho
    if subset is None:
        return cov

    idx = [pos[name] for name in subset]
    return cov[ix_(idx, idx)]


@dataclass(repr=False)
class ModelConfig(_Lockable):
    """A model configuration parsed into symbolic representations of its variables, parameters, shocks, observables, and equations.

    Attributes
    ----------
    name : str
        Name of the model.
    variables : list[Function]
        List of model variables as :class:`sympy.Function`s of time.
    ss_seed : FunctionGetterDict[Expr | None]
        Initial guess for the steady-state Newton solve.
    shocks : list[Symbol]
        List of model shocks as :class:`sympy.Symbol`s.
    observables : list[Symbol]
        List of model observables as :class:`sympy.Symbol`s.
    equations : Equations
        :class:`Equations` object containing the model's equations, constraints,
        regimes, and observables.
    calibration : Calib
        :class:`Calib` object containing the model's calibration parameters, shock
        standard deviations, and shock correlations.
    """

    name: str
    variables: Sequence[Function]
    ss_seed: FunctionGetterDict[Expr | None]
    shocks: Sequence[Symbol]
    observables: Sequence[Symbol]
    equations: Equations
    calibration: Calib

    def _freeze(self) -> None:
        # lockables
        self.ss_seed.lock()
        self.equations.lock()
        self.calibration.lock()

        # list->tuple
        self.variables = tuple(self.variables)
        self.shocks = tuple(self.shocks)
        self.observables = tuple(self.observables)

    def _thaw(self) -> None:
        # unlockables
        self.ss_seed.unlock()
        self.equations.unlock()
        self.calibration.unlock()

        # tuple->list
        self.variables = list(self.variables)
        self.shocks = list(self.shocks)
        self.observables = list(self.observables)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self.name})"

    def update_parameters(
        self,
        params: Mapping[str, float] | Mapping[Symbol, float] | None = None,
        /,
        **overrides: float,
    ) -> None:
        """Update the model's calibration parameters with the given overrides.

        Parameters
        ----------
        params : Mapping[str, float] | Mapping[Symbol, float] | None
            Values to override existing calibration parameters with.
        **overrides : float
            Values by parameter name, applied after ``params``: a name given in
            both takes its keyword value.

        All names must already exist in the model's calibration parameters.

        """
        params = params or {}
        names = (*params, *overrides)
        local_parameters = self.calibration._local_parameters
        if given_locals := [k for k in names if k in local_parameters]:
            details = "; ".join(
                f"'{k}' = {local_parameters[k]}, built from "
                f"{sorted(str(s) for s in local_parameters[k].free_symbols)}"
                for k in given_locals
            )
            raise KeyError(
                "Cannot update local parameters. A local is substituted into the "
                "equations at parse time and has no value of its own; override "
                f"the parameters it is built from instead. {details}"
            )
        if missing_keys := [
            str(k) for k in names if k not in self.calibration.parameters
        ]:
            raise KeyError(
                "Cannot update parameters. "
                f"The following keys are missing from the model's calibration parameters: {missing_keys}"
            )

        was_locked = self.is_locked
        self.unlock()
        self.calibration.parameters.update(params, **overrides)
        if was_locked:
            self.lock()

    def with_parameters(
        self,
        params: Mapping[str, float] | Mapping[Symbol, float] | None = None,
        /,
        **overrides: float,
    ) -> ModelConfig:
        """Return a new model configuration with the given parameter overrides applied.

        Parameters
        ----------
        params : Mapping[str, float] | Mapping[Symbol, float] | None
            Parameters to override in the new model configuration.
        **overrides : float
            Values by parameter name, applied after ``params``: a name given in
            both takes its keyword value.

        All names must already exist in the model's calibration parameters.

        Returns
        -------
        ModelConfig
            New ModelConfig instance with the specified overrides applied.

        """
        conf = deepcopy(self).unlock()
        conf.update_parameters(params, **overrides)
        return conf

    def with_equations(
        self,
        equations: Mapping[str, str | Eq] | None = None,
        /,
        **overrides: str | Eq,
    ) -> ModelConfig:
        """Return a new model configuration with the given model equations replaced.

        Parameters
        ----------
        equations : Mapping[str, str | Eq] | None
            Replacement equations by name. A string is parsed as an equation in
            the YAML file is, local parameters included.
        **overrides : str | Eq
            Replacement equations by name, applied after ``equations``: a name
            given in both takes its keyword value.

        All names must already name a model equation.

        Returns
        -------
        ModelConfig
            New ModelConfig instance with the equations replaced.

        """
        from .model_parser import ModelParser

        replacements = {**(equations or {}), **overrides}
        if unknown := sorted(set(replacements) - set(self.equations.model)):
            raise KeyError(
                f"Cannot replace equations. Unknown equation names: {unknown}. "
                f"Model equations: {list(self.equations.model)}"
            )

        local_parameters = dict(self.calibration._local_parameters)
        namespace = _namespace(
            self.variables,
            [*self.calibration.parameters, *local_parameters],
            self.shocks,
            self.observables,
        )
        _, _, get_eq = _sympy_parsers(namespace, local_parameters)

        conf = deepcopy(self).unlock()
        for name, eq in replacements.items():
            conf.equations.model[name] = (  # pyright: ignore
                get_eq(eq) if isinstance(eq, str) else eq.xreplace(local_parameters)
            )

        ModelParser.validate_equations(conf)
        ModelParser.validate_constraints(conf)
        ModelParser.validate_regimes(conf)
        ModelParser.validate_ss_seed(conf)
        return conf

    def to_yaml(self, path: str | Path, *, digits: int | None = None) -> None:
        """Write the model configuration to a YAML file.

        Parameters
        ----------
        path : str | Path
            Path for the output YAML file.
        digits : int | None
            Number of digits to use for plain floats.
            If ``None``, the default formatting is used.

        """
        write_config_yaml(self, path, digits=digits)

    @staticmethod
    def parse_yaml(path: str | Path) -> "ModelConfig":
        """Parse a model configuration from a YAML file.

        Parameters
        ----------
        path : str | Path
            Path to the input YAML file.

        Returns
        -------
        ModelConfig
            Parsed model configuration.

        """
        from .model_parser import ModelParser

        return ModelParser(path).get()

    @property
    def token(self) -> int:
        """Numeric token for comparing compatibility of a config with a compiled model.

        Hash based identifier of the elements that invalidate a compilation when mutated.
        If a token does not match one recorded on the compiled model, the config and compiled model
        cannot be used in unison.
        """
        eqs = self.equations
        return hash(
            (
                tuple(self.variables),
                tuple(self.shocks),
                tuple(self.observables),
                tuple(eqs.model.items()),
                tuple(eqs.observables.items()),
                tuple((k, v.bind, v.relax) for k, v in (eqs.constraints or {}).items()),
                frozenset(
                    (k, tuple(r.items())) for k, r in (eqs.regimes or {}).items()
                ),
                tuple(self.calibration.parameters.keys()),
            )
        )
