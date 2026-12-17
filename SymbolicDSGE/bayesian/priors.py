# SPDX-FileCopyrightText: 2026 Ege Güney Kıymaç
#
# SPDX-License-Identifier: MIT

"""Prior specifications for Bayesian estimation of DSGE models.

Composed as a {distribution, transform} pair, transforms govern the density of the prior in parameter space
and the transformation to an unconstrained sampling space. Priors are required for MAP and MCMC esitmation.
"""

from __future__ import annotations

from .transforms.transform import TransformMethod, Transform
from .transforms.transform_dispatch import get_transform

from .distributions.distribution import (
    Distribution,
    DistributionFamily,
    RandomState,
    Size,
    VecF64,
)
from .distributions.distribution_dispatch import get_distribution
from .distributions.param_builder import get_dist_params

from .support import OutOfSupportError, Support

from typing import TYPE_CHECKING, TypedDict, Any, cast
from numpy import float64
from numpy.typing import NDArray


from dataclasses import dataclass

if TYPE_CHECKING:
    from ..estimation.spec import PriorSpec
from typing import overload


class PriorDispatch(TypedDict):
    """Interface for dispatching prior specifications to live :class:`Prior` objects.

    Attributes
    ----------
    distribution : Distribution
        Distribution of the prior in parameter space.
    parameters : dict[str, Any]
        Parameters of the distribution, as a TypedDict for each family.
    transform : TransformMethod
        Transformation mapping the distribution support to unconstrained sampling space.
    transform_kwargs : dict[str, Any] | None
        Transform parameters, as a TypedDict for each transform.
        None if the transform has no parameters.

    """

    distribution: Distribution
    parameters: dict[str, Any]  # TypedDicts for each family
    transform: TransformMethod
    transform_kwargs: dict[str, Any] | None  # TypedDicts for each transform


@dataclass(frozen=True)
class Prior:
    """Prior specification for a parameter; used in MAP and MCMC routines.

    Attributes
    ----------
    dist : Distribution
        Distribution of the prior in parameter space.
    transform : Transform
        Transformation mapping the parameter space outputs to unconstrained
        optimization/sampling space.
    support
    maps_to
    """

    dist: Distribution
    transform: Transform

    def __post_init__(self) -> None:
        self._confirm_bound_match()

    @overload
    def logpdf(self, z: float64) -> float64: ...
    @overload
    def logpdf(self, z: NDArray[float64]) -> NDArray[float64]: ...

    def logpdf(self, z: float64 | NDArray[float64]) -> float64 | NDArray[float64]:
        """Logpdf function for the prior, evaluated in the unconstrained space.

        Parameters
        ----------
        z : float64 | NDArray[float64]
            Value(s) in the unconstrained space at which to evaluate the logpdf.

        Returns
        -------
        float64 | NDArray[float64]
            Log density of the prior evaluated at the given value(s). Transformed back to parameter space.

        """
        maps_to = self.transform.maps_to
        if not maps_to.contains(z):
            raise OutOfSupportError(z, maps_to)
        z = self.transform._get_adjusted_inverse(
            z
        )  # Bound check here, don't use safe methods below
        x = self.transform.inverse(z)
        return self.dist.logpdf(x) + self.transform.log_det_abs_jacobian_inverse(z)

    @overload
    def grad_logpdf(self, z: float64) -> float64: ...
    @overload
    def grad_logpdf(self, z: NDArray[float64]) -> NDArray[float64]: ...

    def grad_logpdf(self, z: float64 | NDArray[float64]) -> float64 | NDArray[float64]:
        """Gradient of the logpdf function for the prior, evaluated in the unconstrained space.

        Parameters
        ----------
        z : float64 | NDArray[float64]
            Value(s) in the unconstrained space at which to evaluate the gradient of the logpdf.

        Returns
        -------
        float64 | NDArray[float64]
            Gradient of the log density of the prior evaluated at the given value(s). Transformed back to parameter space.

        """
        maps_to = self.transform.maps_to
        if not maps_to.contains(z):
            raise OutOfSupportError(z, maps_to)
        z = self.transform._get_adjusted_inverse(
            z
        )  # Bound check here, don't use safe methods below
        x = self.transform.inverse(z)
        gx = self.dist.grad_logpdf(x)
        dx_dz = self.transform.grad_inverse(z)
        return dx_dz * gx + self.transform.grad_log_det_abs_jacobian_inverse(z)

    def rvs(self, size: Size, random_state: RandomState) -> NDArray[float64]:
        """Sampler for the prior, in parameter space.

        Parameters
        ----------
        size : Size
            Shape of the output array of samples to draw from the prior.
        random_state : RandomState
            Random state or seed for reproducibility of the samples.

        Returns
        -------
        NDArray[float64]
            Samples drawn from the prior distribution, transformed to the unconstrained space.

        """
        return cast(VecF64, self.dist.rvs(size, random_state))

    def to_spec(self) -> PriorSpec:
        """Project this prior to a serializable ``PriorSpec``.

        Composes the distribution's ``(family, parameters)`` with the
        transform's ``(method, kwargs)`` so that
        ``make_prior(**spec.__dict__)`` reconstructs an equivalent prior. Lets a
        live ``Prior`` be bundled without the caller re-authoring a spec. Raises
        ``NotImplementedError`` for families/transforms without a round-trippable
        spec (e.g. ``lkj_chol`` / ``cholesky_corr``).
        """
        # Lazy import avoids a bayesian <-> estimation import cycle.
        from ..estimation.spec import PriorSpec

        distribution, parameters = self.dist.to_spec()
        transform, transform_kwargs = self.transform.to_spec()
        return PriorSpec(
            distribution=distribution,
            parameters=parameters,
            transform=transform,
            transform_kwargs=transform_kwargs,
        )

    @classmethod
    def from_spec(cls, spec: PriorSpec) -> Prior:
        """Construct a :class:`Prior` from a ``PriorSpec``.

        Parameters
        ----------
        spec : PriorSpec
            Spec class containing the distribution, parameters, transform, and transform_kwargs to construct the Prior.

        Returns
        -------
        Prior
            Live Prior object constructed from the provided spec.

        """
        return make_prior(
            distribution=spec["distribution"],
            parameters=spec["parameters"],
            transform=spec["transform"],
            transform_kwargs=spec["transform_kwargs"],
        )

    def _confirm_bound_match(self) -> None:
        # logpdf evaluates dist.logpdf(transform.inverse(z)), where inverse(z)
        # ranges over transform.support (the parameter domain). So the
        # distribution must be defined over every value the transform can produce:
        # dist.support must CONTAIN transform.support (not the other way round).
        _sup = self.dist.support
        _trans_sup = self.transform.support
        if not _sup << _trans_sup:
            raise ValueError(
                "Distribution support does not contain the transform support. "
                "The prior distribution lives in parameter space, so it must cover "
                "every value the transform can map to: dist.support must contain "
                f"transform.support (got dist.support={_sup}, "
                f"transform.support={_trans_sup})."
            )

    @property
    def support(self) -> Support:
        """Support of the prior in parameter space."""
        return self.dist.support

    @property
    def maps_to(self) -> Support:
        """The support of the prior in unconstrained space, i.e., the range of the transform."""
        return self.transform.maps_to


def make_prior(
    distribution: str | DistributionFamily,
    parameters: dict[str, Any],
    transform: str | TransformMethod | None = None,
    transform_kwargs: dict[str, Any] | None = None,
) -> Prior:
    """Build a :class:`Prior` from the text names a spec carries.

    ``distribution`` and ``transform`` are the dispatch keys resolved by
    :func:`get_distribution` and :func:`get_transform`; ``parameters`` and
    ``transform_kwargs`` override each half's defaults. Omitting ``transform``
    selects the identity, which saves spelling it out for a family already
    supported on the whole real line.

    A prior is evaluated as ``dist.logpdf(transform.inverse(z))``, so the
    distribution must be defined everywhere the transform can land: the
    distribution's support has to contain the transform's. A bounded family
    therefore needs a transform that constrains to it, and taking the identity
    default with one is rejected here rather than as a bare support mismatch,
    since this is the only place that still knows the transform was omitted.

    ``lkj_chol`` with ``cholesky_corr`` is the one pairing whose halves share a
    parameter: ``K`` is copied from the distribution when the transform omits
    it, and a mismatch between the two is an error.
    """
    dist = get_distribution(distribution)
    _transform = get_transform(transform)
    param_dict = get_dist_params(distribution)

    if not all(param in param_dict for param in parameters):
        raise ValueError(
            f"Unrecognized parameters for distribution {distribution}. Expected parameters: {param_dict.keys()}. Received parameters: {parameters.keys()}"
        )
    params_override = param_dict | parameters
    dist_inst = dist(**params_override)
    transform_config = dict(transform_kwargs or {})
    if (
        distribution == "lkj_chol"
        and transform == "cholesky_corr"
        and "K" not in transform_config
    ):
        transform_config["K"] = params_override["K"]
    if (
        distribution == "lkj_chol"
        and transform == "cholesky_corr"
        and transform_config.get("K") != params_override["K"]
    ):
        raise ValueError(
            "CholeskyCorrTransform must use the same K as the LKJChol distribution."
        )
    transform_inst = _transform(**transform_config)
    if transform is None and not (dist_inst.support << transform_inst.support):
        raise ValueError(
            f"No transform given, so the prior takes the identity over "
            f"{transform_inst.support}, but {distribution!r} is supported only on "
            f"{dist_inst.support}. Pass a transform constraining to that support."
        )
    prior = Prior(dist=dist_inst, transform=transform_inst)
    return prior
