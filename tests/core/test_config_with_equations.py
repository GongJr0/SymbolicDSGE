# SPDX-FileCopyrightText: 2026 Ege Güney Kıymaç
#
# SPDX-License-Identifier: MIT
"""``ModelConfig.with_equations``: replacing model equations on a parsed config."""

import pytest
import sympy as sp

from SymbolicDSGE.core.expr_namespace import TIME
from SymbolicDSGE.core.model_parser import ModelParser

MODEL = """
name: policy
variables: [x, r]
shocks: [e]
equations:
  model:
    law: "x(t) = rho*x(t-1) + e"
    policy: "{policy}"
calibration:
  parameters:
    rho: 0.5
    phi: 1.5
    a: 2.0
    k: 2*a
  shocks:
    std:
      e: a
"""


def _parse(policy="r(t) = phi*x(t)"):
    return ModelParser.from_string(MODEL.format(policy=policy)).get()


@pytest.mark.parametrize(
    "policy",
    ["r(t) = phi*x(t-1)", "r(t) = k*x(t)"],
    ids=["base-parameter", "local-parameter"],
)
def test_a_string_parses_as_the_same_line_in_yaml(policy):
    replaced = _parse().with_equations(policy=policy)
    reference = _parse(policy)

    assert dict(replaced.equations.model) == dict(reference.equations.model)
    assert replaced.token == reference.token


def test_takes_a_sympy_equation():
    config = _parse()
    x, r = config.variables
    phi = sp.Symbol("phi")

    replaced = config.with_equations(policy=sp.Eq(r(TIME), phi * x(TIME - 1)))

    assert (
        replaced.equations.model["policy"]
        == _parse("r(t) = phi*x(t-1)").equations.model["policy"]
    )


def test_keywords_override_the_mapping():
    replaced = _parse().with_equations(
        {"policy": "r(t) = rho*x(t)"}, policy="r(t) = phi*x(t-1)"
    )

    assert (
        replaced.equations.model["policy"]
        == _parse("r(t) = phi*x(t-1)").equations.model["policy"]
    )


def test_leaves_the_source_in_place():
    config = _parse()
    before = config.equations.model["policy"]

    replaced = config.with_equations(policy="r(t) = phi*x(t-1)")

    assert config.equations.model["policy"] == before
    assert replaced.token != config.token


def test_unknown_equation_name_raises():
    with pytest.raises(KeyError, match="taylor"):
        _parse().with_equations(taylor="r(t) = phi*x(t)")


def test_unknown_symbol_is_rejected():
    with pytest.raises(ValueError, match="zeta"):
        _parse().with_equations(policy="r(t) = zeta*x(t)")
