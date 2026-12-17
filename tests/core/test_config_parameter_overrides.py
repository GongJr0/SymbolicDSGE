# SPDX-FileCopyrightText: 2026 Ege Güney Kıymaç
#
# SPDX-License-Identifier: MIT
"""Parameter overrides on ``ModelConfig``: a mapping, keywords, or both."""

from copy import deepcopy

import pytest
import sympy as sp

from SymbolicDSGE.core.model_parser import ModelParser


def test_with_parameters_takes_keywords(parsed_test):
    copy = parsed_test.with_parameters(beta=0.5, kappa=0.1)

    assert copy.calibration.parameters["beta"] == 0.5
    assert copy.calibration.parameters["kappa"] == 0.1
    assert parsed_test.calibration.parameters["beta"] == 0.99


def test_keywords_override_the_mapping(parsed_test):
    # An estimated point with one manual override: the keyword is applied last.
    copy = parsed_test.with_parameters({sp.Symbol("beta"): 0.9, "sigma": 2.0}, beta=0.5)

    assert copy.calibration.parameters["beta"] == 0.5
    assert copy.calibration.parameters["sigma"] == 2.0
    assert len(copy.calibration.parameters) == len(parsed_test.calibration.parameters)


def test_with_parameters_without_overrides_copies(parsed_test):
    copy = parsed_test.with_parameters()

    assert copy is not parsed_test
    assert dict(copy.calibration.parameters) == dict(parsed_test.calibration.parameters)


def test_unknown_keyword_raises(parsed_test):
    with pytest.raises(KeyError, match="not_a_parameter"):
        parsed_test.with_parameters(beta=0.5, not_a_parameter=1.0)


LOCALS_MODEL = """
name: locals
variables: [x]
shocks: [e]
equations:
  model:
    law: "x(t) = rho*x(t-1) + k*e"
calibration:
  parameters:
    rho: 0.5
    a: 2.0
    k: 2*a + 1
  shocks:
    std:
      e: a
"""


def test_overriding_a_local_names_what_it_is_built_from():
    config = ModelParser.from_string(LOCALS_MODEL).get()

    with pytest.raises(KeyError, match=r"'k' = 2\*a \+ 1, built from \['a'\]"):
        config.with_parameters(k=3.0)


def test_update_parameters_takes_keywords(parsed_test):
    config = deepcopy(parsed_test)
    config.lock()

    config.update_parameters({"sigma": 2.0}, beta=0.5)

    assert config.calibration.parameters["beta"] == 0.5
    assert config.calibration.parameters["sigma"] == 2.0
    assert config.is_locked
