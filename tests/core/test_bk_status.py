# SPDX-FileCopyrightText: 2026 Ege Güney Kıymaç
#
# SPDX-License-Identifier: MIT

# type: ignore
"""Blanchard-Kahn reporting: the silent path and the warn path."""

from __future__ import annotations

import warnings
from pathlib import Path

import pytest

from SymbolicDSGE.core import BKStatus, parse_config, compile_model, solve_model

MODELS = Path(__file__).resolve().parents[1] / "fixtures" / "models"


def _compiled(name: str):
    model = parse_config(MODELS / name)
    return model, compile_model(model)


@pytest.fixture(scope="module")
def gali():
    return _compiled("gali_2015.yaml")


def _params(config, **overrides) -> dict[str, float]:
    params = {
        str(name): float(value) for name, value in config.calibration.parameters.items()
    }
    params.update(overrides)
    return params


@pytest.mark.parametrize("order", [1, 2])
def test_determinate_solve_is_silent(gali, order):
    config, compiled = gali
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        solved = solve_model(
            config, compiled=compiled, parameters=_params(config), order=order
        )
    assert solved.stab is BKStatus.DETERMINATE
    assert solved.is_determinate is True
    assert "unique and stable" in solved.stab.message


# Gali (2015) is determinate as calibrated. A passive Taylor rule leaves a
# forward-looking variable unpinned, one violation off one parameter.
@pytest.mark.parametrize("order", [1, 2])
def test_indeterminacy_warns_and_returns(gali, order):
    config, compiled = gali
    with pytest.warns(UserWarning, match="INDETERMINATE") as record:
        solved = solve_model(
            config,
            compiled=compiled,
            parameters=_params(config, phi_pi=0.5),
            order=order,
        )
    assert BKStatus.INDETERMINATE.message in str(record[0].message)
    assert solved.stab is BKStatus.INDETERMINATE
    assert solved.is_determinate is False
