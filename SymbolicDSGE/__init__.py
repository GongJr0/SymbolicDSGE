# SPDX-FileCopyrightText: 2026 Ege Güney Kıymaç
#
# SPDX-License-Identifier: MIT

"""SymbolicDSGE: A broad DSGE modeling library.

This package provides YAML-based model specifications, symbolic parsing and manipulation,
linearization, first- and second-order solution methods, OBCs via OccBin, simulations/IRFs,
Bayesian and frequentist estimation, and a Monte Carlo experiment framework.

Additionally, the library allows bundling complete experiments into single files for easy sharing and reproducibility.
"""

# === Initialize OpenBLAS received as a wheel ===
# Must be imported before everything else and in the root __init__.py
# file to ensure no import path can initialize an extension before BLAS is resolved.
import sdsge_openblas

del sdsge_openblas  # remove from public namespace

from .core import (
    ModelConfig,
    Shock,
    ShockPath,
    SolvedModel,
    CompiledModel,
    BKStatus,
    parse_config,
    compile_model,
    solve_model,
)
from .filters import LinearKalman, ExtendedKalman, UnscentedKalman
from .estimation import Estimator, NelderMead, LBFGSB, make_prior
from .bundle import BundleBuilder, load_bundle
from . import utils

__all__ = [
    # Containers
    "ModelConfig",
    "CompiledModel",
    "SolvedModel",
    # BK error enum
    "BKStatus",
    # Core parse/solve API
    "parse_config",
    "compile_model",
    "solve_model",
    # Shock API,
    "Shock",
    "ShockPath",
    # Filtering API
    "LinearKalman",
    "ExtendedKalman",
    "UnscentedKalman",
    # Estimation API
    "Estimator",
    "NelderMead",
    "LBFGSB",
    "make_prior",
    # .sdsge bundle API
    "BundleBuilder",
    "load_bundle",
    # Math utils/FRED data
    "utils",
]
