# SPDX-FileCopyrightText: 2026 Ege Güney Kıymaç
#
# SPDX-License-Identifier: MIT

"""Monte-Carlo pipelines: public API.

Step factories live in :mod:`SymbolicDSGE.monte_carlo.step_factories`. Result serialization helpers
live in :mod:`SymbolicDSGE.monte_carlo.serialize`. This namespace exposes the
types and entry points needed to build, run, and inspect pipelines in code.
"""

from .core import MCPipeline
from .custom_op import (
    NumbaCustomFunc,
    custom_transform,
)
from .mc_constructs import (
    MCStep,
    OpType,
)
from .shock_native import replication_shocks

__all__ = [
    # pipeline
    "MCPipeline",
    # step constructs (custom-op authoring surface)
    "MCStep",
    "OpType",
    "custom_transform",
    "NumbaCustomFunc",
    # reproducing one replication
    "replication_shocks",
]
