# SPDX-FileCopyrightText: 2026 Ege Güney Kıymaç
#
# SPDX-License-Identifier: MIT

"""The native extensions reach the ``sdsge-openblas`` library.

``blas_config`` calls into the library from ``_core``, so the call exercises
the link and the loader together. The version check tells the wheel's library
apart from any other OpenBLAS already loaded in the process.
"""

import sdsge_openblas

from SymbolicDSGE.utils import blas_config


def test_extensions_reach_the_installed_sdsge_openblas():
    assert sdsge_openblas.__version__ in blas_config()
