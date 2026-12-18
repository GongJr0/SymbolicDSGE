---
tags:
    - doc
---
# Utilities

```python
from SymbolicDSGE.utils import FRED, math_utils, blas_config
```

The `utils` subpackage holds helpers around a model workflow: data retrieval, series transformations, and build diagnostics.

__Public Members:__

| __Member__ | __Description__ |
|:-----------|----------------:|
| [`FRED`](FRED.md) | Time series retrieval from the FRED database. |
| [`math_utils`](math_utils.md) | Hodrick-Prescott filters and series transformations. |
| `blas_config() -> str` | Configuration of the OpenBLAS build the native kernels call. |
