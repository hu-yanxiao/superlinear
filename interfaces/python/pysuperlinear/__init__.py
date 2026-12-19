"""superlinear's native C++ inference, without subprocesses or CFG files."""

def _select_cpu():
    import os
    from importlib.util import find_spec
    if os.environ.get("PYSUPERLINEAR_DISABLE_AVX2") == "1":
        return
    if find_spec(__name__ + "._cpu") is not None:
        from ._cpu import avx2_fma
        if avx2_fma:
            # Keep the same import name and pybind11 type in every backend.
            # Only this package's search path changes, never sys.path.
            __path__.insert(0, os.path.join(os.path.dirname(__file__), "_avx2"))


_select_cpu()
del _select_cpu

from ._core import SuperlinearModel
from .calculator import SuperlinearCalculator

__all__ = ["SuperlinearModel", "SuperlinearCalculator"]
__version__ = "0.2.0"
