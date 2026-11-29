"""cffdrs — Canadian Forest Fire Danger Rating System tools.

Subpackages / modules:
- ``cffdrs.cffbps``          Fire Behavior Prediction System (FBP)
- ``cffdrs.cffbps.python``   Explicit Python reference backend
- ``cffdrs.cffbps.common``   Shared FBP constants and input helpers
- ``cffdrs.cffbps.cupy``     Experimental CuPy backend
- ``cffdrs.cffwis``          Fire Weather Index System (FWI) with NumPy and Rust backends
- ``cffdrs.diurnal_ffmc_lawson``  Diurnal FFMC (Lawson) interpolation

Select the CPU engine for both systems with ``cffdrs.set_backend('auto')``,
``cffdrs.set_backend('python')``, or ``cffdrs.set_backend('rust')``.
Automatic selection uses Rust when both native backends are available.
"""
from importlib.metadata import PackageNotFoundError, version

from ._backend import set_backend as set_backend

try:
    __version__ = version("cffdrs-fire")
except PackageNotFoundError:  # fresh checkout that has never been installed
    __version__ = "0.0.0+unknown"
