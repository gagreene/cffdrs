"""Choose the FBP backend once, when an instance is initialized.

Automatic package selection uses Rust when both native FBP and FWI are available.
Otherwise the package uses Python. An explicit FBP override selects one instance.
Explicit Python never imports Rust. Threads apply only to Rust and are ignored by
Python. Rust float results agree with Python to rtol 1e-9, and integer results
agree exactly, including the documented conditional missing-value exports.
"""
import importlib
from inspect import signature
from typing import Any

from cffdrs._backend import configured_engine, get_engine, native_fbp_extension, wrap_backend_function

from .common.inputs import OMITTED, resolve_gc, warn_gcf
from .python import FBP as PythonFBP
from .python import fbpMultiprocessArray as _python_multiprocess

_TABLES = {
    'rosParams', 'open_fuel_types', 'non_crowning_fuels', 'fbpCBH_CFL_HT_LUT',
    'csfiVarList', 'rsoVarList', 'cfbVarList', 'cfcVarList', 'cfiVarList', 'ftypes',
}
_RUST_INSTALL = (
    'Rust FBP requires the cffdrs extension: install with pip install cffdrs-fire '
    'or build the checkout with uv sync --extra test --extra dev'
)


def available_backends() -> list[str]:
    """Return importable backends; this explicit query may import Rust and CuPy."""
    backends = ['python']
    # probe the backend modules themselves: cupy alone can be present while the CuPy
    # facade still fails to import (for example without rasterio)
    for name, module in [('rust', 'cffdrs.cffbps.rust'), ('cupy', 'cffdrs.cffbps.cupy')]:
        try:
            if name == 'rust':
                native_fbp_extension()
            importlib.import_module(module)
        except (ImportError, OSError):
            continue
        backends.append(name)
    return backends


@wrap_backend_function(_python_multiprocess)
def fbpMultiprocessArray(*args, **kwargs):
    selection = configured_engine()
    if selection is not None and selection.name == 'rust':
        raise NotImplementedError(
            "Use Rust FBP.initialize(threads=...) for grids or "
            "cffdrs.cffbps.python.fbpMultiprocessArray for Python workers"
        )
    if 'gcf' in kwargs:
        bound = signature(_python_multiprocess).bind(*args, **kwargs)
        arguments = bound.arguments
        arguments['gc'] = resolve_gc(arguments.get('gc', OMITTED), arguments.pop('gcf'))
        return _python_multiprocess(*bound.args, **bound.kwargs)
    return _python_multiprocess(*args, **kwargs)


class AutoFBP:
    """Forward operations to the backend selected at the first initialize.

    Reading or assigning a Python calibration table before initialize pins the
    instance to Python under implicit auto. With an explicitly selected Rust
    package engine, initialize a calibrated instance with backend='python'.
    The selected backend persists across repeated initialize calls. A conflicting
    explicit backend request raises ValueError. Unsupported Rust operations fail
    with advice to create an instance using backend='python'; there is no replay
    or computation fallback.
    """

    def __getattr__(self, name: str) -> Any:
        # read the delegate through object.__getattribute__: copy and pickle probe an instance whose
        # state is not restored yet, and self._backend would re-enter this method forever
        try:
            backend = object.__getattribute__(self, '_backend')
            in_use = object.__getattribute__(self, '_backend_in_use')
        except AttributeError:
            raise AttributeError(name) from None
        if name == 'gcf':
            warn_gcf()
            name = 'gc'
        if name in _TABLES:
            if in_use == 'rust':
                raise AttributeError(f"{name} is a Python table; use backend='python'")
            if in_use is None:
                object.__setattr__(self, '_python_pinned', True)
        return getattr(backend, name)

    def __init__(self) -> None:
        object.__setattr__(self, '_backend', PythonFBP())
        object.__setattr__(self, '_backend_in_use', None)
        object.__setattr__(self, '_python_pinned', False)

    def __setattr__(self, name: str, value: Any) -> None:
        if name == 'gcf':
            warn_gcf()
            name = 'gc'
        if name == 'backend_in_use':
            raise AttributeError('backend_in_use is read-only')
        if name.startswith('_'):
            object.__setattr__(self, name, value)
            return
        if name in _TABLES:
            if self._backend_in_use == 'rust':
                raise AttributeError(f"{name} is a Python table; use backend='python'")
            if self._backend_in_use is None:
                object.__setattr__(self, '_python_pinned', True)
        setattr(self._backend, name, value)

    @property
    def backend_in_use(self) -> str | None:
        """None before successful initialization, then 'python' or 'rust'."""
        return self._backend_in_use

    def getCBH_CFL(self, ftype=None, cbh=None, cfl=None):
        """Run the canopy lookup; Rust overrides use setParams after this stage."""
        if self._backend_in_use == 'rust' and any(value is not None for value in (ftype, cbh, cfl)):
            raise NotImplementedError(
                "getCBH_CFL overrides require backend='python'; "
                "on Rust use setParams({'cbh': ..., 'cfl': ...}) after this stage"
            )
        return self._backend.getCBH_CFL(ftype=ftype, cbh=cbh, cfl=cfl)

    def initialize(self, fuel_type=None, wx_date=None, lat=None, long=None, elevation=None,
                   slope=None, aspect=None, ws=None, wd=None, ffmc=None, bui=None,
                   pc=50, pdf=35, gfl=OMITTED, gc=OMITTED, d0=None, dj=None, out_request=None,
                   convert_fuel_type_codes=False, percentile_growth=50, fmc=None, *, backend='auto', threads=1,
                   out_of_range='error', temp=None, rh=None, cheney_mf_override=None, gcf=OMITTED):
        """Initialize with Python's inputs plus a fixed backend and Rust threads.

        Auto uses the package default. Under implicit auto, accessing a Python
        calibration table pins this instance to Python. If an explicit package
        selection resolves to Rust, initialize the calibrated model with
        backend='python'. A forced Rust request requires the FBP extension.
        Reinitialization resets model inputs while retaining the chosen backend.
        ``threads`` is used by Rust only: 1 (default) uses the calling thread, 0 uses every
        available core, and Python ignores it. ``out_of_range`` selects strict
        validation ('error') or reported clipping ('clip').
        """
        gc = resolve_gc(gc, gcf)
        if backend not in ('auto', 'python', 'rust'):
            raise ValueError("backend must be 'auto', 'python', or 'rust'")
        chosen = self._backend_in_use
        if chosen is not None and backend not in ('auto', chosen):
            raise ValueError(
                f"Backend was chosen once as {chosen!r}; cannot switch. "
                "Create a new FBP instance; use backend='python' for table calibration."
            )
        candidate = self._backend
        if chosen is None:
            chosen = 'python'
            selection = None
            if backend == 'auto':
                selection = configured_engine() if self._python_pinned else get_engine()
            if self._python_pinned and (backend == 'rust' or selection is not None and selection.name == 'rust'):
                raise ValueError("Calibration tables pin this instance to backend='python'")
            if selection is not None and selection.name == 'rust':
                candidate = selection.fbp()
                chosen = 'rust'
            elif backend == 'rust':
                try:
                    native_fbp_extension()
                except (ImportError, OSError) as error:
                    raise ImportError(f'{_RUST_INSTALL}. {error}') from error
                else:
                    # Import errors from the facade and errors during calculation
                    # propagate; only an unavailable extension permits fallback.
                    from .rust import FBP as RustFBP
                    candidate = RustFBP()
                    chosen = 'rust'
        kwargs = dict(
            fuel_type=fuel_type, wx_date=wx_date, lat=lat, long=long, elevation=elevation,
            slope=slope, aspect=aspect, ws=ws, wd=wd, ffmc=ffmc, bui=bui, pc=pc, pdf=pdf,
            gfl=gfl, gc=gc, d0=d0, dj=dj, fmc=fmc, out_request=out_request,
            convert_fuel_type_codes=convert_fuel_type_codes, percentile_growth=percentile_growth,
            out_of_range=out_of_range,
        )
        if chosen == 'rust':
            kwargs['threads'] = threads
        kwargs.update(temp=temp, rh=rh, cheney_mf_override=cheney_mf_override)
        candidate.initialize(**kwargs)
        object.__setattr__(self, '_backend', candidate)
        object.__setattr__(self, '_backend_in_use', chosen)

    def runFBP(self, block=None):
        """Run the chosen backend; Rust does not support Python block processing."""
        if self._backend_in_use == 'rust' and block is not None:
            raise NotImplementedError("block processing requires backend='python'; Rust uses threads")
        return self._backend.runFBP(block=block)
