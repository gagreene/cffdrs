"""Select the complete FBP and FWI engine for ordinary Python calls."""

from dataclasses import dataclass
from functools import WRAPPER_ASSIGNMENTS, partial, wraps
from importlib import import_module
from threading import RLock
from types import ModuleType


@dataclass(frozen=True)
class _Engine:
    name: str
    fbp: type
    fwi: ModuleType
    explicit: bool


_engine: _Engine | None = None
_lock = RLock()

# Keep the callable's actual module so pickle and multiprocessing can locate it.
wrap_backend_function = partial(wraps, assigned=tuple(key for key in WRAPPER_ASSIGNMENTS if key != "__module__"))


def _resolve(name: str, explicit: bool) -> _Engine:
    if name not in ("auto", "python", "rust"):
        raise ValueError("backend must be 'auto', 'python', or 'rust'")
    if name != "python":
        try:
            extension = native_fbp_extension()
            rust_fwi = import_module("cffdrs.cffwis.rust")
            rust_fwi.require_native(extension)
            rust_fbp = import_module("cffdrs.cffbps.rust")
        except (ImportError, OSError) as error:
            if name == "rust":
                raise ImportError(f"Rust FBP and FWI require the cffdrs-fire extension: {error}") from error
        else:
            return _Engine("rust", rust_fbp.FBP, rust_fwi, explicit)

    python_fbp = import_module("cffdrs.cffbps.python")
    python_fwi = import_module("cffdrs.cffwis.python")
    return _Engine("python", python_fbp.FBP, python_fwi, explicit)


def configured_engine() -> _Engine | None:
    """Return an explicit package selection for legacy Python-only operations."""
    with _lock:
        return _engine if _engine is not None and _engine.explicit else None


def get_engine() -> _Engine:
    """Read a consistent snapshot, probing the default engine on first use."""
    global _engine
    with _lock:
        if _engine is None:
            _engine = _resolve("auto", False)
        return _engine


def native_fbp_extension() -> ModuleType:
    """Load the extension and verify the public FBP facade's native dependencies."""
    extension = import_module("cffdrs._rust")
    for symbol in ("FbpGrid", "run_fbp_grid"):
        if not callable(getattr(extension, symbol, None)):
            raise ImportError(f"missing FBP binding {symbol} in cffdrs-fire")
    if not callable(getattr(extension.FbpGrid, "apply_inputs", None)):
        raise ImportError("missing FBP grid input updates in cffdrs-fire")
    if not getattr(extension.FbpGrid, "SUPPORTS_GC", False):
        raise ImportError("missing gc grass curing support in cffdrs-fire. Rebuild or update the native extension")
    return extension


def set_backend(backend: str) -> None:
    """Select 'auto', 'rust', or 'python' for new FBP instances and FWI calls."""
    global _engine
    with _lock:
        _engine = _resolve(backend, True)
