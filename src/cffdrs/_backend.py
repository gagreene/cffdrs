"""Select the complete FBP and FWI engine for ordinary Python calls."""

from dataclasses import dataclass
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


def _resolve(name: str, explicit: bool) -> _Engine:
    if name not in ("auto", "python", "rust"):
        raise ValueError("backend must be 'auto', 'python', or 'rust'")
    if name != "python":
        try:
            extension = import_module("cffdrs._rust")
            for symbol in ("FbpGrid", "run_fbp_grid"):
                if not callable(getattr(extension, symbol, None)):
                    raise ImportError(f"missing FBP binding {symbol}")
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


def set_backend(backend: str) -> None:
    """Select 'auto', 'rust', or 'python' for new FBP instances and FWI calls."""
    global _engine
    with _lock:
        _engine = _resolve(backend, True)
