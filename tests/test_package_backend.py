"""Public process-wide FBP and FWI engine selection."""

import pickle
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from textwrap import dedent
from threading import Barrier
from types import SimpleNamespace

import pytest

import cffdrs
from cffdrs import _backend


# ---- backend selection ----
def test_concurrent_selections_publish_complete_pairs(monkeypatch):
    monkeypatch.setattr(_backend, "_engine", None)
    barrier = Barrier(2)

    def select(name):
        barrier.wait(timeout=10)
        cffdrs.set_backend(name)
        engine = _backend.get_engine()
        assert engine.name in engine.fbp.__module__.split(".")
        assert engine.fwi.__name__.endswith("." + engine.name)

    with ThreadPoolExecutor(max_workers=2) as executor:
        list(executor.map(select, ("rust", "python")))


def test_explicit_rust_selects_both_systems():
    script = dedent("""
        import cffdrs
        from cffdrs.cffbps import FBP, fbpMultiprocessArray
        from cffdrs.cffwis import dailyFWI
        from cffdrs.cffwis import python
        from unittest.mock import patch

        args = dict(fuel_type=2, wx_date=20260715, lat=52., long=-115., elevation=800.,
                    slope=10., aspect=180., ws=20., wd=270., ffmc=90., bui=80.)
        cffdrs.set_backend("python")
        old = FBP()
        old.initialize(**args)
        cffdrs.set_backend("rust")
        new = FBP()
        new.initialize(**args)
        assert (old.backend_in_use, new.backend_in_use) == ("python", "rust")
        with patch.object(python, "dailyFWI", side_effect=AssertionError("replayed")):
            assert dailyFWI(5., 0.) == 1.
        try:
            fbpMultiprocessArray(**args)
        except NotImplementedError:
            pass
        else:
            raise AssertionError("accepted multiprocessing with explicit Rust selection")
    """)
    subprocess.run([sys.executable, "-c", script], check=True)


def test_fwi_only_extension_cannot_be_selected_for_fbp(monkeypatch):
    from cffdrs.cffbps import FBP, available_backends

    monkeypatch.setitem(sys.modules, "cffdrs._rust", SimpleNamespace(cffwis=object()))
    assert "rust" not in available_backends()
    with pytest.raises(ImportError, match="cffdrs-fire"):
        FBP().initialize(backend="rust")


def test_missing_native_engine_and_explicit_python():
    script = dedent("""
        import sys
        import cffdrs
        from cffdrs.cffwis import dailyFWI
        cffdrs.set_backend("python")
        assert "cffdrs._rust" not in sys.modules
        assert dailyFWI(5., 0.) == 1.
        sys.modules["cffdrs._rust"] = None
        cffdrs.set_backend("auto")
        try:
            cffdrs.set_backend("rust")
        except ImportError as error:
            assert "cffdrs-fire" in str(error)
        else:
            raise AssertionError("selected unavailable engine")
        assert dailyFWI(5., 0.) == 1.
    """)
    subprocess.run([sys.executable, "-c", script], check=True)


def test_package_rust_requires_explicit_python_override_for_calibration(monkeypatch):
    from cffdrs.cffbps import FBP

    monkeypatch.setattr(_backend, "_engine", None)
    cffdrs.set_backend("auto")
    calibrated = FBP()
    _ = calibrated.rosParams
    args = dict(fuel_type=2, wx_date=20260715, lat=52., long=-115., elevation=800.,
                slope=10., aspect=180., ws=20., wd=270., ffmc=90., bui=80.)
    with pytest.raises(ValueError, match="backend='python'"):
        calibrated.initialize(**args)
    calibrated.initialize(**args, backend="python")
    assert calibrated.backend_in_use == "python"
    assert _backend.get_engine().name == "rust"


@pytest.mark.parametrize("partial", [
    SimpleNamespace(FbpGrid=object, run_fbp_grid=lambda: None),
    SimpleNamespace(cffwis=SimpleNamespace(API_VERSION=1)),
])
def test_partial_extension_never_selects_mixed_engine(monkeypatch, partial):
    monkeypatch.setattr(_backend, "_engine", None)
    monkeypatch.setitem(sys.modules, "cffdrs._rust", partial)
    cffdrs.set_backend("auto")
    selected = _backend.get_engine()
    assert selected.name == "python"
    with pytest.raises(ImportError, match="cffdrs-fire"):
        cffdrs.set_backend("rust")
    assert _backend.get_engine() is selected


def test_stale_fbp_extension_falls_back_before_initialization(monkeypatch):
    native = _backend.native_fbp_extension()

    class OldGrid:
        apply_inputs = native.FbpGrid.apply_inputs

    stale = SimpleNamespace(FbpGrid=OldGrid, run_fbp_grid=native.run_fbp_grid, cffwis=native.cffwis)
    monkeypatch.setattr(_backend, '_engine', None)
    monkeypatch.setitem(sys.modules, 'cffdrs._rust', stale)
    cffdrs.set_backend('auto')
    assert _backend.get_engine().name == 'python'
    with pytest.raises(ImportError, match='grass curing'):
        cffdrs.set_backend('rust')


def test_unknown_selector_preserves_python():
    script = dedent("""
        import cffdrs
        from cffdrs.cffwis import dailyBUI
        cffdrs.set_backend("python")
        try:
            cffdrs.set_backend("gpu")
        except ValueError:
            pass
        else:
            raise AssertionError("accepted unknown backend")
        assert dailyBUI(0., 0.) == 0.
    """)
    subprocess.run([sys.executable, "-c", script], check=True)


# ---- callable identity ----
def test_backend_forwarders_pickle_as_their_own_functions():
    from cffdrs.cffbps import fbpMultiprocessArray
    from cffdrs.cffwis import dailyFWI, rust

    for function in (dailyFWI, rust.dailyFWI, fbpMultiprocessArray):
        assert pickle.loads(pickle.dumps(function)) is function
