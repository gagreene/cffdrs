"""Whole-raster range diagnostics for the Python multiprocessing driver."""

import numpy as np
import pytest

from cffdrs.cffbps import InputRangeError, InputRangeWarning
from cffdrs.cffbps.python import parallel


def _grid_inputs():
    return dict(fuel_type=np.full((1, 2, 2), 2), wx_date=20230715, lat=55.0, long=-110.0,
                elevation=100.0, slope=0.0, aspect=0.0, wd=14.0, ffmc=90.0, bui=80.0,
                ws=np.array([[[20.0, -9999.0], [20.0, -20.0]]]), out_request=['hros'],
                block_size=1)


# ---- input ranges ----

def test_multiprocessing_rejects_before_starting_workers(monkeypatch):
    def fail_to_start(*args, **kwargs):
        pytest.fail("range validation must precede pool creation")

    monkeypatch.setattr(parallel, "Pool", fail_to_start)
    with pytest.raises(InputRangeError) as caught:
        parallel.fbpMultiprocessArray(**_grid_inputs())
    assert caught.value.input_name == "ws"
    assert caught.value.count == 2
    assert caught.value.indices == ((0, 0, 1), (0, 1, 1))


def test_multiprocessing_clip_reports_once_for_the_grid(monkeypatch):
    class InlinePool:
        def __init__(self, size):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def close(self):
            pass

        def join(self):
            pass

        def starmap(self, function, inputs):
            return [function(*args) for args in inputs]

    monkeypatch.setattr(parallel, "Pool", InlinePool)
    with pytest.warns(InputRangeWarning) as caught:
        actual = parallel.fbpMultiprocessArray(**_grid_inputs(), out_of_range="clip")
    assert len(caught) == 1
    assert caught[0].message.diagnostic.count == 2
    valid = _grid_inputs()
    valid["ws"] = valid["ws"].clip(min=0.0)
    expected = parallel.fbpMultiprocessArray(**valid)
    np.testing.assert_array_equal(actual, expected)
