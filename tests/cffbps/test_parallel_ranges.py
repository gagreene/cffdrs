"""Whole-raster range diagnostics for the Python multiprocessing driver."""

import numpy as np
import pytest

from cffdrs.cffbps import InputRangeError, InputRangeWarning
from cffdrs.cffbps.python import parallel

# ---- helpers ----

class InlinePool:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def __init__(self, size):
        pass

    def close(self):
        pass

    def join(self):
        pass

    def starmap(self, function, inputs):
        return [function(*args) for args in inputs]


def _grid_inputs():
    return dict(fuel_type=np.full((1, 2, 2), 2), wx_date=20230715, lat=55.0, long=-110.0,
                elevation=100.0, slope=0.0, aspect=0.0, wd=14.0, ffmc=90.0, bui=80.0,
                ws=np.array([[[20.0, -9999.0], [20.0, -20.0]]]), out_request=['hros'],
                block_size=1)


# ---- input ranges ----

@pytest.mark.parametrize("field", ["d0", "dj"])
@pytest.mark.parametrize("shape", [(1, 1, 2), (1, 3, 2)])
def test_multiprocessing_rejects_misaligned_override_grids(monkeypatch, field, shape):
    def fail_to_start(*args, **kwargs):
        pytest.fail("shape validation must precede pool creation")

    monkeypatch.setattr(parallel, "Pool", fail_to_start)
    args = _grid_inputs()
    args["ws"] = args["ws"].clip(min=0.0)
    args[field] = np.full(shape, 120)
    with pytest.raises(ValueError, match="All arrays must have the same dimensions"):
        parallel.fbpMultiprocessArray(**args)


def test_multiprocessing_rejects_before_starting_workers(monkeypatch):
    def fail_to_start(*args, **kwargs):
        pytest.fail("range validation must precede pool creation")

    monkeypatch.setattr(parallel, "Pool", fail_to_start)
    with pytest.raises(InputRangeError) as caught:
        parallel.fbpMultiprocessArray(**_grid_inputs())
    assert caught.value.input_name == "ws"
    assert caught.value.count == 2
    assert caught.value.indices == ((0, 0, 1), (0, 1, 1))


def test_override_only_raster_still_reports_grid_coordinates():
    args = _grid_inputs() | {"fuel_type": 2, "ws": -9999.0, "d0": np.full((1, 2, 2), 120)}
    with pytest.raises(InputRangeError) as caught:
        parallel.fbpMultiprocessArray(**args)
    assert caught.value.count == 4
    assert caught.value.indices == ((0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1))


def test_multiprocessing_clip_reports_once_for_the_grid(monkeypatch):
    monkeypatch.setattr(parallel, "Pool", InlinePool)
    with pytest.warns(InputRangeWarning) as caught:
        actual = parallel.fbpMultiprocessArray(**_grid_inputs(), out_of_range="clip")
    assert len(caught) == 1
    assert caught[0].message.diagnostic.count == 2
    valid = _grid_inputs()
    valid["ws"] = valid["ws"].clip(min=0.0)
    expected = parallel.fbpMultiprocessArray(**valid)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("field", ["d0", "dj"])
def test_multiprocessing_preserves_cells_in_override_only_rasters(monkeypatch, field):
    monkeypatch.setattr(parallel, "Pool", InlinePool)
    values = np.array([[[120, 160], [195, 215]]])
    args = _grid_inputs() | {field: values, "fuel_type": 2, "ws": 20.0, "out_request": ["fmc"], "block_size": 2}
    actual = parallel.fbpMultiprocessArray(**args)
    expected = parallel.fbpMultiprocessArray(**(args | {"fuel_type": np.full(values.shape, 2)}))
    np.testing.assert_array_equal(actual, expected)
    assert np.unique(actual[0]).size > 1


def test_multiprocessing_reuses_valid_input_buffers(monkeypatch):
    class PoolStart(Exception):
        pass

    args = _grid_inputs()
    args["ws"] = args["ws"].clip(min=0.0).astype(np.float32)
    split_arrays = []
    gen_blocks = parallel._gen_blocks

    def track(array, block_size, stride):
        split_arrays.append(array)
        return gen_blocks(array, block_size, stride)

    def stop_at_start(size):
        raise PoolStart

    monkeypatch.setattr(parallel, "_gen_blocks", track)
    monkeypatch.setattr(parallel, "Pool", stop_at_start)
    with pytest.raises(PoolStart):
        parallel.fbpMultiprocessArray(**args)
    assert any(array is args["ws"] for array in split_arrays)


@pytest.mark.parametrize('block_size', [0, -2])
def test_multiprocessing_rejects_nonpositive_block_size(monkeypatch, block_size):
    def fail_to_start(*args, **kwargs):
        pytest.fail('invalid block size must be rejected before starting workers')

    monkeypatch.setattr(parallel, 'Pool', fail_to_start)
    args = _grid_inputs() | {'ws': 20., 'block_size': block_size}
    with pytest.raises(ValueError, match='block_size must be positive'):
        parallel.fbpMultiprocessArray(**args)
