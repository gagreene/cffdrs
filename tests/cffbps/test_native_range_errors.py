"""Exercise error mapping on both direct native FBP bindings."""

import numpy as np
import pytest

from cffdrs.cffbps.common.input_ranges import InputRangeError

native = pytest.importorskip('cffdrs._rust')


# ---- native range error tests ----

def test_native_range_error_constructor_and_setters():
    defaults = dict(fuel_type=2, lat=53, long=-115, elevation=200, slope=0, aspect=0, pc=50,
                    pdf=35, gfl=0.35, gcf=80, ws=10, wd=120, ffmc=90, bui=65, wx_date=20230615)
    with pytest.raises(InputRangeError) as error:
        native.FbpGrid(**(defaults | {'ws': -9999}))
    assert error.value.args == ('ws', (0., None), 1, ((),), (-9999.,), (-9999.,))

    fuel = np.array([[2, 0, 2], [2, 20, 19]], dtype=np.int32)
    wind = np.array([[4, -9999, 4], [4, 4, 4]])
    grid = native.FbpGrid(**(defaults | {'fuel_type': fuel, 'ws': wind}))
    with pytest.raises(InputRangeError) as error:
        grid.set_fuel(np.full_like(fuel, 2))
    assert error.value.indices == ((0, 1),)
    with pytest.raises(InputRangeError) as error:
        grid.set('ws', -9999)
    assert error.value.count == 5
    assert error.value.indices == ((0, 0), (0, 2), (1, 0), (1, 1), (1, 2))
    assert error.value.values == (-9999.,) * 5
    with pytest.raises(ValueError, match='shape') as shape_error:
        grid.set('ws', np.zeros(6))
    assert type(shape_error.value) is ValueError


def test_native_range_error_stateless_rectangular_strided_grid():
    fuel = np.full((2, 3), 2, dtype=np.int32)
    field = np.ones((2, 3))
    wind = np.array([[4., -9999.], [4., 4.], [-9999., 4.]]).T
    with pytest.raises(InputRangeError) as error:
        native.run_fbp_grid(fuel, field, field, field, field, field, field, field, wind, field,
                            20230615, 90., 65., 35., 0.35, 50.)
    assert error.value.args == ('ws', (0., None), 2, ((0, 2), (1, 0)), (-9999., -9999.), (-9999.,))
