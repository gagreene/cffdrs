"""Range validation and diagnostics for caller-supplied FBP inputs."""

from __future__ import annotations

from dataclasses import dataclass
from math import prod
from typing import Literal
from warnings import warn

import numpy as np
from numpy import ma

RangePolicy = Literal['error', 'clip']
Range = tuple[float, float | None]
Cell = tuple[int, ...]
Number = int | float

# Keep these rules in parity with the native defaults and the README.
# Entries are the inclusive lower and upper bounds and absolute tolerance.
_RANGE_RULES = {
    'aspect': (0.0, 360.0, 5e-5),
    'bui': (0.0, None, 1e-6),
    'ffmc': (0.0, 101.0, 1e-5),
    'gc': (0.0, 100.0, 1e-5),
    'gfl': (0.0, None, 1e-6),
    'lat': (-90.0, 90.0, 5e-5),
    'long': (-180.0, 180.0, 5e-5),
    'pc': (0.0, 100.0, 1e-5),
    'pdf': (0.0, 100.0, 1e-5),
    'slope': (0.0, None, 1e-6),
    'wd': (0.0, 360.0, 5e-5),
    'ws': (0.0, None, 1e-6),
}
_FLAT_ASPECT = -1.0
_FLOAT_NODATA = -3.4028235e38
_FLOAT32_NODATA = float(np.float32(_FLOAT_NODATA))
_NODATA = (-9999, _FLOAT_NODATA, 32767, 65535)
_SAMPLE_SIZE = 5


@dataclass(frozen=True, slots=True)
class InputRangeClip:
    """A summary of input cells clipped beyond the rounding tolerance."""

    input_name: str
    valid_range: Range
    count: int
    original_range: tuple[Number, Number]
    likely_nodata: tuple[Number, ...] = ()


class InputRangeError(ValueError):
    """A caller input contains values outside its valid range."""

    def __init__(
        self, input_name: str, valid_range: Range, count: int, indices: tuple[Cell, ...],
        values: tuple[Number, ...], likely_nodata: tuple[Number, ...] = (),
    ):
        # Match the constructor arguments so Python can pickle worker exceptions.
        super().__init__(input_name, valid_range, count, indices, values, likely_nodata)
        self.input_name = input_name
        self.valid_range = valid_range
        self.count = count
        self.indices = indices
        self.values = values
        self.likely_nodata = likely_nodata

    def __str__(self) -> str:
        examples = ', '.join(f'{index}={value!r}' for index, value in zip(self.indices, self.values, strict=True))
        message = (f'{self.input_name} has {self.count} invalid cell(s). Expected '
                   f'{_display_range(self.input_name, self.valid_range)}. First cells: {examples}.')
        return message + _nodata_hint(self.likely_nodata)


class InputRangeWarning(UserWarning):
    """A caller opted into clipping and supplied values outside the rounding tolerance."""

    def __init__(self, diagnostic: InputRangeClip):
        super().__init__(diagnostic)
        self.diagnostic = diagnostic

    def __str__(self) -> str:
        item = self.diagnostic
        low, high = item.original_range
        message = (f'Clipped {item.count} {item.input_name} cell(s) with original values between '
                   f'{low!r} and {high!r} to {_display_range(item.input_name, item.valid_range)}.')
        return message + _nodata_hint(item.likely_nodata)


def _display_range(name: str, bounds: Range) -> str:
    low, high = bounds
    if high is None:
        return f'finite values >= {low:g}'
    display = f'[{low:g}, {high:g}]'
    if name == 'aspect':
        display += ' or -1 for flat terrain'
    return display


def _likely_nodata(values: np.ndarray) -> tuple[Number, ...]:
    return tuple(
        candidate
        for candidate in _NODATA
        if np.any(values == candidate)
        or (candidate == _FLOAT_NODATA and np.any(values == _FLOAT32_NODATA))
    )


def _nodata_hint(sentinels: tuple[Number, ...]) -> str:
    if not sentinels:
        return ''
    examples = ', '.join(str(value) for value in sentinels)
    return (f' Possible undeclared raster nodata ({examples}). '
            'Set the raster nodata value or mask those cells before modeling.')


def _sample_cells(shape: tuple[int, ...], mask: np.ndarray | None) -> tuple[Cell, ...]:
    """Return the first eligible cell indices with bounded temporary storage."""
    size = prod(shape)
    if mask is None:
        positions = list(range(min(_SAMPLE_SIZE, size)))
    else:
        positions = []
        chunk = 65536
        for start in range(0, size, chunk):
            offsets = np.flatnonzero(mask.flat[start:start + chunk])
            positions.extend(start + int(offset) for offset in offsets[:_SAMPLE_SIZE - len(positions)])
            if len(positions) == _SAMPLE_SIZE:
                break
    if not shape:
        return ((),) if positions else ()
    return tuple(tuple(int(i) for i in np.unravel_index(position, shape)) for position in positions)


def canonical_input_name(name: str) -> str:
    if name == 'gcf':
        warn_gcf(stacklevel=4)
        return 'gc'
    return name


def parse_range_policy(value: str) -> RangePolicy:
    """Parse the policy used by FBP initialization and input updates."""
    if value == 'error':
        return 'error'
    if value == 'clip':
        return 'clip'
    raise ValueError("out_of_range must be 'error' or 'clip'")


def validate_input_range(
    name: str, value: ma.MaskedArray, *, shape: tuple[int, ...],
    fuel_mask: np.ndarray | None = None, out_of_range: RangePolicy = 'error',
) -> tuple[ma.MaskedArray, InputRangeClip | None]:
    """Validate one coerced field and return the adjusted values and optional clip summary.

    The caller supplies shape-checked data and an optional fuel mask. A scalar can
    arrive as a one-element array broadcast to the model shape. Cells hidden by the
    fuel mask stay in the returned input so fuel updates can validate them when exposed.
    """
    name = canonical_input_name(name)
    rule = _RANGE_RULES.get(name)
    if rule is None:
        return value, None
    lower, upper, tolerance = rule
    data = ma.getdata(value)
    outside = data < lower
    if upper is None:
        outside |= np.isposinf(data)
    else:
        outside |= data > upper
    if not outside.any():
        return value, None
    if name == 'aspect':
        outside &= data != _FLAT_ASPECT
    if value.mask is not ma.nomask:
        outside &= ~ma.getmaskarray(value)

    broadcast = data.size == 1 and data.shape != shape
    if fuel_mask is not None and not broadcast:
        outside &= ~fuel_mask
    if not outside.any():
        return value, None

    candidates = data[outside]
    # The candidate-only conversion makes comparisons independent of NumPy's
    # scalar promotion rules while keeping accepted arrays in their input dtype.
    precise = candidates.astype(np.float64, copy=False)
    rejected = precise < lower - tolerance
    if upper is None:
        rejected |= np.isposinf(precise)
    else:
        rejected |= precise > upper + tolerance
    bad = candidates[rejected]

    visible = None
    count = bad.size
    if broadcast:
        visible = None if fuel_mask is None else ~fuel_mask
        active_count = prod(shape) if visible is None else int(np.count_nonzero(visible))
        if not active_count:
            return value, None
        count *= active_count

    diagnostic = None
    if count:
        bounds = (lower, upper)
        sentinels = _likely_nodata(bad.astype(np.float64, copy=False))
        if out_of_range == 'error' or np.isinf(bad).any():
            if broadcast:
                indices = _sample_cells(shape, visible)
                values = (bad[0].item(),) * len(indices)
            else:
                bad_cells = np.zeros_like(outside)
                bad_cells[outside] = rejected
                indices = _sample_cells(shape, bad_cells)
                values = tuple(data[index].item() for index in indices)
            raise InputRangeError(name, bounds, count, indices, values, sentinels)
        diagnostic = InputRangeClip(name, bounds, count, (bad.min().item(), bad.max().item()), sentinels)

    if broadcast and visible is not None and active_count < prod(shape):
        # Keep the original scalar in hidden cells so revealing them reports
        # their correction separately, as it does for a per-cell input.
        expanded = np.full(shape, candidates[0], dtype=data.dtype)
        expanded[visible] = np.clip(candidates[0], lower, upper)
        return ma.array(expanded, copy=False), diagnostic

    adjusted = value.copy()
    adjusted.data[outside] = np.clip(candidates, lower, upper)
    return adjusted, diagnostic


def warn_gcf(*, stacklevel=3) -> None:
    warn('gcf is deprecated and will be removed in the next release. Use gc instead.',
         DeprecationWarning, stacklevel=stacklevel)
