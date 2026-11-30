"""Input validation and coercion for CFFBPS.

Converts the raw ``FBP.initialize`` arguments (scalars or ndarrays) into validated
masked arrays and the reference arrays that shape every downstream output. Pure
functions: they read only their arguments and the read-only tables in
``cffdrs.cffbps.common.constants``, returning new values (no mutation of inputs).
"""
from __future__ import annotations

from datetime import datetime as dt
from enum import Enum, auto
from operator import itemgetter
from typing import NamedTuple
from warnings import warn

import numpy as np
from numpy import ma as mask

from . import constants
from .constants import fbpFTCode_AlphaToNum_LUT
from .fmc_inputs import coerce_override
from .input_ranges import (
    InputRangeClip,
    InputRangeWarning,
    RangePolicy,
    canonical_input_name,
    parse_range_policy,
    validate_input_range,
)
from .input_ranges import warn_gcf as warn_gcf

MaskedArray = mask.MaskedArray


class VerifiedInputs(NamedTuple):
    """Validated, masked-array-coerced FBP inputs.

    Field names match the ``FBP`` facade attributes they populate.
    """
    fuel_type: MaskedArray
    ftypes: list
    lat: MaskedArray
    long: MaskedArray
    elevation: MaskedArray
    slope: MaskedArray
    aspect: MaskedArray
    ws: MaskedArray
    wd: MaskedArray
    ffmc: MaskedArray
    bui: MaskedArray
    pc: MaskedArray
    pdf: MaskedArray
    gfl: MaskedArray
    gc: MaskedArray
    d0: MaskedArray | None
    dj: MaskedArray | None
    fmc: MaskedArray | None

    @property
    def gcf(self):
        warn_gcf()
        return self.gc


# Inputs that are normalised when they are set: name -> default substituted for a NaN scalar (or None)
NORMALISED_INPUTS = {'slope': None, 'aspect': None, 'ws': None, 'ffmc': None, 'bui': None,
                     'pc': 50, 'pdf': 35, 'gfl': 0.35, 'gc': 80}

#: The inputs and overrides that carry the fuel mask: a cell whose fuel is masked or invalid is missing in all of them.
#: ``pc``, ``pdf``, ``gfl`` and ``gc`` only feed fuel-dependent results, which the fuel mask already masks, so they are
#: left alone (masking them would only add four full-size masks and slow every masked-array operation).
FUEL_MASKED_NAMES = ('lat', 'long', 'elevation', 'slope', 'aspect', 'ws', 'wd', 'ffmc', 'bui', 'd0', 'dj', 'fmc')

# These fields previously allocated arrays during computational normalization.
_COPIED_MODEL_INPUTS = {*NORMALISED_INPUTS, 'long'}

MODEL_INPUTS = ('lat', 'long', 'elevation', 'slope', 'aspect', 'ws', 'wd', 'ffmc', 'bui', 'pc', 'pdf', 'gfl', 'gc')
REQUIRED_INPUTS = ('fuel_type', 'wx_date', 'lat', 'long', 'elevation', 'slope', 'aspect', 'ws', 'wd', 'ffmc', 'bui')
WHEAT_WEATHER = ('temp', 'rh', 'cheney_mf_override')
WHEAT_CHECKS = frozenset({'load', 'curing', 'moisture'})
WHEAT_STAGE_CHECKS = {
    'calcISI_RSI_BE': frozenset({'curing', 'moisture'}),
    'calcROS': WHEAT_CHECKS,
    'calcSFC': frozenset({'load'}),
    'calcTFC': frozenset({'load'}),
    'calcHFI': frozenset({'moisture'}),
}


class WheatInputWarning(UserWarning):
    """A wheat input was defaulted, clipped or outside the curing domain."""


class _Omission(Enum):
    DEFAULT = auto()


OMITTED = _Omission.DEFAULT


def _coerce(name: str, value, default: float | None = None) -> MaskedArray:
    """Coerce one numeric input (scalar or ndarray) to a masked array.

    Arrays mask their NaN cells. Scalars are wrapped as 1-element arrays with a NaN
    mask â€” except when ``default`` is given: then a NaN scalar is replaced by the
    default and wrapped WITHOUT a NaN mask (the historical behavior of the optional
    pc/pdf/gfl/gc fields, preserved deliberately â€” the golden snapshots lock it).
    """
    if not isinstance(value, (int, float, np.ndarray)):
        raise TypeError(f'{name} must be either int, float, or numpy ndarray data types')
    if isinstance(value, np.ndarray):
        return mask.array(value, mask=np.isnan(value))
    if default is not None:
        if np.isnan(value):
            value = default
        return mask.array([value])
    return mask.array([value], mask=np.isnan([value]))


def _coerce_wheat_weather(name, value):
    return None if value is None else mask.masked_invalid(_coerce(name, value).astype(float))


def _fit_update_range(name, value, shape, fuel_mask, out_of_range, fixed_shape):
    """Check values on their effective footprint without expanding valid broadcast inputs."""
    if fixed_shape:
        if value.shape != shape and value.size != 1:
            raise ValueError(f'input shape {value.shape} != grid shape {shape}')
        if value.ndim > 1 and value.size == 1 and value.shape != shape:
            value = value.reshape(1)
    else:
        value = normalize_single_cell_shape(value, shape)
        if value.size != 1:
            shape = np.broadcast_shapes(shape, value.shape)
        if fuel_mask is not None and fuel_mask.size != 1:
            shape = np.broadcast_shapes(shape, fuel_mask.shape)
    source = value
    if value.size != 1 and value.shape != shape:
        data = np.broadcast_to(mask.getdata(value), shape)
        missing = np.broadcast_to(mask.getmaskarray(value), shape) if value.mask is not mask.nomask else mask.nomask
        source = mask.array(data, mask=missing, copy=False)
    if fuel_mask is not None and fuel_mask.shape != shape:
        fuel_mask = np.broadcast_to(fuel_mask, shape) if shape else fuel_mask.reshape(())
    adjusted, clip = validate_input_range(name, source, shape=shape, fuel_mask=fuel_mask, out_of_range=out_of_range)
    return (value if adjusted is source else adjusted), clip


def _has_legacy_fuel(fuel):
    data = fuel.compressed()
    return np.any((data >= 1) & (data <= 18))


def _verify_input_details(*,
                  fuel_type: int | str | np.ndarray,
                  wx_date: int,
                  lat, long, elevation, slope, aspect, ws, wd, ffmc, bui,
                  pc, pdf, gfl, gc, d0, dj, out_request,
                  convert_fuel_type_codes: bool, shape: tuple[int, ...],
                  range_policy: RangePolicy = 'error', fmc=None,
                  copy_inputs=False) -> tuple[VerifiedInputs, tuple[InputRangeClip, ...]]:
    """Check caller values before applying computational conventions or the fuel mask."""
    fuel_type, ftypes = prepare_fuel_type(fuel_type, convert_fuel_type_codes)
    fuel_type = normalize_single_cell_shape(fuel_type, shape)
    validate_wx_date(wx_date)

    # Display model coordinates even when either fuel or a numeric input is a scalar.
    fuel_mask = fuel_mask_of(fuel_type)
    if fuel_mask is not None and fuel_mask.shape != shape:
        fuel_mask = np.broadcast_to(fuel_mask, shape) if shape else fuel_mask.reshape(())
    supplied = (lat, long, elevation, slope, aspect, ws, wd, ffmc, bui, pc, pdf, gfl, gc)
    adjusted = {}
    clips = []
    for name, value in zip(MODEL_INPUTS, supplied, strict=True):
        coerced = normalize_single_cell_shape(_coerce(name, value, default=NORMALISED_INPUTS.get(name)), shape)
        value, clip = validate_input_range(name, coerced, shape=shape, fuel_mask=fuel_mask,
                                           out_of_range=range_policy)
        if value is coerced and (copy_inputs or name in _COPIED_MODEL_INPUTS):
            value = value.copy()
        adjusted[name] = value
        if clip is not None:
            clips.append(clip)

    # Verify d0 and dj (scalars, arrays or masked arrays; NaN and masked cells are missing; no range limit on
    # d0, dj is floored and clipped to the year at calculation time, see fmc_inputs)
    d0 = fit_override_shape('d0', coerce_override('d0', d0), shape)
    dj = fit_override_shape('dj', coerce_override('dj', dj), shape)
    fmc = fit_override_shape('fmc', coerce_override('fmc', fmc), shape)

    # Verify out_request
    if not isinstance(out_request, (list, tuple, type(None))):
        raise TypeError('out_request must be a list, tuple, or None')

    verified = VerifiedInputs(
        fuel_type=fuel_type, ftypes=ftypes, lat=adjusted['lat'], long=adjusted['long'],
        elevation=adjusted['elevation'], slope=adjusted['slope'], aspect=adjusted['aspect'],
        ws=adjusted['ws'], wd=adjusted['wd'], ffmc=adjusted['ffmc'], bui=adjusted['bui'],
        pc=adjusted['pc'], pdf=adjusted['pdf'], gfl=adjusted['gfl'], gc=adjusted['gc'],
        d0=d0, dj=dj, fmc=fmc,
    )
    return verified, tuple(clips)


def _wheat_presence(given):
    state = {}
    for name in ('ffmc', 'bui', 'gfl', 'gc'):
        if name in given:
            value = given[name]
            state[f'{name}_omitted'] = value is OMITTED or value is None
            if name in ('gfl', 'gc'):
                state[f'{name}_scalar_nan'] = isinstance(value, float) and np.isnan(value)
    return state


def apply_fuel_mask(value, fuel_mask):
    """``value`` with the cells of ``fuel_mask`` masked as well; the data are shared, only the mask is new.

    A value of one cell (a scalar input) is broadcast to the grid of the fuel mask. With no fuel mask, or for ``None``,
    ``value`` is returned as it is.
    """
    if value is None or fuel_mask is None:
        return value
    data, missing = np.ma.getdata(value), np.ma.getmaskarray(value)
    shape = np.broadcast_shapes(data.shape, fuel_mask.shape)
    if data.shape != shape:
        data, missing = np.broadcast_to(data, shape), np.broadcast_to(missing, shape)
    return mask.array(data, mask=missing | fuel_mask, copy=False)


def check_array(input_list: list, *, overrides=()) -> tuple[bool, mask.MaskedArray, mask.MaskedArray]:
    """Detect array inputs and build the float/int reference arrays.

    :param input_list: raw inputs that determine model shape, with fuel_type first
    :param overrides: foliar overrides that can define the grid when other inputs have one cell each
    :return: (return_array, ref_array, ref_int_array)
    """
    override_grids = [value for value in overrides if isinstance(value, np.ndarray) and value.size != 1]
    if override_grids and not any(isinstance(value, np.ndarray) and value.size != 1 for value in input_list):
        shape = np.broadcast_shapes(*(value.shape for value in override_grids))
        input_list = [np.broadcast_to(0., shape)]
    if any(isinstance(data, np.ndarray) for data in input_list):
        return_array = True

        # Get indices of input parameters that are arrays
        array_indices = [i for i in range(len(input_list)) if isinstance(input_list[i], np.ndarray)]

        # If more than one array, verify they are all the same shape
        if len(array_indices) > 1:
            # Verify all arrays have the same shape
            arrays = itemgetter(*array_indices)(input_list)
            # Ensure the result is a list
            if isinstance(arrays, np.ndarray):  # Single array case
                arrays = [arrays]
            shapes = {arr.shape for arr in arrays}
            if len(shapes) > 1:
                raise ValueError(f'All arrays must have the same dimensions. '
                                 f'The following range of dimensions exists: {shapes}')

        # Get first input array as a masked array
        first_array = input_list[array_indices[0]]
        if (array_indices[0] == 0) and ('<U' in str(first_array.dtype)):
            # Convert the string representations to numeric codes using the lookup table
            convert_to_numeric = np.vectorize(fbpFTCode_AlphaToNum_LUT.get)
            converted_fuel_type = convert_to_numeric(input_list[0])
            if None in converted_fuel_type:
                raise ValueError('Unknown fuel type code found, conversion failed.')
            first_array = converted_fuel_type.astype(np.int8)

        # The template is never masked: it is the zero-filled pre-run value of every computed result and the base
        # of the stages that copy it. (It used to take the NaN cells of the first array, which made a NaN fuel cell
        # export NaN diagnostics (a, b, c, ...) where a masked or invalid fuel gives the zero templates.)
        ref_array = mask.array(
            np.full(first_array.shape, 0, dtype=np.float64),
            mask=False,
            fill_value=np.nan
        )

        ref_int_array = mask.array(
            np.full(first_array.shape, 0, dtype=np.int8),
            mask=-99
        )
    else:
        return_array = False
        # Get first input parameter array as a masked array
        ref_array = mask.array(
            np.array([0.0], dtype=np.float64),
            mask=False,
            fill_value=np.nan
        )
        ref_int_array = mask.array([0], mask=-99).astype(np.int8)

    return return_array, ref_array, ref_int_array


def coerce_input(name: str, value, default: float | None = None) -> MaskedArray:
    """Public form of the shared numeric-input coercion (see ``_coerce``)."""
    return _coerce(canonical_input_name(name), value, default)


def convert_grid_codes(fuel_type_array: np.ndarray) -> np.ndarray:
    """
    Function to convert grid code values from the cffdrs_r R package fuel type codes
    to the codes used in this module.

    :param fuel_type_array: CFFBPS fuel type array, containing the CFS cffdrs R version of grid codes
    :return: modified fuel_type_array
    """
    fuel_type_array = mask.where(
        fuel_type_array == 19, 20,
        mask.where(
            fuel_type_array == 13, 19,
            mask.where(
                fuel_type_array == 12, 13,
                mask.where(
                    fuel_type_array == 11, 12,
                    mask.where(
                        fuel_type_array == 10, 11,
                        mask.where(fuel_type_array == 9, 10, fuel_type_array)
                    )
                )
            )
        )
    )
    return fuel_type_array


def fit_override_shape(name, value, shape):
    """Validate that an override can fill the model grid without changing its shape."""
    value = normalize_single_cell_shape(value, shape)
    if value is not None and value.size != 1:
        try:
            fits = np.broadcast_shapes(value.shape, shape) == shape
        except ValueError:
            fits = False
        if not fits:
            raise ValueError(f'{name} shape {value.shape} cannot broadcast to grid shape {shape}')
    return value


def fuel_mask_of(fuel_type) -> np.ndarray | None:
    """The mask of a prepared fuel grid, or ``None`` when no cell is masked (the common case costs nothing)."""
    if fuel_type is None:
        return None
    fuel_mask = np.ma.getmaskarray(fuel_type)
    return fuel_mask if fuel_mask.any() else None


def normalize_gc_updates(updates):
    if 'gcf' not in updates:
        return updates
    gc = resolve_gc(updates.get('gc', OMITTED), updates['gcf'], stacklevel=5)
    return {**{name: value for name, value in updates.items() if name != 'gcf'}, 'gc': gc}


def normalize_input(name: str, value) -> MaskedArray:
    """Apply legacy coercion to a field on a model awaiting initialization."""
    name = canonical_input_name(name)
    if name not in NORMALISED_INPUTS:
        raise ValueError(f'{name} is not a normalised input')
    value = _coerce(name, value, default=NORMALISED_INPUTS[name])
    if name == 'slope':
        return mask.clip(value, 0, None)  # Limit the lower slope value to 0
    if name == 'aspect':
        return mask.where(value < 0, 270, value)
    if name == 'gc':
        return normalize_model_input(name, value)
    return mask.where(value < 0, 0, value)  # Set to 0 if negative


def normalize_model_input(name: str, value):
    """Apply the computational convention to an already range-checked input."""
    name = canonical_input_name(name)
    if value is None:
        return None
    if name == 'long':
        # The only signed integer minimum within the longitude domain is
        # int8(-128), whose positive magnitude requires a wider type.
        if value.dtype == np.int8 and (value == np.iinfo(np.int8).min).any():
            value = value.astype(np.int16)
        return np.absolute(value)
    if name == 'gc':
        return mask.where(value == 0, 0.1, value)
    if name in NORMALISED_INPUTS and name != 'slope':
        # The former masked where operations promoted against a default
        # integer. Preserve NumPy's scalar promotion for that operand.
        alternate = np.asarray(270 if name == 'aspect' else 0)
        return value.astype(np.result_type(np.asarray(value), alternate), copy=False)
    return value


def normalize_single_cell_shape(value, shape):
    """Remove excess singleton axes from a one-cell input so it fits the model grid."""
    if value is not None and value.size == 1 and value.ndim > max(1, len(shape)):
        return value.reshape(1)
    return value


def prepare_fuel_type(fuel_type, convert_fuel_type_codes: bool):
    """Validate a fuel-type input and return ``(masked int8 codes, unique valid modelled codes)``."""
    if not isinstance(fuel_type, (int, str, np.ndarray)):
        raise TypeError('fuel_type must be either int, string, or numpy ndarray data types')
    elif isinstance(fuel_type, np.ndarray):
        if '<U' in str(fuel_type.dtype):
            invalid_value = np.int8(-128)  # Define an explicit invalid value
            # Convert using np.vectorize and replace unknown fuel types with invalid_value
            convert_to_numeric = np.vectorize(lambda x: fbpFTCode_AlphaToNum_LUT.get(x, invalid_value))
            fuel_type = convert_to_numeric(fuel_type).astype(np.int8)
        arr = mask.asarray(fuel_type)
        data, was_masked = mask.getdata(arr), mask.getmaskarray(arr)
        valid = ((data >= 1) & (data <= 20)) | np.isin(data, constants.WHEAT_CODES)
        if data.dtype.kind == 'f':
            valid &= data == np.floor(data)
        fuel_type = mask.array(np.where(valid & ~was_masked, data, 0).astype(np.int8),
                               mask=was_masked | ~valid)
    elif isinstance(fuel_type, str):
        fuel_type = mask.array([fbpFTCode_AlphaToNum_LUT.get(fuel_type)],
                               mask=np.isnan([fbpFTCode_AlphaToNum_LUT.get(fuel_type)]))
    else:
        fuel_type = mask.array([fuel_type], mask=np.isnan([fuel_type]))

    # Convert from cffdrs R fuel type grid codes to the grid codes used in this module
    if convert_fuel_type_codes:
        fuel_type = convert_grid_codes(fuel_type)

    current_mask = np.ma.getmaskarray(fuel_type)
    invalid_mask = ~np.isin(fuel_type.data, tuple(constants.fbpFTCode_NumToAlpha_LUT))
    fuel_type = mask.array(fuel_type.data, mask=(current_mask | invalid_mask))

    # Get unique fuel types present in the dataset
    ftypes = [ftype for ftype in np.unique(fuel_type.compressed())
              if ftype in constants.rosParams or ftype in constants.WHEAT_CODES]
    return fuel_type, ftypes


def prepare_input_updates(updates, raw, current_fuel, *, shape, range_policy, convert_fuel_type_codes,
                          fixed_shape: bool = False) -> PreparedInputUpdates:
    """Prepare input changes and recheck values exposed by a prospective fuel change."""
    updates = normalize_gc_updates(updates)
    fuel = None
    fuel_mask = fuel_mask_of(current_fuel)
    refresh = False
    unmasked = False
    if 'fuel_type' in updates:
        codes, ftypes = prepare_fuel_type(updates['fuel_type'], convert_fuel_type_codes)
        fuel = normalize_single_cell_shape(codes, shape), ftypes
    next_fuel = current_fuel if fuel is None else fuel[0]
    wheat_transition = wheat_selection(current_fuel).any() or wheat_selection(next_fuel).any()
    shape_bound = fixed_shape or wheat_transition
    if fuel is not None:
        if shape_bound and fuel[0].shape != shape and fuel[0].size != 1:
            raise ValueError(f'fuel_type shape {fuel[0].shape} != grid shape {shape}')
        prospective_mask = fuel_mask_of(fuel[0])
        refresh = fuel_mask is not None or prospective_mask is not None
        unmasked = fuel_mask is not None and (prospective_mask is None or (fuel_mask & ~prospective_mask).any())
        fuel_mask = prospective_mask

    adjusted = {}
    values = {}
    clips = []
    for name in (*MODEL_INPUTS, *WHEAT_WEATHER):
        if name in updates:
            supplied = updates[name]
            if supplied is None and name in ('gfl', 'gc'):
                supplied = NORMALISED_INPUTS[name]
            if name in WHEAT_WEATHER:
                value = _coerce_wheat_weather(name, supplied)
            elif name in ('ffmc', 'bui') and supplied is None and wheat_selection(
                fuel[0] if fuel is not None else current_fuel
            ).any():
                value = _coerce(name, np.nan)
            else:
                value = None if supplied is None and not fixed_shape else _coerce(
                    name, supplied, default=NORMALISED_INPUTS.get(name))
        elif refresh:
            value = raw.get(name)
        else:
            continue
        if name in WHEAT_WEATHER:
            if value is not None and value.shape != shape:
                if value.size != 1:
                    raise ValueError(f'{name} shape {value.shape} != model shape {shape}')
                value = value.reshape(1)
        elif value is not None and (name in updates or unmasked):
            source = value
            value, clip = _fit_update_range(name, source, shape, fuel_mask, range_policy, shape_bound)
            if name in updates and (fixed_shape or name in _COPIED_MODEL_INPUTS):
                if np.shares_memory(value.data, source.data):
                    value = value.copy()
            if clip is not None:
                clips.append(clip)
        adjusted[name] = value
        normalized = normalize_model_input(name, value)
        values[name] = apply_fuel_mask(normalized, fuel_mask) if name in FUEL_MASKED_NAMES else normalized

    adjusted.update(_wheat_presence(updates))
    if wheat_transition:
        validate_wheat_context(next_fuel, raw | adjusted, shape)
    return PreparedInputUpdates(fuel, fuel_mask, refresh, adjusted, values, tuple(clips))


def prepare_inputs(*, fuel_type, wx_date, lat, long, elevation, slope, aspect, ws, wd,
                   ffmc, bui, pc, pdf, gfl, gc=OMITTED, d0, dj, out_request,
                   convert_fuel_type_codes, fmc=None, out_of_range='error', copy_inputs=False,
                   temp=None, rh=None, cheney_mf_override=None, gcf=OMITTED) -> PreparedInputs:
    """Check the required parameters, detect array input and validate/coerce every input.

    :raises ValueError: listing every missing required parameter
    """
    gc = resolve_gc(gc, gcf)
    given = dict(fuel_type=fuel_type, wx_date=wx_date, lat=lat, long=long, elevation=elevation, slope=slope,
                 aspect=aspect, ws=ws, wd=wd, ffmc=ffmc, bui=bui)
    missing = [name for name in REQUIRED_INPUTS if given[name] is None]
    weather = dict(temp=temp, rh=rh, cheney_mf_override=cheney_mf_override)
    presence = _wheat_presence(dict(gfl=gfl, gc=gc, ffmc=ffmc, bui=bui))
    if missing and set(missing) <= {'ffmc', 'bui'}:
        prepared_fuel, _ = prepare_fuel_type(fuel_type, convert_fuel_type_codes)
        if wheat_selection(prepared_fuel).any() and not _has_legacy_fuel(prepared_fuel):
            ffmc = np.nan if ffmc is None else ffmc
            bui = np.nan if bui is None else bui
            missing = []
    if missing:
        raise ValueError(f'Missing required parameters: {missing}')
    gfl = .35 if gfl is OMITTED else gfl
    gc = 80 if gc is OMITTED else gc
    grid_inputs = [fuel_type, lat, long, elevation, slope, aspect, ws, wd,
                   ffmc, bui, pc, pdf, gfl, gc, *weather.values()]
    return_array, ref_array, ref_int_array = check_array(grid_inputs, overrides=(d0, dj, fmc))
    range_policy = parse_range_policy(out_of_range)
    shape = ref_array.shape if return_array else ()
    verified, clips = _verify_input_details(
        fuel_type=fuel_type, wx_date=wx_date, lat=lat, long=long, elevation=elevation, slope=slope,
        aspect=aspect, ws=ws, wd=wd, ffmc=ffmc, bui=bui, pc=pc, pdf=pdf, gfl=gfl, gc=gc,
        d0=d0, dj=dj, fmc=fmc, out_request=out_request, convert_fuel_type_codes=convert_fuel_type_codes,
        shape=shape, range_policy=range_policy, copy_inputs=copy_inputs)
    if ref_array.ndim == 0 and wheat_selection(verified.fuel_type).any():
        return_array = False
        ref_array = ref_array.reshape(1)
        ref_int_array = ref_int_array.reshape(1)
    raw = {name: getattr(verified, name) for name in (*MODEL_INPUTS, 'd0', 'dj', 'fmc')}
    normalized = {name: normalize_model_input(name, value) for name, value in raw.items()}
    raw.update({name: normalize_single_cell_shape(_coerce_wheat_weather(name, value), shape)
                for name, value in weather.items()})
    raw.update(presence)
    validate_wheat_context(verified.fuel_type, raw, shape)
    fuel_mask = fuel_mask_of(verified.fuel_type)
    if fuel_mask is not None:
        for name in FUEL_MASKED_NAMES:
            normalized[name] = apply_fuel_mask(normalized[name], fuel_mask)
    return PreparedInputs(verified._replace(**normalized), return_array, ref_array, ref_int_array,
                          raw, range_policy, clips)


def prepare_override_updates(updates, raw, fuel_mask, *, refresh):
    """Pair each supplied or remasked override with its original value before a batch changes the fuel grid."""
    prepared = {}
    for name in ('d0', 'dj', 'fmc'):
        if refresh or name in updates:
            value = updates.get(name, raw.get(name))
            prepared[name] = value, apply_fuel_mask(value, fuel_mask)
    return prepared


def resolve_gc(gc, gcf, *, required=False, stacklevel=4):
    """Resolve grass curing once at a compatibility boundary."""
    if gcf is OMITTED:
        if required and gc is OMITTED:
            raise TypeError('gc is required')
        return gc
    if gc is not OMITTED:
        raise TypeError('Specify only gc or its deprecated alias gcf')
    warn_gcf(stacklevel=stacklevel)
    return gcf


def validate_wheat_context(fuel, raw, shape):
    """Validate presence against the prospective fuel and weather together."""
    cells = wheat_selection(fuel)
    if _has_legacy_fuel(fuel) or not cells.any():
        for field in ('ffmc', 'bui'):
            if raw.get(f'{field}_omitted', False):
                raise ValueError(f'Missing required parameter: {field}')
    if not cells.any():
        return
    override = raw.get('cheney_mf_override')
    if override is not None:
        view = np.broadcast_to(override.filled(np.nan), shape or (1,))
        needs_am60 = np.any(np.broadcast_to(cells, view.shape) & ~np.isfinite(view))
    else:
        needs_am60 = True
    if needs_am60 and (raw.get('temp') is None or raw.get('rh') is None):
        raise ValueError('temp and rh are required for wheat without a finite cheney_mf_override')


def validate_wx_date(wx_date) -> int:
    """Require ``wx_date`` to be an int formatted YYYYMMDD and return it."""
    if not isinstance(wx_date, int):
        raise TypeError('wx_date must be int data type')
    date_string = str(wx_date)
    if len(date_string) != 8 or not date_string.isdigit():
        raise ValueError('wx_date must be formatted as: YYYYMMDD')
    try:
        dt.fromisoformat(f'{date_string[:4]}-{date_string[4:6]}-{date_string[6:]}')
    except ValueError:
        raise ValueError('wx_date must be formatted as: YYYYMMDD') from None
    return wx_date


def verify_inputs(*,
                  fuel_type: int | str | np.ndarray,
                  wx_date: int,
                  lat, long, elevation, slope, aspect, ws, wd, ffmc, bui,
                  pc, pdf, gfl, gc=OMITTED, d0, dj, out_request,
                  convert_fuel_type_codes: bool, fmc=None, gcf=OMITTED) -> VerifiedInputs:
    """Return validated, normalized input fields before applying the fuel mask."""
    gc = resolve_gc(gc, gcf, required=True)
    return_array, ref_array, _ = check_array(
        [fuel_type, lat, long, elevation, slope, aspect, ws, wd, ffmc, bui, pc, pdf, gfl, gc], overrides=(d0, dj, fmc))
    verified, _ = _verify_input_details(
        fuel_type=fuel_type, wx_date=wx_date, lat=lat, long=long, elevation=elevation,
        slope=slope, aspect=aspect, ws=ws, wd=wd, ffmc=ffmc, bui=bui,
        pc=pc, pdf=pdf, gfl=gfl, gc=gc, d0=d0, dj=dj, fmc=fmc, out_request=out_request,
        convert_fuel_type_codes=convert_fuel_type_codes, shape=ref_array.shape if return_array else (),
    )
    return verified._replace(**{name: normalize_model_input(name, getattr(verified, name))
                                for name in MODEL_INPUTS})


def verify_parameter_updates(updates) -> dict[str, MaskedArray | None]:
    """Preflight the date and overrides before a named update changes the model."""
    if 'wx_date' in updates:
        validate_wx_date(updates['wx_date'])
    return {name: coerce_override(name, updates[name]) for name in ('d0', 'dj', 'fmc') if name in updates}


def warn_input_range_clips(clips: tuple[InputRangeClip, ...]) -> None:
    """Report clipping after validation and before changing the active model."""
    for clip in clips:
        warn(InputRangeWarning(clip), stacklevel=3)


class PreparedInputUpdates(NamedTuple):
    """The validated input changes, with no mutations applied yet."""

    fuel: tuple | None
    fuel_mask: np.ndarray | None
    refresh_overrides: bool
    raw: dict
    values: dict
    range_clips: tuple[InputRangeClip, ...]


class PreparedInputs(NamedTuple):
    """Everything ``initialize`` needs from the raw arguments (shared by every backend).

    ``verified`` holds computation-ready values. ``raw`` keeps the inputs after
    range validation and before the fuel mask and computational conventions.
    """
    verified: VerifiedInputs
    return_array: bool
    ref_array: MaskedArray
    ref_int_array: MaskedArray
    raw: dict
    range_policy: RangePolicy
    range_clips: tuple[InputRangeClip, ...]

def warn_wheat_inputs(fuel, raw, shape, checks=WHEAT_CHECKS, *, grass=None):
    """Report corrections on the full grid before splicing wheat outputs."""
    cells = wheat_selection(fuel)
    if not cells.any():
        return
    cells = np.broadcast_to(cells, shape)
    _, curing, defaulted = wheat_load_curing(fuel, raw, shape, grass=grass)
    temperature, humidity, moisture, curing = (
        np.broadcast_to(mask.asarray(value, dtype=float).filled(np.nan), shape)
        for value in (raw.get('temp'), raw.get('rh'), raw.get('cheney_mf_override'), curing)
    )
    am60 = ~np.isfinite(moisture)
    resolved = np.where(am60, 9.58 - .205 * temperature + .138 * np.clip(humidity, 0., 100.), moisture)
    diagnostics = (
        ('moisture', 'RH clipped to 0-100%', am60 & np.isfinite(humidity) & ((humidity < 0) | (humidity > 100))),
        ('moisture', 'Mf clipped to 2-24%', np.isfinite(resolved) & ((resolved < 2) | (resolved > 24))),
        ('curing', 'curing outside 20-100%', np.isfinite(curing) & ((curing < 20) | (curing > 100))),
    )
    for kind, action, selected in diagnostics:
        if kind not in checks:
            continue
        count = np.count_nonzero(cells & selected)
        if count:
            warn(f'Wheat {action} on {count} cell(s)', WheatInputWarning, stacklevel=3)
    if 'load' not in checks:
        return
    codes = np.broadcast_to(mask.filled(fuel, 0), shape)
    for code, load in constants.WHEAT_CONSUMED_LOADS.items():
        count = np.count_nonzero(defaulted & (codes == code))
        if count:
            warn(f'Wheat consumed load defaults to {load:g} kg/mÂ² for fuel {code} on {count} cell(s)',
                 WheatInputWarning, stacklevel=3)

def wheat_load_curing(fuel, raw, shape, *, grass=None):
    """Resolve consumed load and curing for all selected wheat cells."""
    data = np.broadcast_to(mask.filled(fuel, 0), shape)
    defaults = np.select([data == code for code in constants.WHEAT_CODES],
                         list(constants.WHEAT_CONSUMED_LOADS.values()), default=np.nan)
    load = raw.get('gfl')
    if load is None or raw.get('gfl_omitted') or raw.get('gfl_scalar_nan'):
        load = np.full(shape, np.nan)
    else:
        load = np.broadcast_to(mask.asarray(load, dtype=float).filled(np.nan), shape)
    edits = raw.get('gfl_edits')
    if edits is not None:
        load = np.where(mask.getmaskarray(edits), load, edits.data)
    missing_load = np.isnan(load) & np.isfinite(defaults)
    effective_load = np.minimum(np.where(missing_load, defaults, load), 100.)
    curing = raw.get('gc')
    if raw.get('gc_omitted'):
        curing = 100.
    elif curing is None or raw.get('gc_scalar_nan'):
        curing = np.nan
    edits = raw.get('gc_edits')
    if edits is not None:
        curing = mask.where(mask.getmaskarray(edits), curing, mask.masked_invalid(edits.data))
    if grass is not None:
        load = np.broadcast_to(mask.asarray(grass[0], dtype=float).filled(np.nan), shape)
        live_missing = np.isnan(load) & np.isfinite(defaults)
        defaulted = (missing_load & (load == effective_load)) | live_missing
        effective_load = np.minimum(np.where(live_missing, defaults, load), 100.)
        return effective_load, grass[1], defaulted
    return effective_load, curing, missing_load

def wheat_selection(fuel):
    return np.isin(mask.filled(fuel, 0), constants.WHEAT_CODES)
