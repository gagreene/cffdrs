"""Owned Rust FBP facade.

Inputs are copied. Modify them through assignments or the explicit setters; editing
an original input buffer in place does not update the model. Computed results are
available through getParams. After runFBP, call reset before using individual stages.
"""
import numpy as np

from cffdrs._backend import native_fbp_extension

from ..common import inputs
from ..common.constants import open_fuel_types, valid_outputs
from ..common.fmc_inputs import coerce_override, resolve_dj_override
from ._convert import finish, to_nan
from ._scalar_masks import ScalarMasks

try:
    _rust = native_fbp_extension()
except (ImportError, OSError) as error:
    raise ImportError('Rust FBP requires the cffdrs extension: install with pip install cffdrs-fire '
                      f'or build the checkout with uv sync --extra test --extra dev. {error}') from error

_INPUTS = (*inputs.MODEL_INPUTS, *inputs.WHEAT_WEATHER)
_ALIASES = {'bfW': 'bfw', 'accel_param': 'accel'}
_INTERNAL = {'isz', 'brsi', 'c6_blend_cfb', 'c6_blend_cfc', 'percentile_cfb',
             'percentile_bros_cfb', 'bros_cfb'}
# setParams uses actual Python attribute names, whereas getParams uses output names.
_SETTABLE = (set(valid_outputs) - {'bfw', 'accel'}) | set(_ALIASES) | _INTERNAL | set(_INPUTS)
_UNSUPPORTED = {'rosParams', 'open_fuel_types', 'non_crowning_fuels', 'fbpCBH_CFL_HT_LUT',
                'fbpFTCode_AlphaToNum_LUT', 'fbpFTCode_NumToAlpha_LUT', 'fbpMultiprocessArray',
                'csfiVarList', 'rsoVarList', 'cfbVarList', 'cfcVarList', 'cfiVarList', 'ftypes'}
_STAGE_WRITES = {
    'invertWindAspect': 'wd aspect', 'calcSF': 'sf', 'calcISZ': 'm fF isz',
    'calcFMC': 'latn d0 dj nd fmc fme',
    'calcISI_RSI_BE': 'a b c q bui0 be_max rsz rsf isf rsi brsi be wse1 wse2 wse wsx wsy wsv raz fW bfw isi bisi',
    'calcROS': 'hros bros sros', 'calcSFC': 'ffc wfc sfc', 'getCBH_CFL': 'cbh cfl',
    'calcCSFI': 'csfi', 'calcRSO': 'rso', 'calcC6BlendCFB': 'c6_blend_cfb',
    'calcC6BlendCFC': 'c6_blend_cfc', 'calcC6CROS': 'cros', 'calcC6HROS': 'hros',
    'calcPercentileCFB': 'percentile_cfb percentile_bros_cfb',
    'calcRosPercentileGrowth': 'hros bros', 'calcCFB': 'cfb bros_cfb',
    'calcAccelParam': 'accel', 'calcFireType': 'fire_type', 'calcCFC': 'cfc',
    'calcTFC': 'tfc', 'calcHFI': 'hfi', 'calcFireIntensityClass': 'fi_class',
}
_STAGE_WRITES = {name: fields.split() for name, fields in _STAGE_WRITES.items()}
_DEFAULT = ['hros', 'hfi', 'fire_type']


def _has_calculate(override):
    """True when an override array has a calculate cell (any negative value), so its exported cells are computed."""
    return override is not None and bool((np.ma.getdata(override) < 0).any())


def _percentile(value):
    """The native percentile: ``None`` means no adjustment, as in the Python reference (the median, 50)."""
    return 50 if value is None else value


def _prepare_percentile(value):
    """Preflight the native float protocol, including its rejection of textual numbers."""
    value = _percentile(value)
    if isinstance(value, float):
        return float.__float__(value)
    if not (hasattr(type(value), '__float__') or hasattr(type(value), '__index__')):
        raise TypeError(f"argument 'value': must be real number, not {type(value).__name__}")
    try:
        return float(value)
    except TypeError as error:
        raise TypeError(f"argument 'value': {error}") from error


def _stage_method(name):
    def method(self):
        self._stage(name)
    method.__name__ = name
    method.__doc__ = f'Run the {name} stage on the owned Rust grid.'
    return method


class FBP:
    """FBP with Rust calculations and explicit owned-input update routes."""

    def __getattr__(self, name):
        if name == 'gcf':
            inputs.warn_gcf()
            return self.gc
        if name in _INPUTS and self._grid is not None:
            return self._grid.get(name)
        if name == 'fuel_type' and self._grid is not None:
            return self._fuel.copy()
        if name in ('d0', 'dj') and self._grid is not None:
            if not self._fmc_done:
                supplied = self._overrides[name]
                return None if supplied is None else supplied.copy()
            return self.getParams([name])[0]
        if name in _UNSUPPORTED or name in _SETTABLE or name in valid_outputs:
            raise AttributeError(f'{name} is unavailable on Rust FBP; use getParams([{name!r}]) '
                                 "or backend='python' for result attributes and mutable tables")
        raise AttributeError(name)

    def __init__(self):
        object.__setattr__(self, '_grid', None)
        object.__setattr__(self, 'initialized', False)

    def __setattr__(self, name, value):
        if name == 'gcf':
            inputs.warn_gcf()
            name = 'gc'
        if name in _UNSUPPORTED:
            raise NotImplementedError(f"{name} is unsupported on Rust FBP; use backend='python'")
        if not name.startswith('_') and self._grid is not None and (
                name in _SETTABLE or name in ('wx_date', 'percentile_growth')):
            self.set(name, value)
        else:
            object.__setattr__(self, name, value)

    @staticmethod
    def _boundary(value, shape):
        arr = to_nan(value)
        if arr is None:
            return None
        if np.size(arr) == 1 and (not shape or np.shape(arr) != shape):
            return float(np.asarray(arr).item())
        if np.shape(arr) != shape:
            raise ValueError(f'input shape {np.shape(arr)} != grid shape {shape}')
        return arr

    @staticmethod
    def _fuel_boundary(fuel, shape):
        arr = np.asarray(fuel.filled(0), dtype=np.int32)
        if arr.size == 1 and (not shape or arr.shape != shape):
            return int(arr.item())
        if arr.shape != shape:
            raise ValueError(f'fuel_type shape {arr.shape} != grid shape {shape}')
        return arr

    @staticmethod
    def _grass_input(name, raw, fuel):
        if raw.get(f'{name}_omitted'):
            return None
        value = raw[name]
        if raw.get(f'{name}_scalar_nan'):
            return np.ma.where(inputs.wheat_selection(fuel), np.nan, value)
        return value

    def _input_boundary(self, name, value, shape, fuel_mask):
        # Hidden values are kept in the facade and restored on fuel replacement.
        if name not in inputs.FUEL_MASKED_NAMES:
            value = inputs.apply_fuel_mask(value, fuel_mask)
        return self._boundary(value, shape)

    def _override_boundary(self, value, shape):
        if value is not None and value.size != 1 and value.shape != shape:
            return np.broadcast_to(to_nan(value), shape)
        return self._boundary(value, shape)

    def _prepare_dj_warnings(self, updates, prepared_overrides):
        """Replay the batch's DJ/date warning points without publishing deduplication state."""
        current = self._overrides['dj']
        prospective = prepared_overrides.get('dj')
        if current is None and (prospective is None or prospective[1] is None):
            return None
        supplied = current
        if prospective is not None and 'dj' not in updates:
            supplied = prospective[1]
        wx_date = self.wx_date
        current_year = wx_date // 10000
        warned = self._dj_warned.copy()
        checked = set()
        for name, value in updates.items():
            if name == 'dj':
                supplied = prepared_overrides['dj'][1]
            elif name == 'wx_date':
                wx_date = value
            elif name not in ('d0', 'fmc'):
                continue
            year = wx_date // 10000
            state = (id(supplied), year)
            if supplied is None or state in checked:
                continue
            checked.add(state)
            if supplied is not current or year != current_year or self._grid.dj_override_clipped:
                resolve_dj_override(supplied, wx_date, warned)
        return warned

    def _prepare_injection(self, name, value):
        self._require()
        supplied = inputs.coerce_input(name, value).copy()
        field = _ALIASES.get(name, name)
        return field, supplied, self._boundary(supplied, self._grid.shape)

    def _require(self):
        if self._grid is None:
            raise ValueError('FBP class must be initialized before running calculations. Call "initialize" first.')

    def _reset_masks(self):
        self._scalar_masks = (None if self.return_array else
                              ScalarMasks(self._inputs, self._fuel, self._overrides))

    def _scalar_wind_ignores_aspect(self):
        # A finite native projection despite a missing aspect means the
        # wind stage selected the flat-ground path with valid inputs.
        return self._scalar_masks.fields['aspect'] and not np.isnan(self._grid.get('wsy').item())

    def _set_prepared_injection(self, field, supplied, boundary):
        self._grid.set(field, boundary)
        if self._scalar_masks is not None:
            self._scalar_masks.set(field, supplied)
        self._injected[field] = supplied

    def _set_prepared_override(self, name, raw, supplied, boundary):
        self._grid.set_override(name, boundary)
        self._raw[name] = raw
        self._overrides[name] = supplied
        if self._scalar_masks is not None:
            self._scalar_masks.set(name, supplied)
        self._fmc_done = False

    def _set_prepared_wx_date(self, value):
        self._grid.set_param('wx_date', value)
        object.__setattr__(self, 'wx_date', value)
        self._fmc_done = False

    def _stage(self, name):
        self._require()
        if self._accel_fused:
            self._grid.run_stage(name)  # raises the native AfterFused error
        if self._has_wheat and name in inputs.WHEAT_STAGE_CHECKS:
            pending = inputs.WHEAT_STAGE_CHECKS[name] - self._wheat_warned
            if pending:
                inputs.warn_wheat_inputs(self._fuel, self._raw, self._grid.shape or (1,), pending)
                self._wheat_warned.update(pending)
        masks = self._scalar_masks
        if name == 'calcAccelParam' and np.ma.getmaskarray(self._fuel).any():
            codes = np.broadcast_to(self._fuel.data, self._grid.shape or (1,))
            # Python computes closed acceleration only for valid models present
            # in the grid, while open fuel membership includes masked codes.
            selected = np.isin(codes, open_fuel_types) | np.isin(codes, self._fuel.compressed())
            codes = np.asarray(np.where(selected, codes, 0), dtype=np.int32)
            if not self._grid.shape:
                codes = int(codes.item())
            self._grid.run_acceleration_for_fuel(codes)
        else:
            self._grid.run_stage(name)
        if masks is not None:
            flat_wind = name == 'calcISI_RSI_BE' and self._scalar_wind_ignores_aspect()
            masks.stage(name, self._fuel, _percentile(self.percentile_growth), flat_wind=flat_wind)
        for field in _STAGE_WRITES[name]:
            self._injected.pop(field, None)
        if name == 'calcAccelParam':
            self._accel_fused = False
            self._accel_done = True
            self._accel_fuel = self._fuel
        if name == 'calcFMC':
            self._fmc_done = True
        elif name == 'calcSFC':
            self._sfc_done = True

    def _update_inputs(self, updates, overrides=None, *, warning_updates=None):
        self._require()
        shape = self._grid.shape
        overrides = {name: inputs.fit_override_shape(name, value, shape) for name, value in (overrides or {}).items()}
        prepared = inputs.prepare_input_updates(
            updates, self._raw, self._fuel, shape=shape, range_policy=self._range_policy,
            convert_fuel_type_codes=self.convert_fuel_type_codes, fixed_shape=True)
        fuel = prepared.fuel[0] if prepared.fuel is not None else None
        next_fuel = self._fuel if fuel is None else fuel
        raw = self._raw | prepared.raw
        values = prepared.values.copy()
        for name in ('gfl', 'gc'):
            if name in values or fuel is not None:
                values[name] = self._grass_input(name, raw, next_fuel)
        native_values = {name: self._input_boundary(name, value, shape, prepared.fuel_mask)
                         for name, value in values.items()}
        native_fuel = self._fuel_boundary(fuel, shape) if fuel is not None else None
        masked_overrides = inputs.prepare_override_updates(
            overrides, self._raw, prepared.fuel_mask, refresh=prepared.refresh_overrides)
        prepared_overrides = {name: (raw, supplied, self._override_boundary(supplied, shape))
                              for name, (raw, supplied) in masked_overrides.items()}
        inputs.warn_input_range_clips(prepared.range_clips)
        warned = (self._prepare_dj_warnings(warning_updates, prepared_overrides)
                  if warning_updates is not None else None)
        inputs.warn_wheat_inputs(next_fuel, raw, shape or (1,))
        if native_fuel is not None or native_values:
            self._grid.apply_inputs(native_fuel, native_values)
        self._wheat_warned = set(inputs.WHEAT_CHECKS)
        if fuel is not None:
            self._fuel = fuel.copy()
            self._has_wheat = inputs.wheat_selection(fuel).any()
            if self._scalar_masks is not None:
                self._scalar_masks.set('fuel_type', fuel)
        for name, value in prepared.values.items():
            self._inputs[name] = value
            if self._scalar_masks is not None:
                self._scalar_masks.set(name, value)
        self._raw.update(prepared.raw)
        for name, (_, value, boundary) in prepared_overrides.items():
            if name in overrides:
                continue
            self._grid.set_override(name, boundary)
            self._overrides[name] = value
            if self._scalar_masks is not None:
                self._scalar_masks.set(name, value)
            self._fmc_done = False
        return prepared_overrides, warned

    def _warn_dj(self):
        supplied = self._overrides['dj']
        if supplied is not None and self._grid.dj_override_clipped:
            resolve_dj_override(supplied, self.wx_date, self._dj_warned)

    def calcFMC(self, d0=None, dj=None, fmc=None, lat=None, long=None, elevation=None, wx_date=None):
        given = dict(d0=d0, dj=dj, fmc=fmc, lat=lat, long=long, elevation=elevation, wx_date=wx_date)
        self.setParams({name: value for name, value in given.items() if value is not None})
        self._stage('calcFMC')

    def getCBH_CFL(self, ftype=None, cbh=None, cfl=None):
        if any(value is not None for value in (ftype, cbh, cfl)):
            raise NotImplementedError('Rust getCBH_CFL overrides require setParams({"cbh": ..., "cfl": ...}); '
                                      "use backend='python' for lookup overrides")
        self._stage('getCBH_CFL')

    def getParams(self, out_request):
        self._require()
        results = []
        for name in out_request:
            if name not in valid_outputs:
                results.append(np.nan)
                continue
            # The private scalar diagnostic has no stage readers. Preserve
            # its normal lifetime for callers who did not request it.
            if (name == 'wsy' and self._hidden_wsy and name not in self._injected
                    and (self._accel_fused or 'calcISI_RSI_BE' in self._scalar_masks.produced)):
                raise ValueError('wsy was freed after the last planned stage reading it ran; '
                                 'add it to out_request to read it')
            # Even fuel_type must surface native lifecycle errors before exporting metadata.
            result = self._grid.get(name)
            dtype = None
            if name in ('d0', 'dj') and not self._fmc_done:
                supplied = self._overrides[name]
                result = (np.full(self._grid.shape or (1,), np.nan) if supplied is None
                          else np.broadcast_to(to_nan(supplied), self._grid.shape or (1,)))
                if supplied is not None and not np.ma.getmaskarray(supplied).any():
                    dtype = supplied.dtype
            if name in ('ws', 'ffmc', 'bui', 'wd'):
                dtype = self._inputs[name].dtype
                if name == 'wd':
                    # the inverted direction is computed with Python numbers: integers widen to int64, floats to float64
                    dtype = np.result_type(dtype, np.int64)
            elif name == 'nd' and self._overrides['d0'] is not None:
                supplied = self._overrides['d0']
                dj_supplied = self._overrides['dj']
                if not np.ma.getmaskarray(supplied).any() and (
                        dj_supplied is None or not np.ma.getmaskarray(dj_supplied).any()
                ) and not _has_calculate(supplied):
                    dtype = np.result_type(supplied.dtype, np.int64)
            if name == 'fuel_type':
                result = np.broadcast_to(self._fuel.filled(0), self._grid.shape or (1,))
                dtype = self._fuel.dtype
            elif name == 'd0' and self._overrides['d0'] is not None:
                supplied = self._overrides['d0']
                if not np.ma.getmaskarray(supplied).any() and not _has_calculate(supplied):
                    dtype = supplied.dtype
            elif name == 'fmc' and self._overrides['fmc'] is not None:
                supplied = self._overrides['fmc']
                if not np.ma.getmaskarray(supplied).any() and not _has_calculate(supplied):
                    dtype = supplied.dtype
            elif name == 'dj' and self._overrides['dj'] is None and self._fmc_done:
                result = np.nan_to_num(result, nan=0.)
            if name in self._injected and not (self._has_wheat and name == 'hros'):
                supplied = self._injected[name]
                dtype = supplied.dtype
                if not self.return_array and np.ma.getmaskarray(supplied).any():
                    result, dtype = np.array(0.), np.float64
            if name == 'accel' and self._accel_done and self._accel_fused and name not in self._injected:
                fuel_data = np.broadcast_to(self._accel_fuel.data, self._grid.shape or (1,))
                fuel_mask = np.broadcast_to(np.ma.getmaskarray(self._accel_fuel), np.shape(fuel_data))
                result = np.where(fuel_mask & np.isin(fuel_data, open_fuel_types), 0.115, result)
                result = np.where(fuel_mask & np.isin(fuel_data, self._accel_fuel.compressed())
                                  & np.isin(fuel_data, range(1, 19))
                                  & ~np.isin(fuel_data, open_fuel_types), np.nan, result)
            if self._scalar_masks is not None and not self._has_wheat:
                result, dtype = self._scalar_masks.export(name, result, dtype)
            results.append(finish(name, result, not self.return_array, dtype=dtype))
        return results

    def initialize(self, fuel_type=None, wx_date=None, lat=None, long=None, elevation=None,
                   slope=None, aspect=None, ws=None, wd=None, ffmc=None, bui=None,
                   pc=50, pdf=35, gfl=inputs.OMITTED, gc=inputs.OMITTED, d0=None, dj=None, out_request=None,
                   convert_fuel_type_codes=False, percentile_growth=50, threads=1, fmc=None, *,
                   out_of_range='error', temp=None, rh=None, cheney_mf_override=None, gcf=inputs.OMITTED):
        gc = inputs.resolve_gc(gc, gcf)
        prepared = inputs.prepare_inputs(
            fuel_type=fuel_type, wx_date=wx_date, lat=lat, long=long, elevation=elevation,
            slope=slope, aspect=aspect, ws=ws, wd=wd, ffmc=ffmc, bui=bui, pc=pc, pdf=pdf,
            gfl=gfl, gc=gc, d0=d0, dj=dj, fmc=fmc, out_request=out_request,
            convert_fuel_type_codes=convert_fuel_type_codes, out_of_range=out_of_range, copy_inputs=True,
            temp=temp, rh=rh, cheney_mf_override=cheney_mf_override)
        verified = prepared.verified
        request = _DEFAULT.copy() if out_request is None else list(out_request)
        unknown = [name for name in request if name not in valid_outputs]
        if unknown:
            raise ValueError(f'Invalid out_request values: {unknown}. Valid values are: {sorted(valid_outputs)}')
        shape = prepared.ref_array.shape if prepared.return_array else ()
        fuel_mask = inputs.fuel_mask_of(verified.fuel_type)
        model_inputs = {name: getattr(verified, name) for name in inputs.MODEL_INPUTS}
        model_inputs.update({name: prepared.raw[name] for name in inputs.WHEAT_WEATHER})
        native = model_inputs | {name: self._grass_input(name, prepared.raw, verified.fuel_type)
                                 for name in ('gfl', 'gc')}
        values = {name: self._input_boundary(name, value, shape, fuel_mask) for name, value in native.items()}
        overrides = {name: getattr(verified, name) for name in ('d0', 'dj', 'fmc')}
        native_overrides = {name: self._override_boundary(value, shape) for name, value in overrides.items()}
        # Keep the native projection available for scalar mask provenance.
        hidden_wsy = not prepared.return_array and 'wsy' not in request
        grid = _rust.FbpGrid(
            fuel_type=self._fuel_boundary(verified.fuel_type, shape), **values, **native_overrides, wx_date=wx_date,
            percentile_growth=_percentile(percentile_growth),
            out_request=[*request, 'wsy'] if hidden_wsy else request, threads=threads)
        inputs.warn_input_range_clips(prepared.range_clips)
        inputs.warn_wheat_inputs(verified.fuel_type, prepared.raw, shape or (1,))
        self.__dict__.pop('gc', None)
        self._range_policy = prepared.range_policy
        object.__setattr__(self, '_grid', grid)
        object.__setattr__(self, 'wx_date', wx_date)
        object.__setattr__(self, 'percentile_growth', percentile_growth)
        self.out_request = request
        self._hidden_wsy = hidden_wsy
        self.convert_fuel_type_codes = convert_fuel_type_codes
        self.return_array = prepared.return_array
        self._fuel = verified.fuel_type.copy()
        self._has_wheat = inputs.wheat_selection(self._fuel).any()
        self._wheat_warned = set()
        self._inputs = model_inputs
        self._overrides = overrides
        self._raw = dict(prepared.raw)
        self._dj_warned = set()
        self._fmc_done = self._sfc_done = False
        self._injected = {}
        self._accel_done = False
        self._accel_fused = False
        self._reset_masks()
        self.initialized = True
        self._warn_dj()

    def reset(self):
        self._require()
        self._grid.reset()
        self._reset_masks()
        self._fmc_done = self._sfc_done = False
        self._injected.clear()
        self._wheat_warned = set()
        self._accel_done = False
        self._accel_fused = False

    def runFBP(self, block=None):
        self._require()
        if block is not None:
            raise NotImplementedError('block processing is a Python-backend feature; the Rust backend uses threads; '
                                      "use backend='python' for block processing")
        self.reset()
        inputs.warn_wheat_inputs(self._fuel, self._raw, self._grid.shape or (1,))
        self._wheat_warned = set(inputs.WHEAT_CHECKS)
        self._grid.run()
        if self._scalar_masks is not None:
            flat_wind = self._scalar_wind_ignores_aspect()
            for stage in _STAGE_WRITES:
                self._scalar_masks.stage(
                    stage, self._fuel, _percentile(self.percentile_growth), flat_wind=flat_wind,
                )
        self._fmc_done = self._sfc_done = self._accel_done = True
        self._accel_fused = True
        self._accel_fuel = self._fuel
        return self.getParams(self.out_request)

    def set(self, name, value):
        self._require()
        if name == 'gcf':
            inputs.warn_gcf()
            name = 'gc'
        if name in ('wd_in', 'aspect_in'):
            name = name.removesuffix('_in')
        if name in ('d0', 'dj', 'fmc'):
            self.set_override(name, value)
        elif name in ('wx_date', 'percentile_growth'):
            self.set_param(name, value)
        elif name == 'fuel_type':
            self.set_fuel(value)
        elif name in _INPUTS:
            self._update_inputs({name: value})
        else:
            self._set_prepared_injection(*self._prepare_injection(name, value))

    def set_fuel(self, value):
        self._update_inputs({'fuel_type': value})

    def set_override(self, name, values):
        self._require()
        if name not in ('d0', 'dj', 'fmc'):
            raise ValueError("set_override name must be 'd0', 'dj' or 'fmc'")
        raw = inputs.fit_override_shape(name, coerce_override(name, values), self._grid.shape)
        supplied = inputs.apply_fuel_mask(raw, inputs.fuel_mask_of(self._fuel))
        self._set_prepared_override(name, raw, supplied, self._override_boundary(supplied, self._grid.shape))
        self._warn_dj()

    def set_param(self, name, value):
        self._require()
        if name == 'wx_date':
            self._set_prepared_wx_date(inputs.validate_wx_date(value))
            self._warn_dj()
        else:
            self._grid.set_param(name, _percentile(value) if name == 'percentile_growth' else value)
            object.__setattr__(self, name, value)

    def setParams(self, set_dict):
        set_dict = inputs.normalize_gc_updates(set_dict)
        overrides = inputs.verify_parameter_updates(set_dict)
        input_updates = {name: value for name, value in set_dict.items() if name in _INPUTS or name == 'fuel_type'}
        injections = {
            name: self._prepare_injection(name, value)
            for name, value in set_dict.items()
            if name in _SETTABLE and name not in input_updates and name not in overrides
        }
        native_percentile = None
        if 'percentile_growth' in set_dict:
            self._require()
            native_percentile = _prepare_percentile(set_dict['percentile_growth'])
        warning_updates = set_dict if overrides or 'wx_date' in set_dict else None
        warned = None
        if input_updates or overrides:
            prepared_overrides, warned = self._update_inputs(input_updates, overrides, warning_updates=warning_updates)
        else:
            prepared_overrides = {}
            if warning_updates is not None:
                self._require()
                warned = self._prepare_dj_warnings(warning_updates, prepared_overrides)
        # An explicit fme goes last so it wins over the one derived from a supplied fmc in this call.
        for name, value in sorted(set_dict.items(), key=lambda item: item[0] == 'fme'):
            if name in overrides:
                self._set_prepared_override(name, *prepared_overrides[name])
            elif name in injections:
                self._set_prepared_injection(*injections[name])
            elif name == 'wx_date':
                self._set_prepared_wx_date(value)
            elif name == 'percentile_growth':
                self._grid.set_param(name, native_percentile)
                object.__setattr__(self, name, value)
        if warned is not None:
            self._dj_warned = warned


for _name in (
        'invertWindAspect calcSF calcISZ calcISI_RSI_BE calcROS calcSFC calcCSFI calcRSO '
        'calcC6BlendCFB calcC6BlendCFC calcC6CROS calcC6HROS calcPercentileCFB '
        'calcRosPercentileGrowth calcCFB calcAccelParam calcFireType calcCFC calcTFC '
        'calcHFI calcFireIntensityClass').split():
    setattr(FBP, _name, _stage_method(_name))
