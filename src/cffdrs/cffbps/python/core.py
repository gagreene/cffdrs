"""
Created on Mon July 22 10:00:00 2024

@author: Gregory A. Greene
"""
__author__ = ['Gregory A. Greene']


import numpy as np
from numpy import ma as mask

from ..common import constants, inputs
from ..common.fingerprint import fingerprint
from ..common.fmc_inputs import CALCULATE, coerce_override, resolve_dj_override
from ..common.season import getSeasonGrassCuring as getSeasonGrassCuring
from .equations import behavior as behavior_eq
from .equations import consumption as consumption_eq
from .equations import crown as crown_eq
from .equations import foliar_moisture as fm_eq
from .equations import growth as growth_eq
from .equations import ros as ros_eq
from .equations import slope_wind as sw_eq
from .equations import wheat


class _Normalised:
    """Attribute whose assignments are normalised exactly like ``initialize`` normalises its inputs."""

    def __get__(self, obj, objtype=None):
        return self if obj is None else getattr(obj, self.slot)

    def __set__(self, obj, value):
        if getattr(obj, 'initialized', False):
            obj._update_inputs({self.name: value})
        else:
            normalized = None if value is None else inputs.normalize_input(self.name, value)
            obj._raw[self.name] = normalized
            setattr(obj, self.slot, obj._fuel_masked(normalized, self.name))

    def __set_name__(self, owner, name):
        self.name, self.slot = name, '_' + name


class _Input:
    """Attribute that carries the fuel mask: the value as given is kept apart from the one the model uses."""

    def __get__(self, obj, objtype=None):
        return self if obj is None else getattr(obj, self.slot)

    def __set__(self, obj, value):
        if getattr(obj, 'initialized', False):
            obj._update_inputs({self.name: value})
        else:
            obj._raw[self.name] = value
            setattr(obj, self.slot, obj._fuel_masked(value))

    def __set_name__(self, owner, name):
        self.name, self.slot = name, '_' + name


##################################################################################################
# #### CLASS FOR CANADIAN FOREST FIRE BEHAVIOR PREDICTION SYSTEM (CFFBPS) MODELLING ####
##################################################################################################
class FBP:
    """
    Class to model fire behavior with the Canadian Forest Fire Behavior Prediction System.
    """

    # Inputs normalised on every assignment (``aspect`` is a property below)
    slope = _Normalised()
    ws = _Normalised()
    ffmc = _Normalised()
    bui = _Normalised()
    pc = _Normalised()
    pdf = _Normalised()
    gfl = _Normalised()
    gc = _Normalised()
    # Inputs that are kept as given (``wd`` and ``aspect`` are properties below)
    lat = _Input()
    long = _Input()
    elevation = _Input()
    temp = _Input()
    rh = _Input()
    cheney_mf_override = _Input()

    def __init__(self):
        # The inputs as given (before the fuel mask); the model uses them with the fuel mask applied
        self._raw = {}
        self._fuel_snapshot = None
        self._hidden_fuel_codes = None
        self._running_fbp = False
        self._wheat_cells = None
        self._wheat_warned = set()
        self.fuel_type = None

        # Explicit d0/dj overrides, their computed results and the foliar moisture result cache
        self._d0_supplied = self._dj_supplied = self._fmc_supplied = None
        self._d0_res = self._dj_res = self._fmc_res = None
        self._fmc_template = None
        self._fmc_cache = None
        self._dj_warned = set()

        # Initialize CFFBPS input parameters
        self.wx_date = None
        self.lat = None
        self.long = None
        self.elevation = None
        self.slope = None
        self.aspect = None
        self.ws = None
        self.wd = None
        self.ffmc = None
        self.bui = None
        self.pc = None
        self.pdf = None
        self.gfl = None
        self.gc = None
        self.d0 = None
        self.dj = None
        self.out_request = None
        self.convert_fuel_type_codes = False
        self.percentile_growth = None

        # Array verification parameter
        self.return_array = None
        self.ref_array = None
        self.initialized = False

        # Initialize multiprocessing block variable
        self.block = None

        # Initialize unique fuel types list
        self.ftypes = None

        # Initialize weather parameters
        self.isi = None
        self.m = None
        self.fF = None
        self.fW = None

        # Initialize slope effect parameters
        self.a = None
        self.b = None
        self.c = None
        self.rsz = None
        self.isz = None
        self.sf = None
        self.rsf = None
        self.isf = None
        self.rsi = None
        self.wse1 = None
        self.wse2 = None
        self.wse = None
        self.wsx = None
        self.wsy = None
        self.wsv = None
        self.raz = None

        # Initialize BUI effect parameters
        self.q = None
        self.bui0 = None
        self.be = None
        self.be_max = None

        # Initialize surface parameters
        self.cf = None
        self.ffc = None
        self.wfc = None
        self.sfc = None
        self.rss = None

        # Initialize foliar moisture content parameters
        self.latn = None
        self.nd = None
        self.fme = None

        # Initialize crown and total fuel consumed parameters
        self.cbh = None
        self.csfi = None
        self.rso = None
        self.rsc = None
        self.c6_blend_cfb = None
        self.percentile_cfb = None
        self.percentile_bros_cfb = None
        self.cfb = None
        self.bros_cfb = None
        self.cfl = None
        self.c6_blend_cfc = None
        self.cfc = None
        self.tfc = None

        # Initialize the backing fire rate of spread parameters
        self.bfW = None
        self.brsi = None
        self.bisi = None
        self.bros = None

        # Initialize default CFFBPS output parameters
        self.fire_type = None
        self.hros = None
        self.hfi = None

        # Initialize C-6 rate of spread parameters
        self.sros = None
        self.cros = None

        # Initialize point ignition acceleration parameter
        self.accel_param = None

        # Initialize fire intensity class parameter
        self.fi_class = None

        # ### CFFBPS reference tables — per-instance mutable copies of the read-only
        # module constants (see cffdrs.cffbps.common.constants). Instance-local copies preserve the
        # historical ability to calibrate one FBP instance (e.g. tweak rosParams for
        # a sensitivity run) without leaking the change into other instances or the
        # shared module tables.
        # Lists for CFFBPS Crown Fire Metric variables
        self.csfiVarList = list(constants.csfiVarList)
        self.rsoVarList = list(constants.rsoVarList)
        self.cfbVarList = list(constants.cfbVarList)
        self.cfcVarList = list(constants.cfcVarList)
        self.cfiVarList = list(constants.cfiVarList)

        # List of open fuel type codes
        self.open_fuel_types = list(constants.open_fuel_types)

        # List of non-crowning fuel type codes
        self.non_crowning_fuels = list(constants.non_crowning_fuels)

        # CFFBPS Canopy Base Height & Canopy Fuel Load Lookup Table (cbh, cfl, ht)
        self.fbpCBH_CFL_HT_LUT = dict(constants.fbpCBH_CFL_HT_LUT)

        # CFFBPS Surface Fire Rate of Spread Parameters (a, b, c, q, BUI0, be_max)
        self.rosParams = dict(constants.rosParams)

    def __setattr__(self, name, value):
        if name == 'fuel_type' and getattr(self, 'initialized', False):
            self._update_inputs({name: value})
        else:
            if name == 'hros' and getattr(self, 'initialized', False):
                self._sync_fuel_type()
                if self._wheat_cells is not None:
                    load, _, _ = self._wheat_load_curing()
                    selected = self._wheat_cells
                    proposed = mask.masked_invalid(mask.asarray(value, dtype=float))
                    head = mask.where(load == 0, 0., mask.masked_where(proposed < 0, proposed))
                    value = mask.where(selected, head, value)
            object.__setattr__(self, name, value)

    def __setstate__(self, state):
        self.__dict__.update(state)
        if '_wheat_cells' not in state:
            self._wheat_cells = None
            self._wheat_warned = set()
            self._raw = self._raw | dict.fromkeys(inputs.WHEAT_WEATHER)
            for name in inputs.WHEAT_WEATHER:
                setattr(self, '_' + name, None)
            for name in ('open_fuel_types', 'non_crowning_fuels'):
                codes = getattr(self, name)
                setattr(self, name, [*codes, *(code for code in constants.WHEAT_CODES if code not in codes)])
            self.fbpCBH_CFL_HT_LUT = self.fbpCBH_CFL_HT_LUT.copy()
            for code in constants.WHEAT_CODES:
                self.fbpCBH_CFL_HT_LUT.setdefault(code, constants.fbpCBH_CFL_HT_LUT[code])
        if '_gcf' in self.__dict__:
            self._gc = self.__dict__.pop('_gcf')
            self._raw = self._raw.copy()
            for suffix in ('', '_omitted', '_scalar_nan', '_edits'):
                old = 'gcf' + suffix
                if old in self._raw:
                    self._raw['gc' + suffix] = self._raw.pop(old)
        if '_wheat_cells' not in state and state.get('initialized', False):
            # Earlier snapshots kept these optional inputs only as effective values.
            for name in ('pc', 'pdf', 'gfl', 'gc'):
                if name not in self._raw:
                    self._raw[name] = getattr(self, name)
        if '_fuel_snapshot' not in state:
            self._fuel_snapshot = None if self.fuel_type is None else self.fuel_type.copy()
        if '_hidden_fuel_codes' not in state:
            self._hidden_fuel_codes = None
        if '_range_policy' not in state:
            self._range_policy = 'error'
        self._running_fbp = False
        if self.initialized:
            self._restore_override_grid()
            self._restore_fuel_grid_shape()

    def _bind_templates(self) -> None:
        """
        Bind every computed result attribute to its zero-filled template (``ffc``, ``wfc`` and ``sfc`` to NaN).
        :return: None
        """
        # ### Bind result attributes to the zero-filled template.
        # runFBP rebinds every one of these to a fresh array returned by its
        # equation, and the equations never mutate their inputs (enforced
        # own-and-return convention), so a single shared template preserves the
        # historical pre-run values (zeros via getParams) without ~40 full-size
        # array copies per initialize() — a real cost on large rasters.
        # NOTE: do not mutate these arrays in place before runFBP; assign whole
        # attributes instead (as setParams and all internal code do).
        template = self.ref_array

        # Weather parameters
        self.isi = template
        self.m = template
        self.fF = template
        self.fW = template

        # Slope effect parameters
        self.a = template
        self.b = template
        self.c = template
        self.rsz = template
        self.isz = template
        self.sf = template
        self.rsf = template
        self.isf = template
        self.rsi = template
        self.wse1 = template
        self.wse2 = template
        self.wse = template
        self.wsx = template
        self.wsy = template
        self.wsv = template
        self.raz = template

        # BUI effect parameters
        self.q = template
        self.bui0 = template
        self.be = template
        self.be_max = template

        # Surface parameters (ffc/wfc/sfc default to NaN, matching calcSFC's
        # unknown-fuel semantics)
        self.ffc = np.full_like(template, np.nan, dtype=np.float64)
        self.wfc = np.full_like(template, np.nan, dtype=np.float64)
        self.sfc = np.full_like(template, np.nan, dtype=np.float64)

        # Foliar moisture content parameters
        self.latn = template
        self.nd = template
        self._fmc_template = template
        self.fme = template
        self._derive_fme_from_the_override()

        # Crown and total fuel consumed parameters
        self.cbh = template
        self.csfi = template
        self.rso = template
        self.c6_blend_cfb = template
        self.percentile_cfb = template
        self.percentile_bros_cfb = template
        self.cfb = template
        self.bros_cfb = template
        self.cfl = template
        self.c6_blend_cfc = template
        self.cfc = template
        self.tfc = template

        # Backing fire rate of spread parameters
        self.bfW = template
        self.brsi = template
        self.bisi = template
        self.bros = template

        # Default CFFBPS output parameters
        self.fire_type = template
        self.hros = template
        self.hfi = template

        # C-6 rate of spread parameters
        self.sros = template
        self.cros = template

        # Point ignition acceleration parameter
        self.accel_param = template

        # Fire intensity class parameter
        self.fi_class = self.ref_int_array

    def _derive_fme_from_the_override(self) -> None:
        """Give ``fme`` the value that matches the explicit ``fmc`` (or the template when there is none)."""
        given = self._fmc_given()
        if given is not None:
            self.fme = fm_eq.calc_fme(fmc=given)
        elif self._fmc_template is not None:
            self.fme = self._fmc_template

    def _effective_slope(self):
        """Use zero slope where the caller flagged flat terrain, retaining the slope mask."""
        flat = mask.filled(self._aspect_in == -1, False)
        slope = self.slope
        if not np.any(flat):
            return slope
        data = np.where(flat, 0, mask.getdata(slope))
        return mask.array(data, mask=np.broadcast_to(mask.getmask(slope), data.shape), copy=False)

    def _fmc_given(self):
        """The explicit ``fmc`` as it stands before ``calcFMC`` runs, or None without an override.

        A cell that asks for a calculation (a negative value, normalised to -1) has no value yet: it is missing
        until ``calcFMC`` (or ``runFBP``) calculates it, so it never passes as a real foliar moisture content.
        """
        supplied = self._fmc_supplied
        if supplied is None:
            return None
        calculate = (np.ma.getdata(supplied) == CALCULATE) & ~np.ma.getmaskarray(supplied)
        if not calculate.any():
            return supplied
        return mask.array(np.ma.getdata(supplied).astype(np.float64), mask=np.ma.getmaskarray(supplied) | calculate)

    def _fuel_masked(self, value, name=None):
        """``value`` with the mask of the fuel grid applied: a cell whose fuel is masked or invalid is missing."""
        if name not in inputs.FUEL_MASKED_NAMES and name is not None:
            return value
        return inputs.apply_fuel_mask(value, inputs.fuel_mask_of(self.fuel_type))

    def _fuel_was_edited(self):
        current, checked = self.fuel_type, self._fuel_snapshot
        return not (np.array_equal(mask.getmask(current), mask.getmask(checked))
                    and np.array_equal(current.filled(0), checked.filled(0)))

    def _preserve_grass_edits(self, updates):
        """Capture writes to the effective grass arrays while keeping other defaults."""
        raw = self._raw.copy()
        expected = (self._resolved_grass(raw)
                    if self._wheat_cells is not None or 'fuel_type' in updates else {})
        for name in ('gfl', 'gc'):
            key = f'{name}_edits'
            if name in updates:
                raw.pop(key, None)
            elif name in expected:
                current = mask.asarray(getattr(self, name), dtype=float).filled(np.nan)
                previous = mask.asarray(expected[name], dtype=float).filled(np.nan)
                changed = (current != previous) & ~(np.isnan(current) & np.isnan(previous))
                if changed.any():
                    # A mask marks unedited cells, while a NaN payload marks an explicit missing edit.
                    raw[key] = mask.where(changed, current, raw.get(key, mask.masked))
        return raw

    def _resolved_grass(self, raw):
        values = {}
        for name in ('gfl', 'gc'):
            source = raw[name]
            if source is not None and (raw.get(f'{name}_omitted') or raw.get(f'{name}_scalar_nan')):
                source = mask.array([inputs.NORMALISED_INPUTS[name]])
            legacy = inputs.normalize_model_input(name, source)
            edits = raw.get(f'{name}_edits')
            if edits is not None:
                replacement = inputs.normalize_model_input(name, mask.masked_invalid(edits.data))
                legacy = mask.where(mask.getmaskarray(edits), legacy, replacement)
            values[name] = legacy
        if self._wheat_cells is not None:
            load, curing, _ = inputs.wheat_load_curing(self._fuel_snapshot, raw, self.ref_array.shape)
            for name, value in (('gfl', load), ('gc', curing)):
                values[name] = mask.where(self._wheat_cells, value, values[name])
        return values

    def _restore_fuel_grid_shape(self) -> None:
        """Repair extra leading axes introduced by old one-cell fuel updates."""
        shape = self.ref_array.shape
        saved_fuel = self._fuel_snapshot
        normalized = inputs.normalize_single_cell_shape(saved_fuel, shape)
        if saved_fuel.shape == normalized.shape:
            return
        inflated = {saved_fuel.shape, np.broadcast_shapes(saved_fuel.shape, shape)}
        rank = max(1, len(shape))
        grid_fields = {*constants.valid_outputs, *('_' + name for name in inputs.FUEL_MASKED_NAMES),
                       '_aspect_in', '_aspect_inv', '_wd_in', '_wd_inv',
                       '_d0_supplied', '_dj_supplied', '_fmc_supplied', '_d0_res', '_dj_res', '_fmc_res',
                       'accel_param', 'bfW', 'bros_cfb', 'brsi', 'c6_blend_cfb', 'c6_blend_cfc', 'isz',
                       'percentile_bros_cfb', 'percentile_cfb'}
        for name in grid_fields - {'fuel_type'}:
            value = self.__dict__.get(name)
            if isinstance(value, np.ndarray) and value.shape in inflated:
                object.__setattr__(self, name, value.reshape(value.shape[-rank:]))
        object.__setattr__(self, 'fuel_type', inputs.normalize_single_cell_shape(self.fuel_type, shape))
        self._fuel_snapshot = normalized

    def _restore_override_grid(self) -> None:
        """Recover the grid of an old one-cell model with a raster override."""
        if self.ref_array.size != 1:
            return
        override_names = ('d0', 'dj', 'fmc')
        overrides = (self._raw.get(name) for name in override_names)
        grids = [value.shape for value in overrides if isinstance(value, np.ndarray) and value.size != 1]
        if not grids:
            return
        shape = np.broadcast_shapes(*grids)
        self.return_array, self.ref_array, self.ref_int_array = inputs.check_array([np.broadcast_to(0., shape)])
        input_names = (*inputs.MODEL_INPUTS, *inputs.WHEAT_WEATHER)
        self._raw = {name: inputs.normalize_single_cell_shape(value, shape) if isinstance(value, np.ndarray) else value
                     for name, value in self._raw.items()}
        slots = {*('_' + name for name in input_names), '_wd_in', '_wd_inv', '_aspect_in', '_aspect_inv',
                 *(f'_{name}_{kind}' for name in override_names for kind in ('supplied', 'res'))}
        for name in slots:
            value = self.__dict__.get(name)
            if value is not None:
                object.__setattr__(self, name, inputs.normalize_single_cell_shape(value, shape))
        self._fmc_cache = None
        if self._wheat_cells is not None:
            self._wheat_cells = np.broadcast_to(inputs.normalize_single_cell_shape(self._wheat_cells, shape), shape)

    def _run_fbp_stages(self) -> list:
        # Check output requests values
        if self.out_request is None:
            # Set default output requests if none provided
            self.out_request = ['hros', 'hfi', 'fire_type']
        else:
            unknown = [var for var in self.out_request if var not in constants.valid_outputs]
            if unknown:
                raise ValueError(
                    f'Unknown out_request value(s): {unknown}. '
                    f'Valid values are: {sorted(constants.valid_outputs)}'
                )

        # ### Model fire behavior with CFFBPS
        # Invert wind direction and aspect
        self.invertWindAspect()
        # Calculate slope factor
        self.calcSF()
        # Calculate zero slope & zero wind ISI
        self.calcISZ()
        # Calculate foliar moisture content
        self.calcFMC()
        # Calculate ISI, RSI, and BE
        self.calcISI_RSI_BE()
        # Calculate ROS
        self.calcROS()
        # Calculate surface fuel consumption
        self.calcSFC()
        # Calculate canopy base height and canopy fuel load
        self.getCBH_CFL()
        # Calculate critical surface fire intensity
        self.calcCSFI()
        # Calculate critical surface fire rate of spread
        self.calcRSO()
        # Calculate temporary C6 CFB/CFC, then deterministic C6 crown and blended heading ROS
        self.calcC6BlendCFB()
        self.calcC6BlendCFC()
        self.calcC6CROS()
        self.calcC6HROS()
        # Calculate directional CFB values used to select percentile-growth regimes
        self.calcPercentileCFB()
        # Calculate ROS percentile growth
        self.calcRosPercentileGrowth()
        # Recalculate final directional CFB from percentile-adjusted ROS
        self.calcCFB()
        # Calculate acceleration parameter
        self.calcAccelParam()
        # Calculate fire type
        self.calcFireType()
        # Calculate crown fuel consumed
        self.calcCFC()
        # Calculate total fuel consumption
        self.calcTFC()
        # Calculate head fire intensity
        self.calcHFI()
        # Calculate fire intensity class
        self.calcFireIntensityClass()

        # Return requested values
        return self.getParams(self.out_request)

    def _set_prepared_override(self, name, raw, supplied):
        self._raw[name] = raw
        if name == 'd0':
            self._d0_supplied, self._d0_res = supplied, None
        elif name == 'dj':
            self._dj_supplied, self._dj_res = supplied, None
        else:
            self._fmc_supplied, self._fmc_res = supplied, None
            self._derive_fme_from_the_override()

    def _sync_fuel_type(self) -> bool:
        """Revalidate writes through the mutable Python fuel array before using cached inputs."""
        if not self.initialized or self._running_fbp or not self._fuel_was_edited():
            return False
        try:
            self._update_inputs({'fuel_type': self.fuel_type}, in_place_fuel=True)
        except (ValueError, inputs.InputRangeWarning, inputs.WheatInputWarning):
            checked = self._fuel_snapshot
            live_fuel = self.fuel_type
            if live_fuel.shape != checked.shape and live_fuel.size == checked.size:
                live_fuel = live_fuel.reshape(checked.shape)
            live_fuel.data[...] = checked.data
            if self._hidden_fuel_codes is not None:
                live_fuel.data[checked.mask] = self._hidden_fuel_codes
            live_fuel.mask = checked.mask
            object.__setattr__(self, 'fuel_type', live_fuel)
            raise
        return True

    def _sync_wheat_grass(self, names):
        if not names:
            return
        for name, values in self._resolved_grass(self._raw).items():
            if name in names:
                setattr(self, '_' + name, values)

    def _update_inputs(self, updates, overrides=None, *, head_injection=None, in_place_fuel=False):
        """Preflight inputs and overrides together, then return the supplied overrides for their setters."""
        overrides = {} if overrides is None else overrides
        if 'fuel_type' not in updates and self._fuel_was_edited():
            updates = {'fuel_type': self.fuel_type, **updates}
            in_place_fuel = True
        raw = self._preserve_grass_edits(updates)
        shape = self.ref_array.shape if self.return_array else ()
        prepared = inputs.prepare_input_updates(
            updates, raw, self._fuel_snapshot, shape=shape, range_policy=self._range_policy,
            convert_fuel_type_codes=self.convert_fuel_type_codes and not in_place_fuel)
        prepared_overrides = inputs.prepare_override_updates(
            overrides, self._raw, prepared.fuel_mask, refresh=prepared.refresh_overrides)
        inputs.warn_input_range_clips(prepared.range_clips)
        next_fuel = self.fuel_type if prepared.fuel is None else prepared.fuel[0]
        next_raw = raw | prepared.raw
        had_wheat = self._wheat_cells is not None
        next_cells = self._wheat_cells
        if prepared.fuel is not None:
            cells = inputs.wheat_selection(next_fuel)
            next_cells = np.broadcast_to(cells, self.ref_array.shape) if cells.any() else None
        has_wheat = next_cells is not None
        if has_wheat and head_injection is not None:
            np.broadcast_to(head_injection, self.ref_array.shape)
        inputs.warn_wheat_inputs(next_fuel, next_raw, self.ref_array.shape)
        if prepared.fuel is not None:
            # The spread stages preserve their templates outside C6 and wheat.
            old_selection = self._wheat_cells if had_wheat else False
            new_selection = next_cells if has_wheat else False
            changed = np.logical_xor(old_selection, new_selection)
            spread = None
            if changed.any():
                spread = (mask.where(changed, 0., self.sros), mask.where(changed, 0., self.cros))
            fuel, self.ftypes = prepared.fuel
            if in_place_fuel:
                # Keep the payload under temporary masks, including if a later edit is rejected.
                live_fuel = self.fuel_type
                if live_fuel.shape != fuel.shape:
                    live_fuel = live_fuel.reshape(fuel.shape)
                np.copyto(live_fuel.data, fuel.data, where=~mask.getmaskarray(fuel))
                live_fuel.mask = fuel.mask
                self._hidden_fuel_codes = live_fuel.data[fuel.mask] if mask.is_masked(fuel) else None
                object.__setattr__(self, 'fuel_type', live_fuel)
            else:
                object.__setattr__(self, 'fuel_type', fuel)
                self._hidden_fuel_codes = None
            self._fuel_snapshot = fuel.copy()
            self._wheat_cells = next_cells
            if spread is not None:
                self.sros, self.cros = spread
        self._raw = next_raw
        self._wheat_warned = set(inputs.WHEAT_CHECKS)
        for name, value in prepared.values.items():
            if (had_wheat or has_wheat) and name in ('gfl', 'gc'):
                continue
            if name in ('wd', 'aspect'):
                setattr(self, '_' + name + '_in', value)
                self._wd_inv = self._aspect_inv = None
            else:
                setattr(self, '_' + name, value)
        if had_wheat or has_wheat:
            names = {'gfl', 'gc'}
            self._sync_wheat_grass(names if prepared.fuel is not None else names & updates.keys())
        for name, (raw, supplied) in prepared_overrides.items():
            if name not in overrides:
                self._set_prepared_override(name, raw, supplied)
        return prepared_overrides

    def _warn_wheat_stage(self, name):
        self._sync_fuel_type()
        if self._wheat_cells is None:
            return
        checks = inputs.WHEAT_STAGE_CHECKS[name]
        if 'moisture' in checks:
            inputs.validate_wheat_context(self.fuel_type, self._raw, self.ref_array.shape)
        pending = checks - self._wheat_warned
        if pending:
            inputs.warn_wheat_inputs(self.fuel_type, self._raw, self.ref_array.shape,
                                     pending, grass=(self.gfl, self.gc))
            self._wheat_warned.update(pending)

    def _wheat_load_curing(self):
        return inputs.wheat_load_curing(
            self.fuel_type, self._raw, self.ref_array.shape, grass=(self.gfl, self.gc))

    def _wheat_moisture(self):
        return wheat.resolve_moisture(self.temp, self.rh, self.cheney_mf_override)

    @property
    def aspect(self):
        return self._aspect_inv if self._aspect_inv is not None else self._aspect_in

    @aspect.setter
    def aspect(self, value):
        if getattr(self, 'initialized', False):
            self._update_inputs({'aspect': value})
        else:
            normalized = None if value is None else inputs.normalize_input('aspect', value)
            self._raw['aspect'] = normalized
            self._aspect_in = self._fuel_masked(normalized)
            self._wd_inv = self._aspect_inv = None

    def calcAccelParam(self) -> None:
        """
        Function to calculate acceleration parameter for a fire starting from a point ignition source.

        :return: None
        """
        self._sync_fuel_type()
        self.accel_param = growth_eq.calc_accel_param(
            fuel_type=self._fuel_snapshot, ftypes=self.ftypes,
            open_fuel_types=self.open_fuel_types,
            cfb=self.cfb, accel_param=self.accel_param,
        )
        return

    def calcC6BlendCFB(self) -> None:
        """Calculate the temporary SROS-derived CFB used by the deterministic C6 blend."""
        self._sync_fuel_type()
        self.c6_blend_cfb = crown_eq.calc_c6_blend_cfb(
            fuel_type=self._fuel_snapshot, sros=self.sros, rso=self.rso,
        )
        return

    def calcC6BlendCFC(self) -> None:
        """Calculate temporary CFC from C6 blend CFB for CROS activation."""
        self._sync_fuel_type()
        self.c6_blend_cfc = consumption_eq.calc_cfc(
            fuel_type=self._fuel_snapshot, cfb=self.c6_blend_cfb,
            cfl=self.cfl, pc=self.pc, pdf=self.pdf,
        )
        return

    def calcC6CROS(self) -> None:
        """Calculate C6 crown-fire rate of spread."""
        self._sync_fuel_type()
        self.cros = ros_eq.calc_c6_cros(
            fuel_type=self._fuel_snapshot, cfc=self.c6_blend_cfc,
            isi=self.isi, fme=self.fme, cros=self.cros,
        )
        return

    def calcC6HROS(self) -> None:
        """Blend C6 surface and crown ROS into deterministic heading ROS."""
        self._sync_fuel_type()
        self.hros = ros_eq.calc_c6_hros(
            fuel_type=self._fuel_snapshot, sros=self.sros, cros=self.cros,
            c6_blend_cfb=self.c6_blend_cfb, hros=self.hros,
        )
        return

    def calcCFB(self) -> None:
        """Calculate final directional CFB from percentile-adjusted HROS/BROS.

        Final heading CFB drives downstream fire behavior. Final backing CFB is
        retained as directionally consistent facade state; no current downstream
        equation consumes it.
        """
        self._sync_fuel_type()
        self.cfb = crown_eq.calc_cfb(
            fuel_type=self._fuel_snapshot, ftypes=self.ftypes,
            non_crowning_fuels=self.non_crowning_fuels,
            rso=self.rso, ros=self.hros,
        )
        self.bros_cfb = crown_eq.calc_cfb(
            fuel_type=self._fuel_snapshot, ftypes=self.ftypes,
            non_crowning_fuels=self.non_crowning_fuels,
            rso=self.rso, ros=self.bros,
        )
        return

    def calcCFC(self) -> None:
        """
        Function calculates crown fuel consumed (kg/m^2).

        :return: None
        """
        self._sync_fuel_type()
        self.cfc = consumption_eq.calc_cfc(
            fuel_type=self._fuel_snapshot, cfb=self.cfb, cfl=self.cfl, pc=self.pc, pdf=self.pdf,
        )
        return

    def calcCSFI(self) -> None:
        """
        Function to calculate the critical surface fire intensity (CSFI).

        :return: None
        """
        self._sync_fuel_type()
        self.csfi = crown_eq.calc_csfi(fuel_type=self._fuel_snapshot, cbh=self.cbh, fmc=self.fmc)
        return

    def calcFireIntensityClass(self) -> None:
        """
        Function to calculate the fire intensity class based on fire intensity (FI).

        :return: None
        """
        self._sync_fuel_type()
        self.fi_class = behavior_eq.calc_fire_intensity_class(hfi=self.hfi)
        if self._wheat_cells is not None:
            fi_class = mask.filled(self.fi_class, -99)
            self.fi_class = mask.where(self._wheat_cells, fi_class, self.fi_class)
        return

    def calcFireType(self) -> None:
        """
        Function to calculate fire type (1: surface, 2: intermittent crown, 3: active crown)

        :return: None
        """
        self._sync_fuel_type()
        self.fire_type = behavior_eq.calc_fire_type(fuel_type=self._fuel_snapshot, cfb=self.cfb)
        if self._wheat_cells is not None:
            positive = mask.filled(np.isfinite(self.hros) & (self.hros > 0), False)
            self.fire_type = mask.where(self._wheat_cells, positive.astype(int), self.fire_type)
        return

    def calcFMC(self,
                d0: int | None = None,
                dj: int | None = None,
                fmc: float | None = None,
                lat: float | None = None,
                long: float | None = None,
                elevation: float | None = None,
                wx_date: int | None = None) -> None:
        """
        Function to calculate foliar moisture content (FMC) and foliar moisture effect (FME).
        :return: None
        """
        given = dict(d0=d0, dj=dj, fmc=fmc, lat=lat, long=long, elevation=elevation, wx_date=wx_date)
        self.setParams({name: value for name, value in given.items() if value is not None})
        self._sync_fuel_type()

        # Results always reflect the current inputs: an identical repeat call reuses the previous
        # result, found by an exact fingerprint of every input (content, mask, dtype and shape).
        key = (fingerprint(self.lat, self.long, self.elevation, self._d0_supplied, self._dj_supplied,
                           self._fmc_supplied),
               self.wx_date)
        cache = self._fmc_cache
        if cache is None or cache[0] != key:
            dj_effective = None
            if self._dj_supplied is not None:
                dj_effective = resolve_dj_override(self._dj_supplied, self.wx_date, self._dj_warned)
            result = fm_eq.calc_foliar_moisture(
                lat=self.lat, long=self.long, elevation=self.elevation, wx_date=self.wx_date,
                d0_override=self._d0_supplied, dj_override=dj_effective, fmc_override=self._fmc_supplied,
            )
            # The cache owns private copies; attributes always receive further copies.
            cache = self._fmc_cache = (key, tuple(r.copy() for r in result))
        self.latn, self._d0_res, self._dj_res, self.nd, self._fmc_res, self.fme = (r.copy() for r in cache[1])
        return

    def calcHFI(self) -> None:
        """
        Function to calculate fire type, total fuel consumption, and head fire intensity

        :returns: None
        """
        self._warn_wheat_stage('calcHFI')
        self.hfi = behavior_eq.calc_hfi(hros=self.hros, tfc=self.tfc)
        if self._wheat_cells is not None:
            intensity = self.hros * self.tfc * wheat.heat_yield(self._wheat_moisture()) / 60.
            intensity = mask.where(self.hros == 0, 0., intensity)
            self.hfi = mask.where(self._wheat_cells, intensity, self.hfi)
        return

    def calcISI_RSI_BE(self) -> None:
        """
        Function to calculate the slope-/wind-adjusted Initial Spread Index (ISI),
        rate of spread (RSI), and the BUI buildup effect (BE) using NumPy masked arrays.

        :return: None
        """
        self._warn_wheat_stage('calcISI_RSI_BE')
        result = sw_eq.calc_isi_rsi_be(
            fuel_type=self._fuel_snapshot, ros_params=self.rosParams, gc=self.gc,
            isz=self.isz, sf=self.sf, pc=self.pc, pdf=self.pdf, bui=self.bui,
            fF=self.fF, wd=self.wd, aspect=self.aspect, ws=self.ws,
            ref_array=self.ref_array, slope=self._effective_slope(),
        )
        # ISIRSIBEResult field names match the facade attribute names by contract.
        for key, value in result._asdict().items():
            setattr(self, key, value)
        if self._wheat_cells is not None:
            _, curing, _ = self._wheat_load_curing()
            cells = self._wheat_cells
            shape = cells.shape
            fuel = np.broadcast_to(self._fuel_snapshot.data, shape)[cells]
            def selected(value):
                data = mask.asarray(value, dtype=float).filled(np.nan)
                return np.broadcast_to(data, shape)[cells]
            speed, bearing = wheat.effective_wind(
                fuel, selected(self.ws), selected(self._wd_in), selected(self.slope),
                selected(self._aspect_in), selected(self._wheat_moisture()), selected(curing),
            )
            self.wsv = mask.array(np.broadcast_to(self.wsv.data, shape),
                                  mask=np.broadcast_to(mask.getmaskarray(self.wsv), shape), copy=True)
            self.raz = mask.array(np.broadcast_to(self.raz.data, shape),
                                  mask=np.broadcast_to(mask.getmaskarray(self.raz), shape), copy=True)
            self.wsv[cells], self.raz[cells] = speed, bearing
            for name in constants.WHEAT_MISSING_OUTPUTS:
                if name not in ('ffc', 'wfc'):
                    attr = 'bfW' if name == 'bfw' else name
                    setattr(self, attr, mask.where(cells, mask.masked, getattr(self, attr)))
        return

    def calcISZ(self) -> None:
        """
        Function to calculate the initial spread index with no wind/no slope effects
        :return: None
        """
        self._sync_fuel_type()
        self.m, self.fF, self.isz = sw_eq.calc_isz(self.ffmc)
        return

    def calcPercentileCFB(self) -> None:
        """Calculate directional CFB values used only to select percentile regimes."""
        self._sync_fuel_type()
        self.percentile_cfb = crown_eq.calc_cfb(
            fuel_type=self._fuel_snapshot, ftypes=self.ftypes,
            non_crowning_fuels=self.non_crowning_fuels,
            rso=self.rso, ros=self.hros,
        )
        self.percentile_bros_cfb = crown_eq.calc_cfb(
            fuel_type=self._fuel_snapshot, ftypes=self.ftypes,
            non_crowning_fuels=self.non_crowning_fuels,
            rso=self.rso, ros=self.bros,
        )
        return

    def calcROS(self) -> None:
        """
        Function to model the fire rate of spread (m/min).
        For C6, this is the surface fire heading and backing rate of spread.
        For all other fuel types, this is the overall heading and backing fire rate of spread.

        :return: None
        """
        self._warn_wheat_stage('calcROS')
        self.hros, self.bros, self.sros = ros_eq.calc_ros(
            rsi=self.rsi, brsi=self.brsi, be=self.be,
            fuel_type=self._fuel_snapshot, bui=self.bui, sros=self.sros,
        )
        if self._wheat_cells is not None:
            cells = self._wheat_cells
            shape = cells.shape
            load, curing, _ = self._wheat_load_curing()
            fuel = np.broadcast_to(self._fuel_snapshot.data, shape)[cells]
            speed = np.broadcast_to(mask.asarray(self.wsv, dtype=float).filled(np.nan), shape)[cells]
            moisture = np.broadcast_to(self._wheat_moisture().filled(np.nan), shape)[cells]
            curing = np.broadcast_to(mask.asarray(curing, dtype=float).filled(np.nan), shape)[cells]
            head, back = wheat.spread_rates(fuel, speed, moisture, curing)
            self.hros[cells] = mask.where(load[cells] == 0, 0., head)
            self.bros[cells] = mask.where(load[cells] == 0, 0., back)
            self.sros[cells] = self.hros[cells]
        return

    def calcRosPercentileGrowth(self) -> None:
        """
        Calculates the rate of spread (ROS) percentile growth for head fire and backing fire rates of spread.

        Meaning: the value is a percentile of the ROS distribution (model error only; see Han & Braun 2014).
        Among fires with the same fuel, weather inputs and fire type, the model implies about (100 - p)% spread at
        least as fast as the ROS at percentile p: 75 gives an ROS reached or exceeded in about 25% of such fires and
        25 gives one reached or exceeded in about 75%. 50 is the unadjusted ROS. This holds for head fire in the
        adjusted fuels (C-1 to C-7); backing-fire noise is scaled down by k(wind speed), and other fuels are unchanged.

        :return: None
        """
        self._sync_fuel_type()
        self.hros, self.bros = growth_eq.calc_ros_percentile_growth(
            percentile_growth=self.percentile_growth, fuel_type=self._fuel_snapshot,
            hros_cfb=self.percentile_cfb, bros_cfb=self.percentile_bros_cfb, wsv=self.wsv,
            hros=self.hros, bros=self.bros,
        )
        return

    def calcRSO(self) -> None:
        """
        Function to calculate the critical surface fire rate of spread (RSO).

        :return: None
        """
        self._sync_fuel_type()
        self.rso = crown_eq.calc_rso(sfc=self.sfc, csfi=self.csfi)
        if self._wheat_cells is not None:
            self.rso = mask.where(self._wheat_cells, 0., self.rso)
        return

    def calcSF(self) -> None:
        """
        Function to calculate the slope factor
        :return: None
        """
        self._sync_fuel_type()
        self.sf = sw_eq.calc_sf(self._effective_slope())
        return

    def calcSFC(self) -> None:
        """
        Function to calculate forest floor consumption (FFC), woody fuel consumption (WFC),
        and total surface fuel consumption (SFC) for all fuel types.
        :return: None
        """
        self._warn_wheat_stage('calcSFC')
        self.ffc, self.wfc, self.sfc = consumption_eq.calc_sfc(
            fuel_type=self._fuel_snapshot, ffmc=self.ffmc, bui=self.bui,
            pc=self.pc, gfl=self.gfl, ref_array=self.ref_array,
        )
        if self._wheat_cells is not None:
            load, _, _ = self._wheat_load_curing()
            self.sfc = mask.where(self._wheat_cells, load, self.sfc)
        return

    def calcTFC(self) -> None:
        """
        Function to calculate total fuel consumed (kg/m^2).

        For legacy fuels, consumption is zero where head spread is zero and missing where
        head spread is missing. For wheat fuels, zero head spread gives zero sfc and tfc.
        Wheat cfc is zero and ffc and wfc remain missing. The adjustment follows the crown
        calculations, which use the surface consumption formula value.

        :return: None
        """
        self._warn_wheat_stage('calcTFC')
        self.ffc, self.wfc, self.sfc, self.cfc = consumption_eq.zero_without_spread(
            hros=self.hros, values=(self.ffc, self.wfc, self.sfc, self.cfc))
        if self._wheat_cells is not None:
            load, _, _ = self._wheat_load_curing()
            self.sfc = mask.where(self._wheat_cells, mask.where(self.hros == 0, 0., load), self.sfc)
            self.cfc = mask.where(self._wheat_cells, 0., self.cfc)
            self.ffc = mask.where(self._wheat_cells, mask.masked, self.ffc)
            self.wfc = mask.where(self._wheat_cells, mask.masked, self.wfc)
        self.tfc = consumption_eq.calc_tfc(sfc=self.sfc, cfc=self.cfc)
        return

    @property
    def d0(self):
        return self._d0_res if self._d0_res is not None else self._d0_supplied

    @d0.setter
    def d0(self, value):
        self.set_override('d0', value)

    @property
    def dj(self):
        return self._dj_res if self._dj_res is not None else self._dj_supplied

    @dj.setter
    def dj(self, value):
        self.set_override('dj', value)

    @property
    def fmc(self):
        if self._fmc_res is not None:
            return self._fmc_res
        given = self._fmc_given()
        return given if given is not None else self._fmc_template

    @fmc.setter
    def fmc(self, value):
        self.set_override('fmc', value)

    @property
    def gcf(self):
        inputs.warn_gcf()
        return self.gc

    @gcf.setter
    def gcf(self, value):
        inputs.warn_gcf(stacklevel=4)
        self.gc = value

    def getCBH_CFL(self, ftype: int | None = None, cbh: float | None = None,
                   cfl: float | None = None) -> None:
        """
        Function to get the default CFFBPS canopy base height (CBH) and canopy fuel load (CFL)
        values for a specified fuel type.

        :param ftype: The numeric FBP fuel type code.
        :param cbh: A specific cbh value to use instead of the default (only for C6 fuel types)
        :param cfl: A specific cfl value to use instead of the default (only for C6 fuel types)
        :return: None
        """
        self._sync_fuel_type()
        self.cbh, self.cfl = crown_eq.calc_cbh_cfl(
            fuel_type=self._fuel_snapshot, cbh=self.cbh, cfl=self.cfl,
            cbh_cfl_ht_lut=self.fbpCBH_CFL_HT_LUT,
            ftype=ftype, cbh_override=cbh, cfl_override=cfl,
        )
        return

    def getParams(self, out_request: list[str]) -> list:
        """
        Function to output requested dataset parameters from the FBP class.

        :param out_request: List of requested FBP parameters.
        :return: List of requested outputs.
        """
        fuel = self.fuel_type
        if 'fuel_type' in out_request and mask.is_masked(fuel):
            fuel = mask.array(fuel.filled(0), mask=fuel.mask, copy=False)
        # Dictionary of CFFBPS parameters
        fbp_params = {
            # Default output variables
            'fire_type': self.fire_type,  # Type of fire (surface, intermittent crown, active crown)
            'hros': self.hros,  # Head fire rate of spread (m/min)
            'hfi': self.hfi,  # Head fire intensity (kW/m)

            # Fuel type variables
            'fuel_type': fuel,  # Fuel type codes

            # Weather variables
            'ws': self.ws,  # Observed wind speed (km/h)
            'wd': self.wd,  # Wind azimuth/direction (degrees)
            'm': self.m,  # Moisture content equivalent of the FFMC (%, value from 0-100+)
            'fF': self.fF,  # Fine fuel moisture function in the ISI equation
            'fW': self.fW,  # Wind function in the ISI equation
            'ffmc': self.ffmc,  # Fine fuel moisture code
            'bui': self.bui,  # Build-up index
            'isi': self.isi,  # Final calculated ISI, accounting for wind and slope

            # Slope + wind effect variables
            'a': self.a,  # Rate of spread equation coefficient
            'b': self.b,  # Rate of spread equation coefficient
            'c': self.c,  # Rate of spread equation coefficient
            'rsz': self.rsz,  # Surface spread rate with zero wind on level terrain
            'sf': self.sf,  # Slope factor
            'rsf': self.rsf,  # Spread rate with zero wind, upslope
            'isf': self.isf,  # ISI, with zero wind upslope
            'rsi': self.rsi,  # Initial spread rate without BUI effect
            'wse1': self.wse1,  # Original slope equivalent wind speed value for cases where WSE1 <= 40
            'wse2': self.wse2,  # New slope equivalent wind speed value for cases where WSE1 > 40
            'wse': self.wse,  # Slope equivalent wind speed
            'wsx': self.wsx,  # Net vectorized wind speed in the x-direction
            'wsy': self.wsy,  # Net vectorized wind speed in the y-direction
            'wsv': self.wsv,  # Net vectorized wind speed
            'raz': self.raz,  # Net vectorized wind direction

            # BUI effect variables
            'q': self.q,  # Proportion of maximum rate of spread at BUI equal to 50
            'bui0': self.bui0,  # Average BUI for each fuel type
            'be': self.be,  # Buildup effect on spread rate
            'be_max': self.be_max,  # Maximum allowable BE value

            # Surface fuel variables
            'ffc': self.ffc,  # Estimated forest floor consumption
            'wfc': self.wfc,  # Estimated woody fuel consumption
            'sfc': self.sfc,  # Estimated total surface fuel consumption

            # Foliar moisture content variables
            'latn': self.latn,  # Normalized latitude
            'dj': self.dj,  # Julian date of day being modelled
            'd0': self.d0,  # Julian date of minimum foliar moisture content
            'nd': self.nd,  # number of days between modelled fire date and d0
            'fmc': self.fmc,  # foliar moisture content
            'fme': self.fme,  # foliar moisture effect

            # Critical crown fire threshold variables
            'csfi': self.csfi,  # Critical intensity (kW/m)
            'rso': self.rso,  # Critical rate of spread (m/min)

            # Backing fire spread variables
            'bfw': self.bfW,  # The backing fire wind function
            'bisi': self.bisi,  # The ISI associated with the backing fire rate of spread
            'bros': self.bros,  # Backing rate of spread (m/min)

            # C-6 specific variables
            'sros': self.sros,  # Surface fire rate of spread (m/min)
            'cros': self.cros,  # Crown fire rate of spread (m/min)

            # Crown fuel parameters
            'cbh': self.cbh,  # Height to live crown base (m)
            'cfb': self.cfb,  # Crown fraction burned (proportion, value ranging from 0-1)
            'cfl': self.cfl,  # Crown fuel load (kg/m^2)
            'cfc': self.cfc,  # Crown fuel consumed

            # Final fuel parameters
            'tfc': self.tfc,  # Total fuel consumed

            # Acceleration parameter
            'accel': self.accel_param,  # Acceleration parameter for point source ignition

            # Fire Intensity Class parameter
            'fi_class': self.fi_class,  # Fire intensity class (1-6)
        }

        def _to_plain(arr):
            # Guard to fill returned arrays with NaN at masked cells so downstream nanmax/isfinite guards
            # treat them as missing instead of as real values.
            if isinstance(arr, np.ma.MaskedArray) and np.issubdtype(arr.dtype, np.floating):
                return arr.filled(np.nan)
            return arr.data

        # Retrieve requested parameters
        if self.return_array:
            return [
                _to_plain(fbp_params.get(var))[0] if fbp_params.get(var, None) is not None
                                                     and fbp_params.get(var).ndim > 3
                else _to_plain(fbp_params.get(var)) if fbp_params.get(var, None) is not None
                else np.nan
                for var in out_request
            ]
        else:
            if self._wheat_cells is not None:
                return [np.nan if fbp_params.get(var) is None or mask.is_masked(fbp_params[var])
                        else fbp_params[var].item() for var in out_request]
            # Explicit missing dates must stay missing in scalar FMC exports (D15).
            for name in ('d0', 'dj', 'fmc', 'fme'):
                value = fbp_params[name]
                missing_date = any(v is not None and np.ma.getmaskarray(v).any()
                                   for v in (self._d0_supplied, self._dj_supplied, self._fmc_supplied))
                if missing_date and value is not None and np.ma.getmaskarray(value).any():
                    fbp_params[name] = mask.array([np.nan], mask=False)
            return [
                fbp_params.get(var).item() if fbp_params.get(var, None) is not None
                                              and fbp_params.get(var).ndim == 0
                else (fbp_params.get(var))[0].item() if fbp_params.get(var, None) is not None
                else np.nan
                for var in out_request
            ]

    def initialize(self,
                   fuel_type: int | str | np.ndarray | None = None,
                   wx_date: int | None = None,
                   lat: float | int | np.ndarray | None = None,
                   long: float | int | np.ndarray | None = None,
                   elevation: float | int | np.ndarray | None = None,
                   slope: float | int | np.ndarray | None = None,
                   aspect: float | int | np.ndarray | None = None,
                   ws: float | int | np.ndarray | None = None,
                   wd: float | int | np.ndarray | None = None,
                   ffmc: float | int | np.ndarray | None = None,
                   bui: float | int | np.ndarray | None = None,
                   pc: float | int | np.ndarray | None = 50,
                   pdf: float | int | np.ndarray | None = 35,
                   gfl: float | int | np.ndarray | inputs._Omission | None = inputs.OMITTED,
                   gc: float | int | np.ndarray | inputs._Omission | None = inputs.OMITTED,
                   d0: int | None = None,
                   dj: int | None = None,
                   out_request: list | tuple | None = None,
                   convert_fuel_type_codes: bool | None = False,
                   percentile_growth: float | int | None = 50,
                   fmc: float | int | np.ndarray | None = None, *,
                   out_of_range: str = 'error', temp=None, rh=None, cheney_mf_override=None,
                   gcf=inputs.OMITTED) -> None:
        """
        Initialize the FBP object with the provided parameters.

        :param fuel_type: CFFBPS fuel type (numeric codes 1–20 and 30–32)
            Model 1: C-1 fuel type ROS model
            Model 2: C-2 fuel type ROS model
            Model 3: C-3 fuel type ROS model
            Model 4: C-4 fuel type ROS model
            Model 5: C-5 fuel type ROS model
            Model 6: C-6 fuel type ROS model
            Model 7: C-7 fuel type ROS model
            Model 8: D-1 fuel type ROS model
            Model 9: D-2 fuel type ROS model
            Model 10: M-1 fuel type ROS model
            Model 11: M-2 fuel type ROS model
            Model 12: M-3 fuel type ROS model
            Model 13: M-4 fuel type ROS model
            Model 14: O-1a fuel type ROS model
            Model 15: O-1b fuel type ROS model
            Model 16: S-1 fuel type ROS model
            Model 17: S-2 fuel type ROS model
            Model 18: S-3 fuel type ROS model
            Model 19: Non-fuel (NF)
            Model 20: Water (WA)
            Model 30: Cheney natural grass (unharvested wheat)
            Model 31: Cheney cut or grazed grass (harvested wheat)
            Model 32: Cheney eaten-out grass (harvested and baled wheat)
        :param wx_date: Date of weather observation (used for fmc calculation) (YYYYMMDD)
        :param lat: Latitude of area being modelled (Decimal Degrees, floating point)
        :param long: Longitude of area being modelled (Decimal Degrees, floating point)
        :param elevation: Elevation of area being modelled (m)
        :param slope: Ground slope angle/tilt of area being modelled (%)
        :param aspect: Ground slope aspect/azimuth of area being modelled (degrees)
        :param ws: Wind speed (km/h @ 10m height)
        :param wd: Wind direction (degrees, direction wind is coming from)
        :param ffmc: CFFWIS Fine Fuel Moisture Code
        :param bui: CFFWIS Buildup Index
        :param pc: Percent conifer (%, value from 0-100)
        :param pdf: Percent dead fir (%, value from 0-100)
        :param gfl: Grass fuel load (kg/m^2)
        :param gc: Grass curing factor (%, value from 0-100)
        :param temp: Air temperature (°C) for the AM60 moisture estimate for codes 30–32
        :param rh: Relative humidity (%) for the AM60 moisture estimate for codes 30–32
        :param cheney_mf_override: Measured standing dead-fuel moisture (%) for codes 30–32.
            Finite values override the AM60 estimate cell by cell.
        :param d0: Julian date of minimum foliar moisture content (if None, it will be calculated based on latitude).
            In an array a negative cell (use -1) is calculated; a negative scalar is the same as None
        :param dj: Julian date of modelled fire (if None, it will be calculated from wx_date). In an array a negative
            cell (use -1) is calculated; a negative scalar is the same as None
        :param out_request: Tuple or list of CFFBPS output variables
            # Default output variables
            fire_type = Type of fire predicted to occur (surface, intermittent crown, active crown)
            hros = Head fire rate of spread (m/min)
            hfi = head fire intensity (kW/m)

            # Weather variables
            ws = Observed wind speed (km/h)
            wd = Wind azimuth/direction (degrees)
            m = Moisture content equivalent of the FFMC (%, value from 0-100+)
            fF = Fine fuel moisture function in the ISI
            fW = Wind function in the ISI
            ffmc = Fine Fuel Moisture Code
            bui = Buildup Index
            isi = Final calculated ISI, accounting for wind and slope

            # Slope + wind effect variables
            a = Rate of spread equation coefficient
            b = Rate of spread equation coefficient
            c = Rate of spread equation coefficient
            RSZ = Surface spread rate with zero wind on level terrain
            SF = Slope factor
            RSF = spread rate with zero wind, upslope
            ISF = ISI, with zero wind upslope
            RSI = Initial spread rate without BUI effect
            WSE1 = Original slope equivalent wind speed value
            WSE2 = New slope equivalent wind speed value for cases where WSE1 > 40 (capped at max of 112.45)
            WSE = Slope equivalent wind speed
            WSX = Net vectorized wind speed in the x-direction
            WSY = Net vectorized wind speed in the y-direction
            WSV = (aka: slope-adjusted wind speed) Net vectorized wind speed (km/h)
            RAZ = (aka: slope-adjusted wind direction) Net vectorized wind direction (degrees)

            # BUI effect variables
            q = Proportion of maximum rate of spread at BUI equal to 50
            bui0 = Average BUI for each fuel type
            BE = Buildup effect on spread rate
            be_max = Maximum allowable BE value

            # Surface fuel variables
            ffc = Estimated forest floor consumption
            wfc = Estimated woody fuel consumption
            sfc = Estimated total surface fuel consumption

            # Foliar moisture content variables
            latn = Normalized latitude
            d0 = Julian date of minimum foliar moisture content
            nd = number of days between modelled fire date and d0
            fmc = foliar moisture content
            fme = foliar moisture effect

            # Backing fire rate of spread variables
            bfW = backing fire wind speed component (km/h)
            brsi = backing fire spread rate without BUI effect (m/min)
            bisi = backing fire ISI without BUI effect
            bros = backing fire rate of spread (m/min)

            # Critical crown fire threshold variables
            csfi = critical intensity (kW/m)
            rso = critical rate of spread (m/min)

            # Crown fuel parameters
            cbh = Height to live crown base (m)
            cfb = Crown fraction burned (proportion, value ranging from 0-1)
            cfl = Crown fuel load (kg/m^2)
            cfc = Crown fuel consumed (kg/m^2)

            # Final fuel parameters
            tfc = Total fuel consumed

            # Acceleration parameter
            accel = Acceleration parameter for point source ignition

            # Fire Intensity Class parameter
            fi_class = Fire intensity class (1-6)

        :param convert_fuel_type_codes: Convert from CFS cffdrs R fuel type grid codes
            to the grid codes used in this module
        :param percentile_growth: ROS percentile (0-100). 50 (default) gives the unadjusted FBP ROS. Among fires
            with the same fuel, weather inputs and fire type, the model implies about (100 - p)% spread at least as fast
            as the ROS at percentile p: 75 gives an ROS reached or exceeded in about 25% of such fires, and 25 gives
            one reached or exceeded in about 75%. Values above 50 are faster than typical and values below 50 are
            slower. It is a quantile, not a percent change: the multiplier depends on the fuel type and ROS (e.g. 95
            scales surface-fire ROS by about 4.6x). Only conifer fuels C-1 to C-7 are adjusted (C-1 in the crown regime
            only, C-5 in the surface regime only); all other fuels return the unadjusted ROS. Values outside
            (0.001, 99.999) are capped to those bounds.
        :param fmc: foliar moisture content (%), scalar or array (if None, it will be calculated from the distance
            in days between dj and d0). Like d0 and dj it is an explicit override: it is used by every later
            calcFMC and runFBP until it is replaced, cleared with None or a new initialize is made; a NaN cell is
            missing. The foliar moisture effect (fme) is always derived from the fmc that is used. In an array a
            negative cell (use -1) is calculated by calcFMC/runFBP (NaN before that); a negative scalar is None.

        ``out_of_range='error'`` raises a structured error for out-of-range inputs.
        Use ``'clip'`` for clipping with a diagnostic warning per affected field.

        Missing data must be masked (masked arrays or NaN); nodata values such as -999 are ordinary numbers. The mask of
        fuel_type (masked, invalid or fractional codes) is applied to every other input and override.
        """
        # Verify and coerce the inputs (shared with the other backends)
        gc = inputs.resolve_gc(gc, gcf)
        prepared = inputs.prepare_inputs(
            fuel_type=fuel_type, wx_date=wx_date, lat=lat, long=long, elevation=elevation,
            slope=slope, aspect=aspect, ws=ws, wd=wd, ffmc=ffmc, bui=bui,
            pc=pc, pdf=pdf, gfl=gfl, gc=gc, d0=d0, dj=dj, fmc=fmc,
            out_request=out_request, convert_fuel_type_codes=convert_fuel_type_codes, out_of_range=out_of_range,
            temp=temp, rh=rh, cheney_mf_override=cheney_mf_override,
        )
        inputs.warn_input_range_clips(prepared.range_clips)
        inputs.warn_wheat_inputs(prepared.verified.fuel_type, prepared.raw, prepared.ref_array.shape)
        self._range_policy = prepared.range_policy
        self.return_array = prepared.return_array
        self.ref_array = prepared.ref_array
        self.ref_int_array = prepared.ref_int_array

        # Prepared model inputs can go directly to their storage without rerunning update validation.
        for key, value in prepared.verified._asdict().items():
            if key in ('wd', 'aspect'):
                setattr(self, '_' + key + '_in', value)
            elif key in inputs.MODEL_INPUTS:
                setattr(self, '_' + key, value)
            else:
                object.__setattr__(self, key, value)
        self._raw = dict(prepared.raw)
        self._fuel_snapshot = self.fuel_type.copy()
        self._hidden_fuel_codes = None
        for name in inputs.WHEAT_WEATHER:
            setattr(self, '_' + name, self._raw[name])
        cells = inputs.wheat_selection(self.fuel_type)
        self._wheat_cells = np.broadcast_to(cells, self.ref_array.shape) if cells.any() else None
        if self._wheat_cells is not None:
            self._sync_wheat_grass({'gfl', 'gc'})
        self._wheat_warned = set()
        self._wd_inv = self._aspect_inv = None
        self.wx_date = wx_date
        self.out_request = out_request
        self.convert_fuel_type_codes = convert_fuel_type_codes
        self.percentile_growth = percentile_growth
        self._fmc_cache = None
        self._dj_warned = set()

        self._bind_templates()

        # Set initialized to True
        self.initialized = True

        return

    def invertWindAspect(self):
        """
        Function to invert/flip wind direction and aspect by 180 degrees
        :return: None
        """
        self._sync_fuel_type()
        aspect = self._aspect_in
        flat = mask.filled(aspect == -1, False)
        if np.any(flat):
            aspect = mask.where(flat, 0, aspect)
        self._wd_inv, self._aspect_inv = sw_eq.invert_wind_aspect(self._wd_in, aspect)
        return

    def reset(self) -> None:
        """
        Discard every computed or injected result and return to the freshly initialised state.

        Inputs (including later assignments), explicit ``d0``/``dj`` overrides, ``out_request``,
        ``percentile_growth``, the instance tables and the foliar moisture result cache are kept.
        :return: None
        :raises ValueError: if the class has not been initialized
        """
        if not self.initialized:
            raise ValueError('FBP class must be initialized before running calculations. Call "initialize" first.')
        self._sync_fuel_type()
        self._wd_inv = self._aspect_inv = None
        self._d0_res = self._dj_res = self._fmc_res = None
        self._wheat_warned = set()
        self._bind_templates()

    def runFBP(self, block: np.ndarray | None = None) -> list:
        """
        Function to automatically run CFFBPS modelling.

        :param block: The array of partial data (block) to run FBP with.
        :returns:
            Tuple of values requested through out_request parameter. Default values are fire_type, hros, and hfi.
        :raises ValueError: if out_request contains any name not in
            cffdrs.cffbps.common.constants.valid_outputs.
        """
        if not self.initialized:
            raise ValueError('FBP class must be initialized before running calculations. Call "initialize" first.')

        if block is not None:
            self.block = block

        fuel_updated = self._sync_fuel_type()
        self._running_fbp = True
        try:
            self.reset()
            if fuel_updated:
                self._wheat_warned.update(inputs.WHEAT_CHECKS)
            return self._run_fbp_stages()
        finally:
            self._running_fbp = False


    def set_override(self, name: str, values) -> None:
        """
        Set or clear an explicit ``d0``, ``dj`` or ``fmc`` for the foliar moisture calculation.

        An explicit value takes priority over the derived value and persists (across ``runFBP`` and ``reset``)
        until it is replaced, cleared (``None``) or a new ``initialize`` is made. Scalars, arrays and masked
        arrays are accepted; NaN and masked cells are missing (a missing ``d0`` or ``dj`` makes that cell's
        ``fmc`` and ``fme`` NaN, a missing ``fmc`` makes ``fmc`` and ``fme`` NaN). A ``dj`` is floored and clipped
        to the days of the year of ``wx_date`` when it is used; ``d0`` and ``fmc`` are not range-limited. The
        ``fme`` always follows the ``fmc`` that is used, so a given ``fmc`` also gives its ``fme`` at once (the
        C-6 crown rate of spread needs it even if ``calcFMC`` is skipped). In an array a negative cell (use -1) asks
        for that cell to be calculated by ``calcFMC``/``runFBP`` (``fmc`` and ``fme`` are NaN there until then); a
        negative scalar is the same as ``None``.

        :param name: 'd0', 'dj' or 'fmc'
        :param values: the explicit value, or None to return to the derived value
        :return: None
        """
        if name not in ('d0', 'dj', 'fmc'):
            raise ValueError("set_override name must be 'd0', 'dj' or 'fmc'")
        raw = coerce_override(name, values)
        if getattr(self, 'initialized', False):
            raw = inputs.fit_override_shape(name, raw, self.ref_array.shape if self.return_array else ())
        self._set_prepared_override(name, raw, self._fuel_masked(raw))

    def setParams(self, set_dict: dict) -> None:
        """
        Function to set FBP parameters to specific values.

        :param set_dict: Dictionary of FBP parameter names and the values to assign to the FBP class object
        :return: None
        """
        set_dict = inputs.normalize_gc_updates(set_dict)
        overrides = inputs.verify_parameter_updates(set_dict)
        if overrides and getattr(self, 'initialized', False):
            shape = self.ref_array.shape if self.return_array else ()
            overrides = {name: inputs.fit_override_shape(name, value, shape) for name, value in overrides.items()}
        input_updates = {name: value for name, value in set_dict.items()
                         if name in (*inputs.MODEL_INPUTS, *inputs.WHEAT_WEATHER, 'fuel_type')}
        prepared_values = {}
        for key, value in set_dict.items():
            if key in input_updates or not hasattr(self, key):
                continue
            if key in overrides or key in ('wx_date', 'percentile_growth'):
                prepared_values[key] = value
            elif isinstance(value, np.ndarray):
                prepared_values[key] = mask.array(value, mask=np.isnan(value))
            else:
                prepared_values[key] = mask.array([value], mask=np.isnan([value]))
        prepared_overrides = (self._update_inputs(input_updates, overrides, head_injection=prepared_values.get('hros'))
                              if input_updates or overrides else {})
        # An explicit fme goes last so it wins over the one derived from a supplied fmc in this call.
        for key, value in sorted(prepared_values.items(), key=lambda item: item[0] == 'fme'):
            if key in overrides:
                self._set_prepared_override(key, *prepared_overrides[key])
            else:
                setattr(self, key, value)
        return

    @property
    def wd(self):
        return self._wd_inv if self._wd_inv is not None else self._wd_in

    @wd.setter
    def wd(self, value):
        if getattr(self, 'initialized', False):
            self._update_inputs({'wd': value})
        else:
            self._raw['wd'] = value
            self._wd_in = self._fuel_masked(value)
            self._wd_inv = self._aspect_inv = None
