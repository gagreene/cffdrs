//! The CFFBPS scalar core: one cell in, all 54 outputs out.
//!
//! Mirrors `src/cffdrs/cffbps/` (the reference implementation) function by
//! function: `inputs._verify_inputs` normalization, then the facade's
//! `runFBP()` chain in the same order, with the same fuel-code conventions
//! (1..18 modeled, 19 non-fuel, 20 water) and the same NaN semantics (masked cells
//! surface as NaN).
//!
//! Every quantity in [`FbpResult`] is asserted against the shared golden
//! snapshot (`tests/cffbps/data/golden/wotton2009_scalar_snapshot.json`) —
//! the same file the Python suite validates against.

pub use super::foliar_moisture::is_valid_wx_date;

#[cfg(test)]
use super::stage::Stage;

#[cfg(test)]
use super::state::CellState;

/// Scalar inputs for one cell, matching `FBP.initialize` in the Python
/// package. NaN in any numeric field means a missing/masked value and
/// propagates to the dependent outputs.
///
/// Use [`FbpInputWithOptions`] for fuel-specific defaults or wheat weather.
#[derive(Debug, Clone, PartialEq)]
pub struct FbpInput {
    /// CFFBPS numeric fuel code (1..=18 and 30..=32 modeled; 19 non-fuel; 20 water).
    pub fuel_type: i32,
    /// Date as YYYYMMDD (drives day-of-year and foliar moisture).
    pub wx_date: i64,
    /// Latitude, decimal degrees (north positive); drives foliar moisture.
    pub lat: f64,
    /// Longitude, decimal degrees (west negative); only its magnitude is used.
    pub long: f64,
    /// Elevation above sea level, metres; drives foliar moisture.
    pub elevation: f64,
    /// Ground slope in percent.
    pub slope_pct: f64,
    /// Aspect (downhill direction), compass degrees.
    pub aspect_deg: f64,
    /// 10-m open wind speed, km/h.
    pub ws: f64,
    /// Wind direction, compass degrees.
    pub wd: f64,
    /// Fine Fuel Moisture Code (dimensionless, 0-101).
    pub ffmc: f64,
    /// Buildup Index (dimensionless, >= 0).
    pub bui: f64,
    /// Percent conifer (M-1/M-2).
    pub pc: f64,
    /// Percent dead fir (M-3/M-4).
    pub pdf: f64,
    /// Grass fuel load, kg/m^2 (O-1a/b).
    pub gfl: f64,
    /// Grass curing factor, percent (O-1a/b).
    #[deprecated(
        note = "Use gc()/set_gc() or FbpInputWithOptions::gc. gcf will be removed in the next release."
    )]
    pub gcf: f64,
    /// Percentile growth: a percentile (0-100) of the ROS distribution, not a
    /// percent change; 50 is the exact no-op. Values outside (0.001, 99.999)
    /// are capped; NaN propagates. See `percentile` for the model.
    pub percentile_growth: f64,
    /// Optional caller-supplied Julian date of minimum foliar moisture
    /// (`initialize(d0=...)`); derived from latitude/elevation when None.
    pub d0_override: Option<f64>,
    /// Optional caller-supplied Julian date (`initialize(dj=...)`); derived
    /// from `wx_date` when None.
    pub dj_override: Option<f64>,
    /// Optional caller-supplied foliar moisture content, % (`initialize(fmc=...)`);
    /// derived from the number of days from `d0` when None. It replaces only the
    /// derived fmc: latn/d0/dj/nd stay calculated, the fme follows the given fmc
    /// (so the C-6 crown ROS uses it), and the output fmc is the given value. NaN
    /// is a missing value.
    pub fmc_override: Option<f64>,
    /// Injected head ROS (`setParams({'hros': ...})` after calcROS): replaces
    /// hros before calcCSFI onward; bros and sros keep their computed values,
    /// so the C-6 blend (which reads sros) can overwrite the injected value.
    pub hros_override: Option<f64>,
}

impl FbpInput {
    /// Grass curing, in percent.
    #[must_use]
    #[allow(deprecated)]
    pub fn gc(&self) -> f64 {
        self.gcf
    }

    /// A cell with the Python package's `initialize` defaults: `pc` 50, `pdf` 35,
    /// `gfl` 0.35, grass curing 80, `percentile_growth` 50, no overrides. The environment
    /// inputs (`lat`, `long`, `elevation`, `slope_pct`, `aspect_deg`, `ws`, `wd`,
    /// `ffmc`, `bui`) start as NaN, i.e. missing, and must be set by the caller.
    ///
    /// Note that `PartialEq` follows `f64`: an input holding NaN is not equal to
    /// itself.
    ///
    /// ```
    /// use cffdrs_fire::fbp::{run, FbpInput};
    ///
    /// let mut input = FbpInput::new(2, 20230615);
    /// input.lat = 55.0;
    /// input.long = -115.0;
    /// input.elevation = 500.0;
    /// input.ws = 20.0;
    /// input.wd = 270.0;
    /// input.ffmc = 90.0;
    /// input.bui = 60.0;
    /// input.slope_pct = 0.0;
    /// input.aspect_deg = 0.0;
    /// assert!(run(&input).hros > 0.0);
    /// ```
    #[must_use]
    #[allow(deprecated)]
    pub fn new(fuel_type: i32, wx_date: i64) -> Self {
        Self {
            fuel_type,
            wx_date,
            lat: f64::NAN,
            long: f64::NAN,
            elevation: f64::NAN,
            slope_pct: f64::NAN,
            aspect_deg: f64::NAN,
            ws: f64::NAN,
            wd: f64::NAN,
            ffmc: f64::NAN,
            bui: f64::NAN,
            pc: 50.0,
            pdf: 35.0,
            gfl: 0.35,
            gcf: 80.0,
            percentile_growth: 50.0,
            d0_override: None,
            dj_override: None,
            fmc_override: None,
            hros_override: None,
        }
    }

    /// Set grass curing, in percent.
    #[allow(deprecated)]
    pub fn set_gc(&mut self, gc: f64) {
        self.gcf = gc;
    }
}

/// Scalar inputs with optional grass and wheat parameters.
///
/// Unlike the legacy scalar input, this type can defer grass fuel load and
/// curing to the defaults for the selected fuel.
#[derive(Debug, Clone, PartialEq)]
pub struct FbpInputWithOptions {
    /// CFFBPS numeric fuel code (1..=18 and 30..=32 modeled; 19 non-fuel; 20 water).
    pub fuel_type: i32,
    /// Date as YYYYMMDD (drives day-of-year and foliar moisture).
    pub wx_date: i64,
    /// Latitude, decimal degrees (north positive); drives foliar moisture.
    pub lat: f64,
    /// Longitude, decimal degrees (west negative); only its magnitude is used.
    pub long: f64,
    /// Elevation above sea level, metres; drives foliar moisture.
    pub elevation: f64,
    /// Ground slope in percent.
    pub slope_pct: f64,
    /// Aspect (downhill direction), compass degrees.
    pub aspect_deg: f64,
    /// 10-m open wind speed, km/h.
    pub ws: f64,
    /// Wind direction, compass degrees.
    pub wd: f64,
    /// Fine Fuel Moisture Code (dimensionless, 0-101).
    pub ffmc: f64,
    /// Buildup Index (dimensionless, >= 0).
    pub bui: f64,
    /// Percent conifer (M-1/M-2).
    pub pc: f64,
    /// Percent dead fir (M-3/M-4).
    pub pdf: f64,
    /// Grass fuel load, kg/m^2. None selects the fuel's default.
    pub gfl: Option<f64>,
    /// Grass curing factor, percent. None selects the fuel's default.
    pub gc: Option<f64>,
    /// Air temperature (°C) for wheat's AM60 moisture estimate.
    pub temp: Option<f64>,
    /// Relative humidity (%) for wheat's AM60 moisture estimate.
    pub rh: Option<f64>,
    /// Measured standing dead-fuel moisture (%) for wheat, preferred over AM60.
    pub cheney_mf_override: Option<f64>,
    /// Percentile growth: a percentile (0-100) of the ROS distribution, not a
    /// percent change; 50 is the exact no-op. Values outside (0.001, 99.999)
    /// are capped; NaN propagates. See `percentile` for the model.
    pub percentile_growth: f64,
    /// Optional caller-supplied Julian date of minimum foliar moisture
    /// (`initialize(d0=...)`); derived from latitude/elevation when None.
    pub d0_override: Option<f64>,
    /// Optional caller-supplied Julian date (`initialize(dj=...)`); derived
    /// from `wx_date` when None.
    pub dj_override: Option<f64>,
    /// Optional caller-supplied foliar moisture content, % (`initialize(fmc=...)`);
    /// derived from the number of days from `d0` when None. It replaces only the
    /// derived fmc: latn/d0/dj/nd stay calculated, the fme follows the given fmc
    /// (so the C-6 crown ROS uses it), and the output fmc is the given value. NaN
    /// is a missing value.
    pub fmc_override: Option<f64>,
    /// Injected head ROS (`setParams({'hros': ...})` after calcROS): replaces
    /// hros before calcCSFI onward; bros and sros keep their computed values,
    /// so the C-6 blend (which reads sros) can overwrite the injected value.
    pub hros_override: Option<f64>,
}

impl FbpInputWithOptions {
    /// Create a cell with fuel-specific fuel load and curing defaults.
    /// Weather and terrain inputs start missing.
    #[must_use]
    pub fn new(fuel_type: i32, wx_date: i64) -> Self {
        Self {
            gfl: None,
            gc: None,
            ..Self::from(&FbpInput::new(fuel_type, wx_date))
        }
    }
}

impl From<&FbpInput> for FbpInputWithOptions {
    fn from(input: &FbpInput) -> Self {
        Self {
            fuel_type: input.fuel_type,
            wx_date: input.wx_date,
            lat: input.lat,
            long: input.long,
            elevation: input.elevation,
            slope_pct: input.slope_pct,
            aspect_deg: input.aspect_deg,
            ws: input.ws,
            wd: input.wd,
            ffmc: input.ffmc,
            bui: input.bui,
            pc: input.pc,
            pdf: input.pdf,
            gfl: Some(input.gfl),
            gc: Some(input.gc()),
            temp: None,
            rh: None,
            cheney_mf_override: None,
            percentile_growth: input.percentile_growth,
            d0_override: input.d0_override,
            dj_override: input.dj_override,
            fmc_override: input.fmc_override,
            hros_override: input.hros_override,
        }
    }
}

/// Everything the scalar pass computes: the snapshot's 54 quantities.
/// All f64, including code-like values (`fire_type`, `fi_class`), so golden
/// comparison is uniform; consumers cast as needed.
///
/// Field names follow the Python package's `FBP.getParams` names, except that
/// `fF` and `fW` are spelled `f_f` and `f_w` (see [`FbpResult::named_values`]
/// for the exact name table). A NaN field means the quantity is missing or
/// masked for that cell (for example a non-fuel cell, or a NaN input that
/// propagated); it is not an error.
///
/// The struct is `#[non_exhaustive]`: read its fields, or start from
/// `FbpResult::default()`, rather than building or destructuring it
/// exhaustively.
///
/// Note that `PartialEq` follows `f64`: a result holding NaN is not equal to
/// itself.
#[derive(Debug, Clone, Default, PartialEq)]
#[non_exhaustive]
pub struct FbpResult {
    // wind/slope vectoring
    /// Observed wind speed as used by the chain (after input normalisation), km/h.
    pub ws: f64,
    /// Wind direction as used by the slope/wind step: the supplied direction inverted by 180 degrees, compass degrees.
    pub wd: f64,
    /// Slope-equivalent wind speed (the wind speed whose effect equals the slope effect), km/h.
    pub wse: f64,
    /// Original slope-equivalent wind speed, used where WSE1 <= 40, km/h.
    pub wse1: f64,
    /// Revised slope-equivalent wind speed, used where WSE1 > 40, km/h.
    pub wse2: f64,
    /// Net vectorized wind speed in the x (east) direction, km/h.
    pub wsx: f64,
    /// Net vectorized wind speed in the y (north) direction, km/h.
    pub wsy: f64,
    /// Net vectorized (wind plus slope) wind speed, km/h.
    pub wsv: f64,
    /// Net spread direction (rate-of-spread azimuth), compass degrees.
    pub raz: f64,
    // moisture / ISI chain
    /// Fine fuel moisture content, percent.
    pub m: f64,
    /// Fine fuel moisture function `fF` (key `"fF"`).
    pub f_f: f64,
    /// Wind function `fW` (key `"fW"`).
    pub f_w: f64,
    /// Fine Fuel Moisture Code as used.
    pub ffmc: f64,
    /// Final ISI, accounting for wind and slope.
    pub isi: f64,
    /// Buildup Index as used.
    pub bui: f64,
    // fuel-type ROS parameterization
    /// Surface ROS parameter `a`.
    pub a: f64,
    /// Surface ROS parameter `b`.
    pub b: f64,
    /// Surface ROS parameter `c`.
    pub c: f64,
    /// Proportion of maximum rate of spread at BUI equal to 50 (`q`).
    pub q: f64,
    /// Average BUI for the fuel type, `BUI0`.
    pub bui0: f64,
    /// Buildup effect on spread rate.
    pub be: f64,
    /// Maximum buildup effect, `BE_max`.
    pub be_max: f64,
    // slope-adjusted spread chain
    /// Slope factor.
    pub sf: f64,
    /// Surface ROS at zero wind on flat ground, m/min.
    pub rsz: f64,
    /// Surface ROS with the slope effect at zero wind, m/min.
    pub rsf: f64,
    /// ISI with the slope effect at zero wind.
    pub isf: f64,
    /// Initial spread rate without buildup effect, m/min.
    pub rsi: f64,
    // foliar moisture
    /// Normalised latitude used for the foliar moisture date calculation.
    pub latn: f64,
    /// Julian date of the fire (day of year).
    pub dj: f64,
    /// Julian date of minimum foliar moisture content.
    pub d0: f64,
    /// Days from the date of minimum foliar moisture.
    pub nd: f64,
    /// Foliar moisture content, percent.
    pub fmc: f64,
    /// Foliar moisture effect (crown ROS term).
    pub fme: f64,
    // consumption
    /// Forest-floor fuel consumption, kg/m^2.
    pub ffc: f64,
    /// Woody fuel consumption, kg/m^2.
    pub wfc: f64,
    /// Surface fuel consumption, kg/m^2.
    pub sfc: f64,
    /// Crown fuel load, kg/m^2.
    pub cfl: f64,
    /// Crown fuel consumption, kg/m^2.
    pub cfc: f64,
    /// Total fuel consumption, kg/m^2.
    pub tfc: f64,
    /// Crown base height, m.
    pub cbh: f64,
    // crowning
    /// Critical surface fire intensity, kW/m.
    pub csfi: f64,
    /// Critical surface ROS for crowning, m/min.
    pub rso: f64,
    /// Crown fraction burned (0-1).
    pub cfb: f64,
    /// Fire type code as a float: 1 surface, 2 intermittent crown, 3 active crown, 0 non-fuel or masked.
    pub fire_type: f64,
    // spread rates
    /// Head fire rate of spread, m/min.
    pub hros: f64,
    /// Surface head fire rate of spread, m/min.
    pub sros: f64,
    /// Active crown fire rate of spread, m/min.
    pub cros: f64,
    /// Backing fire wind function.
    pub bfw: f64,
    /// Backing fire ISI.
    pub bisi: f64,
    /// Backing fire rate of spread, m/min.
    pub bros: f64,
    // intensity / class / growth
    /// Head fire intensity, kW/m.
    pub hfi: f64,
    /// Fire intensity class, 1-6 by HFI thresholds; -99 when HFI <= 0 or masked.
    pub fi_class: f64,
    /// Acceleration parameter for fire growth.
    pub accel: f64,
    /// Fuel type code, as a float.
    pub fuel_type: f64,
}

impl FbpResult {
    /// Value by its Python-package output name (see
    /// [`FbpResult::named_values`]); `None` for an unknown name.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<f64> {
        self.named_values()
            .into_iter()
            .find(|(n, _)| *n == name)
            .map(|(_, v)| v)
    }

    /// Every output paired with its Python-package name (the names
    /// `FBP.getParams` accepts, e.g. `hros`, `fF`, `fire_type`), in a fixed
    /// order. This table is the single place the names are defined.
    #[must_use]
    pub fn named_values(&self) -> [(&'static str, f64); 54] {
        [
            ("ws", self.ws),
            ("wd", self.wd),
            ("wse", self.wse),
            ("wse1", self.wse1),
            ("wse2", self.wse2),
            ("wsx", self.wsx),
            ("wsy", self.wsy),
            ("wsv", self.wsv),
            ("raz", self.raz),
            ("m", self.m),
            ("fF", self.f_f),
            ("fW", self.f_w),
            ("ffmc", self.ffmc),
            ("isi", self.isi),
            ("bui", self.bui),
            ("a", self.a),
            ("b", self.b),
            ("c", self.c),
            ("q", self.q),
            ("bui0", self.bui0),
            ("be", self.be),
            ("be_max", self.be_max),
            ("sf", self.sf),
            ("rsz", self.rsz),
            ("rsf", self.rsf),
            ("isf", self.isf),
            ("rsi", self.rsi),
            ("latn", self.latn),
            ("dj", self.dj),
            ("d0", self.d0),
            ("nd", self.nd),
            ("fmc", self.fmc),
            ("fme", self.fme),
            ("ffc", self.ffc),
            ("wfc", self.wfc),
            ("sfc", self.sfc),
            ("cfl", self.cfl),
            ("cfc", self.cfc),
            ("tfc", self.tfc),
            ("cbh", self.cbh),
            ("csfi", self.csfi),
            ("rso", self.rso),
            ("cfb", self.cfb),
            ("fire_type", self.fire_type),
            ("hros", self.hros),
            ("sros", self.sros),
            ("cros", self.cros),
            ("bfw", self.bfw),
            ("bisi", self.bisi),
            ("bros", self.bros),
            ("hfi", self.hfi),
            ("fi_class", self.fi_class),
            ("accel", self.accel),
            ("fuel_type", self.fuel_type),
        ]
    }
}

// ---------------------------------------------------------------------------
// the scalar chain — facade.runFBP order

/// Run the scalar FBP chain for one cell. Mirror of the Python package's
/// `FBP.initialize(...)` + `runFBP()` for a single-point input.
///
/// A NaN input is a missing/masked cell and propagates to the outputs that
/// depend on it. Fuel codes outside 1..=18 (19 non-fuel, 20 water, unknown) are
/// not an error, and `run` does not force them to NaN: it applies the table
/// fallbacks. For such a code (checked for 0, 19, 20 and 99) `sfc`, `rso`,
/// `tfc` and `hfi` are NaN, while `hros`, `bros` and `cfb` are 0, `fi_class` is
/// -99 and `fmc` is finite; `fire_type` is 0 (1 for code 0), not NaN. Only
/// the grid pass replaces these: [`grid::run_grid`](crate::cffbps::grid::run_grid)
/// forces every output to NaN for a non-modeled cell, and
/// [`grid::NonModeled::PythonCompat`](crate::cffbps::grid::NonModeled::PythonCompat)
/// gives the Python package's values. An invalid `wx_date` is treated as missing (NaN foliar
/// moisture, so NaN `rso` for codes 1..=13 and, for crowning fuels at any
/// percentile other than 50, NaN percentile-adjusted `hros`/`bros`); use
/// [`is_valid_wx_date`] to check it first.
///
/// # Panics
///
/// Never panics, for any input including NaN, infinities and out-of-range
/// values. Use [`try_run`] to reject out-of-range weather, terrain and fuel inputs.
///
/// # Examples
///
/// ```
/// use cffdrs_fire::fbp::{run, FbpInput};
///
/// # #[allow(deprecated)]
/// let input = FbpInput {
///     fuel_type: 2, // C-2 boreal spruce
///     wx_date: 20_230_615,
///     lat: 52.0,
///     long: -115.0,
///     elevation: 800.0,
///     slope_pct: 10.0,
///     aspect_deg: 180.0,
///     ws: 20.0,
///     wd: 270.0,
///     ffmc: 90.0,
///     bui: 80.0,
///     pc: 0.0,
///     pdf: 0.0,
///     gfl: 0.0,
///     gcf: 0.0,
///     percentile_growth: 50.0,
///     d0_override: None,
///     dj_override: None,
///     fmc_override: None,
///     hros_override: None,
/// };
/// let result = run(&input);
/// assert!(result.hros > 0.0);
/// assert!([1.0, 2.0, 3.0].contains(&result.fire_type));
/// assert_eq!(result.get("hros"), Some(result.hros));
/// ```
///
/// `run` is the fused straight-line pass; it gives bit-for-bit the same result
/// as applying every [`crate::cffbps::stage::Stage`] in [`crate::cffbps::stage::Stage::ALL`] order to a
/// [`crate::cffbps::state::CellState::from_input`] (a test pins this). See [`crate::cffbps::state`] to run
/// the stages one at a time.
#[must_use]
pub fn run(input: &FbpInput) -> FbpResult {
    run_fused(&input.into())
}

/// The scalar pass as one straight-line body. The stage composition was measured
/// 16-29% slower per cell than this body (release, Task 7), so `run` keeps the
/// fused form; `fused_run_equals_stage_composition` keeps the two identical.
// One straight-line pass that mirrors the Python `FBP` pipeline stage by stage.
#[allow(clippy::too_many_lines)]
pub(crate) fn run_fused(input: &FbpInputWithOptions) -> FbpResult {
    use super::behavior::{calc_fire_intensity_class, calc_fire_type, calc_hfi};
    use super::consumption::{calc_cfc, calc_sfc, calc_tfc, without_spread, SurfaceFuel};
    use super::crown::{calc_csfi, calc_rso, cfb_from_ros, directional_cfb, final_cfb};
    use super::foliar_moisture::calc_foliar_moisture;
    use super::fuel::{CrownFuel, FuelType, RosParams};
    use super::growth::calc_accel_param;
    use super::normalize::{invert_wind_aspect, normalize, Normalized};
    use super::percentile::{percentile_ros, percentile_tinv, wind_decay};
    use super::ros::{c6_cros, c6_hros, calc_ros, Ros};
    use super::slope_wind::{calc_isi_rsi_be, calc_isz, calc_sf, Isz, SpreadIndices};

    let ft = FuelType::from_code(input.fuel_type);
    if ft.is_wheat() {
        return super::wheat::run(input);
    }

    // --- inputs._verify_inputs normalization
    let lat = input.lat;
    let abs_long = input.long.abs();
    let elevation = input.elevation;
    let n = normalize(input);

    // --- invert_wind_aspect
    let (wd, aspect) = invert_wind_aspect(n.wd, n.aspect);
    let slope = super::normalize::effective_slope(n.slope, n.aspect);
    let n = Normalized {
        slope,
        aspect,
        wd,
        ..n
    };
    let (ws, ffmc, bui, pc, pdf) = (n.ws, n.ffmc, n.bui, n.pc, n.pdf);

    // --- calc_sf
    let sf = calc_sf(n.slope);

    // --- calc_isz
    let Isz { m, f_f, isz } = calc_isz(n.ffmc);

    // --- calc_foliar_moisture
    let fmc = calc_foliar_moisture(
        lat,
        abs_long,
        elevation,
        input.wx_date,
        input.d0_override,
        input.dj_override,
        input.fmc_override,
    );

    // --- calc_isi_rsi_be
    let params = ft.ros_params();
    let RosParams {
        a,
        b,
        c,
        q,
        bui0,
        be_max,
    } = params;
    let SpreadIndices {
        rsz,
        rsf,
        isf,
        sw,
        rsi,
        brsi,
        be,
    } = calc_isi_rsi_be(ft, &params, &n, f_f, isz, sf);
    let isi = sw.isi;
    let bisi = sw.bisi;

    // --- calc_ros
    let Ros {
        mut hros,
        mut bros,
        sros,
    } = calc_ros(ft, rsi, brsi, be, bui, input.hros_override);

    // --- calc_sfc
    let SurfaceFuel { sfc, ffc, wfc } = calc_sfc(ft, &n);

    // --- getCBH_CFL
    let CrownFuel { cbh, cfl } = ft.crown_fuel();

    // --- calc_csfi / calc_rso
    let csfi = calc_csfi(ft, cbh, fmc.fmc);
    let rso = calc_rso(sfc, csfi);

    // --- deterministic C-6 blend: SROS-derived CFB -> CFC -> CROS -> blended
    // HROS. This CFB is temporary; it is not the CFB used downstream.
    let mut cros = 0.0;
    if ft == FuelType::C6 {
        let blend_cfb = cfb_from_ros(sros, rso);
        let blend_cfc = calc_cfc(ft, blend_cfb, cfl, pc, pdf);
        cros = c6_cros(blend_cfc, isi, fmc.fme);
        hros = c6_hros(sros, blend_cfb, cros);
    }

    // --- directional CFB used only to pick the percentile-growth regime
    let percentile_cfb = directional_cfb(ft, hros, rso);
    let percentile_bros_cfb = directional_cfb(ft, bros, rso);

    // --- calc_ros_percentile_growth: 50 is an exact no-op; NaN propagates
    let hros_before_percentile = hros;
    if input.percentile_growth != 50.0 {
        let tinv = percentile_tinv(input.percentile_growth);
        hros = percentile_ros(ft, hros, percentile_cfb, tinv, 1.0);
        bros = percentile_ros(ft, bros, percentile_bros_cfb, tinv, wind_decay(sw.wsv));
    }
    let growth_made_nan = hros.is_nan() && !hros_before_percentile.is_nan();

    // --- final CFB from the percentile-adjusted head ROS (NaN rule in final_cfb)
    let cfb = final_cfb(ft, hros, growth_made_nan, rso);

    // --- calc_accel_param
    let accel = calc_accel_param(ft, cfb);

    // --- calc_fire_type
    let fire_type = calc_fire_type(ft, cfb);

    // --- calc_cfc
    let cfc = calc_cfc(ft, cfb, cfl, pc, pdf);

    // ffc/wfc stay NaN where the Python package masks them (fuels without
    // a fine/woody split): the GRID path surfaces masked cells as NaN.
    // The scalar getParams export maps masked -> 0.0 via `.item()`; that
    // convention belongs to the export layer and is applied by the Wotton
    // golden harness, not here.

    // --- no fuel is consumed without spread (after the crown calculations used sfc)
    let ffc = without_spread(hros, ffc);
    let wfc = without_spread(hros, wfc);
    let sfc = without_spread(hros, sfc);
    let cfc = without_spread(hros, cfc);

    // --- calc_tfc / calc_hfi
    let tfc = calc_tfc(sfc, cfc);
    let hfi = calc_hfi(hros, tfc);

    // --- calc_fire_intensity_class
    let fi_class = calc_fire_intensity_class(hfi);

    FbpResult {
        ws,
        wd,
        wse: sw.wse,
        wse1: sw.wse1,
        wse2: sw.wse2,
        wsx: sw.wsx,
        wsy: sw.wsy,
        wsv: sw.wsv,
        raz: sw.raz,
        m,
        f_f,
        f_w: sw.f_w,
        ffmc,
        isi,
        bui,
        a,
        b,
        c,
        q,
        bui0,
        be,
        be_max,
        sf,
        rsz,
        rsf,
        isf,
        rsi,
        latn: fmc.latn,
        dj: fmc.dj,
        d0: fmc.d0,
        nd: fmc.nd,
        fmc: fmc.fmc,
        fme: fmc.fme,
        ffc,
        wfc,
        sfc,
        cfl,
        cfc,
        tfc,
        cbh,
        csfi,
        rso,
        cfb,
        fire_type,
        hros,
        sros,
        cros,
        bfw: sw.bfw,
        bisi,
        bros,
        hfi,
        fi_class,
        accel,
        fuel_type: f64::from(ft.code()),
    }
}

/// Every [`Stage`] in [`Stage::ALL`] order applied to [`CellState::from_input`].
/// The stage-by-stage form of [`run`]; the tests keep the two bit-identical.
#[cfg(test)]
pub(crate) fn run_stages(input: &FbpInput) -> FbpResult {
    let mut s = CellState::from_input(input);
    for stage in Stage::ALL {
        s.apply(stage);
    }
    s.into_result()
}

// The bit-level oracle's input generator (it names the crate `cffdrs_fire`,
// which `lib.rs` aliases for tests). Declared here, not inside `mod tests`, so
// the path does not climb out of a directory that does not exist (Linux).
#[cfg(test)]
#[path = "../../tests/common/cases.rs"]
mod cases;

/// Run the scalar solver with optional wheat weather, fuel load and curing.
#[must_use]
pub fn run_with_options(input: &FbpInputWithOptions) -> FbpResult {
    run_fused(input)
}

/// Run the scalar solver after checking caller-supplied FBP ranges.
///
/// # Errors
///
/// Returns the first field with invalid values in an eligible cell.
pub fn try_run(input: &FbpInput) -> Result<FbpResult, super::input_range::InputRangeError> {
    try_run_with_options(&input.into())
        .map_err(|error| error.with_curing_name(super::field::Field::Gc.name()))
}

/// Check input ranges and run the scalar solver with optional wheat inputs.
///
/// # Errors
///
/// Returns the first field with invalid values in an eligible cell.
pub fn try_run_with_options(
    input: &FbpInputWithOptions,
) -> Result<FbpResult, super::input_range::InputRangeError> {
    use super::{field::Field, grid::PerCell, input_range::check};
    let mut input = input.clone();
    for (field, value) in [
        (Field::Lat, &mut input.lat),
        (Field::Long, &mut input.long),
        (Field::Slope, &mut input.slope_pct),
        (Field::AspectIn, &mut input.aspect_deg),
        (Field::Ws, &mut input.ws),
        (Field::WdIn, &mut input.wd),
        (Field::Ffmc, &mut input.ffmc),
        (Field::Bui, &mut input.bui),
        (Field::Pc, &mut input.pc),
        (Field::Pdf, &mut input.pdf),
    ] {
        if let Some(adjusted) = check(field, PerCell::Const(*value), &[input.fuel_type])? {
            *value = adjusted.at(0);
        }
    }
    for (field, value) in [(Field::Gfl, &mut input.gfl), (Field::Gc, &mut input.gc)] {
        if let Some(cell) = value {
            if let Some(adjusted) = check(field, PerCell::Const(*cell), &[input.fuel_type])? {
                *cell = adjusted.at(0);
            }
        }
    }
    Ok(run_with_options(&input))
}

#[cfg(test)]
mod tests {
    use super::cases;
    use super::*;
    use std::collections::HashSet;

    /// Python `getParams` names, each with the value of the field it must read
    /// in `named_values_pair_each_name_with_its_own_field`.
    const EXPECTED_NAMED_VALUES: [(&str, f64); 54] = [
        ("ws", 1.0),
        ("wd", 2.0),
        ("wse", 3.0),
        ("wse1", 4.0),
        ("wse2", 5.0),
        ("wsx", 6.0),
        ("wsy", 7.0),
        ("wsv", 8.0),
        ("raz", 9.0),
        ("m", 10.0),
        ("fF", 11.0),
        ("fW", 12.0),
        ("ffmc", 13.0),
        ("isi", 14.0),
        ("bui", 15.0),
        ("a", 16.0),
        ("b", 17.0),
        ("c", 18.0),
        ("q", 19.0),
        ("bui0", 20.0),
        ("be", 21.0),
        ("be_max", 22.0),
        ("sf", 23.0),
        ("rsz", 24.0),
        ("rsf", 25.0),
        ("isf", 26.0),
        ("rsi", 27.0),
        ("latn", 28.0),
        ("dj", 29.0),
        ("d0", 30.0),
        ("nd", 31.0),
        ("fmc", 32.0),
        ("fme", 33.0),
        ("ffc", 34.0),
        ("wfc", 35.0),
        ("sfc", 36.0),
        ("cfl", 37.0),
        ("cfc", 38.0),
        ("tfc", 39.0),
        ("cbh", 40.0),
        ("csfi", 41.0),
        ("rso", 42.0),
        ("cfb", 43.0),
        ("fire_type", 44.0),
        ("hros", 45.0),
        ("sros", 46.0),
        ("cros", 47.0),
        ("bfw", 48.0),
        ("bisi", 49.0),
        ("bros", 50.0),
        ("hfi", 51.0),
        ("fi_class", 52.0),
        ("accel", 53.0),
        ("fuel_type", 54.0),
    ];

    // ---- other tests ----
    #[test]
    fn fused_run_equals_stage_composition() {
        for (n, (fuel, percentile, input)) in cases::cases().iter().enumerate() {
            let fused = run(input).named_values();
            let staged = run_stages(input).named_values();
            for ((name, a), (_, b)) in fused.iter().zip(staged.iter()) {
                assert!(
                    cases::same_bits(*a, *b),
                    "case {n} (fuel {fuel}, percentile {percentile}) {name}: fused {a} staged {b}"
                );
            }
        }
    }

    #[test]
    fn field_name_table_is_complete_and_unique() {
        let names: Vec<&str> = FbpResult::default()
            .named_values()
            .iter()
            .map(|(n, _)| *n)
            .collect();
        assert_eq!(names.len(), 54);
        let unique: HashSet<&str> = names.iter().copied().collect();
        assert_eq!(unique.len(), 54, "duplicate output names");
    }

    /// Every field holds a distinct value (1.0..=54.0 in declaration order), so
    /// a name wired to the wrong field in `named_values` no longer matches
    /// `EXPECTED_NAMED_VALUES`.
    #[test]
    fn named_values_pair_each_name_with_its_own_field() {
        let r = FbpResult {
            ws: 1.0,
            wd: 2.0,
            wse: 3.0,
            wse1: 4.0,
            wse2: 5.0,
            wsx: 6.0,
            wsy: 7.0,
            wsv: 8.0,
            raz: 9.0,
            m: 10.0,
            f_f: 11.0,
            f_w: 12.0,
            ffmc: 13.0,
            isi: 14.0,
            bui: 15.0,
            a: 16.0,
            b: 17.0,
            c: 18.0,
            q: 19.0,
            bui0: 20.0,
            be: 21.0,
            be_max: 22.0,
            sf: 23.0,
            rsz: 24.0,
            rsf: 25.0,
            isf: 26.0,
            rsi: 27.0,
            latn: 28.0,
            dj: 29.0,
            d0: 30.0,
            nd: 31.0,
            fmc: 32.0,
            fme: 33.0,
            ffc: 34.0,
            wfc: 35.0,
            sfc: 36.0,
            cfl: 37.0,
            cfc: 38.0,
            tfc: 39.0,
            cbh: 40.0,
            csfi: 41.0,
            rso: 42.0,
            cfb: 43.0,
            fire_type: 44.0,
            hros: 45.0,
            sros: 46.0,
            cros: 47.0,
            bfw: 48.0,
            bisi: 49.0,
            bros: 50.0,
            hfi: 51.0,
            fi_class: 52.0,
            accel: 53.0,
            fuel_type: 54.0,
        };
        assert_eq!(r.named_values(), EXPECTED_NAMED_VALUES);
    }

    #[test]
    fn get_resolves_names_to_fields() {
        let r = FbpResult {
            f_f: 1.5,
            f_w: 2.5,
            be_max: 3.5,
            fuel_type: 7.0,
            ..FbpResult::default()
        };
        assert_eq!(r.get("fF"), Some(r.f_f));
        assert_eq!(r.get("fW"), Some(r.f_w));
        assert_eq!(r.get("be_max"), Some(r.be_max));
        assert_eq!(r.get("fuel_type"), Some(r.fuel_type));
        assert_eq!(r.get("nope"), None);
    }
}
