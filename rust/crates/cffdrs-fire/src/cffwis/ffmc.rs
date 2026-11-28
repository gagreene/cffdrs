use super::{masked_divide, masked_power};

/// FFMC terms evaluated at the precision of the input arrays.
#[doc(hidden)]
#[derive(Clone, Copy, Debug)]
pub struct FfmcTerms {
    /// Moisture content after applying rainfall for this update.
    pub rain_adjusted_moisture: f64,
    /// Equilibrium moisture content for drying.
    pub drying_equilibrium: f64,
    /// Equilibrium moisture content for wetting.
    pub wetting_equilibrium: f64,
    /// Drying rate for the selected update interval.
    pub drying_rate: f64,
    /// Wetting rate for the selected update interval.
    pub wetting_rate: f64,
}

/// Observed weather for a Fine Fuel Moisture Code update.
#[derive(Clone, Copy, Debug)]
pub struct FfmcWeather {
    /// Air temperature in degrees Celsius.
    pub temperature_c: f64,
    /// Relative humidity in percent.
    pub relative_humidity_pct: f64,
    /// Wind speed in kilometres per hour.
    pub wind_kmh: f64,
    /// Precipitation during this step in millimetres.
    pub precipitation_mm: f64,
}

/// Coefficient and rate convention for recursive hourly FFMC.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HourlyFfmcMode {
    /// Original hourly coefficient and exponential rate.
    Original,
    /// Precise daily coefficient and base-10 rate.
    Precise,
}

/// Duration and model choice for a recursive FFMC step.
#[derive(Clone, Copy, Debug)]
pub struct HourlyFfmcOptions {
    /// Duration of this update in hours.
    pub time_step_hours: f64,
    /// Moisture conversion and drying convention.
    pub mode: HourlyFfmcMode,
}

impl Default for HourlyFfmcOptions {
    fn default() -> Self {
        Self {
            time_step_hours: 1.,
            mode: HourlyFfmcMode::Original,
        }
    }
}

const PRECISE_COEFFICIENT: f64 = 250. * 59.5 / 101.;

fn code(moisture: f64, coefficient: f64) -> f64 {
    let m = moisture.clamp(0., 250.);
    (59.5 * (250. - m) / (coefficient + m)).clamp(0., 101.)
}

fn equilibrium(weather: FfmcWeather, humidity_factor: f64) -> (f64, f64) {
    let rh = weather.relative_humidity_pct;
    let exp = ((rh - 100.) / 10.).exp();
    let temperature_effect = 0.18 * (21.1 - weather.temperature_c) * humidity_factor;
    (
        0.942 * rh.powf(0.679) + 11. * exp + temperature_effect,
        0.618 * rh.powf(0.753) + 10. * exp + temperature_effect,
    )
}

fn missing(previous: f64, w: FfmcWeather) -> bool {
    [
        previous,
        w.temperature_c,
        w.relative_humidity_pct,
        w.wind_kmh,
        w.precipitation_mm,
    ]
    .iter()
    .any(|x| x.is_nan())
}

fn rain_moisture(m: f64, rain: f64) -> f64 {
    if !m.is_finite() {
        return f64::NAN;
    }
    if rain <= 0. {
        return m;
    }
    let mut wet = m + 42.5
        * rain
        * masked_divide(-100., 251. - m).exp()
        * (1. - masked_divide(-6.93, rain).exp());
    if m > 150. {
        wet += 0.0015 * (m - 150.) * (m - 150.) * rain.sqrt();
    }
    wet.clamp(0., 250.)
}

fn rate(rh_fraction: f64, weather: FfmcWeather, wind_root: f64, coefficient: f64) -> f64 {
    if !weather.wind_kmh.is_finite() {
        return f64::NAN;
    }
    (0.424 * (1. - rh_fraction.powf(1.7)) + 0.0694 * wind_root * (1. - rh_fraction.powi(8)))
        * coefficient
        * (0.0365 * weather.temperature_c).exp()
}

fn terms(
    previous: f64,
    weather: FfmcWeather,
    wind_root: f64,
    coefficient: f64,
    rate_scale: f64,
    humidity_factor: f64,
    rain: f64,
) -> FfmcTerms {
    let rh = weather.relative_humidity_pct;
    let (drying_equilibrium, wetting_equilibrium) = equilibrium(weather, humidity_factor);
    FfmcTerms {
        rain_adjusted_moisture: rain_moisture(
            masked_divide(coefficient * (101. - previous), 59.5 + previous),
            rain,
        ),
        drying_equilibrium,
        wetting_equilibrium,
        drying_rate: rate(rh / 100., weather, wind_root, rate_scale),
        wetting_rate: rate((100. - rh) / 100., weather, wind_root, rate_scale),
    }
}

/// Standard daily FFMC from noon weather, representing moisture at 16:00 LST.
#[must_use]
pub fn daily_ffmc(previous_ffmc: f64, weather: FfmcWeather) -> f64 {
    daily_ffmc_with_wind_root(previous_ffmc, weather, weather.wind_kmh.sqrt())
}

/// Complete the daily update from dtype-aware moisture, equilibrium and rate inputs.
#[doc(hidden)]
#[must_use]
pub fn daily_ffmc_with_terms(previous_ffmc: f64, weather: FfmcWeather, terms: FfmcTerms) -> f64 {
    if missing(previous_ffmc, weather)
        || !weather.relative_humidity_pct.is_finite()
        || weather.relative_humidity_pct < 0.
    {
        return f64::NAN;
    }
    let m = terms.rain_adjusted_moisture;
    let (ed, ew) = (terms.drying_equilibrium, terms.wetting_equilibrium);
    let moisture = if m < ed && m < ew {
        ew - masked_divide(ew - m, masked_power(10., terms.wetting_rate))
    } else if m > ed {
        ed + masked_divide(m - ed, masked_power(10., terms.drying_rate))
    } else {
        m
    };
    code(moisture, PRECISE_COEFFICIENT)
}

/// Daily FFMC with the square root evaluated at the input wind grid's precision.
#[doc(hidden)]
#[must_use]
pub fn daily_ffmc_with_wind_root(previous_ffmc: f64, weather: FfmcWeather, wind_root: f64) -> f64 {
    let rh = weather.relative_humidity_pct;
    let rain = weather.precipitation_mm;
    let inputs = terms(
        previous_ffmc,
        weather,
        wind_root,
        PRECISE_COEFFICIENT,
        0.581,
        1. - 1. / (rh * 0.115).exp(),
        if rain > 0.5 { rain - 0.5 } else { rain },
    );
    daily_ffmc_with_terms(previous_ffmc, weather, inputs)
}

/// Update hourly FFMC using the previous step's code.
#[must_use]
pub fn hourly_ffmc(previous_ffmc: f64, weather: FfmcWeather, options: HourlyFfmcOptions) -> f64 {
    let coefficient = match options.mode {
        HourlyFfmcMode::Original => 147.2,
        HourlyFfmcMode::Precise => PRECISE_COEFFICIENT,
    };
    let inputs = terms(
        previous_ffmc,
        weather,
        weather.wind_kmh.sqrt(),
        coefficient,
        0.0579,
        1. - (-weather.relative_humidity_pct * 0.115).exp(),
        weather.precipitation_mm,
    );
    hourly_ffmc_with_terms(previous_ffmc, weather, options, inputs)
}

/// Complete the hourly update from dtype-aware moisture, equilibrium and rate inputs.
#[doc(hidden)]
#[must_use]
pub fn hourly_ffmc_with_terms(
    previous_ffmc: f64,
    weather: FfmcWeather,
    options: HourlyFfmcOptions,
    terms: FfmcTerms,
) -> f64 {
    if missing(previous_ffmc, weather)
        || !weather.relative_humidity_pct.is_finite()
        || weather.relative_humidity_pct < 0.
    {
        return f64::NAN;
    }
    let coefficient = match options.mode {
        HourlyFfmcMode::Original => 147.2,
        HourlyFfmcMode::Precise => PRECISE_COEFFICIENT,
    };
    let m = terms.rain_adjusted_moisture;
    let (ed, ew) = (terms.drying_equilibrium, terms.wetting_equilibrium);
    if ed >= m && m >= ew {
        return code(m, coefficient);
    }
    let (target, k) = if m > ed {
        (ed, terms.drying_rate)
    } else {
        (ew, terms.wetting_rate)
    };
    let decay = match options.mode {
        HourlyFfmcMode::Original => (-2.303 * k * options.time_step_hours).exp(),
        HourlyFfmcMode::Precise => masked_power(10., -k * options.time_step_hours),
    };
    code(target + (m - target) * decay, coefficient)
}
