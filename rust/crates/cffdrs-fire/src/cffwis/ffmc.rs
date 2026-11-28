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

fn rain_moisture(previous: f64, coefficient: f64, rain: f64) -> f64 {
    let m = coefficient * (101. - previous) / (59.5 + previous);
    if !m.is_finite() {
        return f64::NAN;
    }
    if rain <= 0. {
        return m;
    }
    let mut wet = m + 42.5 * rain * (-100. / (251. - m)).exp() * (1. - (-6.93 / rain).exp());
    if m > 150. {
        wet += 0.0015 * (m - 150.) * (m - 150.) * rain.sqrt();
    }
    wet.clamp(0., 250.)
}

fn rate(rh_fraction: f64, weather: FfmcWeather, coefficient: f64) -> f64 {
    if !weather.wind_kmh.is_finite() {
        return f64::NAN;
    }
    (0.424 * (1. - rh_fraction.powf(1.7))
        + 0.0694 * weather.wind_kmh.sqrt() * (1. - rh_fraction.powi(8)))
        * coefficient
        * (0.0365 * weather.temperature_c).exp()
}

/// Standard daily FFMC from noon weather, representing moisture at 16:00 LST.
pub fn daily_ffmc(previous_ffmc: f64, weather: FfmcWeather) -> f64 {
    if missing(previous_ffmc, weather)
        || !weather.temperature_c.is_finite()
        || !weather.relative_humidity_pct.is_finite()
        || weather.relative_humidity_pct < 0.
    {
        return f64::NAN;
    }
    let rain = weather.precipitation_mm;
    let m = rain_moisture(
        previous_ffmc,
        PRECISE_COEFFICIENT,
        if rain > 0.5 { rain - 0.5 } else { rain },
    );
    let rh = weather.relative_humidity_pct;
    let (ed, ew) = equilibrium(weather, 1. - 1. / (rh * 0.115).exp());
    let moisture = if m < ed && m < ew {
        ew - (ew - m) / 10_f64.powf(rate((100. - rh) / 100., weather, 0.581))
    } else if m > ed {
        ed + (m - ed) / 10_f64.powf(rate(rh / 100., weather, 0.581))
    } else {
        m
    };
    code(moisture, PRECISE_COEFFICIENT)
}

/// Update hourly FFMC using the previous step's code.
pub fn hourly_ffmc(previous_ffmc: f64, weather: FfmcWeather, options: HourlyFfmcOptions) -> f64 {
    if missing(previous_ffmc, weather)
        || !weather.temperature_c.is_finite()
        || !weather.relative_humidity_pct.is_finite()
        || weather.relative_humidity_pct < 0.
    {
        return f64::NAN;
    }
    let coefficient = match options.mode {
        HourlyFfmcMode::Original => 147.2,
        HourlyFfmcMode::Precise => PRECISE_COEFFICIENT,
    };
    let m = rain_moisture(previous_ffmc, coefficient, weather.precipitation_mm);
    let rh = weather.relative_humidity_pct;
    let (ed, ew) = equilibrium(weather, 1. - (-rh * 0.115).exp());
    if ed >= m && m >= ew {
        return code(m, coefficient);
    }
    let (target, fraction) = if m > ed {
        (ed, rh / 100.)
    } else {
        (ew, (100. - rh) / 100.)
    };
    let k = rate(fraction, weather, 0.0579);
    let decay = match options.mode {
        HourlyFfmcMode::Original => (-2.303 * k * options.time_step_hours).exp(),
        HourlyFfmcMode::Precise => 10_f64.powf(-k * options.time_step_hours),
    };
    code(target + (m - target) * decay, coefficient)
}
