use super::DayLength;

/// End-of-season and spring measurements for overwinter Drought Code.
#[derive(Clone, Copy, Debug)]
pub struct StartupDcInput {
    /// Final Drought Code from the preceding season.
    pub fall_dc: f64,
    /// Fall moisture measurement in percent.
    pub fall_moisture_pct: f64,
    /// Spring moisture measurement in percent, on the same basis as fall.
    pub spring_moisture_pct: f64,
    /// Total overwinter precipitation in millimetres.
    pub overwinter_precipitation_mm: f64,
    /// Spring noon temperature in degrees Celsius.
    pub temperature_c: f64,
}

/// Daily Drought Code using noon temperature and 24-hour precipitation.
pub fn daily_dc(
    previous_dc: f64,
    temperature_c: f64,
    precipitation_mm: f64,
    day_length: DayLength,
) -> f64 {
    if day_length.latitude_deg.is_nan() || precipitation_mm.is_nan() {
        return f64::NAN;
    }
    let base = if precipitation_mm > 2.8 {
        if !previous_dc.is_finite() || !precipitation_mm.is_finite() {
            return f64::NAN;
        }
        let rain = 0.83 * precipitation_mm - 1.27;
        let water = 800. / (previous_dc / 400.).exp() + 3.937 * rain;
        400. * (800. / water).ln()
    } else {
        previous_dc
    };
    (base + 0.5 * (0.36 * (temperature_c + 2.8) + day_length.dc_factor())).clamp(0., f64::INFINITY)
}

/// Daily Duff Moisture Code using noon weather and 24-hour precipitation.
pub fn daily_dmc(
    previous_dmc: f64,
    temperature_c: f64,
    relative_humidity_pct: f64,
    precipitation_mm: f64,
    day_length: DayLength,
) -> f64 {
    if precipitation_mm.is_nan() || day_length.latitude_deg.is_nan() {
        return f64::NAN;
    }
    let dry = 1.894
        * (temperature_c.clamp(-1.1, f64::INFINITY) + 1.1)
        * (100. - relative_humidity_pct)
        * day_length.dmc_factor()
        * 1e-4;
    let base = if precipitation_mm > 1.5 {
        let b = if previous_dmc <= 33. {
            100. / (0.5 + 0.3 * previous_dmc)
        } else if previous_dmc <= 65. {
            14. - 1.3 * previous_dmc.ln()
        } else {
            6.2 * previous_dmc.ln() - 17.2
        };
        let rain = 0.92 * precipitation_mm - 1.27;
        let moisture =
            20. + 280. / (0.023 * previous_dmc).exp() + 1000. * rain / (48.77 + b * rain);
        244.72 - 43.43 * (moisture.clamp(0., f64::INFINITY) - 20.).ln()
    } else {
        previous_dmc
    };
    (base + dry).clamp(0., f64::INFINITY)
}

/// Spring Drought Code from fall storage and effective overwinter recharge.
pub fn startup_dc(input: StartupDcInput, day_length: DayLength) -> f64 {
    if day_length.latitude_deg.is_nan() || !input.fall_dc.is_finite() {
        return f64::NAN;
    }
    let recharge = if input.spring_moisture_pct < input.fall_moisture_pct {
        0.
    } else if input.fall_moisture_pct == 0. {
        return f64::NAN;
    } else {
        (input.spring_moisture_pct - input.fall_moisture_pct) / input.fall_moisture_pct
    };
    let water = 800. * (-input.fall_dc / 400.).exp()
        + recharge * (3.937 * input.overwinter_precipitation_mm);
    if !water.is_finite() || water <= 0. {
        return f64::NAN;
    }
    (400. * (800. / water).ln()
        + 0.5 * (0.36 * (input.temperature_c + 2.8) + day_length.dc_factor()))
    .clamp(0., f64::INFINITY)
}
