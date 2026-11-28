use super::{masked_divide, DayLength};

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
#[must_use]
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
        let water = masked_divide(800., (previous_dc / 400.).exp()) + 3.937 * rain;
        if !water.is_finite() {
            return f64::NAN;
        }
        400. * masked_divide(800., water).ln()
    } else {
        previous_dc
    };
    (base + 0.5 * (0.36 * (temperature_c + 2.8) + day_length.dc_factor())).clamp(0., f64::INFINITY)
}

/// Daily Duff Moisture Code using noon weather and 24-hour precipitation.
#[must_use]
pub fn daily_dmc(
    previous_dmc: f64,
    temperature_c: f64,
    relative_humidity_pct: f64,
    precipitation_mm: f64,
    day_length: DayLength,
) -> f64 {
    daily_dmc_with_log(
        previous_dmc,
        temperature_c,
        relative_humidity_pct,
        precipitation_mm,
        day_length,
        previous_dmc.ln(),
    )
}

/// Daily DMC with the logarithm evaluated at the previous DMC grid's precision.
#[doc(hidden)]
#[must_use]
pub fn daily_dmc_with_log(
    previous_dmc: f64,
    temperature_c: f64,
    relative_humidity_pct: f64,
    precipitation_mm: f64,
    day_length: DayLength,
    log_dmc: f64,
) -> f64 {
    let previous_moisture = 20. + masked_divide(280., (0.023 * previous_dmc).exp());
    let wetting_coefficient = if previous_dmc <= 33. {
        masked_divide(100., 0.5 + 0.3 * previous_dmc)
    } else if previous_dmc <= 65. {
        14. - 1.3 * log_dmc
    } else {
        6.2 * log_dmc - 17.2
    };
    daily_dmc_with_rain_terms(
        previous_dmc,
        temperature_c,
        relative_humidity_pct,
        precipitation_mm,
        day_length,
        previous_moisture,
        wetting_coefficient,
    )
}

/// Daily DMC with dtype-aware previous moisture and wetting coefficient.
#[doc(hidden)]
#[must_use]
pub fn daily_dmc_with_rain_terms(
    previous_dmc: f64,
    temperature_c: f64,
    relative_humidity_pct: f64,
    precipitation_mm: f64,
    day_length: DayLength,
    previous_moisture: f64,
    dmc_wetting_coefficient: f64,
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
        if !previous_dmc.is_finite() {
            return f64::NAN;
        }
        let rain = 0.92 * precipitation_mm - 1.27;
        let moisture =
            previous_moisture + masked_divide(1000. * rain, 48.77 + dmc_wetting_coefficient * rain);
        244.72 - 43.43 * (moisture.clamp(0., f64::INFINITY) - 20.).ln()
    } else {
        previous_dmc
    };
    (base + dry).clamp(0., f64::INFINITY)
}

/// Complete a DC update with the logarithm of the water ratio at grid precision.
#[doc(hidden)]
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub fn dc_from_log_ratio(
    previous_dc: f64,
    use_water_ratio: bool,
    log_ratio: f64,
    temperature_term: f64,
    day_length: DayLength,
    precision: (bool, u8, u8),
) -> f64 {
    let (single_log, evaporation_bytes, dry_base_bytes) = precision;
    let base = if !use_water_ratio {
        previous_dc
    } else if !log_ratio.is_finite() {
        return f64::NAN;
    } else if single_log {
        f64::from(400_f32 * log_ratio as f32)
    } else {
        400. * log_ratio
    };
    let round = |x| super::grid_round(x, evaporation_bytes);
    let drying = round(0.5 * round(temperature_term + round(day_length.dc_factor())));
    let result = if use_water_ratio {
        base + drying
    } else {
        super::grid_round(base + drying, dry_base_bytes)
    };
    result.clamp(0., f64::INFINITY)
}

/// Complete the DMC update using source-precision moisture and weather terms.
#[doc(hidden)]
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub fn dmc_from_moisture(
    previous: f64,
    precip: f64,
    day: DayLength,
    drying: f64,
    moisture: f64,
    single_log: bool,
    drying_bytes: u8,
) -> f64 {
    if precip.is_nan() || previous.is_nan() {
        return f64::NAN;
    }
    let base = if precip <= 1.5 {
        previous
    } else if !previous.is_finite() || moisture <= 0. {
        return f64::NAN;
    } else if single_log {
        f64::from(244.72_f32 - 43.43_f32 * (moisture as f32).ln())
    } else {
        244.72 - 43.43 * moisture.ln()
    };
    let round = |x| super::grid_round(x, drying_bytes);
    let increment = round(round(drying * round(day.dmc_factor())) * round(1e-4));
    (base + increment).clamp(0., f64::INFINITY)
}

/// Spring Drought Code from fall storage and effective overwinter recharge.
#[must_use]
pub fn startup_dc(input: StartupDcInput, day_length: DayLength) -> f64 {
    if day_length.latitude_deg.is_nan() || !input.fall_dc.is_finite() {
        return f64::NAN;
    }
    let recharge = if input.spring_moisture_pct < input.fall_moisture_pct {
        0.
    } else {
        masked_divide(
            input.spring_moisture_pct - input.fall_moisture_pct,
            input.fall_moisture_pct,
        )
    };
    startup_dc_with_recharge(
        -input.fall_dc,
        recharge,
        input.overwinter_precipitation_mm,
        input.temperature_c,
        day_length,
    )
}

/// Spring DC after dtype-aware negation and moisture-fraction arithmetic.
#[doc(hidden)]
#[must_use]
pub fn startup_dc_with_recharge(
    negative_fall_dc: f64,
    recharge: f64,
    precipitation_mm: f64,
    temperature_c: f64,
    day_length: DayLength,
) -> f64 {
    if day_length.latitude_deg.is_nan() || !negative_fall_dc.is_finite() {
        return f64::NAN;
    }
    let water = 800. * (negative_fall_dc / 400.).exp() + recharge * (3.937 * precipitation_mm);
    if !water.is_finite() || water <= 0. {
        return f64::NAN;
    }
    (400. * masked_divide(800., water).ln()
        + 0.5 * (0.36 * (temperature_c + 2.8) + day_length.dc_factor()))
    .clamp(0., f64::INFINITY)
}
