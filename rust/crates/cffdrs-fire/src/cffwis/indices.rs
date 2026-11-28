/// Wind response for the Initial Spread Index.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum IsiWind {
    /// Standard exponential wind response.
    Standard,
    /// FBP high-wind response above 40 km/h.
    FbpModified,
}

/// Buildup Index from the Duff Moisture Code and Drought Code.
pub fn daily_bui(dmc: f64, dc: f64) -> f64 {
    if dc.is_nan() || dmc.is_nan() {
        return f64::NAN;
    }
    if dmc == 0. {
        return 0.;
    }
    let sum = dmc + 0.4 * dc;
    if sum == 0. {
        return f64::NAN;
    }
    let bui = if dmc <= 0.4 * dc {
        0.8 * dmc * dc / sum
    } else {
        dmc - (1. - 0.8 * dc / sum) * (0.92 + (0.0114 * dmc).powf(1.7))
    };
    bui.clamp(0., f64::INFINITY)
}

/// Daily Severity Rating from the Fire Weather Index.
pub fn daily_dsr(fwi: f64) -> f64 {
    let power = fwi.powf(1.77);
    if power.is_finite() {
        0.0272 * power
    } else {
        f64::NAN
    }
}

/// Fire Weather Index from the Initial Spread Index and Buildup Index.
pub fn daily_fwi(isi: f64, bui: f64) -> f64 {
    let fuel = if bui <= 80. {
        0.626 * bui.powf(0.809) + 2.
    } else {
        1000. / (25. + 108.64 * (-0.023 * bui).exp())
    };
    let b = 0.1 * isi * fuel;
    if b == f64::INFINITY {
        return f64::NAN;
    }
    if b > 1. {
        (2.72 * (0.434 * b.ln()).powf(0.647)).exp()
    } else {
        b.clamp(0., f64::INFINITY)
    }
}

/// Initial Spread Index from wind speed (km/h) and Fine Fuel Moisture Code.
pub fn daily_isi(wind_kmh: f64, ffmc: f64, wind: IsiWind) -> f64 {
    let m = 147.2 * (101. - ffmc) / (59.5 + ffmc);
    let fw = if wind == IsiWind::FbpModified && wind_kmh > 40. {
        12. * (1. - (-0.0818 * (wind_kmh - 28.)).exp())
    } else {
        (0.05039 * wind_kmh).exp()
    };
    let fuel = 91.9 * (-0.1386 * m).exp() * (1. + m.powf(5.31) / 49_300_000.);
    (0.208 * fw * fuel).clamp(0., f64::INFINITY)
}
