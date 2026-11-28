//! Scalar Canadian Forest Fire Weather Index System calculations.

mod day_length;
mod ffmc;
mod indices;
mod input_error;
mod lawson;
mod lawson_tables;
mod moisture;

// NumPy masked arrays discard divisions outside the safe binary64 domain and
// nonfinite power results. Preserve the mask as NaN until branch selection.
fn masked_divide(numerator: f64, denominator: f64) -> f64 {
    let result = numerator / denominator;
    if result.is_finite() && numerator.abs() * f64::MIN_POSITIVE < denominator.abs() {
        result
    } else {
        f64::NAN
    }
}

fn masked_power(base: f64, exponent: f64) -> f64 {
    let result = base.powf(exponent);
    if result.is_finite() {
        result
    } else {
        f64::NAN
    }
}

pub use day_length::{DayLength, DayLengthAdjustment, Month};
pub use ffmc::{daily_ffmc, hourly_ffmc, FfmcWeather, HourlyFfmcMode, HourlyFfmcOptions};
pub use indices::{daily_bui, daily_dsr, daily_fwi, daily_isi, IsiWind};
pub use input_error::InputError;
pub use lawson::{diurnal_ffmc_lawson, LawsonTime};
pub use moisture::{daily_dc, daily_dmc, startup_dc, StartupDcInput};

#[doc(hidden)]
pub use ffmc::{
    daily_ffmc_with_terms, daily_ffmc_with_wind_root, hourly_ffmc_with_terms, FfmcTerms,
};
#[doc(hidden)]
pub use indices::daily_isi_with_factors;
#[doc(hidden)]
pub use moisture::{daily_dmc_with_log, daily_dmc_with_rain_terms, startup_dc_with_recharge};
