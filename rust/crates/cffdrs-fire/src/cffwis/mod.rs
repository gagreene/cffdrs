//! Scalar Canadian Forest Fire Weather Index System calculations.

mod day_length;
mod ffmc;
mod indices;
mod input_error;
mod lawson;
mod lawson_tables;
mod moisture;

pub use day_length::{DayLength, DayLengthAdjustment, Month};
pub use ffmc::{daily_ffmc, hourly_ffmc, FfmcWeather, HourlyFfmcMode, HourlyFfmcOptions};
pub use indices::{daily_bui, daily_dsr, daily_fwi, daily_isi, IsiWind};
pub use input_error::InputError;
pub use lawson::{diurnal_ffmc_lawson, LawsonTime};
pub use moisture::{daily_dc, daily_dmc, startup_dc, StartupDcInput};
