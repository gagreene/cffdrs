use super::lawson_tables::{H, L, M, MAIN, RHCLASS};
use super::InputError;

/// Local standard time within the forecast day running from noon through 11:59.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LawsonTime {
    hour: u8,
    minute: u8,
}

impl LawsonTime {
    /// Validate a 24-hour local standard clock reading.
    ///
    /// # Errors
    /// Returns an error for hours above 23 or minutes above 59.
    pub fn new(hour: u8, minute: u8) -> Result<Self, InputError> {
        if hour >= 24 {
            return Err(InputError::InvalidLawsonHour(hour));
        }
        if minute >= 60 {
            return Err(InputError::InvalidLawsonMinute(minute));
        }
        Ok(Self { hour, minute })
    }
}

fn interpolate<const C: usize>(table: &[[f64; C]], row: usize, ffmc: f64, time: LawsonTime) -> f64 {
    let col = table[0]
        .partition_point(|&x| x <= ffmc)
        .saturating_sub(1)
        .clamp(1, C - 2);
    let frac = (ffmc - table[0][col]) / (table[0][col + 1] - table[0][col]);
    let at = |r: usize| table[r][col] + (table[r][col + 1] - table[r][col]) * frac;
    let divisor = if time.hour == 11 { 59. } else { 60. };
    at(row) + (at(row + 1) - at(row)) * (f64::from(time.minute) / divisor)
}

/// Lawson interpolation of daily FFMC (from noon weather, representing 16:00 LST).
#[must_use]
pub fn diurnal_ffmc_lawson(daily_ffmc: f64, noon_rh_pct: f64, time: LawsonTime) -> f64 {
    if daily_ffmc.is_nan() || noon_rh_pct.is_nan() {
        return f64::NAN;
    }
    let ffmc = daily_ffmc.clamp(17.5, 101.);
    let hour = f64::from(time.hour) * 100.;
    if (6..=11).contains(&time.hour) {
        let row = RHCLASS[..8].partition_point(|r| r[0] <= hour).clamp(1, 7);
        let class = if time.minute <= 30 { row - 1 } else { row };
        let rh = noon_rh_pct.round_ties_even().clamp(1., 100.);
        let table = if rh < RHCLASS[24 + class][0] {
            &L
        } else if rh > RHCLASS[8 + class][0] {
            &H
        } else {
            &M
        };
        interpolate(table, row, ffmc, time)
    } else {
        let clock = hour + f64::from(time.minute) + if time.hour == 0 { 2400. } else { 0. };
        // The main table header is followed by timestamps in ascending order.
        let row = MAIN
            .partition_point(|r| r[0] <= clock)
            .saturating_sub(1)
            .clamp(1, MAIN.len() - 2);
        interpolate(&MAIN, row, ffmc, time)
    }
}
