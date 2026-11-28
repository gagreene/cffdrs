use super::InputError;

/// Calendar month for daily moisture codes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Month {
    /// January.
    January,
    /// February.
    February,
    /// March.
    March,
    /// April.
    April,
    /// May.
    May,
    /// June.
    June,
    /// July.
    July,
    /// August.
    August,
    /// September.
    September,
    /// October.
    October,
    /// November.
    November,
    /// December.
    December,
}
impl TryFrom<u8> for Month {
    type Error = InputError;
    fn try_from(value: u8) -> Result<Self, Self::Error> {
        match value {
            1 => Ok(Self::January),
            2 => Ok(Self::February),
            3 => Ok(Self::March),
            4 => Ok(Self::April),
            5 => Ok(Self::May),
            6 => Ok(Self::June),
            7 => Ok(Self::July),
            8 => Ok(Self::August),
            9 => Ok(Self::September),
            10 => Ok(Self::October),
            11 => Ok(Self::November),
            12 => Ok(Self::December),
            other => Err(InputError::MonthOutOfRange(other)),
        }
    }
}

/// Latitude treatment for seasonal drying factors.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DayLengthAdjustment {
    /// Canadian standard monthly factors.
    CanadianStandard,
    /// Select the monthly factors for the observation latitude.
    LatitudeAdjusted,
}

/// Calendar and station latitude for the daily moisture codes.
#[derive(Clone, Copy, Debug)]
pub struct DayLength {
    /// Observation month.
    pub month: Month,
    /// Station latitude in degrees north.
    pub latitude_deg: f64,
    /// Seasonal adjustment model.
    pub adjustment: DayLengthAdjustment,
}

impl DayLength {
    pub(crate) fn dc_factor(self) -> f64 {
        let factors = if self.adjustment == DayLengthAdjustment::CanadianStandard
            || self.latitude_deg >= 20.
        {
            [
                -1.6, -1.6, -1.6, 0.9, 3.8, 5.8, 6.4, 5., 2.4, 0.4, -1.6, -1.6,
            ]
        } else if self.latitude_deg >= -20. {
            [1.4; 12]
        } else {
            [
                6.4, 5., 2.4, 0.4, -1.6, -1.6, -1.6, -1.6, -1.6, 0.9, 3.8, 5.8,
            ]
        };
        factors[self.month as usize]
    }

    pub(crate) fn dmc_factor(self) -> f64 {
        let lat = self.latitude_deg;
        let factors = if self.adjustment == DayLengthAdjustment::CanadianStandard || lat >= 30. {
            [6.5, 7.5, 9., 12.8, 13.9, 13.9, 12.4, 10.9, 9.4, 8., 7., 6.]
        } else if lat >= 10. {
            [7.9, 8.4, 8.9, 9.5, 9.9, 10.2, 10.1, 9.7, 9.1, 8.6, 8.1, 7.8]
        } else if lat >= -10. {
            [9.; 12]
        } else if lat >= -30. {
            [10.1, 9.6, 9.1, 8.5, 8.1, 7.8, 7.9, 8.3, 8.9, 9.4, 9.9, 10.2]
        } else {
            [
                11.5, 10.5, 9.2, 7.9, 6.8, 6.2, 6.5, 7.4, 8.7, 10., 11.2, 11.8,
            ]
        };
        factors[self.month as usize]
    }

    /// Canadian standard factors for the given month at 49 degrees north.
    #[must_use]
    pub fn new(month: Month) -> Self {
        Self {
            month,
            latitude_deg: 49.,
            adjustment: DayLengthAdjustment::CanadianStandard,
        }
    }
}
