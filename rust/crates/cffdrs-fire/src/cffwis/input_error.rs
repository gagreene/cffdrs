/// Invalid calendar or local standard time input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputError {
    /// Month outside 1 through 12.
    MonthOutOfRange(u8),
    /// Hour outside 0 through 23.
    InvalidLawsonHour(u8),
    /// Minute outside 0 through 59.
    InvalidLawsonMinute(u8),
}

impl std::fmt::Display for InputError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MonthOutOfRange(x) => write!(f, "month {x} outside 1..=12"),
            Self::InvalidLawsonHour(x) => write!(f, "hour {x} outside 0..=23"),
            Self::InvalidLawsonMinute(x) => write!(f, "minute {x} outside 0..=59"),
        }
    }
}
impl std::error::Error for InputError {}
