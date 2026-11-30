//! Inclusive ranges for caller-supplied FBP inputs.

use super::field::Field;
use super::grid::{GridInputWithOptions, OwnedPerCell, PerCell};
use std::fmt;

/// A non-NaN floating-point diagnostic value stored losslessly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RangeValue(u64);

impl RangeValue {
    /// The original numeric value.
    #[must_use]
    pub fn get(self) -> f64 {
        f64::from_bits(self.0)
    }
}

/// Invalid values in one input field. Indices follow the caller's flat cell order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InputRangeError {
    /// Caller-facing input name.
    pub input_name: &'static str,
    /// Inclusive lower bound.
    pub minimum: RangeValue,
    /// Inclusive upper bound, if bounded.
    pub maximum: Option<RangeValue>,
    /// Number of eligible cells outside the rounding tolerance.
    pub count: usize,
    /// First five invalid cells and their original values.
    pub sample: Vec<(usize, RangeValue)>,
    /// Recognized undeclared raster nodata values, in canonical order.
    pub likely_nodata: Vec<RangeValue>,
}

impl fmt::Display for InputRangeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} has {} invalid cell(s), minimum {}",
            self.input_name,
            self.count,
            self.minimum.get()
        )?;
        if let Some(max) = self.maximum {
            write!(f, ", maximum {}", max.get())?;
        }
        if self.input_name == "aspect" {
            write!(f, " or -1 for flat terrain")?;
        }
        for (i, v) in &self.sample {
            write!(f, "; [{i}]={}", v.get())?;
        }
        if !self.likely_nodata.is_empty() {
            write!(
                f,
                ". Possible undeclared raster nodata. Mask those cells before modeling."
            )?;
        }
        Ok(())
    }
}

impl std::error::Error for InputRangeError {}

impl InputRangeError {
    pub(crate) fn with_curing_name(mut self, name: &'static str) -> Self {
        if self.input_name == Field::Gc.canonical_name() {
            self.input_name = name;
        }
        self
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Rule(&'static str, f64, Option<f64>, f64);

impl Rule {
    fn adjust(self, v: f64) -> Option<f64> {
        let Self(name, low, high, tol) = self;
        if v < low && !(name == "aspect" && v == -1.0) {
            return (v >= low - tol).then_some(low);
        }
        if let Some(high) = high {
            if v > high {
                return (v <= high + tol).then_some(high);
            }
        } else if v == f64::INFINITY {
            return None;
        }
        Some(v)
    }

    pub(crate) fn check(
        self,
        p: PerCell<'_>,
        fuel: &[i32],
    ) -> Result<Option<OwnedPerCell>, InputRangeError> {
        if let PerCell::Const(v) = p {
            if self.unchanged(v) {
                return Ok(None);
            }
        }
        let mut corrected = None;
        let mut error = None;
        let markers = [-9999.0, -3.402_823_5e38, 32767.0, 65535.0];
        let mut found = [false; 4];
        for (i, code) in fuel.iter().enumerate() {
            if !matches!(code, 1..=20 | 30..=32) {
                continue;
            }
            let value = p.at(i);
            match self.adjust(value) {
                Some(v) if v.to_bits() != value.to_bits() => match p {
                    PerCell::Const(_) => return Ok(Some(OwnedPerCell::Const(v))),
                    PerCell::Cells(source) => {
                        let values = corrected.get_or_insert_with(|| source.to_vec());
                        values[i] = v;
                    }
                },
                Some(_) => {}
                None => {
                    let err = error.get_or_insert_with(|| InputRangeError {
                        input_name: self.0,
                        minimum: RangeValue(self.1.to_bits()),
                        maximum: self.2.map(|v| RangeValue(v.to_bits())),
                        count: 0,
                        sample: Vec::new(),
                        likely_nodata: Vec::new(),
                    });
                    err.count += 1;
                    if err.sample.len() < 5 {
                        err.sample.push((i, RangeValue(value.to_bits())));
                    }
                    for (j, marker) in markers.iter().enumerate() {
                        found[j] |= value == *marker || (j == 1 && value == f64::from(f32::MIN));
                    }
                }
            }
        }
        if let Some(mut err) = error {
            err.likely_nodata = markers
                .into_iter()
                .zip(found)
                .filter_map(|(v, seen)| seen.then_some(RangeValue(v.to_bits())))
                .collect();
            return Err(err);
        }
        Ok(corrected.map(OwnedPerCell::Cells))
    }

    pub(crate) fn unchanged(self, v: f64) -> bool {
        self.adjust(v).is_some_and(|x| x.to_bits() == v.to_bits())
    }
}

pub(crate) fn check(
    field: Field,
    p: PerCell<'_>,
    fuel: &[i32],
) -> Result<Option<OwnedPerCell>, InputRangeError> {
    rule(field).map_or(Ok(None), |r| r.check(p, fuel))
}

pub(crate) fn checked_grid<'a>(
    input: &GridInputWithOptions<'a>,
    corrections: &'a mut Vec<(usize, OwnedPerCell)>,
) -> Result<GridInputWithOptions<'a>, InputRangeError> {
    let mut checked = *input;
    let fields = [
        (Field::Lat, &mut checked.lat),
        (Field::Long, &mut checked.long),
        (Field::Slope, &mut checked.slope_pct),
        (Field::AspectIn, &mut checked.aspect_deg),
        (Field::Ws, &mut checked.ws),
        (Field::WdIn, &mut checked.wd),
        (Field::Ffmc, &mut checked.ffmc),
        (Field::Bui, &mut checked.bui),
        (Field::Pc, &mut checked.pct_conifer),
        (Field::Pdf, &mut checked.pct_dead_fir),
    ];
    let grass = [
        (Field::Gfl, &mut checked.grass_fuel_load),
        (Field::Gc, &mut checked.grass_curing),
    ];
    for (i, (field, p)) in fields.iter().enumerate() {
        if let Some(adjusted) = check(*field, **p, input.fuel_type)? {
            corrections.push((i, adjusted));
        }
    }
    for (i, (field, value)) in grass.iter().enumerate() {
        if let Some(p) = value {
            if let Some(adjusted) = check(*field, *p, input.fuel_type)? {
                corrections.push((fields.len() + i, adjusted));
            }
        }
    }
    for (i, adjusted) in corrections.iter() {
        if *i < fields.len() {
            *fields[*i].1 = adjusted.as_per_cell();
        } else {
            *grass[*i - fields.len()].1 = Some(adjusted.as_per_cell());
        }
    }
    Ok(checked)
}

pub(crate) fn rule(field: Field) -> Option<Rule> {
    let spec = match field {
        Field::Aspect | Field::AspectIn => Rule("aspect", 0.0, Some(360.0), 5e-5),
        Field::Bui => Rule("bui", 0.0, None, 1e-6),
        Field::Ffmc => Rule("ffmc", 0.0, Some(101.0), 1e-5),
        Field::Gc => Rule("gc", 0.0, Some(100.0), 1e-5),
        Field::Gfl => Rule("gfl", 0.0, None, 1e-6),
        Field::Lat => Rule("lat", -90.0, Some(90.0), 5e-5),
        Field::Long => Rule("long", -180.0, Some(180.0), 5e-5),
        Field::Pc => Rule("pc", 0.0, Some(100.0), 1e-5),
        Field::Pdf => Rule("pdf", 0.0, Some(100.0), 1e-5),
        Field::Slope => Rule("slope", 0.0, None, 1e-6),
        Field::Wd | Field::WdIn => Rule("wd", 0.0, Some(360.0), 5e-5),
        Field::Ws => Rule("ws", 0.0, None, 1e-6),
        _ => return None,
    };
    Some(spec)
}

#[cfg(test)]
mod tests {
    use super::{check, Field, PerCell};

    // ---- input range tests ----

    #[test]
    fn valid_slice_needs_no_owned_correction() {
        let values = [-0.0, f64::NAN, 12.0, -9999.0];
        let fuel = [19, 20, 2, 0];
        let correction = check(Field::Ws, PerCell::Cells(&values), &fuel).unwrap();
        assert!(correction.is_none());
    }
}
