//! Bulk bindings for independent FWI cells. Scalars occupy one element.
use cffdrs_fire::cffwis::{
    self as fwi, DayLength, DayLengthAdjustment, FfmcTerms, FfmcWeather, HourlyFfmcMode,
    HourlyFfmcOptions, IsiWind, LawsonTime, Month,
};
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::{exceptions::PyValueError, prelude::*};

type Columns<'py> = Vec<PyReadonlyArray1<'py, f64>>;
type Output<'py> = PyResult<Bound<'py, PyArray1<f64>>>;

fn calculate<'py, const N: usize>(
    py: Python<'py>,
    columns: Columns<'py>,
    count: usize,
    kernel: impl Fn([f64; N]) -> f64 + Send,
) -> Output<'py> {
    let columns: [_; N] = columns
        .try_into()
        .map_err(|_| PyValueError::new_err("incorrect number of FWI inputs"))?;
    let mut buffers = Vec::with_capacity(N);
    for column in columns {
        let view = column.as_array();
        if view.len() != 1 && view.len() != count {
            return Err(PyValueError::new_err(
                "FWI input length does not match output",
            ));
        }
        buffers.push(view.iter().copied().collect::<Vec<_>>());
    }
    let result = py.detach(move || {
        (0..count)
            .map(|cell| {
                kernel(std::array::from_fn(|i| {
                    let values = &buffers[i];
                    values[if values.len() == 1 { 0 } else { cell }]
                }))
            })
            .collect::<Vec<_>>()
    });
    Ok(result.into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (columns, count, prepared=false))]
fn daily_bui<'py>(
    py: Python<'py>,
    columns: Columns<'py>,
    count: usize,
    prepared: bool,
) -> Output<'py> {
    if prepared {
        return calculate(
            py,
            columns,
            count,
            |[dmc, threshold, factor, numerator, penalty]| {
                fwi::daily_bui_with_factors(dmc, threshold, factor, numerator, penalty)
            },
        );
    }
    calculate(py, columns, count, move |[dmc, dc]| fwi::daily_bui(dmc, dc))
}

#[pyfunction]
#[pyo3(signature = (columns, count, month, adjust, precision=None))]
fn daily_dc<'py>(
    py: Python<'py>,
    columns: Columns<'py>,
    count: usize,
    month: u8,
    adjust: bool,
    precision: Option<(bool, u8, u8)>,
) -> Output<'py> {
    let month = valid_month(month)?;
    if let Some(precision) = precision {
        return dc_grid(py, columns, count, month, adjust, precision);
    }
    calculate(py, columns, count, move |[prior, temp, precip, lat]| {
        fwi::daily_dc(prior, temp, precip, day_length(month, lat, adjust))
    })
}

#[pyfunction]
#[pyo3(signature = (columns, count, month, adjust, precision=None))]
fn daily_dmc<'py>(
    py: Python<'py>,
    columns: Columns<'py>,
    count: usize,
    month: u8,
    adjust: bool,
    precision: Option<(bool, u8)>,
) -> Output<'py> {
    let month = valid_month(month)?;
    if let Some((single_log, drying_bytes)) = precision {
        return calculate(
            py,
            columns,
            count,
            move |[prior, precip, lat, drying, moisture]| {
                fwi::dmc_from_moisture(
                    prior,
                    precip,
                    day_length(month, lat, adjust),
                    drying,
                    moisture,
                    single_log,
                    drying_bytes,
                )
            },
        );
    }
    calculate(
        py,
        columns,
        count,
        move |[prior, temp, rh, precip, lat, log_dmc]| {
            fwi::daily_dmc_with_log(
                prior,
                temp,
                rh,
                precip,
                day_length(month, lat, adjust),
                log_dmc,
            )
        },
    )
}

#[pyfunction]
fn daily_dsr<'py>(py: Python<'py>, columns: Columns<'py>, count: usize) -> Output<'py> {
    calculate(py, columns, count, move |[fwi]| fwi::daily_dsr(fwi))
}

#[pyfunction]
#[pyo3(signature = (columns, count, prepared=false))]
fn daily_ffmc<'py>(
    py: Python<'py>,
    columns: Columns<'py>,
    count: usize,
    prepared: bool,
) -> Output<'py> {
    if prepared {
        return calculate(
            py,
            columns,
            count,
            move |[prior, temp, rh, wind, precip, moisture, ed, ew, kd, kw]| {
                fwi::daily_ffmc_with_terms(
                    prior,
                    weather(temp, rh, wind, precip),
                    ffmc_terms(moisture, ed, ew, kd, kw),
                )
            },
        );
    }
    calculate(
        py,
        columns,
        count,
        move |[prior, temp, rh, wind, precip, root]| {
            fwi::daily_ffmc_with_wind_root(prior, weather(temp, rh, wind, precip), root)
        },
    )
}

#[pyfunction]
#[pyo3(signature = (columns, count, prepared=false))]
fn daily_fwi<'py>(
    py: Python<'py>,
    columns: Columns<'py>,
    count: usize,
    prepared: bool,
) -> Output<'py> {
    if prepared {
        return calculate(py, columns, count, move |[intensity]| {
            fwi::daily_fwi_from_intensity(intensity)
        });
    }
    calculate(py, columns, count, move |[isi, bui]| {
        fwi::daily_fwi(isi, bui)
    })
}

#[pyfunction]
#[pyo3(signature = (columns, count, modified, precision=None))]
fn daily_isi<'py>(
    py: Python<'py>,
    columns: Columns<'py>,
    count: usize,
    modified: bool,
    precision: Option<(u8, u8)>,
) -> Output<'py> {
    if let Some((moisture_bytes, wind_bytes)) = precision {
        return calculate(py, columns, count, move |[moisture, wind_factor]| {
            fwi::daily_isi_with_grid_precision(moisture, wind_factor, moisture_bytes, wind_bytes)
        });
    }
    let mode = if modified {
        IsiWind::FbpModified
    } else {
        IsiWind::Standard
    };
    calculate(py, columns, count, move |[wind, ffmc]| {
        fwi::daily_isi(wind, ffmc, mode)
    })
}

fn day_length(month: Month, latitude_deg: f64, adjust: bool) -> DayLength {
    DayLength {
        month,
        latitude_deg,
        adjustment: if adjust {
            DayLengthAdjustment::LatitudeAdjusted
        } else {
            DayLengthAdjustment::CanadianStandard
        },
    }
}

fn dc_grid<'py>(
    py: Python<'py>,
    columns: Columns<'py>,
    count: usize,
    month: Month,
    adjust: bool,
    precision: (bool, u8, u8),
) -> Output<'py> {
    calculate(
        py,
        columns,
        count,
        move |[prior, rain, log_ratio, temperature_term, lat]| {
            if rain.is_nan() {
                return f64::NAN;
            }
            fwi::dc_from_log_ratio(
                prior,
                rain != 0.,
                log_ratio,
                temperature_term,
                day_length(month, lat, adjust),
                precision,
            )
        },
    )
}

#[pyfunction]
fn diurnal_ffmc_lawson<'py>(
    py: Python<'py>,
    columns: Columns<'py>,
    count: usize,
    hour: u8,
    minute: u8,
) -> Output<'py> {
    let time =
        LawsonTime::new(hour, minute).map_err(|error| PyValueError::new_err(error.to_string()))?;
    calculate(py, columns, count, move |[ffmc, rh]| {
        fwi::diurnal_ffmc_lawson(ffmc, rh, time)
    })
}

fn ffmc_terms(
    rain_adjusted_moisture: f64,
    drying_equilibrium: f64,
    wetting_equilibrium: f64,
    drying_rate: f64,
    wetting_rate: f64,
) -> FfmcTerms {
    FfmcTerms {
        rain_adjusted_moisture,
        drying_equilibrium,
        wetting_equilibrium,
        drying_rate,
        wetting_rate,
    }
}

#[pyfunction]
#[pyo3(signature = (columns, count, precise, prepared=false))]
fn hourly_ffmc<'py>(
    py: Python<'py>,
    columns: Columns<'py>,
    count: usize,
    precise: bool,
    prepared: bool,
) -> Output<'py> {
    let mode = if precise {
        HourlyFfmcMode::Precise
    } else {
        HourlyFfmcMode::Original
    };
    if prepared {
        return calculate(
            py,
            columns,
            count,
            move |[prior, temp, rh, wind, precip, step, moisture, ed, ew, kd, kw]| {
                fwi::hourly_ffmc_with_terms(
                    prior,
                    weather(temp, rh, wind, precip),
                    HourlyFfmcOptions {
                        time_step_hours: step,
                        mode,
                    },
                    ffmc_terms(moisture, ed, ew, kd, kw),
                )
            },
        );
    }
    calculate(
        py,
        columns,
        count,
        move |[prior, temp, rh, wind, precip, step]| {
            fwi::hourly_ffmc(
                prior,
                weather(temp, rh, wind, precip),
                HourlyFfmcOptions {
                    time_step_hours: step,
                    mode,
                },
            )
        },
    )
}

#[pyfunction]
#[pyo3(signature = (columns, count, month, adjust, precision=None))]
fn startup_dc<'py>(
    py: Python<'py>,
    columns: Columns<'py>,
    count: usize,
    month: u8,
    adjust: bool,
    precision: Option<(bool, u8, u8)>,
) -> Output<'py> {
    let month = valid_month(month)?;
    if let Some(precision) = precision {
        return dc_grid(py, columns, count, month, adjust, precision);
    }
    calculate(
        py,
        columns,
        count,
        move |[negative_dc, recharge, precipitation, temp, lat]| {
            fwi::startup_dc_with_recharge(
                negative_dc,
                recharge,
                precipitation,
                temp,
                day_length(month, lat, adjust),
            )
        },
    )
}

fn valid_month(value: u8) -> PyResult<Month> {
    Month::try_from(value).map_err(|error| PyValueError::new_err(error.to_string()))
}

fn weather(
    temperature_c: f64,
    relative_humidity_pct: f64,
    wind_kmh: f64,
    precipitation_mm: f64,
) -> FfmcWeather {
    FfmcWeather {
        temperature_c,
        relative_humidity_pct,
        wind_kmh,
        precipitation_mm,
    }
}

pub(crate) fn register(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let module = PyModule::new(parent.py(), "cffwis")?;
    module.add("API_VERSION", 1)?;
    module.add_function(wrap_pyfunction!(daily_bui, &module)?)?;
    module.add_function(wrap_pyfunction!(daily_dc, &module)?)?;
    module.add_function(wrap_pyfunction!(daily_dmc, &module)?)?;
    module.add_function(wrap_pyfunction!(daily_dsr, &module)?)?;
    module.add_function(wrap_pyfunction!(daily_ffmc, &module)?)?;
    module.add_function(wrap_pyfunction!(daily_fwi, &module)?)?;
    module.add_function(wrap_pyfunction!(daily_isi, &module)?)?;
    module.add_function(wrap_pyfunction!(diurnal_ffmc_lawson, &module)?)?;
    module.add_function(wrap_pyfunction!(hourly_ffmc, &module)?)?;
    module.add_function(wrap_pyfunction!(startup_dc, &module)?)?;
    parent.add_submodule(&module)
}
