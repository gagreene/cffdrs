//! Owned `NumPy` snapshots and Python lifecycle for the Rust stage grid.

use crate::range_error::{grid_error, input_range_error};
use cffdrs_fire::fbp_grid::{FbpGrid as CoreGrid, ParamName, StageError};
use cffdrs_fire::field::Field;
use cffdrs_fire::grid::{GridInputWithOptions, PerCell};
use cffdrs_fire::stage::Stage;
use numpy::{PyArray1, PyArrayDyn, PyArrayMethods, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::{PyDeprecationWarning, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};
use std::convert::Infallible;

/// Preserve the distinction between an omitted argument and explicit Python `None`.
struct GridArgument<'py>(Option<Bound<'py, PyAny>>);

impl<'py> GridArgument<'py> {
    fn required(&self, name: &str) -> PyResult<&Bound<'py, PyAny>> {
        self.0
            .as_ref()
            .ok_or_else(|| PyTypeError::new_err(format!("missing required argument: '{name}'")))
    }
}

impl<'py> FromPyObject<'_, 'py> for GridArgument<'py> {
    type Error = Infallible;

    fn extract(value: Borrowed<'_, 'py, PyAny>) -> Result<Self, Self::Error> {
        Ok(Self(Some(value.to_owned())))
    }
}

/// A scalar remains constant; an array is copied in logical C order.
pub(crate) enum Snapshot {
    Const(f64),
    Cells(Vec<f64>, Vec<usize>),
}

impl Snapshot {
    pub(crate) fn check_shape(&self, name: &str, expected: &[usize]) -> PyResult<()> {
        if let Self::Cells(_, shape) = self {
            check_shape(name, shape, expected)?;
        }
        Ok(())
    }

    pub(crate) fn per_cell(&self) -> PerCell<'_> {
        match self {
            Self::Const(v) => PerCell::Const(*v),
            Self::Cells(v, _) => PerCell::Cells(v),
        }
    }

    pub(crate) fn read(py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<Self> {
        // Cast before filling so masked integer inputs can represent NaN.
        let array = py
            .import("numpy.ma")?
            .getattr("asarray")?
            .call1((value, "float64"))?;
        let filled = array.call_method1("filled", (f64::NAN,))?;
        let array = py.import("numpy")?.getattr("asarray")?.call1((filled,))?;
        let readonly = array.extract::<PyReadonlyArrayDyn<'_, f64>>()?;
        let shape = readonly.shape().to_vec();
        let values: Vec<f64> = readonly.as_array().iter().copied().collect();
        if shape.is_empty() {
            Ok(Self::Const(values[0]))
        } else {
            Ok(Self::Cells(values, shape))
        }
    }
}

const DEFAULT_OUTPUTS: [Field; 10] = [
    Field::Hros,
    Field::Bros,
    Field::Raz,
    Field::Wsv,
    Field::Hfi,
    Field::Rso,
    Field::Sros,
    Field::Sfc,
    Field::Fmc,
    Field::Accel,
];

/// Stateful, owned grid of per-cell FBP values. `NumPy` buffers are copied
/// before Rust work detaches from Python; returned arrays are independent.
#[pyclass(name = "FbpGrid", module = "cffdrs._rust")]
pub(crate) struct FbpGrid {
    grid: CoreGrid,
    shape: Vec<usize>,
    threads: usize,
}

#[pymethods]
impl FbpGrid {
    #[classattr]
    const SUPPORTS_GC: bool = true;

    fn apply_inputs(
        &mut self,
        py: Python<'_>,
        codes: &Bound<'_, PyAny>,
        updates: &Bound<'_, PyDict>,
    ) -> PyResult<()> {
        if updates.contains("gc")? && updates.contains("gcf")? {
            return Err(PyTypeError::new_err(
                "Specify only gc or its deprecated alias gcf",
            ));
        }
        let codes = if codes.is_none() {
            None
        } else {
            let (mut codes, shape) = fuel_snapshot(py, codes)?;
            if shape.is_empty() {
                codes.resize(self.grid.len(), codes[0]);
            } else {
                check_shape("fuel_type", &shape, &self.shape)?;
            }
            Some(codes)
        };
        let mut snapshots = Vec::with_capacity(updates.len());
        for (key, value) in updates {
            let name: String = key.extract()?;
            let input = match name.as_str() {
                "wd" => Field::WdIn,
                "aspect" => Field::AspectIn,
                _ => field(py, &name)?,
            };
            let snapshot = if value.is_none() {
                None
            } else {
                let snapshot = Snapshot::read(py, &value)?;
                snapshot.check_shape(&name, &self.shape)?;
                Some(snapshot)
            };
            snapshots.push((input, snapshot));
        }
        py.detach(|| {
            let values: Vec<_> = snapshots
                .iter()
                .map(|(field, value)| (*field, value.as_ref().map(Snapshot::per_cell)))
                .collect();
            self.grid.apply_inputs(codes.as_deref(), &values)
        })
        .map_err(|e| grid_error(py, &e, &self.shape))
    }

    #[getter]
    fn dj_override_clipped(&self, py: Python<'_>) -> usize {
        py.detach(|| self.grid.dj_override_clipped())
    }

    fn get<'py>(&self, py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
        let field = field(py, name)?;
        let values = py
            .detach(|| self.grid.get(field))
            .map_err(|e| stage_error(py, &e, &self.shape))?;
        PyArray1::from_vec(py, values).reshape(numpy::ndarray::IxDyn(&self.shape))
    }

    fn live_bytes(&self, py: Python<'_>) -> usize {
        py.detach(|| self.grid.live_bytes())
    }

    #[new]
    #[pyo3(signature = (
        fuel_type, lat, long, elevation, slope, aspect, pc, pdf, gfl, gc=GridArgument(None),
        ws=GridArgument(None), wd=GridArgument(None), ffmc=GridArgument(None), bui=GridArgument(None),
        wx_date=None, percentile_growth=50.0, d0=None, dj=None, fmc=None,
        out_request=None, stages=None, keep=None, threads=1, *,
        temp=None, rh=None, cheney_mf_override=None, gcf=GridArgument(None)
    ))]
    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        clippy::needless_pass_by_value
    )]
    fn new<'py>(
        py: Python<'py>,
        fuel_type: &Bound<'_, PyAny>,
        lat: &Bound<'_, PyAny>,
        long: &Bound<'_, PyAny>,
        elevation: &Bound<'_, PyAny>,
        slope: &Bound<'_, PyAny>,
        aspect: &Bound<'_, PyAny>,
        pc: &Bound<'_, PyAny>,
        pdf: &Bound<'_, PyAny>,
        gfl: &Bound<'_, PyAny>,
        gc: GridArgument<'py>,
        ws: GridArgument<'py>,
        wd: GridArgument<'py>,
        ffmc: GridArgument<'py>,
        bui: GridArgument<'py>,
        wx_date: Option<i64>,
        percentile_growth: f64,
        d0: Option<&Bound<'_, PyAny>>,
        dj: Option<&Bound<'_, PyAny>>,
        fmc: Option<&Bound<'_, PyAny>>,
        out_request: Option<Vec<String>>,
        stages: Option<Vec<String>>,
        keep: Option<Vec<String>>,
        threads: i64,
        temp: Option<&Bound<'_, PyAny>>,
        rh: Option<&Bound<'_, PyAny>>,
        cheney_mf_override: Option<&Bound<'_, PyAny>>,
        gcf: GridArgument<'py>,
    ) -> PyResult<Self> {
        if gcf.0.is_some() {
            if gc.0.is_some() {
                return Err(PyTypeError::new_err(
                    "Specify only gc or its deprecated alias gcf",
                ));
            }
            warn_gcf(py)?;
        }
        let gc = gc.0.as_ref().or(gcf.0.as_ref());
        let wx_date =
            wx_date.ok_or_else(|| PyTypeError::new_err("missing required argument: 'wx_date'"))?;
        let threads = usize::try_from(threads).map_err(|_| {
            PyValueError::new_err("threads must be 0 (all cores) or a positive count")
        })?;
        let outputs = requested_fields(py, out_request, &DEFAULT_OUTPUTS)?;
        let planned = stages.map_or_else(
            || Ok(Stage::ALL.to_vec()),
            |names| {
                names
                    .iter()
                    .map(|name| stage(name))
                    .collect::<PyResult<Vec<_>>>()
            },
        )?;
        let keep = keep
            .unwrap_or_default()
            .iter()
            .map(|name| field(py, name))
            .collect::<PyResult<Vec<_>>>()?;
        let (mut fuel, fuel_shape) = fuel_snapshot(py, fuel_type)?;
        let inputs = [
            ("lat", lat),
            ("long", long),
            ("elevation", elevation),
            ("slope", slope),
            ("aspect", aspect),
            ("pc", pc),
            ("pdf", pdf),
            ("ws", ws.required("ws")?),
            ("wd", wd.required("wd")?),
            ("ffmc", ffmc.required("ffmc")?),
            ("bui", bui.required("bui")?),
        ]
        .into_iter()
        .map(|(name, value)| Ok((name, Snapshot::read(py, value)?)))
        .collect::<PyResult<Vec<_>>>()?;
        let d0 = d0.map(|v| Snapshot::read(py, v)).transpose()?;
        let dj = dj.map(|v| Snapshot::read(py, v)).transpose()?;
        let fmc = fmc.map(|v| Snapshot::read(py, v)).transpose()?;
        let optional = [
            ("gfl", Some(gfl)),
            ("gc", gc),
            ("temp", temp),
            ("rh", rh),
            ("cheney_mf_override", cheney_mf_override),
        ]
        .into_iter()
        .map(|(name, value)| {
            let snapshot = value
                .filter(|v| !v.is_none())
                .map(|v| Snapshot::read(py, v))
                .transpose()?;
            Ok((name, snapshot))
        })
        .collect::<PyResult<Vec<_>>>()?;
        let shape = if fuel_shape.is_empty() {
            inputs
                .iter()
                .map(|(_, v)| v)
                .chain(d0.iter())
                .chain(dj.iter())
                .chain(fmc.iter())
                .chain(optional.iter().filter_map(|(_, value)| value.as_ref()))
                .find_map(|v| match v {
                    Snapshot::Cells(_, s) => Some(s.clone()),
                    Snapshot::Const(_) => None,
                })
                .unwrap_or_default()
        } else {
            fuel_shape.clone()
        };
        for (name, value) in &inputs {
            value.check_shape(name, &shape)?;
        }
        for (name, value) in &optional {
            if let Some(value) = value {
                value.check_shape(name, &shape)?;
            }
        }
        if let Some(v) = &d0 {
            v.check_shape("d0", &shape)?;
        }
        if let Some(v) = &dj {
            v.check_shape("dj", &shape)?;
        }
        if let Some(v) = &fmc {
            v.check_shape("fmc", &shape)?;
        }
        if fuel_shape.is_empty() {
            fuel.resize(shape.iter().product(), fuel[0]);
        }
        let grid = py
            .detach(|| {
                let input = GridInputWithOptions {
                    fuel_type: &fuel,
                    lat: inputs[0].1.per_cell(),
                    long: inputs[1].1.per_cell(),
                    elevation: inputs[2].1.per_cell(),
                    slope_pct: inputs[3].1.per_cell(),
                    aspect_deg: inputs[4].1.per_cell(),
                    pct_conifer: inputs[5].1.per_cell(),
                    pct_dead_fir: inputs[6].1.per_cell(),
                    grass_fuel_load: optional[0].1.as_ref().map(Snapshot::per_cell),
                    grass_curing: optional[1].1.as_ref().map(Snapshot::per_cell),
                    temp: optional[2].1.as_ref().map(Snapshot::per_cell),
                    rh: optional[3].1.as_ref().map(Snapshot::per_cell),
                    cheney_mf_override: optional[4].1.as_ref().map(Snapshot::per_cell),
                    ws: inputs[7].1.per_cell(),
                    wd: inputs[8].1.per_cell(),
                    ffmc: inputs[9].1.per_cell(),
                    bui: inputs[10].1.per_cell(),
                    wx_date,
                    percentile_growth,
                    d0: d0.as_ref().map(Snapshot::per_cell),
                    dj: dj.as_ref().map(Snapshot::per_cell),
                    fmc: fmc.as_ref().map(Snapshot::per_cell),
                };
                let mut grid = CoreGrid::new_with_options(&input, &outputs)?;
                grid.plan(&planned, &keep);
                Ok::<_, cffdrs_fire::grid::GridError>(grid)
            })
            .map_err(|e| grid_error(py, &e, &shape))?;
        Ok(Self {
            grid,
            shape,
            threads,
        })
    }

    fn reset(&mut self, py: Python<'_>) {
        py.detach(|| self.grid.reset());
    }

    fn run(&mut self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| self.grid.run_fused(self.threads))
            .map_err(|e| grid_error(py, &e, &self.shape))
    }

    fn run_acceleration_for_fuel(
        &mut self,
        py: Python<'_>,
        codes: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let (mut codes, shape) = fuel_snapshot(py, codes)?;
        if shape.is_empty() {
            codes.resize(self.grid.len(), codes[0]);
        } else {
            check_shape("fuel_type", &shape, &self.shape)?;
        }
        py.detach(|| self.grid.run_acceleration_for_fuel(&codes, self.threads))
            .map_err(|e| stage_error(py, &e, &self.shape))
    }

    fn run_planned(&mut self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| self.grid.run_planned(self.threads))
            .map_err(|e| stage_error(py, &e, &self.shape))
    }

    fn run_stage(&mut self, py: Python<'_>, name: &str) -> PyResult<()> {
        let stage = stage(name)?;
        py.detach(|| self.grid.run_stage(stage, self.threads))
            .map_err(|e| stage_error(py, &e, &self.shape))
    }

    fn set(&mut self, py: Python<'_>, name: &str, values: &Bound<'_, PyAny>) -> PyResult<()> {
        let field = field(py, name)?;
        let values = Snapshot::read(py, values)?;
        values.check_shape(name, &self.shape)?;
        py.detach(|| match values {
            Snapshot::Const(v) => self.grid.set_const(field, v),
            Snapshot::Cells(v, _) => self.grid.set(field, &v),
        })
        .map_err(|e| stage_error(py, &e, &self.shape))
    }

    fn set_fuel(&mut self, py: Python<'_>, codes: &Bound<'_, PyAny>) -> PyResult<()> {
        let (mut codes, shape) = fuel_snapshot(py, codes)?;
        if shape.is_empty() {
            codes.resize(self.grid.len(), codes[0]);
        } else {
            check_shape("fuel_type", &shape, &self.shape)?;
        }
        py.detach(|| self.grid.set_fuel(&codes))
            .map_err(|e| grid_error(py, &e, &self.shape))
    }

    fn set_override(
        &mut self,
        py: Python<'_>,
        name: &str,
        values: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let field = match name {
            "d0" => Field::D0Override,
            "dj" => Field::DjOverride,
            "fmc" => Field::FmcOverride,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "unknown override {name:?}; valid names: d0, dj, fmc"
                )))
            }
        };
        let values = values.map(|v| Snapshot::read(py, v)).transpose()?;
        if let Some(v) = &values {
            v.check_shape(name, &self.shape)?;
        }
        py.detach(|| {
            self.grid
                .set_override(field, values.as_ref().map(Snapshot::per_cell))
        })
        .map_err(|e| grid_error(py, &e, &self.shape))
    }

    fn set_param(&mut self, py: Python<'_>, name: &str, value: f64) -> PyResult<()> {
        let param = match name {
            "wx_date" => ParamName::WxDate,
            "percentile_growth" => ParamName::PercentileGrowth,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "unknown parameter {name:?}; valid names: wx_date, percentile_growth"
                )))
            }
        };
        py.detach(|| self.grid.set_param(param, value))
            .map_err(|e| grid_error(py, &e, &self.shape))
    }

    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.shape.iter().copied())
    }
}

fn check_shape(name: &str, found: &[usize], expected: &[usize]) -> PyResult<()> {
    if found != expected {
        return Err(PyValueError::new_err(format!(
            "{name} shape {found:?} != grid shape {expected:?}"
        )));
    }
    Ok(())
}

fn field(py: Python<'_>, name: &str) -> PyResult<Field> {
    if name == "gcf" {
        warn_gcf(py)?;
    }
    Field::from_name_with_weather(name).ok_or_else(|| {
        PyValueError::new_err(format!(
            "unknown field {name:?}; valid names: {}",
            Field::ALL_WITH_WEATHER
                .map(Field::canonical_name)
                .join(", ")
        ))
    })
}

/// Fuel arrays must already contain the wrapper's int32 codes, including 0
/// for masked/invalid cells. Integer scalars can broadcast over the grid.
fn fuel_snapshot(py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<(Vec<i32>, Vec<usize>)> {
    let array = py.import("numpy")?.getattr("asarray")?.call1((value,))?;
    let shape = array.getattr("shape")?.extract::<Vec<usize>>()?;
    if shape.is_empty() {
        return Ok((vec![array.call_method0("item")?.extract::<i32>()?], shape));
    }
    let readonly = array.extract::<PyReadonlyArrayDyn<'_, i32>>()?;
    Ok((readonly.as_array().iter().copied().collect(), shape))
}

fn requested_fields(
    py: Python<'_>,
    names: Option<Vec<String>>,
    default: &[Field],
) -> PyResult<Vec<Field>> {
    names.map_or_else(
        || Ok(default.to_vec()),
        |names| names.iter().map(|name| field(py, name)).collect(),
    )
}

fn stage(name: &str) -> PyResult<Stage> {
    Stage::from_name(name).ok_or_else(|| {
        PyValueError::new_err(format!(
            "unknown stage {name:?}; valid names: {}",
            Stage::ALL.map(Stage::name).join(", ")
        ))
    })
}

fn stage_error(py: Python<'_>, error: &StageError, shape: &[usize]) -> PyErr {
    if let StageError::InputRange(details) = error {
        input_range_error(py, details, shape)
    } else if *error == StageError::AfterFused {
        PyRuntimeError::new_err("call reset() before running stages after run()")
    } else {
        PyValueError::new_err(error.to_string())
    }
}

fn warn_gcf(py: Python<'_>) -> PyResult<()> {
    PyErr::warn(
        py,
        &py.get_type::<PyDeprecationWarning>(),
        c"gcf is deprecated and will be removed in the next release. Use gc instead.",
        1,
    )
}
