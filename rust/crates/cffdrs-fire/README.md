# cffdrs-fire

Pure-Rust implementation of the Canadian Forest Fire Danger Rating System
(CFFDRS) **Fire Behaviour Prediction (FBP)** and **Fire Weather Index (FWI)**
systems. The `cffbps` module provides single-cell, grid, and staged FBP calculations.
The `cffwis` module provides scalar FWI calculations. The crate has no runtime
dependencies, forbids `unsafe` code, and supports Rust 1.78 and later.

It mirrors the Python package [`cffdrs-fire`](https://pypi.org/project/cffdrs-fire/) function by function (that
package is the reference and bundles this crate as its optional Rust backend) and is validated against the same
golden fixtures. The FWI calculations cover daily indices, recursive hourly FFMC,
Lawson interpolation, and spring startup DC. The scalar FWI parity tests use a
relative tolerance of 1e-9 and an absolute tolerance of 1e-10 for finite results.
Version 0.5.0 adds the two Rust
namespaces. Earlier FBP imports such as `cffdrs_fire::fbp` remain available.

```toml
[dependencies]
cffdrs-fire = "0.5.1"
```

## Weather indices and fire behaviour

```rust
use cffdrs_fire::{cffbps, cffwis};

let weather = cffwis::FfmcWeather {
    temperature_c: 20.0, relative_humidity_pct: 50.0, wind_kmh: 10.0, precipitation_mm: 0.0,
};
let mut input = cffbps::fbp::FbpInput::new(2, 20260715);
input.lat = 55.0;
input.long = -115.0;
input.elevation = 500.0;
input.slope_pct = 0.0;
input.aspect_deg = 0.0;
input.ws = weather.wind_kmh;
input.wd = 270.0;
input.ffmc = cffwis::daily_ffmc(85.0, weather);
input.bui = cffwis::daily_bui(35.0, 250.0);
assert!(cffbps::fbp::run(&input).hros.is_finite());
```

Map independent observations across stations. For a time series, pass each updated moisture code into the next step.

```rust
use cffdrs_fire::cffwis::daily_dsr;
let severities: Vec<_> = [1.0, 2.0].into_iter().map(daily_dsr).collect();
assert!(severities[1] > severities[0]);
```

## One cell

Use `cffdrs_fire::cffbps::fbp::try_run(&input)` for checked caller inputs. It
reports the input name, allowed bounds, invalid count and sample values.
Grid creation and input updates also check ranges. The existing infallible
`run(&input)` is available for prepared scalar inputs.

Use `FbpInput::gc` for grass curing (%) and `Field::Gc` in staged calculations.
The deprecated `FbpInput::gcf` and `Field::Gcf` names will be removed in the
next release. A value in `gc` takes precedence over `gcf`. The curing field is
available as the qualified `Field::Gc` constant during this transition. Existing
complete `FbpInput` struct literals need a `gc` entry. Using `FbpInput::new` as
the base of a struct literal lets optional fields take their defaults.

Version 0.5.1 adds the Cheney natural (30), cut or grazed (31), and eaten-out
(32) grass spread models. The same models apply to unharvested, harvested,
and harvested-and-baled wheat, respectively, as evaluated in fully cured
crops. [Cruz et al. (2020)](https://doi.org/10.1071/WF19139)

For these codes, supply `temp` (°C) and `rh` (%) or
`cheney_mf_override` (measured standing dead-fuel moisture in %). These
are optional fields on `FbpInput` and `GridInput`. Where neither measurement
nor AM60 weather is available, wheat spread that depends on moisture is NaN.
On hills these fuels use O-1b, O-1a, and O-1a equivalent-wind reference curves
respectively, following the ConPyro terrain extension.

When migrating struct literals, initialize the new fields to `None` where
unused and wrap previously supplied grass load and curing in `Some(...)`.
`None` selects the fuel-specific defaults. These are 0.35 kg/m² and 80%
for legacy fuels and 0.53/0.39/0.32 kg/m² and 100% for codes 30–32, based on
the wheat application. Supply site-specific load and curing for grassland runs. Use
`FbpGrid::apply_inputs` to validate a fuel change and its companion inputs as
one transaction. For a standalone `CellState`, construct a new state from a
changed `FbpInput` to re-resolve omitted defaults.

```rust
use cffdrs_fire::fbp::{run, FbpInput};

let mut input = FbpInput::new(2, 20230615); // fuel C-2, weather date YYYYMMDD
input.lat = 55.0;
input.long = -115.0;
input.elevation = 500.0;
input.slope_pct = 0.0;
input.aspect_deg = 0.0;
input.ws = 20.0; // km/h
input.wd = 270.0; // compass degrees
input.ffmc = 90.0;
input.bui = 60.0;

let result = run(&input);
assert!(result.hros > 0.0);
println!("head ROS {:.2} m/min, HFI {:.0} kW/m", result.hros, result.hfi);
```

`FbpResult` holds all 54 outputs, named like the Python package's `getParams` names (`fF` and `fW` are spelled `f_f`
and `f_w`); `FbpResult::named_values` gives the name table.

## A grid of cells

`grid::run_grid_fields` computes any set of fields for many cells at once. Each input is a `PerCell`: one constant for
every cell (`52.0.into()`) or one value per cell (`(&[10.0, 0.0]).into()`).

```rust
use cffdrs_fire::field::Field;
use cffdrs_fire::grid::{run_grid_fields, GridInput, NonModeled};

let input = GridInput {
    fuel_type: &[2, 19], // C-2 and a non-fuel cell
    lat: 52.0.into(),
    long: (-115.0).into(),
    elevation: 800.0.into(),
    slope_pct: (&[10.0, 0.0]).into(),
    aspect_deg: 180.0.into(),
    pct_conifer: 0.0.into(),
    pct_dead_fir: 0.0.into(),
    grass_fuel_load: Some(0.0.into()),
    grass_curing: Some(0.0.into()),
    temp: None,
    rh: None,
    cheney_mf_override: None,
    ws: 20.0.into(),
    wd: 270.0.into(),
    ffmc: 90.0.into(),
    bui: 80.0.into(),
    wx_date: 20_230_615,
    percentile_growth: 50.0,
    d0: None,
    dj: None,
    fmc: None,
};
let out = run_grid_fields(&input, &[Field::Hros, Field::Hfi, Field::FireType], 1, NonModeled::PythonCompat)
    .unwrap();
assert!(out.get(Field::Hros).unwrap()[0] > 0.0);
assert!(out.get(Field::Hros).unwrap()[1].is_nan()); // the non-fuel cell has no behaviour
```

- **Outputs:** pick them with the `field::Field` enum (54 outputs, 13 input-only quantities, 9 internal ones);
  `Field::name` is the Python attribute name. `grid::run_grid` returns the usual set of behaviour grids at once.
- **Overrides:** `d0`, `dj` and `fmc` (a `PerCell`, or `d0_override`, `dj_override`, `fmc_override` and
  `hros_override` on a single `FbpInput`) replace the calculated value. In an array a negative cell means "calculate
  this cell", and `NaN` is a missing value. `fmc` replaces only the foliar moisture content; `fme` follows it.
- **Threads:** the `threads` argument is `1` for the calling thread (the default way to use it), `0` for every core, or
  a number of workers. The result does not depend on it, and the library never starts threads unless asked.
- **Stage by stage:** `fbp_grid::FbpGrid` runs the 23 pipeline stages one at a time over a grid, with injection of
  values between stages, and frees arrays once no later stage needs them.
- **Units:** wind speed in km/h; wind direction, aspect and latitude/longitude in degrees (compass degrees for wind);
  slope in percent; rate of spread in m/min; fuel consumption in kg/m^2; intensity in kW/m; `wx_date` as `YYYYMMDD`.
- **Missing values and fuel codes:** a `NaN` input is a missing cell and propagates to the outputs that depend on it;
  nothing panics. Fuel codes 1 to 18 are the modeled fuels (C-1 to S-3), 19 is non-fuel and 20 is water; other codes
  give `NaN` behaviour, or the Python package's values with `NonModeled::PythonCompat`.

## Documentation

The crate documentation on [docs.rs](https://docs.rs/cffdrs-fire) has the module map, the conventions (including
`percentile_growth` as a percentile of the ROS distribution, not a percent change) and the API stability policy. The
equations, the stage order and the known differences from the reference are described in the
[Python package README](https://pypi.org/project/cffdrs-fire/) and in
[`docs/CODEBASE.md`](https://github.com/gagreene/cffdrs/blob/master/docs/CODEBASE.md).

Repository: <https://github.com/gagreene/cffdrs>. Licensed under the MIT license.
