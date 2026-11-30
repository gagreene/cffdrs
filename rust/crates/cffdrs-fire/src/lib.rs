//! Canadian Fire Behaviour Prediction ([`cffbps`]) and Fire Weather Index ([`cffwis`]) systems.
//!
//! This crate computes the Canadian Forest Fire Behaviour Prediction System
//! (FBP) outputs for one cell ([`cffbps::fbp::run`]) or a grid of cells
//! ([`cffbps::grid::run_grid`]), without a Python runtime in the hot path. The Python
//! package in this repository (`src/cffdrs/cffbps/`) is the reference
//! implementation; this crate mirrors it function by function and is validated
//! against the same golden fixtures as the Python test suite
//! (`tests/cffbps/data/golden/`). It has no dependencies.
//!
//! The [cffbps] module contains the FBP API. Its public submodules are also
//! available at their original crate-root paths.
//! The [cffwis] module contains the ten scalar FWI calculations, including
//! daily indices, recursive hourly FFMC, Lawson interpolation and spring startup DC.
//!
//! # Module map
//!
//! | Module | Responsibility | Python counterpart |
//! |---|---|---|
//! | [`cffbps::fbp`] | [`cffbps::fbp::FbpInput`], [`cffbps::fbp::FbpResult`], [`cffbps::fbp::run`] composing the stages | `FBP.runFBP` (`python/core.py`) |
//! | [`cffbps::field`] | [`cffbps::field::Field`]: the 76 per-cell quantities (54 outputs, 13 input-only, 9 internal) | `FBP` attributes |
//! | [`cffbps::stage`] | [`cffbps::stage::Stage`]: the 23 pipeline stages, their order and the fields each reads and writes | `FBP.calcX` methods |
//! | [`cffbps::state`] | [`cffbps::state::CellState`], [`cffbps::state::StageParams`]: one cell's fields and the stage bodies | an initialised `FBP` |
//! | [`cffbps::grid`] | [`cffbps::grid::GridInput`] of [`cffbps::grid::PerCell`] inputs, [`cffbps::grid::run_grid_fields`] (any requested [`cffbps::field::Field`]s, [`cffbps::grid::NonModeled`] choice), [`cffbps::grid::GridError`], [`cffbps::grid::BehaviourGrids`], [`cffbps::grid::run_grid`] | `cffdrs._rust.run_fbp_grid` (compiled grid pass); `fbpMultiprocessArray` in `python/parallel.py` |
//! | [`cffbps::fbp_grid`] | [`cffbps::fbp_grid::FbpGrid`]: the stages (or the fused pass) over a whole grid, storing only the arrays still needed; [`cffbps::fbp_grid::StageError`], [`cffbps::fbp_grid::ParamName`] | a Python `FBP` object stepped with `calcX`, `setParams`, `getParams`, `runFBP` and `reset` |
//! | `liveness` (private) | which computed fields the planned stages still read | |
//! | [`cffbps::fuel`] | [`cffbps::fuel::FuelType`] | `common/constants.py` |
//! | [`cffbps::percentile`] | percentile growth model | `python/equations/growth.py` |
//! | `quantile` (private) | internal Student-t / normal quantile used by the percentile model | scipy `t.ppf` |
//!
//! The remaining modules are private implementation stages: input
//! normalisation (`common/inputs.py`), foliar moisture (`python/equations/foliar_moisture.py`), slope and
//! wind effects (`python/equations/slope_wind.py`), rate of spread (`python/equations/ros.py`), crown fire
//! determination (`python/equations/crown.py`), fire growth and acceleration (`python/equations/growth.py`),
//! fuel consumption (`python/equations/consumption.py`) and the fire behavior calculated from the other results
//! (`python/equations/behavior.py`).
//!
//! # Conventions
//!
//! - All floating-point values are `f64`, including code-like outputs such as
//!   `fire_type` and `fi_class`.
//! - Fuel codes 1..=18 cover C-1 to S-3, and 30..=32 cover the Cheney grass
//!   models also used for wheat. Code 19 is non-fuel and 20 is water.
//!   Non-modeled codes give NaN behaviour
//!   ([`cffbps::grid::NonModeled::PythonCompat`] gives the Python package's values
//!   instead).
//! - A NaN input is a missing/masked cell and propagates to the outputs that
//!   depend on it. Neither [`cffbps::fbp::run`] nor [`cffbps::grid::run_grid`] panics.
//! - `percentile_growth` is a percentile (0-100) of the ROS distribution, not
//!   a percent change: 50 is the unadjusted ROS. See [`cffbps::percentile`].
//! - Units: wind in km/h, angles in compass degrees, ROS in m/min, fuel
//!   consumption in kg/m^2, intensity in kW/m, `wx_date` as `YYYYMMDD`.
//! - [`VERSION`] is this crate's version string; the Python binding exposes it
//!   as `cffdrs._rust.__core_version__`.
//!
//! # API stability
//!
//! The output types [`cffbps::fuel::FuelType`], [`cffbps::fbp::FbpResult`] and
//! [`cffbps::grid::BehaviourGrids`], and the enums [`cffbps::field::Field`],
//! [`cffbps::stage::Stage`], [`cffbps::grid::GridError`], [`cffbps::fbp_grid::StageError`] and
//! [`cffbps::fbp_grid::ParamName`], are `#[non_exhaustive]`, so variants or fields can
//! be added without a breaking release: match `FuelType` with a wildcard arm
//! and read result fields rather than destructuring them exhaustively
//! (`FbpResult::default()` still works). The input types [`cffbps::fbp::FbpInput`] and
//! [`cffbps::grid::GridInput`] stay constructible by struct literal on purpose;
//! [`cffbps::fbp::FbpInput::new`] is the forward-compatible constructor.
//!
//! # Changes in 0.5.1
//!
//! The crate adds the Cheney grass and wheat models as fuels 30–32. Grass
//! curing can be set with [`cffbps::fbp::FbpInput::set_gc`] or read with
//! [`cffbps::fbp::FbpInput::gc`]. Use [`cffbps::field::Field::Gc`] in staged
//! calculations. The original numeric `gcf` field and `Field::Gcf` work with
//! a deprecation warning and are scheduled for removal in the next release.
//! [`cffbps::fbp::FbpInputWithOptions`] and [`cffbps::grid::GridInputWithOptions`]
//! support wheat weather inputs and fuel-specific load and curing defaults.
//!
//! # Changes in 0.5.0
//!
//! The crate adds the [cffwis] API and groups the FBP APIs under [cffbps].
//! Earlier FBP module paths remain public re-exports.
//!
//! # Changes in 0.4.1
//!
//! First release on crates.io: package metadata and a README (its example is compiled as a doctest). No code
//! change.
//!
//! # Changes in 0.4.0
//!
//! The crate is renamed from `cffbps-rust` to `cffdrs-fire` (library `cffdrs_fire`), the name of the Python
//! distribution on `PyPI`. There is no API change; update the package name and the `use` paths.
//!
//! # Changes in 0.3.0
//!
//! Every [`cffbps::grid::GridInput`] input except `fuel_type` is a [`cffbps::grid::PerCell`]
//! (one constant or one value per cell; `ffmc`, `bui`, `pct_dead_fir` and
//! `grass_fuel_load` were scalars, the rest slices), and the input gains
//! explicit `d0` / `dj` overrides. [`cffbps::grid::run_grid_fields`] returns any
//! requested fields. [`cffbps::grid::GridError::LengthMismatch`] fires only for a
//! [`cffbps::grid::PerCell::Cells`] input of the wrong length;
//! [`cffbps::grid::GridError::InfiniteDj`] and [`cffbps::grid::GridError::NotAnOverride`] are
//! new. [`cffbps::fbp_grid::FbpGrid`] is new: the pipeline stages over whole grids.
//!
//! # Historical changes in core 0.2.0
//!
//! `fbp::run_grid` and `fbp::BehaviourGrids` are replaced by
//! [`cffbps::grid::run_grid`], [`cffbps::grid::GridInput`], [`cffbps::grid::GridError`] and
//! [`cffbps::grid::BehaviourGrids`]; `run_grid` now returns a `Result` instead of
//! panicking on bad input.
//!
//! Current versions are core 0.5.1 and `cffdrs-py` 0.4.1 (the Python
//! distribution). The historical core 0.2.0 release had an independent binding version.
//!
//! # Developing
//!
//! Two local tools support refactoring without changing numbers. Neither runs
//! in CI.
//!
//! - **Bit-level oracle**: `tests/characterization.rs` runs [`cffbps::fbp::run`] over
//!   7,200 deterministic inputs and compares every output bit for bit (NaN
//!   canonicalised). It is `#[ignore]`d. Record a baseline on the same machine
//!   and toolchain, then compare after each change:
//!
//!   ```text
//!   CFFDRS_BASELINE_RECORD=1 cargo test --manifest-path rust/Cargo.toml -p cffdrs-fire --test characterization -- --ignored
//!   cargo test --manifest-path rust/Cargo.toml -p cffdrs-fire --test characterization -- --ignored
//!   ```
//!
//!   The baseline lives in `rust/target/` and is never committed.
//! - **Benchmarks**: `examples/bench_run.rs` times [`cffbps::fbp::run`] in the release
//!   profile (`cargo run --release --manifest-path rust/Cargo.toml -p cffdrs-fire --example bench_run`);
//!   `tools/bench_rust_grid.py` times the compiled grid pass from Python,
//!   including array copies (`uv run --no-sync python tools/bench_rust_grid.py`).

#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![warn(rustdoc::broken_intra_doc_links)]

/// This crate's version (`CARGO_PKG_VERSION` of `cffdrs-fire`), for example
/// to report which core a binding or engine was built against.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

// Compiles the example of the crate README as a doctest, so it cannot go stale.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

// Lets unit tests share the integration tests' input generator
// (`tests/common/cases.rs`), which names this crate `cffdrs_fire`.
#[cfg(test)]
extern crate self as cffdrs_fire;

pub mod cffbps;
pub mod cffwis;

// Preserve existing imports for the FBP API.
pub use cffbps::{fbp, fbp_grid, field, fuel, grid, percentile, stage, state};

#[cfg(test)]
mod tests {
    // ---- lib tests ----

    #[test]
    fn version_is_the_core_crate_version() {
        assert_ne!(super::VERSION, "");
        assert!(super::VERSION.starts_with("0."), "{}", super::VERSION);
    }
}
