# cffdrs — Codebase Reference

Python implementation of the Canadian Forest Fire Danger Rating System: the Fire
Behaviour Prediction (FBP) System and the Fire Weather Index (FWI) System. Library
only — no server, no CLI, no event handlers. Scalar and NumPy-array inputs share
one API; missing/NoData values propagate via masked arrays. `uv`-managed; published
on PyPI as `cffdrs-fire` (a v* tag publishes through `release.yml`). Maturin builds one mixed
Python/Rust `cp311-abi3` wheel; its version comes from `rust/crates/cffdrs-py/Cargo.toml`.
FBP and FWI each have Python and Rust implementations. Known differences are
tracked in [BACKEND_DIFFERENCES.md](BACKEND_DIFFERENCES.md).

## Architecture overview

Two independent systems live side by side in one package. `cffdrs.set_backend()`
sets their shared process-wide CPU engine. The default resolves on first use.
Automatic selection uses Rust when both native backends are available and
otherwise uses Python for both. An explicit Rust selection without both
backends raises `ImportError` and preserves the previous selection.

- **`cffdrs.cffbps`** (FBP) uses the package engine at first initialization.
  An explicit per-instance backend overrides the package setting.
  An initialized instance keeps its backend.
  `python/core.py` holds the `FBP` class; `common/` holds shared constants and
  input validation; `rust/core.py` wraps the owned native `FbpGrid`;
  `cupy/core.py` holds the experimental GPU backend. `cupy/wheat.py` implements
  the Cheney grass and wheat spread, terrain wind, and heat-yield equations
  for fuel codes 30–32.
  The Python class orchestrates pure,
  single-purpose equation functions in a fixed sequence. The `FBP` class holds no fire-behavior
  math itself; equation submodules never call across files — all wiring between
  quantities (e.g. crown fraction burned feeding into fuel consumption) happens in
  the `FBP` class's hardcoded call order.
- **`cffdrs.cffwis`** (FWI) exposes ten functions that use the package engine
  for each call. The `python` and `rust` modules expose the same functions
  through an explicit backend. Callers supply FFMC and BUI to FBP.
- **`cffwis.diurnalFFMC_lawson()`** interpolates from the daily FFMC using the
  selected backend. Its NumPy implementation uses the table module also
  available as `cffdrs.diurnal_ffmc_lawson`. The Rust backend interpolates in
  the native core. `cffwis.hourlyFFMC()` instead uses the Van Wagner and
  Alexander recursive model.

The codebase is a genuine two-tier system, not just old-vs-new file age:

| Tier | Files | Typing | Error handling |
|---|---|---|---|
| Modern, strict-mypy-gated | `cffbps/python/equations/*`, `cffbps/common/constants.py`, `_typing.py` | Fully typed, `from __future__ import annotations`, reST docstrings | `TypeError`/`ValueError` only for structural problems; domain issues handled via masking/clipping/`np.errstate` |
| Modern, typed but ungated | `cffbps/python/core.py`, `cffbps/common/inputs.py`, `cffbps/python/parallel.py` | Typed, excluded from strict mypy (dynamic dict access, masked-array narrowing fights numpy stubs) | Same masking-first philosophy as equations |
| FWI | `cffwis/_inputs.py`, `cffwis/python/`, `cffwis/rust/` | Scalar and masked-array input preparation | Shared validation for Python and Rust |

## Key files and responsibilities

### `cffbps/python/core.py` — the `FBP` class
- `initialize(...)` — accepts fuel/terrain/weather inputs (scalar or ndarray), calls
  `inputs.check_array()` then `inputs.verify_inputs()`, binds computed output attributes
  to one shared zero-filled `self.ref_array` template, raises `ValueError` if any of
  the 11 required params is missing.
- `runFBP()` — guards on `self.initialized`, resets computed state, then runs 23 named steps in a fixed
  hardcoded order, returns `self.getParams(out_request)`. Also validates the final
  `out_request` list against `constants.valid_outputs` and raises `ValueError` naming
  any unknown entries (documented via a `:raises:` line on the method).
- `calcX()` methods (one per equation-module function) — thin wrappers: read `self.*`,
  call one `equations.*` function, write result(s) back to `self.*`. Contract: return
  value field names must match facade attribute names (enforced by comment convention,
  not by code).
- `getParams(out_request)` — builds the 54-field output dict of every possible output, returns
  the requested subset; branches once on scalar-vs-array mode to unwrap results.
- `getSeasonGrassCuring(...)` — standalone lookup helper, not tied to an instance.

### `cffbps/common/inputs.py` — validation and coercion

`prepare_inputs()` checks shape, resolves fuel masks, and validates ranges with
`common/input_ranges.py` before applying computational conventions such as
longitude magnitude. It retains pre-mask inputs so a fuel change can validate
newly active cells. A NaN scalar preserves the existing defaults for
`pc`, `pdf`, `gfl`, and `gc`. The Python and Rust facades share the range policy,
structured errors, and clip warnings. The Rust core also checks direct grid
inputs and offers `cffbps::fbp::try_run` for checked scalar calls.

### `cffbps/python/parallel.py` — multiprocessing driver
`fbpMultiprocessArray(...)` validates the full grid before launching workers.
It reports errors and clipping using the original grid coordinates and counts.
It then estimates block size from available memory
(`psutil`) and processor count, splits array inputs into non-overlapping blocks,
runs a fresh `FBP()` per block via `multiprocessing.Pool.starmap` (return-value
based, no shared memory/queues), stitches block results back into full output
arrays by position. Scalar-derived outputs are broadcast across each block.
`num_processors < 2` is bumped to 2 with a `warnings.warn(...)`
(not a `print()`); an invalid `out_request` raises inside the worker's `runFBP()`
call and propagates cleanly back out through `pool.starmap`, not swallowed.

### `cffbps/common/constants.py` — static lookup tables
Fuel-type code tables (numeric ↔ alpha), `valid_outputs`, per-fuel-type CBH/CFL/height
table, per-fuel-type ROS coefficients (`rosParams`), open/non-crowning fuel-type sets.
Wrapped immutable (`MappingProxyType`/`tuple`/`Final`). `core.FBP.__init__` copies these
into per-instance mutable attributes so one instance can be calibrated without
affecting others or the shared module table.

### `cffbps/python/equations/*` — pure calculation functions
One file per concern, all operating on `numpy.ma.MaskedArray` only (no separate
scalar path — scalars are coerced upstream):
- `slope_wind.py` — wind/slope geometry, zero-wind ISI, wind/slope-adjusted ISI, RSI, BUI effect
- `ros.py` — head/backing rate of spread, D2 handling, and separate C6 CROS/HROS equations
- `crown.py` — crown fire determination: CBH/CFL, CSFI, RSO, directional and temporary C6 blend CFB
- `consumption.py` — all fuel consumption: surface (`calc_sfc`: FFC, WFC, SFC, one formula per fuel type/group),
  crown (`calc_cfc`), total (`calc_tfc`) and the no-spread rule (`zero_without_spread`)
- `behavior.py` — fire behavior calculated from the other results: fire type, head fire intensity (HFI) and
  fire intensity class
- `foliar_moisture.py` — one function per quantity (`calc_latn`, `calc_d0`, `calc_dj`, `calc_nd`, `calc_fmc`,
  `calc_fme`) and `calc_foliar_moisture()`, which chains them (Rust: `foliar_moisture.rs`, same names)
- `growth.py` — growth-percentile ROS adjustment, point-ignition acceleration

Multi-value returns use `NamedTuple`s (`FoliarMoistureResult`, `SlopeWindISI`, `ISIRSIBEResult`)
whose field names double as the facade attribute contract.

**`growth.calc_ros_percentile_growth`'s statistical basis.** `percentile_growth` is a percentile of the ROS
distribution (model error only), not a percent change: among fires with the same fuel, weather inputs and
fire type, the model implies about (100 - p)% spread at least as fast as the ROS at percentile p, so 75 gives
ROS reached or exceeded in about 25% of such fires and 25 gives ROS reached or exceeded in about 75%. 50 is the
unadjusted ROS. This holds for head fire in the adjusted fuels (C-1 to C-7); backing-fire noise is scaled down
by k(wind speed), and other fuels are unchanged. CFB, fire type, CFC, TFC and HFI are then recomputed from the adjusted
ROS; that chaining is a project extension, not part of the paper. Adjusts `hros`/`bros`
for a requested `percentile_growth` (0-100, no-op at 50 or `None`; values outside (0.001, 99.999) are capped to those bounds, NaN propagates) using the
variance-stabilized ROS quantile model of Han, L. & Braun, W.J. (2014), "Dionysus:
a stochastic fire growth scenario generator", *Environmetrics* 25(6):431-442. For
surface fires ROS residuals are treated as log-normal, so ROS is scaled by
`exp(tinv * 0.923)`; for crown fires a closed-form Box-Cox power-law adjustment
(`delta=0.6`, `sigma=1.637`) applies, `(ROS^0.6 + tinv * 1.637)^(1/0.6)`. The two
sigmas are the paper's pooled conifer estimates (the paper pools by category because
per-fuel-type data are sparse, and reports no per-fuel values). `tinv` is a
standard-normal quantile computed via `scipy.stats.t.ppf` at `freedom=9999999`, which
agrees with the exact normal quantile to about 1e-7 relative. `bros`'s noise term is
additionally scaled by a wind-speed decay factor `k(wsv)` (the paper's `k(w)`) —
backing-spread variability shrinks as wind speed increases, the same way backing ROS
itself does; head-fire noise is not wind-scaled.

*Project choices, not from the paper:* (1) the surface-vs-crown regime is chosen by
`cfb < 0.1`, using each direction's own pre-percentile CFB (`python/core.py`'s
`self.percentile_cfb`/`self.percentile_bros_cfb`), because the paper assumes the fire
type is known; (2) if the crown radicand goes negative the adjusted ROS is 0 (no positive ROS
exists there, and this keeps the output continuous and non-decreasing in ROS); (3) fuel scope: only C-1..C-7 are adjusted —
C-2, C-3, C-4, C-6 and C-7 in both regimes, C-1 in the crown regime only and C-5 in
the surface regime only (the paper has no per-fuel-type coverage, so this pattern is a
project decision, not derived from it); all other fuel types (D, M, O, S, NF, WA) are
unchanged, since the paper reports estimates for conifer fuels only (deciduous and
mixed data existed but were too sparse to report).

C6 completes its deterministic SROS/CFB/CROS blend before percentile growth. Generic
heading/backing CFB then uses the completed directional ROS for regime selection and
is recalculated from the adjusted ROS for final downstream outputs. Consequently, C6
backing CFB uses real BROS rather than reusing head-derived SROS.

### `cffwis/` — FWI System
Flat functions: `dailyFFMC`, `hourlyFFMC`, `dailyDMC`, `dailyDC`, `dailyISI`,
`dailyBUI`, `dailyFWI`, `dailyDSR`, `startupDC`, `diurnalFFMC_lawson`. Only FFMC has
a distinct hourly variant — ISI/FWI reuse one equation for both cadences depending
on which inputs the caller passes. `auto.py` forwards calls to the current package engine. Both backends use `_inputs.py` for input validation, month lookup and missing observations. The native adapter passes columns to `cffdrs._rust.cffwis` for one whole scalar or array request.

### `cffwis/python/diurnal_ffmc_lawson.py` — Lawson diurnal FFMC

The historical `cffdrs.diurnal_ffmc_lawson` path aliases this module.
Static RH-class lookup tables (`L`, `M`, `H`, `MAIN`, `RHCLASS`), sourced from
Lawson, Armitage & Hoskins (1996), FRDA Report 245, vectorized over
`numpy`/masked arrays. Main entry: `hourly_ffmc_lawson_vectorized(...)`.
Morning-hour (06:00-11:59) RH-class selection uses a half-hour-dependent
threshold column — see gotchas below.

### `_typing.py`
Shared aliases (`Scalar`, `ArrayLike`, `MaskedArray`, `FloatArray`) — explicitly the
newer convention; equation files still alias `MaskedArray` locally instead of
importing from here, and `cffwis`/`diurnal_ffmc_lawson` bypass it entirely.

### `tools/`
- `gen_fbp_goldens.py` — regenerates golden regression fixtures; run only from a
  known-good state.
- `generate_test_fbp_rasters.py` — builds `.tif` test fixtures (depends on an
  external `ProcessRasters` module not in this repo).
- `manual_fbp_test.py` — explicitly not part of the package or pytest suite; manual
  smoke test only.
- `compare_backends.py` — differential comparison of the Python and Rust backends over
  every fuel code, each input missing in turn, two percentiles and scalar / array /
  mixed input; its output is the basis of [BACKEND_DIFFERENCES.md](BACKEND_DIFFERENCES.md).
- `probe_integer_outputs.py` — records what the Python reference returns for the
  integer outputs at masked cells (the source of `integer_outputs_snapshot.json`).
- `bench_rust_grid.py`, `bench_rust_stages.py` — release-profile benchmarks of the fused
  grid pass and of the stepwise stages (time and memory); run on a quiet machine, three times.
- `smoke_test_wheel.py` — installs-and-checks a built wheel in a clean environment
  (used by the release workflow and locally for 3.11 / 3.14).

### `tests/`
- `tests/cffbps/` — `test_fbp_unit.py`, `test_fbp_regression.py` against Wotton et
  al. (2009) published cases and golden snapshots (`data/golden/`); raster fixtures
  under `data/inputs/` including a `multiprocessing/` subset and `cupy`/GPU output
  variants.
  - `test_fbp_unit.py` includes guardrail regression tests for: the own-and-return
    convention on `calc_cbh_cfl`/`calc_ros`/`calc_accel_param`/`calc_isi_rsi_be`; the
    `VerifiedInputs`/`ISIRSIBEResult` setattr-target contract, `FoliarMoistureResult`'s
    positional-unpack field order, and `SlopeWindISI`'s fields being a subset of
    `ISIRSIBEResult`'s; unknown `out_request` names raising; `num_processors<2`
    warning (not printing); and NaN-to-default coercion for `pc`/`pdf`/`gfl`/`gc`.
  - `test_fbp_regression.py`'s snapshot tests (layers 2/3) compare at **float32**
    precision, not exact float64 equality — absorbs 1-ULP platform libm/BLAS drift
    in trig-derived fields (`raz`, `wse`/`wse1`, `wsx`, `wsy`, `bros`) without masking
    real regressions (confirmed no real drift: casting the observed float64
    mismatches to float32 made them equal on both sides).
- Rust backend tests: `test_rust_parity.py` (native grid vs the golden snapshots),
  `test_rust_fbpgrid.py` (the `cffdrs._rust.FbpGrid` class), `test_rust_backend.py`
  (the `cffbps.rust.FBP` wrapper: outputs, update routes, lifecycle, integer exports,
  against `integer_outputs_snapshot.json` and `non_modeled_snapshot.json`),
  `test_auto_backend.py` (automatic dispatch) and `test_final_review_regressions.py`
  (stateful injections and scalar missing-input exports). `conftest.py` provides the
  backend fixtures that run the shared suites on Python and Rust.
- `rust/crates/cffdrs-fire/tests/` — the bit-level oracle `characterization.rs` (local
  `#[ignore]` tool, baseline in `rust/target/`, never re-record it on a refactor), the
  golden tests, `grid_api.rs`, `threads.rs`, `stage_state.rs` and `fbp_grid.rs`.
- `tests/cffwis/` + `tests/test_cffwis.py` — includes a real BC weather-station
  dataset (Haig Camp) for validation, plus diurnal-FFMC-specific tests.

## Rust workspace (`rust/`)

A Cargo workspace beside `src/`, with no root `Cargo.toml` (always pass
`--manifest-path rust/Cargo.toml`):

- `crates/cffdrs-fire` (0.5.1, MSRV 1.78, no runtime dependencies) exposes
  `cffbps` for FBP and `cffwis` for the ten scalar FWI functions.
  The FBP module contains the scalar, grid, and staged grid APIs. Earlier
  crate-root FBP module paths remain public re-exports.
- `crates/cffdrs-py` (0.4.1) builds the `cffdrs._rust` extension. It exposes
  `run_fbp_grid` and `FbpGrid` to `cffbps/rust/core.py` and a versioned FWI
  namespace to `cffwis/rust/core.py`.

## Data flow

```mermaid
flowchart TD
    Caller[Fuel, terrain, weather and requested outputs] --> Common[Shared input preparation]
    Common --> Auto[FBP binds the selected engine at initialization]
    Auto --> Python[python/core.py: reference stages and masked arrays]
    Auto --> Rust[rust/core.py: copied inputs and export metadata]
    Rust --> Grid[cffdrs._rust.FbpGrid: owned native arrays]
    Grid --> Staged[23 stages: drop intermediates after last reader]
    Grid --> Fused[Fused pass: retain requested outputs only]
    Python --> Output[Ordered list of scalars or plain arrays]
    Staged --> Output
    Fused --> Output
    FWI[FWI uses the selected engine for each call] -->|FFMC and BUI supplied by caller| Caller
```

The pure crate exposes `Field`, `Stage`, `CellState`, `GridInput` and `FbpGrid`.
`Stage::ALL` defines canonical order; `reads()`/`writes()` define dependencies.
The private extension `cffdrs._rust.FbpGrid` releases the GIL while doing native
work. Its wrapper supplies masks and reference export types; it does not replay
Python calculations. Engine-oriented `grid::run_grid` is separate from the
Python-compatible staged/fused interface, particularly for non-modeled cells.

### Lifecycle and memory

`out_request` pins fields required after execution. Staged Rust retains only
requested outputs and intermediates needed by later planned stages; it drops a
computed array after its last reader. Inputs remain owned for reset/reuse.
Reading a freed field raises an error naming the field and suggesting adding it
to `out_request`. Reading a never-computed field uses its initial template:
zero except NaN for `ffc`/`wfc`/`sfc`; `d0`/`dj` without computation or explicit
override export NaN, and `wd`/`aspect` read their raw inputs before inversion.
Freed and never-computed are different states. Out-of-order stages may consume
templates or raise a freed-read error; they do not reconstruct missing history.

Both backends' `reset()` discards computed/injected values and preserves current
inputs, explicit overrides and output requests. `runFBP()` starts from that same
clean state, so repeated runs are idempotent and discard computed-field injections.
Fused Rust retains only requested outputs; stages after it raise `AfterFused`
(exposed as `RuntimeError` requesting `reset()`). Reset before resuming stages.
Python retains intermediate attributes and allows stages after a full run.

Rust copies all inputs. Modify them with assignments or `setParams`, `set`,
`set_fuel`, `set_param`, and `set_override`; editing the caller's original array
in place does not update Rust. Python retains array references and sees such edits.
Canopy injection belongs after `getCBH_CFL` and before its readers; a subsequent
full run resets it. Computed Rust fields are read with `getParams`, not attributes.
The aliases used for injection are `bfW` and `accel_param`; exports use `bfw` and `accel`.

### Fields and stages

There are 76 per-cell fields: 54 public outputs, 13 input-only fields and nine internal fields.
The following reference follows the current `field.rs` and `stage.rs`; their tests
validate read/write completeness. `wx_date` and `percentile_growth` are scalar
parameters, not per-cell fields.

| Group | Names |
|---|---|
| Public outputs (54) | `ws wd wse wse1 wse2 wsx wsy wsv raz m fF fW ffmc isi bui a b c q bui0 be be_max sf rsz rsf isf rsi latn dj d0 nd fmc fme ffc wfc sfc cfl cfc tfc cbh csfi rso cfb fire_type hros sros cros bfw bisi bros hfi fi_class accel fuel_type` |
| Input-only (13) | `lat long elevation slope pc pdf gfl gc d0_override dj_override fmc_override wd_in aspect_in` |
| Internal (9) | `isz brsi c6_blend_cfb c6_blend_cfc percentile_cfb percentile_bros_cfb bros_cfb hros_growth_nan aspect` |

`wd_in`/`aspect_in` are raw angles; `wd`/`aspect` are inverted working values.
`hros_growth_nan` tracks only a NaN introduced by percentile growth; other HROS
writers clear it. Final CFB uses this provenance to preserve Python sanitization.
The fixed per-fuel tables are read in addition to the listed per-cell inputs.

| Stage (Python method name) | Reads | Writes |
|---|---|---|
| `invertWindAspect` | wd_in, aspect_in | wd, aspect |
| `calcSF` | slope | sf |
| `calcISZ` | ffmc | m, fF, isz |
| `calcFMC` | lat, long, elevation, d0_override, dj_override, fmc_override | latn, d0, dj, nd, fmc, fme |
| `calcISI_RSI_BE` | fuel_type, gc, isz, sf, slope, pc, pdf, bui, fF, wd, aspect, ws | a, b, c, q, bui0, be_max, rsz, rsf, isf, rsi, brsi, be, wse1, wse2, wse, wsx, wsy, wsv, raz, fW, bfw, isi, bisi |
| `calcROS` | rsi, brsi, be, bui, sros, fuel_type | hros, bros, sros, hros_growth_nan |
| `calcSFC` | fuel_type, ffmc, bui, pc, gfl | ffc, wfc, sfc |
| `getCBH_CFL` | fuel_type, cbh, cfl | cbh, cfl |
| `calcCSFI` | fuel_type, cbh, fmc | csfi |
| `calcRSO` | sfc, csfi | rso |
| `calcC6BlendCFB` | fuel_type, sros, rso | c6_blend_cfb |
| `calcC6BlendCFC` | fuel_type, c6_blend_cfb, cfl, pc, pdf | c6_blend_cfc |
| `calcC6CROS` | fuel_type, c6_blend_cfc, isi, fme, cros | cros |
| `calcC6HROS` | fuel_type, sros, cros, c6_blend_cfb, hros, hros_growth_nan | hros, hros_growth_nan |
| `calcPercentileCFB` | fuel_type, rso, hros, bros | percentile_cfb, percentile_bros_cfb |
| `calcRosPercentileGrowth` | fuel_type, percentile_cfb, percentile_bros_cfb, wsv, hros, bros | hros, bros, hros_growth_nan |
| `calcCFB` | fuel_type, rso, hros, hros_growth_nan, bros | cfb, bros_cfb |
| `calcAccelParam` | fuel_type, cfb, accel | accel |
| `calcFireType` | fuel_type, cfb | fire_type |
| `calcCFC` | fuel_type, cfb, cfl, pc, pdf | cfc |
| `calcTFC` | hros, ffc, wfc, sfc, cfc | ffc, wfc, sfc, cfc, tfc |
| `calcHFI` | hros, tfc | hfi |
| `calcFireIntensityClass` | hfi | fi_class |

With valid modeled inputs at zero slope, `isf` equals `isz`, `wse` is exactly
zero, and `wsv` equals the input wind speed. Aspect may be missing on flat ground.


## Python reference assumptions and gotchas

- **Shared-template output binding is load-bearing.** `initialize()` pre-binds ~40
  computed output attributes to one shared zero-filled `self.ref_array`. This only stays safe
  because every `calcX()` *reassigns* the whole attribute rather than mutating it in
  place ("own-and-return" convention). Any new equation code that mutates a masked
  array in place instead of returning a new one would silently corrupt other
  attributes sharing the same template. Guarded by a regression test
  (`test_equations_do_not_mutate_input_arrays`) covering `calc_cbh_cfl`, `calc_ros`,
  `calc_accel_param`, and `calc_isi_rsi_be` — extend it if new equation code takes a
  template argument.
- **NamedTuple field names are an unenforced contract, and not all consumed the same
  way.** `VerifiedInputs`/`ISIRSIBEResult` field names must exactly match the `FBP`
  attribute names they get `setattr`'d onto (via `._asdict()`) — nothing type-checks
  this, a renamed field silently creates a dead attribute instead of raising.
  `FoliarMoistureResult` is consumed differently: it's unpacked *positionally*
  (`self.latn, self._d0_res, ... = fm_eq.calc_foliar_moisture(...)`), so a field reorder (not a
  rename) is the failure mode there. `SlopeWindISI` is internal to
  `calc_isi_rsi_be` only — its fields are folded one-by-one into `ISIRSIBEResult`,
  never touching the facade directly. Each pattern has its own guardrail test in
  `test_fbp_unit.py` (`test_setattr_namedtuples_match_facade_attributes`,
  `test_fmc_result_field_order_matches_positional_unpack`,
  `test_slope_wind_isi_fields_are_wired_into_isi_rsi_be_result`).
- **`runFBP()`'s 23-step order is hardcoded and order-dependent.** Each step reads
  `self.*` attributes written by earlier steps (e.g. final `calcCFB` depends on
  percentile-adjusted ROS, which depends on completed C6 HROS and `calcRSO`).
  Reordering or skipping a step will
  silently use stale/zero values from the template rather than failing loudly.
  `out_request` only controls what `getParams()` returns — it does **not** skip
  unneeded calculation steps; all 23 always run.
- **Unknown fuel-type keys fail hard, not gracefully.** `crown.calc_cbh_cfl`'s
  lookup-table indexing (`cbh_cfl_ht_lut[ftype]`) is explicitly documented in-code as
  intentionally unvalidated — an unrecognized `ftype` raises a bare `KeyError`, not a
  friendly `ValueError`.
- **NaN vs. default semantics differ by field.** In `inputs._coerce()`, a NaN scalar
  for `pc`/`pdf`/`gfl`/`gc` is silently replaced with a field-specific default; a NaN
  scalar for any other field becomes *masked* instead. This split is explicitly
  described as deliberate and golden-snapshot-locked — don't "fix" one path to match
  the other without regenerating goldens. Now actually exercised by
  `test_nan_optional_fields_use_documented_defaults` (previously only documented in
  a docstring, never tested).
- **Missing inputs propagate as NaN, in both implementations.** A masked (NaN) input
  stays masked through `sfc`/`rso`/`ffc`/`wfc`/`tfc` (and, at percentiles other than
  50, through the percentile-adjusted ROS when the regime CFB is missing). Equation
  code must select with `mask.where`, never plain `np.where`, which drops the mask and
  exposes the finite data numpy.ma arithmetic leaves under it. The Rust core and the
  grid binding match Python exactly here (`tests/cffbps/test_missing_inputs.py`,
  `test_rust_parity.py`).
- **Two independent hourly-FFMC algorithms coexist** (`cffwis.hourlyFFMC` — Van
  Wagner/Alexander recursive; `diurnal_ffmc_lawson` via `cffwis.diurnalFFMC_lawson` —
  table interpolation from a daily 1200 FFMC). They are not interchangeable and not
  cross-validated against each other in this codebase.
- **`out_request` values are the only sanctioned output-selection mechanism**, drawn
  from `constants.valid_outputs` (~54 names, includes intermediates like `isi`,
  `wsv`, `raz`, `sfc`, `fmc`, `csfi`, `rso`, `be`). Requesting a name outside this set
  now raises `ValueError` naming the bad value(s), rather than silently returning
  `np.nan` for that slot.
- **Scalar mode round-trips through masked arrays.** Even scalar calls get wrapped as
  1-element `MaskedArray`s internally and unwrapped via `.item()` at the very end
  (`getParams`). Any equation code added must stay masked-array-only — it cannot
  assume/branch on "this is a plain Python float."
- **`rosParams` has fuel-type-specific gaps.** M-1/M-2 entries use `None` for
  `a`/`b`/`c` — those coefficients are computed dynamically elsewhere. Code iterating
  `rosParams` generically must handle that `None` case rather than assuming numeric.
- **`num_processors < 2` in `fbpMultiprocessArray` is silently bumped to 2**, not
  raised — now surfaced via `warnings.warn(...)` rather than `print()`, so it's
  visible to `pytest.warns`/logging capture/`-W error` instead of only showing up in
  captured stdout.
- **Golden snapshots are the refactor safety net, not the equations code itself.**
  `tools/gen_fbp_goldens.py` explicitly warns previously-committed goldens were once
  stale (predating real behavior fixes) — regenerating them from a bad state would
  bake the bug in as the new "expected" behavior. Always confirm a known-good state
  first. The snapshot comparison itself is at **float32 precision** (not exact
  float64 equality) — different numpy/BLAS/libm builds can disagree in the last 1-2
  digits of a float64's ~16 significant digits for trig-derived fields
  (`raz`/`wse`/`wsx`/`wsy`/`bros`), which is platform noise, not drift; float32 still
  carries ~7 significant digits, so a real regression still fails the test.
- **`equations/__init__.py` re-exports nothing** — every equation function must be
  imported from its specific submodule (`from cffdrs.cffbps.python.equations.crown import
  calc_cfb`), not from the `equations` package itself.
- **Two hourly test-fixture surfaces for the same system**: `cffwis` tests live both
  under `tests/cffwis/` and as a separate `tests/test_cffwis.py` at the repo root of
  `tests/` — check both when validating FWI changes, it's easy to update one and miss
  the other.
- **Lawson diurnal FFMC's morning RH-class threshold is keyed to the half-hour,
  not just the hour.** `diurnal_ffmc_lawson.hourly_ffmc_lawson_vectorized`'s
  morning branch (06:00-11:59) must pick the RH-class (L/M/H) threshold column at
  `tindex - 1` when `minute <= 30` and `tindex` when `minute > 30` — one column
  earlier than the hour-row interpolation index. Using a single `tindex` for both
  purposes (the bug fixed here) silently misclassifies RH values near a class
  boundary for the first 30 minutes of every morning hour. Regression-locked by
  `test_hourly_ffmc_lawson_vectorized_rh_class_uses_half_hour_offset`.
- **C6 has three distinct CFB roles; do not feed the final value back into the blend.**
  `c6_blend_cfb` is derived from SROS only to calculate deterministic blended C6
  HROS. `percentile_cfb`/`percentile_bros_cfb` are then calculated generically
  from completed HROS/BROS to select the percentile-growth regimes. Finally,
  `cfb`/`bros_cfb` are recalculated from adjusted HROS/BROS. Only final heading
  CFB drives acceleration, fire type, CFC, TFC, and HFI; final backing CFB is
  retained as directionally consistent facade state. Rerunning the C6 blend with
  final CFB would overwrite percentile-adjusted HROS and reintroduce the original
  ordering bug.

- **No fuel is consumed when the fire does not spread.** For legacy fuels,
  `calcTFC` sets `ffc`, `wfc`, `sfc`, `cfc`, and `tfc` to zero where head ROS is
  zero and to NaN where head ROS is NaN. This includes fuels whose surface
  consumption formula can yield a value with missing FFMC or wind. For wheat
  fuels, zero head ROS gives zero `sfc` and `tfc`. Crown consumption `cfc` is
  zero, and forest-floor `ffc` and woody `wfc` consumption remain missing.
  Crown calculations use the formula value of `sfc` before `calcTFC` adjusts it.
  Python and Rust raster outputs give NaN head ROS and total consumption for
  non-fuel, water, and invalid cells. The legacy rule is implemented by
  `consumption.zero_without_spread` in Python, `consumption::without_spread`
  in Rust, and `calcTFC` in CuPy. CuPy checks use a NumPy stand-in in
  `tests/cffbps/test_cupy_consumption.py` and have also run on an RTX 5090.

- **`fmc` is an override, like `d0` and `dj`.** If all other inputs are scalar, `initialize` can take
  the grid shape from a multi-cell override. CuPy can take its grid shape from `d0` or `dj`.
  A foliar moisture content given by the user
  (`initialize(fmc=...)`, `set_override('fmc', ...)`, `setParams({'fmc': ...})`, assigning `fbp.fmc`,
  `calcFMC(fmc=...)`, `FbpGrid.set_override(FmcOverride, ...)` or the crate's `FbpInput::fmc_override`)
  replaces only the derived `fmc`. It is used by every later `runFBP` until it is replaced, cleared with
  `None`, or a new `initialize` is made; without a given value the calculated one is used. The `fme`
  always follows the `fmc` that is used (same formula), so the C-6 crown rate of spread (the only user
  of `fme`) is the one the calculated chain would give for that `fmc`; the given `fmc` and its `fme` are
  there at once, so skipping `calcFMC` (the PyroCell sequence) still works. `latn`, `d0`, `dj` and `nd`
  stay calculated whenever `calcFMC` runs (or `runFBP`), and a missing (NaN or masked) cell makes that
  cell's `fmc` and `fme` missing. An explicit `fme` in the same `setParams` call wins. Before, injecting
  `fmc` left `fme` at its zero template (C-6 crown cells came out as surface fire), and a later
  `runFBP` discarded the injected value. In an override array a negative cell (documented as -1, every negative is
  normalised to -1 in `coerce_override`) asks for that cell to be calculated: it is derived when `calcFMC` or `runFBP`
  runs and is NaN in `fmc`/`fme` until then (nothing runs on its own after `setParams`); a negative scalar is `None`;
  negative `dj` cells are not floored, clipped or counted for the warning; Rust treats any negative as calculate. Python: `foliar_moisture.calc_foliar_moisture(fmc_override=...)`,
  `set_override`; Rust: `foliar_moisture::calc_foliar_moisture`, `Field::FmcOverride`,
  `GridInput::fmc`; the experimental CuPy backend only derives `fme` from a `fmc` given in `setParams`
  (no override semantics; stand-in test only).

- **The fuel mask applies to every dataset.** `inputs.prepare_inputs` ORs the mask of the fuel grid (masked, invalid or
  fractional codes; 19/20 are valid) into every input and override (`apply_fuel_mask`; data are shared, only the mask is
  new, and nothing is done when no fuel cell is masked). A fuel-masked cell is therefore an invalid fuel with every other
  input missing, as both backends export it (floats NaN or the zero templates, `fire_type` 0, `fi_class` -99, `dj` 0), and
  `fuel_type` exports 0 there. The user's own masks are kept in `_raw` so a later `setParams({'fuel_type': ...})` or
  `set_fuel` masks and unmasks the right cells, and later updates of an input keep the mask. `ref_array` (the template)
  is not masked: pre-run computed fields stay their templates. Changes versus before: `fmc`, `latn`, `ws`, ... and `dj`
  are missing in masked-fuel cells (they were computed), scalar invalid fuel codes follow the masked-scalar export rule.

- **Nodata is the user's to mask.** Only masked entries and NaN are missing; -999 and other nodata values are numbers.

## Outputs and intentional differences

Both high-level backends return an ordered list. Array entries are plain NumPy
arrays, with NaN at missing floating results, never masked arrays. Integer field
masks export as `fire_type=0`, `fi_class=-99`, and `fuel_type=0`. Derived `dj`
depends on longitude and elevation and can export `0` when either is masked.

Most computed floats are float64. Integer `ws`/`ffmc`/`bui`/inverted `wd` and
integer `d0`/`nd` can retain integer dtypes, as can explicit injected results.
Prepared array fuel is generally int8; scalar fuel mixed with grid inputs can
retain int64. `fire_type`/`fi_class` arrays are int64. A complete `dj` is int64;
missing override cells require float64 with NaN. Unknown getter names return NaN;
invalid `out_request` values are rejected by the full-run interface.

All-scalar exports are Python scalars, with measured legacy exceptions: invalid
fuel and selected masked computations can export float zero rather than nominal
integer values. Inapplicable scalar FFC/WFC may export zero; non-fuel/water
CBH/CFL/CFC remain NaN. An explicit missing d0, dj or fmc exports NaN for d0/dj/FMC/FME.
Classification uses the mask of the HFI actually consumed: masked scalar HFI can
export float zero, whereas unmasked infinite or finite injected HFI retains its
integer classification. Acceleration likewise follows the produced field and
retained fuel mask, not a universal mask conversion.

Rust expands every output to the full grid shape and treats 0-d inputs as scalars.
Python may keep scalar-derived fields at `(1,)` and can export legacy memoryview
values for 0-d inputs. A scalar fuel applies to every cell in coefficient and
canopy calculations. Python retains the one-element fuel input in its export.
Floating results match to rtol 1e-9, integer results exactly. The integer snapshot
and backend tests preserve conditional types and per-field missing values.

The design decisions D12(a)-(d) are resolved as follows:

- D12(a): both backends now derive inverted angles from raw inputs. Repeated full
  runs or repeated inversion no longer flip twice.
- D12(b): both FMC implementations reflect current inputs and explicit date
  overrides. Exact-input caches reuse unchanged results; cache arrays are private.
- D12(c): full-grid Rust output shape and 0-d handling remain intentional differences.

Every known difference is tracked individually in [BACKEND_DIFFERENCES.md](BACKEND_DIFFERENCES.md),
which also says how to re-run the comparison (`tools/compare_backends.py`).
- D12(d): fuel validation keeps masks, checks codes before narrowing and masks
  fractional/out-of-range codes instead of truncating or wrapping them.

All five D13 reference fixes landed: fuel validation, idempotent angles, the FMC
contract, reset/full-run lifecycle, and normalization of updated inputs. The nine
normalized inputs (`slope aspect ws ffmc bui pc pdf gfl gc`) use the same rules
through initialize, assignment, setters and stage arguments.

`set_override('d0', value)`, `set_override('dj', value)` and `set_override('fmc', value)` accept
scalars, arrays, masked arrays or None to clear. `initialize`, `setParams`, assignments and the
`calcFMC` arguments use those routes; omitted arguments preserve overrides, and an override given
at `initialize` or later is used by each `runFBP` until replaced, cleared or re-initialised. `dj` is floored and clipped
to 1..365 or 1..366 for the weather year, with the shared clipping warning once per
supplied-value/year pair; infinity is rejected and missing cells remain missing.
`d0` is a model parameter and is deliberately not calendar-clipped, and `fmc` is not range-limited.

## Breaking changes in 0.2.0

These old paths are historical migration references, not current imports:

| Previous location | Current location |
|---|---|
| `cffdrs.cffbps.facade` | `cffdrs.cffbps.python.core` |
| `cffdrs.cffbps.equations` | `cffdrs.cffbps.python.equations` |
| `cffdrs.cffbps.parallel` | `cffdrs.cffbps.python.parallel` |
| `cffdrs.cffbps.inputs`, `.constants` | `cffdrs.cffbps.common.inputs`, `.constants` |
| `cffdrs.cffbps.cupy_backend` | `cffdrs.cffbps.cupy` |
| Rust package `cffdrs-core`, module `cffdrs_core` | package `cffdrs-fire`, module `cffdrs_fire` |

The former Python FBP paths in this table were removed in 0.2.0.
The Python distribution `cffdrs-fire` is version 0.4.1, supplied by the `cffdrs-py` binding crate.
The core API version is 0.5.1. The pure Rust crate is named
`cffdrs-fire`, like the PyPI distribution (which is built from the `cffdrs-py` binding crate). Version 0.4.0 of the
crate and 0.3.0 of the distribution are the breaking rename: the crate was `cffbps-rust` in the 0.2.0 release (and
`cffdrs-core` before), it was first published to crates.io as 0.4.1 (`cargo add cffdrs-fire`), and the Python import and API are unchanged.
`GridInput` numeric fields use `PerCell::Const` or `PerCell::Cells`, and optional
per-cell d0/dj/fmc overrides. Its fuel field remains a code slice. Consumers of the
old scalar/slice struct shape must adapt; `run_grid_fields` can select arbitrary fields.

Rust 0.5.1 preserves the 0.5.0 `FbpInput` and `GridInput` struct layouts.
Use `FbpInput::set_gc` and `FbpInput::gc` for scalar curing and `Field::Gc` for
staged curing. The numeric `FbpInput::gcf` field emits a deprecation warning.
`FbpInputWithOptions` and `GridInputWithOptions` accept optional wheat weather,
fuel load and curing. The Rust binding uses those extended inputs.

Choose `backend='python'` on the FBP instance for table calibration, Python
result attributes, canopy lookup overrides, or block processing. The automatic
wrapper rejects unsupported operations without switching or replaying.
For Python multiprocessing, import `fbpMultiprocessArray` from
`cffdrs.cffbps.python` or select `cffdrs.set_backend('python')`. With the
implicit package default, the public helper continues to use Python workers.
Calibration table access
before initialization pins Python under the implicit package default. With a package
default explicitly set to Rust (including explicit auto resolving to Rust), the
calibrated instance requires `initialize(..., backend='python')`. Canopy injection on Rust uses setters after
its lookup stage; result reads use `getParams`.

### Upgrading PyroCell

PyroCell vendors a frozen copy and does not automatically gain this release by
updating an installed cffdrs wheel. Update its `inv vendor` task, which hard-codes
the historical single-file `cffbps.py`, to copy the modular `cffbps/` tree with
`common/`, `python/` and their package files. Decide explicitly whether its frozen
integration will include the Rust facade and an installed extension or use the
explicit Python backend. Preserve the import layout rather than copying core.py alone.

Update the custom `run_model` sequence using the 23-stage table above:

1. Replace the historical `calcC6hros` call with `calcC6BlendCFB`,
   `calcC6BlendCFC`, `calcC6CROS`, and `calcC6HROS` in that order.
2. Compute directional pre-growth CFB with `calcPercentileCFB` before
   `calcRosPercentileGrowth`; call `calcCFB` again after growth for final CFB.
3. Follow final CFB with acceleration, fire type, CFC, TFC, HFI and intensity class.
   If CFB was calculated earlier in the custom pipeline, that earlier value is
   not the final post-growth value. Retain all Rust outputs needed after stages
   in `out_request`, and reset before stages after a fused run.

Because acceleration now follows the final CFB, C-6 `accel` changes with the new stage order (head ROS does not): for
the C-6 cell in the README's breaking-changes note, `cfb` is 0.3676 (was 0.1286), `accel` 0.0336 (was 0.0751) and `hfi`
6843 (was 5752). Regenerate any C-6 acceleration reference of a custom pipeline after checking it against
`alpha = 0.115 - 18.8 * CFB^2.5 * exp(-8 * CFB)`.

The owner accepted the refreshed C-6 acceleration references on 23 October 2026; PyroCell replaces its two
golden rows (C-6, wind speed 20, wind direction 135 and 270) when it adopts this release.

## Versions, delivery and branch routing

Maturin reads distribution 0.4.1 from `rust/crates/cffdrs-py/Cargo.toml`; the
independent Rust core is 0.5.1. Release tag validation continues to read the
binding version. A manual `release.yml` run publishes to TestPyPI and a `v*` tag publishes to
PyPI, both through Trusted Publishing. CI runs the Rust checks (`fmt`, `clippy`, docs, `cargo test -p cffdrs-fire`,
MSRV) and the Python job (pytest, which covers both CPU backends, ruff, mypy and the function-order check); nothing
is scheduled.

A prebuilt wheel avoids Rust compiler installation for Python consumers. Source
builds require Rust 1.78 or newer (the MSRV, enforced in CI) and platform build tools.
The ABI3 wheel tag is cp311-abi3 (PyO3 0.27); supported Python is 3.11-3.14
(`requires-python >= 3.11`), CI runs the suite on 3.12 and the release workflow
smoke-tests x86-64 and ARM64 wheels on Linux, macOS, and Windows on Python
3.11–3.14. Future CPython ABI compatibility
is not certification of future NumPy/SciPy dependencies. Free-threaded builds
are unsupported.

Releases follow `docs/CONTRIBUTION_PROCEDURES.md`: all version changes (major, minor, and patch) start from
and target `pre_release`; the owner reviews the release promotion from `pre_release` into `master`. Commits,
pushes, tags and publication still require separate authorization.
