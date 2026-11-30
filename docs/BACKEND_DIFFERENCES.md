# Known differences between the Python and Rust backends

The Python backend (`cffdrs.cffbps.python`) is the reference for FBP. This
register lists known differences for the explicit Rust backend and for
`cffdrs.cffbps.FBP` instances initialized with Rust. The shared automatic
package engine requires both native FBP and FWI. An explicit FBP instance
override can use the native FBP bindings independently.
`docs/CODEBASE.md` ("Outputs and intentional differences") describes the output
contract in prose; this register tracks each difference individually.

## Fire Weather Index

The ten FWI operations use `cffdrs.cffwis.python` as their reference. The native
engine accepts ordinary numeric scalars, NumPy arrays and masked arrays. Custom
ndarray arithmetic, unsupported numeric dtypes, and user-modified Lawson tables
require the Python engine.
Select it with `cffdrs.set_backend('python')` or import `cffdrs.cffwis.python`
directly. A native call encountering one of these customizations raises an error.

## How FBP differences are found

`tools/compare_backends.py` runs both backends on the same scenarios and tabulates,
per output name, every difference of **value** (rtol 1e-9, NaN equal to NaN), **type**
(scalar input), **dtype**, **shape** and **container**:

```
uv run --no-sync python tools/compare_backends.py [--markdown]
```

Scenarios: every fuel code 1-20 plus invalid codes 0 and 99, each input missing in
turn, percentiles 50 and 90, and scalar, array, and mixed inputs. The mixed
scenarios cover both array fuel with scalar weather and scalar fuel with
non-square raster weather. Each scenario checks three states (`init` before
any stage, `run` after `runFBP()`, and `calcFMC` after the first four stages).
The expanded comparison covers 5,808 scenarios with **no value difference**.
`tests/cffbps/test_wheat_fbp.py` checks wheat separately, including mixed
rasters, staged injections and agreement with the pinned ConPyro fixture.

Run the tool after any change to either backend and compare the table with the one
below. A new row, or a changed count, is a new difference to triage.

## Register

Status: **intentional** (decided, documented, tested), **accepted** (low impact, no
plan to change), **open** (should be revisited), **fixed** (kept for history).

### Found by the comparison tool

| ID | Area | Python | Rust | Impact | Status |
|---|---|---|---|---|---|
| BD-01 | Shape with mixed scalar / array inputs | Fields derived only from scalar inputs (`bui`, `ffmc`, `ws`, `wd` before inversion, `fF`, `fmc`, `fme`, `latn`, `nd`, `sf`, `d0`, `dj`, `m`) can keep shape `(1,)`. A scalar `fuel_type` also retains shape `(1,)` on raster runs. Applying an array fuel mask gives the weather inputs and computed results the grid shape (BD-F6). | Every field has the grid shape | Broadcasting gives the same values | intentional (D12c) |
| BD-02 | `d0` / `dj` before `calcFMC`, array input | A bare `nan` (the getter returns `np.nan` for an unset attribute) | A full-shape array of NaN | None in practice; code that checks `np.isnan(x)` works for both | accepted |
| BD-03 | Dtype of `fire_type` / `fi_class` before the producing stage runs, array input | `fire_type` float64, `fi_class` int8 (leftover templates) | int64 for both | None; after `runFBP()` both are int64 | accepted |

### By design (not seen as a value difference by the tool)

| ID | Area | Python | Rust | Status |
|---|---|---|---|---|
| BD-04 | Numerical agreement | Reference | rtol 1e-9 for floats, exact for integers; not bit identical (operation order) | intentional |
| BD-05 | 0-d inputs | Some outputs are `memoryview` objects | 0-d inputs treated as scalars | intentional (D12c) |
| BD-06 | Python-only operations | `rosParams`, `open_fuel_types`, `non_crowning_fuels`, `fbpCBH_CFL_HT_LUT`, `block=`, `fbpMultiprocessArray`, `getCBH_CFL(ftype, cbh, cfl)` overrides, reading computed attributes such as `fbp.hros` | Use `backend='python'` for instance methods or `getParams([...])` to read computed Rust results. For Python workers, use `cffdrs.cffbps.python.fbpMultiprocessArray` or select Python for the package. The public multiprocessing helper keeps using Python workers under the implicit default. | intentional (D7, D8) |
| BD-07 | In-place edits to inputs | Python reads edits made through retained NumPy references, including latitude. The FMC cache is keyed on content. NumPy slice writes bypass range validation. | Rust copies inputs. Pass edited data through the named input routes. | intentional (D16e) |
| BD-08 | A `calcX` step after `runFBP()` | Allowed (everything is stored) | `RuntimeError`: call `reset()` first (unrequested intermediates were not stored) | intentional (D16a) |
| BD-09 | Freed fields | Never freed | Reading a field outside `out_request` after a run, or after its last planned reader, raises `ValueError` naming the field | intentional (D5) |
| BD-11 | Missing-input scalar exports | Masked scalar results export the backing data (zero, float) instead of NaN / the integer sentinel; unmasked NaN stays NaN | Reproduced by `rust/_scalar_masks.py`, a hand-written table of which stage consumes which input mask | accepted, **open as a risk**: see below |
| BD-12 | Threads | Argument ignored | `threads=1` default, 0 = all cores, results independent of the count | intentional (D6) |
| BD-13 | Direct crate API | n/a | `run_grid` and `BehaviourGrids` give all-NaN for non-modeled cells; `PythonCompat` (used by the Python package) reproduces Python | intentional |
| BD-14 | CuPy backend | Experimental. Fuel codes 30–32 have separate tests against the ConPyro fixtures and were checked on an RTX 5090. Legacy fuels retain their CuPy missing-data behavior. | n/a | open |
| BD-15 | Last-digit differences on Linux x86-64 (at most 1 ULP in `latn`, `rsi`, `wse`, `wse1`, `wsx`, `hros`, `hfi`): the Python backend calls `np.exp` and `np.power`, and on a CPU with AVX-512 NumPy dispatches them (`X86_V4`) to vectorised versions that differ by 1 ULP from the glibc `exp` / `pow` that Rust calls (measured on the real operands: `exp` differs on 0.35% and `power` on 18% of the evaluations, `log` never; Rust equals glibc on every one; with `X86_V4` disabled NumPy equals glibc too). The same captured inputs give bit-identical Python and Rust results on Windows and with `NPY_DISABLE_CPU_FEATURES=X86_V4` set before Python starts (all 324 comparisons). Consequences: a strict `rtol 1e-9, atol 0` comparison fails around zero because the relative error of a value near zero is not small. The PYroCell Linux flat-cell example (`wse1` Python `+4.4e-15`, Rust `-2.2e-15`) predates issue #31. Both backends now return exact zero for flat-cell `wse1` and `wse`. A spread simulation can amplify the remaining differences (PYroCell synthetic zero-D2 case: `travel_times` up to 3e-8 min, `ros` up to 4e-12 on Linux, exact with `X86_V4` disabled). Compare with an absolute tolerance (the parity tests use `atol=1e-12`); for bit-exact parity on Linux set `NPY_DISABLE_CPU_FEATURES=X86_V4` before starting Python. Rust is not wrong (it matches glibc) and nothing was changed | `tests/cffbps/test_rust_backend.py::equal`; PYroCell Linux validation of 23 October 2026 and its SIMD control (not reproduced here, Windows) |

Range validation runs during `initialize`, full-field assignment, `setParams`, and geography
updates through `calcFMC(lat=..., long=...)`. The Rust facade also checks `set` and `set_fuel`.
To validate an edited array, assign the whole field again, for example `model.ws = edited_ws`.

### Fixed during this work

| ID | What | Where |
|---|---|---|
| BD-10 | Scalar fuel with raster inputs raised indexing errors in Python coefficient and canopy calculations. Rust could expose the underlying code for an invalid scalar fuel on a raster. One-cell fuel replacements with excess axes could change the raster shape. | The Python stages use scalar boolean selection for a uniform fuel. Rust exports code 0 for masked fuel. Python and Rust keep the model's grid shape when a one-cell replacement has excess axes. `test_final_review_regressions.py` checks these cases against explicit fuel grids. |
| BD-F1 | Scalar fuels 10-13 (mixedwood) with missing `lat`, `long` or `elevation` and percentile not 50: Python exports `hros` / `bros` 0.0 (masked), Rust gave NaN | `_scalar_masks.py` growth rule now covers fuels 10-13; test `test_scalar_mixedwood_growth_keeps_the_foliar_moisture_mask` |
| BD-F2 | A missing `d0` / `dj` override exported 0.0 before `calcFMC` (found by the final scoped review) | `ScalarMasks.set`; test `test_missing_date_override_exports_nan_before_and_after_calcfmc` |
| BD-F4 | `fmc` became an override like `d0` / `dj` (sticky, `initialize(fmc=...)`, missing cell exports NaN); the CuPy backend has no override and only derives `fme` from a `fmc` given to `setParams` | Python/Rust `set_override('fmc')`; tests `test_fmc_override_*`, `test_override_routes[fmc-*]` |
| BD-F5 | Negative `d0`/`dj`/`fmc` override cells (documented -1) ask for a calculation; a negative scalar is `None`; array cells of `fmc`/`fme` are NaN until `calcFMC`; the CuPy backend has no such override | `common/fmc_inputs.py`, `foliar_moisture.rs`; tests `test_calculate_sentinel.py`, `test_calculate_cells_match_python` |
| BD-F6 | The fuel mask applies to every input and override (fuel-masked cells are missing everywhere; `fuel_type` exports 0; `dj` 0); the CuPy backend is unchanged | `inputs.apply_fuel_mask`; tests `test_fuel_mask.py` |
| BD-F7 | A NaN in a float fuel grid: Python exported NaN diagnostics (`a b c q bui0 be_max cbh cfl accel`) because its template took the NaN cells of the first array; Rust (and a masked or invalid fuel) gives the zero templates. The template is no longer masked, so both give the zero templates (found by the PYroCell Windows and Linux validation) | `inputs.check_array`; tests `test_a_nan_fuel_cell_is_a_masked_fuel_cell`, `test_python_and_rust_agree_on_a_nan_fuel_cell` |
| BD-F8 | The inverted wind direction (`wd`) of a float32 or narrow-integer input exported at the input precision in Rust (float32, int16) but as float64 / int64 in Python, so the values differed in the last digits (`189.94021606445312` against `189.9402093887329`). Rust now exports `np.result_type(input dtype, int64)` like Python (found by the PYroCell validation) | `rust/core.py` `getParams`; test `test_wind_direction_export_matches_python_in_value_and_dtype` |
| BD-F9 | A `d0` or `fmc` override array with calculate cells (negative values) was exported by Rust in the dtype of the array that was given (`int16`, `int64`, `float32`), so a calculated cell such as an `fmc` of 85.4725 was cut to 85 and `nd` stayed integer; Python exports `float64` there. Rust now exports `float64` for such an override once it has a calculate cell (found by the Copilot review of this PR); an override without calculate cells still keeps the given dtype | `rust/core.py` `getParams`, `_has_calculate`; tests `test_calculate_cells_in_an_integer_or_narrow_override_export_the_calculated_values_like_python`, `test_a_given_d0_with_a_calculated_dj_and_the_reverse_match_python_dtypes` |
| BD-F3 | Fuel dtype / mask / wrap, repeated `runFBP`, stale FMC results, stale injected values, unnormalised updates (five owner-authorised reference changes, D13) | Python reference, `docs/CODEBASE.md` |

## Where to focus next

1. **BD-11 is the main risk.** `rust/_scalar_masks.py` re-implements, by hand, which
   input masks reach which output in each stage. Python is the source of truth, so the
   table can drift whenever a Python equation changes. 159 regression tests pin it
   today. The cleaner long-term fix is for the native grid to return a mask with each
   result, so Python needs no parallel table. Until then, treat any change to a Python
   stage as a change to this table too.
2. **Widen the comparison tool** to the cases it does not cover yet: `setParams`
   injections between stages, explicit `d0` / `dj` overrides with masks, stage orders
   other than canonical, float32 inputs, masked arrays with finite data under the mask,
   `percentile_growth` NaN, non-square and large grids, and threads above 1. Each added
   scenario family should either show no difference or add a row here.
3. **Run the tool before each release** and attach the table to the release notes.
4. **BD-14** tracks the experimental CuPy backend audit.
