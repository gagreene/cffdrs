//! `FbpInput::new`: the Python `initialize` defaults, with the environment
//! inputs left missing (NaN) so that forgetting one propagates instead of
//! silently defaulting.

use cffdrs_fire::fbp::{run, try_run, FbpInput, FbpInputWithOptions};
use cffdrs_fire::field::Field;

// ---- input defaults tests ----

#[test]
fn new_has_the_python_initialize_defaults() {
    let input = FbpInput::new(2, 20_230_615);
    assert_eq!(input.fuel_type, 2);
    assert_eq!(input.wx_date, 20_230_615);
    assert_eq!(input.pc, 50.0);
    assert_eq!(input.pdf, 35.0);
    assert_eq!(input.gfl, 0.35);
    assert_eq!(input.gc(), 80.0);
    assert_eq!(input.percentile_growth, 50.0);
    assert_eq!(input.d0_override, None);
    assert_eq!(input.dj_override, None);
    assert_eq!(input.fmc_override, None);
    assert_eq!(input.hros_override, None);
    for (name, v) in [
        ("lat", input.lat),
        ("long", input.long),
        ("elevation", input.elevation),
        ("slope_pct", input.slope_pct),
        ("aspect_deg", input.aspect_deg),
        ("ws", input.ws),
        ("wd", input.wd),
        ("ffmc", input.ffmc),
        ("bui", input.bui),
    ] {
        assert!(v.is_nan(), "{name} should start missing (NaN), got {v}");
    }
}

#[test]
fn optional_input_uses_fuel_specific_defaults() {
    let input = FbpInputWithOptions::new(30, 20_230_615);
    assert_eq!(input.gfl, None);
    assert_eq!(input.gc, None);
}

#[test]
fn unset_environment_propagates_as_missing_spread() {
    let result = run(&FbpInput::new(2, 20_230_615));
    assert!(result.hros.is_nan());
}

#[test]
#[allow(deprecated)]
fn old_curing_field_and_typed_name_are_compatible() {
    use Field::Gcf;

    let mut input = FbpInput::new(14, 20_230_615);
    input.lat = 55.0;
    input.long = -110.0;
    input.elevation = 500.0;
    input.slope_pct = 20.0;
    input.aspect_deg = 180.0;
    input.ws = 20.0;
    input.wd = 270.0;
    input.ffmc = 90.0;
    input.bui = 80.0;
    input.gcf = 60.0;
    let previous = try_run(&input).unwrap().hros;
    input.gcf = 80.0;
    input.set_gc(60.0);
    assert_eq!(input.gc(), 60.0);
    assert_eq!(try_run(&input).unwrap().hros, previous);
    assert_eq!(Field::Gcf, Field::Gc);
    assert!(matches!(Field::Gc, Gcf));
    assert!(!matches!(Field::Ffmc, Gcf));
    assert_eq!(Field::from_name("gcf"), Some(Field::Gc));
    assert_eq!(Field::Gc.canonical_name(), "gc");
}
