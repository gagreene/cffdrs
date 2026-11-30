//! Downstream calling conventions published in cffdrs-fire 0.5.0.

use cffdrs_fire::fbp::{run, try_run, try_run_with_options, FbpInput};
use cffdrs_fire::fbp_grid::{FbpGrid, StageError};
use cffdrs_fire::field::Field;
use cffdrs_fire::grid::{run_grid, run_grid_with_options, GridError, GridInput};
use cffdrs_fire::stage::Stage;
use cffdrs_fire::state::CellState;

// ---- legacy input tests ----

#[test]
#[allow(deprecated)]
fn original_field_table_length_and_names_still_work() {
    let fields: [Field; 76] = Field::ALL;
    assert_eq!(fields.len(), Field::COUNT);
    assert_eq!(fields[61], Field::Gcf);
    assert_eq!(fields[67], Field::Isz);
    assert_eq!(Field::Isz as usize, 67);
    assert_eq!(Field::Gcf.name(), "gcf");
    let mut counts = [0; Field::COUNT];
    for stage in Stage::ALL {
        for &field in stage.reads() {
            counts[field as usize] += 1;
        }
    }
    assert_eq!(counts[Field::Hros as usize], 6);
    assert_eq!(Field::from_name("temp"), None);
    assert_eq!(Field::from_name_with_weather("temp"), Some(Field::Temp));
}

#[test]
#[allow(deprecated)]
fn original_scalar_literal_and_assignment_still_work() {
    let mut input = FbpInput {
        fuel_type: 14,
        wx_date: 20_230_615,
        lat: 55.0,
        long: -110.0,
        elevation: 500.0,
        slope_pct: 0.0,
        aspect_deg: 180.0,
        ws: 20.0,
        wd: 270.0,
        ffmc: 90.0,
        bui: 80.0,
        pc: 50.0,
        pdf: 35.0,
        gfl: 0.35,
        gcf: 80.0,
        percentile_growth: 50.0,
        d0_override: None,
        dj_override: None,
        fmc_override: None,
        hros_override: None,
    };
    assert_eq!(FbpInput::new(14, input.wx_date).gcf, 80.0);
    let before = run(&input);
    input.gcf = 60.0;
    let after = try_run(&input).unwrap();
    assert!(after.hros > 0.0 && after.hros < before.hros);
    assert_eq!(CellState::from_input(&input).get(Field::Gcf), 60.0);
    input.gcf = 120.0;
    assert_eq!(try_run(&input).unwrap_err().input_name, "gcf");
    assert_eq!(
        try_run_with_options(&(&input).into())
            .unwrap_err()
            .input_name,
        "gc"
    );
}

#[test]
fn original_grid_literal_still_works() {
    let input = GridInput {
        fuel_type: &[14, 14],
        lat: 55.0.into(),
        long: (-110.0).into(),
        elevation: 500.0.into(),
        slope_pct: 0.0.into(),
        aspect_deg: 180.0.into(),
        pct_conifer: 50.0.into(),
        pct_dead_fir: 35.0.into(),
        grass_fuel_load: 0.35.into(),
        grass_curing: (&[80.0, 60.0]).into(),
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
    let result = run_grid(&input).unwrap();
    assert!(result.hros[1] > 0.0 && result.hros[1] < result.hros[0]);
    let mut grid = FbpGrid::new(&input, &[Field::Hros]).unwrap();
    grid.run_fused(1).unwrap();
    assert_eq!(grid.get(Field::Hros).unwrap(), result.hros);

    let bad = GridInput {
        grass_curing: 120.0.into(),
        ..input
    };
    for error in [
        run_grid(&bad).unwrap_err(),
        FbpGrid::new(&bad, &[Field::Hros]).unwrap_err(),
    ] {
        let GridError::InputRange(error) = error else {
            panic!("expected a curing range error, got {error}");
        };
        assert_eq!(error.input_name, "gcf");
    }
    let StageError::InputRange(error) = grid.set_const(Field::Gc, 120.0).unwrap_err() else {
        panic!("expected a staged curing range error");
    };
    assert_eq!(error.input_name, "gcf");
    let extended = (&bad).into();
    let GridError::InputRange(error) = run_grid_with_options(&extended, 1).unwrap_err() else {
        panic!("expected an extended curing range error");
    };
    assert_eq!(error.input_name, "gc");

    let mut staged = FbpGrid::new(&input, &[Field::FireType]).unwrap();
    staged.plan(&[Stage::CalcHfi], &[]);
    staged.set_const(Field::Hros, 2.0).unwrap();
    staged.run_stage(Stage::CalcHfi, 1).unwrap();
    staged.run_stage(Stage::CalcFireType, 1).unwrap();

    for grass_fuel_load in [(-9999.0).into(), (&[-9999.0, -9999.0]).into()] {
        let hidden = GridInput {
            fuel_type: &[0, 0],
            grass_fuel_load,
            ..input
        };
        let grid = FbpGrid::new(&hidden, &[]).unwrap();
        assert_eq!(grid.get(Field::Gfl).unwrap(), [-9999.0, -9999.0]);
    }

    let mixed = GridInput {
        fuel_type: &[0, 30],
        grass_fuel_load: (&[-9999.0, 200.0]).into(),
        ..input
    };
    let grid = FbpGrid::new(&mixed, &[]).unwrap();
    assert_eq!(grid.get(Field::Gfl).unwrap(), [-9999.0, 100.0]);
}
