use cffdrs_fire::cffbps::fbp::{
    run_with_options as run, try_run_with_options as try_run, FbpInputWithOptions,
};
use cffdrs_fire::cffbps::fbp_grid::FbpGrid;
use cffdrs_fire::cffbps::field::Field;
use cffdrs_fire::cffbps::fuel::FuelType;
use cffdrs_fire::cffbps::grid::{
    run_grid_fields_with_options, run_grid_with_options, GridInputWithOptions, NonModeled, PerCell,
};
use cffdrs_fire::cffbps::stage::Stage;
use cffdrs_fire::cffbps::state::CellState;

// ---- helpers ----
fn wheat_cell(fuel: i32) -> FbpInputWithOptions {
    let mut cell = FbpInputWithOptions::new(fuel, 20_230_701);
    cell.ws = 20.0;
    cell.wd = 270.0;
    cell.slope_pct = 40.0;
    cell.aspect_deg = 180.0;
    cell.temp = Some(30.0);
    cell.rh = Some(20.0);
    cell
}

fn wheat_grid(fuel_type: &[i32]) -> GridInputWithOptions<'_> {
    GridInputWithOptions {
        fuel_type,
        lat: 55.0.into(),
        long: (-110.0).into(),
        elevation: 500.0.into(),
        slope_pct: 40.0.into(),
        aspect_deg: 180.0.into(),
        pct_conifer: 50.0.into(),
        pct_dead_fir: 35.0.into(),
        grass_fuel_load: None,
        grass_curing: None,
        temp: Some(30.0.into()),
        rh: Some(20.0.into()),
        cheney_mf_override: None,
        ws: 20.0.into(),
        wd: 270.0.into(),
        ffmc: 90.0.into(),
        bui: 80.0.into(),
        wx_date: 20_230_701,
        percentile_growth: 50.0,
        d0: None,
        dj: None,
        fmc: None,
    }
}

// ---- grid tests ----

#[test]
fn wheat_fuel_change_retains_the_remaining_stages_inputs() {
    let input = wheat_grid(&[2]);
    let mut grid = FbpGrid::new_with_options(&input, &[Field::FireType]).unwrap();
    grid.plan(&[Stage::CalcHfi, Stage::CalcFireType], &[]);
    grid.set_const(Field::Hros, 2.0).unwrap();
    grid.run_stage(Stage::CalcHfi, 1).unwrap();
    grid.set_fuel(&[30]).unwrap();
    grid.run_stage(Stage::CalcFireType, 1).unwrap();
    assert_eq!(grid.get(Field::FireType).unwrap(), [1.0]);
}
#[test]
fn wheat_grid_convenience_and_selected_output_use_the_same_rates() {
    let codes: Vec<_> = [2, 14, 30, 31, 32, 19, 20, 29].repeat(600);
    let input = wheat_grid(&codes);
    let serial = run_grid_with_options(&input, 1).unwrap();
    let threaded = run_grid_with_options(&input, 2).unwrap();
    let fields = run_grid_fields_with_options(&input, &[Field::Hfi], 2, NonModeled::Nan).unwrap();
    let mut owned = FbpGrid::new_with_options(&input, &[Field::Hfi]).unwrap();
    owned.run_fused(2).unwrap();
    let owned_hfi = owned.get(Field::Hfi).unwrap();
    for (index, code) in codes.into_iter().enumerate() {
        assert_eq!(serial.hfi[index].to_bits(), threaded.hfi[index].to_bits());
        assert_eq!(
            serial.hfi[index].to_bits(),
            fields.get(Field::Hfi).unwrap()[index].to_bits()
        );
        if (30..=32).contains(&code) {
            assert_eq!(serial.hfi[index].to_bits(), owned_hfi[index].to_bits());
        }
    }
    assert!(serial.hfi[7].is_nan());
}

#[test]
fn wheat_grid_rechecks_and_applies_fuel_and_weather_as_a_batch() {
    let mut input = wheat_grid(&[0, 14, 32]);
    input.ws = PerCell::Cells(&[f64::INFINITY, 20.0, 20.0]);
    let mut grid = FbpGrid::new_with_options(&input, &[Field::Hfi, Field::Sfc]).unwrap();
    assert!(grid.set_fuel(&[30, 14, 32]).is_err());
    grid.apply_inputs(Some(&[30, 14, 32]), &[(Field::Ws, Some(20.0.into()))])
        .unwrap();
    grid.run_fused(2).unwrap();
    assert_eq!(grid.get(Field::Sfc).unwrap(), [0.53, 0.35, 0.32]);
    let before = grid.get(Field::Hfi).unwrap();
    assert!(grid
        .apply_inputs(
            Some(&[31, 14, 32]),
            &[(Field::Temp, Some((&[30.0]).into()))]
        )
        .is_err());
    assert_eq!(grid.get(Field::Hfi).unwrap(), before);
    grid.reset();
    grid.plan(&Stage::ALL, &[Field::Bros]);
    grid.run_planned(1).unwrap();
    assert_eq!(grid.get(Field::Hfi).unwrap(), before);
    assert!(grid.get(Field::Bros).unwrap()[0] > 0.0);
}

#[test]
fn wheat_grid_clears_stored_spread_only_in_transitioning_cells() {
    for constant in [false, true] {
        let input = wheat_grid(&[6, 30, 31]);
        let mut grid = FbpGrid::new_with_options(&input, &[Field::Sros, Field::Cros]).unwrap();
        for field in [Field::Sros, Field::Cros] {
            if constant {
                grid.set_const(field, 10.0).unwrap();
            } else {
                grid.set(field, &[10.0, 12.0, 15.0]).unwrap();
            }
        }
        // A bad companion input must not change the fuel or the retained spread.
        let new_codes = [30, 14, 32];
        assert!(grid
            .apply_inputs(Some(&new_codes), &[(Field::Ws, Some((-1.0).into()))])
            .is_err());
        assert_eq!(grid.get(Field::FuelType).unwrap(), [6.0, 30.0, 31.0]);
        assert_eq!(
            grid.get(Field::Cros).unwrap()[0].to_bits(),
            10.0_f64.to_bits()
        );

        grid.set_fuel(&new_codes).unwrap();
        let retained = if constant { 10.0 } else { 15.0 };
        for field in [Field::Sros, Field::Cros] {
            assert_eq!(grid.get(field).unwrap(), [0.0, 0.0, retained]);
        }
    }
}

// ---- scalar tests ----
#[test]
fn wheat_codes_defaults_and_standalone_fuel_change() {
    for code in [30, 31, 32] {
        let fuel = FuelType::from_code(code);
        assert_eq!(fuel.code(), code);
        assert!(fuel.is_modeled() && fuel.is_wheat() && fuel.is_open() && fuel.is_non_crowning());
    }
    assert!(!FuelType::from_code(29).is_modeled());
    let mut input = wheat_cell(30);
    let default = try_run(&input).unwrap();
    assert_eq!(default.sfc.to_bits(), 0.53_f64.to_bits());
    input.gc = Some(f64::NAN);
    assert!(run(&input).hros.is_nan());
    input.gc = Some(80.0);
    input.gfl = Some(0.35);
    let supplied = run(&input);
    assert!(supplied.hros < default.hros);
    assert_eq!(supplied.sfc.to_bits(), 0.35_f64.to_bits());
    let mut input = wheat_cell(14);
    let mut state = CellState::from_input_with_options(&input);
    state.set(Field::FuelType, 30.0);
    state.apply(Stage::CalcSfc);
    assert_eq!(state.get(Field::Sfc).to_bits(), 0.35_f64.to_bits());
    input.fuel_type = 30;
    assert_eq!(run(&input).sfc.to_bits(), 0.53_f64.to_bits());
}

#[test]
fn wheat_scalar_stage_clears_spread_when_the_fuel_changes_model_family() {
    for (old, new, field, stage) in [
        (6, 30, Field::Cros, Stage::CalcC6Cros),
        (30, 14, Field::Sros, Stage::CalcRos),
    ] {
        let mut state = CellState::from_input_with_options(&wheat_cell(old));
        state.set(Field::Sros, 20.0);
        state.set(Field::Cros, 30.0);
        state.set(Field::FuelType, f64::from(new));
        state.apply(stage);
        assert_eq!(state.get(field).to_bits(), field.template_value().to_bits());
    }
}

#[test]
fn wheat_scalar_and_staged_match_source_fixture() {
    let oracle: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../tests/cffbps/data/golden/conpyro_wheat_snapshot.json"
    ))
    .unwrap();
    for row in oracle["cases"].as_array().unwrap() {
        let numeric = |name: &str| row[name].as_f64().unwrap_or(f64::NAN);
        let fuel = i32::try_from(row["fuel"].as_i64().unwrap()).unwrap();
        let mut cell = wheat_cell(fuel);
        cell.ws = numeric("ws");
        cell.wd = numeric("wd");
        cell.slope_pct = numeric("slope");
        cell.aspect_deg = numeric("aspect");
        cell.temp = None;
        cell.rh = None;
        cell.cheney_mf_override = Some(numeric("mf"));
        cell.gc = Some(numeric("gcf"));
        let actual = run(&cell);
        let mut state = CellState::from_input_with_options(&cell);
        for stage in Stage::ALL {
            state.apply(stage);
        }
        for (index, (field, value)) in [
            (Field::Wsv, actual.wsv),
            (Field::Raz, actual.raz),
            (Field::Hros, actual.hros),
            (Field::Bros, actual.bros),
            (Field::Hfi, actual.hfi),
        ]
        .into_iter()
        .enumerate()
        {
            let expected = row["expected"][index].as_f64().unwrap_or(f64::NAN);
            assert_eq!(
                state.get(field).to_bits(),
                value.to_bits(),
                "{fuel} {field:?}"
            );
            if expected.is_nan() {
                assert!(value.is_nan(), "{fuel} {field:?}");
            } else if field == Field::Raz {
                assert!(((value - expected + 180.0).rem_euclid(360.0) - 180.0).abs() < 1e-10);
            } else {
                assert!(
                    (value - expected).abs() <= 1e-10 * (1.0 + expected.abs()),
                    "{fuel} {field:?}: {value} != {expected}"
                );
            }
        }
    }
}

#[test]
fn wheat_zero_load_gates_injected_head_on_both_scalar_paths() {
    let mut cell = wheat_cell(31);
    cell.gfl = Some(0.0);
    cell.hros_override = Some(50.0);
    let result = run(&cell);
    assert_eq!(result.hros.to_bits(), 0.0_f64.to_bits());
    assert_eq!(result.hfi.to_bits(), 0.0_f64.to_bits());
    let mut state = CellState::from_input_with_options(&cell);
    state.apply(Stage::CalcIsiRsiBe);
    state.apply(Stage::CalcRos);
    state.set(Field::Hros, 50.0);
    assert_eq!(state.get(Field::Hros).to_bits(), 0.0_f64.to_bits());
}
