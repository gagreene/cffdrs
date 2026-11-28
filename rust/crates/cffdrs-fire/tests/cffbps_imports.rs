use cffdrs_fire::{cffbps, fbp, fbp_grid, field, fuel, grid, percentile, stage, state};

// ---- helpers ----

trait SameType {}
impl<T> SameType for (T, T) {}
fn assert_same_type(_: impl SameType) {}

// ---- Public FBP imports ----

#[test]
fn canonical_and_legacy_fbp_imports_share_types_and_outputs() {
    let mut input = cffbps::fbp::FbpInput::new(1, 20_260_715);
    input.ffmc = 85.0;
    let legacy_input: fbp::FbpInput = input.clone();

    let canonical: fbp::FbpResult = cffbps::fbp::run(&input);
    let legacy: cffbps::fbp::FbpResult = fbp::run(&legacy_input);
    assert_eq!(
        canonical
            .named_values()
            .map(|(name, value)| (name, value.to_bits())),
        legacy
            .named_values()
            .map(|(name, value)| (name, value.to_bits()))
    );
}

#[test]
fn remaining_legacy_modules_share_public_definitions() {
    let _: Option<fbp_grid::FbpGrid> = None::<cffbps::fbp_grid::FbpGrid>;
    let _: field::Field = cffbps::field::Field::Ffmc;
    let _: fuel::FuelType = cffbps::fuel::FuelType::C1;
    let _: Option<grid::GridInput<'_>> = None::<cffbps::grid::GridInput<'_>>;
    let _: stage::Stage = cffbps::stage::Stage::InvertWindAspect;
    let _: Option<state::CellState> = None::<cffbps::state::CellState>;

    assert_same_type((
        cffbps::percentile::percentile_ros,
        percentile::percentile_ros,
    ));
}
