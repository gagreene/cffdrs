use cffdrs_fire::cffwis::*;
use serde_json::Value;

const SCALAR: &str =
    include_str!("../../../../tests/cffwis/data/golden_outputs/rust_fwi_scalar.json");

const FFMC: &[&str] = &["dailyFFMC", "hourlyFFMC"];
const INDICES: &[&str] = &["dailyBUI", "dailyDSR", "dailyFWI", "dailyISI"];
const LAWSON: &[&str] = &["diurnalFFMC_lawson"];
const MOISTURE: &[&str] = &["dailyDC", "dailyDMC", "startupDC"];

// ---- helpers ----

fn check(row: &Value, previous: Option<f64>) -> f64 {
    let args = &row["args"];
    let float = |i: usize| decode(&args[i]);
    let flag = |i: usize| args[i].as_bool().unwrap();
    let int = |i: usize| u8::try_from(args[i].as_u64().unwrap()).unwrap();
    let calendar = |i| DayLength {
        month: Month::try_from(int(i)).unwrap(),
        latitude_deg: float(i + 1),
        adjustment: if flag(i + 2) {
            DayLengthAdjustment::LatitudeAdjusted
        } else {
            DayLengthAdjustment::CanadianStandard
        },
    };
    let weather = || FfmcWeather {
        temperature_c: float(1),
        relative_humidity_pct: float(2),
        wind_kmh: float(3),
        precipitation_mm: float(4),
    };
    let value = match row["function"].as_str().unwrap() {
        "dailyBUI" => daily_bui(float(0), float(1)),
        "dailyDC" => daily_dc(float(0), float(1), float(2), calendar(3)),
        "dailyDMC" => daily_dmc(float(0), float(1), float(2), float(3), calendar(4)),
        "dailyDSR" => daily_dsr(float(0)),
        "dailyFFMC" => daily_ffmc(float(0), weather()),
        "dailyFWI" => daily_fwi(float(0), float(1)),
        "dailyISI" => daily_isi(
            float(0),
            float(1),
            if flag(2) {
                IsiWind::FbpModified
            } else {
                IsiWind::Standard
            },
        ),
        "diurnalFFMC_lawson" => {
            diurnal_ffmc_lawson(float(0), float(1), LawsonTime::new(int(2), int(3)).unwrap())
        }
        "hourlyFFMC" => hourly_ffmc(
            previous.unwrap_or_else(|| float(0)),
            weather(),
            HourlyFfmcOptions {
                time_step_hours: float(5),
                mode: if flag(6) {
                    HourlyFfmcMode::Precise
                } else {
                    HourlyFfmcMode::Original
                },
            },
        ),
        "startupDC" => startup_dc(
            StartupDcInput {
                fall_dc: float(0),
                fall_moisture_pct: float(1),
                spring_moisture_pct: float(2),
                overwinter_precipitation_mm: float(3),
                temperature_c: float(4),
            },
            calendar(5),
        ),
        other => panic!("unrecognized {other}"),
    };
    let expected = decode(&row["expected"]);
    let matches = if expected.is_nan() {
        value.is_nan()
    } else if expected.is_infinite() {
        value == expected
    } else {
        (value - expected).abs() <= 1e-10 + 1e-9 * expected.abs()
    };
    assert!(
        matches,
        "{}: got {value:?}, expected {expected:?}",
        row["id"]
    );
    value
}

fn decode(value: &Value) -> f64 {
    let bits = value.as_str().unwrap();
    assert_eq!(bits.len(), 16);
    f64::from_bits(u64::from_str_radix(bits, 16).unwrap())
}

fn group(names: &[&str]) {
    let fixture: Value = serde_json::from_str(SCALAR).unwrap();
    let mut sequence = None;
    for &name in names {
        let mut count = 0;
        for row in fixture["cases"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|r| r["function"] == name)
        {
            if row["id"]
                .as_str()
                .unwrap()
                .starts_with("hourlyFFMC-sequence-")
            {
                sequence = Some(check(row, sequence));
            } else {
                check(row, None);
            }
            count += 1;
        }
        assert!(count > 0, "missing {name} cases");
    }
}

// ---- Scalar parity and validated inputs ----

#[test]
#[ignore = "requires a local 10,000-case Python oracle"]
fn differential() {
    let path = std::env::var_os("CFFDRS_FWI_ORACLE").map_or_else(
        || {
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../target/cffwis-python-reference-20261128.json")
        },
        std::path::PathBuf::from,
    );
    let fixture: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    assert!(fixture["cases"].as_array().unwrap().len() >= 10000);
    for row in fixture["cases"].as_array().unwrap() {
        check(row, None);
    }
}

#[test]
fn ffmc() {
    group(FFMC);
}

#[test]
fn ffmc_respects_equilibrium_endpoints() {
    let weather = FfmcWeather {
        temperature_c: 20.,
        relative_humidity_pct: 50.,
        wind_kmh: 10.,
        precipitation_mm: 0.,
    };
    let terms = FfmcTerms {
        rain_adjusted_moisture: 14.,
        drying_equilibrium: 14.,
        wetting_equilibrium: 16.,
        drying_rate: 1.,
        wetting_rate: 1.,
    };
    let options = HourlyFfmcOptions {
        time_step_hours: 1.,
        mode: HourlyFfmcMode::Precise,
    };
    let wet = 16. - (16. - 14.) * 0.1;
    let expected = 59.5 * (250. - wet) / (250. * 59.5 / 101. + wet);
    assert!((hourly_ffmc_with_terms(88., weather, options, terms) - expected).abs() < 1e-12);
    let equilibrium_code = 59.5 * (250. - 14.) / (250. * 59.5 / 101. + 14.);
    assert!((daily_ffmc_with_terms(88., weather, terms) - equilibrium_code).abs() < 1e-12);
    // At either endpoint the equilibrium branch bypasses undefined rate and time-step terms.
    for (drying, wetting) in [(16., 14.), (14., 12.)] {
        let endpoint = FfmcTerms {
            drying_equilibrium: drying,
            wetting_equilibrium: wetting,
            drying_rate: f64::NAN,
            wetting_rate: f64::NAN,
            ..terms
        };
        let missing_step = HourlyFfmcOptions {
            time_step_hours: f64::NAN,
            ..options
        };
        assert!((daily_ffmc_with_terms(88., weather, endpoint) - equilibrium_code).abs() < 1e-12);
        assert!(
            (hourly_ffmc_with_terms(88., weather, missing_step, endpoint) - equilibrium_code).abs()
                < 1e-12
        );
    }
}

#[test]
fn ffmc_with_precomputed_terms_masks_invalid_humidity() {
    let terms = FfmcTerms {
        rain_adjusted_moisture: 14.,
        drying_equilibrium: 15.,
        wetting_equilibrium: 13.,
        drying_rate: 0.5,
        wetting_rate: 0.5,
    };
    for humidity in [-1., f64::INFINITY] {
        let weather = FfmcWeather {
            temperature_c: 20.,
            relative_humidity_pct: humidity,
            wind_kmh: 10.,
            precipitation_mm: 0.,
        };
        assert!(daily_ffmc_with_terms(88., weather, terms).is_nan());
        assert!(hourly_ffmc_with_terms(88., weather, HourlyFfmcOptions::default(), terms).is_nan());
    }
}

#[test]
fn fixture_ids_and_groups() {
    let fixture: Value = serde_json::from_str(SCALAR).unwrap();
    let mut ids = std::collections::HashSet::new();
    for row in fixture["cases"].as_array().unwrap() {
        let id = row["id"].as_str().unwrap();
        let function = row["function"].as_str().unwrap();
        assert!(ids.insert(id), "duplicate fixture ID {id}");
        assert_eq!(
            [FFMC, INDICES, LAWSON, MOISTURE]
                .iter()
                .filter(|group| group.contains(&function))
                .count(),
            1,
            "fixture {id} must belong to exactly one test group"
        );
    }
}

#[test]
fn grid_precision_indices() {
    // NumPy casts the wind and moisture grids independently.
    for (moisture, wind, expected) in [
        (2, 2, 33.757_122_912_097_174),
        (2, 4, 33.752_704_832_443_71),
        (4, 2, 33.765_290_308_753_634),
        (4, 4, 33.760_871_160_164_015),
        (8, 8, 33.760_868_313_575_83),
    ] {
        let actual = daily_isi_with_grid_precision(3.234, 2.765, moisture, wind);
        assert!(
            (actual - expected).abs() < 1e-10,
            "widths {moisture}/{wind}: {actual}"
        );
    }
    assert!(daily_isi_with_grid_precision(100., 2., 2, 4).is_nan());
    assert_eq!(daily_isi_with_grid_precision(3., -1., 2, 2), 0.);
    assert!(daily_bui_with_factors(0., f64::NAN, 0., 0., 0.).is_nan());
    // At equality the first branch uses the grid-rounded numerator.
    assert_eq!(daily_bui_with_factors(20., 20., 40., 800.5, 0.), 20.0125);
    assert_eq!(daily_fwi_from_intensity(1.), 1.);
    assert!(daily_fwi_from_intensity(f64::INFINITY).is_nan());
}

#[test]
fn grid_precision_moisture_codes() {
    let july = DayLength::new(Month::July);
    // Expected intermediate-rounding results calculated with NumPy float16, float32, and float64.
    for (width, wet_dc, dry_dc, wet_dmc, dry_dmc) in [
        (
            2,
            301.547_851_562_5,
            104.6875,
            155.940_124_511_718_75,
            49.342_273_437_5,
        ),
        (
            4,
            301.548_243_999_481_2,
            104.717_453_002_929_69,
            155.940_705_418_586_73,
            49.342_854_344_367_98,
        ),
        (
            8,
            301.548_255,
            104.717_455,
            155.940_708_244_844_76,
            49.342_854_4,
        ),
    ] {
        let single = width < 8;
        for (wet, dc, rain, dmc) in [(false, dry_dc, 1.5, dry_dmc), (true, wet_dc, 3., wet_dmc)] {
            let actual_dc = dc_from_log_ratio(
                97.678,
                wet,
                0.736_272,
                7.678_91,
                july,
                (single, width, width),
            );
            let actual_dmc = dmc_from_moisture(47.812, rain, july, 1234.56, 8., single, width);
            assert!(
                (actual_dc - dc).abs() < 1e-10,
                "DC width {width}, wet {wet}: {actual_dc}"
            );
            assert!(
                (actual_dmc - dmc).abs() < 1e-10,
                "DMC width {width}, wet {wet}: {actual_dmc}"
            );
        }
    }
    let missing_latitude = DayLength {
        latitude_deg: f64::NAN,
        ..july
    };
    assert!(startup_dc_with_recharge(-100., 0.5, 10., 20., missing_latitude).is_nan());
    assert!(startup_dc_with_recharge(f64::NEG_INFINITY, 0.5, 10., 20., july).is_nan());
    assert!(dc_from_log_ratio(10., true, f64::INFINITY, 0., july, (false, 8, 8)).is_nan());
    for (previous, rain, moisture) in [
        (10., f64::NAN, 8.),
        (f64::NAN, 3., 8.),
        (f64::INFINITY, 3., 8.),
        (10., 3., 0.),
    ] {
        assert!(dmc_from_moisture(previous, rain, july, 0., moisture, false, 8).is_nan());
    }
}

#[test]
fn indices() {
    group(INDICES);
    assert_eq!(daily_bui(0., 0.), 0.);
    assert_eq!(daily_dsr(0.), 0.);
    assert_eq!(daily_fwi(5., 0.), 1.);
    for (bits, finite) in [("4059400000000000", true), ("4059400000000001", false)] {
        let ffmc = decode(&Value::from(bits));
        assert_eq!(ffmc.to_bits(), u64::from_str_radix(bits, 16).unwrap());
        assert_eq!(
            daily_isi(20., ffmc, IsiWind::Standard).is_finite(),
            finite,
            "dailyISI-{bits}"
        );
    }
}

#[test]
fn input_errors_report_the_value_and_range() {
    for (error, message) in [
        (InputError::MonthOutOfRange(13), "month 13 outside 1..=12"),
        (InputError::InvalidLawsonHour(24), "hour 24 outside 0..=23"),
        (
            InputError::InvalidLawsonMinute(60),
            "minute 60 outside 0..=59",
        ),
    ] {
        assert_eq!(error.to_string(), message);
    }
}

#[test]
fn lawson() {
    group(LAWSON);
    assert_eq!(
        LawsonTime::new(24, 0).unwrap_err(),
        InputError::InvalidLawsonHour(24)
    );
    assert_eq!(
        LawsonTime::new(23, 60).unwrap_err(),
        InputError::InvalidLawsonMinute(60)
    );
    for (minute, expected) in [(10, 72.25), (40, 69.4)] {
        assert!(
            (diurnal_ffmc_lawson(85., 70., LawsonTime::new(7, minute).unwrap()) - expected).abs()
                < 1e-10
        );
    }
}

#[test]
fn moisture() {
    group(MOISTURE);
    for month in [0, 13] {
        assert_eq!(
            Month::try_from(month).unwrap_err(),
            InputError::MonthOutOfRange(month)
        );
    }
    let day = DayLength::new(Month::July);
    assert_eq!(day.latitude_deg, 49.);
    assert_eq!(day.adjustment, DayLengthAdjustment::CanadianStandard);
}
