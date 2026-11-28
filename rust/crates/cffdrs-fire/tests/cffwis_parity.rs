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
