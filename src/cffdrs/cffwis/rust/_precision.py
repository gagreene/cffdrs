"""Retain NumPy's dtype promotion at the native array boundary."""

import warnings

import numpy as np

# MaskedArray scalar promotion changed between NumPy releases. Probe the
# actual backend because the package also supports NumPy's legacy mode.
LEGACY_PROMOTION = (np.ma.array([1], dtype="f4") * 0.5).dtype == np.float32


def _ffmc_terms(values, hourly, precise):
    prior, temp, rh, wind, _ = values
    coefficient = 147.2 if hourly and not precise else 250.0 * 59.5 / 101.0
    moisture = coefficient * (101 - prior) / (59.5 + prior)
    humidity = (1 - np.exp(-0.115 * rh)) if hourly else (1 - 1 / np.exp(0.115 * rh))
    exp = np.exp((rh - 100) / 10)
    heat = 0.18 * (21.1 - temp) * humidity
    drying = 0.942 * (rh ** 0.679) + 11 * exp + heat
    wetting = 0.618 * (rh ** 0.753) + 10 * exp + heat
    root = wind ** 0.5 if hourly else np.sqrt(wind)
    rate_factor = 0.0579 if hourly else 0.581
    temperature_factor = np.exp(0.0365 * temp)
    rates = []
    for fraction in (rh / 100, (100 - rh) / 100):
        rate = 0.424 * (1 - fraction ** 1.7) + 0.0694 * root * (1 - fraction ** 8)
        rates.append(rate * rate_factor * temperature_factor)
    return [moisture, drying, wetting, *rates]


def _float_dtype(value):
    # Empty arrays query the installed ufunc promotion without touching cells.
    return (np.ma.array([], dtype=value.dtype) * 0.5).dtype


def prepare(operation, inputs, values, options):
    """Build dtype-sensitive operands; Rust computes every final index."""
    weather = inputs.values
    if operation == "daily_dmc":
        prior = weather[0]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            previous_moisture = 20 + 280 / np.exp(0.023 * prior)
            log_dmc = values[-1]
            wetting = np.ma.where(
                prior <= 33, 100 / (0.5 + 0.3 * prior),
                np.ma.where(prior <= 65, 14 - 1.3 * log_dmc, 6.2 * log_dmc - 17.2),
            )
        return [*values[:-1], previous_moisture, wetting], (*options, True)
    if operation in ("daily_ffmc", "hourly_ffmc"):
        hourly = operation == "hourly_ffmc"
        terms = _ffmc_terms(weather, hourly, hourly and options[0])
        base = values if hourly else values[:-1]
        return [*base, *terms], (*options, True)
    if operation == "daily_isi":
        wind, ffmc = weather
        moisture = 147.2 * (101 - ffmc) / (59.5 + ffmc)
        factor = np.ma.where(
            (wind > 40) & options[0], 12 * (1 - np.exp(-0.0818 * (wind - 28))), np.exp(0.05039 * wind)
        )
        return [moisture, factor], (*options, True)
    return values, options


def result_dtype(operation, inputs):
    """DMC's in-place drying increment retains its wet-phase output dtype."""
    values = inputs.values
    if operation in ("daily_isi", "diurnal_ffmc_lawson"):
        return np.float64
    if operation == "daily_dmc":
        values = (values[0], values[3])
    elif operation in ("daily_dc", "startup_dc"):
        if inputs.options[1] and values[-1].ndim:
            return np.float64
        values = values[:-1]
    types = [_float_dtype(value) for value in values]
    if operation == "hourly_ffmc":
        step = np.asanyarray(inputs.options[0])
        if step.ndim:
            types.append(step.dtype)
    return np.result_type(*types)
