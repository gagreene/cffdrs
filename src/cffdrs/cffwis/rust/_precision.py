"""Retain NumPy's dtype promotion at the native array boundary."""

import warnings

import numpy as np

# MaskedArray scalar promotion changed between NumPy releases. Probe the
# actual backend because the package also supports NumPy's legacy mode.
LEGACY_PROMOTION = (np.ma.array([1], dtype="f4") * 0.5).dtype == np.float32


def _ffmc_terms(values, hourly, precise):
    prior, temp, rh, wind, precip = values
    coefficient = 147.2 if hourly and not precise else 250.0 * 59.5 / 101.0
    moisture = coefficient * (101 - prior) / (59.5 + prior)
    rain = precip if hourly else np.ma.where(precip > 0.5, precip - 0.5, precip)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        gain = np.ma.where(
            rain == 0, 0., 42.5 * rain * np.exp(-100 / (251 - moisture)) * (1 - np.exp(-6.93 / rain)),
        )
        difference = moisture - 150
        excess = 0.0015 * difference ** 2 if hourly else 0.0015 * difference * difference
        wet = np.ma.where(moisture > 150, moisture + gain + excess * rain ** 0.5, moisture + gain)
    moisture = np.ma.where(precip > 0, np.ma.clip(wet, 0, 250), moisture)
    exp = np.exp((rh - 100) / 10)
    humidity = (1 - np.exp(-0.115 * rh)) if hourly else (1 - 1 / np.exp(0.115 * rh))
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


def prepare(operation, inputs, values, options, *, check_errors):
    """Build dtype-sensitive operands; Rust computes every final index."""
    weather = inputs.values
    if operation == "daily_bui":
        dmc, dc = weather
        return [dmc, 0.4 * dc, 0.8 * dc, 0.8 * dmc * dc, (0.0114 * dmc) ** 1.7], (True,)
    if operation in ("daily_dc", "startup_dc"):
        if operation == "daily_dc":
            prior, temp, precip, lat = values
            water = 800 / np.exp(prior / 400)
            rainy = precip > 2.8
            water = water + 3.937 * np.ma.where(rainy, 0.83 * precip - 1.27, 0)
        else:
            negative_dc, recharge, precip, temp, lat = values
            water = 800 * np.exp(negative_dc / 400) + recharge * (3.937 * precip)
            prior = np.array(0.)
            rainy = np.array(True)
        temp_term = 0.36 * (temp + 2.8)
        np.seterr(divide="ignore")
        # Grid-precision logarithms can differ by one ULP across libm and
        # NumPy SIMD implementations. The factor of 400 amplifies this where
        # the wet DC and evaporation nearly cancel.
        log_ratio = np.log(800 / water)
        np.seterr(divide="warn")
        evaporation_dtype = np.dtype("f8") if options[1] and weather[-1].ndim else temp_term.dtype
        dry_dtype = np.result_type(prior.dtype, evaporation_dtype)
        precision = (log_ratio.dtype == np.float32, evaporation_dtype.itemsize, dry_dtype.itemsize)
        return [prior, rainy, log_ratio, temp_term, lat], (*options, precision)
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
            drying = 1.894 * (weather[1] + 1.1) * (100 - weather[2])
            precip = weather[3]
            rain = np.ma.where(precip > 1.5, 0.92 * precip - 1.27, 0)
            moisture = previous_moisture + 1000 * rain / (48.77 + wetting * rain)
            moisture = np.ma.clip(moisture, 0, None) - 20
            if check_errors:
                np.log(moisture)
        drying_bytes = 8 if options[1] and weather[-1].ndim else drying.dtype.itemsize
        return [prior, precip, values[-2], drying, moisture], (*options, (moisture.dtype == np.float32, drying_bytes))
    if operation in ("daily_ffmc", "hourly_ffmc"):
        hourly = operation == "hourly_ffmc"
        terms = _ffmc_terms(weather, hourly, hourly and options[0])
        if check_errors:
            drying_rate, wetting_rate = terms[-2:]
            if not hourly:
                10 ** wetting_rate
                10 ** drying_rate
            elif options[0]:
                10 ** (-drying_rate * values[-1])
                10 ** (-wetting_rate * values[-1])
            else:
                np.exp(-2.303 * drying_rate * values[-1])
                np.exp(-2.303 * wetting_rate * values[-1])
        if not hourly:
            for index in (-2, -1):
                rate = terms[index]
                if rate.dtype.itemsize < 8:
                    terms[index] = np.ma.array(rate, mask=np.ma.getmaskarray(10 ** rate))
        base = values if hourly else values[:5]
        return [*base, *terms], (*options, True)
    if operation == "daily_fwi":
        isi, bui = weather
        np.seterr(over="ignore")
        fuel = np.ma.where(bui <= 80, 0.626 * (bui ** 0.809) + 2, 1000 / (25 + 108.64 * np.exp(-0.023 * bui)))
        np.seterr(over="warn")
        return [0.1 * isi * fuel], (True,)
    if operation == "daily_isi":
        wind, ffmc = weather
        moisture = 147.2 * (101 - ffmc) / (59.5 + ffmc)
        factor = np.ma.where(
            (wind > 40) & options[0], 12 * (1 - np.exp(-0.0818 * (wind - 28))), np.exp(0.05039 * wind)
        )
        if check_errors:
            np.exp(-0.1386 * moisture)
            moisture ** 5.31
        return [moisture, factor], (*options, (moisture.dtype.itemsize, factor.dtype.itemsize))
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
    result = np.result_type(*types)
    if operation in ("daily_dc", "daily_dmc", "daily_fwi", "startup_dc"):
        # The 280, 400, 800 and 1000 constants in these wet-weather branches
        # promote half-precision intermediates to at least single precision.
        result = np.promote_types(np.float32, result)
    return result
