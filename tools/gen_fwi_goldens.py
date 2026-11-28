"""Generate binary64 scalar reference cases and exact Lawson lookup tables."""
import argparse
import json
import math
import random
import struct
import warnings
from pathlib import Path

from cffdrs.cffwis.python import core
from cffdrs.cffwis.python import diurnal_ffmc_lawson as tables

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / 'tests/cffwis/data/golden_outputs'
DEFAULTS = {
    'dailyBUI': [40., 100.],
    'dailyDC': [100., 20., 0., 7, 49., False],
    'dailyDMC': [33., 20., 50., 0., 7, 49., False],
    'dailyDSR': [10.],
    'dailyFFMC': [85., 20., 50., 10., 0.],
    'dailyFWI': [5., 80.],
    'dailyISI': [20., 85., False],
    'diurnalFFMC_lawson': [85., 70., 7, 10],
    'hourlyFFMC': [85., 20., 50., 10., 0., 1., False],
    'startupDC': [100., 20., 25., 100., 20., 7, 49., False],
}


def _bits(value):
    return struct.pack('>d', value).hex()


def _neighbors(value):
    return (math.nextafter(value, -math.inf), value, math.nextafter(value, math.inf))


def _random_cases():
    rng = random.Random(20261128)
    for i in range(1000):
        ffmc, temp, rh, wind, rain = [rng.uniform(*r) for r in
                                      [(20, 101), (-25, 40), (0, 100), (0, 100), (0, 20)]]
        dc, dmc = rng.uniform(0, 800), rng.uniform(0, 180)
        calendar = [rng.randint(1, 12), rng.uniform(-90, 90), bool(i % 2)]
        weather = [ffmc, temp, rh, wind, rain]
        inputs = [[dmc, dc], [dc, temp, rain, *calendar], [dmc, temp, rh, rain, *calendar],
                  [rng.uniform(0, 100)], weather, [rng.uniform(0, 70), dmc],
                  [wind, ffmc, bool(i % 2)], [ffmc, rh, rng.randrange(24), rng.randrange(60)],
                  [*weather, rng.uniform(0, 2), bool(i % 2)],
                  [dc, rng.uniform(1, 50), rng.uniform(1, 60), rain, temp, *calendar]]
        for name, args in zip(DEFAULTS, inputs, strict=True):
            yield name, str(i), args


def _targeted_cases():
    for name, args in DEFAULTS.items():
        yield name, 'default', args
        for j, value in enumerate(args):
            if type(value) is float:
                for label, edge in [('missing', math.nan), ('negative', -1.),
                                    ('positive-infinity', math.inf), ('negative-infinity', -math.inf)]:
                    yield name, f'{label}-{j}', [*args[:j], edge, *args[j + 1:]]
    # Masked intermediate arithmetic can overflow before clipping or branch selection.
    regressions = {
        'dailyBUI': [[40., 1e308], [1e308, 100.]],
        'dailyDC': [[dc, 20., rain, 7, 49., False] for dc, rain in [(-1e25, 3.), (100., 1e308), (math.inf, 3.)]],
        'dailyDMC': [[dmc, 20., 50., 3., 7, 49., False]
                     for dmc in [-5 / 3, -1e5, -math.inf, math.inf]],
        'dailyFFMC': [[85., 20., 50., 10., rain] for rain in [1e-320, 1.54e-307, 1.55e-307,
                                                          *_neighbors(6.93 * float.fromhex('0x1p-1022'))]] + [[85., 200., 50., 10., 0.],
                      [85., 20., 50., 1e25, 0.], [85., math.inf, 1e25, 10., 0.]],
        'dailyFWI': [[-5., -math.inf]],
        'dailyISI': [[20., ffmc, False] for ffmc in [-1e308, 1e308]],
        'hourlyFFMC': [[85., 20., 50., 10., 1e-320, 1., mode] for mode in [False, True]]
                      + [[88., 20., 50., math.nan, 0., 1., False]],
        'startupDC': [
            *([dc, 20., 10., 100., 20., 7, 49., False] for dc in [283350., 283359., 284000., 297000.]),
            [100., 1e-308, 1., 0., 20., 7, 49., False],
            [100., 2e-307, 11., 1e-307, 20., 7, 49., False],
        ],
    }
    for name, inputs in regressions.items():
        for i, args in enumerate(inputs):
            yield name, f'masked-intermediate-{i}', args
    for args in [[0., 0.], *([x, 100.] for x in _neighbors(40.)), [10., 100.], [60., 100.],
                 [-4., -10.], [-1., 2.5]]:
        yield 'dailyBUI', repr(args), args
    for x in [0., -0., -1., math.inf, -math.inf]:
        yield 'dailyDSR', repr(x), [x]
    for bui in [0., *_neighbors(80.)]:
        for isi in _neighbors(5.):
            yield 'dailyFWI', f'{isi}-{bui}', [isi, bui]
    for ffmc in [85., *_neighbors(101.)]:
        for wind in [20., *_neighbors(40.)]:
            for mode in [False, True]:
                yield 'dailyISI', f'{wind}-{ffmc}-{mode}', [wind, ffmc, mode]
    for name, month_i in [('dailyDC', 3), ('dailyDMC', 4), ('startupDC', 5)]:
        args = DEFAULTS[name]
        for month in range(1, 13):
            for lat in [-95., *[x for b in [-30., -20., -10., 10., 20., 30.] for x in _neighbors(b)], 95.]:
                for mode in [False, True]:
                    yield name, f'{month}-{lat}-{mode}', [*args[:month_i], month, lat, mode]
    for rain in _neighbors(2.8):
        yield 'dailyDC', repr(rain), [100., 20., rain, 7, 49., False]
    for rain in _neighbors(1.5):
        for previous in [*_neighbors(33.), *_neighbors(65.)]:
            for temp in _neighbors(-1.1):
                yield 'dailyDMC', f'{rain}-{previous}-{temp}', [previous, temp, 50., rain, 7, 49., False]
    for fall, spring in [(20., 10.), (20., 20.), (20., 30.), (0., 20.), (0., 0.)]:
        yield 'startupDC', f'{fall}-{spring}', [100., fall, spring, 100., 20., 7, 49., True]
    for name in ['dailyFFMC', 'hourlyFFMC']:
        for prev in [0., 101., 88., 85., *_neighbors(59.5 * 100 / (250 * 59.5 / 101 + 150))]:
            for rain in [0., *_neighbors(0.5), 80.]:
                for rh in [0., 50., 100.]:
                    weather = [prev, 20., rh, 0., rain]
                    yield name, repr(weather), weather + DEFAULTS[name][5:]
    for prev in [85., 88.]:
        for step in [0., 0.25, 1., 2., math.nan]:
            for mode in [False, True]:
                yield 'hourlyFFMC', f'{prev}-{step}-{mode}', [prev, 20., 50., 10., 0., step, mode]
    prev = 85.
    for i in range(12):
        args = [prev, 16. + i, 80. - i * 4, 12., float(i % 4), 0.5, bool(i % 2)]
        yield 'hourlyFFMC', f'sequence-{i}', args
        prev = float(core.hourlyFFMC(*args))
    for rh in [57., 58., 59., 76., 77., 78.]:
        yield 'diurnalFFMC_lawson', f'morning-class-boundary-{rh}', [85., rh, 7, 10]
    yield 'diurnalFFMC_lawson', 'between-unevenly-spaced-knots', [46.5, 70., 14, 37]
    yield 'diurnalFFMC_lawson', 'missing-rh-main-table', [85., math.nan, 13, 0]
    for hour in range(24):
        for minute in range(60):
            yield 'diurnalFFMC_lawson', f'clock-{hour}-{minute}', [85., 70., hour, minute]
    for ffmc in [-10., *map(float, tables.MAIN[0][1:]), 105.]:
        for rh in [1., 35.5, 54.5, 70., 99.]:
            for minute in [30, 31]:
                yield 'diurnalFFMC_lawson', f'{ffmc}-{rh}-{minute}', [ffmc, rh, 9, minute]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--random-output', type=Path, help='Generate 10,000 fixed-seed cases here.')
    options = parser.parse_args()
    cases = []
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        for name, label, args in (_random_cases() if options.random_output else _targeted_cases()):
            result = getattr(core, name)(*args)
            cases.append(dict(id=f'{name}-{label}', function=name,
                              args=[_bits(x) if type(x) is float else x for x in args],
                              expected=_bits(float(result))))
    output = options.random_output or GOLDEN / 'rust_fwi_scalar.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    # One observation per line keeps exact-value changes reviewable in source control.
    rows = (json.dumps(case, separators=(',', ':')) for case in cases)
    output.write_bytes(('{"cases":[\n' + ',\n'.join(rows) + '\n]}\n').encode('ascii'))
    if not options.random_output:
        reference = {name: [[_bits(x) for x in row] for row in getattr(tables, name)]
                     for name in ('MAIN', 'L', 'M', 'H', 'RHCLASS')}
        (GOLDEN / 'rust_lawson_tables.json').write_bytes((json.dumps(reference) + '\n').encode('ascii'))


if __name__ == '__main__':
    main()
