"""Canonical evaluation with the forcing taken from the nearest OCEAN cell.

scripts/eval_full.py is run unchanged; only the loader of a gauge record is replaced in memory so that the reanalysis
forcing of a test gauge comes from data/raw/rev1/openmeteo_sea/<gauge>.parquet (same request as the default file with
cell_selection=sea, scripts/experiments/rev1/dl_openmeteo_sea.py) when that file exists. Gauges whose default cell already is the sea
cell keep their default file. The per-gauge forcing mean and standard deviation are then those of the sea-cell record, so
the model sees standardised anomalies as in training. The model itself was trained with the default cells.
Usage: as scripts/eval_full.py, for example
  python3 scripts/experiments/rev1/eval_full_seacells.py --model lstmq --ckpt models/deploy_760_best.pt --residual --device cpu \
      --continuous_only --split exp_split_final.csv --tag lstmq_rev1_S0_seacells --leads 4 6 8 10 12 24 36 48
Output: outputs/eval_full_<tag>_cont.csv and .log, as eval_full.py
"""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..'))
import sys, os
import numpy as np, pandas as pd
ROOT = _ROOT; sys.path.insert(0, f'{ROOT}/src')
import data.dataset_v0 as D
SEA = f'{ROOT}/data/raw/rev1/openmeteo_sea'; USED = []
def load_station(name, return_time=False):                 # data.dataset_v0.load_station with the forcing file switched; every other line as there
    s = pd.read_parquet(f'{ROOT}/data/processed/{name}.parquet')['surge']; s = s.where(s.abs() < 4)
    f = f'{SEA}/{name}.parquet'; sea = os.path.exists(f); e = pd.read_parquet(f if sea else f'{ROOT}/data/raw/era5/{name}.parquet'); USED.append((name, sea))
    if e.index.tz is None: e.index = e.index.tz_localize('UTC')
    for c in ['wind_speed_10m', 'wind_direction_10m', 'pressure_msl', 'precipitation']: e[c] = pd.to_numeric(e[c], errors='coerce')
    sp = e['wind_speed_10m'].values; d = np.deg2rad(e['wind_direction_10m'].values)
    e2 = pd.DataFrame({'wu': sp*np.sin(d), 'wv': sp*np.cos(d), 'mslp': e['pressure_msl'].values, 'precip': e['precipitation'].values}, index=e.index)
    df = pd.DataFrame({'surge': s}).join(e2, how='inner').dropna()
    if D.MASK_SEISMIC and len(df):
        if D._SA is None: D._SA = pd.read_csv(f'{ROOT}/catalog/static_attributes.csv').set_index('name')
        if name in D._SA.index: df = df[~D.seismic_mask(float(D._SA.loc[name, 'lat']), float(D._SA.loc[name, 'lon']), df.index)]
    if len(df) < 3000: return (None, None) if return_time else None
    a = df[['surge', 'wu', 'wv', 'mslp', 'precip']].values.astype('float32')
    if return_time: return a, df.index.values.astype('datetime64[h]').astype('int64')
    return a
D.load_station = load_station
src = open(f'{ROOT}/scripts/eval_full.py').read(); assert src.count('from data.dataset_v0 import load_station, ROOT') == 1
exec(compile(src, f'{ROOT}/scripts/eval_full.py', 'exec'))
print(f'sea-cell forcing used at {sum(s for _, s in USED)} of {len(USED)} test gauges')
