"""Brazilian candidate records after cleaning: metadata, a loader that mirrors src/data/dataset_v0.load_station exactly
(same join with the reanalysis forcing, same seismic mask, same 3,000-row floor) but reads the folders of the case study, and the
static attributes computed with the recipe of scripts/pipeline/build_static_attributes.py (harmonic fit on the most recent ten
years of the level record). Nothing under data/processed, data/raw/era5 or catalog/ is read for these gauges or written.
"""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..'))
import sys, os, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
ROOT = _ROOT; sys.path.insert(0, f'{ROOT}/src')
from data.dataset_v0 import seismic_mask, MASK_SEISMIC
B = f'{ROOT}/data/rev1/brazil'
# name -> label, lat, lon, forcing file, level file:column (for the tidal statics), source, setting
CAND = {
    'imbituba-718-bra-ibge_screened': ('Imbituba', -28.2311, -48.6503, 'imbituba-718-bra-ibge', 'level_backed/imbituba-718-bra-ibge_screened_flags.parquet:screened',
                                       'IBGE RMPG consolidated series, 2001-2026, cleaned', 'open-coast port, southern shelf'),
    'macae-719-bra-ibge_screened': ('Macae', -22.3856, -41.7694, 'macae-719-bra-ibge', 'level_backed/macae-719-bra-ibge_screened_flags.parquet:screened',
                                    'IBGE RMPG consolidated series, 2001-2015, cleaned', 'open-coast terminal'),
    'arraial_do_cabo-178-bra-ibge_screened': ('Arraial do Cabo', -22.9725, -42.0136, 'arraial_do_cabo-178-bra-ibge', 'level_backed/arraial_do_cabo-178-bra-ibge_screened_flags.parquet:screened',
                                              'IBGE RMPG consolidated series, 2017-2025, cleaned', 'open-coast port on a cape'),
    'ubatuba-282a-bra-uhslc_screened': ('Ubatuba', -23.5000, -45.1170, 'ubatuba-282a-bra-uhslc', 'level_backed/ubatuba-282a-bra-uhslc_screened_flags.parquet:screened',
                                        'GESLA-3 / UHSLC research quality, 2013-2017, jump mask', 'open embayment, south-east shelf'),
    'fortaleza-283c-bra-uhslc_rq2024': ('Fortaleza', -3.7146, -38.4768, 'fortaleza-283-bra-ibge', 'level/fortaleza-283c-bra-uhslc_rq2024.parquet:obser',
                                        'UHSLC research quality, 2008-2024 (GESLA-3 holds 2008-2018)', 'open-coast port, equatorial margin'),
    'tramandai-trai-bra-ioc_diag': ('Tramandai', -30.0050, -50.1289, 'tramandai-trai-bra-ioc', 'level/tramandai-trai-bra-ioc.parquet:obser',
                                    'IOC telemetry of the SiMCosta radar, 2025-2026, sign corrected; fails the 1-year gate', 'open-coast pier, Rio Grande do Sul'),
    # the same radar from the SiMCosta archive (file downloaded from the data portal), scripts/experiments/rev1/brazil_simcosta_hourly.py and brazil_simcosta_process.py
    'tramandai-simcosta-bra': ('Tramandai (SiMCosta archive)', -30.0050, -50.1289, 'tramandai-simcosta-bra', 'level/tramandai-simcosta-bra.parquet:obser',
                               'SiMCosta archive of the radar gauge, 2017-2026, hourly reduction; passes the pipeline gates', 'open-coast pier, Rio Grande do Sul'),
    # the reduction used in the paper: datum cuts only where the level really steps (pieces whose medians differ by more than 0.5 m); the first version also cut after large storms
    'tramandai-simcosta-bra_v2': ('Tramandai (SiMCosta archive, v2)', -30.0050, -50.1289, 'tramandai-simcosta-bra', 'level/tramandai-simcosta-bra_v2.parquet:obser',
                                  'SiMCosta archive of the radar gauge, 2017-2026, hourly reduction with datum cuts at real steps only', 'open-coast pier, Rio Grande do Sul'),
}

def load_station_br(name, return_time=False):
    label, lat, lon, era, *_ = CAND[name]
    s = pd.read_parquet(f'{B}/surge/{name}.parquet')['surge']; s = s.where(s.abs() < 4)
    e = pd.read_parquet(f'{B}/era5/{era}.parquet')
    if e.index.tz is None: e.index = e.index.tz_localize('UTC')
    for c in ['wind_speed_10m', 'wind_direction_10m', 'pressure_msl', 'precipitation']: e[c] = pd.to_numeric(e[c], errors='coerce')
    sp = e['wind_speed_10m'].values; d = np.deg2rad(e['wind_direction_10m'].values)
    e2 = pd.DataFrame({'wu': sp * np.sin(d), 'wv': sp * np.cos(d), 'mslp': e['pressure_msl'].values, 'precip': e['precipitation'].values}, index=e.index)
    df = pd.DataFrame({'surge': s}).join(e2, how='inner').dropna()
    if MASK_SEISMIC and len(df): df = df[~seismic_mask(lat, lon, df.index)]
    if len(df) < 3000: return (None, None) if return_time else None
    a = df[['surge', 'wu', 'wv', 'mslp', 'precip']].values.astype('float32')
    if return_time: return a, df.index.values.astype('datetime64[h]').astype('int64')
    return a

def statics(name):
    """lat, lon, tidal_range_m, form_factor as in scripts/pipeline/build_static_attributes.py"""
    from utide import solve
    from data.clean_surge import _td64, _amp
    label, lat, lon, era, lev, *_ = CAND[name]; p, c = lev.rsplit(':', 1)
    wl = pd.read_parquet(f'{B}/{p}')[c].dropna(); wl = wl[wl.index >= wl.index.max() - pd.Timedelta(days=3650)]
    cf = solve(_td64(wl.index), wl.values, lat=lat, method='ols', conf_int='none', trend=False, verbose=False)
    A = {k: (_amp(cf, k) or 0.0) for k in ['M2', 'S2', 'N2', 'K1', 'O1']}
    return dict(lat=lat, lon=lon, M2_cm=round(A['M2'] * 100, 1), S2_cm=round(A['S2'] * 100, 1), K1_cm=round(A['K1'] * 100, 1), O1_cm=round(A['O1'] * 100, 1),
                form_factor=round((A['K1'] + A['O1']) / max(A['M2'] + A['S2'], 1e-6), 3), tidal_range_m=round(2 * (A['M2'] + A['S2'] + A['K1'] + A['O1']), 3))
