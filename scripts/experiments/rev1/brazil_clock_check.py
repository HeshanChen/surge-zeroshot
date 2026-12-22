"""Clock check of the Brazilian gauge records from the tide itself.

The tidal phase at a gauge is constant in time. A record whose clock runs late by dt shows every constituent arriving
late: the M2 phase lag grows by 28.98 deg per hour of delay and the O1 phase lag by 13.94 deg per hour. This script fits
M2, S2, N2, K1, O1 and Q1 (utide, nodal corrections on, ordinary least squares) to the cleaned water level in 60-day
windows every 30 days (windows with at least 70% of their hours) and converts the M2 and the O1 phase of each window into
a clock offset in minutes against a reference phase. Agreement of the two estimates marks a clock offset; M2 moving
without O1 would point to something else (a change of the gauge site or of the harbour).
Reference: Imbituba, the median of the windows from 2020 on (encoder and radar sensors; an independent radar in the same
port agrees with them in 2025-2026). Other gauges have no independent anchor, so their own median is used and only
changes within the record can be seen.
Usage: python3 scripts/experiments/rev1/brazil_clock_check.py
Output: outputs/rev1/brazil/clock_check_windows.csv, clock_check_years.csv
"""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..'))
import sys, os, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, utide
ROOT = _ROOT; D = f'{ROOT}/data/rev1/brazil'; OUT = f'{ROOT}/outputs/rev1/brazil'
G = [('Imbituba', f'{D}/level_backed/imbituba-718-bra-ibge_screened_flags.parquet', 'screened', -28.231, '2020-01-01'),
     ('Macae', f'{D}/level_backed/macae-719-bra-ibge_screened_flags.parquet', 'screened', -22.386, None),
     ('Arraial do Cabo', f'{D}/level_backed/arraial_do_cabo-178-bra-ibge_screened_flags.parquet', 'screened', -22.972, None),
     ('Ubatuba', f'{D}/level_backed/ubatuba-282a-bra-uhslc_screened_flags.parquet', 'screened', -23.500, None),
     ('Tramandai', f'{D}/level/tramandai-trai-bra-ioc.parquet', 'obser', -29.975, None)]
CON = ['M2', 'S2', 'N2', 'K1', 'O1', 'Q1']; W, STEP, MINSHARE = 60 * 24, 30 * 24, 0.70; SPEED = {'M2': 28.9841042, 'O1': 13.9430356}
wrap = lambda a: (np.asarray(a) + 180) % 360 - 180
rows = []
for label, path, col, lat, ref_from in G:
    if not os.path.exists(path): print(label, 'no level file'); continue
    s = pd.read_parquet(path)[col].dropna(); s.index = s.index.tz_localize(None) if s.index.tz is not None else s.index; s = s[~s.index.duplicated()].sort_index()
    t0 = s.index[0].floor('D'); k = 0
    while t0 + pd.Timedelta(hours=k * STEP + W) <= s.index[-1] + pd.Timedelta(hours=1):
        a = t0 + pd.Timedelta(hours=k * STEP); w = s[a:a + pd.Timedelta(hours=W - 1)]; k += 1
        if len(w) < MINSHARE * W: continue
        c = utide.solve(w.index, w.values, lat=lat, nodal=True, method='ols', constit=CON, verbose=False, conf_int='none'); d = dict(zip(c.name, zip(c.A, c.g)))
        rows.append(dict(gauge=label, start=a, mid=a + pd.Timedelta(hours=W // 2), hours=len(w), M2_amp_cm=100 * d['M2'][0], M2_phase=d['M2'][1], O1_amp_cm=100 * d['O1'][0], O1_phase=d['O1'][1]))
T = pd.DataFrame(rows); T['ref_M2'] = np.nan; T['ref_O1'] = np.nan
for label, _, _, _, ref_from in G:
    m = T.gauge == label
    if not m.any(): continue
    r = m & (T.start >= pd.Timestamp(ref_from)) if ref_from else m
    for c in ('M2', 'O1'):
        ph = np.deg2rad(T.loc[r, f'{c}_phase']); ref = np.rad2deg(np.arctan2(np.median(np.sin(ph)), np.median(np.cos(ph)))) % 360     # median direction
        T.loc[m, f'ref_{c}'] = ref; T.loc[m, f'offset_{c}_min'] = 60 * wrap(T.loc[m, f'{c}_phase'] - ref) / SPEED[c]
T['offset_min'] = (T.offset_M2_min + T.offset_O1_min) / 2; T['agree'] = (T.offset_M2_min - T.offset_O1_min).abs() <= 20
T.round(2).to_csv(f'{OUT}/clock_check_windows.csv', index=False)
pd.set_option('display.width', 240); pd.set_option('display.max_rows', 400)
Y = []
for label in T.gauge.unique():
    t = T[T.gauge == label]
    print(f"\n{label}: {len(t)} windows | reference M2 {t.ref_M2.iloc[0]:.1f} deg, O1 {t.ref_O1.iloc[0]:.1f} deg | M2 amplitude median {t.M2_amp_cm.median():.1f} cm | offset from M2: median {t.offset_M2_min.median():+.0f} min, "
          f"5th to 95th percentile {t.offset_M2_min.quantile(.05):+.0f} to {t.offset_M2_min.quantile(.95):+.0f} min | from O1: {t.offset_O1_min.quantile(.05):+.0f} to {t.offset_O1_min.quantile(.95):+.0f} min | "
          f"windows beyond 15 min (M2): {int((t.offset_M2_min.abs() > 15).sum())} of {len(t)}; beyond 30 min: {int((t.offset_M2_min.abs() > 30).sum())}; M2 and O1 within 20 min of each other in {int(t.agree.sum())}")
    for y, g in t.groupby(t.mid.dt.year):
        Y.append(dict(gauge=label, year=y, windows=len(g), M2_amp_cm=round(g.M2_amp_cm.median(), 1), offset_M2_min_median=round(g.offset_M2_min.median()), offset_M2_min_lo=round(g.offset_M2_min.min()), offset_M2_min_hi=round(g.offset_M2_min.max()),
                      offset_O1_min_median=round(g.offset_O1_min.median()), offset_O1_min_lo=round(g.offset_O1_min.min()), offset_O1_min_hi=round(g.offset_O1_min.max())))
Y = pd.DataFrame(Y); Y.to_csv(f'{OUT}/clock_check_years.csv', index=False); print(); print(Y.to_string(index=False))
print('\nwrote outputs/rev1/brazil/clock_check_windows.csv and clock_check_years.csv')
