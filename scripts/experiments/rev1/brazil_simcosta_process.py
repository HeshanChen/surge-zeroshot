"""Tramandai from the SiMCosta archive: the paper's unchanged surge-extraction pipeline, and cross-checks.

Input: data/rev1/brazil/level/tramandai-simcosta-bra.parquet (hourly level from scripts/experiments/rev1/brazil_simcosta_hourly.py).
Pipeline: src/data/clean_surge.compute_storm_surge (hourly, gross clip, segmented 8-year harmonic de-tide, 30-day high-pass,
spike removal, the >= 1 valid year and <= 50% gap gates), exactly as for the IBGE gauges (scripts/experiments/rev1/brazil_process.py).
Cross-checks:
  a. against the IOC relay of the same radar (data/rev1/brazil/level/tramandai-trai-bra-ioc.parquet, sign already corrected
     by scripts/experiments/rev1/brazil_ioc_hourly.py): hourly level and surge on the common hours, before and after the feed changed;
  b. against Imbituba (IBGE, 244 km to the north-east): daily-mean surge by year at the lag found for the two gauges
     (Tramandai leads by about 7 h), to see whether every epoch of the record behaves like sea level.
Output: data/rev1/brazil/surge/tramandai-simcosta-bra.parquet (column surge, m, hourly UTC)
        outputs/rev1/brazil/simcosta_tramandai_qc.csv, simcosta_tramandai_checks.csv
Usage: python3 scripts/experiments/rev1/brazil_simcosta_process.py
"""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..'))
import sys, os, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
ROOT = _ROOT; sys.path.insert(0, f'{ROOT}/src'); B = f'{ROOT}/data/rev1/brazil'
from data.clean_surge import compute_storm_surge
NAME, LAT, LON = 'tramandai-simcosta-bra', -30.0050, -50.1289
lev = pd.read_parquet(f'{B}/level/{NAME}.parquet').obser; obs = lev.dropna()
surge, qc = compute_storm_surge(lev.loc[obs.index.min():obs.index.max()], lat=LAT)
qc.update(name=NAME, lat=LAT, lon=LON, first=str(obs.index.min())[:10], last=str(obs.index.max())[:10], n_valid_hours=int(len(obs)), valid_years=round(len(obs) / 8766, 2))
if surge is None: print('REJECTED by the pipeline gates:', qc); sys.exit(1)
s = surge.dropna(); pd.DataFrame({'surge': s}).to_parquet(f'{B}/surge/{NAME}.parquet')
qc.update(surge_hours=int(len(s)), surge_years=round(len(s) / 8766, 2), surge_p99_cm=round(float(s.quantile(.99)) * 100, 1), surge_p999_cm=round(float(s.quantile(.999)) * 100, 1), surge_max_cm=round(float(s.max()) * 100, 1), surge_min_cm=round(float(s.min()) * 100, 1))
pd.DataFrame([qc]).to_csv(f'{ROOT}/outputs/rev1/brazil/simcosta_tramandai_qc.csv', index=False); print('pipeline:', qc)
yr = s.groupby(s.index.year); print('\nsurge by year (hours, s.d. cm, max cm, date of the max):'); [print(f'  {y}: {len(g):5d} h, s.d. {100 * g.std():5.1f}, max {100 * g.max():6.1f} on {str(g.idxmax())[:13]}, min {100 * g.min():6.1f}') for y, g in yr]
rows = []
# a. the IOC relay of the same instrument
try:
    il = pd.read_parquet(f'{B}/level/tramandai-trai-bra-ioc.parquet').obser.dropna(); isg = pd.read_parquet(f'{B}/surge/tramandai-trai-bra-ioc_diag.parquet').surge.dropna()
    for lab, a, b in (('hourly level', lev.dropna(), il), ('surge', s, isg)):
        for per, m in (('whole overlap', None), ('until the IOC feed changed (to 2025-12-03)', lambda i: i < pd.Timestamp('2026-01-01', tz='UTC')), ('after the change (from 2026-04-23)', lambda i: i >= pd.Timestamp('2026-04-01', tz='UTC'))):
            j = pd.concat([a.rename('sim'), b.rename('ioc')], axis=1).dropna(); j = j if m is None else j[m(j.index)]
            if len(j) < 100: continue
            dd = (j.sim - j.sim.mean()) - (j.ioc - j.ioc.mean()); rows.append(dict(check='SiMCosta archive against the IOC relay', quantity=lab, period=per, hours=len(j), correlation=round(float(j.sim.corr(j.ioc)), 4), sd_of_difference_cm=round(100 * float(dd.std()), 2)))
    print(f'\nIOC relay: {len(il):,} level hours ({str(il.index.min())[:10]} to {str(il.index.max())[:10]}); SiMCosta archive in the same span: {int(lev.loc[il.index.min():il.index.max()].notna().sum()):,} hours')
except Exception as e: print('IOC comparison skipped:', e)
# b. Imbituba, daily-mean surge by year
for src, f in (('Imbituba (IBGE, cleaned)', f'{B}/surge/imbituba-718-bra-ibge_screened.parquet'), ('Imbituba (SiMCosta radar via IOC)', f'{B}/surge/imbituba-tuba-bra-ioc_diag.parquet')):
    if not os.path.exists(f): continue
    im = pd.read_parquet(f).surge.dropna()
    for lag in (0, 7):
        a = s.copy(); a.index = a.index + pd.Timedelta(hours=lag)                 # Tramandai leads Imbituba by about 7 h
        j = pd.concat([a.resample('1D').mean().where(a.resample('1D').count() >= 18).rename('tra'), im.resample('1D').mean().where(im.resample('1D').count() >= 18).rename('imb')], axis=1).dropna()
        for y, g in j.groupby(j.index.year):
            if len(g) >= 30: rows.append(dict(check=f'daily-mean surge against {src}', quantity=f'Tramandai shifted {lag} h later', period=str(y), hours=len(g), correlation=round(float(g.tra.corr(g.imb)), 3), sd_of_difference_cm=round(100 * float((g.tra - g.imb).std()), 2), ratio_of_sd=round(float(g.tra.std() / g.imb.std()), 2)))
        if len(j) >= 30: rows.append(dict(check=f'daily-mean surge against {src}', quantity=f'Tramandai shifted {lag} h later', period='all years', hours=len(j), correlation=round(float(j.tra.corr(j.imb)), 3), sd_of_difference_cm=round(100 * float((j.tra - j.imb).std()), 2), ratio_of_sd=round(float(j.tra.std() / j.imb.std()), 2)))
C = pd.DataFrame(rows).rename(columns={'hours': 'n'}); C.to_csv(f'{ROOT}/outputs/rev1/brazil/simcosta_tramandai_checks.csv', index=False); pd.set_option('display.width', 250); pd.set_option('display.max_rows', 200); pd.set_option('display.max_colwidth', 60); print('\n' + C.to_string(index=False))
