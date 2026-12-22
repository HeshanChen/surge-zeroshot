"""GESLA-3 records on the Brazilian coast that the dataset's 15-year selection rule left out, plus the current UHSLC
research-quality file for Fortaleza (h283c, 2008-2024; GESLA-3 holds it to 2018). The unchanged surge pipeline
(src/data/clean_surge.py) is applied exactly as scripts/pipeline/batch_detide.py applies it to the dataset (use_flag == 1 only).
Outputs: data/rev1/brazil/surge/<name>.parquet and outputs/rev1/brazil/processing_qc_gesla_short.csv
Usage: python3 scripts/experiments/rev1/brazil_process_gesla.py"""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..'))
import sys, os, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
ROOT = _ROOT; sys.path.insert(0, f'{ROOT}/src')
from data.clean_surge import compute_storm_surge
OUT = f'{ROOT}/data/rev1/brazil/surge'; os.makedirs(OUT, exist_ok=True)
ix = pd.read_csv(f'{ROOT}/catalog/station_index.csv'); sel = set(pd.read_csv(f'{ROOT}/catalog/selected_stations.csv').name)
names = sorted(ix[(ix.country == 'bra') & ~ix.name.isin(sel)].name); rows = []
for name in names:
    try:
        df = pd.read_parquet(f'{ROOT}/data/raw/gesla/{name}.parquet', columns=['date_time', 'sea_level', 'use_flag', 'lat', 'lon'])
        df = df.set_index(pd.to_datetime(df['date_time'])); lat, lon = float(df['lat'].iloc[0]), float(df['lon'].iloc[0])
        surge, qc = compute_storm_surge(df['sea_level'].where(df['use_flag'] == 1), lat=lat)
        qc.update(name=name, lat=lat, lon=lon, first=str(df.index.min())[:10], last=str(df.index.max())[:10], calendar_span_rule=int(df.index.year.max() - df.index.year.min() + 1), n_rows=len(df))
        if surge is not None:
            s = surge.dropna(); pd.DataFrame({'surge': s}).to_parquet(f'{OUT}/{name}.parquet')
            qc.update(surge_hours=len(s), valid_years=round(len(s) / 8766, 2), surge_p999_cm=round(float(s.quantile(.999)) * 100, 1), surge_max_cm=round(float(s.max()) * 100, 1), surge_min_cm=round(float(s.min()) * 100, 1))
    except Exception as e: qc = dict(name=name, status='error', reason=str(e)[:80])
    rows.append(qc); print({k: qc.get(k) for k in ('name', 'status', 'reason', 'span_years', 'gap_frac', 'valid_years', 'M2_cm', 'M2_leak_cm', 'std_cm', 'surge_max_cm', 'surge_min_cm')}, flush=True)
# current UHSLC research-quality file for Fortaleza (year, month, day, hour, level in mm; -32767 = missing; UTC)
u = pd.read_csv(f'{ROOT}/data/raw/rev1/uhslc/h283c.csv', header=None, names=['y', 'm', 'd', 'h', 'v'])
t = pd.to_datetime(dict(year=u.y, month=u.m, day=u.d, hour=u.h)); lev = pd.Series(np.where(u.v <= -32000, np.nan, u.v / 1000.0), index=t)
surge, qc = compute_storm_surge(lev, lat=-3.7146); name = 'fortaleza-283c-bra-uhslc_rq2024'
qc.update(name=name, lat=-3.7146, lon=-38.4768, first=str(lev.dropna().index.min())[:10], last=str(lev.dropna().index.max())[:10], calendar_span_rule=int(lev.dropna().index.year.max() - lev.dropna().index.year.min() + 1), n_rows=len(lev))
s = surge.dropna(); pd.DataFrame({'surge': s}).to_parquet(f'{OUT}/{name}.parquet')
qc.update(surge_hours=len(s), valid_years=round(len(s) / 8766, 2), surge_p999_cm=round(float(s.quantile(.999)) * 100, 1), surge_max_cm=round(float(s.max()) * 100, 1), surge_min_cm=round(float(s.min()) * 100, 1)); rows.append(qc)
print({k: qc.get(k) for k in ('name', 'status', 'span_years', 'gap_frac', 'valid_years', 'M2_cm', 'M2_leak_cm', 'std_cm', 'surge_max_cm', 'surge_min_cm')}, flush=True)
pd.DataFrame(rows).to_csv(f'{ROOT}/outputs/rev1/brazil/processing_qc_gesla_short.csv', index=False); print('wrote outputs/rev1/brazil/processing_qc_gesla_short.csv')
