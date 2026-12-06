"""Reanalysis forcing for 2022 at the ten US test gauges of the ESTOFS comparison.

The canonical forcing files (data/raw/era5/<name>.parquet, scripts/pipeline/fetch_era5.py) end on 2021-12-31. This fetches the same
four variables from the same Open-Meteo archive endpoint with the same options (default cell) for 2021-12-01 .. 2023-01-15
and writes them to data/raw/rev1/openmeteo_2022/<name>.parquet. The canonical files are not touched. December 2021 is
fetched again on purpose: the overlap is compared with the canonical file to confirm that the product has not changed.
Ten requests, one per gauge.
Usage: python3 scripts/experiments/rev1/dl_openmeteo_2022.py
"""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..'))
import os, sys, json, time, urllib.request
import numpy as np, pandas as pd
ROOT = _ROOT; OUT = f'{ROOT}/data/raw/rev1/openmeteo_2022'; os.makedirs(OUT, exist_ok=True); VARS = 'wind_speed_10m,wind_direction_10m,pressure_msl,precipitation'
sa = pd.read_csv(f'{ROOT}/catalog/static_attributes.csv').set_index('name'); names = list(pd.read_csv(f'{ROOT}/outputs/rev1/estofs_per_gauge.csv').iloc[:, 0]); assert len(names) == 10 and all(n in sa.index for n in names), names
rows = []
for n in names:
    out = f'{OUT}/{n}.parquet'; lat, lon = float(sa.loc[n, 'lat']), float(sa.loc[n, 'lon'])
    if not os.path.exists(out):
        url = (f'https://archive-api.open-meteo.com/v1/archive?latitude={lat:.4f}&longitude={lon:.4f}&start_date=2021-12-01&end_date=2023-01-15&hourly={VARS}&timezone=GMT&wind_speed_unit=ms')
        for attempt in range(4):
            try:
                d = json.loads(urllib.request.urlopen(url, timeout=120).read()); break
            except Exception as ex:
                print(f'  {n}: attempt {attempt + 1} failed ({ex})', flush=True); time.sleep(20 * (attempt + 1)); d = None
        if d is None: print(f'{n}: FAILED'); continue
        h = pd.DataFrame(d['hourly']); h['time'] = pd.to_datetime(h['time']); h.set_index('time').to_parquet(out); time.sleep(2)
    h = pd.read_parquet(out); c = pd.read_parquet(f'{ROOT}/data/raw/era5/{n}.parquet'); j = h.join(c, rsuffix='_canon', how='inner').apply(pd.to_numeric, errors='coerce').dropna()
    rows.append(dict(stn=n, hours=len(h), missing_hours=int(h.isna().any(axis=1).sum()), first=str(h.index.min()), last=str(h.index.max()), overlap_hours=len(j), max_abs_diff_wind=float((j.wind_speed_10m - j.wind_speed_10m_canon).abs().max()) if len(j) else np.nan,
                     max_abs_diff_pressure=float((j.pressure_msl - j.pressure_msl_canon).abs().max()) if len(j) else np.nan, max_abs_diff_precip=float((j.precipitation - j.precipitation_canon).abs().max()) if len(j) else np.nan, size_kb=round(os.path.getsize(out) / 1024, 1)))
R = pd.DataFrame(rows); R.to_csv(f'{OUT}/_check.csv', index=False); pd.set_option('display.width', 250); print(R.to_string(index=False)); print(f'\n{len(R)} of {len(names)} gauges fetched, {R.size_kb.sum() / 1024:.2f} MB on disk; overlap with the canonical files in December 2021: largest differences wind {R.max_abs_diff_wind.max():.3f} m/s, pressure {R.max_abs_diff_pressure.max():.3f} hPa, precipitation {R.max_abs_diff_precip.max():.3f} mm')
