"""Reanalysis forcing through 2022 at the four European test gauges of the forecast-against-forecast comparison. Same endpoint, variables and options as scripts/pipeline/fetch_era5.py
and scripts/experiments/rev1/dl_openmeteo_2022.py. The canonical files end on 2020-12-31 (Esbjerg, Viken) or 2021-12-31 (Holyhead,
Weymouth); the request starts one month before that end, so the overlap can be compared with the canonical file.
Four requests. Output: data/raw/rev1/openmeteo_2022/<name>.parquet (the folder the US comparison uses); canonical files untouched.
Usage: python3 scripts/experiments/rev1/dl_openmeteo_europe.py
"""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..'))
import os, json, time, urllib.request
import numpy as np, pandas as pd
ROOT = _ROOT; OUT = f'{ROOT}/data/raw/rev1/openmeteo_2022'; VARS = 'wind_speed_10m,wind_direction_10m,pressure_msl,precipitation'
sa = pd.read_csv(f'{ROOT}/catalog/static_attributes.csv').set_index('name'); NAMES = ['esbjerg-esb-dnk-dmi', 'holyhead-hol-gbr-bodc', 'weymouth-wey-gbr-cmems', 'viken-vik-swe-cmems']; rows = []
for n in NAMES:
    out = f'{OUT}/{n}.parquet'; lat, lon = float(sa.loc[n, 'lat']), float(sa.loc[n, 'lon']); c = pd.read_parquet(f'{ROOT}/data/raw/era5/{n}.parquet'); start = (c.index.max().normalize() - pd.Timedelta(days=30)).strftime('%Y-%m-%d')
    if not os.path.exists(out):
        url = f'https://archive-api.open-meteo.com/v1/archive?latitude={lat:.4f}&longitude={lon:.4f}&start_date={start}&end_date=2023-01-15&hourly={VARS}&timezone=GMT&wind_speed_unit=ms'; d = None
        for attempt in range(4):
            try: d = json.loads(urllib.request.urlopen(url, timeout=120).read()); break
            except Exception as ex: print(f'  {n}: attempt {attempt + 1} failed ({ex})', flush=True); time.sleep(20 * (attempt + 1))
        if d is None: print(f'{n}: FAILED'); continue
        h = pd.DataFrame(d['hourly']); h['time'] = pd.to_datetime(h['time']); h.set_index('time').to_parquet(out); time.sleep(2)
    h = pd.read_parquet(out); j = h.join(c, rsuffix='_canon', how='inner').apply(pd.to_numeric, errors='coerce').dropna()
    rows.append(dict(stn=n, hours=len(h), missing_hours=int(h.isna().any(axis=1).sum()), first=str(h.index.min())[:10], last=str(h.index.max())[:10], overlap_hours=len(j), max_abs_diff_wind=float((j.wind_speed_10m - j.wind_speed_10m_canon).abs().max()), max_abs_diff_direction=float((j.wind_direction_10m - j.wind_direction_10m_canon).abs().max()),
                     max_abs_diff_pressure=float((j.pressure_msl - j.pressure_msl_canon).abs().max()), max_abs_diff_precip=float((j.precipitation - j.precipitation_canon).abs().max()), size_kb=round(os.path.getsize(out) / 1024, 1)))
R = pd.DataFrame(rows); R.to_csv(f'{OUT}/_check_europe.csv', index=False); pd.set_option('display.width', 250); print(R.to_string(index=False)); print(f'{len(R)} of {len(NAMES)} gauges, {R.size_kb.sum() / 1024:.2f} MB on disk')
