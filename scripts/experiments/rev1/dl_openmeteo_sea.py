"""Ocean-cell forcing for the test gauges whose default Open-Meteo archive cell differs from the sea cell (the default
selection prefers land cells). Same request as scripts/pipeline/fetch_era5.py (one call per gauge over the
years of its record from 2000 on) with cell_selection=sea. Reads data/raw/rev1/openmeteo_cells/cells.csv.
Output: data/raw/rev1/openmeteo_sea/<name>.parquet. Resumable; backs off on the API's rate limit."""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..'))
import json, os, time, urllib.request, pandas as pd, numpy as np
ROOT = _ROOT; OUT = f'{ROOT}/data/raw/rev1/openmeteo_sea'
VARS = 'wind_speed_10m,wind_direction_10m,pressure_msl,precipitation'
c = pd.read_csv(f'{ROOT}/data/raw/rev1/openmeteo_cells/cells.csv'); c = c[c.fold == 'test'].copy()
c['moved_km'] = np.hypot((c.land_lat - c.sea_lat) * 111.2, (c.land_lon - c.sea_lon) * 111.2 * np.cos(np.radians(c.lat)))
todo = c[c.moved_km > 1.0]; print(f'{len(c)} test gauges, {len(todo)} with a different sea cell (median shift {todo.moved_km.median():.0f} km)', flush=True)
for k, r in enumerate(todo.itertuples()):
    out = f'{OUT}/{r.name}.parquet'
    if os.path.exists(out) and os.path.getsize(out) > 0: continue
    old = pd.read_parquet(f'{ROOT}/data/raw/era5/{r.name}.parquet'); y0, y1 = old.index.min().year, old.index.max().year
    url = (f'https://archive-api.open-meteo.com/v1/archive?latitude={r.lat:.4f}&longitude={r.lon:.4f}&start_date={y0}-01-01&end_date={y1}-12-31'
           f'&hourly={VARS}&timezone=GMT&wind_speed_unit=ms&cell_selection=sea')
    for t in range(40):
        try:
            with urllib.request.urlopen(url, timeout=300) as resp: d = json.load(resp)
            h = pd.DataFrame(d['hourly']); h['time'] = pd.to_datetime(h['time']); h.set_index('time').to_parquet(out)
            print(f'{k + 1}/{len(todo)} {r.name} ok {y0}-{y1} cell ({d.get("latitude")}, {d.get("longitude")})', flush=True); break
        except urllib.error.HTTPError as e:
            if e.code in (429, 503): print(f'  {r.name}: HTTP {e.code}, waiting {min(60 * (t + 1), 3600)} s', flush=True); time.sleep(min(60 * (t + 1), 3600)); continue
            print(f'  {r.name}: HTTP {e.code}', flush=True); break
        except Exception as e: print(f'  {r.name}: {str(e)[:60]}', flush=True); time.sleep(30)
    time.sleep(2)
print('SEA_DONE', flush=True)
