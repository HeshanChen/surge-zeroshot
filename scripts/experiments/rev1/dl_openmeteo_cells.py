"""Which grid cell does the Open-Meteo archive use for each gauge? One-day requests for every gauge with forcing under the
default cell selection (land-preferring) and under cell_selection=sea; the returned cell latitude/longitude/elevation tell
whether the default forcing point sits on land. Output: data/raw/rev1/openmeteo_cells/cells.csv"""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..'))
import json, time, glob, os, urllib.request, pandas as pd
ROOT = _ROOT; OUT = f'{ROOT}/data/raw/rev1/openmeteo_cells'
sa = pd.read_csv(f'{ROOT}/catalog/static_attributes.csv').set_index('name'); have = sorted(os.path.basename(f)[:-8] for f in glob.glob(f'{ROOT}/data/raw/era5/*.parquet'))
sp = pd.read_csv(f'{ROOT}/catalog/exp_split_final.csv').set_index('name').fold
names = [n for n in have if n in sa.index]; names.sort(key=lambda n: 0 if sp.get(n) == 'test' else 1)   # test gauges first
rows = []; done = set()
try:
    prev = pd.read_csv(f'{OUT}/cells.csv'); rows = prev.to_dict('records'); done = set(prev.name)
except Exception: pass
for k, n in enumerate(names):
    if n in done: continue
    la, lo = float(sa.loc[n].lat), float(sa.loc[n].lon); rec = dict(name=n, fold=sp.get(n, '-'), lat=la, lon=lo)
    for sel in ('land', 'sea', 'nearest'):
        u = f'https://archive-api.open-meteo.com/v1/archive?latitude={la:.4f}&longitude={lo:.4f}&start_date=2015-01-01&end_date=2015-01-01&hourly=wind_speed_10m&timezone=GMT&wind_speed_unit=ms&cell_selection={sel}'
        for t in range(5):
            try:
                with urllib.request.urlopen(u, timeout=60) as r: d = json.load(r)
                rec.update({f'{sel}_lat': d.get('latitude'), f'{sel}_lon': d.get('longitude'), f'{sel}_elev': d.get('elevation'), f'{sel}_ws0': (d.get('hourly', {}).get('wind_speed_10m') or [None])[0]}); break
            except urllib.error.HTTPError as e:
                if e.code == 429: time.sleep(60 * (t + 1)); continue
                rec[f'{sel}_err'] = str(e.code); break
            except Exception as e: rec[f'{sel}_err'] = str(e)[:40]; time.sleep(5)
        time.sleep(0.25)
    rows.append(rec)
    if k % 25 == 0: pd.DataFrame(rows).to_csv(f'{OUT}/cells.csv', index=False); print(k, len(names), n, flush=True)
pd.DataFrame(rows).to_csv(f'{OUT}/cells.csv', index=False); print('CELLS_DONE', len(rows), flush=True)
