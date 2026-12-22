"""Reanalysis forcing at the Brazilian gauges, fetched exactly as scripts/pipeline/fetch_era5.py does for the dataset (Open-Meteo
archive, default cell selection, wind speed and direction at 10 m, mean sea-level pressure, precipitation, hourly, GMT).
Output: data/rev1/brazil/era5/<name>.parquet (same columns and index as data/raw/era5). Resumable (existing files are kept)."""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..'))
import sys, os, json, time, urllib.request, urllib.error, pandas as pd
ROOT = _ROOT; OUT = f'{ROOT}/data/rev1/brazil/era5'; os.makedirs(OUT, exist_ok=True)
VARS = 'wind_speed_10m,wind_direction_10m,pressure_msl,precipitation'
ST = [('imbituba-718-bra-ibge', -28.2311, -48.6503, 2001, '2026-11-30'), ('fortaleza-283-bra-ibge', -3.7146, -38.4768, 2008, '2026-11-30'),
      ('macae-719-bra-ibge', -22.3856, -41.7694, 2001, '2015-12-31'), ('arraial_do_cabo-178-bra-ibge', -22.9725, -42.0136, 2017, '2026-11-30'),
      ('salvador-708-bra-ibge', -12.9740, -38.5172, 2004, '2026-11-30'), ('santana-716-bra-ibge', -0.0614, -51.1679, 2005, '2026-11-30'),
      ('belem-229-bra-ibge', -1.4422, -48.4963, 2019, '2026-11-30'),
      ('ubatuba-282a-bra-uhslc', -23.5000, -45.1170, 2013, '2017-12-31'),
      ('tramandai-trai-bra-ioc', -30.0050, -50.1289, 2025, '2026-11-30'), ('imbituba-tuba-bra-ioc', -28.2311, -48.6500, 2025, '2026-11-30'),
      ('rio_grande-rig2-bra-ioc', -32.1667, -52.0939, 2025, '2026-11-30'), ('sao_jose_do_norte-sjno-bra-ioc', -32.0162, -52.0440, 2026, '2026-11-30'),
      ('tramandai-simcosta-bra', -30.0050, -50.1289, 2017, '2026-11-30')]   # the SiMCosta archive record; same position as tramandai-trai-bra-ioc
for name, lat, lon, y0, end in ST:
    out = f'{OUT}/{name}.parquet'
    if os.path.exists(out) and os.path.getsize(out) > 0: print(name, 'exists', flush=True); continue
    url = (f'https://archive-api.open-meteo.com/v1/archive?latitude={lat:.4f}&longitude={lon:.4f}&start_date={y0}-01-01&end_date={end}&hourly={VARS}&timezone=GMT&wind_speed_unit=ms')
    for k in range(10):
        try:
            with urllib.request.urlopen(url, timeout=240) as r: d = json.load(r); break
        except urllib.error.HTTPError as e:
            if e.code in (429, 503): print(name, 'HTTP', e.code, 'waiting', 60 * (k + 1), flush=True); time.sleep(60 * (k + 1)); continue
            print(name, 'HTTP', e.code, flush=True); d = None; break
        except Exception as e: print(name, 'error', str(e)[:60], flush=True); time.sleep(20)
    else: d = None
    if d is None: continue
    h = pd.DataFrame(d['hourly']); h['time'] = pd.to_datetime(h['time']); h.set_index('time').to_parquet(out)
    print(name, 'ok', len(h), 'hours, cell', d.get('latitude'), d.get('longitude'), 'elevation', d.get('elevation'), '| nulls', h.isna().sum().to_dict(), flush=True); time.sleep(2)
print('BRAZIL_ERA5_DONE', flush=True)
