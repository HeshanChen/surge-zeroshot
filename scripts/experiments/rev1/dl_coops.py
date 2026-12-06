"""NOAA CO-OPS hourly water level (verified hourly_height) and hourly tide predictions, MSL datum, metres, GMT, for the ten
US gauges of the 84-gauge test set, 2019-2024 (one request per station-year-product). For the forecast-vs-forecast
comparison with ESTOFS. Output: data/raw/rev1/coops/<id>_<product>.parquet"""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..'))
import json, time, urllib.request, pandas as pd
OUT = f'{_ROOT}/data/raw/rev1/coops'
ST = {'9455920': 'anchorage', '8534720': 'atlantic_city', '8413320': 'bar_harbor', '9449424': 'cherry_point', '9751381': 'lameshur_bay',
      '8770613': 'morgans_point', '9415144': 'port_chicago', '8726384': 'port_manatee', '9414863': 'richmond', '9446484': 'tacoma'}
for sid, name in ST.items():
    for prod, extra in [('hourly_height', ''), ('predictions', '&interval=h')]:
        rows = []
        for y in range(2019, 2025):
            u = (f'https://api.tidesandcurrents.noaa.gov/api/prod/datagetter?product={prod}&application=surge_zeroshot&begin_date={y}0101&end_date={y}1231'
                 f'&datum=MSL&station={sid}&time_zone=GMT&units=metric&format=json{extra}')
            for k in range(4):
                try:
                    with urllib.request.urlopen(u, timeout=120) as r: d = json.load(r)
                    break
                except Exception as e: d = {'error': str(e)}; time.sleep(5 * (k + 1))
            recs = d.get('data') or d.get('predictions') or []
            rows += [(x['t'], x['v']) for x in recs]; print(sid, name, prod, y, len(recs), d.get('error', '') if not recs else '', flush=True); time.sleep(0.5)
        if rows:
            df = pd.DataFrame(rows, columns=['time', 'v']); df['time'] = pd.to_datetime(df.time, utc=True); df['v'] = pd.to_numeric(df.v, errors='coerce')
            df.set_index('time').to_parquet(f'{OUT}/{sid}_{name}_{prod}.parquet')
print('COOPS_DONE', flush=True)
