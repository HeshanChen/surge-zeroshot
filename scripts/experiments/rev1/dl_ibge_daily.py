"""IBGE RMPG raw daily files (one zip per station and day; 5-min samples until about 2016-2019, 1-min afterwards; local time UTC-3).
Public archive: geoftp.ibge.gov.br/informacoes_sobre_posicionamento_geodesico/rmpg/dados/<DDMM>/<STA><yymmdd>.zip
Used to tell observed hours from filler in the consolidated hourly series, and to compare independent sensors.
Output: data/raw/rev1/ibge_rmpg/daily/<STA>/<STA><yymmdd>.zip ; a missing day is recorded in <STA>/_missing.txt so reruns skip it.
Usage: python3 scripts/experiments/rev1/dl_ibge_daily.py IMB 2001 2026 [MAC 2001 2015 ...]"""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..'))
import sys, os, time, urllib.request, urllib.error, pandas as pd
from concurrent.futures import ThreadPoolExecutor
ROOT = _ROOT; B = 'https://geoftp.ibge.gov.br/informacoes_sobre_posicionamento_geodesico/rmpg/dados'
def get(args):
    sta, d, out, miss = args; f = f'{out}/{sta}{d:%y%m%d}.zip'
    if os.path.exists(f) and os.path.getsize(f) > 0: return 'have'
    if f'{d:%y%m%d}' in miss: return 'known_missing'
    url = f'{B}/{d:%d%m}/{sta}{d:%y%m%d}.zip'
    for k in range(4):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req, timeout=60) as r: b = r.read()
            if b[:2] != b'PK': return 'notzip'
            open(f, 'wb').write(b); return 'ok'
        except urllib.error.HTTPError as e:
            if e.code == 404: return f'404:{d:%y%m%d}'
            time.sleep(3 * (k + 1))
        except Exception: time.sleep(3 * (k + 1))
    return 'fail'
a = sys.argv[1:]
for i in range(0, len(a), 3):
    sta, y0, y1 = a[i], int(a[i + 1]), int(a[i + 2]); out = f'{ROOT}/data/raw/rev1/ibge_rmpg/daily/{sta}'; os.makedirs(out, exist_ok=True)
    mf = f'{out}/_missing.txt'; miss = set(open(mf).read().split()) if os.path.exists(mf) else set()
    days = pd.date_range(f'{y0}-01-01', min(pd.Timestamp(f'{y1}-12-31'), pd.Timestamp('2026-12-02')), freq='D'); t0 = time.time(); res = []
    with ThreadPoolExecutor(max_workers=16) as ex:
        for j, r in enumerate(ex.map(get, [(sta, d, out, miss) for d in days])):
            res.append(r)
            if (j + 1) % 1000 == 0: print(f'{sta} {j + 1}/{len(days)} {time.time() - t0:.0f}s', pd.Series([x.split(":")[0] for x in res]).value_counts().to_dict(), flush=True)
    new_miss = [x.split(':')[1] for x in res if x.startswith('404:')]
    if new_miss: open(mf, 'a').write('\n'.join(new_miss) + '\n')
    print(f'{sta} DONE', pd.Series([x.split(":")[0] for x in res]).value_counts().to_dict(), f'{time.time() - t0:.0f}s', flush=True)
print('IBGE_DAILY_DONE', flush=True)
