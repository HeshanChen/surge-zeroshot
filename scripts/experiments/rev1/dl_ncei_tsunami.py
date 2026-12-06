"""NOAA NCEI/WDS global historical tsunami database: events and runups from 1950 on (hazard-service API, paged), to check
the seismic mask against documented tsunami observations.
Output: data/raw/rev1/ncei_tsunami/{events,runups}.json"""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..'))
import json, time, urllib.request
OUT = f'{_ROOT}/data/raw/rev1/ncei_tsunami'
for kind in ('events', 'runups'):
    items, page = [], 1
    while True:
        u = f'https://www.ngdc.noaa.gov/hazel/hazard-service/api/v1/tsunamis/{kind}?minYear=1950&maxYear=2026&itemsPerPage=200&page={page}'
        try:
            with urllib.request.urlopen(urllib.request.Request(u, headers={'User-Agent': 'Mozilla/5.0'}), timeout=120) as r: d = json.load(r)
        except Exception as e: print(kind, 'page', page, 'error', e, flush=True); time.sleep(10); continue
        it = d.get('items', []); items += it; tp = d.get('totalPages', 1); print(kind, 'page', page, '/', tp, len(items), flush=True)
        if page >= tp or not it: break
        page += 1; time.sleep(0.5)
    json.dump(items, open(f'{OUT}/{kind}.json', 'w')); print(kind, 'saved', len(items), flush=True)
print('NCEI_DONE', flush=True)
