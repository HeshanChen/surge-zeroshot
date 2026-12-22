"""Full records for the Brazilian IOC stations that the probe found alive: every station with a sea-level sensor (not
battery only) reporting in at least 6 probed quarters; 30-day requests from one quarter before its first hit to one after
its last; all sensors kept. Output: data/raw/rev1/ioc_brazil/full/<code>.parquet (stime, slevel, sensor). Resumable by month."""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..'))
import json, os, time, urllib.request, pandas as pd
ROOT = _ROOT; OUT = f'{ROOT}/data/raw/rev1/ioc_brazil/full'; os.makedirs(OUT, exist_ok=True)
p = pd.read_csv(f'{ROOT}/data/raw/rev1/ioc_brazil/probe.csv'); p = p[p.n > 0]; p = p[~p.sensors.fillna('').isin(['bat', ''])]
agg = p.groupby('code').agg(name=('name', 'first'), hits=('date', 'size'), first=('date', 'min'), last=('date', 'max'), sensors=('sensors', lambda s: ','.join(sorted(set(','.join(s).split(','))))))
agg = agg[agg.hits >= 6].sort_values('hits', ascending=False); print(agg.to_string(), flush=True)
ORDER = ['imbi', 'imbt', 'imbt2', 'fort2', 'arrc', 'arrc2', 'salv3', 'Salv2', 'bele', 'ptos', 'ptos2']   # open-coast and southern stations first
agg = agg.loc[[c for c in ORDER if c in agg.index] + [c for c in agg.index if c not in ORDER]]
for code, r in agg.iterrows():
    if os.path.exists(f'{OUT}/{code}.parquet'): print(code, 'parquet exists, skipped', flush=True); continue
    t0 = pd.Timestamp(r['first']) - pd.Timedelta(days=95); t1 = min(pd.Timestamp(r['last']) + pd.Timedelta(days=95), pd.Timestamp('2026-11-30'))
    parts = []; cur = t0
    while cur < t1:
        nxt = min(cur + pd.Timedelta(days=29), t1); f = f'{OUT}/{code}_{cur:%Y%m%d}.json'; stop = nxt + pd.Timedelta(days=1)   # the service returns data up to 00:00 of timestop, so ask through the next chunk's first day (2026-12-03 fix: one day per chunk was lost)
        if not os.path.exists(f):
            req = urllib.request.Request(f'https://www.ioc-sealevelmonitoring.org/service.php?query=data&code={code}&timestart={cur:%Y-%m-%d}&timestop={stop:%Y-%m-%d}', headers={'User-Agent': 'Mozilla/5.0'})
            for k in range(5):
                try:
                    with urllib.request.urlopen(req, timeout=180) as resp: d = json.load(resp)
                    json.dump(d if isinstance(d, list) else [], open(f, 'w')); break
                except Exception as e: time.sleep(10 * (k + 1))
            else: json.dump([], open(f, 'w'))
            time.sleep(1.0)
        parts.append(f); cur = nxt + pd.Timedelta(days=1)
    rows = [x for f in parts for x in json.load(open(f))]
    if rows:
        df = pd.DataFrame(rows); df['stime'] = pd.to_datetime(df.stime, utc=True, errors='coerce'); df['slevel'] = pd.to_numeric(df.slevel, errors='coerce')
        df.dropna(subset=['stime']).drop_duplicates(['stime', 'sensor']).sort_values('stime').to_parquet(f'{OUT}/{code}.parquet', index=False)
        for f in parts: os.remove(f)
    print(code, r['name'], 'rows', len(rows), flush=True)
print('IOC_FULL_DONE', flush=True)
