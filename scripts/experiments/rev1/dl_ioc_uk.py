"""Observed water levels at Holyhead and Weymouth for the European forecast-against-forecast comparison. MATROOS holds no observations for these two gauges; the IOC Sea Level Station
Monitoring Facility relays both (codes holy2 and weym, bubbler gauges, 15-min values, not quality controlled).
2019-01-01 to 2022-12-31 in 30-day requests, all sensors kept. Several years are taken for the harmonic analysis and for
the comparison with the manuscript's record, which ends in 2021 at both gauges.
Output: data/raw/rev1/ioc_uk/<code>.parquet (stime, slevel, sensor). Resumable by chunk.   Usage: python3 scripts/experiments/rev1/dl_ioc_uk.py
"""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..'))
import json, os, time, urllib.request, pandas as pd
ROOT = _ROOT; OUT = f'{ROOT}/data/raw/rev1/ioc_uk'; os.makedirs(OUT, exist_ok=True); T0, T1 = pd.Timestamp('2019-01-01'), pd.Timestamp('2022-12-31')
for code in ('holy2', 'weym'):
    if os.path.exists(f'{OUT}/{code}.parquet'): print(code, 'parquet exists, skipped', flush=True); continue
    parts = []; cur = T0; nb = 0; t = time.time()
    while cur < T1:
        nxt = min(cur + pd.Timedelta(days=29), T1); f = f'{OUT}/{code}_{cur:%Y%m%d}.json'; stop = nxt + pd.Timedelta(days=1)      # the service returns data up to 00:00 of timestop
        if not os.path.exists(f):
            req = urllib.request.Request(f'https://www.ioc-sealevelmonitoring.org/service.php?query=data&code={code}&timestart={cur:%Y-%m-%d}&timestop={stop:%Y-%m-%d}', headers={'User-Agent': 'Mozilla/5.0'})
            for k in range(5):
                try:
                    with urllib.request.urlopen(req, timeout=180) as resp: d = json.load(resp)
                    json.dump(d if isinstance(d, list) else [], open(f, 'w')); break
                except Exception as e: time.sleep(10 * (k + 1))
            else: print(code, cur.date(), 'FAILED after 5 attempts', flush=True); cur = nxt + pd.Timedelta(days=1); continue
            time.sleep(1.0)
        parts.append(f); nb += os.path.getsize(f); cur = nxt + pd.Timedelta(days=1)
    rows = [x for f in parts for x in json.load(open(f))]
    if rows:
        df = pd.DataFrame(rows); df['stime'] = pd.to_datetime(df.stime, utc=True, errors='coerce'); df['slevel'] = pd.to_numeric(df.slevel, errors='coerce')
        df = df.dropna(subset=['stime']).drop_duplicates(['stime', 'sensor']).sort_values('stime'); df.to_parquet(f'{OUT}/{code}.parquet', index=False)
        print(f'{code}: {len(parts)} requests, {nb / 1e6:.1f} MB, {len(df):,} samples, sensors {df.sensor.value_counts().to_dict()}, {df.stime.min()} to {df.stime.max()}, {time.time() - t:.0f} s', flush=True)
    else: print(code, 'no data', flush=True)
print('IOC_UK_DONE', flush=True)
