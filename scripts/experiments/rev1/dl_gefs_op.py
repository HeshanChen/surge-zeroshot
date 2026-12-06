"""Operational GEFSv12 control-member forecasts (public AWS archive noaa-gefs-pds, 0.25 degree, 00 UTC cycle, forecast
hours 3..48 every 3 h) sampled at the 84 test gauges, every day 2021-01-01 to 2022-12-31: 10 m u/v wind, mean sea-level
pressure, accumulated precipitation, by HTTP byte range and decoded in memory (same method as fetch_gefs_season.py, which
used the reforecast archive). Output: data/raw/rev1/gefs_op/<YYYYMMDD00>.npz (u, v, msl, apcp of shape 16 x 84, hours,
gauges, apcp step descriptions). Resumable. Forcing for the forecast-vs-forecast comparison with ESTOFS."""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..'))
import sys, os, re, time, urllib.request, concurrent.futures as cf
import numpy as np, pandas as pd
import eccodes as ec
ROOT = _ROOT; OUT = f'{ROOT}/data/raw/rev1/gefs_op'; os.makedirs(OUT, exist_ok=True)
WANT = {'u': ('UGRD', '10 m above ground'), 'v': ('VGRD', '10 m above ground'), 'msl': ('PRMSL', 'mean sea level'), 'apcp': ('APCP', 'surface')}
HOURS = list(range(3, 49, 3)); WORKERS = 16
sa = pd.read_csv(f'{ROOT}/catalog/static_attributes.csv').set_index('name')
gauges = list(pd.read_csv(f'{ROOT}/outputs/eval_full_lstmq_v2final.csv').stn)
lat = np.array([sa.loc[n, 'lat'] for n in gauges]); lon = np.array([sa.loc[n, 'lon'] for n in gauges]) % 360
ii = np.clip(np.round((90.0 - lat) / 0.25).astype(int), 0, 720); jj = np.round(lon / 0.25).astype(int) % 1440; IDX = ii * 1440 + jj
def fetch(url, rng=None, tries=5):
    for k in range(tries):
        try:
            hdr = {} if not rng else {'Range': f'bytes={rng[0]}-' if rng[1] is None else f'bytes={rng[0]}-{rng[1]}'}
            req = urllib.request.Request(url, headers=hdr)
            with urllib.request.urlopen(req, timeout=120) as r: data = r.read()
            if rng and rng[1] is not None and len(data) != rng[1] - rng[0] + 1: raise IOError(f'short read {len(data)}')
            return data
        except Exception:
            if k == tries - 1: raise
            time.sleep(2 * (k + 1))
def decode_sample(data):
    gid = ec.codes_new_from_message(data)
    try:
        assert ec.codes_get(gid, 'Ni') == 1440 and ec.codes_get(gid, 'Nj') == 721
        assert abs(ec.codes_get(gid, 'latitudeOfFirstGridPointInDegrees') - 90.0) < 1e-6
        return ec.codes_get_values(gid)[IDX].astype('float32')
    finally: ec.codes_release(gid)
def step_tasks(day, fh):
    url = f'https://noaa-gefs-pds.s3.amazonaws.com/gefs.{day}/00/atmos/pgrb2sp25/gec00.t00z.pgrb2s.0p25.f{fh:03d}'
    idx = fetch(url + '.idx').decode().strip().split('\n'); out = []
    for i, line in enumerate(idx):
        p = line.split(':'); off = int(p[1])
        for key, (name, level) in WANT.items():
            if p[3] == name and p[4] == level:
                nxt = int(idx[i + 1].split(':')[1]) - 1 if i + 1 < len(idx) else None   # last record: open-ended range
                out.append((key, fh, url, (off, nxt), p[5]))
    return out
def one_cycle(day):
    dst = f'{OUT}/{day}00.npz'
    if os.path.exists(dst): return 'skip'
    with cf.ThreadPoolExecutor(WORKERS) as ex:
        tasks = [t for ts in ex.map(lambda fh: step_tasks(day, fh), HOURS) for t in ts]
        if len(tasks) != 4 * len(HOURS): return f'incomplete index ({len(tasks)} records)'
        out = {k: np.full((len(HOURS), len(gauges)), np.nan, 'float32') for k in WANT}; steps = {}
        futs = {ex.submit(fetch, url, rng): (key, fh, desc) for key, fh, url, rng, desc in tasks}
        for f in cf.as_completed(futs):
            key, fh, desc = futs[f]; out[key][HOURS.index(fh)] = decode_sample(f.result())
            if key == 'apcp': steps[fh] = desc
    np.savez_compressed(dst, hours=np.array(HOURS), gauges=np.array(gauges), apcp_steps=np.array([steps[h] for h in HOURS]), **out); return 'ok'
days = [d.strftime('%Y%m%d') for d in pd.date_range(sys.argv[1] if len(sys.argv) > 1 else '2021-01-01', sys.argv[2] if len(sys.argv) > 2 else '2022-12-31', freq='D')]
t0 = time.time(); n = {'ok': 0, 'skip': 0, 'bad': 0}
for k, day in enumerate(days):
    try: r = one_cycle(day)
    except Exception as e: r = f'FAIL {str(e)[:90]}'
    n['ok' if r == 'ok' else 'skip' if r == 'skip' else 'bad'] += 1
    if r not in ('ok', 'skip'): print(day, r, flush=True)
    if (k + 1) % 10 == 0 or k + 1 == len(days): print(f'{k + 1}/{len(days)} cycles {n} {(time.time() - t0) / 60:.1f} min', flush=True)
print('GEFS_OP_DONE', n, flush=True)
