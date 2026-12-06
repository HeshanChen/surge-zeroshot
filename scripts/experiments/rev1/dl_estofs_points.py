"""ESTOFS (NOAA global extratropical surge and tide operational forecast system) station forecasts from the public AWS
archive noaa-gestofs-pds, 00 UTC cycle, every day 2021-01-01 to 2022-12-31: for the ten US gauges of the 84-gauge test set
keep the surge-only (swl), combined (cwl) and harmonic tide (htp) station series (6-min, nowcast + 180 h forecast). Each
7.8 MB file is read in memory; only the ten stations are kept. Output: data/raw/rev1/estofs/points/<YYYYMMDD>.npz
(time as unix seconds, swl/cwl/htp arrays time x station, station ids). Resumable."""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..'))
import os, sys, time, urllib.request, numpy as np, pandas as pd, concurrent.futures as cf
from netCDF4 import Dataset, chartostring
OUT = f'{_ROOT}/data/raw/rev1/estofs/points'; os.makedirs(OUT, exist_ok=True)
IDS = ['9455920', '8534720', '8413320', '9449424', '9751381', '8770613', '9415144', '8726384', '9414863', '9446484']
def get(url, tries=5):
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=180) as r: return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404: return None
            time.sleep(3 * (k + 1))
        except Exception: time.sleep(3 * (k + 1))
    return None
import threading; LOCK = threading.Lock()   # netCDF4/HDF5 is not thread-safe: download in threads, parse one at a time
def one(day):
    try: return _one(day)
    except Exception as e: return f'FAIL {str(e)[:80]}'
def _one(day):
    dst = f'{OUT}/{day}.npz'
    if os.path.exists(dst): return 'skip'
    raw = {}
    for kind in ('swl', 'cwl', 'htp'):
        raw[kind] = get(f'https://noaa-gestofs-pds.s3.amazonaws.com/estofs.{day}/estofs.t00z.points.{kind}.nc')
        if raw[kind] is None: return f'missing {kind}'
    with LOCK: return _parse(day, dst, raw)
def _parse(day, dst, raw):
    out = {}
    for kind in ('swl', 'cwl', 'htp'):
        b = raw[kind]
        d = Dataset('m', memory=b); names = [str(n).strip() for n in chartostring(d.variables['station_name'][:])]
        idx = [next((i for i, n in enumerate(names) if s in n), -1) for s in IDS]
        t = d.variables['time']; base = pd.Timestamp(str(t.units).split('since')[1].split('!')[0].strip(), tz='UTC')
        z = np.asarray(d.variables['zeta'][:]); z = np.where(np.abs(z) > 90, np.nan, z)
        out[kind] = np.stack([z[:, i] if i >= 0 else np.full(z.shape[0], np.nan) for i in idx], 1).astype('float32')
        out['time'] = (base.value // 10**9 + np.asarray(t[:])).astype('int64'); d.close()
    np.savez_compressed(dst, ids=np.array(IDS), **out); return 'ok'
days = [d.strftime('%Y%m%d') for d in pd.date_range('2021-01-01', '2022-12-31', freq='D')]
t0 = time.time(); n = {'ok': 0, 'skip': 0, 'bad': 0}
with cf.ThreadPoolExecutor(6) as ex:
    for k, (day, r) in enumerate(zip(days, ex.map(one, days))):
        n['ok' if r == 'ok' else 'skip' if r == 'skip' else 'bad'] += 1
        if r not in ('ok', 'skip'): print(day, r, flush=True)
        if (k + 1) % 20 == 0 or k + 1 == len(days): print(f'{k + 1}/{len(days)} days {n} {(time.time() - t0) / 60:.1f} min', flush=True)
print('ESTOFS_DONE', n, flush=True)
