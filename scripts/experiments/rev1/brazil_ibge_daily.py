"""Hourly reduction of the IBGE raw daily files (data/raw/rev1/ibge_rmpg/daily/<STA>/*.zip), to tell observed hours from
filler in the consolidated series and to compare independent sensors.

Raw files: local time UTC-3; one value column (pressure gauge, 5 min) until the mid-2010s, then RAD and ENC columns (1 min).
For every UTC hour h and every sensor column: 'n' = samples in [h - 30 min, h + 30 min), 'mean' = their mean, 'at' = the
sample taken at h (if any). The reference level of the raw files changes between maintenance visits, so only presence and
shape are used downstream, never the absolute level.
Output: data/rev1/brazil/ibge_daily_hourly/<STA>.parquet    Usage: python3 scripts/experiments/rev1/brazil_ibge_daily.py IMB [MAC ...]
"""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..'))
import sys, os, io, glob, zipfile, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
ROOT = _ROOT; OUT = f'{ROOT}/data/rev1/brazil/ibge_daily_hourly'; os.makedirs(OUT, exist_ok=True)

def read_day(f):
    try:
        z = zipfile.ZipFile(f); n = [x for x in z.namelist() if 'met' not in x.lower()]
        if not n: return None
        txt = z.read(n[0]).decode('latin-1')
    except Exception: return None
    if not txt.strip(): return None
    first = txt.split('\n', 1)[0].strip()
    if ';' in first:
        hdr = not first[:2].isdigit()
        df = pd.read_csv(io.StringIO(txt), sep=';', decimal=',', header=0 if hdr else None, dtype=str, on_bad_lines='skip')
        if not hdr: df.columns = ['d', 't'] + [f's{i}' for i in range(1, df.shape[1] - 1)]
        else: df.columns = ['d', 't'] + [c.strip().upper() or f's{i}' for i, c in enumerate(df.columns[2:], 1)]
    else:
        df = pd.read_csv(io.StringIO(txt), sep=r'\s+', header=None, dtype=str, on_bad_lines='skip')
        if df.shape[1] < 3: return None
        df = df.iloc[:, :3]; df.columns = ['d', 't', 'PRS']
    t = pd.to_datetime(df.d.str.strip() + ' ' + df.t.str.strip(), format='%d/%m/%Y %H:%M:%S', errors='coerce')
    out = pd.DataFrame(index=t)
    for c in df.columns[2:]:
        out[c] = pd.to_numeric(df[c].str.replace(',', '.', regex=False), errors='coerce').values
    out = out[out.index.notna()]; out = out.loc[:, [c for c in out.columns if out[c].notna().any()]] if len(out) else out
    return out if len(out) else None

for sta in sys.argv[1:]:
    files = sorted(glob.glob(f'{ROOT}/data/raw/rev1/ibge_rmpg/daily/{sta}/{sta}*.zip')); parts = []; empty = 0
    for i, f in enumerate(files):
        d = read_day(f)
        if d is None: empty += 1; continue
        parts.append(d)
    raw = pd.concat(parts).sort_index(); raw = raw[~raw.index.duplicated(keep='first')]
    raw.index = raw.index + pd.Timedelta(hours=3)                           # UTC-3 -> UTC
    cols = list(raw.columns); res = {}
    hr = (raw.index + pd.Timedelta(minutes=30)).floor('h')                   # centred hour
    for c in cols:
        g = raw[c].groupby(hr); res[f'{c}_n'] = g.count(); res[f'{c}_mean'] = g.mean()
        at = raw[c][(raw.index.minute == 0) & (raw.index.second == 0)]; res[f'{c}_at'] = at
    h = pd.DataFrame(res); h.index = h.index.tz_localize('UTC'); h.index.name = 'date_time'
    full = pd.date_range(h.index.min(), h.index.max(), freq='1h'); h = h.reindex(full)
    for c in cols: h[f'{c}_n'] = h[f'{c}_n'].fillna(0).astype(int)
    h.to_parquet(f'{OUT}/{sta}.parquet')
    step = raw.index.to_series().diff().dt.total_seconds().round()
    yr = pd.DataFrame({c: raw[c].notna().groupby(raw.index.year).sum() for c in cols})
    print(f'{sta}: {len(files)} daily files, {empty} empty or unreadable; {len(raw)} samples {raw.index.min()} .. {raw.index.max()} UTC; sensors {cols}; sampling steps (s) {step.value_counts().head(4).to_dict()}')
    print('  samples per year and sensor:'); print(yr.T.to_string())
