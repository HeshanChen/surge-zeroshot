"""European forecast-against-forecast comparison: downloads.

Source: NOOS MATROOS of Rijkswaterstaat, public interface https://noos.matroos.rws.nl/direct/get_series.php (no login).
  forecasts     unit waterlevel_surge, every 00 UTC cycle of 2022, valid hours from 6 h before the cycle to 48 h after it,
                'the latest analysis at or before the cycle time' with the analysis time printed (so the hours before the
                cycle come from earlier runs and the hours after it from the 00 UTC run); hourly (tinc=60).
                Series fixed in the design note before any download: ukmo_oper at the four gauges (main reference),
                dmi_oper at Esbjerg and bsh_oper at Viken (regional references).
  observations  source observed, unit waterlevel, Esbjerg and Viken, 2022-01 to 2026-11 in monthly requests (MATROOS holds no
                observations for Holyhead and Weymouth; several years are taken for the harmonic analysis).
Output: data/raw/rev1/matroos/forecast/<loc>__<source>.parquet (cycle, valid, value_m, analysis),
        data/raw/rev1/matroos/observed/<loc>.parquet (time, value_m), data/raw/rev1/matroos/_log.csv.   Resumable.
Usage: python3 scripts/experiments/rev1/dl_matroos_europe.py
"""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..'))
import os, re, time, urllib.request, concurrent.futures as cf
import numpy as np, pandas as pd
ROOT = _ROOT; OUT = f'{ROOT}/data/raw/rev1/matroos'; U = 'https://noos.matroos.rws.nl/direct/get_series.php'
os.makedirs(f'{OUT}/forecast/parts', exist_ok=True); os.makedirs(f'{OUT}/observed/parts', exist_ok=True)
FC = [('esbjerg', 'ukmo_oper'), ('holyhead', 'ukmo_oper'), ('weymouth', 'ukmo_oper'), ('viken', 'ukmo_oper'), ('esbjerg', 'dmi_oper'), ('viken', 'bsh_oper')]; OBS = ['esbjerg', 'viken']
LINE = re.compile(r'^(\d{12})\s+(-?[\d.]+(?:[eE][-+]?\d+)?)(?:\s+(\d{12}))?\s*$')
def get(url):
    for k in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'python-urllib (research, forecast verification)'}), timeout=120) as r: return r.read().decode('utf8', 'replace')
        except Exception as e: err = e; time.sleep(5 * (k + 1))
    return f'#FAILED {err}'
def parse(txt):
    rows = []
    for ln in re.sub(r'<[^>]*>', '', txt).splitlines():
        m = LINE.match(ln.strip())
        if m and abs(float(m.group(2))) < 1e9: rows.append((m.group(1), float(m.group(2)), m.group(3) or ''))
    return rows
def one_cycle(loc, src, d):
    f = f'{OUT}/forecast/parts/{loc}__{src}__{d:%Y%m%d}.txt'
    if os.path.exists(f): return 0
    t0 = d - pd.Timedelta(hours=6); t1 = d + pd.Timedelta(hours=48)
    txt = get(f'{U}?loc={loc}&source={src}&unit=waterlevel_surge&tstart={t0:%Y%m%d%H%M}&tstop={t1:%Y%m%d%H%M}&anal_time={d:%Y%m%d%H%M}&last_anal=1&print_anal=1&tinc=60')
    if txt.startswith('#FAILED'): return -1
    open(f, 'w').write(txt); return len(txt)
days = pd.date_range('2022-01-01', '2022-12-31', freq='D'); log = []
for loc, src in FC:
    out = f'{OUT}/forecast/{loc}__{src}.parquet'
    if os.path.exists(out): print(loc, src, 'exists', flush=True); continue
    t = time.time()
    with cf.ThreadPoolExecutor(3) as ex: res = list(ex.map(lambda d: one_cycle(loc, src, d), days))
    rows = []
    for d in days:
        f = f'{OUT}/forecast/parts/{loc}__{src}__{d:%Y%m%d}.txt'
        if os.path.exists(f): rows += [(d, pd.Timestamp(v), x, pd.Timestamp(a) if a else pd.NaT) for v, x, a in parse(open(f).read())]
    df = pd.DataFrame(rows, columns=['cycle', 'valid', 'value_m', 'analysis']); df.to_parquet(out, index=False)
    own = df[df.analysis == df.cycle]; log.append(dict(kind='forecast', loc=loc, source=src, requests=len(days), failed=int(sum(r == -1 for r in res)), bytes=int(sum(os.path.getsize(f'{OUT}/forecast/parts/{loc}__{src}__{d:%Y%m%d}.txt') for d in days if os.path.exists(f'{OUT}/forecast/parts/{loc}__{src}__{d:%Y%m%d}.txt'))), rows=len(df), cycles_with_own_run=int(own.cycle.nunique()), seconds=round(time.time() - t)))
    print(log[-1], flush=True)
for loc in OBS:
    out = f'{OUT}/observed/{loc}.parquet'
    if os.path.exists(out): print(loc, 'observed exists', flush=True); continue
    t = time.time(); rows = []; nb = 0; fail = 0
    for m0 in pd.date_range('2021-10-01', '2026-11-01', freq='MS'):
        f = f'{OUT}/observed/parts/{loc}__{m0:%Y%m}.txt'; m1 = m0 + pd.offsets.MonthBegin(1)
        if not os.path.exists(f):
            txt = get(f'{U}?loc={loc}&source=observed&unit=waterlevel&tstart={m0:%Y%m%d%H%M}&tstop={m1:%Y%m%d%H%M}')
            if txt.startswith('#FAILED'): fail += 1; continue
            open(f, 'w').write(txt); time.sleep(0.5)
        nb += os.path.getsize(f); rows += [(pd.Timestamp(v), x) for v, x, _ in parse(open(f).read())]
    df = pd.DataFrame(rows, columns=['time', 'value_m']).drop_duplicates('time').sort_values('time'); df.to_parquet(out, index=False)
    log.append(dict(kind='observed', loc=loc, source='observed', requests=62, failed=fail, bytes=nb, rows=len(df), first=str(df.time.min()) if len(df) else '', last=str(df.time.max()) if len(df) else '', seconds=round(time.time() - t))); print(log[-1], flush=True)
if log: L = pd.DataFrame(log); L.to_csv(f'{OUT}/_log.csv', mode='a', index=False, header=not os.path.exists(f'{OUT}/_log.csv')); print(f"total {L.bytes.sum() / 1e6:.1f} MB in {int(L.requests.sum())} requests")
print('MATROOS_DONE', flush=True)
