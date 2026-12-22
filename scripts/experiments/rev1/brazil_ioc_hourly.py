"""Hourly reduction of the raw IOC Sea Level Station Monitoring Facility telemetry downloaded for Brazil
(data/raw/rev1/ioc_brazil/{full,south}/<code>.parquet: stime UTC, slevel m, sensor). Telemetry is not quality controlled.
Per level sensor (battery and switch channels are dropped):
  1. samples more than 1 m from the 3-h running median are removed (gross errors);
  2. the reference level of a sensor can change by metres at maintenance visits, so the record is cut where the daily
     median changes by more than 0.5 m and each piece is referred to its own median;
  3. hourly value = mean of the samples within +-30 min of the hour, kept when at least a third of the expected samples
     are present (expected from the sensor's usual sampling step).
Output: data/rev1/brazil/ioc_hourly/<code>.parquet with <sensor>_mean, <sensor>_n per sensor.   Usage: ... <sub>/<code> [...]
"""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..'))
import sys, os, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
ROOT = _ROOT; OUT = f'{ROOT}/data/rev1/brazil/ioc_hourly'; os.makedirs(OUT, exist_ok=True)
# SiMCosta radar gauges relayed to the IOC facility report the distance from the instrument to the water: the value falls when
# the sea rises. Shown by the Imbituba pair (SiMCosta 'tuba' against the IBGE gauge in the same port, November 2025: hourly
# correlation -0.989 at zero lag) and by Tramandai against Imbituba (day-scale surge -0.79 as downloaded).
# After the common outage of 2025-12-03 to 2026-04-23 the same feeds carry the level: the tidal phases turn by 180 degrees
# across the outage at all three gauges (Imbituba M2 150 -> 329 deg against 154 deg at the IBGE gauge; Tramandai O1 97 -> 279;
# Rio Grande O1 111 -> 286). Sao Jose do Norte starts after the change.
RANGE_CODES = {'trai', 'tuba', 'rig2'}; RANGE_UNTIL = pd.Timestamp('2026-02-01', tz='UTC')
for a in sys.argv[1:]:
    sub, code = a.split('/'); d = pd.read_parquet(f'{ROOT}/data/raw/rev1/ioc_brazil/{sub}/{code}.parquet'); res = {}
    for sen, g in d.groupby('sensor'):
        if sen in ('bat', 'sw1', 'sw2', 'bwl', 'stp', 'atm', 'wls') or len(g) < 5000: continue
        s = g.set_index('stime').slevel.sort_index(); s = s[~s.index.duplicated()].dropna()
        if code in RANGE_CODES: s = s.where(s.index >= RANGE_UNTIL, -s)   # radar range (distance to the water) until the feed changed
        step = float(s.index.to_series().diff().dt.total_seconds().round().mode().iloc[0]); exp = 3600 / step
        s = s[(s - s.rolling('3h', min_periods=5).median()).abs() <= 1.0]
        dm = s.resample('1D').median().dropna(); cuts = list(dm.index[dm.diff().abs() > 0.5]); seg = pd.Series(np.searchsorted(np.array(cuts, dtype='datetime64[ns]'), s.index.values.astype('datetime64[ns]'), side='right'), index=s.index)
        s = s - s.groupby(seg).transform('median')
        hr = (s.index + pd.Timedelta(minutes=30)).floor('h'); gg = s.groupby(hr); n = gg.count(); m = gg.mean().where(n >= max(2, exp / 3))
        res[f'{sen}_mean'] = m; res[f'{sen}_n'] = n; res[f'{sen}_seg'] = seg.groupby(hr).first()
        print(f'{code} {sen}: {len(s)} samples, step {step:.0f} s, {len(cuts)} level changes above 0.5 m, {int(m.notna().sum())} hours = {m.notna().sum() / 8766:.2f} yr, {str(m.dropna().index.min())[:10]} to {str(m.dropna().index.max())[:10]}', flush=True)
    if not res: print(code, 'no level sensor'); continue
    h = pd.DataFrame(res); h = h.reindex(pd.date_range(h.index.min(), h.index.max(), freq='1h')); h.index.name = 'date_time'; h.to_parquet(f'{OUT}/{code}.parquet')
