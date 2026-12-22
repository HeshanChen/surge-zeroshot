"""Hourly reduction of the SiMCosta archive record of the Tramandai radar gauge.

Input: data/raw/rev1/simcosta_tramandai/SIMCOSTA_Tramandai_LEVEL_2017-03-29_2026-12-05.json, downloaded from the
SiMCosta data portal (dados.simcosta.furg.br, Maregrafos, Tramandai - RS, Dados Maregraficos, all four variables, JSON) on
2026-12-05. Variables: instantaneous and averaged water level above an arbitrary zero, instantaneous and averaged distance
from the instrument; timestamps in UTC. The archive is not quality controlled.
Steps, the same as for the IOC telemetry (scripts/experiments/rev1/brazil_ioc_hourly.py):
  0. variable: the water level. In every year of the file level + distance = 15.000 m, so the level rises with the sea and
     no sign has to be assumed. The averaged level (present from 2024) is used where it exists, the instantaneous one
     elsewhere; both are reduced separately as well, for comparison.
  1. samples more than 1 m from the 3-h running median are removed (gross errors);
  2. the record is cut where the daily median changes by more than 0.5 m (datum shifts) and each piece is referred to its
     own median;
  3. hourly value = mean of the samples within +-30 min of the hour, kept when at least a third of the expected samples
     are present. The sampling step is 15, 10 or 1 min in different years, so the expected number is taken from the
     median step of that day.
Output: data/rev1/brazil/simcosta_hourly/tramandai.parquet           hourly: level_mean, level_n, inst_mean, avg_mean, seg
        data/rev1/brazil/level/tramandai-simcosta-bra.parquet        column obser (m), hourly UTC, as the other level files
        outputs/rev1/brazil/simcosta_tramandai_years.csv             one row per year
Usage: python3 -I scripts/experiments/rev1/brazil_simcosta_hourly.py
"""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..'))
import json, os, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
ROOT = _ROOT; SRC = f'{ROOT}/data/raw/rev1/simcosta_tramandai/SIMCOSTA_Tramandai_LEVEL_2017-03-29_2026-12-05.json'
os.makedirs(f'{ROOT}/data/rev1/brazil/simcosta_hourly', exist_ok=True)
d = pd.DataFrame(json.load(open(SRC, encoding='utf-8-sig'))); d['t'] = pd.to_datetime(d.timestamp, utc=True); d = d.sort_values('t').drop_duplicates('t').set_index('t')
INST, AVG, DIST = 'water_level_arbitrary_zero', 'avg_water_level_arbitrary_zero', 'water_distance_instrument_zero'
for c in (INST, AVG, DIST): d[c] = pd.to_numeric(d[c], errors='coerce')
b = d[d[INST].notna() & d[DIST].notna()]; tot = b[INST] + b[DIST]; assert abs(tot.median() - 15.0) < 1e-6 and tot.quantile([.01, .99]).sub(15).abs().max() < 0.01, 'level + distance is not 15 m'
print(f'{len(d):,} records, {d.index.min()} to {d.index.max()}; level + distance = 15.000 m in {len(b):,} records')
step_day = d.index.to_series().diff().dt.total_seconds().groupby(d.index.floor('D')).median()        # sampling step of each day (s)
def reduce(s, label):
    s = s.dropna(); n0 = len(s); s = s[(s - s.rolling('3h', min_periods=5).median()).abs() <= 1.0]; n1 = len(s)
    dm = s.resample('1D').median().dropna(); cuts = list(dm.index[dm.diff().abs() > 0.5]); seg = pd.Series(np.searchsorted(np.array(cuts, dtype='datetime64[ns]'), s.index.values.astype('datetime64[ns]'), side='right'), index=s.index)
    s = s - s.groupby(seg).transform('median'); hr = (s.index + pd.Timedelta(minutes=30)).floor('h'); g = s.groupby(hr); n = g.count()
    exp = 3600.0 / step_day.reindex(n.index.floor('D')).clip(lower=60, upper=3600).values; m = g.mean().where(n.values >= np.maximum(2, exp / 3))
    print(f'  {label}: {n0:,} samples, {n0 - n1:,} removed as gross errors or without a 3-h median, {len(cuts)} datum cuts {[str(c)[:10] for c in cuts]}, {int(m.notna().sum()):,} hours = {m.notna().sum() / 8766:.2f} yr')
    return m, n, seg.groupby(hr).first()
mi, ni, si = reduce(d[INST], 'instantaneous level'); ma, na, sa_ = reduce(d[AVG], 'averaged level')
h = pd.DataFrame({'inst_mean': mi, 'inst_n': ni, 'avg_mean': ma, 'avg_n': na, 'seg': si}); h = h.reindex(pd.date_range(h.index.min(), h.index.max(), freq='1h')); h.index.name = 'date_time'
both = h.dropna(subset=['inst_mean', 'avg_mean']); df = both.avg_mean - both.inst_mean; off = float(df.median())
print(f'  hours with both: {len(both):,}; averaged minus instantaneous hourly value: median {100 * off:+.2f} cm, s.d. {100 * df.std():.2f} cm, 1st to 99th percentile {100 * df.quantile(.01):+.1f} to {100 * df.quantile(.99):+.1f} cm')
# each variable was referred to its own median, so the two differ by a constant; the averaged series is shifted onto the instantaneous one
h['level_mean'] = (h.avg_mean - off).where(h.avg_mean.notna(), h.inst_mean); h['source'] = np.where(h.avg_mean.notna(), 'avg', np.where(h.inst_mean.notna(), 'inst', ''))
h.to_parquet(f'{ROOT}/data/rev1/brazil/simcosta_hourly/tramandai.parquet'); pd.DataFrame({'obser': h.level_mean}).to_parquet(f'{ROOT}/data/rev1/brazil/level/tramandai-simcosta-bra.parquet')
v = h.level_mean.dropna(); y = h.groupby(h.index.year); hf = h.level_mean.diff().abs()                # hour-to-hour change as a rough measure of noise
T = pd.DataFrame({'hours': y.level_mean.count(), 'share_of_year_pct': (100 * y.level_mean.count() / y.level_mean.size()).round(1), 'from_avg_pct': (100 * y.source.apply(lambda x: (x == 'avg').sum()) / y.level_mean.count().clip(lower=1)).round(1),
                  'median_step_s': step_day.groupby(step_day.index.year).median(), 'level_sd_cm': (100 * y.level_mean.std()).round(1), 'median_abs_hourly_change_cm': (100 * hf.groupby(h.index.year).median()).round(2)})
T.to_csv(f'{ROOT}/outputs/rev1/brazil/simcosta_tramandai_years.csv'); pd.set_option('display.width', 200); print(T.to_string())
print(f'hourly record: {len(v):,} hours = {len(v) / 8766:.2f} yr, {v.index.min()} to {v.index.max()}; wrote data/rev1/brazil/simcosta_hourly/tramandai.parquet and data/rev1/brazil/level/tramandai-simcosta-bra.parquet')
