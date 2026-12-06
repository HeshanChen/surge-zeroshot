"""Training with the seismic mask restricted to catalogue-confirmed tsunamis.

scripts/train.py is run unchanged; only data.dataset_v0.seismic_mask is replaced in memory. The
replacement masks exactly the hour windows of the manuscript's rule (from 1 h before the earthquake to 72, 96 or 168 h
after it, by magnitude), but only for the (gauge, earthquake) pairs for which the NOAA NCEI catalogue lists a run-up
within 1,000 km of the gauge
(catalog/rev1_seismic_confirmed_pairs.csv from scripts/experiments/rev1/seismic_mask_check.py). It applies to every gauge the trainer
loads: the training fold and the validation fold used to select the checkpoint. Recipe, split and seed are untouched.
Usage: as scripts/train.py (same switches), e.g. --split exp_split_final.csv --tag _rev1_M1 --seed 1
"""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..'))
import sys
import numpy as np, pandas as pd
ROOT = _ROOT; sys.path.insert(0, f'{ROOT}/src')
import data.dataset_v0 as D
CP = pd.read_csv(f'{ROOT}/catalog/rev1_seismic_confirmed_pairs.csv'); CP['t'] = pd.to_datetime(CP.quake_time, utc=True)
# The pairs file keeps the earthquake time to the minute. The window is anchored on the catalogue's own time (to the second),
# as in the manuscript's rule, so that the confirmed mask is an exact subset of the manuscript's mask.
_q = D._quakes()[['time', 'mag']].sort_values('time').rename(columns={'time': 'tq', 'mag': 'mq'})
CP = pd.merge_asof(CP.sort_values('t'), _q, left_on='t', right_on='tq', direction='forward', tolerance=pd.Timedelta(seconds=60))
assert CP.tq.notna().all() and float((CP.mq - CP.mag).abs().max()) < 0.006, 'a confirmed pair does not match the earthquake catalogue'
CP['t'] = CP.tq; BY = {n: g for n, g in CP.groupby('stn')}; CUR = {'name': None}; _load = D.load_station
def seismic_mask(lat, lon, index):                         # the single definition; scripts/experiments/rev1/eval_full_confirmedmask.py imports it from here
    m = pd.Series(False, index=index); g = BY.get(CUR['name'])
    if g is None: return m
    for t, mag in zip(g.t, g.mag):
        h = 168 if mag >= 8.0 else (96 if mag >= 7.5 else 72); m.loc[t - pd.Timedelta(hours=1):t + pd.Timedelta(hours=h)] = True      # same window as data.dataset_v0.seismic_mask
    return m
def load_station(name, return_time=False):
    CUR['name'] = name; return _load(name, return_time=return_time)
D.seismic_mask = seismic_mask; D.load_station = load_station
if __name__ == '__main__':
    print(f'CONFIRMED-MASK TRAINING: seismic mask limited to {len(CP)} catalogue-confirmed (gauge, earthquake) pairs at {len(BY)} gauges', flush=True)
    src = open(f'{ROOT}/scripts/train.py').read(); assert src.count('from data.dataset_v0 import load_station, ROOT') == 1
    exec(compile(src, f'{ROOT}/scripts/train.py', 'exec'))
