"""Table: storms shared with nearby training gauges, inside 2012-2014, for a run trained on those years and one trained
without them (feeds Supplementary Table 13b, through scripts/experiments/rev1/make_si_tables.py, table_sep).

The windows are classed with the code of scripts/experiments/rev1/storm_separation.py.
Reads outputs/rev1/dump_A1_y1214.npz (run A1, trained on all years) and dump_B1_y1214.npz (run B1, same seed, 2012-2014 removed
from training); both are evaluations restricted to windows issued in 2012-2014 (scripts/experiments/rev1/run_must.sh:
--years 2012 2014 --scalars outside); the two dumps hold the same gauges, windows, truth and persistence. Training gauges:
catalog/exp_split_final.csv fold 'train', read with src/data/dataset_v0.load_station (as storm_separation.py).
Windows (one row per window and threshold; a window that reaches the 99.9th percentile appears under both thresholds):
  thr = p99.9   true 48-h maximum >= the gauge's thr999 (the storm windows of storm_separation.py)
  thr = p99     true 48-h maximum >= the gauge's thr99
  true_peak, a_peak, b_peak   truth and A1/B1 forecast at the true peak hour
  a<L>, b<L>, p<L>            A1, B1 and persistence error at lead L = 8, 24, 48 h
  a_all, b_all, p_all         mean squared error over the 48 leads
  shared_<R>                  True if a training gauge within R km (500, 1000) with data in the 48 h before and after the peak
                              hour was at or above its own 99th percentile in those hours ('shared' of storm_separation.py);
                              False = every other class ('not in training nearby')
Summary (per threshold, radius and class):
  windows, gauges; A1_/B1_<8h|24h|48h> = 100 * (1 - rms(error) / rms(persistence error)); _all = 100 * (1 - sqrt(mean a_all) /
  sqrt(mean p_all)); _peak = sum(forecast at peak) / sum(true peak) (a fraction, as storm_separation.py peak_capture)
  B1_minus_A1_<k> = B1 - A1, text '+d.dd [lo, hi]': 95% interval (2.5th and 97.5th percentile) of a bootstrap over test gauges
  as in storm_separation.py: one list of 4,000 redraws (numpy default_rng(0)) of the gauges that have any window, reused for
  every row; in a redraw the windows of the class at each drawn gauge are pooled and the difference recomputed.
  The stored files were written by this script with 4,000 redraws.
Usage: python3 scripts/experiments/rev1/storm_separation_yearblock.py [--outdir DIR] [--nboot 4000]
Output: <outdir>/storm_separation_yearblock.csv and storm_separation_yearblock_windows.csv (default outdir outputs/rev1)
"""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..'))
import sys, os, argparse, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
ROOT = _ROOT; O = f'{ROOT}/outputs/rev1'; sys.path.insert(0, f'{ROOT}/src'); from data.dataset_v0 import load_station
ap = argparse.ArgumentParser(); ap.add_argument('--outdir', default=O); ap.add_argument('--halfwidth', type=int, default=48); ap.add_argument('--nboot', type=int, default=4000); args = ap.parse_args(); B = args.nboot; RADII = (500, 1000)
sa = pd.read_csv(f'{ROOT}/catalog/static_attributes.csv').set_index('name'); sp = pd.read_csv(f'{ROOT}/catalog/exp_split_final.csv'); tr = [n for n in sp[sp.fold == 'train'].name if n in sa.index]
TR = []                                                    # per training gauge: valid hours, hours at or above its 99th percentile
for n in tr:
    a, t = load_station(n, return_time=True)
    if a is None: continue
    TR.append((n, float(sa.loc[n, 'lat']), float(sa.loc[n, 'lon']), t, t[a[:, 0] >= np.percentile(a[:, 0], 99)]))
tla = np.radians([x[1] for x in TR]); tlo = np.radians([x[2] for x in TR]); print(f'{len(TR)} training gauges read', flush=True)
A = dict(np.load(f'{O}/dump_A1_y1214.npz')); Bd = dict(np.load(f'{O}/dump_B1_y1214.npz'))
for k in ('stn', 'n', 'issue', 'tru', 'pers', 'thr999', 'thr99'): assert np.array_equal(A[k], Bd[k]), k
def anyin(arr, lo, hi): i = np.searchsorted(arr, lo); return i < len(arr) and arr[i] <= hi
off = np.r_[0, np.cumsum(A['n'])]; rows = []
for gi, n in enumerate(A['stn']):
    n = str(n); sl = slice(off[gi], off[gi + 1]); tru = A['tru'][sl]; pa, pb, pe, iss = A['pred'][sl], Bd['pred'][sl], A['pers'][sl], A['issue'][sl]
    la, lo = np.radians(float(sa.loc[n, 'lat'])), np.radians(float(sa.loc[n, 'lon'])); dist = 6371 * 2 * np.arcsin(np.sqrt(np.sin((tla - la) / 2) ** 2 + np.cos(la) * np.cos(tla) * np.sin((tlo - lo) / 2) ** 2))
    for thn, thk in (('p99.9', 'thr999'), ('p99', 'thr99')):
        for w in np.where(tru.max(1) >= A[thk][gi])[0]:
            pk = int(tru[w].argmax()); tp = int(iss[w]) + pk + 1; r = dict(stn=n, thr=thn, true_peak=float(tru[w, pk]), a_peak=float(pa[w, pk]), b_peak=float(pb[w, pk]))
            for L in (8, 24, 48): r[f'a{L}'] = float(pa[w, L - 1] - tru[w, L - 1]); r[f'b{L}'] = float(pb[w, L - 1] - tru[w, L - 1]); r[f'p{L}'] = float(pe[w] - tru[w, L - 1])
            r['a_all'] = float(((pa[w] - tru[w]) ** 2).mean()); r['b_all'] = float(((pb[w] - tru[w]) ** 2).mean()); r['p_all'] = float(((pe[w] - tru[w]) ** 2).mean())
            for R in RADII:
                near = np.where(dist <= R)[0]; data = [k for k in near if anyin(TR[k][3], tp - args.halfwidth, tp + args.halfwidth)]
                r[f'shared_{R}'] = bool(any(anyin(TR[k][4], tp - args.halfwidth, tp + args.halfwidth) for k in data))
            rows.append(r)
Wd = pd.DataFrame(rows); os.makedirs(args.outdir, exist_ok=True); Wd.to_csv(f'{args.outdir}/storm_separation_yearblock_windows.csv', index=False)
K = ('8h', '24h', '48h', 'all', 'peak')
def stats(d, k):
    o = {f'{L}h': 100 * (1 - np.sqrt((d[f'{k}{L}'] ** 2).mean()) / np.sqrt((d[f'p{L}'] ** 2).mean())) for L in (8, 24, 48)}
    o['all'] = 100 * (1 - np.sqrt(d[f'{k}_all'].mean()) / np.sqrt(d.p_all.mean())); o['peak'] = d[f'{k}_peak'].sum() / d.true_peak.sum(); return o
gl = Wd.stn.unique(); rng = np.random.default_rng(0); PICK = [rng.choice(gl, len(gl), replace=True) for _ in range(B)]   # bootstrap over test gauges, as storm_separation.py
out = []
for th in ('p99.9', 'p99'):
    for R in RADII:
        for cls in ('shared', 'not in training nearby'):
            d = Wd[(Wd.thr == th) & (Wd[f'shared_{R}'] == (cls == 'shared'))].reset_index(drop=True); a, b = stats(d, 'a'), stats(d, 'b')
            r = dict(threshold=th, radius_km=R, cls=cls, windows=len(d), gauges=d.stn.nunique())
            for k in K: r[f'A1_{k}'] = round(a[k], 2); r[f'B1_{k}'] = round(b[k], 2)
            idx = {g: np.where(d.stn.values == g)[0] for g in gl}; dv = []
            for pk in PICK:
                ii = np.concatenate([idx[g] for g in pk])
                if len(ii): a_, b_ = stats(d.iloc[ii], 'a'), stats(d.iloc[ii], 'b'); dv.append([b_[k] - a_[k] for k in K])
            lo, hi = np.nanpercentile(np.array(dv), [2.5, 97.5], axis=0)
            for i, k in enumerate(K): r[f'B1_minus_A1_{k}'] = f'{b[k] - a[k]:+.2f} [{lo[i]:+.2f}, {hi[i]:+.2f}]'
            out.append(r)
S = pd.DataFrame(out); S.to_csv(f'{args.outdir}/storm_separation_yearblock.csv', index=False); pd.set_option('display.width', 300); pd.set_option('display.max_columns', 40)
print(f'{len(Wd)} window rows at {Wd.stn.nunique()} test gauges'); print(S.to_string(index=False)); print(f'wrote {args.outdir}/storm_separation_yearblock.csv and storm_separation_yearblock_windows.csv')
