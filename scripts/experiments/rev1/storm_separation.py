"""Were the test gauges' storms also recorded at nearby TRAINING gauges, and does the skill depend on it?

Splits are spatial, so a storm that hits a test gauge can also be in the training data of a neighbouring gauge. Each storm
window of the canonical evaluation (true 48-h maximum at or above the gauge's 99.9th percentile; scripts/eval_full.py dump)
is classed by what the training gauges within R km recorded in the 48 hours before and after the peak hour:
  shared      at least one training gauge within R km was at or above its own 99th percentile
  not shared  training gauges within R km had data then, and none reached its 99th percentile
  no data     training gauges exist within R km but none has data in those hours
  none near   no training gauge within R km
The first class is 'the same storm was in the training data nearby'; the other three are not. Skill in a class =
100 * (1 - RMSE of the model / RMSE of persistence) over all its windows and the leads asked, and peak capture = mean
forecast at the true peak hour / mean true peak. Intervals: bootstrap over test gauges (4,000 redraws, seed 0).
Usage: python3 scripts/experiments/rev1/storm_separation.py [--radius 500 1000] [--halfwidth 48]
Output: outputs/rev1/storm_separation.csv, storm_separation_windows.csv
"""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..'))
import sys, os, argparse, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
ROOT = _ROOT; O = f'{ROOT}/outputs/rev1'; sys.path.insert(0, f'{ROOT}/src'); from data.dataset_v0 import load_station
ap = argparse.ArgumentParser(); ap.add_argument('--radius', type=float, nargs='+', default=[500, 1000]); ap.add_argument('--halfwidth', type=int, default=48); ap.add_argument('--dump', default='S0'); args = ap.parse_args(); H = 48; B = 4000
sa = pd.read_csv(f'{ROOT}/catalog/static_attributes.csv').set_index('name'); sp = pd.read_csv(f'{ROOT}/catalog/exp_split_final.csv'); tr = [n for n in sp[sp.fold == 'train'].name if n in sa.index]
TR = []                                                    # per training gauge: valid hours, hours at or above its 99th percentile
for n in tr:
    a, t = load_station(n, return_time=True)
    if a is None: continue
    TR.append((n, float(sa.loc[n, 'lat']), float(sa.loc[n, 'lon']), t, t[a[:, 0] >= np.percentile(a[:, 0], 99)]))
tla = np.radians([x[1] for x in TR]); tlo = np.radians([x[2] for x in TR]); print(f'{len(TR)} training gauges read', flush=True)
D = dict(np.load(f'{O}/dump_{args.dump}.npz')); off = np.r_[0, np.cumsum(D['n'])]; rows = []
def anyin(arr, lo, hi): i = np.searchsorted(arr, lo); return i < len(arr) and arr[i] <= hi
for gi, n in enumerate(D['stn']):
    n = str(n); sl = slice(off[gi], off[gi + 1]); tru = D['tru'][sl]; st = np.where(tru.max(1) >= D['thr999'][gi])[0]
    if not len(st): continue
    la, lo = np.radians(float(sa.loc[n, 'lat'])), np.radians(float(sa.loc[n, 'lon'])); dist = 6371 * 2 * np.arcsin(np.sqrt(np.sin((tla - la) / 2) ** 2 + np.cos(la) * np.cos(tla) * np.sin((tlo - lo) / 2) ** 2))
    for w in st:
        pk = int(tru[w].argmax()); tp = int(D['issue'][sl][w]) + pk + 1; r = dict(stn=n, issue=int(D['issue'][sl][w]), peak_lead=pk + 1, true_peak_cm=float(tru[w, pk]), point_at_peak=float(D['pred'][sl][w, pk]), q99_at_peak=float(D['q99'][sl][w, pk]), pers=float(D['pers'][sl][w]), nearest_training_km=round(float(dist.min()), 0))
        for L in (8, 24, 48): r[f'e{L}'] = float(D['pred'][sl][w, L - 1] - tru[w, L - 1]); r[f'p{L}'] = float(D['pers'][sl][w] - tru[w, L - 1])
        r['se_all'] = float(((D['pred'][sl][w] - tru[w]) ** 2).mean()); r['sp_all'] = float(((D['pers'][sl][w] - tru[w]) ** 2).mean())
        for R in args.radius:
            near = np.where(dist <= R)[0]; cls = 'none near'
            if len(near):
                data = [k for k in near if anyin(TR[k][3], tp - args.halfwidth, tp + args.halfwidth)]; cls = 'no data'
                if data: cls = 'shared' if any(anyin(TR[k][4], tp - args.halfwidth, tp + args.halfwidth) for k in data) else 'not shared'
            r[f'class_{R:g}km'] = cls; r[f'training_gauges_{R:g}km'] = int(len(near))
        rows.append(r)
Wd = pd.DataFrame(rows); Wd.to_csv(f'{O}/storm_separation_windows.csv', index=False); gl = Wd.stn.unique(); rng = np.random.default_rng(0); PICK = [rng.choice(gl, len(gl), replace=True) for _ in range(B)]; idx = {g: np.where(Wd.stn.values == g)[0] for g in gl}
def stats(d):
    o = dict(windows=len(d), gauges=d.stn.nunique())
    if not len(d): return o
    for L in (8, 24, 48): o[f'skill_{L}h'] = 100 * (1 - np.sqrt((d[f'e{L}'] ** 2).mean()) / np.sqrt((d[f'p{L}'] ** 2).mean()))
    o['skill_all_leads'] = 100 * (1 - np.sqrt(d.se_all.mean()) / np.sqrt(d.sp_all.mean())); o['peak_capture'] = d.point_at_peak.sum() / d.true_peak_cm.sum(); o['q99_covers_peak_pct'] = 100 * (d.q99_at_peak >= d.true_peak_cm).mean(); o['mean_true_peak_cm'] = d.true_peak_cm.mean(); return o
out = []
for R in args.radius:
    c = f'class_{R:g}km'; Wd[f'seen_{R:g}'] = np.where(Wd[c] == 'shared', 'shared', 'not in training nearby')
    for col, classes in ((c, ['shared', 'not shared', 'no data', 'none near']), (f'seen_{R:g}', ['not in training nearby'])):
        for cl in classes:
            m = (Wd[col] == cl).values; s = stats(Wd[m]); r = dict(radius_km=R, cls=cl, **{k: (round(v, 2) if isinstance(v, float) else v) for k, v in s.items()})
            if m.sum() >= 30:
                bs = [stats(Wd.iloc[np.concatenate([idx[g][m[idx[g]]] for g in pk])]) for pk in PICK]
                for k in ('skill_8h', 'skill_24h', 'skill_all_leads', 'peak_capture'): v = [b[k] for b in bs if k in b]; r[f'{k}_lo'], r[f'{k}_hi'] = np.round(np.nanpercentile(v, [2.5, 97.5]), 2)
            out.append(r)
    m1 = (Wd[c] == 'shared').values; dv = []
    for pk in PICK:
        ii = np.concatenate([idx[g] for g in pk]); a_, b_ = stats(Wd.iloc[ii[m1[ii]]]), stats(Wd.iloc[ii[~m1[ii]]])
        if 'skill_8h' in a_ and 'skill_8h' in b_: dv.append([a_[k] - b_[k] for k in ('skill_8h', 'skill_24h', 'skill_all_leads', 'peak_capture')])
    a_, b_ = stats(Wd[m1]), stats(Wd[~m1]); lo, hi = np.nanpercentile(np.array(dv), [2.5, 97.5], axis=0)
    out.append(dict(radius_km=R, cls='difference: shared minus not in training nearby', windows=len(Wd), gauges=Wd.stn.nunique(), **{k: round(a_[k] - b_[k], 2) for k in ('skill_8h', 'skill_24h', 'skill_all_leads', 'peak_capture')}, **{f'{k}_lo': round(lo[i], 2) for i, k in enumerate(('skill_8h', 'skill_24h', 'skill_all_leads', 'peak_capture'))}, **{f'{k}_hi': round(hi[i], 2) for i, k in enumerate(('skill_8h', 'skill_24h', 'skill_all_leads', 'peak_capture'))}))
S = pd.DataFrame(out); S.to_csv(f'{O}/storm_separation.csv', index=False); pd.set_option('display.width', 300); pd.set_option('display.max_columns', 40)
print(f'{len(Wd)} storm windows at {Wd.stn.nunique()} test gauges; nearest training gauge: median {Wd.drop_duplicates("stn").nearest_training_km.median():.0f} km'); print(S.to_string(index=False)); print('\nwrote outputs/rev1/storm_separation.csv and storm_separation_windows.csv')
