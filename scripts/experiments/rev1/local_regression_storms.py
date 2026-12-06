"""Peak capture in storm windows: the model against a regression fitted on the whole record of each test gauge.

Stored forecasts only, nothing is retrained:
  outputs/rev1/dump_S0.npz              the submitted model on the 170,955 evaluation windows (truth, forecast, persistence)
  outputs/rev1/dump_ref_S0windows.npz   regression of surge on pressure and wind stress (with trailing means) fitted at each
                                        test gauge on its whole record, scored hours included, and started from the last
                                        observation (written by scripts/experiments/rev1/baselines_eval.py --dump_ref; in-sample for the
                                        regression, which favours it)
Storm windows = windows whose observed maximum reaches the gauge's 99.9th percentile (the paper's definition).
Peak capture = mean forecast at the hour of the observed peak / mean observed peak, over all storm windows together.
Interval of the difference (model minus regression): region-block bootstrap over gauges (11 ocean regions, 4,000 redraws,
seed 0), as in the paper. The numbers of storm windows and of gauges with storm windows are printed.
Output: outputs/rev1/local_regression_storms.csv
"""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..'))
import numpy as np, pandas as pd
ROOT = _ROOT; O = f'{ROOT}/outputs/rev1'
D = np.load(f'{O}/dump_S0.npz', allow_pickle=True); R = np.load(f'{O}/dump_ref_S0windows.npz', allow_pickle=True)
stn = [str(s) for s in D['stn']]; n = D['n']; off = np.r_[0, np.cumsum(n)]; assert [str(s) for s in R['stn']] == stn and (R['n'] == n).all() and (R['issue'] == D['issue']).all()
tru = D['tru'].astype('float64'); F = dict(model=D['pred'].astype('float64'), regression=R['local'].astype('float64'), persistence=np.repeat(D['pers'].astype('float64')[:, None], 48, 1)); thr = D['thr999']
sa = pd.read_csv(f'{ROOT}/catalog/static_attributes.csv').set_index('name')
def region(s):
    la, lo = sa.loc[s, 'lat'], sa.loc[s, 'lon']
    if 50 <= la <= 72 and 5 <= lo <= 32: return 'Baltic/North Sea'
    if 35 <= la <= 62 and -12 <= lo < 5: return 'W Europe/Iberia'
    if 24 <= la <= 50 and -82 <= lo <= -60: return 'US East/Canada'
    if 30 <= la <= 62 and -130 <= lo <= -115: return 'US/Canada West'
    if 20 <= la <= 50 and 120 <= lo <= 150: return 'Japan/E Asia'
    if -50 <= la <= -10 and 110 <= lo <= 180: return 'Australia/NZ'
    if -40 <= la <= 40 and -20 <= lo <= 65: return 'Africa/Indian Oc'
    if la < 0 and -90 <= lo <= -30: return 'S America'
    if la < 20 and 95 <= lo <= 130: return 'SE Asia'
    if -30 <= la <= 30 and (lo > 150 or lo < -100): return 'Pacific islands'
    return 'other'
G = len(stn); per = []                                   # per gauge: sums needed for every statistic
for g in range(G):
    sl = slice(off[g], off[g + 1]); t = tru[sl]; st = t.max(1) >= float(thr[g]); k = int(st.sum()); row = dict(g=g, n_storm=k)
    if k:
        pk = t[st].argmax(1); row['peak_sum'] = float(t[st][np.arange(k), pk].sum())
        for m, f in F.items(): row[f'{m}_peak_sum'] = float(f[sl][st][np.arange(k), pk].sum())
    per.append(row)
S = [r for r in per if r['n_storm']]; reg = np.array([region(stn[r['g']]) for r in S]); keys = sorted(set(reg)); blocks = [np.where(reg == k)[0] for k in keys]; rng = np.random.default_rng(0)
PICK = [np.concatenate([blocks[j] for j in rng.choice(len(keys), len(keys), replace=True)]) for _ in range(4000)]
def cap(m, idx): return 100 * sum(S[i][f'{m}_peak_sum'] for i in idx) / sum(S[i]['peak_sum'] for i in idx)
allg = np.arange(len(S)); rows = []
print(f"{len(S)} gauges with storm windows, {sum(r['n_storm'] for r in S)} storm windows")
for name, fn in (('peak capture (%)', lambda m, idx: cap(m, idx)),):
    v = {m: fn(m, allg) for m in F}; d = np.array([fn('model', i) - fn('regression', i) for i in PICK]); lo, hi = np.percentile(d, [2.5, 97.5])
    rows.append(dict(measure=name, model=round(v['model'], 2), regression_whole_record=round(v['regression'], 2), persistence=round(v['persistence'], 2), model_minus_regression=round(v['model'] - v['regression'], 2), ci_lo=round(lo, 2), ci_hi=round(hi, 2)))
T = pd.DataFrame(rows); T.to_csv(f'{O}/local_regression_storms.csv', index=False); pd.set_option('display.width', 220); print(T.to_string(index=False))
