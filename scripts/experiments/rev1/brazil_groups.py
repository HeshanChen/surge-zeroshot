"""Two groups of training runs compared at the Brazilian gauges and at the 84 test gauges.

Group 'base': runs of the recipe of the full model, no Brazilian gauge in training (the full model, A1-A3).
Group 'new':  runs with Imbituba added to training (F1-F3).
For every gauge and lead the table gives each group's minimum, mean and maximum skill over runs, the difference of the
group means, whether the two ranges are separate, and the exact two-sided permutation p-value of the difference of means
(all ways of splitting the runs into two groups of these sizes; with 4 and 4 runs the smallest possible value is 2/70).
The unit of replication is the training run, so the test covers run-to-run variation of training. It does not cover the
sampling of windows at a gauge.
Skill = 100 * (1 - RMSE / persistence RMSE) at a gauge; at the 84 test gauges 100 * (1 - mean gauge RMSE / mean gauge
persistence RMSE), as in the manuscript.
Usage: python3 scripts/experiments/rev1/brazil_groups.py --base v2final rev1_A1 rev1_A2 rev1_A3 --new rev1_F1 rev1_F2 rev1_F3 [--out NAME]
Output: outputs/rev1/brazil/groups_<NAME>.csv
"""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..'))
import sys, os, argparse, itertools, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
ROOT = _ROOT; OUT = f'{ROOT}/outputs/rev1/brazil'
ap = argparse.ArgumentParser(); ap.add_argument('--base', nargs='+', required=True); ap.add_argument('--new', nargs='+', required=True); ap.add_argument('--out', default='added_vs_base'); args = ap.parse_args()
base = [t for t in args.base if os.path.exists(f'{OUT}/eval_{t}.csv')]; new = [t for t in args.new if os.path.exists(f'{OUT}/eval_{t}.csv')]
missing = [t for t in args.base + args.new if t not in base + new]
if missing: print('not evaluated yet, left out:', missing)
E = {t: pd.read_csv(f'{OUT}/eval_{t}.csv').set_index('gauge') for t in base + new}; LEADS = [4, 8, 12, 24, 48]
def perm_p(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float); allv = np.r_[a, b]; n = len(allv); obs = b.mean() - a.mean(); cnt = tot = 0
    for idx in itertools.combinations(range(n), len(b)):
        m = np.zeros(n, bool); m[list(idx)] = True; d = allv[m].mean() - allv[~m].mean(); tot += 1; cnt += abs(d) >= abs(obs) - 1e-12
    return cnt / tot
rows = []
def add(gauge, trained, key, a, b, windows=None):
    rows.append(dict(gauge=gauge, in_training_of_new=trained, row=key, windows=windows, base_runs=len(a), new_runs=len(b), base_min=round(min(a), 1), base_mean=round(float(np.mean(a)), 1), base_max=round(max(a), 1),
                     new_min=round(min(b), 1), new_mean=round(float(np.mean(b)), 1), new_max=round(max(b), 1), d_mean=round(float(np.mean(b) - np.mean(a)), 1),
                     base_sd=round(float(np.std(a, ddof=1)), 1) if len(a) > 1 else None, separate='above' if min(b) > max(a) else ('below' if max(b) < min(a) else 'overlap'),
                     perm_p=round(perm_p(a, b), 3) if len(a) > 1 and len(b) > 1 else None))
for g in E[base[0]].index:
    tr = [bool(E[t].loc[g].get('in_training', False)) for t in new]; trained = 'all' if all(tr) else ('none' if not any(tr) else 'some')
    for key, col in [(f'{L} h', f'skill{L}') for L in LEADS] + [('pooled', 'skill_pooled'), ('p99 windows 8 h', 'skill8_p99_windows')]:
        a = [float(E[t].loc[g, col]) for t in base]; b = [float(E[t].loc[g, col]) for t in new]
        if np.isfinite(a + b).all(): add(g, trained, key, a, b, int(E[base[0]].loc[g, 'windows']))
# combined rows over the Brazilian gauges that no run in either group was trained on: skill = 100 * (1 - mean gauge RMSE / mean gauge
# persistence RMSE), the manuscript's convention, recomputed from the saved windows (eval_<tag>_windows.npz)
COMPOSITES = {'Never trained, south and south-east coast (4 gauges)': ['Tramandai', 'Ubatuba', 'Arraial do Cabo', 'Macae'],
              'Never trained, 500 or more windows (3 gauges)': ['Ubatuba', 'Arraial do Cabo', 'Macae']}
havew = lambda t: os.path.exists(f'{OUT}/eval_{t}_windows.npz')
if all(havew(t) for t in base + new):
    Z = {t: np.load(f'{OUT}/eval_{t}_windows.npz') for t in base + new}
    def rp(t, g, L):                                           # RMSE and persistence RMSE of one run at one gauge; L = None for all 48 leads
        pred, tru, pers = Z[t][f'{g}__pred'], Z[t][f'{g}__tru'], Z[t][f'{g}__pers']
        if L is None: return np.sqrt(np.mean((pred - tru) ** 2)), np.sqrt(np.mean((pers[:, None] - tru) ** 2))
        return np.sqrt(np.mean((pred[:, L - 1] - tru[:, L - 1]) ** 2)), np.sqrt(np.mean((pers - tru[:, L - 1]) ** 2))
    def comp(t, gs, L): v = np.array([rp(t, g, L) for g in gs]); return 100 * (1 - v[:, 0].mean() / v[:, 1].mean())
    for name, gs in COMPOSITES.items():
        gs = [g for g in gs if g in E[base[0]].index and not any(bool(E[t].loc[g].get('in_training', False)) for t in base + new)]
        if len(gs) < 2: continue
        for key, L in [(f'{L} h', L) for L in LEADS] + [('pooled', None)]:
            add(name, 'composite', key, [comp(t, gs, L) for t in base], [comp(t, gs, L) for t in new], int(sum(E[base[0]].loc[g, 'windows'] for g in gs)))
else: print('combined rows left out: a windows file is missing for', [t for t in base + new if not havew(t)])
have = lambda t: os.path.exists(f'{OUT}/eval84_{t}.csv'); b84, n84 = [t for t in base if have(t)], [t for t in new if have(t)]
if b84 and n84:
    T = {t: pd.read_csv(f'{OUT}/eval84_{t}.csv').mean(numeric_only=True) for t in b84 + n84}
    for key, m, p in [(f'{L} h', f'r{L}', f'p{L}') for L in LEADS] + [('pooled', 'rmse_p', 'prmse_p')]:
        add('84 test gauges', 'none', key, [100 * (1 - T[t][m] / T[t][p]) for t in b84], [100 * (1 - T[t][m] / T[t][p]) for t in n84])
    if len(n84) < len(new): print('84-gauge table not ready for:', [t for t in new if t not in n84])
G = pd.DataFrame(rows); G.to_csv(f'{OUT}/groups_{args.out}.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40); pd.set_option('display.max_rows', 300)
print(f'base runs: {base}\nnew runs:  {new}\nskill in % of persistence RMSE; d_mean = mean of new minus mean of base, in points')
print(G.drop(columns=['base_runs', 'new_runs']).to_string(index=False))
ns = G[(G.in_training_of_new == 'none') & (G.gauge != '84 test gauges') & G.row.isin([f'{L} h' for L in LEADS] + ['pooled'])]
print(f"\ngauges never trained on: {len(ns)} gauge-by-lead cells; new group entirely above base in {int((ns.separate == 'above').sum())}, entirely below in {int((ns.separate == 'below').sum())}, overlapping in {int((ns.separate == 'overlap').sum())}")
print(f'wrote outputs/rev1/brazil/groups_{args.out}.csv')
