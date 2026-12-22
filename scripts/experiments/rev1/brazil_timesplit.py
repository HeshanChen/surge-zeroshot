"""Does the gain at the never-trained Brazilian gauges need training data from the same period?

Runs G1-G3 repeat the added-gauge test (F1-F3, scripts/experiments/rev1/run_brazil_added.sh) with the Imbituba training record cut at
the end of 2016 (scripts/experiments/rev1/run_brazil_to2016.sh). Every evaluation window is classed by the cut record; the classes
were fixed before any G result existed:
  after      : the window and --pad hours on both sides lie after the last Imbituba training hour of the cut record
  concurrent : the cut Imbituba record has valid training hours for at least 90% of the window's 256 hours
Windows in between are left out. Three groups of runs are compared on identical windows: the baseline recipe (--base),
Imbituba added with its whole record (--full; its training data cover the 'after' windows as well) and Imbituba added
up to the cut (--cut). Per group: minimum, mean and maximum over runs. Against the baseline: difference of the group
means, whether the ranges are separate, and the exact permutation p with the training run as the unit (as in
scripts/experiments/rev1/brazil_groups.py). The cut group is also compared with the full group.
Gauges together follow the manuscript convention: mean gauge RMSE over mean gauge persistence RMSE.
Usage: python3 scripts/experiments/rev1/brazil_timesplit.py --base v2final rev1_A1 rev1_A2 rev1_A3 --full rev1_F1 rev1_F2 rev1_F3 --cut rev1_G1 rev1_G2 rev1_G3 [--pad 120] [--out NAME] [--never GAUGE ...]
  --never 'Arraial do Cabo' Ubatuba Macae --out imbituba_to2016 leaves out the short IOC relay at Tramandai (87 windows);
  the corrected SiMCosta record of that gauge is scored by scripts/experiments/rev1/brazil_tramandai_dense.py.
Output: outputs/rev1/brazil/timesplit_<NAME>.csv (groups), timesplit_<NAME>_runs.csv (every run), timesplit_<NAME>_windows.csv (window counts)
"""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..'))
import sys, os, argparse, itertools, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
ROOT = _ROOT; OUT = f'{ROOT}/outputs/rev1/brazil'; LEADS = [4, 8, 12, 24, 48]; MINWIN = 30
ap = argparse.ArgumentParser(); ap.add_argument('--base', nargs='+', required=True); ap.add_argument('--full', nargs='*', default=[]); ap.add_argument('--cut', nargs='*', default=[])
ap.add_argument('--pad', type=int, default=120); ap.add_argument('--cut_csv', default=f'{ROOT}/catalog/extra_train_imbituba_to2016.csv'); ap.add_argument('--out', default='imbituba_to2016')
ap.add_argument('--never', nargs='+', default=['Arraial do Cabo', 'Tramandai', 'Ubatuba', 'Macae'], help='never-trained gauges to score and to pool'); args = ap.parse_args()
have = lambda t: os.path.exists(f'{OUT}/eval_{t}_windows.npz'); GR = {k: [t for t in v if have(t)] for k, v in [('base', args.base), ('full', args.full), ('cut', args.cut)]}
miss = sorted(set(args.base + args.full + args.cut) - set(sum(GR.values(), [])))
if miss: print('not evaluated yet, left out:', miss)
# training hours of the cut Imbituba record, rebuilt with the steps of scripts/experiments/rev1/train_extra_gauge.py (seismic mask left out: it removes no hour that matters here)
EX = pd.read_csv(args.cut_csv).iloc[0]; s = pd.read_parquet(EX.surge)['surge']; s = s.where(s.abs() < 4); e = pd.read_parquet(EX.era5)
if e.index.tz is None: e.index = e.index.tz_localize('UTC')
for c in e.columns: e[c] = pd.to_numeric(e[c], errors='coerce')
hrs = pd.DataFrame({'surge': s}).join(e, how='inner').dropna().index.values.astype('datetime64[h]').astype('int64'); TEND = int(hrs.max())
h0, h1 = hrs.min() - 20000, hrs.max() + 20000; grid = np.zeros(h1 - h0 + 1, int); grid[hrs - h0] = 1; cs = np.r_[0, np.cumsum(grid)]
count = lambda a, b: cs[np.clip(b - h0 + 1, 0, len(grid))] - cs[np.clip(a - h0, 0, len(grid))]      # valid training hours in [a, b]
print(f"cut Imbituba record: {len(hrs):,} training hours, {np.datetime64(int(hrs[0]), 'h')} to {np.datetime64(TEND, 'h')}; padding {args.pad} h")
ALL = sum(GR.values(), []); Z = {t: np.load(f'{OUT}/eval_{t}_windows.npz') for t in ALL}; ref = GR['base'][0]
NEVER = list(args.never); GAUGES = [g for g in NEVER + ['Imbituba'] if f'{g}__issue' in Z[ref].files]
MASK = {}; wrows = []
for g in GAUGES:
    t = Z[ref][f'{g}__issue'].astype('int64')
    for tag in ALL: assert (Z[tag][f'{g}__issue'] == t).all(), f'{tag}: windows differ at {g}'
    after = (t - 207 - args.pad) > TEND; conc = (count(t - 207, t + 48) / 256) >= 0.9; assert not (after & conc).any(); MASK[g] = {'after': after, 'concurrent': conc}
    d = lambda m: (str(np.datetime64(int(t[m].min()), 'h'))[:10], str(np.datetime64(int(t[m].max()), 'h'))[:10]) if m.any() else ('', '')
    wrows.append(dict(gauge=g, windows=len(t), after=int(after.sum()), after_first=d(after)[0], after_last=d(after)[1], concurrent=int(conc.sum()), concurrent_first=d(conc)[0], concurrent_last=d(conc)[1], in_between=int((~after & ~conc).sum())))
Wn = pd.DataFrame(wrows); Wn.to_csv(f'{OUT}/timesplit_{args.out}_windows.csv', index=False); print(Wn.to_string(index=False))
def perm_p(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float); allv = np.r_[a, b]; n = len(allv); obs = b.mean() - a.mean(); cnt = tot = 0
    for idx in itertools.combinations(range(n), len(b)):
        m = np.zeros(n, bool); m[list(idx)] = True; dd = allv[m].mean() - allv[~m].mean(); tot += 1; cnt += abs(dd) >= abs(obs) - 1e-12
    return cnt / tot
def rp(t, g, m, L):                                            # RMSE and persistence RMSE of run t at gauge g over the windows in mask m
    pred, tru, pers = Z[t][f'{g}__pred'][m], Z[t][f'{g}__tru'][m], Z[t][f'{g}__pers'][m]
    if L is None: return np.sqrt(np.mean((pred - tru) ** 2)), np.sqrt(np.mean((pers[:, None] - tru) ** 2))
    return np.sqrt(np.mean((pred[:, L - 1] - tru[:, L - 1]) ** 2)), np.sqrt(np.mean((pers - tru[:, L - 1]) ** 2))
sep = lambda a, b: 'above' if min(b) > max(a) else ('below' if max(b) < min(a) else 'overlap')
rows = []; runs = []
def add(gauge, cls, n, key, sk):
    v = {k: [sk(t) for t in GR[k]] for k in GR}; r = dict(gauge=gauge, cls=cls, windows=n, row=key)
    for k in GR: runs.extend(dict(gauge=gauge, cls=cls, windows=n, row=key, group=k, run=t, skill=round(float(x), 3)) for t, x in zip(GR[k], v[k]))
    for k in GR: r.update({f'{k}_min': round(min(v[k]), 1) if v[k] else None, f'{k}_mean': round(float(np.mean(v[k])), 1) if v[k] else None, f'{k}_max': round(max(v[k]), 1) if v[k] else None})
    for k in ('full', 'cut'):
        ok = bool(v[k]); r[f'd_{k}'] = round(float(np.mean(v[k]) - np.mean(v['base'])), 1) if ok else None; r[f'sep_{k}'] = sep(v['base'], v[k]) if ok else None; r[f'p_{k}'] = round(perm_p(v['base'], v[k]), 3) if ok else None
    both = bool(v['full']) and bool(v['cut']); r['d_cut_vs_full'] = round(float(np.mean(v['cut']) - np.mean(v['full'])), 1) if both else None; r['sep_cut_vs_full'] = sep(v['full'], v['cut']) if both else None
    rows.append(r)
KEYS = [(f'{L} h', L) for L in LEADS] + [('pooled', None)]
for cls in ['after', 'concurrent']:
    ok = [g for g in GAUGES if MASK[g][cls].sum() >= MINWIN]
    for g in ok:
        for key, L in KEYS: add(g, cls, int(MASK[g][cls].sum()), key, lambda t, g=g, L=L: (lambda v: 100 * (1 - v[0] / v[1]))(rp(t, g, MASK[g][cls], L)))
    nv = [g for g in ok if g in NEVER]
    if len(nv) > 1:
        for key, L in KEYS:
            def sk(t, L=L): v = np.array([rp(t, g, MASK[g][cls], L) for g in nv]); return 100 * (1 - v[:, 0].mean() / v[:, 1].mean())
            add(f"{len(nv)} never-trained gauges together ({', '.join(nv)})", cls, int(sum(MASK[g][cls].sum() for g in nv)), key, sk)
G = pd.DataFrame(rows); G.to_csv(f'{OUT}/timesplit_{args.out}.csv', index=False); pd.DataFrame(runs).to_csv(f'{OUT}/timesplit_{args.out}_runs.csv', index=False)
pd.set_option('display.width', 320); pd.set_option('display.max_columns', 40); pd.set_option('display.max_rows', 400)
print(f"\nbase runs: {GR['base']}\nfull-record runs: {GR['full']}\ncut-record runs: {GR['cut']}\nskill in % of persistence RMSE; d_* = group mean minus baseline mean, in points; gauges with fewer than {MINWIN} windows in a class are left out of that class")
print(G.to_string(index=False)); print(f'wrote outputs/rev1/brazil/timesplit_{args.out}.csv, timesplit_{args.out}_runs.csv and timesplit_{args.out}_windows.csv')
