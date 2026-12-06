"""Revision-1 run summary: one line per finished run, the reproduction gate, paired comparisons, numeric file comparison.

Every number comes from the per-gauge tables written by scripts/eval_full.py (continuous windows, 84 marine test gauges).
Skill = 100 * (1 - mean gauge RMSE of the model / mean gauge RMSE of persistence), as in the manuscript. Intervals are 95%
region-block bootstrap intervals (11 ocean regions as in scripts/bootstrap_cis.py, 4,000 redraws, seed 0).

  python3 scripts/experiments/rev1/rev1_summary.py                         table of every outputs/eval_full_lstmq_rev1_*_cont.csv
  python3 scripts/experiments/rev1/rev1_summary.py --repro NEW OLD         largest absolute difference between two per-gauge tables (exit 3 above --tol)
  python3 scripts/experiments/rev1/rev1_summary.py --gate NEW REF          reproduction gate: 8-h and pooled skill of NEW within --gate_pts of REF (exit 3 if not)
  python3 scripts/experiments/rev1/rev1_summary.py --pair A B              paired comparison A minus B on the gauges both tables hold
Tags are the part of the file name between 'eval_full_' and '.csv' (for example lstmq_rev1_A1_cont).
"""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..'))
import sys, glob, os, argparse
import numpy as np, pandas as pd
ROOT = _ROOT; B = 4000
ap = argparse.ArgumentParser()
ap.add_argument('--repro', nargs=2, metavar=('NEW', 'OLD')); ap.add_argument('--tol', type=float, default=0.005)
ap.add_argument('--gate', nargs=2, metavar=('NEW', 'REF')); ap.add_argument('--gate_pts', type=float, default=1.5)
ap.add_argument('--pair', nargs=2, metavar=('A', 'B'))
args = ap.parse_args()
sa = pd.read_csv(f'{ROOT}/catalog/static_attributes.csv').set_index('name')

def region(n):                                            # identical to scripts/bootstrap_cis.py
    la, lo = sa.loc[n, 'lat'], sa.loc[n, 'lon']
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
def continent(n):                                         # identical to scripts/audit2_numbers.py (Table 1 grouping)
    cc = n.split('-')[-2]; base = n.split('-')[0]
    if cc in ('jpn', 'mys', 'omn', 'mdv'): return 'Asia'
    if base in ('fuerteventura', 'lapalma', 'arrecife', 'funchal') or cc in ('sen', 'ken', 'zaf'): return 'Africa'
    if cc in ('swe', 'dnk', 'nor', 'irl', 'est', 'esp', 'prt') or base in ('nice', 'saint_nazaire', 'dunkerque', 'weymouth', 'holyhead'): return 'Europe'
    if cc in ('usa', 'can', 'mex'): return 'N. America'
    if cc == 'aus': return 'Oceania'
    if cc in ('arg', 'bra', 'per', 'chl') or base == 'stanley': return 'S. America'
    return 'Pacific islands'

def load(tag):
    return pd.read_csv(f'{ROOT}/outputs/eval_full_{tag}.csv').set_index('stn')
def sk(d, m='r8', p='p8'):
    return 100*(1-d[m].mean()/d[p].mean()) if len(d) else float('nan')
def boot(d, stat):
    rng = np.random.default_rng(0); blocks = d.groupby(d.index.map(region)).indices; keys = list(blocks); out = []
    for _ in range(B):
        pick = rng.choice(len(keys), len(keys), replace=True); out.append(stat(d.iloc[np.concatenate([blocks[keys[k]] for k in pick])]))
    lo, hi = np.nanpercentile(out, [2.5, 97.5]); return stat(d), lo, hi
def fmt(v): return f'{v[0]:+6.2f} [{v[1]:+6.2f}, {v[2]:+6.2f}]'

if args.repro:
    a, b = load(args.repro[0]), load(args.repro[1]); cols = [c for c in b.columns if c in a.columns]
    same_rows = list(a.index) == list(b.index)
    j = a[cols].join(b[cols], rsuffix='_old', how='inner'); num = [c for c in cols if pd.api.types.is_numeric_dtype(b[c])]
    dmax = max(float((j[c]-j[c+'_old']).abs().max()) for c in num)
    worst = max(num, key=lambda c: float((j[c]-j[c+'_old']).abs().max()))
    ok = same_rows and len(j) == len(b) and dmax <= args.tol
    print(f'REPRO {args.repro[0]} vs {args.repro[1]}: gauges {len(a)} vs {len(b)}, same order {same_rows}; largest absolute difference {dmax:.6f} (column {worst}); '
          f'8-h skill {sk(a):.3f} vs {sk(b):.3f}; pooled {sk(a, "rmse_p", "prmse_p"):.3f} vs {sk(b, "rmse_p", "prmse_p"):.3f} -> {"PASS" if ok else "FAIL"} (tolerance {args.tol})')
    sys.exit(0 if ok else 3)

if args.gate:
    a, b = load(args.gate[0]), load(args.gate[1])
    d8 = sk(a)-sk(b); dp = sk(a, 'rmse_p', 'prmse_p')-sk(b, 'rmse_p', 'prmse_p'); ok = abs(d8) <= args.gate_pts and abs(dp) <= args.gate_pts and len(a) == len(b)
    print(f'GATE {args.gate[0]} vs {args.gate[1]}: gauges {len(a)} vs {len(b)}; 8-h skill {sk(a):.2f} vs {sk(b):.2f} (difference {d8:+.2f}); '
          f'pooled skill {sk(a, "rmse_p", "prmse_p"):.2f} vs {sk(b, "rmse_p", "prmse_p"):.2f} (difference {dp:+.2f}); tolerance {args.gate_pts} points -> {"PASS" if ok else "FAIL"}')
    sys.exit(0 if ok else 3)

if args.pair:
    a, b = load(args.pair[0]), load(args.pair[1]); j = a.join(b, rsuffix='_b', how='inner')
    print(f'PAIR {args.pair[0]} minus {args.pair[1]}: {len(j)} gauges in both (of {len(a)} and {len(b)})')
    leads = [c[1:] for c in a.columns if c[0] == 'r' and c[1:].isdigit() and f'r{c[1:]}_b' in j.columns]
    for L in leads + ['pooled']:
        m, p = (f'r{L}', f'p{L}') if L != 'pooled' else ('rmse_p', 'prmse_p')
        sa_, sb_ = boot(j, lambda d: sk(d, m, p)), boot(j, lambda d: sk(d, m+'_b', p+'_b'))
        dd = boot(j, lambda d: sk(d, m, p)-sk(d, m+'_b', p+'_b')); dr = boot(j, lambda d: (d[m]-d[m+'_b']).mean())
        print(f'  lead {L:>6}: skill A {fmt(sa_)} | skill B {fmt(sb_)} | A-B {fmt(dd)} points | RMSE A-B {dr[0]:+.3f} [{dr[1]:+.3f}, {dr[2]:+.3f}] cm | A lower at {(j[m] < j[m+"_b"]).sum()}/{len(j)} gauges')
    for L in [c[1:-2] for c in a.columns if c.startswith('s') and c.endswith('_m') and c[:-2]+'_m_b' in j.columns]:
        js = j.dropna(subset=[f's{L}_m', f's{L}_m_b'])
        if len(js) >= 5:
            dd = boot(js, lambda d: sk(d, f's{L}_m', f's{L}_p')-sk(d, f's{L}_m_b', f's{L}_p_b'))
            print(f'  storm windows, lead {L}: skill A {sk(js, f"s{L}_m", f"s{L}_p"):+.2f} | skill B {sk(js, f"s{L}_m_b", f"s{L}_p_b"):+.2f} | A-B {fmt(dd)} points | {len(js)} gauges, {int(js.n_storm.sum())} and {int(js.n_storm_b.sum())} storm windows')
    sys.exit(0)

rows = []
for f in sorted(glob.glob(f'{ROOT}/outputs/eval_full_lstmq_rev1_*_cont.csv')):
    tag = os.path.basename(f)[len('eval_full_'):-4]; d = load(tag); eu = d[[continent(n) == 'Europe' for n in d.index]]
    s8, spool = boot(d, lambda x: sk(x)), boot(d, lambda x: sk(x, 'rmse_p', 'prmse_p'))
    r = dict(tag=tag, n=len(d), skill8=round(s8[0], 2), skill8_lo=round(s8[1], 2), skill8_hi=round(s8[2], 2), pooled=round(spool[0], 2), pooled_lo=round(spool[1], 2), pooled_hi=round(spool[2], 2),
             skill24=round(sk(d, 'r24', 'p24'), 2) if 'r24' in d else np.nan, nnse8=round(float(d.n8.mean()), 3), rmse8_cm=round(float(d.r8.mean()), 3), pers8_cm=round(float(d.p8.mean()), 3),
             beat_pers=int((d.rmse_p < d.prmse_p).sum()), europe_n=len(eu), europe_skill8=round(sk(eu), 2))
    if 's8_m' in d:
        ds = d.dropna(subset=['s8_m']); r.update(storm8=round(sk(ds, 's8_m', 's8_p'), 2), storm_gauges=len(ds), storm_windows=int(ds.n_storm.sum()))
        if 'pkcov' in d: dk = d.dropna(subset=['pkcov']); r.update(q99_peak_cov=round(100*float(np.average(dk.pkcov, weights=dk.n_storm)), 1))
    rows.append(r)
if not rows: print('no finished rev1 evaluations yet'); sys.exit(0)
t = pd.DataFrame(rows); os.makedirs(f'{ROOT}/outputs/rev1', exist_ok=True); t.to_csv(f'{ROOT}/outputs/rev1/summary.tsv', sep='\t', index=False)
pd.set_option('display.width', 260); pd.set_option('display.max_columns', 40); print(t.to_string(index=False)); print('\nwrote outputs/rev1/summary.tsv')
