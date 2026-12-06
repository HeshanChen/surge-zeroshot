"""Table: the composition experiment repeated (C1-C10), range of the five runs of each arm (feeds Supplementary Table 10a,
sitab:comp part a, through scripts/experiments/rev1/make_si_tables.py table_comp).

It reads the per-gauge tables that scripts/experiments/rev1/composition_figure.py reads (that script writes the per-run file
composition_c1_c10_runs.csv).
Reads outputs/eval_full_lstmq_<tag>_cont.csv (84 marine test gauges, continuous windows) for
  diverse arm      rev1_C1 ... rev1_C5   five new country-stratified draws of 298 gauges, seeds 1-5
  two-country arm  rev1_C6 ... rev1_C10  the 298 USA and Japan gauges, seeds 1-5
  references       v2c298strat (submitted diverse run), v2c298usjp (submitted two-country run)
Gauge groups: all 84 test gauges; the 18 European test gauges by continent() below (the grouping of Table 1).
Leads: 8 h (r8/p8), 24 h (r24/p24), 48 h (r48/p48), all leads (rmse_p/prmse_p).
Skill of a run = 100 * (1 - mean gauge RMSE / mean gauge persistence RMSE) over the gauges of the group, unrounded.
Columns (every number rounded to 2 decimals only at the end, from the unrounded run skills):
  diverse_min / diverse_mean / diverse_max   lowest, mean, highest skill of C1-C5
  two_min / two_mean / two_max               the same for C6-C10
  gap_worst_div_minus_best_two               diverse_min - two_max (worst diverse run minus best two-country run)
  two_runs_positive                          number of C6-C10 runs with skill > 0
  submitted diverse, submitted two-country   skill of the two reference runs; their archived tables hold no 24-h or 48-h
                                             columns, so those cells are empty
Usage: python3 scripts/experiments/rev1/composition_summary.py [--outdir DIR]
Output: <outdir>/composition_c1_c10.csv (default outdir outputs/rev1)
"""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..'))
import os, argparse
import numpy as np, pandas as pd
ROOT = _ROOT
ap = argparse.ArgumentParser(); ap.add_argument('--outdir', default=f'{ROOT}/outputs/rev1'); args = ap.parse_args()
def continent(n):                                         # grouping of Table 1 (as in scripts/audit2_numbers.py)
    cc = n.split('-')[-2]; base = n.split('-')[0]
    if cc in ('jpn', 'mys', 'omn', 'mdv'): return 'Asia'
    if base in ('fuerteventura', 'lapalma', 'arrecife', 'funchal') or cc in ('sen', 'ken', 'zaf'): return 'Africa'
    if cc in ('swe', 'dnk', 'nor', 'irl', 'est', 'esp', 'prt') or base in ('nice', 'saint_nazaire', 'dunkerque', 'weymouth', 'holyhead'): return 'Europe'
    if cc in ('usa', 'can', 'mex'): return 'N. America'
    if cc == 'aus': return 'Oceania'
    if cc in ('arg', 'bra', 'per', 'chl') or base == 'stanley': return 'S. America'
    return 'Pacific islands'
rd = lambda t: pd.read_csv(f'{ROOT}/outputs/eval_full_lstmq_{t}_cont.csv').set_index('stn')
DIV = [f'rev1_C{s}' for s in range(1, 6)]; TWO = [f'rev1_C{s}' for s in range(6, 11)]
REF = [('submitted diverse', 'v2c298strat'), ('submitted two-country', 'v2c298usjp')]
T = {t: rd(t) for t in DIV + TWO + [r for _, r in REF]}; st = list(T[DIV[0]].index); eu = [n for n in st if continent(n) == 'Europe']
for t in T: assert sorted(T[t].index) == sorted(st), t
KEYS = [('8 h', 'r8', 'p8'), ('24 h', 'r24', 'p24'), ('48 h', 'r48', 'p48'), ('all leads', 'rmse_p', 'prmse_p')]
def sk(t, g, m, p):
    d = T[t].loc[g]; return 100 * (1 - d[m].mean() / d[p].mean()) if m in d.columns else np.nan
rows = []
for gl, g in [(f'all {len(st)} test gauges', st), (f'European test gauges ({len(eu)})', eu)]:
    for L, m, p in KEYS:
        a = np.array([sk(t, g, m, p) for t in DIV]); b = np.array([sk(t, g, m, p) for t in TWO])
        r = dict(gauges=gl, lead=L, diverse_min=a.min(), diverse_mean=a.mean(), diverse_max=a.max(), two_min=b.min(), two_mean=b.mean(), two_max=b.max(),
                 gap_worst_div_minus_best_two=a.min() - b.max(), two_runs_positive=int((b > 0).sum()))
        for lab, t in REF: r[lab] = sk(t, g, m, p)
        rows.append({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()})
os.makedirs(args.outdir, exist_ok=True); out = f'{args.outdir}/composition_c1_c10.csv'; S = pd.DataFrame(rows); S.to_csv(out, index=False)
pd.set_option('display.width', 250); print(S.to_string(index=False)); print(f'wrote {out}')
