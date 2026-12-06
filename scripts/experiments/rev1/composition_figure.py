"""Figure: the composition experiment repeated (C1-C10), every training run a dot.

Two arms of 298 training gauges each, scored on the paper's 84 test gauges (continuous windows):
  diverse      five new country-stratified draws, seeds 1-5 (C1-C5)
  two-country  the 298 gauges of the United States and Japan, seeds 1-5 (C6-C10; the set is exhaustive, only the seed changes)
Open markers: the single runs of the submitted manuscript (diverse draw and two-country set); their archived tables hold
leads up to 12 h and all leads together, so no marker is drawn at 24 and 48 h.
a  all 84 test gauges    b  the 18 European test gauges (grouping of Table 1)
Skill = 100 * (1 - mean gauge RMSE / mean gauge persistence RMSE), read from outputs/eval_full_lstmq_<tag>_cont.csv.
Usage: python3 scripts/experiments/rev1/composition_figure.py [--out rev1_composition_c1_c10] [--outdir DIR]
Output: outputs/rev1/figures/<out>.png/.pdf and outputs/rev1/composition_c1_c10_runs.csv
"""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..'))
import sys, os, re, argparse, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ROOT = _ROOT; sys.path.insert(0, f'{ROOT}/scripts/figures'); from pubstyle import apply, save_pub, PAL, W2, MM, panel_label
ap = argparse.ArgumentParser(); ap.add_argument('--out', default='rev1_composition_c1_c10'); ap.add_argument('--outdir', default=f'{ROOT}/outputs/rev1/figures'); args = ap.parse_args()
apply()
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
DIV = [f'rev1_C{s}' for s in range(1, 6)]; TWO = [f'rev1_C{s}' for s in range(6, 11)]; SUB = {'div': 'v2c298strat', 'two': 'v2c298usjp'}
T = {t: rd(t) for t in DIV + TWO + list(SUB.values())}; st = list(T[DIV[0]].index); eu = [n for n in st if continent(n) == 'Europe']
KEYS = [('4 h', 'r4', 'p4'), ('8 h', 'r8', 'p8'), ('12 h', 'r12', 'p12'), ('24 h', 'r24', 'p24'), ('48 h', 'r48', 'p48'), ('All leads', 'rmse_p', 'prmse_p')]
def sk(t, g, m, p):
    d = T[t].loc[g]; return 100 * (1 - d[m].mean() / d[p].mean()) if m in d.columns else np.nan
rows = [dict(run=t, arm='diverse' if t in DIV else ('two-country' if t in TWO else 'submitted'), gauges=gl, lead=k, skill=round(sk(t, g, m, p), 2))
        for gl, g in [('all 84', st), (f'Europe {len(eu)}', eu)] for k, m, p in KEYS for t in DIV + TWO + list(SUB.values())]
pd.DataFrame(rows).to_csv(f'{ROOT}/outputs/rev1/composition_c1_c10_runs.csv', index=False)
fig, axs = plt.subplots(1, 2, figsize=(W2, 70 * MM), sharey=True, gridspec_kw=dict(wspace=0.08)); x = np.arange(len(KEYS))
for k, (ax, (title, g)) in enumerate(zip(axs, [('All 84 test gauges', st), (f'The {len(eu)} European test gauges', eu)])):
    for arm, col, dx in [(DIV, PAL['blue'], -0.14), (TWO, PAL['verm'], 0.14)]:
        M = np.array([[sk(t, g, m, p) for _, m, p in KEYS] for t in arm])
        for j in range(len(KEYS)):
            ax.plot([x[j] + dx, x[j] + dx], [M[:, j].min(), M[:, j].max()], color=col, lw=3.4, alpha=0.30, solid_capstyle='butt'); ax.plot(np.full(len(arm), x[j] + dx), M[:, j], 'o', color=col, ms=2.9, alpha=0.9, mew=0)
    for key, col, dx in [('div', PAL['blue'], -0.30), ('two', PAL['verm'], 0.30)]:
        v = np.array([sk(SUB[key], g, m, p) for _, m, p in KEYS]); ax.plot(x + dx, v, 's', mfc='white', mec=col, ms=3.4, mew=0.9)
    ax.axhline(0, color='k', lw=0.5, ls=(0, (3, 2))); ax.set_xticks(x); ax.set_xticklabels([k_ for k_, _, _ in KEYS]); ax.set_xlim(-0.6, len(KEYS) - 0.4); ax.set_xlabel('Lead time'); ax.set_title(title, fontsize=7.5)
    panel_label(ax, 'ab'[k], dx=-0.11 if k == 0 else -0.04, dy=1.10)
axs[0].set_ylabel('Skill over persistence (%)'); axs[0].set_ylim(-40, 45)
h = [plt.Line2D([], [], color=PAL['blue'], marker='o', ms=2.9, lw=3.4, alpha=0.8), plt.Line2D([], [], color=PAL['verm'], marker='o', ms=2.9, lw=3.4, alpha=0.8), plt.Line2D([], [], color='0.3', marker='s', mfc='white', ms=3.4, lw=0)]
fig.legend(h, ['298 gauges from 49 to 51 countries (5 draws)', '298 gauges of the United States and Japan (5 seeds)', 'Submitted single runs'],
           loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.13), handlelength=2.0, columnspacing=1.8)
os.makedirs(args.outdir, exist_ok=True); save_pub(fig, f'{args.outdir}/{args.out}', dpi=400); print(f'wrote {args.outdir}/{args.out}.png and .pdf, outputs/rev1/composition_c1_c10_runs.csv')
