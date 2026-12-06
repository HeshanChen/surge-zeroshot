"""Figure and table: the 760-gauge checks of revision 1 on the paper's 84 test gauges.

Everything is read from the canonical per-gauge tables outputs/eval_full_lstmq_rev1_<TAG>_cont.csv (scripts/eval_full.py).
Skill = 100 * (1 - mean gauge RMSE / mean gauge persistence RMSE). Baseline runs: the submitted model (S0) and three
retrainings of the same recipe with seeds 1 to 3 (A1 to A3). Each panel shows a change in skill in points:
  a  every baseline run minus the mean of the four (run-to-run spread)
  b  D1 (precipitation input set to zero in training and evaluation) minus the baseline mean
  c  the submitted model scored with per-gauge scalars taken from the other half of each record, minus the same model
     scored with scalars from the whole record (same weights, so the 95% region-block interval applies; 4,000 redraws, seed 0)
  d  B1 (trained without 2012-2014) minus the baseline mean, scored inside 2012-2014 with scalars from outside those years
  e  B1 minus the baseline mean over the whole record
The grey band is the range of the four baseline runs around their mean under the same scoring.
Usage: python3 scripts/experiments/rev1/rev1_checks_figure.py [--out rev1_checks_760] [--outdir DIR]
Output: outputs/rev1/figures/<out>.png/.pdf and outputs/rev1/checks_760.csv
"""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..'))
import sys, os, argparse, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ROOT = _ROOT; sys.path.insert(0, f'{ROOT}/scripts/figures'); from pubstyle import apply, save_pub, PAL, W2, MM, panel_label
ap = argparse.ArgumentParser(); ap.add_argument('--out', default='rev1_checks_760'); ap.add_argument('--outdir', default=f'{ROOT}/outputs/rev1/figures'); args = ap.parse_args()
apply(); B = 4000; sa = pd.read_csv(f'{ROOT}/catalog/static_attributes.csv').set_index('name')
def region(n):                                            # identical to scripts/bootstrap_cis.py and scripts/experiments/rev1/rev1_summary.py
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
load = lambda tag: pd.read_csv(f'{ROOT}/outputs/eval_full_lstmq_rev1_{tag}_cont.csv').set_index('stn')
sk = lambda d, m, p: 100 * (1 - d[m].mean() / d[p].mean())
def boot(d, stat):
    rng = np.random.default_rng(0); blocks = d.groupby(d.index.map(region)).indices; keys = list(blocks); out = []
    for _ in range(B):
        pick = rng.choice(len(keys), len(keys), replace=True); out.append(stat(d.iloc[np.concatenate([blocks[keys[k]] for k in pick])]))
    lo, hi = np.nanpercentile(out, [2.5, 97.5]); return stat(d), lo, hi
KEYS = [('4 h', 'r4', 'p4'), ('8 h', 'r8', 'p8'), ('12 h', 'r12', 'p12'), ('24 h', 'r24', 'p24'), ('36 h', 'r36', 'p36'), ('48 h', 'r48', 'p48'), ('all leads', 'rmse_p', 'prmse_p')]
XL = ['4', '8', '12', '24', '36', '48', 'all']; x = np.arange(len(KEYS)); BASE = ['S0', 'A1', 'A2', 'A3']; NAME = {'S0': 'submitted model', 'A1': 'seed 1', 'A2': 'seed 2', 'A3': 'seed 3'}
def skills(tag):
    d = load(tag); v = [sk(d, m, p) for _, m, p in KEYS]; ds = d.dropna(subset=['s8_m']); return v + [sk(ds, 's8_m', 's8_p')], len(d), int(d.nwin.sum()), int(ds.n_storm.sum())
rows = []
def block(label, suffix, tests):
    """baseline runs and experiments under one scoring; returns (baseline matrix, {test: vector})"""
    M = []
    for t in BASE:
        v, n, nw, ns = skills(t + suffix); M.append(v); rows.append(dict(scoring=label, run=f'{t} ({NAME[t]})', group='baseline', gauges=n, windows=nw, storm_windows=ns, **{k: round(a, 2) for k, a in zip([k[0] for k in KEYS] + ['storm windows 8 h'], v)}))
    M = np.array(M); T = {}
    rows.append(dict(scoring=label, run='baseline mean', group='baseline', **{k: round(a, 2) for k, a in zip([k[0] for k in KEYS] + ['storm windows 8 h'], M.mean(0))}))
    rows.append(dict(scoring=label, run='baseline minimum', group='baseline', **{k: round(a, 2) for k, a in zip([k[0] for k in KEYS] + ['storm windows 8 h'], M.min(0))}))
    rows.append(dict(scoring=label, run='baseline maximum', group='baseline', **{k: round(a, 2) for k, a in zip([k[0] for k in KEYS] + ['storm windows 8 h'], M.max(0))}))
    for t, nm in tests:
        v, n, nw, ns = skills(t + suffix); T[t] = np.array(v); cols = [k[0] for k in KEYS] + ['storm windows 8 h']
        rows.append(dict(scoring=label, run=f'{t} ({nm})', group='experiment', gauges=n, windows=nw, storm_windows=ns, **{k: round(a, 2) for k, a in zip(cols, v)}))
        rows.append(dict(scoring=label, run=f'{t} minus baseline mean', group='difference', **{k: round(a, 2) for k, a in zip(cols, T[t] - M.mean(0))}))
        rows.append(dict(scoring=label, run=f'{t} position', group='difference', **{k: ('above all four' if a > hi else 'below all four' if a < lo else 'inside the range') for k, a, lo, hi in zip(cols, T[t], M.min(0), M.max(0))}))
    return M, T
Mf, Tf = block('whole record, scalars from the whole record', '', [('D1', 'no precipitation input'), ('B1', 'trained without 2012-2014')])
Mb, Tb = block('inside 2012-2014, scalars from outside those years', '_y1214', [('B1', 'trained without 2012-2014')])
# cross-fitted scalars: same weights, paired region-block interval
a, b = load('S0_crossfit'), load('S0'); j = a.join(b, rsuffix='_b', how='inner'); CF = []
for k, m, p in KEYS:
    CF.append(boot(j, lambda d: sk(d, m, p) - sk(d, m + '_b', p + '_b')))
js = j.dropna(subset=['s8_m', 's8_m_b']); CF.append(boot(js, lambda d: sk(d, 's8_m', 's8_p') - sk(d, 's8_m_b', 's8_p_b'))); CF = np.array(CF); cols = [k[0] for k in KEYS] + ['storm windows 8 h']
rows.append(dict(scoring='scalars from the other half of each record', run='S0 (submitted model)', group='experiment', gauges=len(a), windows=int(a.nwin.sum()), storm_windows=int(a.dropna(subset=['s8_m']).n_storm.sum()), **{k: round(sk(a, m, p), 2) for k, m, p in KEYS}))
rows.append(dict(scoring='scalars from the other half of each record', run='minus whole-record scalars', group='difference', **{k: round(v, 2) for k, v in zip(cols, CF[:, 0])}))
rows.append(dict(scoring='scalars from the other half of each record', run='95% interval, lower', group='difference', **{k: round(v, 2) for k, v in zip(cols, CF[:, 1])}))
rows.append(dict(scoring='scalars from the other half of each record', run='95% interval, upper', group='difference', **{k: round(v, 2) for k, v in zip(cols, CF[:, 2])}))
rows.append(dict(scoring='scalars from the other half of each record', run='gauges with lower RMSE than under whole-record scalars', group='difference', **{k: f"{int((j[m] < j[m + '_b']).sum())} of {len(j)}" for k, m, p in KEYS}))
os.makedirs(f'{ROOT}/outputs/rev1', exist_ok=True); R = pd.DataFrame(rows); R.to_csv(f'{ROOT}/outputs/rev1/checks_760.csv', index=False)
pd.set_option('display.width', 280); pd.set_option('display.max_columns', 40); pd.set_option('display.max_rows', 200); print(R.drop(columns=['group']).to_string(index=False))
# run-to-run spread at single gauges over the four baseline runs (context for any per-gauge statement)
sp = {}
for k, m, p_ in [('8 h', 'r8', 'p8'), ('24 h', 'r24', 'p24'), ('all leads', 'rmse_p', 'prmse_p')]:
    Sg = pd.DataFrame({t: 100 * (1 - load(t)[m] / load(t)[p_]) for t in BASE}); sp[f'{k} min'] = Sg.min(1).round(1); sp[f'{k} max'] = Sg.max(1).round(1); sp[f'{k} range'] = (Sg.max(1) - Sg.min(1)).round(1)
SP = pd.DataFrame(sp); SP.to_csv(f'{ROOT}/outputs/rev1/checks_760_gauge_spread.csv')
print('\nrange over the four baseline runs at single gauges: ' + '; '.join(f"{k}: median {SP[f'{k} range'].median():.1f}, 90th percentile {SP[f'{k} range'].quantile(.9):.1f}, largest {SP[f'{k} range'].max():.1f} ({SP[f'{k} range'].idxmax().split('-')[0]}), above 5 points at {int((SP[f'{k} range'] > 5).sum())} of {len(SP)} gauges" for k in ['8 h', '24 h', 'all leads']))
# ---- figure ----
fig, axs = plt.subplots(2, 3, figsize=(W2, 118 * MM), gridspec_kw=dict(hspace=0.78, wspace=0.36)); axs = axs.ravel(); n = len(KEYS)
def band(ax, M):
    d = M[:, :n] - M[:, :n].mean(0); ax.fill_between(x[:6], d.min(0)[:6], d.max(0)[:6], color=PAL['grey'], alpha=0.30, lw=0)
    ax.fill_between([x[6] - 0.22, x[6] + 0.22], [d.min(0)[6]] * 2, [d.max(0)[6]] * 2, color=PAL['grey'], alpha=0.30, lw=0); return d
def line(ax, v, colour, **kw):
    ax.plot(x[:6], v[:6], color=colour, marker='o', **kw); ax.plot(x[6:7], v[6:7], color=colour, marker='o', **kw)
def dress(ax, title, letter):
    ax.axhline(0, color='k', lw=0.5, ls=(0, (3, 2))); ax.axvline(5.5, color='0.8', lw=0.5); ax.set_xticks(x); ax.set_xticklabels(XL); ax.set_xlim(-0.45, n - 0.55); ax.set_ylim(-2.6, 2.6); ax.set_yticks([-2, -1, 0, 1, 2])
    ax.set_title(title, fontsize=7.5, linespacing=1.15); ax.set_xlabel('Lead time (h)'); panel_label(ax, letter, dx=-0.20, dy=1.22)
d = band(axs[0], Mf)
for i, t in enumerate(BASE): line(axs[0], d[i], PAL['black'] if t == 'S0' else PAL['grey'], lw=1.3 if t == 'S0' else 0.8, ms=2.8 if t == 'S0' else 2.0)
dress(axs[0], 'Run-to-run spread:\nfour runs of the final recipe', 'a')
band(axs[1], Mf); line(axs[1], Tf['D1'][:n] - Mf[:, :n].mean(0), PAL['blue'], lw=1.4, ms=3.0); dress(axs[1], 'No precipitation input:\ntrained and scored without it', 'b')
axs[2].errorbar(x, CF[:n, 0], yerr=[CF[:n, 0] - CF[:n, 1], CF[:n, 2] - CF[:n, 0]], color=PAL['orange'], marker='o', ms=3.0, lw=0, elinewidth=0.9, capsize=1.6); axs[2].plot(x[:6], CF[:6, 0], color=PAL['orange'], lw=1.2)
dress(axs[2], 'Same model, scalars from\nthe other half of each record', 'c')
band(axs[3], Mb); line(axs[3], Tb['B1'][:n] - Mb[:, :n].mean(0), PAL['verm'], lw=1.4, ms=3.0); dress(axs[3], 'Trained without 2012–2014:\nscored inside those years', 'd')
band(axs[4], Mf); line(axs[4], Tf['B1'][:n] - Mf[:, :n].mean(0), PAL['verm'], lw=1.4, ms=3.0); dress(axs[4], 'Trained without 2012–2014:\nscored on the whole record', 'e')
for i in (0, 3): axs[i].set_ylabel('Change in skill (points)')
ax = axs[5]; ax.axis('off')
h = [plt.Line2D([], [], color=PAL['black'], lw=1.3, marker='o', ms=2.8), plt.Line2D([], [], color=PAL['grey'], lw=0.8, marker='o', ms=2.0), plt.Rectangle((0, 0), 1, 1, color=PAL['grey'], alpha=0.30, lw=0),
     plt.Line2D([], [], color=PAL['blue'], lw=1.4, marker='o', ms=3.0), plt.Line2D([], [], color=PAL['orange'], lw=1.2, marker='o', ms=3.0), plt.Line2D([], [], color=PAL['verm'], lw=1.4, marker='o', ms=3.0)]
ax.legend(h, ['Submitted model', 'Retrained, seeds 1 to 3', 'Range of these four runs\naround their mean', 'Trained and scored without\nprecipitation, minus that mean', 'Same model, other-half scalars\nminus whole-record scalars;\nbars: 95% interval over regions',
              'Trained without 2012–2014,\nminus that mean'], loc='center left', bbox_to_anchor=(-0.12, 0.5), handlelength=2.2, labelspacing=0.9)
os.makedirs(args.outdir, exist_ok=True); save_pub(fig, f'{args.outdir}/{args.out}', dpi=400); print(f'\nwrote {args.outdir}/{args.out}.png and .pdf, and outputs/rev1/checks_760.csv')
