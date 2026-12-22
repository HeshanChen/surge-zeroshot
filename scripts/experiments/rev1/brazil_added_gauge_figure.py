"""Supplementary Fig. 9: skill at Brazilian gauges when Imbituba is added to training.

Every run is drawn as its skill minus the mean of the runs without Imbituba:
  top row     never-trained gauges, windows later than the Imbituba training data of the cut record:
              a Arraial do Cabo, b Ubatuba, c the two together, d Tramandai on the SiMCosta record
  bottom row  never-trained gauges, windows inside the period of the cut record: e Macae, f Ubatuba, g the two together;
              h Imbituba itself on its windows later than the cut record
Inputs
  outputs/rev1/brazil/timesplit_imbituba_to2016_runs.csv
      scripts/experiments/rev1/brazil_timesplit.py --base v2final rev1_A1 rev1_A2 rev1_A3 --full rev1_F1 rev1_F2 rev1_F3
          --cut rev1_G1 rev1_G2 rev1_G3 --never 'Arraial do Cabo' Ubatuba Macae --out imbituba_to2016
  outputs/rev1/brazil/tramandai_dense_runs.csv and tramandai_dense_windows.npz
      scripts/experiments/rev1/brazil_tramandai_dense.py: the same ten runs on every hourly window of the SiMCosta record
      (over all leads: 23 to 29% without Imbituba, 28 to 32% with its whole record)
Checked here before drawing: every hourly window at Tramandai, with its 208-h context and the 120-h padding of the
class 'after', lies later than the last training hour of the cut Imbituba record.
Usage: python3 scripts/experiments/rev1/brazil_added_gauge_figure.py
Output: outputs/rev1/paper_figures/brazil_added_gauge.png and .pdf, and brazil_added_gauge_values.csv (what is drawn)
"""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..'))
import sys, os, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ROOT = _ROOT; sys.path.insert(0, f'{ROOT}/scripts/figures'); from pubstyle import apply, save_pub, PAL, W2, MM, panel_label
O = f'{ROOT}/outputs/rev1/brazil'; OUTDIR = f'{ROOT}/outputs/rev1/paper_figures'; OUT = 'brazil_added_gauge'; PAD = 120
apply(); LEADS = [4, 8, 12, 24, 48]; KEYS = [f'{L} h' for L in LEADS]; x = np.arange(len(LEADS))
R = pd.read_csv(f'{O}/timesplit_imbituba_to2016_runs.csv')
assert not R.gauge.str.contains('Tramandai').any(), 'the short IOC relay at Tramandai is in the table'
D = pd.read_csv(f'{O}/tramandai_dense_runs.csv'); DG = {'baseline': 'base', 'F (Imbituba, whole record)': 'full', 'G (Imbituba to 2016)': 'cut'}
assert set(D.group) == set(DG), sorted(set(D.group)); D['grp'] = D.group.map(DG)

# class of the Tramandai windows: all later than the cut Imbituba record. Checked where the cut record and the per-window store exist
# (they are rebuilt by the processing scripts and by brazil_tramandai_dense.py); the count of hourly windows is 23,234.
NDENSE = 23234
if os.path.exists(f'{O}/tramandai_dense_windows.npz') and os.path.exists(f'{ROOT}/data/rev1/brazil/surge/imbituba-718-bra-ibge_screened_to2016.parquet'):
    EX = pd.read_csv(f'{ROOT}/catalog/extra_train_imbituba_to2016.csv').iloc[0]; s = pd.read_parquet(EX.surge)['surge']; s = s.where(s.abs() < 4); e = pd.read_parquet(EX.era5)
    if e.index.tz is None: e.index = e.index.tz_localize('UTC')
    for c in e.columns: e[c] = pd.to_numeric(e[c], errors='coerce')
    TEND = int(pd.DataFrame({'surge': s}).join(e, how='inner').dropna().index.values.astype('datetime64[h]').astype('int64').max())
    issue = np.load(f'{O}/tramandai_dense_windows.npz')['issue'].astype('int64'); NDENSE = len(issue)
    assert ((issue - 207 - PAD) > TEND).all(), 'a Tramandai window is not later than the cut record'
    print(f"cut Imbituba record ends {np.datetime64(TEND, 'h')}; Tramandai: {NDENSE:,} hourly windows, issued {np.datetime64(int(issue.min()), 'h')} to {np.datetime64(int(issue.max()), 'h')}, all of the class 'after'")
GROUPS = [('base', PAL['grey']), ('full', PAL['verm']), ('cut', PAL['blue'])]; NRUN = {k: R[R.group == k].run.nunique() for k, _ in GROUPS}
assert {k: int((D.grp == k).sum()) for k, _ in GROUPS} == NRUN, 'the two tables do not hold the same runs per group'
tog = lambda cls: next(g for g in R[R.cls == cls].gauge.unique() if 'together' in g)
assert tog('after').endswith('(Arraial do Cabo, Ubatuba)') and tog('concurrent').endswith('(Ubatuba, Macae)'), (tog('after'), tog('concurrent'))
PANELS = [[('after', 'Arraial do Cabo', 'Arraial do Cabo'), ('after', 'Ubatuba', 'Ubatuba'), ('after', tog('after'), 'The two together'), ('dense', 'Tramandai', 'Tramandaí')],
          [('concurrent', 'Macae', 'Macaé'), ('concurrent', 'Ubatuba', 'Ubatuba'), ('concurrent', tog('concurrent'), 'The two together'), ('after', 'Imbituba', 'Imbituba')]]

def mat(cls, gauge, grp):                                     # runs x leads, skill in % of persistence RMSE
    if cls == 'dense': return D[D.grp == grp][KEYS].to_numpy(float)
    T = R[(R.cls == cls) & (R.gauge == gauge) & (R.group == grp)]; runs = list(dict.fromkeys(T.run))
    return np.array([[float(T[(T.run == r) & (T.row == k)].skill.iloc[0]) for k in KEYS] for r in runs])
def windows(cls, gauge):
    return f'{NDENSE:,} hourly windows' if cls == 'dense' else f"{int(R[(R.cls == cls) & (R.gauge == gauge)].windows.iloc[0]):,} windows"

fig, axs = plt.subplots(2, 4, figsize=(W2, 116 * MM), gridspec_kw=dict(hspace=0.84, wspace=0.42)); k = 0; lim = []; vals = []
for r in range(2):
    for c in range(4):
        cls, gauge, title = PANELS[r][c]; ax = axs[r, c]; ref = mat(cls, gauge, 'base').mean(0); letter = 'abcdefgh'[k]; k += 1
        for grp, col in GROUPS:
            M = mat(cls, gauge, grp) - ref; assert len(M) == NRUN[grp], (gauge, grp, len(M))
            ax.fill_between(x, M.min(0), M.max(0), color=col, alpha=0.22, lw=0)
            for row in M: ax.plot(x, row, color=col, lw=0.55, marker='o', ms=1.6, alpha=0.7)
            ax.plot(x, M.mean(0), color=col, lw=1.5, marker='o', ms=3.0, zorder=3 if grp != 'base' else 2); lim += [M.min(), M.max()]
            for j, key in enumerate(KEYS): vals.append(dict(panel=letter, title=title, windows=windows(cls, gauge), group=grp, lead=key, baseline_mean=round(float(ref[j]), 2), min=round(float(M[:, j].min()), 2), mean=round(float(M[:, j].mean()), 2), max=round(float(M[:, j].max()), 2)))
        ax.set_xticks(x); ax.set_xticklabels(LEADS); ax.set_xlim(-0.35, len(LEADS) - 0.65); ax.axhline(0, color='k', lw=0.5, ls=(0, (3, 2))); ax.set_xlabel('Lead time (h)')
        ax.set_title(title, fontsize=7.5); panel_label(ax, letter, dx=-0.30, dy=1.17)
        ax.text(0.97, 0.04, windows(cls, gauge), transform=ax.transAxes, ha='right', va='bottom', fontsize=6.3, color='0.35')
    axs[r, 0].set_ylabel('Skill minus baseline mean\n(points)')
y0, y1 = 5 * np.floor((min(lim) - 2) / 5), 5 * np.ceil((max(lim) + 2) / 5)
for ax in axs.ravel(): ax.set_ylim(y0, y1)
def header(r, c0, c1, text):                                  # a rule with a heading above panels c0..c1 of row r
    b0, b1 = axs[r, c0].get_position(), axs[r, c1].get_position(); y = b0.y1 + 0.080
    fig.text(b0.x0 - 0.035, y + 0.012, text, fontsize=7.5, fontweight='bold', ha='left', va='bottom'); fig.add_artist(plt.Line2D([b0.x0 - 0.035, b1.x1], [y, y], color='k', lw=0.6, transform=fig.transFigure))
header(0, 0, 3, 'Never-trained gauges, evaluation windows later than the Imbituba training data of the cut record')
header(1, 0, 2, 'Never-trained gauges, windows inside the period of the cut record'); header(1, 3, 3, 'Imbituba, later windows')
runs = lambda n: f"{n} run{'s' if n != 1 else ''}"
h = [plt.Line2D([], [], color=PAL['verm'], lw=1.5, marker='o', ms=3.0), plt.Line2D([], [], color=PAL['blue'], lw=1.5, marker='o', ms=3.0), plt.Line2D([], [], color=PAL['grey'], lw=1.5, marker='o', ms=3.0), plt.Rectangle((0, 0), 1, 1, color='0.5', alpha=0.24, lw=0)]
fig.legend(h, [f"Imbituba added, whole record 2001 to 2026 ({runs(NRUN['full'])})", f"Imbituba added, record up to 2016 only ({runs(NRUN['cut'])})", f"Baseline recipe ({runs(NRUN['base'])})", 'Range over runs; thin lines: single runs; thick line: mean'],
           loc='lower center', ncol=2, bbox_to_anchor=(0.5, -0.075), handlelength=2.2, columnspacing=2.4, labelspacing=0.6)
os.makedirs(OUTDIR, exist_ok=True); save_pub(fig, f'{OUTDIR}/{OUT}', dpi=400); pd.DataFrame(vals).to_csv(f'{OUTDIR}/{OUT}_values.csv', index=False)
print(f'y range {y0:.0f} to {y1:.0f} points; wrote {OUTDIR}/{OUT}.png, .pdf and {OUT}_values.csv')
