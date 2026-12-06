"""Fig. 5 (skill against the number of training gauges; Fig. 4 of the submitted version) for the revision (2026-12-05).
Adapted copy of scripts/figures/plot_scaling.py with the continuous windows: same evaluation files and logs.
Changes: the x-axis label states the
logarithmic scale, panel c reads "99.9th percentile" (submitted: the code name p99.9), "@8 h" reads "at 8 h".
Panel d gives peak capture in percent of the peak height, as the text does.
-> outputs/rev1/paper_figures/scaling_figure_cont.pdf (+ preview png)
"""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..'))
import sys, re, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, f'{_ROOT}/scripts/figures')
import matplotlib; matplotlib.use('Agg')
from pubstyle import apply, PAL, panel_label
apply()
OUT = f'{_ROOT}/outputs/rev1/paper_figures'; TEXTW = 6.9      # text width of the manuscript (in)
import pandas as pd
import matplotlib.pyplot as plt
ROOT = _ROOT
SUF = '_cont'                                      # continuous windows, as in the paper

RUNGS = [(64,'v2g64'),(128,'v2g128'),(256,'v2g256'),(384,'v2g384'),(512,'v2g512'),(640,'v2g640'),(760,'v2final')]
N=[]; pooled=[]; at8=[]; hw=[]; cap=[]
for n_, tag in RUNGS:
    d = pd.read_csv(f'{ROOT}/outputs/eval_full_lstmq_{tag}{SUF}.csv')
    sk = lambda m,p: 100*(d[p].mean()-d[m].mean())/d[p].mean()
    log = open(f'{ROOT}/outputs/eval_full_lstmq_{tag}{SUF}.log').read()
    hwm = re.search(r'p99\.9\s+\d+\s+([\d.]+)\s+([\d.]+)', log.split('timestep-level')[1])
    N.append(n_); pooled.append(sk('rmse_p','prmse_p')); at8.append(sk('r8','p8'))
    hw.append(100*(float(hwm.group(2))-float(hwm.group(1)))/float(hwm.group(2)))
    cap.append(100 * float(re.search(r'capture ([\d.]+)\n  persist', log).group(1)))      # in percent of the peak height, as in the text

fig, axes = plt.subplots(2, 2, figsize=(TEXTW, 3.5)); axes = list(axes.flat)
panels = [('Pooled skill against persistence (%)', pooled), ('Skill at 8 h (%)', at8),
          ('High-water skill, hours above the 99.9th percentile (%)', hw), ('Peak capture (% of peak height)', cap)]
for ax, (title, y) in zip(axes, panels):
    ax.plot(N, y, 'o-', color=PAL['blue'], lw=1.1, ms=3.5)
    ax.set_xscale('log'); ax.set_xticks(N); ax.set_xticklabels(N, rotation=45, fontsize=6.5)
    ax.minorticks_off(); ax.grid(alpha=0.3, lw=0.4); ax.set_title(title, fontsize=7)
    ax.set_xlabel('number of training gauges (logarithmic scale)')
for ax, letter in zip(axes, 'abcd'): panel_label(ax, letter, dx=-0.075, dy=1.13)
fig.tight_layout(w_pad=2.0, h_pad=1.6)
fig.savefig(f'{OUT}/scaling_figure_cont.pdf', bbox_inches='tight'); fig.savefig(f'{OUT}/preview/scaling_figure_cont.png', dpi=220, bbox_inches='tight')
print('wrote scaling_figure_cont:', [(n, round(a, 1), round(b, 1), round(c, 1), d) for n, a, b, c, d in zip(N, pooled, at8, hw, cap)])
