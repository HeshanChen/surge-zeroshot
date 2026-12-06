"""Supplementary figure on forecast forcing (skill by lead with reanalysis and with GEFSv12 forcing) for the revision
(2026-12-05). Adapted copy of scripts/figures/plot_gefs_season.py: same files. Changes: panel b is titled "storm windows"
(submitted: "p99.9 storm windows"), the shaded band is labelled "loss of skill with forecast forcing" (submitted:
"cost of real forcing"), and the smallest type is 6.5 pt.
-> outputs/rev1/paper_figures/gefs_season_perlead.pdf (+ preview png)
"""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..'))
import sys, pandas as pd, numpy as np
import matplotlib; matplotlib.use('Agg')
sys.path.insert(0, f'{_ROOT}/scripts/figures')
from pubstyle import apply, PAL, panel_label
OUT = f'{_ROOT}/outputs/rev1/paper_figures'; TEXTW = 6.9      # text width of the manuscript (in)
import matplotlib.pyplot as plt
ROOT = _ROOT; TAG = ''
apply()
d = pd.read_csv(f'{ROOT}/outputs/eval_gefs_season{TAG}_perlead.csv')
g = pd.read_csv(f'{ROOT}/outputs/eval_gefs_season{TAG}.csv')
pooled = {k: 100*(1 - g[f'rmse_p_{k}'].mean()/g.rmse_p_pers.mean()) for k in ('era5', 'gefs')}
fig, axes = plt.subplots(1, 2, figsize=(TEXTW, 2.6), sharey=True)
panels = [('skill_era5', 'skill_gefs', f'full distribution: pooled skill {pooled["era5"]:+.0f}% and {pooled["gefs"]:+.0f}%'),
          ('storm_skill_era5', 'storm_skill_gefs', f'storm windows: {int(g.n_storm.sum())} windows at {len(g)} gauges')]
for ax, letter, (a, b, ttl) in zip(axes, 'ab', panels):
    ax.fill_between(d.lead, d[b], d[a], where=d[a] >= d[b], color=PAL['verm'], alpha=0.18, lw=0, label='loss of skill with forecast forcing')
    ax.plot(d.lead, d[a], '-', color=PAL['blue'], lw=1.2, label='reanalysis forcing (perfect prognosis)')
    ax.plot(d.lead, d[b], '-', color=PAL['verm'], lw=1.2, label='GEFSv12 reforecast forcing')
    ax.axhline(0, color=PAL['grey'], lw=0.7, ls='--')
    ax.set_xlim(1, 48); ax.set_xticks([1, 6, 12, 24, 36, 48]); ax.set_ylim(-3, 60); ax.set_yticks([0, 20, 40, 60])
    ax.set_xlabel('lead time (h)'); ax.grid(alpha=0.25, lw=0.4)
    ax.set_title(ttl, fontsize=7)
    panel_label(ax, letter, dx=-0.1)
axes[0].set_ylabel('skill against persistence (%)')
axes[0].text(47.5, 1.5, 'persistence', fontsize=6.5, color='#777777', ha='right', va='bottom')
handles, labels = axes[0].get_legend_handles_labels()
order = [1, 2, 0]
fig.legend([handles[i] for i in order], [labels[i] for i in order], loc='upper center', bbox_to_anchor=(0.5, 1.03), ncol=3)
fig.tight_layout(rect=[0, 0, 1, 0.93])
fig.savefig(f'{OUT}/gefs_season_perlead.pdf', bbox_inches='tight'); fig.savefig(f'{OUT}/preview/gefs_season_perlead.png', dpi=220, bbox_inches='tight')
print(f'wrote gefs_season_perlead: full L8 rean {d.skill_era5[7]:+.0f}% gefs {d.skill_gefs[7]:+.0f}% | L48 rean {d.skill_era5[47]:+.0f}% gefs {d.skill_gefs[47]:+.0f}%')
