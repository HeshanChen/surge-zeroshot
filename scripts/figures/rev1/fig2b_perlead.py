"""Fig. 2b, skill by lead time, for the revision (2026-12-05).

Redrawn from the stored curves of scripts/figures/plot_perlead_full.py --continuous_only (outputs/perlead_full_cont.csv);
no model run. Changes against the submitted panel: the legend names the storm windows by the percentile that the
window maximum reaches (submitted: the code names p90, p95, p99, p99.9), and the smallest type is 6.5 pt
(submitted: 5.2 and 5.8 pt).
-> outputs/rev1/paper_figures/perlead_full_cont.pdf (+ preview png)
"""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..'))
import sys
sys.path.insert(0, f'{_ROOT}/scripts/figures')
import matplotlib; matplotlib.use('Agg')
from pubstyle import apply, PAL
apply()
import matplotlib.pyplot as plt, pandas as pd
ROOT = _ROOT; OUT = f'{ROOT}/outputs/rev1/paper_figures'; TEXTW = 6.9
d = pd.read_csv(f'{ROOT}/outputs/perlead_full_cont.csv')
fig, ax = plt.subplots(figsize=(0.36 * TEXTW, 0.62 * TEXTW * 0.60))      # 0.36 of the text width and as tall as panel a (2026-12-05: every figure spans the text width)
ax.plot(d.lead, d.skill_full, '-', color=PAL['blue'], lw=1.3, label='full distribution')
for col, c, lb in zip(('skill_p9', 'skill_p95', 'skill_p99', 'skill_p999'), ('#F3C09E', '#E8945B', '#D55E00', '#8C3D00'), ('90th percentile', '95th', '99th', '99.9th')):
    ax.plot(d.lead, d[col], '-', color=c, lw=1.0, label=lb)
ax.axhline(0, color='#999999', lw=0.7, ls=(0, (4, 3))); ax.text(1.5, 1.2, 'persistence', fontsize=6.5, color='#777777', ha='left')
ax.set_xlabel('lead time (h)'); ax.set_ylabel('skill against persistence (%)'); ax.set_xticks([1, 6, 12, 24, 36, 48]); ax.grid(alpha=0.3, lw=0.4)
h, l = ax.get_legend_handles_labels()
leg1 = ax.legend(h[:1], l[:1], loc='lower right', bbox_to_anchor=(1.0, 0.43), handlelength=1.2, fontsize=6.5, borderaxespad=0.2)
ax.add_artist(leg1)
ax.legend(h[1:], l[1:], loc='lower right', bbox_to_anchor=(1.0, 0.03), handlelength=1.2, fontsize=6.5, labelspacing=0.2, borderaxespad=0.2, title='storm windows,\nmaximum above the', title_fontsize=6.5, alignment='left')
fig.tight_layout(pad=0.3); fig.savefig(f'{OUT}/perlead_full_cont.pdf'); fig.savefig(f'{OUT}/preview/perlead_full_cont.png', dpi=220)
print(f'wrote perlead_full_cont: columns {list(d.columns)}; all windows at 8 h {d.skill_full[7]:.1f}%, at 48 h {d.skill_full[47]:.1f}%; 99.9th at 8 h {d.skill_p999[7]:.1f}%')
