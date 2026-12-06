"""Fig. 2a, skill at the 84 test gauges, for the revision (2026-12-05).

Adapted from part A of scripts/figures/plot_gis_pack1.py; the data file and the colour scale are the same
(outputs/eval_full_lstmq_v2final_cont.csv, RdYlBu_r with white at zero, -25 to 50%). Changes:
  1. drawn at the width at which the manuscript prints it (0.74 of the text width), so 7 pt type is 7 pt on the page
     (the submitted panel was drawn at 178 mm and shrunk to 73%, which gave 5.5 pt and 4.7 pt on the colour bar);
  2. the colour bar is twice as tall and half as wide again, with a tick every 10% and 6.5 pt numbers;
  3. the title inside the panel is removed: the caption carries the same counts, and the title held the terms
     "pre-registered" and "beat", which the manuscript no longer uses; a legend entry names the grey points.
-> outputs/rev1/paper_figures/gis_skillmap_cont.pdf (+ preview png)
"""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..'))
import sys, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, f'{_ROOT}/scripts/figures')
import matplotlib; matplotlib.use('Agg')
from pubstyle import apply
apply()
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import pandas as pd, numpy as np
ROOT = _ROOT; OUT = f'{ROOT}/outputs/rev1/paper_figures'; TEXTW = 6.9
OCEAN, LAND, COAST = '#eef4f9', '#f0efe9', '#b9b7b0'
sa = pd.read_csv(f'{ROOT}/catalog/static_attributes.csv').set_index('name')
cmap = plt.get_cmap('RdYlBu_r'); norm = mcolors.TwoSlopeNorm(vmin=-25, vcenter=0, vmax=50)
d = pd.read_csv(f'{ROOT}/outputs/eval_full_lstmq_v2final_cont.csv'); d['sk'] = 100 * (1 - d.rmse_p / d.prmse_p)
d['lat'] = [sa.loc[n, 'lat'] for n in d.stn]; d['lon'] = [sa.loc[n, 'lon'] for n in d.stn]
W = 0.62 * TEXTW; fig = plt.figure(figsize=(W, W * 0.60))      # 0.62 of the text width: panel a of a one-row figure (2026-12-05: every figure spans the text width)
ax = fig.add_axes([0.005, 0.215, 0.99, 0.775], projection=ccrs.Robinson(central_longitude=11))
ax.add_feature(cfeature.OCEAN.with_scale('110m'), facecolor=OCEAN, zorder=0); ax.add_feature(cfeature.LAND.with_scale('110m'), facecolor=LAND, zorder=1)
ax.add_feature(cfeature.COASTLINE.with_scale('110m'), edgecolor=COAST, linewidth=0.3, zorder=2)
ax.gridlines(draw_labels=False, linewidth=0.25, color='#c9cdd4', linestyle=(0, (2, 3)), zorder=3)
ax.set_global(); ax.spines['geo'].set_edgecolor('#888888'); ax.spines['geo'].set_linewidth(0.5)
tr = pd.read_csv(f'{ROOT}/outputs/train_density.csv')
ax.scatter(tr.lon, tr.lat, s=1.9, c='#8093a6', alpha=0.6, lw=0, transform=ccrs.PlateCarree(), zorder=4)
o = d.sort_values('sk')
sc = ax.scatter(o.lon, o.lat, s=7, c=o.sk, cmap=cmap, norm=norm, edgecolor='none', transform=ccrs.PlateCarree(), zorder=6)
fig.legend(handles=[Line2D([], [], marker='o', ls='', ms=2.2, mfc='#8093a6', mec='none', alpha=0.8, label='training gauge'),
                    Line2D([], [], marker='o', ls='', ms=3.4, mfc=cmap(norm(30)), mec='none', label='test gauge')],
           loc='lower left', bbox_to_anchor=(0.0, 0.03), handletextpad=0.1, borderaxespad=0.0, labelspacing=0.3)
cax = fig.add_axes([0.33, 0.135, 0.60, 0.05])
cb = fig.colorbar(sc, cax=cax, orientation='horizontal', ticks=[-20, -10, 0, 10, 20, 30, 40, 50], extend='both' if (d.sk.min() < -25 or d.sk.max() > 50) else 'neither')
cb.set_label('pooled skill against persistence (%)', fontsize=7, labelpad=2); cb.ax.tick_params(labelsize=6.5, length=2.5, width=0.5); cb.outline.set_linewidth(0.5)
fig.savefig(f'{OUT}/gis_skillmap_cont.pdf'); fig.savefig(f'{OUT}/preview/gis_skillmap_cont.png', dpi=220)
print(f'wrote gis_skillmap_cont: {len(d)} gauges, {int((d.sk > 0).sum())} with positive skill, skill range {d.sk.min():.1f} to {d.sk.max():.1f}%, training points {len(tr)}')
