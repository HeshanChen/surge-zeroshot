"""Supplementary figure with the comparison against the GTSM reanalysis on maps, for the revision (2026-12-05).
Adapted copy of scripts/figures/plot_gis_gtsm_sym.py with the continuous windows: same file (outputs/eval_gtsm_symmetric_cont.csv).
Changes: the heading above the panels is removed (it began "Zero-shot forecast vs ...", and the caption says the same),
the panel titles and colour-bar labels are written in words (submitted: "p99.9 windows", "RMSE@8h", "GTSM + observation")
and carry no counts (the counts are in the caption), and the figure is drawn at the width at which the manuscript
prints it (0.92 of the text width) with 6.5 pt as the smallest type.
-> outputs/rev1/paper_figures/gis_gtsm_delta_sym_cont.pdf (+ preview png)
"""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..'))
import warnings; warnings.filterwarnings('ignore')
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import pandas as pd, numpy as np

ROOT = _ROOT
SUF = '_cont'                                      # continuous windows, as in the paper
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica'], 'pdf.fonttype': 42, 'font.size': 7, 'axes.linewidth': 0.5})
OUT = f'{ROOT}/outputs/rev1/paper_figures'; TEXTW = 6.9
OCEAN, LAND, COAST = '#eef4f9', '#f0efe9', '#b9b7b0'
sa = pd.read_csv(f'{ROOT}/catalog/static_attributes.csv').set_index('name')

def base(ax, scale='110m'):
    ax.add_feature(cfeature.OCEAN.with_scale(scale), facecolor=OCEAN, zorder=0)
    ax.add_feature(cfeature.LAND.with_scale(scale), facecolor=LAND, zorder=1)
    ax.add_feature(cfeature.COASTLINE.with_scale(scale), edgecolor=COAST, linewidth=0.35, zorder=2)
    ax.gridlines(draw_labels=False, linewidth=0.25, color='#c9cdd4', linestyle=(0, (2, 3)), zorder=3)
    ax.spines['geo'].set_edgecolor('#888888'); ax.spines['geo'].set_linewidth(0.5)

g = pd.read_csv(f'{ROOT}/outputs/eval_gtsm_symmetric{SUF}.csv')
g['lat'] = [sa.loc[n, 'lat'] for n in g.stn]; g['lon'] = [sa.loc[n, 'lon'] for n in g.stn]
g['delta_bulk'] = 100*(1 - g.rmse8_ours/g.rmse8_anch_hp_lp)
g['delta_peak'] = g.pkcap_ours - g.pkcap_anch_hp_lp
nb = int((g.delta_bulk > 0).sum()); n = len(g)
gp = g.dropna(subset=['delta_peak']); npk = int((gp.delta_peak > 0).sum()); npn = len(gp)

fig = plt.figure(figsize=(TEXTW, 6.6))      # the text width (2026-12-05: every figure spans the text width)
for k, (col, cmap, norm, lab, title, key) in enumerate([
        ('delta_bulk', 'RdYlBu_r', mcolors.TwoSlopeNorm(vmin=-30, vcenter=0, vmax=60),
         'reduction of RMSE at 8 h against GTSM with the observation (%)',
         'RMSE at 8 h, both systems given the observation at issue time', g),
        ('delta_peak', 'PuOr_r', mcolors.TwoSlopeNorm(vmin=-0.3, vcenter=0, vmax=0.3),
         'difference in peak capture, forecast minus GTSM with the observation (fraction of the peak)',
         'peak capture in storm windows', gp)]):
    ax = fig.add_subplot(2, 1, k+1, projection=ccrs.Robinson(central_longitude=11))
    base(ax); ax.set_global()
    o = key.sort_values(col)
    sc = ax.scatter(o.lon, o.lat, s=11, c=o[col], cmap=cmap, norm=norm, edgecolor='none',
                    transform=ccrs.PlateCarree(), zorder=6)
    cax = fig.add_axes([0.28, 0.552 - 0.497*k, 0.44, 0.02])
    cb = fig.colorbar(sc, cax=cax, orientation='horizontal')
    cb.set_label(lab, fontsize=7)
    cb.ax.tick_params(labelsize=6.5, length=2); cb.outline.set_linewidth(0.4)
    ax.set_title(title, fontsize=7, pad=3, loc='left'); ax.text(-0.005, 1.03, 'ab'[k], transform=ax.transAxes, fontsize=9, fontweight='bold', va='bottom', ha='right')
fig.subplots_adjust(left=0.03, right=0.99, top=0.965, bottom=0.085, hspace=0.34)
fig.savefig(f'{OUT}/gis_gtsm_delta_sym_cont.pdf'); fig.savefig(f'{OUT}/preview/gis_gtsm_delta_sym_cont.png', dpi=200)
print(f'bulk: forecast better at {nb}/{n}; peak capture: forecast better at {npk}/{npn}; '
      f'median bulk delta {g.delta_bulk.median():+.1f}%, median peak delta {gp.delta_peak.median():+.3f}')
