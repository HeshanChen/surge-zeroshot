"""Fig. 1a (map of the split) and Fig. 1c (example forecast) for the revision (2026-12-05).

Adapted copy of scripts/figures/plot_fig1_design.py; the data, the gauge, the window and the model are the same. Changes:
  1. each panel is drawn at the width at which the manuscript prints it (a: 0.60 of the text width, c: 0.37), so the
     7 pt type of pubstyle is 7 pt on the page (the submitted panels were drawn at 183 mm and 100 mm and then
     shrunk to 62%, which gave 4.3 pt);
  2. the titles inside the panels are removed: the caption carries the same information, and the title of panel a
     held the term "pre-registered", which the manuscript no longer uses;
  3. the legend of panel c reads "90th to 99th percentile" (submitted: "q90 to q99 envelope") and sits above the axes.
-> outputs/rev1/paper_figures/fig1a_map.pdf, fig1c_example.pdf (+ preview png)
"""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..'))
import sys, json, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, f'{_ROOT}/scripts/figures')
sys.path.insert(0, f'{_ROOT}/src')
import matplotlib; matplotlib.use('Agg')
from pubstyle import apply, PAL
apply()
OUT = f'{_ROOT}/outputs/rev1/paper_figures'; TEXTW = 6.9      # text width of the manuscript (in)
import pandas as pd, numpy as np, torch
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon as MplPolygon
ROOT = _ROOT

figm, axm = plt.subplots(figsize=(0.60 * TEXTW, 2.22))
figc, axc = plt.subplots(figsize=(0.37 * TEXTW, 2.05))

# ---------- (a) map: equal aspect, red/blue dots ----------
land = json.load(open(f'{ROOT}/catalog/ne_110m_land.geojson'))
for feat in land['features']:
    g = feat['geometry']
    rings = g['coordinates'][:1] if g['type'] == 'Polygon' else [poly[0] for poly in g['coordinates']]
    for ring in rings:
        axm.add_patch(MplPolygon(ring, closed=True, fc='#EDEAE3', ec='#C4BFB2', lw=0.25, zorder=0))
sa = pd.read_csv(f'{ROOT}/catalog/static_attributes.csv').set_index('name')
sp = pd.read_csv(f'{ROOT}/catalog/exp_split_final.csv')
NONMAR_NAMES = ('rak_zuid','trois_rivieres','batiscan','lac_saint_pierre','sorel','port_saint_francois',
                'becancour','champlain_qc','deschaillons','portneuf_qc','neuville')
def nonmarine(n):
    la, lo_ = float(sa.loc[n,'lat']), float(sa.loc[n,'lon'])
    return (41.0 <= la <= 49.5 and -93.5 <= lo_ <= -75.5) or n.startswith(NONMAR_NAMES)
lo = lambda x: x if x <= 180 else x - 360
def draw(names, color, dot_lab, x_lab, ds=4, xs=9):
    mar = [n for n in names if not nonmarine(n)]; non = [n for n in names if nonmarine(n)]
    axm.scatter([lo(sa.loc[n,'lon']) for n in mar], [sa.loc[n,'lat'] for n in mar],
                s=ds, c=color, alpha=0.85, lw=0, zorder=2, label=f'{dot_lab} ({len(mar)})')
    if non:
        axm.scatter([lo(sa.loc[n,'lon']) for n in non], [sa.loc[n,'lat'] for n in non],
                    s=xs, c=color, marker='x', lw=0.6, zorder=3, label=f'{x_lab} ({len(non)})')
tr = [n for n in sp[sp.fold=='train'].name if n in sa.index]
va = [n for n in sp[sp.fold=='val'].name if n in sa.index]
te = [n for n in sp[sp.fold=='test'].name if n in sa.index]
axm.scatter([lo(sa.loc[n,'lon']) for n in tr], [sa.loc[n,'lat'] for n in tr],
            s=1.8, c=PAL['blue'], alpha=0.85, lw=0, zorder=2, label=f'training ({len(tr)})')
axm.scatter([lo(sa.loc[n,'lon']) for n in va], [sa.loc[n,'lat'] for n in va],
            s=3.5, c=PAL['green'], lw=0, zorder=3, label=f'validation ({len(va)})')
axm.scatter([lo(sa.loc[n,'lon']) for n in te], [sa.loc[n,'lat'] for n in te],
            s=3.2, c='#D62728', lw=0, zorder=4, label=f'marine test ({len(te)})')
axm.set_xlim(-180, 180); axm.set_ylim(-90, 90)
axm.set_aspect('equal', adjustable='box')
axm.set_xticks(range(-150, 151, 50)); axm.set_yticks(range(-80, 81, 40))
axm.set_xlabel('longitude ($^\\circ$)', labelpad=1); axm.set_ylabel('latitude ($^\\circ$)')
axm.legend(loc='lower left', markerscale=1.8, handletextpad=0.2, borderaxespad=0.2, labelspacing=0.25)


# ---------- (c) example: full-width short row ----------
from models.baseline_lstm import GlobalLSTM
import data.dataset_v0 as dv
name = 'aburatsu-354a-jpn-uhslc'
a = dv.load_station(name); tstd = float(a[:, 0].std()) + 1e-6
af = a.copy(); af[:, 1:] = (af[:, 1:] - af[:, 1:].mean(0)) / (af[:, 1:].std(0) + 1e-6)
Tctx, W = 208, 256
starts = list(range(0, len(a) - W, 48))
tru_all = np.stack([a[st + Tctx:st + W, 0] for st in starts])
wi = int(np.argmax(tru_all.max(1))); st = starts[wi]; w = af[st:st + W]
mu = w[:Tctx, 0].mean(); sd = w[:Tctx, 0].std() + 1e-6
ctx = np.concatenate([((w[:Tctx, 0] - mu) / sd)[:, None], w[:Tctx, 1:]], 1).T[None]
ff = w[Tctx:, 1:].T[None]
splt = pd.read_csv(f'{ROOT}/catalog/exp_split_jp_v2.csv')
trn = [n for n in splt[splt.fold == 'train'].name if n in sa.index]
def sfeat(n):
    r = sa.loc[n]; la_, lo_ = np.radians(float(r.lat)), np.radians(float(r.lon))
    return np.array([np.cos(la_) * np.cos(lo_), np.cos(la_) * np.sin(lo_), np.sin(la_),
                     float(r.tidal_range_m), float(r.form_factor)], dtype='float32')
arrst = np.stack([sfeat(n) for n in trn]); smu_, ssd_ = arrst.mean(0), arrst.std(0) + 1e-6
sfv = (sfeat(name) - smu_) / ssd_
m = GlobalLSTM(n_out=3); m.load_state_dict(torch.load(f'{ROOT}/models/rot_japan_best.pt', map_location='cpu')); m.eval()
with torch.no_grad():
    _, out = m.predict_window(torch.tensor(ctx).float(), torch.tensor(ff).float(), 48,
                              torch.tensor(sfv)[None].float(), torch.tensor([a[st + Tctx - 1, 0] / tstd]).float())
o = out[0].numpy() * tstd * 100
hx = np.arange(1, 49); tru_h = a[st + Tctx:st + W, 0] * 100
axc.fill_between(hx, o[:, 1], o[:, 2], color=PAL['blue'], alpha=0.18, lw=0, label='90th to 99th percentile')
axc.plot(hx, tru_h, c='k', lw=1.0, label='observed', zorder=3)
axc.plot(hx, o[:, 0], c=PAL['blue'], lw=1.0, label='point forecast', zorder=2)
axc.axhline(a[st + Tctx - 1, 0] * 100, c=PAL['grey'], ls='--', lw=0.7, label='persistence')
axc.set_xlabel('lead time (h)', labelpad=1); axc.set_ylabel('surge (cm)')
axc.set_xlim(0, 48); axc.set_ylim(min(tru_h.min(), o[:, 0].min()) - 8, max(tru_h.max(), o[:, 2].max()) + 8); axc.set_xticks([0, 12, 24, 36, 48])
figc.legend(*axc.get_legend_handles_labels(), loc='upper center', ncol=2, handlelength=1.5, columnspacing=1.0, labelspacing=0.3, borderaxespad=0.1)


figm.tight_layout(pad=0.3); figm.savefig(f'{OUT}/fig1a_map.pdf'); figm.savefig(f'{OUT}/preview/fig1a_map.png', dpi=220)
figc.tight_layout(pad=0.3, rect=[0, 0, 1, 0.86]); figc.savefig(f'{OUT}/fig1c_example.pdf'); figc.savefig(f'{OUT}/preview/fig1c_example.png', dpi=220)
print(f'wrote fig1a_map + fig1c_example: gauge {name}, window start row {st}, observed peak {tru_h.max():.1f} cm at +{int(tru_h.argmax()) + 1} h, point forecast at that hour {o[int(tru_h.argmax()), 0]:.1f} cm; train {len(tr)}, validation {len(va)}, test {len(te)}')
