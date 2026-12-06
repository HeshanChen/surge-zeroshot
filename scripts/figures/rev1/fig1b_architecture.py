"""Fig. 1b, the model schematic, for the revision (2026-12-05).

Source: the SVG that the submitted panel was exported from (the file of 2026-07-03, copied unchanged to
outputs/rev1/paper_figures/src/fig1b_architecture_submitted.svg). The submitted PDF was printed at 0.66
of the text width, which put its labels at 3.6 to 5.7 pt. This script draws the same SVG, element by element, at the full text width and changes only:
  1. font sizes: every label is 6.5 pt or larger (titles 8 to 8.6 pt, subscripts 5.2 pt);
  2. the two output boxes read "99th percentile" and "90th percentile" (submitted: the code names q99 and q90), and are
     as tall as the third box so that two lines fit;
  3. the stray dash after "(zero-initialized)" is removed, and "state (h, c)" is set on two lines so that the larger
     type stays between the two boxes;
  4. the empty band above the boxes is cropped.
Geometry, colours and line widths are read from the SVG. The file is parsed as text; nothing in it is executed.
-> outputs/rev1/paper_figures/fig1b_architecture.pdf (+ preview/fig1b_architecture.png)
"""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..'))
import re, sys, warnings; warnings.filterwarnings('ignore')
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, Polygon
matplotlib.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'], 'pdf.fonttype': 42, 'lines.scale_dashes': False,
                            'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial', 'mathtext.it': 'Arial:italic', 'mathtext.bf': 'Arial:bold'})
REV = f'{_ROOT}/outputs/rev1/paper_figures'
SVG = open(f'{REV}/src/fig1b_architecture_submitted.svg', encoding='utf-8').read()
WIDTH_IN = 6.9                                     # text width of the manuscript
VW, VH = 1100.0, 404.0; YTOP = 26.0                # viewBox of the SVG; the band above y = 26 is empty
U = WIDTH_IN * 72 / VW                             # one SVG unit in points

def pt(svg_size):                                  # font size of the SVG (in its units) -> size in the revised panel (pt)
    s = float(svg_size)
    return 8.6 if s >= 19 else 8.0 if s >= 15.5 else {15.0: 7.5, 14.0: 7.5, 13.5: 7.0, 13.0: 7.0, 12.5: 6.5, 12.4: 6.5, 12.0: 6.5, 9.4: 5.2}[s]
SMALL = {'position (sin/cos)': 6.5, 'tidal range': 6.5, 'form factor': 6.5, 'one step per hour': 6.5, '(zero-initialized)': 6.5, 'anchor': 6.5}   # labels that sit inside narrow boxes
REPLACE = {'q99': ['99th', 'percentile'], 'q90': ['90th', 'percentile'], '(zero-initialized) —': ['(zero-initialized)'], 'state (h, c)': ['state', '(h, c)']}
MATH = {'t₀−208 h': 't$_0$−208 h', 't₀ (issue time)': 't$_0$ (issue time)', 'ŷ = anchor + Δ': r'$\hat{y}$ = anchor + $\Delta$', 'Δ': r'$\Delta$'}
TALL = {('1000', '82'): (78.0, 44.0), ('1000', '140'): (136.0, 44.0)}      # output boxes for the two percentiles: same height as the third

fig = plt.figure(figsize=(WIDTH_IN, WIDTH_IN * (VH - YTOP) / VW)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, VW); ax.set_ylim(VH, YTOP); ax.axis('off')
A = lambda s: dict(re.findall(r'([\w-]+)="([^"]*)"', s))
def head(p, q, colour, z):                         # the SVG marker: triangle 8 long and 7 wide, its point one unit past the end of the line
    d = np.array(q, float) - np.array(p, float); d /= np.hypot(*d); n = np.array([-d[1], d[0]]); q = np.array(q, float)
    ax.add_patch(Polygon([q + d, q - 7 * d + 3.5 * n, q - 7 * d - 3.5 * n], closed=True, fc=colour, ec='none', zorder=z))
def mcol(a): m = re.search(r'#m(\w+)', a.get('marker-end', '')); return {'555': '#555555', '666': '#666666', '777': '#777777', 'aaa': '#aaaaaa'}[m.group(1)] if m else None

body = SVG[SVG.index('</defs>'):]
z = 1
for m in re.finditer(r'<(rect|line|polyline|circle|path|text)\b([^>]*?)(/>|>(.*?)</\1>)', body):
    tag, a, inner = m.group(1), A(m.group(2)), m.group(4); z += 0.01
    if tag == 'rect':
        x, y, w, h = (float(a[k]) for k in ('x', 'y', 'width', 'height'))
        if (a['x'], a['y']) in TALL: y, h = TALL[(a['x'], a['y'])]
        lw = float(a.get('stroke-width', 0)) * U
        if 'rx' in a: ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={float(a['rx'])}", fc=a['fill'], ec=a.get('stroke', 'none'), lw=lw, zorder=z))
        else: ax.add_patch(Rectangle((x, y), w, h, fc=a['fill'], ec='none', zorder=z))
    elif tag == 'circle':
        ax.add_patch(Circle((float(a['cx']), float(a['cy'])), float(a['r']), fc=a.get('fill', 'none'), ec=a.get('stroke', 'none'), lw=float(a.get('stroke-width', 0)) * U, zorder=z))
    elif tag in ('line', 'polyline', 'path'):
        if tag == 'line': P = [(float(a['x1']), float(a['y1'])), (float(a['x2']), float(a['y2']))]
        elif tag == 'polyline': P = [tuple(map(float, p.split(','))) for p in a['points'].split()]
        else: v = list(map(float, re.findall(r'-?[\d.]+', a['d']))); P = list(zip(v[0::2], v[1::2]))
        dash = (0, tuple(float(k) * U for k in a['stroke-dasharray'].split(','))) if 'stroke-dasharray' in a else '-'
        ax.plot([p[0] for p in P], [p[1] for p in P], color=a['stroke'], lw=float(a['stroke-width']) * U, ls=dash, zorder=z,
                solid_capstyle='round' if tag != 'line' else 'butt', solid_joinstyle='round')
        if mcol(a): head(P[-2], P[-1], mcol(a), z + 0.005)
    else:
        x, y = float(a['x']), float(a['y']); ha = {'start': 'left', 'middle': 'center', 'end': 'right'}[a['text-anchor']]
        kw = dict(color=a['fill'], ha=ha, va='baseline', fontweight=a.get('font-weight', 'normal'), fontstyle=a.get('font-style', 'normal'), zorder=10)
        if '<tspan' in inner:                       # h with a subscript
            parts = re.findall(r'<tspan[^>]*>([^<]*)</tspan>', inner); ax.text(x, y, f'{parts[0]}$_{{{parts[1]}}}$', fontsize=pt(a['font-size']), **kw); continue
        lines = REPLACE.get(inner, [inner]); size = SMALL.get(lines[0], pt(a['font-size'])); step = size * 1.12 / U
        if inner in ('q99', 'q90'): size = 6.5; step = size * 1.12 / U; y = y + 1.5 - step / 2
        if inner == 'state (h, c)': y = y - step
        if inner in ('point', 'forecast'): size = 6.5
        if inner == 'Future forcing, 48 h': y = y + 2.5      # the larger title would touch the top edge of its box
        for i, s in enumerate(lines): ax.text(x, y + i * step, MATH.get(s, s), fontsize=size, **kw)

fig.savefig(f'{REV}/fig1b_architecture.pdf'); fig.savefig(f'{REV}/preview/fig1b_architecture.png', dpi=220)
print('wrote fig1b_architecture.pdf, size (in):', fig.get_size_inches().round(3), '| one SVG unit =', round(U, 4), 'pt')
