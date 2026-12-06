"""Training sets for the coast-type intervention.

Question: does a coast type have to be in the training set for the model to transfer to it, when the countries are the
same? Shelf width is the one open descriptor that varies inside countries, so it can be removed from training while the
list of countries and the number of gauges per country stay fixed.
  narrow arm    exp_split_rev1_r298narrow_s{1,2,3}.csv    298 gauges drawn from the training pool gauges with a shelf
                narrower than 100 km (413 gauges, 43 countries), country-stratified with the routine of the diversity
                experiment (scripts/experiments/rev1/make_revision_splits.py), seeded with s. No wide-shelf gauge.
  matched arm   exp_split_rev1_r298matched_s{1,2,3}.csv   the same countries with the same number of gauges per country as
                the narrow arm of the same s, drawn at random (seed 1000 + s) from all pool gauges of each country, wide
                and narrow. Wide-shelf gauges enter at their natural share in these countries.
The 100-km threshold is the one already used in catalog/rev1_splits_manifest.csv (shelf_wide_share). Validation and test
folds are those of exp_split_final.csv. Shelf width: outputs/regime_shelf_descriptors.csv (from bathymetry, no surge data).
Existing files are never replaced unless --overwrite is passed.
Usage: python3 scripts/experiments/rev1/make_regime_splits.py
Output: catalog/exp_split_rev1_r298narrow_s*.csv, exp_split_rev1_r298matched_s*.csv, catalog/rev1_regime_splits_manifest.csv
"""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..'))
import os, hashlib, argparse
from collections import Counter
import numpy as np, pandas as pd
ROOT = _ROOT; WIDE = 100.0
ap = argparse.ArgumentParser(); ap.add_argument('--overwrite', action='store_true'); args = ap.parse_args()
sa = pd.read_csv(f'{ROOT}/catalog/static_attributes.csv').set_index('name'); fin = pd.read_csv(f'{ROOT}/catalog/exp_split_final.csv'); shelf = pd.read_csv(f'{ROOT}/outputs/regime_shelf_descriptors.csv').set_index('stn').shelf_width_km
country = lambda n: n.split('-')[-2]
def stratified(names, k, rng):
    """country-proportional allocation, shuffle within country, trim or pad to exactly k (identical to make_revision_splits.py)"""
    df = pd.DataFrame({'name': names, 'c': [country(n) for n in names]}); parts = []
    for c, g in df.groupby('c'):
        m = max(1, int(round(len(g)*k/len(df)))); parts.append(g.sample(min(m, len(g)), random_state=int(rng.integers(1e9))))
    sub = pd.concat(parts).sample(frac=1, random_state=int(rng.integers(1e9)))
    if len(sub) > k: sub = sub.head(k)
    elif len(sub) < k:
        rest = df[~df.name.isin(sub.name)].sample(k-len(sub), random_state=int(rng.integers(1e9))); sub = pd.concat([sub, rest])
    return sub.name.tolist()
pool = [n for n in fin[fin.fold == 'train'].name if n in sa.index]; keep = fin[fin.fold != 'train'][['name', 'fold']]; assert len(pool) == 760 and shelf.reindex(pool).notna().all()
narrow = [n for n in pool if shelf[n] < WIDE]; te = [n for n in fin[fin.fold == 'test'].name]; rows = []
def write(tag, tr, seed, arm, pair_overlap):
    path = f'{ROOT}/catalog/exp_split_{tag}.csv'; assert len(tr) == 298 and len(set(tr)) == 298 and set(tr) <= set(pool) and not set(tr) & set(keep.name)
    out = pd.concat([pd.DataFrame({'name': tr, 'fold': 'train'}), keep])
    if os.path.exists(path) and not args.overwrite:
        old = pd.read_csv(path); same = old.name.tolist() == out.name.tolist() and old.fold.tolist() == out.fold.tolist(); print(f'{tag}: file exists, {"identical to this draw" if same else "DIFFERENT from this draw (kept; pass --overwrite to replace)"}')
        if not same: tr = old[old.fold == 'train'].name.tolist()
    else: out.to_csv(path, index=False)
    cs = pd.Series([country(n) for n in tr]).value_counts(); w = shelf.reindex(tr) >= WIDE; a = sa.reindex(tr)
    rows.append(dict(split=f'exp_split_{tag}.csv', arm=arm, seed=seed, n_train=len(tr), n_countries=len(cs), wide_shelf=int(w.sum()), wide_share=round(float(w.mean()), 3), shelf_km_med=round(float(shelf.reindex(tr).median()), 1), usa=int(cs.get('usa', 0)), jpn=int(cs.get('jpn', 0)),
                     abslat_ge45_share=round(float((a.lat.abs() >= 45).mean()), 3), south_share=round(float((a.lat < 0).mean()), 3), tidal_range_med=round(float(a.tidal_range_m.median()), 2), shared_with_its_pair=pair_overlap, sha1=hashlib.sha1('\n'.join(sorted(tr)).encode()).hexdigest()[:12]))
for s in (1, 2, 3):
    rn = stratified(narrow, 298, np.random.default_rng(s)); cnt = Counter(country(n) for n in rn); rng = np.random.default_rng(1000 + s); rk = []
    for c in sorted(cnt): cand = sorted(n for n in pool if country(n) == c); rk += [str(x) for x in rng.choice(cand, cnt[c], replace=False)]
    assert Counter(country(n) for n in rk) == cnt; ov = len(set(rn) & set(rk)); write(f'rev1_r298narrow_s{s}', rn, s, 'narrow shelves only', ov); write(f'rev1_r298matched_s{s}', rk, s, 'same countries and counts, any shelf', ov)
M = pd.DataFrame(rows); M.to_csv(f'{ROOT}/catalog/rev1_regime_splits_manifest.csv', index=False); pd.set_option('display.width', 280); pd.set_option('display.max_columns', 30); print(M.to_string(index=False))
tw = shelf.reindex(te) >= WIDE; c1 = set(country(n) for n in pd.read_csv(f'{ROOT}/catalog/exp_split_rev1_r298narrow_s1.csv').query("fold == 'train'").name)
print(f"\ntraining pool: {len(pool)} gauges, {len(narrow)} with a shelf narrower than {WIDE:g} km in {len(set(country(n) for n in narrow))} countries; test gauges: {int(tw.sum())} wide, {int((~tw).sum())} not wide")
print(f"wide-shelf test gauges whose country is in the training sets (draw 1): {sum(country(n) in c1 for n in tw.index[tw])} of {int(tw.sum())}; not in them: {sorted(set(country(n) for n in tw.index[tw]) - c1)}")
print('wrote catalog/rev1_regime_splits_manifest.csv')
