"""Seeded split files of the composition experiment at 298 training gauges (Supplementary Table 10a).

The validation fold (40 gauges), the 84 marine test gauges and the 16 out-of-domain gauges are copied unchanged from
catalog/exp_split_final.csv in every file; only the training gauges differ.

Diverse arm, 298 gauges   exp_split_rev1_c298strat_s{1..5}.csv   five new country-stratified draws from the 760-gauge pool,
                          same allocation rule as the 49-country draw catalog/exp_split_c298strat.csv (scripts/pipeline/make_audit_splits.py:
                          country-proportional, at least one gauge per country, shuffle, trim to 298); the draw is seeded with s.
Two-country arm, 298      catalog/exp_split_c298usjp.csv (unchanged): every USA and Japan gauge of the pool (184 + 114), so it
                          cannot be redrawn; its five runs differ only in the training seed.

A manifest (catalog/rev1_splits_manifest.csv) records, per file: seed, number of gauges and countries, the overlap with the
49-country draw, a checksum of the sorted gauge names, and descriptors of the training gauges (tidal range, shelf width,
absolute latitude, wind extremes). Existing files are never replaced unless --overwrite is passed.
Usage: python3 scripts/experiments/rev1/make_revision_splits.py [--overwrite]
"""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..'))
import sys, os, hashlib, argparse
import numpy as np, pandas as pd
ROOT = _ROOT
ap = argparse.ArgumentParser(); ap.add_argument('--overwrite', action='store_true'); args = ap.parse_args()
sa = pd.read_csv(f'{ROOT}/catalog/static_attributes.csv').set_index('name')
fin = pd.read_csv(f'{ROOT}/catalog/exp_split_final.csv')
country = lambda n: n.split('-')[-2]

def stratified(names, k, rng):
    """country-proportional allocation, shuffle within country, trim or pad to exactly k (identical to make_audit_splits.py)"""
    df = pd.DataFrame({'name': names, 'c': [country(n) for n in names]})
    parts = []
    for c, g in df.groupby('c'):
        m = max(1, int(round(len(g)*k/len(df))))
        parts.append(g.sample(min(m, len(g)), random_state=int(rng.integers(1e9))))
    sub = pd.concat(parts).sample(frac=1, random_state=int(rng.integers(1e9)))
    if len(sub) > k: sub = sub.head(k)
    elif len(sub) < k:
        rest = df[~df.name.isin(sub.name)].sample(k-len(sub), random_state=int(rng.integers(1e9))); sub = pd.concat([sub, rest])
    return sub.name.tolist()

pool = [n for n in fin[fin.fold == 'train'].name if n in sa.index]
keep = fin[fin.fold != 'train'][['name', 'fold']]
usjp = [n for n in pool if country(n) in ('usa', 'jpn')]
assert len(pool) == 760 and len(usjp) == 298, (len(pool), len(usjp))
orig = set(pd.read_csv(f'{ROOT}/catalog/exp_split_c298strat.csv').query("fold == 'train'").name)

# descriptors of the training gauges (none of them uses the surge record)
shelf = pd.read_csv(f'{ROOT}/outputs/regime_shelf_descriptors.csv').set_index('stn')
forc = pd.read_csv(f'{ROOT}/outputs/regime_forcing_descriptors.csv').set_index('stn')
def describe(tr):
    s = shelf.reindex(tr); f = forc.reindex(tr); a = sa.reindex(tr)
    return dict(tidal_range_med=float(a.tidal_range_m.median()), tidal_range_p90=float(a.tidal_range_m.quantile(.9)),
                shelf_km_med=float(s.shelf_width_km.median()), shelf_wide_share=float((s.shelf_width_km >= 100).mean()),
                abslat_med=float(a.lat.abs().median()), abslat_gt45_share=float((a.lat.abs() > 45).mean()), tropics_share=float((a.lat.abs() < 23.5).mean()),
                south_share=float((a.lat < 0).mean()), ws_q999_med=float(f.ws_q999.median()), gale_days_med=float(f.gale_days_yr.median()))

rows = []
def write(tag, tr, seed, arm):
    path = f'{ROOT}/catalog/exp_split_{tag}.csv'
    assert len(tr) == len(set(tr)) and set(tr) <= set(pool) and not set(tr) & set(keep.name)
    out = pd.concat([pd.DataFrame({'name': tr, 'fold': 'train'}), keep])
    if os.path.exists(path) and not args.overwrite:
        old = pd.read_csv(path); same = old.name.tolist() == out.name.tolist() and old.fold.tolist() == out.fold.tolist()
        print(f'{tag}: file exists, {"identical to this draw" if same else "DIFFERENT from this draw (kept; pass --overwrite to replace)"}')
        if not same: tr = old[old.fold == 'train'].name.tolist()
    else:
        out.to_csv(path, index=False)
    cs = pd.Series([country(n) for n in tr]).value_counts()
    rows.append(dict(split=f'exp_split_{tag}.csv', arm=arm, seed=seed, n_train=len(tr), n_countries=len(cs), usa=int(cs.get('usa', 0)), jpn=int(cs.get('jpn', 0)),
                     overlap_with_submitted_draw=len(set(tr) & orig), sha1=hashlib.sha1('\n'.join(sorted(tr)).encode()).hexdigest()[:12], **describe(tr)))
    print(f'{tag}: train {len(tr)} | countries {len(cs)} | shared with the submitted 49-country draw {len(set(tr) & orig)} | top {cs.head(4).to_dict()}')

# reference rows (existing files, not rewritten)
for tag, arm in (('final', 'final 760'), ('c298strat', 'diverse 298, submitted draw'), ('c298usjp', 'two-country 298 (exhaustive)')):
    tr = pd.read_csv(f'{ROOT}/catalog/exp_split_{tag}.csv').query("fold == 'train'").name.tolist(); tr = [n for n in tr if n in sa.index]
    cs = pd.Series([country(n) for n in tr]).value_counts()
    rows.append(dict(split=f'exp_split_{tag}.csv', arm=arm, seed='', n_train=len(tr), n_countries=len(cs), usa=int(cs.get('usa', 0)), jpn=int(cs.get('jpn', 0)),
                     overlap_with_submitted_draw=len(set(tr) & orig), sha1=hashlib.sha1('\n'.join(sorted(tr)).encode()).hexdigest()[:12], **describe(tr)))

for s in (1, 2, 3, 4, 5):
    write(f'rev1_c298strat_s{s}', stratified(pool, 298, np.random.default_rng(s)), s, 'diverse 298, new draw')

man = pd.DataFrame(rows); man.to_csv(f'{ROOT}/catalog/rev1_splits_manifest.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
print('\n' + man.round(2).to_string(index=False))
print('\nwrote catalog/rev1_splits_manifest.csv')
