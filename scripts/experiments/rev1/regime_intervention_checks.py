"""Distance between the test gauges and the training gauges, and the composition of the training sets.

 E  The full model (760 training gauges): for every test gauge the distance to the nearest training gauge and the number of
    training gauges within 500 km; skill at 8 h, 24 h and over all leads in classes of that distance (within 100 km,
    100 to 250 km, 250 to 500 km, beyond 500 km, and further groupings), with and without Varennes (St Lawrence river,
    no sea within 100 km), and skill in storm windows (48-h maximum at or above the gauge's 99.9th percentile) of each class.
 D  Gauges, countries, wide-shelf gauges (shelf of 100 km or more) and gauges with no sea within 100 km in every training
    set of the composition and shelf-width experiments.

Skill of a group = 100 * (1 - mean gauge RMSE / mean gauge persistence RMSE), as in the canonical evaluation.
Intervals: region-block bootstrap over the test gauges of the group (11 ocean regions, 4,000 redraws, seed 0).
Usage: python3 scripts/experiments/rev1/regime_intervention_checks.py
Output: outputs/rev1/regime_checks_submitted_model_distance.csv, regime_checks_submitted_model_per_gauge.csv,
        regime_checks_training_sets.csv
"""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..'))
import os, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from scipy import stats
ROOT = _ROOT; O = f'{ROOT}/outputs/rev1'; B = 4000; WIDE = 100.0; VAR = 'varennes-15660-can-meds'
LEADS = [('8 h', 'r8', 'p8'), ('24 h', 'r24', 'p24'), ('all leads', 'rmse_p', 'prmse_p')]
sa = pd.read_csv(f'{ROOT}/catalog/static_attributes.csv').set_index('name'); SH = pd.read_csv(f'{ROOT}/outputs/regime_shelf_descriptors.csv').set_index('stn')
def region(n):                                            # identical to scripts/bootstrap_cis.py
    la, lo = sa.loc[n, 'lat'], sa.loc[n, 'lon']
    if 50 <= la <= 72 and 5 <= lo <= 32: return 'Baltic/North Sea'
    if 35 <= la <= 62 and -12 <= lo < 5: return 'W Europe/Iberia'
    if 24 <= la <= 50 and -82 <= lo <= -60: return 'US East/Canada'
    if 30 <= la <= 62 and -130 <= lo <= -115: return 'US/Canada West'
    if 20 <= la <= 50 and 120 <= lo <= 150: return 'Japan/E Asia'
    if -50 <= la <= -10 and 110 <= lo <= 180: return 'Australia/NZ'
    if -40 <= la <= 40 and -20 <= lo <= 65: return 'Africa/Indian Oc'
    if la < 0 and -90 <= lo <= -30: return 'S America'
    if la < 20 and 95 <= lo <= 130: return 'SE Asia'
    if -30 <= la <= 30 and (lo > 150 or lo < -100): return 'Pacific islands'
    return 'other'
E = {k: pd.read_csv(f'{ROOT}/outputs/eval_full_lstmq_rev1_{k}_cont.csv').set_index('stn') for k in ['S0']}
te = list(E['S0'].index); w = SH.shelf_width_km.reindex(te).values; reg = np.array([region(n) for n in te]); iv = te.index(VAR)
def sk(k, idx, r, p): d = E[k]; return 100 * (1 - d[r].values[idx].mean() / d[p].values[idx].mean())
def picks(idx):
    keys = sorted(set(reg[idx])); blocks = [idx[reg[idx] == k] for k in keys]; rng = np.random.default_rng(0)
    return [np.concatenate([blocks[j] for j in rng.choice(len(keys), len(keys), replace=True)]) for _ in range(B)]
pd.set_option('display.width', 300); pd.set_option('display.max_columns', 40); pd.set_option('display.max_rows', 300); pd.set_option('display.max_colwidth', 70)

# ---------------------------------------------------------------- distance on the sphere
def hav(la1, lo1, la2, lo2):
    la1, lo1, la2, lo2 = map(np.radians, (la1, lo1, la2, lo2)); a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2; return 6371.0 * 2 * np.arcsin(np.sqrt(a))
tla, tlo = sa.lat.reindex(te).values, sa.lon.reindex(te).values

# ---------------------------------------------------------------- E. the full model: skill against the distance to the nearest training gauge
trf = pd.read_csv(f'{ROOT}/catalog/exp_split_final.csv').query("fold == 'train'").name.values; DF = hav(tla[:, None], tlo[:, None], sa.lat.reindex(trf).values[None], sa.lon.reindex(trf).values[None]); d1f = DF.min(1); n500f = (DF <= 500).sum(1); S = E['S0']
print(f'\nE. the full model (760 training gauges): distance from each of the 84 test gauges to the nearest training gauge: min {d1f.min():.0f}, quartiles {np.percentile(d1f, 25):.0f} / {np.median(d1f):.0f} / {np.percentile(d1f, 75):.0f}, max {d1f.max():.0f} km; within 100 km for {int((d1f <= 100).sum())}, 100 to 250 km for {int(((d1f > 100) & (d1f <= 250)).sum())}, 250 to 500 km for {int(((d1f > 250) & (d1f <= 500)).sum())}, beyond 500 km for {int((d1f > 500).sum())}')
rows = []
for nm, m in (('nearest training gauge within 100 km', d1f <= 100), ('100 to 250 km', (d1f > 100) & (d1f <= 250)), ('250 to 500 km', (d1f > 250) & (d1f <= 500)), ('beyond 500 km', d1f > 500), ('beyond 250 km', d1f > 250), ('no training gauge within 500 km', n500f == 0), ('all 84', np.ones(len(te), bool))):
    for excl, mm in (('', m), (' (without Varennes)', m & (np.arange(len(te)) != iv))):
        if excl and not m[iv]: continue
        idx = np.where(mm)[0]
        if len(idx) < 2: continue
        row = dict(group=nm + excl, gauges=len(idx), median_km=round(float(np.median(d1f[idx]))))
        for lab, r, p in LEADS:
            v = sk('S0', idx, r, p); bs = [sk('S0', i, r, p) for i in picks(idx)]; row[lab] = f'{v:.1f} [{np.percentile(bs, 2.5):.1f}, {np.percentile(bs, 97.5):.1f}]'
        d = S.iloc[idx]; d = d[d.n_storm > 0]; row['storm windows'] = int(d.n_storm.sum()); row['storm 8 h'] = round(100 * (1 - np.sqrt((d.n_storm * d.s8_m ** 2).sum() / d.n_storm.sum()) / np.sqrt((d.n_storm * d.s8_p ** 2).sum() / d.n_storm.sum())), 1); row['storm 24 h'] = round(100 * (1 - np.sqrt((d.n_storm * d.s24_m ** 2).sum() / d.n_storm.sum()) / np.sqrt((d.n_storm * d.s24_p ** 2).sum() / d.n_storm.sum())), 1)
        rows.append(row)
DS = pd.DataFrame(rows); DS.to_csv(f'{O}/regime_checks_submitted_model_distance.csv', index=False); print(DS.to_string(index=False))
for lab, r, p in LEADS:
    v = 100 * (1 - S[r].values / S[p].values); k = np.arange(len(te)) != iv; rho, pv = stats.spearmanr(d1f, v); rho2, pv2 = stats.spearmanr(d1f[k], v[k]); rho3, pv3 = stats.spearmanr(n500f[k], v[k])
    print(f'  per-gauge skill at {lab} against nearest distance: Spearman {rho:+.2f} (p {pv:.3f}); without Varennes {rho2:+.2f} (p {pv2:.3f}); against training gauges within 500 km (without Varennes) {rho3:+.2f} (p {pv3:.3f})')
pd.DataFrame({'stn': te, 'd1_km': d1f.round(1), 'n500': n500f, 'shelf_km': w, 'region': reg, **{f'skill {lab}': (100 * (1 - S[r].values / S[p].values)).round(2) for lab, r, p in LEADS}}).to_csv(f'{O}/regime_checks_submitted_model_per_gauge.csv', index=False)

# ---------------------------------------------------------------- D. training sets
rows = []
for nm, f in [('full model (S0)', 'exp_split_final.csv')] + [(f'C{s}', f'exp_split_rev1_c298strat_s{s}.csv') for s in range(1, 6)] + [('C6-C10 (USA and Japan)', 'exp_split_c298usjp.csv')] + [(f'RN{s}', f'exp_split_rev1_r298narrow_s{s}.csv') for s in (1, 2, 3)] + [(f'RK{s}', f'exp_split_rev1_r298matched_s{s}.csv') for s in (1, 2, 3)]:
    if not os.path.exists(f'{ROOT}/catalog/{f}'): continue
    tr = pd.read_csv(f'{ROOT}/catalog/{f}').query("fold == 'train'").name; s = SH.reindex(tr)
    rows.append(dict(training_set=nm, split=f, gauges=len(tr), countries=tr.str.split('-').str[-2].nunique(), wide_shelf=int((s.shelf_width_km >= WIDE).sum()), wide_share_pct=round(100 * float((s.shelf_width_km >= WIDE).mean()), 1), no_sea_within_100km=int((s.sea_frac_100 == 0).sum()), shelf_missing=int(s.shelf_width_km.isna().sum())))
TS = pd.DataFrame(rows); TS.to_csv(f'{O}/regime_checks_training_sets.csv', index=False); print('\nD. training sets\n'); print(TS.to_string(index=False))
print('\nwrote outputs/rev1/regime_checks_submitted_model_distance.csv, regime_checks_submitted_model_per_gauge.csv, regime_checks_training_sets.csv')
