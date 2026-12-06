"""Coast-type intervention: does a coast type have to be in the training set, with the countries unchanged?
(analysis written before the trainings finished)

  RN1-RN3  298 gauges with a shelf narrower than 100 km (no wide-shelf gauge)
  RK1-RK3  the same countries and the same number of gauges per country, any shelf (30 to 32% wide-shelf gauges)
  C1-C5    the diverse arm of the composition experiment (49 to 51 countries); C6-C10 the two-country arm; for reference
Test gauges are grouped by shelf width (outputs/regime_shelf_descriptors.csv): wide = 100 km or more (21), other (63).
Skill of a run in a group = 100 * (1 - mean gauge RMSE / mean gauge persistence RMSE) over the gauges of the group, from the
per-gauge tables of the canonical evaluation (outputs/eval_full_lstmq_rev1_<run>_cont.csv).
Pre-specified yardstick: two arms are 'separated' when every run of one exceeds every run of the other. Primary lead 8 h.
Also reported: the mean difference between the arms with a region-block bootstrap interval over the test gauges of the
group (4,000 redraws, seed 0), and the per-gauge change.
Usage: python3 scripts/experiments/rev1/regime_intervention.py
Output: outputs/rev1/regime_intervention_runs.csv, regime_intervention_summary.csv, regime_intervention_per_gauge.csv
"""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..'))
import os, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
ROOT = _ROOT; O = f'{ROOT}/outputs/rev1'; B = 4000; WIDE = 100.0; LEADS = [('8 h', 'r8', 'p8'), ('24 h', 'r24', 'p24'), ('all leads', 'rmse_p', 'prmse_p')]
sa = pd.read_csv(f'{ROOT}/catalog/static_attributes.csv').set_index('name'); shelf = pd.read_csv(f'{ROOT}/outputs/regime_shelf_descriptors.csv').set_index('stn').shelf_width_km; country = lambda n: n.split('-')[-2]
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
ARMS = {'narrow shelves only (RN)': [f'RN{i}' for i in (1, 2, 3)], 'same countries, any shelf (RK)': [f'RK{i}' for i in (1, 2, 3)], 'diverse, 49 to 51 countries (C1-C5)': [f'C{i}' for i in range(1, 6)], 'USA and Japan (C6-C10)': [f'C{i}' for i in range(6, 11)]}
E = {}
for arm, ks in ARMS.items():
    for k in ks:
        f = f'{ROOT}/outputs/eval_full_lstmq_rev1_{k}_cont.csv'
        if os.path.exists(f): E[k] = pd.read_csv(f).set_index('stn')
have = {arm: [k for k in ks if k in E] for arm, ks in ARMS.items()}; print('runs found: ' + '; '.join(f'{a}: {len(v)} of {len(ARMS[a])}' for a, v in have.items()))
te = list(E[next(iter(E))].index); assert all(list(d.index) == te for d in E.values()), 'the per-gauge tables list different gauges'
w = shelf.reindex(te); trc = set()
f1 = f'{ROOT}/catalog/exp_split_rev1_r298narrow_s1.csv'
if os.path.exists(f1): trc = set(country(n) for s in (1, 2, 3) for n in pd.read_csv(f'{ROOT}/catalog/exp_split_rev1_r298narrow_s{s}.csv').query("fold == 'train'").name)
GR = {'wide shelf (100 km or more)': np.where(w >= WIDE)[0], 'other test gauges': np.where(w < WIDE)[0], 'wide shelf, country in the training sets': np.array([i for i, n in enumerate(te) if w[n] >= WIDE and country(n) in trc], int),
      'shelf below 50 km': np.where(w < 50)[0], 'shelf 50 to 100 km': np.where((w >= 50) & (w < WIDE))[0], 'all 84': np.arange(len(te))}
def sk(k, idx, r, p): d = E[k]; return 100 * (1 - d[r].values[idx].mean() / d[p].values[idx].mean())
rows = []
for arm, ks in have.items():
    for k in ks:
        for g, idx in GR.items(): rows.append(dict(arm=arm, run=k, group=g, gauges=len(idx), **{lab: round(sk(k, idx, r, p), 2) for lab, r, p in LEADS}))
RUNS = pd.DataFrame(rows); RUNS.to_csv(f'{O}/regime_intervention_runs.csv', index=False)
reg = np.array([region(n) for n in te]); out = []; A, Bm = 'same countries, any shelf (RK)', 'narrow shelves only (RN)'
for g, idx in GR.items():
    keys = sorted(set(reg[idx])); blocks = [idx[reg[idx] == k] for k in keys]; rng = np.random.default_rng(0); PICK = [np.concatenate([blocks[j] for j in rng.choice(len(keys), len(keys), replace=True)]) for _ in range(B)]
    for lab, r, p in LEADS:
        row = dict(group=g, gauges=len(idx), lead=lab)
        for arm, ks in have.items():
            v = [sk(k, idx, r, p) for k in ks]; row[arm] = f'{min(v):.1f} to {max(v):.1f}' if v else ''; row[arm + ' mean'] = round(float(np.mean(v)), 2) if v else np.nan
        if have[A] and have[Bm]:
            a_ = [sk(k, idx, r, p) for k in have[A]]; b_ = [sk(k, idx, r, p) for k in have[Bm]]; d = float(np.mean(a_) - np.mean(b_)); bs = [np.mean([sk(k, i, r, p) for k in have[A]]) - np.mean([sk(k, i, r, p) for k in have[Bm]]) for i in PICK]
            row.update({'RK minus RN': round(d, 2), 'lo': round(float(np.percentile(bs, 2.5)), 2), 'hi': round(float(np.percentile(bs, 97.5)), 2), 'separated': 'RK above RN' if min(a_) > max(b_) else ('RN above RK' if min(b_) > max(a_) else 'no'), 'runs': f'{len(a_)} and {len(b_)}'})
        out.append(row)
S = pd.DataFrame(out); S.to_csv(f'{O}/regime_intervention_summary.csv', index=False)
pd.set_option('display.width', 330); pd.set_option('display.max_columns', 40); pd.set_option('display.max_rows', 200); print(S.drop(columns=[c for c in S.columns if c.endswith(' mean')]).to_string(index=False))
if have[A] and have[Bm]:
    PG = pd.DataFrame({'stn': te, 'shelf_km': w.values, 'wide': (w >= WIDE).values, 'country': [country(n) for n in te], 'country_in_training': [country(n) in trc for n in te], 'region': reg})
    for lab, r, p in LEADS[:2]:
        for nm, ks in (('RK', have[A]), ('RN', have[Bm]), ('C1-C5', have['diverse, 49 to 51 countries (C1-C5)'])):
            if ks: PG[f'{nm} {lab}'] = np.mean([100 * (1 - E[k][r].values / E[k][p].values) for k in ks], 0)
        PG[f'RK minus RN {lab}'] = PG[f'RK {lab}'] - PG[f'RN {lab}']
    PG.round(2).to_csv(f'{O}/regime_intervention_per_gauge.csv', index=False); print('\nwide-shelf test gauges, per-gauge skill at 8 h (mean of the runs of each arm):'); print(PG[PG.wide].sort_values('RK minus RN 8 h')[['stn', 'shelf_km', 'country_in_training', 'RN 8 h', 'RK 8 h', 'RK minus RN 8 h', 'RN 24 h', 'RK 24 h', 'RK minus RN 24 h']].round(1).to_string(index=False))
    q = S[(S.lead == '8 h')].set_index('group'); a1 = q.loc['wide shelf (100 km or more)', 'separated']; a2 = q.loc['other test gauges', 'separated']
    reading = 1 if (a1 == 'RK above RN' and a2 != 'RK above RN') else (2 if (a1 == 'RK above RN' and a2 == 'RK above RN') else 3)
    print(f"\npre-specified reading at 8 h with {q.loc['all 84', 'runs']} runs: wide-shelf test gauges '{a1}', other test gauges '{a2}' -> reading {reading} of the design note" + ('' if len(have[A]) == 3 and len(have[Bm]) == 3 else ' (INCOMPLETE: not all six runs are in)'))
print('\nwrote outputs/rev1/regime_intervention_runs.csv, regime_intervention_summary.csv' + (', regime_intervention_per_gauge.csv' if have[A] and have[Bm] else '') + '')
