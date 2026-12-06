"""Catalogue-confirmed seismic mask: does retraining with it change the model?

The design and the reading rules were written before the training finished.
  M1            760 gauges, seed 1, seismic mask of the training and validation gauges limited to catalogue-confirmed pairs
  S0, A1-A3     the same recipe with the manuscript's mask (submitted model and seeds 1-3); A1 shares M1's seed
Evaluation (a): canonical, manuscript mask at the test gauges (tags lstmq_rev1_<run>).
Evaluation (b): confirmed mask at the test gauges (tags lstmq_rev1_<run>_cmask; S0, A1, M1).
Six metrics, all from evaluation (a): skill over persistence at 8 h, 24 h and all leads
(100 * (1 - mean gauge RMSE / mean gauge persistence RMSE)); skill at 8 h inside storm windows (48-h maximum at or above
the gauge's 99.9th percentile; the same ratio of gauge means over the gauges that have storm windows, as in
scripts/experiments/rev1/rev1_summary.py and outputs/rev1/checks_760.csv; the value pooled over windows is listed beside it); peak capture (mean forecast at the true peak hour / mean true peak);
share of storm windows whose q99 at the peak hour is at or above the peak.
Pre-specified yardstick: M1 inside or outside the range of the four runs with the manuscript's mask.
Intervals for paired differences: region-block bootstrap over the test gauges (11 ocean regions, 4,000 redraws, seed 0).
Usage: python3 scripts/experiments/rev1/mask_retrain_summary.py
Output: outputs/rev1/mask_retrain_summary.csv, mask_retrain_pairs.csv, mask_retrain_per_gauge.csv
"""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..'))
import os, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
ROOT = _ROOT; O = f'{ROOT}/outputs/rev1'; B = 4000
sa = pd.read_csv(f'{ROOT}/catalog/static_attributes.csv').set_index('name')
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
def table(tag): f = f'{ROOT}/outputs/eval_full_{tag}_cont.csv'; return pd.read_csv(f).set_index('stn') if os.path.exists(f) else None
def metrics(tag, dump):
    d = table(tag)
    if d is None: return None
    s = d[d.n_storm > 0]; pool = lambda c: np.sqrt((s.n_storm * s[c] ** 2).sum() / s.n_storm.sum())
    m = {'windows': int(d.nwin.sum()), '8 h': 100 * (1 - d.r8.mean() / d.p8.mean()), '24 h': 100 * (1 - d.r24.mean() / d.p24.mean()), 'all leads': 100 * (1 - d.rmse_p.mean() / d.prmse_p.mean()),
         'storm windows': int(d.n_storm.sum()), 'storm 8 h': 100 * (1 - s.s8_m.mean() / s.s8_p.mean()), 'storm 24 h': 100 * (1 - s.s24_m.mean() / s.s24_p.mean()), 'storm 8 h, pooled over windows': 100 * (1 - pool('s8_m') / pool('s8_p'))}
    if os.path.exists(dump):
        z = dict(np.load(dump, allow_pickle=True)); off = np.r_[0, np.cumsum(z['n'])]; pk_p, pk_t, pk_q = [], [], []
        for g in range(len(z['stn'])):
            sl = slice(off[g], off[g + 1]); tru = z['tru'][sl]; wm = tru.max(1) >= z['thr999'][g]
            if wm.any(): it = tru[wm].argmax(1); ar = np.arange(len(it)); pk_t += tru[wm][ar, it].tolist(); pk_p += z['pred'][sl][wm][ar, it].tolist(); pk_q += z['q99'][sl][wm][ar, it].tolist()
        pk_p, pk_t, pk_q = map(np.array, (pk_p, pk_t, pk_q)); assert len(pk_t) == m['storm windows'], f'{tag}: storm windows in the dump ({len(pk_t)}) and in the table ({m["storm windows"]}) differ'
        m['peak capture'] = pk_p.mean() / pk_t.mean(); m['q99 covers peak (%)'] = 100 * (pk_q >= pk_t).mean()
    return m
SIX = ['8 h', '24 h', 'all leads', 'storm 8 h', 'peak capture', 'q99 covers peak (%)']; pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30); pd.set_option('display.max_rows', 200)
# ---------------------------------------------------------------- evaluation (a)
rows = {k: metrics(f'lstmq_rev1_{k}', f'{O}/dump_{k}.npz') for k in ('S0', 'A1', 'A2', 'A3', 'M1')}; base = [k for k in ('S0', 'A1', 'A2', 'A3') if rows[k]]
TA = pd.DataFrame({k: v for k, v in rows.items() if v}).T; print('(a) canonical evaluation, manuscript mask at the test gauges\n'); print(TA.round(3).to_string())
out = []
if rows['M1']:
    print('\npre-specified comparison: M1 against the range of the four runs with the manuscript mask')
    for c in SIX:
        lo, hi = min(rows[k][c] for k in base), max(rows[k][c] for k in base); v = rows['M1'][c]; where = 'inside' if lo <= v <= hi else ('above' if v > hi else 'below')
        out.append(dict(evaluation='a', metric=c, baseline_min=lo, baseline_max=hi, A1=rows['A1'][c], M1=v, M1_minus_A1=v - rows['A1'][c], M1_position=where)); print(f'  {c:22s} four runs {lo:7.3f} to {hi:7.3f} | A1 {rows["A1"][c]:7.3f} | M1 {v:7.3f} | {where}')
    n_out = sum(r['M1_position'] != 'inside' for r in out); print(f'\n  -> reading {1 if n_out == 0 else 2} of the design note ({6 - n_out} of 6 metrics inside the range)')
else: print('\nM1 is not evaluated yet: only the baseline rows are shown')
# ---------------------------------------------------------------- evaluation (b)
rb = {k: metrics(f'lstmq_rev1_{k}_cmask', f'{O}/dump_{k}_cmask.npz') for k in ('S0', 'A1', 'M1')}; old = metrics('lstmq_rev1_S0_confirmedmask', '')
TB = pd.DataFrame({f'{k}, confirmed mask at test': v for k, v in rb.items() if v}).T
if len(TB): print('\n(b) confirmed mask at the test gauges\n'); print(TB.round(3).to_string())
if old and rb['S0']: print(f"\nsubmitted model, first version of the confirmed mask (2026-12-04 17:43; one extra masked hour per confirmed window): windows {old['windows']:,}, 8 h {old['8 h']:.3f}, 24 h {old['24 h']:.3f}, all leads {old['all leads']:.3f}, storm windows {old['storm windows']:,}\n"
                           f"submitted model, corrected confirmed mask: windows {rb['S0']['windows']:,}, 8 h {rb['S0']['8 h']:.3f}, 24 h {rb['S0']['24 h']:.3f}, all leads {rb['S0']['all leads']:.3f}, storm windows {rb['S0']['storm windows']:,}")
# ---------------------------------------------------------------- paired differences M1 - A1
pairs = []
def pair(ta, tb, label):
    a, b = table(ta), table(tb)
    if a is None or b is None: return
    assert list(a.index) == list(b.index); te = list(a.index); reg = np.array([region(n) for n in te]); keys = sorted(set(reg)); idx0 = np.arange(len(te)); blocks = [idx0[reg == k] for k in keys]; rng = np.random.default_rng(0)
    PICK = [np.concatenate([blocks[j] for j in rng.choice(len(keys), len(keys), replace=True)]) for _ in range(B)]
    for lab, r, p in (('8 h', 'r8', 'p8'), ('24 h', 'r24', 'p24'), ('48 h', 'r48', 'p48'), ('all leads', 'rmse_p', 'prmse_p')):
        f = lambda i: 100 * (1 - a[r].values[i].mean() / a[p].values[i].mean()) - 100 * (1 - b[r].values[i].mean() / b[p].values[i].mean()); bs = [f(i) for i in PICK]
        pairs.append(dict(evaluation=label, lead=lab, skill_A=100 * (1 - a[r].mean() / a[p].mean()), skill_B=100 * (1 - b[r].mean() / b[p].mean()), difference_points=f(idx0), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), gauges_A_lower_rmse=int((a[r].values < b[r].values).sum()), gauges=len(te)))
pair('lstmq_rev1_M1', 'lstmq_rev1_A1', 'M1 minus A1, manuscript mask at test'); pair('lstmq_rev1_M1_cmask', 'lstmq_rev1_A1_cmask', 'M1 minus A1, confirmed mask at test')
pair('lstmq_rev1_A2', 'lstmq_rev1_A1', 'for scale: A2 minus A1 (two seeds, same mask)'); pair('lstmq_rev1_A3', 'lstmq_rev1_A1', 'for scale: A3 minus A1 (two seeds, same mask)')
PT = pd.DataFrame(pairs)
if len(PT): PT.round(3).to_csv(f'{O}/mask_retrain_pairs.csv', index=False); print('\npaired differences in skill (points), bootstrap interval over gauges\n'); print(PT.round(2).to_string(index=False))
# ---------------------------------------------------------------- test gauges the mask touches most
chk = pd.read_csv(f'{O}/seismic_mask_check.csv').set_index('stn'); a, b = table('lstmq_rev1_M1_cmask'), table('lstmq_rev1_A1_cmask'); a0, b0 = table('lstmq_rev1_M1'), table('lstmq_rev1_A1')
if a is not None and b is not None:
    te = list(a.index); c = chk.reindex(te); G = pd.DataFrame({'stn': te, 'hours_restored': (c.masked - c.masked_runup_near).values, 'p999_hours_restored': (c.p999_masked - c.p999_masked_runup_near).values, 'p999_hours': c.p999_hours.values,
                                                              'windows_manuscript_mask': b0.nwin.values, 'windows_confirmed_mask': b.nwin.values})
    for lab, r, p in (('8 h', 'r8', 'p8'), ('24 h', 'r24', 'p24')):
        G[f'A1 {lab}'] = 100 * (1 - b[r].values / b[p].values); G[f'M1 {lab}'] = 100 * (1 - a[r].values / a[p].values); G[f'M1 minus A1 {lab}'] = G[f'M1 {lab}'] - G[f'A1 {lab}']
    G.round(3).to_csv(f'{O}/mask_retrain_per_gauge.csv', index=False); top = G.sort_values('p999_hours_restored', ascending=False).head(12)
    print('\ntest gauges with the most extreme hours restored by the confirmed mask (evaluation b; per-gauge skill, %)\n'); print(top[['stn', 'p999_hours_restored', 'p999_hours', 'windows_manuscript_mask', 'windows_confirmed_mask', 'A1 8 h', 'M1 8 h', 'M1 minus A1 8 h', 'A1 24 h', 'M1 24 h', 'M1 minus A1 24 h']].round(1).to_string(index=False))
    k = G.p999_hours_restored > 0; print(f"\n  gauges with restored extreme hours: {int(k.sum())}; mean M1 minus A1 at 8 h there {G[k]['M1 minus A1 8 h'].mean():+.2f}, elsewhere {G[~k]['M1 minus A1 8 h'].mean():+.2f}; at 24 h {G[k]['M1 minus A1 24 h'].mean():+.2f}, elsewhere {G[~k]['M1 minus A1 24 h'].mean():+.2f}")
S = pd.concat([TA.assign(evaluation='a: manuscript mask at test'), TB.assign(evaluation='b: confirmed mask at test')]) if len(TB) else TA.assign(evaluation='a: manuscript mask at test'); S.round(4).to_csv(f'{O}/mask_retrain_summary.csv')
if out: pd.DataFrame(out).round(4).to_csv(f'{O}/mask_retrain_reading.csv', index=False)
print('\nwrote outputs/rev1/mask_retrain_summary.csv' + (', mask_retrain_pairs.csv' if len(PT) else '') + '')
