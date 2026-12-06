"""Does the precipitation input matter? (precipitation ablation)

Two tests on the canonical evaluation (84 test gauges, 170,955 continuous windows; dumps written by scripts/eval_full.py --dump):
  retrained without it   D1 = the final recipe trained with the precipitation channel set to zero (seed 1), against the
                         four runs trained with it (submitted model S0 and seeds 1-3 = A1-A3; A1 has the same seed as D1)
  switched off at use    the submitted model evaluated with the standardised precipitation channel set to zero (that is, the
                         gauge's mean precipitation) in the context and in the forecast hours; windows identical to S0
Skill = 100 * (1 - mean gauge RMSE / mean gauge persistence RMSE). Storm windows = true 48-h maximum at or above the
gauge's 99.9th percentile; storm skill = 100 * (1 - RMSE of the model / RMSE of persistence) over all storm windows;
peak capture = mean forecast at the true peak hour / mean true peak; q99 covers = share of storm windows with q99 at the
true peak hour at or above the true peak. Intervals: region-block bootstrap over gauges (11 ocean regions, 4,000 redraws, seed 0).
Usage: python3 scripts/experiments/rev1/precip_checks.py
Output: outputs/rev1/precip_checks.csv (by lead), precip_checks_storm.csv, precip_checks_per_gauge.csv
"""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..'))
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
ROOT = _ROOT; O = f'{ROOT}/outputs/rev1'; B = 4000; LEADS = [4, 8, 12, 24, 36, 48]; LAB = [f'{L} h' for L in LEADS] + ['all leads']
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
RUNS = {'S0': 'dump_S0.npz', 'A1': 'dump_A1.npz', 'A2': 'dump_A2.npz', 'A3': 'dump_A3.npz', 'D1': 'dump_D1.npz', 'S0off': 'dump_S0_precipoff_infer.npz'}
D = {k: dict(np.load(f'{O}/{f}', allow_pickle=True)) for k, f in RUNS.items()}; stn = [str(s) for s in D['S0']['stn']]; G = len(stn); off = np.r_[0, np.cumsum(D['S0']['n'])]
for k in D: assert (D[k]['n'] == D['S0']['n']).all() and (D[k]['issue'] == D['S0']['issue']).all() and np.allclose(D[k]['tru'], D['S0']['tru'], atol=1e-3), f'{k}: windows differ from S0'
tru = D['S0']['tru']; pers = D['S0']['pers']; idx = [L - 1 for L in LEADS]
def per_gauge(pred):
    R = np.zeros((G, len(LEADS) + 1))
    for g in range(G):
        e = pred[off[g]:off[g + 1]] - tru[off[g]:off[g + 1]]; R[g, :-1] = np.sqrt((e[:, idx] ** 2).mean(0)); R[g, -1] = np.sqrt((e ** 2).mean())
    return R
R = {k: per_gauge(D[k]['pred']) for k in D}; P = per_gauge(np.repeat(pers[:, None], tru.shape[1], 1))
reg = np.array([region(n) for n in stn]); keys = sorted(set(reg)); blocks = [np.where(reg == k)[0] for k in keys]; rng = np.random.default_rng(0)
PICK = [np.concatenate([blocks[j] for j in rng.choice(len(keys), len(keys), replace=True)]) for _ in range(B)]
sk = lambda r, i=slice(None): 100 * (1 - r[i].mean(0) / P[i].mean(0))
def dci(a, b): v = np.array([sk(R[a], i) - sk(R[b], i) for i in PICK]); return sk(R[a]) - sk(R[b]), np.percentile(v, 2.5, axis=0), np.percentile(v, 97.5, axis=0)
S = {k: sk(R[k]) for k in D}; base = np.stack([S[k] for k in ('S0', 'A1', 'A2', 'A3')]); d_off, lo_off, hi_off = dci('S0off', 'S0'); d_d1, lo_d1, hi_d1 = dci('D1', 'A1')
T = pd.DataFrame({'row': LAB, 'S0 (submitted)': S['S0'], 'four runs with precipitation, min': base.min(0), 'four runs with precipitation, max': base.max(0), 'D1 retrained without': S['D1'], 'D1 minus A1 (same seed)': d_d1, 'D1 minus A1 lo': lo_d1, 'D1 minus A1 hi': hi_d1,
                  'S0 switched off at use': S['S0off'], 'switched off minus S0': d_off, 'switched off minus S0 lo': lo_off, 'switched off minus S0 hi': hi_off,
                  'RMSE S0 cm': R['S0'].mean(0), 'RMSE switched off cm': R['S0off'].mean(0), 'gauges worse when switched off': (R['S0off'] > R['S0']).sum(0)}).round(3)
T.to_csv(f'{O}/precip_checks.csv', index=False)
# storm windows
gid = np.repeat(np.arange(G), D['S0']['n']); storm = tru.max(1) >= D['S0']['thr999'][gid]; ws = np.where(storm)[0]; pk = tru[ws].argmax(1); tp = tru[ws, pk]; gs = gid[ws]; byg = [np.where(gs == g)[0] for g in range(G)]
def storm_stats(k, sel):
    d = D[k]; e = d['pred'][ws][sel] - tru[ws][sel]; p = pers[ws][sel][:, None] - tru[ws][sel]; o = {f'storm skill {L} h': 100 * (1 - np.sqrt((e[:, L - 1] ** 2).mean()) / np.sqrt((p[:, L - 1] ** 2).mean())) for L in (8, 24, 48)}
    o['storm skill all leads'] = 100 * (1 - np.sqrt((e ** 2).mean()) / np.sqrt((p ** 2).mean())); o['peak capture'] = d['pred'][ws, pk][sel].sum() / tp[sel].sum(); o['q99 covers the peak, %'] = 100 * (d['q99'][ws, pk][sel] >= tp[sel]).mean(); return o
allw = np.arange(len(ws)); rows = []; PW = [np.concatenate([byg[g] for g in i]) for i in PICK]
for k in D:
    s = storm_stats(k, allw); bs = pd.DataFrame([storm_stats(k, i) for i in PW]); rows.append(dict(run=k, windows=len(ws), **{c: round(v, 3) for c, v in s.items()}, **{f'{c} lo': round(bs[c].quantile(0.025), 3) for c in s}, **{f'{c} hi': round(bs[c].quantile(0.975), 3) for c in s}))
for a, b in (('S0off', 'S0'), ('D1', 'A1')):
    s = {c: storm_stats(a, allw)[c] - storm_stats(b, allw)[c] for c in storm_stats(a, allw)}; bs = pd.DataFrame([{c: storm_stats(a, i)[c] - storm_stats(b, i)[c] for c in s} for i in PW])
    rows.append(dict(run=f'{a} minus {b}', windows=len(ws), **{c: round(v, 3) for c, v in s.items()}, **{f'{c} lo': round(bs[c].quantile(0.025), 3) for c in s}, **{f'{c} hi': round(bs[c].quantile(0.975), 3) for c in s}))
ST = pd.DataFrame(rows); ST.to_csv(f'{O}/precip_checks_storm.csv', index=False)
PG = pd.DataFrame({'stn': stn, 'region': reg, 'windows': D['S0']['n'], 'storm_windows': [len(b) for b in byg], 'rmse_all_S0_cm': R['S0'][:, -1], 'rmse_all_switched_off_cm': R['S0off'][:, -1], 'rmse_all_D1_cm': R['D1'][:, -1], 'rmse_all_A1_cm': R['A1'][:, -1]})
PG['switched_off_change_pct'] = 100 * (PG.rmse_all_switched_off_cm / PG.rmse_all_S0_cm - 1); PG['D1_vs_A1_change_pct'] = 100 * (PG.rmse_all_D1_cm / PG.rmse_all_A1_cm - 1); PG = PG.join(sa[['lat', 'lon', 'tidal_range_m']], on='stn'); PG.round(3).to_csv(f'{O}/precip_checks_per_gauge.csv', index=False)
pd.set_option('display.width', 320); pd.set_option('display.max_columns', 40)
print(f'{G} gauges, {len(tru):,} windows, {len(ws):,} storm windows at {sum(len(b) > 0 for b in byg)} gauges\n'); print(T.T.to_string(header=False)); print(); c0 = [c for c in ST.columns if not c.endswith(' lo') and not c.endswith(' hi')]; print(ST[c0].to_string(index=False)); print()
print(ST[ST.run.str.contains('minus')].T.to_string(header=False)); print()
q = PG.switched_off_change_pct; print(f'switching precipitation off at use, all-lead RMSE per gauge: median change {q.median():+.2f}%, quartiles {q.quantile(0.25):+.2f}% to {q.quantile(0.75):+.2f}%, higher at {int((q > 0).sum())} of {G} gauges, more than 1% higher at {int((q > 1).sum())}, more than 1% lower at {int((q < -1).sum())}')
print(PG.sort_values('switched_off_change_pct', ascending=False).head(8)[['stn', 'region', 'lat', 'rmse_all_S0_cm', 'rmse_all_switched_off_cm', 'switched_off_change_pct', 'D1_vs_A1_change_pct']].round(2).to_string(index=False))
q = PG.D1_vs_A1_change_pct; print(f'retrained without precipitation against the same seed with it, all-lead RMSE per gauge: median change {q.median():+.2f}%, quartiles {q.quantile(0.25):+.2f}% to {q.quantile(0.75):+.2f}%, lower at {int((q < 0).sum())} of {G} gauges')
print('\nwrote outputs/rev1/precip_checks.csv, precip_checks_storm.csv, precip_checks_per_gauge.csv')
