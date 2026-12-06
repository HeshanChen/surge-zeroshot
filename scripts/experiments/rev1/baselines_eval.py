"""Reference forecasts on the evaluation windows of the paper (Supplementary Table 2).

Every reference is scored on exactly the windows of the canonical evaluation (scripts/eval_full.py --continuous_only on the
84 test gauges; the windows are rebuilt here and checked against the dump of that evaluation: same issue hours, same truth).
The model forecasts are read from the dumps (submitted model and the three seeded repeats).

References (y = surge in cm, y0 = last observed value at issue time, L = lead in hours, m = mean of the gauge record):
  persistence          f = y0                                                    (the manuscript's reference)
  climatology          f = m
  damped_global        f = m + rho_L (y0 - m), rho_L fitted on the 760 TRAINING gauges only (one curve for all gauges)
  reg_gauge            f = S(t0+L); S = b0 + b1 p' + b2 |U|u + b3 |U|v fitted at the gauge itself (inverse barometer + wind regression)
All forcing is the reanalysis forcing the model receives over the forecast window, so every reference has the same forcing
information as the model. "Fitted at the gauge itself" uses the test gauge's own record, evaluation hours included: an
in-sample local model, which favours it. The model never saw the test gauges in training.
Skill of A over B at a lead = 100 * (1 - mean gauge RMSE of A / mean gauge RMSE of B), the manuscript's convention.
Intervals: region-block bootstrap (11 ocean regions, 4,000 redraws, seed 0), as scripts/experiments/rev1/rev1_summary.py.
Storm windows: windows whose true 48-h maximum is at or above the gauge's 99.9th percentile.
With --dump_ref FILE the per-window forecasts of one more regression, aligned with the model dump, are written to FILE (read by
scripts/experiments/rev1/local_regression_storms.py): S as in reg_gauge with trailing 12-h and 24-h mean wind stress and trailing 12-h
mean pressure added, fitted on the whole record of the test gauge, and started from the last observation,
f = S(t0+L) + r_L (y0 - S(t0)), r_L fitted at the gauge itself. It is not scored in the tables.
Usage: python3 scripts/experiments/rev1/baselines_eval.py [--nstations N] [--train_stride 48] [--dump_ref FILE]
Output: outputs/rev1/baselines_by_lead.csv, baselines_summary.csv
"""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..'))
import sys, os, argparse, warnings, time; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
ROOT = _ROOT; sys.path.insert(0, f'{ROOT}/src')
from data.dataset_v0 import load_station
Tctx, Ttgt, W, H = 208, 48, 256, 48; B = 4000
ap = argparse.ArgumentParser(); ap.add_argument('--split', default='exp_split_final.csv'); ap.add_argument('--dumps', nargs='+', default=['S0', 'A1', 'A2', 'A3'])
ap.add_argument('--dump_ref', default='', help='also write the per-window forecasts of the regression fitted on the whole record of each test gauge and started from the last observation, aligned with the model dump, to this .npz (read by scripts/experiments/rev1/local_regression_storms.py)'); ap.add_argument('--train_stride', type=int, default=48); ap.add_argument('--nstations', type=int, default=0, help='>0 = first N test gauges and 40 training gauges (smoke test only)'); ap.add_argument('--out', default=f'{ROOT}/outputs/rev1/baselines'); args = ap.parse_args()
sa = pd.read_csv(f'{ROOT}/catalog/static_attributes.csv').set_index('name'); sp = pd.read_csv(f'{ROOT}/catalog/{args.split}')
tr = [n for n in sp[sp.fold == 'train'].name if n in sa.index]; te = [n for n in sp[sp.fold == 'test'].name if n in sa.index]
if args.nstations: tr = tr[:40]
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
def wins(a, t, stride):                                   # window starts whose 256 rows are consecutive hours (as eval_full --continuous_only)
    st = np.arange(0, len(a) - W, stride); return st[(t[st + W - 1] - t[st]) == (W - 1)]
ar = np.arange(H)
# ---- 1. global coefficients from the training gauges only
t0 = time.time(); S11 = np.zeros(H); S1y = np.zeros(H); ntr = nw = 0
for n in tr:
    a, t = load_station(n, return_time=True)
    if a is None: continue
    st = wins(a, t, args.train_stride)
    if len(st) < 20: continue
    y = a[:, 0].astype('float64') * 100; m, sd = y.mean(), y.std() + 1e-6
    i0 = st + Tctx - 1; it = st[:, None] + Tctx + ar; d0 = (y[i0] - m) / sd; z = (y[it] - m) / sd
    S11 += (d0 ** 2).sum(); S1y += (d0[:, None] * z).sum(0); ntr += 1; nw += len(st)
RHO_G = S1y / S11                                                                           # (H,): rho_L
print(f'global coefficients from {ntr} training gauges, {nw:,} continuous windows (stride {args.train_stride} h), {time.time() - t0:.0f} s', flush=True)
print('  lead   rho(damped)')
for L in (1, 4, 8, 12, 24, 48): print(f'  {L:>3} h   {RHO_G[L - 1]:.3f}')
# ---- 2. the evaluation windows of the test gauges, and every reference
D = {k: np.load(f'{ROOT}/outputs/rev1/dump_{k}.npz') for k in args.dumps}; d0_ = D[args.dumps[0]]; off = np.r_[0, np.cumsum(d0_['n'])]; dstn = list(d0_['stn'])
for k in args.dumps[1:]: assert list(D[k]['stn']) == dstn and (D[k]['issue'] == d0_['issue']).all(), f'dump {k} holds other windows'
METHODS = ['persistence', 'climatology', 'damped_global', 'reg_gauge'] + [f'model_{k}' for k in args.dumps]
OUT = [m for m in METHODS if m not in [f'model_{k}' for k in args.dumps[1:]]]      # columns of the by-lead table; the repeats enter only rmse_model_min/max and model_runs_min/max
def trail(x, g, N, k):                                    # mean of x over the k hours ending at each row, on the true hourly clock; needs half of the hours present
    full = np.zeros(N); ok = np.zeros(N, bool); full[g] = x; ok[g] = True; cs = np.r_[0, np.cumsum(full)]; cn = np.r_[0, np.cumsum(ok)]
    i1 = g + 1; i0 = np.maximum(i1 - k, 0); cnt = cn[i1] - cn[i0]; out = (cs[i1] - cs[i0]) / np.maximum(cnt, 1); out[cnt < k / 2] = np.nan; return out
def ols(X, y):
    ok = np.isfinite(X).all(1) & np.isfinite(y); return np.linalg.lstsq(X[ok], y[ok], rcond=None)[0]
RM = {}; NN = {}; POOL = {}; ST = {}; NST = []; NWIN = []; GA = []; t0 = time.time(); todo = dstn[:args.nstations] if args.nstations else dstn
REFD = {}
def refs(y, X0, st, XL=None):
    """the references for the windows st; whatever is fitted at the gauge uses its whole record. With XL (--dump_ref) also the
    regression with the trailing terms, started from the last observation"""
    i0 = st + Tctx - 1; it = st[:, None] + Tctx + ar; tru = y[it]; y0 = y[i0]; m = y.mean(); F = {}
    F['persistence'] = np.repeat(y0[:, None], H, 1); F['climatology'] = np.full((len(st), H), m)
    dd = y0 - m; F['damped_global'] = m + RHO_G[None, :] * dd[:, None]
    for key, X in (('reg', X0), ('regL', XL)):
        if X is None: continue
        ok = np.isfinite(X).all(1); beta = np.linalg.lstsq(X[ok], y[ok], rcond=None)[0]; S = X @ beta; St = S[it]; r0 = y0 - S[i0]; assert np.isfinite(St).all() and np.isfinite(r0).all(), f'{key} regression undefined inside a continuous window'
        if key == 'reg': F['reg_gauge'] = St
        else: rr = (r0[:, None] * (tru - St)).sum(0) / (r0 ** 2).sum(); F['regL_anchor_gauge'] = St + rr[None, :] * r0[:, None]
    return F
for gi, n in enumerate(todo):
    a, t = load_station(n, return_time=True); st = wins(a, t, Ttgt); sl = slice(off[gi], off[gi + 1]); tru = d0_['tru'][sl].astype('float64'); i0 = st + Tctx - 1; it = st[:, None] + Tctx + ar
    y = a[:, 0].astype('float64') * 100
    assert len(st) == d0_['n'][gi] and (t[i0] == d0_['issue'][sl]).all() and np.abs(y[it] - tru).max() < 1e-3 and np.abs(y[i0] - d0_['pers'][sl]).max() < 1e-3, f'{n}: windows differ from the canonical evaluation'
    wu, wv, p = a[:, 1].astype('float64'), a[:, 2].astype('float64'), a[:, 3].astype('float64'); spd = np.hypot(wu, wv); tx, ty = spd * wu, spd * wv
    g = (t - t[0]).astype('int64'); N = int(g[-1]) + 1; X0 = np.c_[np.ones(len(y)), p - p.mean(), tx, ty]
    XL = np.c_[X0, trail(tx, g, N, 12), trail(ty, g, N, 12), trail(tx, g, N, 24), trail(ty, g, N, 24), trail(p, g, N, 12) - p.mean()] if args.dump_ref else None
    F = refs(y, X0, st, XL)
    for k in args.dumps: F[f'model_{k}'] = D[k]['pred'][sl].astype('float64')
    if args.dump_ref: REFD.setdefault('local', []).append(F['regL_anchor_gauge'].astype('float32'))
    storm = tru.max(1) >= float(d0_['thr999'][gi]); sst = ((tru - tru.mean(0, keepdims=True)) ** 2).sum(0)
    for mth in METHODS:
        e = F[mth] - tru; RM.setdefault(mth, []).append(np.sqrt((e ** 2).mean(0))); POOL.setdefault(mth, []).append(np.sqrt((e ** 2).mean()))
        NN.setdefault(mth, []).append(1 / (2 - (1 - (e ** 2).sum(0) / (sst + 1e-9)))); ST.setdefault(mth, []).append(np.sqrt((e[storm] ** 2).mean(0)) if storm.any() else np.full(H, np.nan))
    NST.append(int(storm.sum())); NWIN.append(len(st)); GA.append(n)
    if (gi + 1) % 20 == 0: print(f'  ...{gi + 1}/{len(todo)} test gauges, {time.time() - t0:.0f} s', flush=True)
RM = {k: np.array(v) for k, v in RM.items()}; NN = {k: np.array(v) for k, v in NN.items()}; POOL = {k: np.array(v) for k, v in POOL.items()}; ST = {k: np.array(v) for k, v in ST.items()}; NST = np.array(NST); G = len(GA)
MODELS = [f'model_{k}' for k in args.dumps]; REF = [m for m in METHODS if not m.startswith('model_')]
os.makedirs(os.path.dirname(args.out), exist_ok=True)
if args.dump_ref: np.savez_compressed(args.dump_ref, stn=np.array(GA), n=np.array(NWIN), issue=d0_['issue'][:int(np.sum(NWIN))], local=np.concatenate(REFD['local'])); print(f'wrote {args.dump_ref}')
# ---- 3. tables
rows = []
for L in range(1, H + 1):
    r = dict(lead_h=L)
    for m in OUT: r[f'rmse_{m}'] = round(float(RM[m][:, L - 1].mean()), 3)
    r['rmse_model_min'] = round(min(RM[m][:, L - 1].mean() for m in MODELS), 3); r['rmse_model_max'] = round(max(RM[m][:, L - 1].mean() for m in MODELS), 3)
    for m in OUT: r[f'nnse_{m}'] = round(float(NN[m][:, L - 1].mean()), 4)
    for m in OUT: r[f'skill_vs_persistence_{m}'] = round(100 * (1 - RM[m][:, L - 1].mean() / RM['persistence'][:, L - 1].mean()), 2)
    rows.append(r)
r = dict(lead_h='all')
for m in OUT: r[f'rmse_{m}'] = round(float(POOL[m].mean()), 3); r[f'skill_vs_persistence_{m}'] = round(100 * (1 - POOL[m].mean() / POOL['persistence'].mean()), 2)
r['rmse_model_min'] = round(min(POOL[m].mean() for m in MODELS), 3); r['rmse_model_max'] = round(max(POOL[m].mean() for m in MODELS), 3); rows.append(r)
BL = pd.DataFrame(rows); BL.to_csv(f'{args.out}_by_lead.csv', index=False)
reg = np.array([region(n) for n in GA]); keys = sorted(set(reg)); blocks = [np.where(reg == k)[0] for k in keys]; rng = np.random.default_rng(0); PICK = [np.concatenate([blocks[j] for j in rng.choice(len(keys), len(keys), replace=True)]) for _ in range(B)]
def ci(a, b):                                             # skill of a over b: 100 * (1 - mean a / mean b), with the region-block interval
    v = [100 * (1 - a[i].mean() / b[i].mean()) for i in PICK]; lo, hi = np.nanpercentile(v, [2.5, 97.5]); return 100 * (1 - a.mean() / b.mean()), lo, hi
rows = []; M0 = MODELS[0]
for key, get in [('4 h', lambda X: X[:, 3]), ('8 h', lambda X: X[:, 7]), ('12 h', lambda X: X[:, 11]), ('24 h', lambda X: X[:, 23]), ('48 h', lambda X: X[:, 47]), ('all leads', None)]:
    val = (lambda m: POOL[m]) if get is None else (lambda m, get=get: get(RM[m]))
    for ref in REF:
        s, lo, hi = ci(val(M0), val(ref)); runs = [100 * (1 - val(mm).mean() / val(ref).mean()) for mm in MODELS]
        rows.append(dict(row=key, reference=ref, rmse_reference_cm=round(float(val(ref).mean()), 3), rmse_model_cm=round(float(val(M0).mean()), 3), reference_skill_vs_persistence=round(100 * (1 - val(ref).mean() / val('persistence').mean()), 2),
                         model_skill_vs_reference=round(s, 2), ci_lo=round(lo, 2), ci_hi=round(hi, 2), model_runs_min=round(min(runs), 2), model_runs_max=round(max(runs), 2), gauges_model_lower=int((val(M0) < val(ref)).sum()), gauges=G))
for L in (8, 24):                                         # storm windows (true 48-h maximum in the top 0.1% of the gauge record), gauges that have any
    ok = NST > 0
    for ref in REF:
        a_, b_ = ST[M0][ok, L - 1], ST[ref][ok, L - 1]; v = [100 * (1 - np.nanmean(ST[M0][i, L - 1]) / np.nanmean(ST[ref][i, L - 1])) for i in PICK]; lo, hi = np.nanpercentile(v, [2.5, 97.5]); runs = [100 * (1 - ST[mm][ok, L - 1].mean() / b_.mean()) for mm in MODELS]
        rows.append(dict(row=f'storm windows, {L} h', reference=ref, rmse_reference_cm=round(float(b_.mean()), 3), rmse_model_cm=round(float(a_.mean()), 3), reference_skill_vs_persistence=round(100 * (1 - b_.mean() / ST['persistence'][ok, L - 1].mean()), 2),
                         model_skill_vs_reference=round(100 * (1 - a_.mean() / b_.mean()), 2), ci_lo=round(lo, 2), ci_hi=round(hi, 2), model_runs_min=round(min(runs), 2), model_runs_max=round(max(runs), 2), gauges_model_lower=int((a_ < b_).sum()), gauges=int(ok.sum())))
SM = pd.DataFrame(rows); SM.to_csv(f'{args.out}_summary.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30); pd.set_option('display.max_rows', 300)
print(f'\n{G} test gauges, {int(np.sum(NWIN)):,} windows, {int(NST.sum())} storm windows at {int((NST > 0).sum())} gauges; model = {M0} (range over {len(MODELS)} runs in model_runs_min/max)')
print(SM.to_string(index=False))
print('\nmean gauge RMSE (cm) by lead:'); print(BL[BL.lead_h.isin([1, 4, 8, 12, 24, 36, 48, 'all'])][['lead_h'] + [f'rmse_{m}' for m in REF + [M0]]].rename(columns=lambda c: c.replace('rmse_', '')).to_string(index=False))
print(f'\nwrote {args.out}_by_lead.csv and {args.out}_summary.csv')
