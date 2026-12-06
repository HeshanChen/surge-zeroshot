"""Regression of surge on pressure and wind stress fitted on the 208 h before each forecast (Supplementary Table 2).

The model reads only 208 hours of water level at a test gauge. This reference is given the same information: for every
forecast a regression is fitted on the 208-hour context of that window and on nothing else from the gauge, it receives the
same forcing over the 48 forecast hours, and whatever cannot be learned from 208 hours may be learned from the training
gauges, as the model's weights are.
  regression   S = b0 + b1 p' + b2 |U|u + b3 |U|v (4 terms), or with trailing 12-h and 24-h mean wind stress and trailing
               12-h mean pressure added (9 terms); least squares on context hours 24 to 208 of the window (earlier hours
               have no complete 24-h trailing mean); p' = pressure minus its context mean
  shrinkage    ridge of strength lam (0 = ordinary least squares): penalty lam * n * var(term) on the distance of each
               coefficient from its prior; prior = the static inverse barometer (-0.9945 cm/hPa) for the pressure term,
               zero for every other term; the intercept is free
  forecast     S(t0+L) + rho_L (y0 - S(t0)); rho_L is either one curve learned on TRAINING gauges with the same regression
               ('global damping') or phi^L, phi = lag-1 autocorrelation of the context residuals ('context damping')
  selection    the configuration (terms, lam, damping) with the lowest all-lead RMSE on the 40 VALIDATION gauges is the one
               reported for the test gauges; every configuration is listed as well, with the best one on the test gauges
Scored on exactly the windows of the canonical evaluation (84 test gauges, checked against the dump of scripts/eval_full.py),
against the submitted model and persistence.
Skill of A over B = 100 * (1 - mean gauge RMSE of A / mean gauge RMSE of B); region-block bootstrap intervals (11 ocean
regions, 4,000 redraws, seed 0). Storm windows = true 48-h maximum at or above the gauge's 99.9th percentile.
Usage: python3 scripts/experiments/rev1/baselines_context.py [--train_every 3] [--train_stride 96]
Output: outputs/rev1/baselines_context_summary.csv, baselines_context_configs.csv,
        dump_ctxreg_S0windows.npz (forecasts of the selected configuration, aligned with dump_S0; read by
        scripts/experiments/rev1/context_regression_storms.py)
"""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..'))
import sys, os, argparse, warnings, time; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
ROOT = _ROOT; O = f'{ROOT}/outputs/rev1'; sys.path.insert(0, f'{ROOT}/src')
from data.dataset_v0 import load_station
Tctx, W, H = 208, 256, 48; IB = -0.9945; B = 4000; F0 = 23; LL = np.arange(1, H + 1)[None, :]
ap = argparse.ArgumentParser(); ap.add_argument('--train_every', type=int, default=3); ap.add_argument('--train_stride', type=int, default=96); ap.add_argument('--smoke', type=int, default=0, help='>0 = first N gauges of each fold (test of the code only)'); args = ap.parse_args()
sa = pd.read_csv(f'{ROOT}/catalog/static_attributes.csv').set_index('name'); sp = pd.read_csv(f'{ROOT}/catalog/exp_split_final.csv')
tr = [n for n in sp[sp.fold == 'train'].name if n in sa.index][::args.train_every]; va = [n for n in sp[sp.fold == 'val'].name if n in sa.index]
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
LAMS = [0, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10]; KS = [4, 9]; CFG = [(k, lam) for k in KS for lam in LAMS]; PRIOR = np.zeros(9); PRIOR[1] = IB
def feats(y, wu, wv, p, st):
    """water level (n,256) and the regression terms (n,256,9) of each window; nothing outside the window is used"""
    ix = st[:, None] + np.arange(W); Y = y[ix]; P = p[ix]; U = wu[ix]; V = wv[ix]; spd = np.hypot(U, V); TX = spd * U; TY = spd * V; j = np.arange(W)
    def tm(x, k): cs = np.concatenate([np.zeros((len(x), 1)), np.cumsum(x, 1)], 1); lo = np.maximum(j + 1 - k, 0); return (cs[:, j + 1] - cs[:, lo]) / (j + 1 - lo)
    pb = P[:, :Tctx].mean(1, keepdims=True); return Y, np.stack([np.ones_like(Y), P - pb, TX, TY, tm(TX, 12), tm(TY, 12), tm(TX, 24), tm(TY, 24), tm(P, 12) - pb], 2)
def fit_all(Y, X, only=None):
    """for every configuration: the regression over the 48 target hours, its residual at issue time, target minus regression, and phi"""
    Xc = X[:, F0:Tctx]; yc = Y[:, F0:Tctx]; n = Xc.shape[1]; out = {}
    for k in KS:
        if only is not None and not any(c[0] == k for c in only): continue
        A = np.einsum('nij,nik->njk', Xc[..., :k], Xc[..., :k]); b = np.einsum('nij,ni->nj', Xc[..., :k], yc); v = Xc[..., :k].var(1); v[:, 0] = 0.0; jit = 1e-9 * np.trace(A, axis1=1, axis2=2)[:, None, None] * np.eye(k)
        for lam in LAMS:
            if only is not None and (k, lam) not in only: continue
            Dg = lam * n * v; beta = np.linalg.solve(A + jit + Dg[:, :, None] * np.eye(k), (b + Dg * PRIOR[:k])[..., None])[..., 0]; S = np.einsum('nij,nj->ni', X[:, F0:, :k], beta)
            res = yc - S[:, :Tctx - F0]; r0 = res[:, -1]; St = S[:, Tctx - F0:]; phi = np.clip((res[:, 1:] * res[:, :-1]).sum(1) / ((res[:, :-1] ** 2).sum(1) + 1e-12), 0, 0.999); out[(k, lam)] = (St, r0, Y[:, Tctx:] - St, phi)
    return out
def gauge_pass(n, stride, only=None, keep=False, need=None):
    a, t = load_station(n, return_time=True)
    if a is None: return None
    st = wins(a, t, stride)
    if len(st) < 20: return None
    if need is not None: assert len(st) == need, f'{n}: {len(st)} windows here, {need} in the canonical evaluation'
    y = a[:, 0].astype('float64') * 100; wu, wv, p = a[:, 1].astype('float64'), a[:, 2].astype('float64'), a[:, 3].astype('float64'); cf = CFG if only is None else only
    acc = {c: dict(A=np.zeros(H), Bc=np.zeros(H), C=0.0, AR=np.zeros(H)) for c in cf}; fc = {c: [] for c in cf}
    for s0 in range(0, len(st), 3000):
        Y, X = feats(y, wu, wv, p, st[s0:s0 + 3000])
        for c, (St, r0, d, phi) in fit_all(Y, X, only).items():
            q = acc[c]; q['A'] += (d ** 2).sum(0); q['Bc'] += (d * r0[:, None]).sum(0); q['C'] += float((r0 ** 2).sum()); q['AR'] += ((d - (phi[:, None] ** LL) * r0[:, None]) ** 2).sum(0)
            if keep: fc[c].append((St, r0, phi))
    return dict(n=len(st), sd=float(y.std()) + 1e-6, acc=acc, st=st, t=t, y=y, fc={c: tuple(np.concatenate([x[i] for x in v]) for i in range(3)) for c, v in fc.items()} if keep else None)
t00 = time.time()
# ---- 1. damping curves learned on training gauges, one per configuration (gauges weighted equally in units of their s.d.)
NUM = {c: np.zeros(H) for c in CFG}; DEN = {c: 0.0 for c in CFG}; ntr = nwt = 0
for n in (tr[:args.smoke] if args.smoke else tr):
    r = gauge_pass(n, args.train_stride)
    if r is None: continue
    for c in CFG: NUM[c] += r['acc'][c]['Bc'] / r['sd'] ** 2; DEN[c] += r['acc'][c]['C'] / r['sd'] ** 2
    ntr += 1; nwt += r['n']
RHO = {c: NUM[c] / DEN[c] for c in CFG}; print(f'damping curves from {ntr} training gauges (every {args.train_every}rd), {nwt:,} windows (stride {args.train_stride} h), {time.time() - t00:.0f} s', flush=True)
for c in ((4, 0), (9, 0), (9, 0.1), (9, 1)): print(f'   terms {c[0]}, lam {c[1]}: rho at 1, 8, 24, 48 h = ' + ', '.join(f'{RHO[c][L - 1]:.3f}' for L in (1, 8, 24, 48)))
def rm(acc, n, c, damp):                                  # per-lead RMSE of one gauge for a configuration and a damping
    q = acc[c]; return np.sqrt(q['AR'] / n) if damp == 'context' else np.sqrt(np.maximum(q['A'] - 2 * RHO[c] * q['Bc'] + RHO[c] ** 2 * q['C'], 0) / n)
ALLC = [(k, lam, dmp) for (k, lam) in CFG for dmp in ('global', 'context')]
# ---- 2. validation gauges: choose the configuration
V = [r for r in (gauge_pass(n, 48) for n in (va[:args.smoke] if args.smoke else va)) if r is not None]
val = {c: float(np.mean([np.sqrt((rm(r['acc'], r['n'], c[:2], c[2]) ** 2).mean()) for r in V])) for c in ALLC}; SEL = min(val, key=val.get)
print(f'validation: {len(V)} gauges, {sum(r["n"] for r in V):,} windows; selected: {SEL[0]} terms, lam {SEL[1]}, {SEL[2]} damping (all-lead RMSE {val[SEL]:.3f} cm); {time.time() - t00:.0f} s', flush=True)
# ---- 3. test gauges on the canonical windows
D = dict(np.load(f'{O}/dump_S0.npz', allow_pickle=True)); stn = [str(s) for s in D['stn']]; off = np.r_[0, np.cumsum(D['n'])]; todo = stn[:args.smoke] if args.smoke else stn
T = {c: [] for c in ALLC}; PG = []; FSEL = []; ST = {k: [] for k in ('model', 'persistence', 'selected')}; PKS = {k: 0.0 for k in ('true', 'model', 'selected', 'persistence')}; RMG = {k: [] for k in ST}
for gi, n in enumerate(todo):
    sl = slice(off[gi], off[gi + 1]); r = gauge_pass(n, 48, need=int(D['n'][gi])); tru = D['tru'][sl].astype('float64'); i0 = r['st'] + Tctx - 1
    assert (r['t'][i0] == D['issue'][sl]).all() and np.abs(r['y'][r['st'][:, None] + Tctx + np.arange(H)] - tru).max() < 1e-3, f'{n}: windows differ from the canonical evaluation'
    for c in ALLC: T[c].append(rm(r['acc'], r['n'], c[:2], c[2]))
    k2 = gauge_pass(n, 48, only=[SEL[:2]], keep=True)['fc']; f = {}
    for nm, c in (('selected', SEL),):
        St, r0, phi = k2[c[:2]]; f[nm] = St + ((phi[:, None] ** LL) if c[2] == 'context' else RHO[c[:2]][None, :]) * r0[:, None]
    f['model'] = D['pred'][sl].astype('float64'); f['persistence'] = np.repeat(D['pers'][sl].astype('float64')[:, None], H, 1); FSEL.append(f['selected'].astype('float32'))
    assert np.abs(np.sqrt(((f['selected'] - tru) ** 2).mean(0)) - T[SEL][-1]).max() < 1e-6, f'{n}: stored forecasts disagree with the accumulated scores'
    storm = tru.max(1) >= float(D['thr999'][gi]); row = dict(stn=n, windows=len(tru), storm_windows=int(storm.sum()))
    for k, v in f.items():
        e = v - tru; RMG[k].append(np.r_[np.sqrt((e ** 2).mean(0)), np.sqrt((e ** 2).mean())]); ST[k].append(np.sqrt((e[storm] ** 2).mean(0)) if storm.any() else np.full(H, np.nan)); row[f'rmse_all_{k}'] = float(np.sqrt((e ** 2).mean()))
        if storm.any(): pk = tru[storm].argmax(1); PKS[k] += float(v[storm][np.arange(int(storm.sum())), pk].sum())
    if storm.any(): PKS['true'] += float(tru[storm].max(1).sum())
    PG.append(row)
    if (gi + 1) % 20 == 0: print(f'  ...{gi + 1}/{len(todo)} test gauges, {time.time() - t00:.0f} s', flush=True)
G = len(PG); RMG = {k: np.array(v) for k, v in RMG.items()}; ST = {k: np.array(v) for k, v in ST.items()}; T = {c: np.array(v) for c, v in T.items()}; PGd = pd.DataFrame(PG); PGd['region'] = [region(n) for n in PGd.stn]
np.savez_compressed(f'{O}/dump_ctxreg_S0windows.npz', stn=np.array(todo), n=D['n'][:G], issue=D['issue'][:off[G]], selected=np.concatenate(FSEL), selected_config=np.array([str(x) for x in SEL]))
reg = PGd.region.values; keys = sorted(set(reg)); blocks = [np.where(reg == k)[0] for k in keys]; rng = np.random.default_rng(0); PICK = [np.concatenate([blocks[j] for j in rng.choice(len(keys), len(keys), replace=True)]) for _ in range(B)]
def ci(a, b): v = [100 * (1 - np.nanmean(a[i]) / np.nanmean(b[i])) for i in PICK]; lo, hi = np.nanpercentile(v, [2.5, 97.5]); return round(100 * (1 - np.nanmean(a) / np.nanmean(b)), 2), round(lo, 2), round(hi, 2)
NAMES = {'persistence': 'persistence', 'selected': f'regression on the 208-h context, chosen on validation gauges ({SEL[0]} terms, lam {SEL[1]}, {SEL[2]} damping)'}
rows = []; COLS = [('4 h', 3), ('8 h', 7), ('12 h', 11), ('24 h', 23), ('48 h', 47), ('all leads', 48)]
for lab, j in COLS:
    for k, nm in NAMES.items():
        a_, b_ = RMG['model'][:, j], RMG[k][:, j]; s, lo, hi = ci(a_, b_); rows.append(dict(row=lab, reference=nm, key=k, rmse_reference_cm=round(float(b_.mean()), 3), rmse_model_cm=round(float(a_.mean()), 3), reference_skill_vs_persistence=round(100 * (1 - b_.mean() / RMG['persistence'][:, j].mean()), 2), model_skill_vs_reference=s, ci_lo=lo, ci_hi=hi, gauges_model_lower=int((a_ < b_).sum()), gauges=G))
for L in (8, 24):
    ok = np.isfinite(ST['model'][:, L - 1])
    for k, nm in NAMES.items():
        a_, b_ = ST['model'][:, L - 1], ST[k][:, L - 1]; s, lo, hi = ci(a_, b_); rows.append(dict(row=f'storm windows, {L} h', reference=nm, key=k, rmse_reference_cm=round(float(np.nanmean(b_)), 3), rmse_model_cm=round(float(np.nanmean(a_)), 3), reference_skill_vs_persistence=round(100 * (1 - np.nanmean(b_) / np.nanmean(ST['persistence'][:, L - 1])), 2), model_skill_vs_reference=s, ci_lo=lo, ci_hi=hi, gauges_model_lower=int((a_[ok] < b_[ok]).sum()), gauges=int(ok.sum())))
SM = pd.DataFrame(rows); SM.to_csv(f'{O}/baselines_context_summary.csv', index=False)
crow = []
for c in ALLC:
    t_ = T[c]; allr = np.sqrt((t_ ** 2).mean(1)); crow.append(dict(terms=c[0], lam=c[1], damping=c[2], validation_rmse_all_cm=round(val[c], 4), test_rmse_all_cm=round(float(allr.mean()), 4), **{f'test_rmse_{L}h_cm': round(float(t_[:, L - 1].mean()), 4) for L in (4, 8, 12, 24, 48)},
                                                               model_skill_vs_it_all=round(100 * (1 - RMG['model'][:, 48].mean() / allr.mean()), 2), **{f'model_skill_vs_it_{L}h': round(100 * (1 - RMG['model'][:, L - 1].mean() / t_[:, L - 1].mean()), 2) for L in (4, 8, 12, 24, 48)}, selected=(c == SEL)))
CF = pd.DataFrame(crow); CF.to_csv(f'{O}/baselines_context_configs.csv', index=False); best = CF.sort_values('test_rmse_all_cm').iloc[0]
pd.set_option('display.width', 300); pd.set_option('display.max_columns', 40); pd.set_option('display.max_colwidth', 110); pd.set_option('display.max_rows', 200)
print(f'\n{G} test gauges, {int(PGd.windows.sum()):,} windows, {int(PGd.storm_windows.sum())} storm windows; model = submitted\n'); print(SM.drop(columns='key').to_string(index=False))
print('\nevery configuration (RMSE in cm; model skill over it in %):'); print(CF.sort_values('test_rmse_all_cm').to_string(index=False))
print(f"\nbest configuration on the TEST gauges (shown as a bound, not used): {int(best.terms)} terms, lam {best.lam}, {best.damping} damping: all-lead RMSE {best.test_rmse_all_cm:.3f} cm, model skill over it {best.model_skill_vs_it_all:+.2f}%; selected on validation: {CF[CF.selected].test_rmse_all_cm.iloc[0]:.3f} cm")
print('peak capture in storm windows (forecast at the true peak hour / true peak): ' + ', '.join(f'{k} {PKS[k] / PKS["true"]:.2f}' for k in ('model', 'selected', 'persistence')))
print(f'\nwrote outputs/rev1/baselines_context_summary.csv, baselines_context_configs.csv, dump_ctxreg_S0windows.npz in {time.time() - t00:.0f} s')
