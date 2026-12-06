"""Real forecast forcing: what the forecast needs at issue time, and the five-member GEFS reforecast ensemble.

The manuscript's real-forecast experiment (scripts/experiments/eval_gefs_season.py) drives the model with the GEFSv12 reforecast
control member at 00 UTC of every day of 2012 and 2017, interpolated from 3-hourly to hourly and anchored on the
reanalysis value at issue time. This script asks whether that anchor is needed, and uses the full
ensemble as a representation of forcing uncertainty. The reforecast has five members a day (control c00, perturbed
p01-p04); the perturbed members were fetched for 2017 (scripts/experiments/rev1/dl_gefs_members.py).

Part 1, what the forecast needs at issue time (control member, 2012 + 2017; the model code path of baselines_gefs.py,
whose per-gauge numbers are reproduced here as a check):
  standard               reanalysis forcing up to and including the issue hour, GEFS after it (as in the manuscript)
  no anchor              the GEFS series is not tied to the reanalysis value at issue time: forecast hours 1-3 take the
                         3-h forecast value
  no recent reanalysis   no reanalysis in the last 120 h before issue time (the reanalysis is released about five days
                         late): those context hours are filled with the 3-24 h forecasts of the five previous 00 UTC
                         cycles, joined to the reanalysis value 120 h before issue time, and the forecast hours are
                         joined to the previous cycle's 24-h forecast. Scored on the cycles that have five previous
                         cycles (all but the first five days of each year), against the standard variant on the same
                         cycles. Water level observations are used up to issue time in every variant.
  each with the forcing as archived (gefs) and mapped onto the reanalysis by the per-gauge linear map (gcal: wind components
  and pressure, reanalysis regressed on the GEFS values of leads 3-24 h, coefficients of one year fitted on the other year).
Part 2, the five-member ensemble (2017): the model is run once per member, as archived and mapped (the map fitted on the
2012 control). Every window is written to outputs/rev1/gefs_ensemble_windows.npz for scripts/experiments/rev1/gefs_ensemble_stats.py.
Skill of A over B = 100 * (1 - mean gauge RMSE of A / mean gauge RMSE of B); region-block bootstrap intervals (11 ocean
regions, 4,000 redraws, seed 0).
Usage: python3 scripts/experiments/rev1/gefs_ensemble.py [--device mps]
Output: outputs/rev1/gefs_ops_checks.csv, gefs_ops_per_gauge.csv, gefs_ops_peaks.csv, gefs_ensemble_windows.npz
"""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..'))
import sys, os, glob, warnings, time; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, torch
sys.path.insert(0, f'{_ROOT}/src')
from models.baseline_lstm import GlobalLSTM
from data.dataset_v0 import load_station
ROOT = _ROOT; O = f'{ROOT}/outputs/rev1'; Tctx, H, W = 208, 48, 256; B = 4000; PCT = 99.9; LAG = 120; YEARS = [2012, 2017]; MEMB = ['c00', 'p01', 'p02', 'p03', 'p04']
DEV = sys.argv[sys.argv.index('--device') + 1] if '--device' in sys.argv else 'cpu'
sa = pd.read_csv(f'{ROOT}/catalog/static_attributes.csv').set_index('name'); sp = pd.read_csv(f'{ROOT}/catalog/exp_split_final.csv'); tr = [n for n in sp[sp.fold == 'train'].name if n in sa.index]
def sfeat(n):
    r = sa.loc[n]; la, lo = np.radians(float(r.lat)), np.radians(float(r.lon))
    return np.array([np.cos(la)*np.cos(lo), np.cos(la)*np.sin(lo), np.sin(la), float(r.tidal_range_m), float(r.form_factor)], dtype='float32')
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
arr = np.stack([sfeat(n) for n in tr]); smu = arr.mean(0); ssd = arr.std(0) + 1e-6
dev = torch.device(DEV if (DEV != 'mps' or torch.backends.mps.is_available()) else 'cpu')
m = GlobalLSTM(n_out=3); m.load_state_dict(torch.load(f'{ROOT}/models/deploy_760_best.pt', map_location='cpu')); m.eval().to(dev)
files = sorted(f for y in YEARS for f in glob.glob(f'{ROOT}/outputs/gefs_season/{y}*.npz')); assert files, 'no GEFS season files'
z0 = np.load(files[0], allow_pickle=True); gauges = list(z0['gauges']); hours = list(z0['hours'])
def load_set(fl):
    Gd = {k: np.stack([np.load(f)[k] for f in fl]) for k in ('u', 'v', 'msl', 'apcp')}; a3 = Gd['apcp'].copy()
    for k, h in enumerate(hours):
        if h % 6 == 0: a3[:, k] = Gd['apcp'][:, k] - Gd['apcp'][:, k - 1]
    Gd['ap3'] = np.clip(a3, 0, None); return Gd
def raw3(Gd, gi):                                         # (cycles, 16, 4), 3-hourly: wind components in the record's sign, pressure in hPa, rain per hour
    return np.stack([-Gd['u'][:, :, gi], -Gd['v'][:, :, gi], Gd['msl'][:, :, gi] / 100.0, Gd['ap3'][:, :, gi] / 3.0], 2).astype('float64')
GC = load_set(files); inits = pd.to_datetime([os.path.basename(f)[:10] for f in files], format='%Y%m%d%H', utc=True); init_h = np.asarray(inits.asi8) // 3_600_000_000_000
CYEAR = np.array([d.year for d in inits]); cidx = {int(h): i for i, h in enumerate(init_h)}; i17 = np.where(CYEAR == 2017)[0]; assert (np.diff(i17) == 1).all(); GM = {}
for mn in MEMB[1:]:
    fl = [f'{ROOT}/outputs/gefs_members/{mn}/{os.path.basename(files[i])}' for i in i17]; assert all(os.path.exists(f) for f in fl), f'{mn}: member files missing'; GM[mn] = load_set(fl)
print(f'{len(files)} control cycles ({inits[0].date()} .. {inits[-1].date()}), {len(i17)} cycles of 2017 with {len(MEMB)} members, {len(gauges)} gauges', flush=True)
KCAL = [k for k, h in enumerate(hours) if h <= 24]
def lin_w(nq, step=3):                                    # linear interpolation from nodes at 0, 3, 6, ... h to the hours 1..nq
    nn = nq // step + 1; Wm = np.zeros((nq, nn))
    for q in range(1, nq + 1):
        j = min(q // step, nn - 2); f = (q - step * j) / step; Wm[q - 1, j] = 1 - f; Wm[q - 1, j + 1] = f
    return Wm
WF = lin_w(H); WC = lin_w(LAG)
def fut_from(X, anc): return np.einsum('qk,nkc->nqc', WF, np.concatenate([anc[:, None, :], X], 1))      # X (n,16,4) 3-hourly, anc (n,4) the value at issue time -> (n,48,4) hourly
REF = pd.read_csv(f'{O}/baselines_gefs_per_gauge.csv').set_index('stn'); KEYS = [(4, '4 h'), (8, '8 h'), (12, '12 h'), (24, '24 h'), (48, '48 h')]
V1 = ['pers', 'era5', 'std_gefs', 'std_gcal', 'noanc_gefs', 'noanc_gcal']; V2 = ['pers [s]', 'era5 [s]', 'std_gefs [s]', 'std_gcal [s]', 'ops_gefs', 'ops_gcal']
rows = []; PEAK = {k: [] for k in V1 + V2 + ['true', 'true [s]', 'q99 std_gefs', 'q99 std_gcal', 'q99 era5', 'q99 std_gefs [s]', 'q99 std_gcal [s]', 'q99 ops_gefs', 'q99 ops_gcal', 'stn', 'stn [s]']}
EN = {k: [] for k in ('n', 'issue', 'tru', 'pers', 'era5', 'gefs', 'gcal', 'thr999', 'thr99', 'stn')}; t00 = time.time(); Nw = Ns = 0
for gi, name in enumerate(gauges):
    if name not in REF.index: continue
    a, t = load_station(name, return_time=True)
    if a is None: continue
    tstd = float(a[:, 0].std()) + 1e-6; fmu = a[:, 1:].mean(0); fsd = a[:, 1:].std(0) + 1e-6; thr = float(np.percentile(a[:, 0], PCT)) * 100; thr99 = float(np.percentile(a[:, 0], 99)) * 100; pos = {int(h): i for i, h in enumerate(t)}; i0s, cyc = [], []
    for c, h0 in enumerate(init_h):
        i0 = pos.get(int(h0))
        if i0 is None or i0 < Tctx - 1 or i0 + H >= len(a): continue
        if t[i0 + H] - t[i0 - Tctx + 1] != W - 1: continue
        i0s.append(i0); cyc.append(c)
    i0s = np.array(i0s); cyc = np.array(cyc); ctx_raw = np.stack([a[i - Tctx + 1:i + 1] for i in i0s]); fut_raw = np.stack([a[i + 1:i + 1 + H] for i in i0s]); X = raw3(GC, gi)
    Rv = np.full((len(init_h), len(hours), 3), np.nan)                         # reanalysis at the valid hours of every control cycle
    for c, h0 in enumerate(init_h):
        for k, hh in enumerate(hours):
            ir = pos.get(int(h0) + int(hh))
            if ir is not None: Rv[c, k] = a[ir, 1:4]
    COEF = {}
    for yv in YEARS:                                                           # map of one year fitted on the other year (identical to baselines_gefs.py)
        fit = CYEAR != yv; Xf = X[fit][:, KCAL, :3].reshape(-1, 3); Yf = Rv[fit][:, KCAL].reshape(-1, 3); okc = np.isfinite(Xf).all(1) & np.isfinite(Yf).all(1)
        COEF[yv] = None if okc.sum() < 200 else (np.linalg.lstsq(np.c_[np.ones(okc.sum()), Xf[okc, :2]], Yf[okc, :2], rcond=None)[0], np.linalg.lstsq(np.c_[np.ones(okc.sum()), Xf[okc, 2]], Yf[okc, 2], rcond=None)[0])
    def mapped(Xm, yv):
        if COEF[yv] is None: return Xm.copy()
        Aw, Ap = COEF[yv]; out = Xm.copy(); out[..., :2] = Aw[0] + Xm[..., :2] @ Aw[1:]; out[..., 2] = Ap[0] + Ap[1] * Xm[..., 2]; return out
    Xc = X.copy()
    for yv in YEARS: Xc[CYEAR == yv] = mapped(X[CYEAR == yv], yv)
    A4 = ctx_raw[:, -1, 1:5].astype('float64'); Fg = fut_from(X[cyc], A4); Fc = fut_from(Xc[cyc], A4); ok = np.isfinite(((Fg - fmu) / fsd).astype('float32')).all((1, 2)) & np.isfinite(((Fc - fmu) / fsd).astype('float32')).all((1, 2))
    if ok.sum() < 5: continue
    ctx_raw, fut_raw, i0s, cyc, A4, Fg, Fc = ctx_raw[ok], fut_raw[ok], i0s[ok], cyc[ok], A4[ok], Fg[ok], Fc[ok]
    sfv1 = torch.tensor((sfeat(name) - smu) / ssd)[None].float().to(dev)
    def run(ctxr, F):                                                          # ctxr (n,208,5) in record units, F (n,48,4) forcing of the forecast hours -> (n,48,3) point, q90, q99 in cm
        ctx = np.array(ctxr, dtype='float32'); ctx[:, :, 1:] = (ctx[:, :, 1:] - fmu) / fsd; mu = ctx[:, :, 0].mean(1, keepdims=True); sd = ctx[:, :, 0].std(1, keepdims=True) + 1e-6; ctx[:, :, 0] = (ctx[:, :, 0] - mu) / sd
        ff = ((F - fmu) / fsd).astype('float32'); anc = (np.asarray(ctxr)[:, -1, 0] / tstd).astype('float32'); o = []
        with torch.no_grad():
            for j in range(0, len(ctx), 512):
                _, q = m.predict_window(torch.tensor(ctx[j:j+512]).float().transpose(1, 2).to(dev), torch.tensor(ff[j:j+512]).float().transpose(1, 2).to(dev), H, sfv1.expand(len(ctx[j:j+512]), -1), torch.tensor(anc[j:j+512]).float().to(dev))
                o.append(q.cpu().numpy())
        return np.concatenate(o).astype('float64') * tstd * 100
    out = {'era5': run(ctx_raw, fut_raw[:, :, 1:5].astype('float64')), 'std_gefs': run(ctx_raw, Fg), 'std_gcal': run(ctx_raw, Fc), 'noanc_gefs': run(ctx_raw, fut_from(X[cyc], X[cyc][:, 0, :])), 'noanc_gcal': run(ctx_raw, fut_from(Xc[cyc], Xc[cyc][:, 0, :]))}
    # no reanalysis in the last LAG hours: context forcing from the 3-24 h forecasts of the five previous cycles
    pc = np.array([[cidx.get(int(init_h[c]) - 24 * k, -1) for k in (5, 4, 3, 2, 1)] for c in cyc]); sel = (pc >= 0).all(1)
    def ops(Xa):
        prev = np.concatenate([Xa[pc[sel][:, k]][:, :8, :] for k in range(5)], 1)                        # (n,40,4): 3-hourly from 117 h before issue time to issue time
        y = np.concatenate([ctx_raw[sel][:, -LAG - 1, 1:5].astype('float64')[:, None, :], prev], 1); hist = np.einsum('qk,nkc->nqc', WC, y)
        cx = ctx_raw[sel].astype('float64').copy(); cx[:, -LAG:, 1:5] = hist; fo = fut_from(Xa[cyc[sel]], hist[:, -1, :]); assert np.isfinite(cx).all() and np.isfinite(fo).all(); return cx, fo
    out['ops_gefs'] = run(*ops(X)); out['ops_gcal'] = run(*ops(Xc))
    tru = fut_raw[:, :, 0].astype('float64') * 100; y0 = ctx_raw[:, -1, 0].astype('float64') * 100; pers = np.repeat(y0[:, None], H, 1); storm = (tru >= thr).any(1)
    F = {'pers': pers, **{k: out[k][:, :, 0] for k in V1[1:]}}; F2 = {'pers [s]': pers[sel], 'era5 [s]': out['era5'][sel][:, :, 0], 'std_gefs [s]': out['std_gefs'][sel][:, :, 0], 'std_gcal [s]': out['std_gcal'][sel][:, :, 0], 'ops_gefs': out['ops_gefs'][:, :, 0], 'ops_gcal': out['ops_gcal'][:, :, 0]}
    r = dict(stn=name, n_win=len(tru), n_storm=int(storm.sum()), n_win_s=int(sel.sum()), n_storm_s=int((storm & sel).sum()))
    for FF, tt, ss in ((F, tru, storm), (F2, tru[sel], storm[sel])):
        for k, f in FF.items():
            e = f - tt; r[f'{k}|all leads'] = float(np.sqrt((e ** 2).mean())); r.update({f'{k}|{lab}': float(np.sqrt((e[:, L - 1] ** 2).mean())) for L, lab in KEYS}); r[f'{k}|storm'] = float(np.sqrt((e[ss] ** 2).mean())) if ss.any() else np.nan
    if storm.any():
        ipk = tru[storm].argmax(1); rp = np.arange(int(storm.sum())); PEAK['true'] += list(tru[storm][rp, ipk]); PEAK['stn'] += [name] * len(rp)
        for k in V1: PEAK[k] += list(F[k][storm][rp, ipk])
        for k in ('std_gefs', 'std_gcal', 'era5'): PEAK[f'q99 {k}'] += list(out[k][storm][rp, ipk, 2])
    s2 = storm[sel]
    if s2.any():
        ipk = tru[sel][s2].argmax(1); rp = np.arange(int(s2.sum())); PEAK['true [s]'] += list(tru[sel][s2][rp, ipk]); PEAK['stn [s]'] += [name] * len(rp)
        for k in V2: PEAK[k] += list(F2[k][s2][rp, ipk])
        PEAK['q99 std_gefs [s]'] += list(out['std_gefs'][sel][s2][rp, ipk, 2]); PEAK['q99 std_gcal [s]'] += list(out['std_gcal'][sel][s2][rp, ipk, 2]); PEAK['q99 ops_gefs'] += list(out['ops_gefs'][s2][rp, ipk, 2]); PEAK['q99 ops_gcal'] += list(out['ops_gcal'][s2][rp, ipk, 2])
    rows.append(r); Nw += len(tru); Ns += int(storm.sum())
    # the five members, 2017
    s17 = CYEAR[cyc] == 2017
    if s17.sum() >= 5:
        c17 = cyc[s17] - i17[0]; eg, ec = [], []
        for mn in MEMB:
            Xm = X[i17] if mn == 'c00' else raw3(GM[mn], gi); Xmc = mapped(Xm, 2017); fg = fut_from(Xm[c17], A4[s17]); fc = fut_from(Xmc[c17], A4[s17]); assert np.isfinite(fg).all() and np.isfinite(fc).all(), f'{name} {mn}: non-finite member forcing'
            eg.append(run(ctx_raw[s17], fg)); ec.append(run(ctx_raw[s17], fc))
        assert np.abs(eg[0] - out['std_gefs'][s17]).max() < 1e-3 and np.abs(ec[0] - out['std_gcal'][s17]).max() < 1e-3, f'{name}: control member differs from the standard run'
        EN['n'].append(int(s17.sum())); EN['stn'].append(name); EN['thr999'].append(thr); EN['thr99'].append(thr99); EN['issue'].append(t[i0s[s17]].astype('int64')); EN['tru'].append(tru[s17].astype('float32')); EN['pers'].append(y0[s17].astype('float32'))
        EN['era5'].append(out['era5'][s17].astype('float32')); EN['gefs'].append(np.stack(eg).astype('float32')); EN['gcal'].append(np.stack(ec).astype('float32'))
    if (len(rows)) % 20 == 0: print(f'  ...{len(rows)} gauges done, {time.time() - t00:.0f} s', flush=True)
P = pd.DataFrame(rows).set_index('stn'); P.to_csv(f'{O}/gefs_ops_per_gauge.csv')
# the standard variants must reproduce scripts/experiments/rev1/baselines_gefs.py gauge by gauge
chk = P.join(REF[['n_win', 'model_gefs|all leads', 'model_gcal|all leads', 'model_era5|all leads']], rsuffix='_ref'); assert len(P) == len(REF) and (chk.n_win == chk.n_win_ref).all(), 'gauge set or window counts differ from baselines_gefs.py'
dmax = max(np.abs(chk['std_gefs|all leads'] - chk['model_gefs|all leads']).max(), np.abs(chk['std_gcal|all leads'] - chk['model_gcal|all leads']).max(), np.abs(chk['era5|all leads'] - chk['model_era5|all leads']).max()); assert dmax < 2e-3, f'standard variants differ from baselines_gefs.py by up to {dmax} cm'
print(f'check: standard variants equal scripts/experiments/rev1/baselines_gefs.py at all {len(P)} gauges (largest difference in all-lead RMSE {dmax:.1e} cm)', flush=True)
reg = np.array([region(n) for n in P.index]); keys = sorted(set(reg)); blocks = [np.where(reg == k)[0] for k in keys]; rng = np.random.default_rng(0); PICK = [np.concatenate([blocks[j] for j in rng.choice(len(keys), len(keys), replace=True)]) for _ in range(B)]
def sk(a_, b_):
    a_, b_ = P[a_].values, P[b_].values; v = [100 * (1 - np.nanmean(a_[i]) / np.nanmean(b_[i])) for i in PICK]; lo, hi = np.nanpercentile(v, [2.5, 97.5]); ok_ = np.isfinite(a_) & np.isfinite(b_)
    return round(100 * (1 - np.nanmean(a_) / np.nanmean(b_)), 2), round(lo, 2), round(hi, 2), int((a_[ok_] < b_[ok_]).sum()), int(ok_.sum())
out_rows = []
for lab in [k[1] for k in KEYS] + ['all leads', 'storm']:
    r = dict(row=lab)
    for k in V1[1:]: r[f'skill_vs_persistence_{k}'] = sk(f'{k}|{lab}', f'pers|{lab}')[0]
    for k in V2[1:]: r[f'skill_vs_persistence_{k}'] = sk(f'{k}|{lab}', f'pers [s]|{lab}')[0]
    for nm, a_, b_ in (('noanc_vs_std_gefs', 'noanc_gefs', 'std_gefs'), ('noanc_vs_std_gcal', 'noanc_gcal', 'std_gcal'), ('ops_vs_std_gefs', 'ops_gefs', 'std_gefs [s]'), ('ops_vs_std_gcal', 'ops_gcal', 'std_gcal [s]'), ('opscal_vs_ops', 'ops_gcal', 'ops_gefs'), ('era5_vs_opscal', 'era5 [s]', 'ops_gcal')):
        s, lo, hi, nlow, n = sk(f'{a_}|{lab}', f'{b_}|{lab}'); r.update({nm: s, f'{nm}_lo': lo, f'{nm}_hi': hi, f'{nm}_gauges': f'{nlow}/{n}'})
    out_rows.append(r)
S = pd.DataFrame(out_rows); S.to_csv(f'{O}/gefs_ops_checks.csv', index=False); pd.set_option('display.width', 300); pd.set_option('display.max_columns', 60)
print(f'\n{len(P)} gauges, {Nw:,} windows at 00 UTC cycles of {YEARS}, {Ns} storm windows; cycles with five previous cycles: {int(P.n_win_s.sum()):,} windows, {int(P.n_storm_s.sum())} storm windows\n'); print(S.T.to_string(header=False))
tp_ = np.array(PEAK['true']); tps = np.array(PEAK['true [s]']); pk = dict(storm_windows=len(tp_), storm_windows_s=len(tps))
for k in V1: pk[f'peak capture {k}'] = round(float(np.sum(PEAK[k]) / tp_.sum()), 3)
for k in V2: pk[f'peak capture {k}'] = round(float(np.sum(PEAK[k]) / tps.sum()), 3)
for k in ('std_gefs', 'std_gcal', 'era5'): pk[f'q99 covers the peak, % {k}'] = round(100 * float((np.array(PEAK[f"q99 {k}"]) >= tp_).mean()), 1)
for k in ('std_gefs [s]', 'std_gcal [s]', 'ops_gefs', 'ops_gcal'): pk[f'q99 covers the peak, % {k}'] = round(100 * float((np.array(PEAK[f"q99 {k}"]) >= tps).mean()), 1)
pd.DataFrame([pk]).to_csv(f'{O}/gefs_ops_peaks.csv', index=False); print('\nstorm windows, forecast at the true peak hour:'); print(pd.Series(pk).to_string())
np.savez_compressed(f'{O}/gefs_ensemble_windows.npz', stn=np.array(EN['stn']), n=np.array(EN['n']), thr999=np.array(EN['thr999']), thr99=np.array(EN['thr99']), issue=np.concatenate(EN['issue']), tru=np.concatenate(EN['tru']), pers=np.concatenate(EN['pers']),
                    era5=np.concatenate(EN['era5']), gefs=np.concatenate(EN['gefs'], 1), gcal=np.concatenate(EN['gcal'], 1), members=np.array(MEMB))
print(f"\nwrote outputs/rev1/gefs_ops_checks.csv, gefs_ops_per_gauge.csv, gefs_ops_peaks.csv and gefs_ensemble_windows.npz ({len(EN['stn'])} gauges, {int(np.sum(EN['n'])):,} windows of 2017, {len(MEMB)} members; cm) in {time.time() - t00:.0f} s")
