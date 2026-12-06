"""The model under real forecast forcing, as archived and rescaled to the reanalysis, against reanalysis forcing and persistence.

Windows of the real-forecast experiment (scripts/experiments/eval_gefs_season.py): every 00 UTC cycle of 2012 and 2017, GEFSv12
reforecast control, 3-hourly values interpolated to hourly and anchored on the reanalysis value at issue time; continuous
256-h records only. The model part is that script's code path, so its numbers are reproduced here as a check.
  forcing as archived  (suffix gefs) the GEFS forecast forcing as sampled at the gauge.
  rescaled forcing     (suffix gcal) the GEFS wind components and pressure are first mapped onto the reanalysis by a per-gauge
                       linear map: reanalysis regressed on the GEFS values of leads 3-24 h at the same valid hour, each year
                       mapped with coefficients fitted on the other year (no surge data involved). The GEFS grid point and
                       the reanalysis cell can differ (sea point against land cell), and the model reads forcing in units
                       of the reanalysis.
  reanalysis forcing   (suffix era5) the reanalysis over the forecast window.
Storm windows: windows whose observed maximum reaches the gauge's 99.9th percentile. Peak capture: sum over storm windows of
the forecast at the true peak hour divided by the sum of the true peaks.
Skill of A over B = 100 * (1 - mean gauge RMSE of A / mean gauge RMSE of B); region-block bootstrap intervals (11 ocean
regions, 4,000 redraws, seed 0).
Usage: python3 scripts/experiments/rev1/baselines_gefs.py 2017 2012 [--device cpu]
Output: outputs/rev1/baselines_gefs.csv (summary), baselines_gefs_per_gauge.csv, baselines_gefs_by_lead.csv,
        baselines_gefs_peak_capture.csv, baselines_gefs_forcing_map.csv (GEFS wind speed over reanalysis wind speed and the
        fitted map at each gauge)
"""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..'))
import sys, os, glob, warnings, time; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, torch
sys.path.insert(0, f'{_ROOT}/src')
from models.baseline_lstm import GlobalLSTM
from data.dataset_v0 import load_station
ROOT = _ROOT; OUT = f'{ROOT}/outputs/rev1/baselines_gefs'; Tctx, H, W = 208, 48, 256; B = 4000; PCT = 99.9
YEARS = [int(a) for a in sys.argv[1:] if a.isdigit() and len(a) == 4] or [2017, 2012]; DEV = sys.argv[sys.argv.index('--device') + 1] if '--device' in sys.argv else 'cpu'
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
G = {k: np.stack([np.load(f)[k] for f in files]) for k in ('u', 'v', 'msl', 'apcp')}
inits = pd.to_datetime([os.path.basename(f)[:10] for f in files], format='%Y%m%d%H', utc=True); init_h = np.asarray(inits.asi8) // 3_600_000_000_000
apcp3 = G['apcp'].copy()
for k, h in enumerate(hours):
    if h % 6 == 0: apcp3[:, k] = G['apcp'][:, k] - G['apcp'][:, k-1]
apcp3 = np.clip(apcp3, 0, None); print(f'{len(files)} GEFS cycles ({inits[0].date()} .. {inits[-1].date()}), {len(gauges)} gauges', flush=True)
def hourly_from_3h(anchor, vals3):
    x = np.concatenate([[0], hours]).astype(float); y = np.concatenate([anchor[:, None], vals3], 1); xq = np.arange(1, H + 1, dtype=float); out = np.empty((len(anchor), H), 'float32')
    for i in range(len(anchor)): out[i] = np.interp(xq, x, y[i])
    return out
KEYS = [(4, '4 h'), (8, '8 h'), (12, '12 h'), (24, '24 h'), (48, '48 h')]; METH = ['pers', 'model_era5', 'model_gefs', 'model_gcal']
CYEAR = np.array([d.year for d in inits]); KCAL = [k for k, h in enumerate(hours) if h <= 24]; CALROWS = []
rows = []; SE = {k: np.zeros(H) for k in METH}; SEs = {k: np.zeros(H) for k in METH}; Nw = 0; Ns = 0; t00 = time.time()
PEAK = {k: [] for k in METH + ['true']}
for gi, name in enumerate(gauges):
    a, t = load_station(name, return_time=True)
    if a is None: continue
    tstd = float(a[:, 0].std()) + 1e-6; fmu = a[:, 1:].mean(0); fsd = a[:, 1:].std(0) + 1e-6; thr = float(np.percentile(a[:, 0], PCT)); pos = {int(h): i for i, h in enumerate(t)}; i0s, cyc = [], []
    for c, h0 in enumerate(init_h):
        i0 = pos.get(int(h0))
        if i0 is None or i0 < Tctx - 1 or i0 + H >= len(a): continue
        if t[i0 + H] - t[i0 - Tctx + 1] != W - 1: continue
        i0s.append(i0); cyc.append(c)
    if len(i0s) < 5: continue
    i0s = np.array(i0s); cyc = np.array(cyc); ctx_raw = np.stack([a[i - Tctx + 1:i + 1] for i in i0s]); fut_raw = np.stack([a[i + 1:i + 1 + H] for i in i0s])
    ctx = ctx_raw.copy(); ctx[:, :, 1:] = (ctx[:, :, 1:] - fmu) / fsd; mu = ctx[:, :, 0].mean(1, keepdims=True); sd = ctx[:, :, 0].std(1, keepdims=True) + 1e-6; ctx[:, :, 0] = (ctx[:, :, 0] - mu) / sd
    ffe = ((fut_raw[:, :, 1:] - fmu) / fsd).astype('float32'); anc_raw = ctx_raw[:, -1, :]
    wu = hourly_from_3h(anc_raw[:, 1], -G['u'][cyc, :, gi]); wv = hourly_from_3h(anc_raw[:, 2], -G['v'][cyc, :, gi]); ms = hourly_from_3h(anc_raw[:, 3], G['msl'][cyc, :, gi] / 100.0); tp = hourly_from_3h(anc_raw[:, 4], apcp3[cyc, :, gi] / 3.0)
    Fg = np.stack([wu, wv, ms, tp], 2); ffg = ((Fg - fmu) / fsd).astype('float32'); ok = np.isfinite(ffg).all((1, 2))
    if ok.sum() < 5: continue
    # forecast forcing mapped onto the reanalysis: reanalysis wind components and pressure regressed on the GEFS values of leads 3-24 h at the same valid hour;
    # the cycles of one year are mapped with coefficients fitted on the other evaluated year(s) (no surge data involved)
    Gw = np.stack([-G['u'][:, :, gi], -G['v'][:, :, gi], G['msl'][:, :, gi] / 100.0], 2).astype('float64'); Rv = np.full(Gw.shape, np.nan)
    for c, h0 in enumerate(init_h):
        for k, hh in enumerate(hours):
            ir = pos.get(int(h0) + int(hh))
            if ir is not None: Rv[c, k] = a[ir, 1:4]
    Gc = np.full(Gw.shape, np.nan); slopes = []
    for yv in sorted(set(CYEAR)):
        fit = CYEAR != yv; Xc = Gw[fit][:, KCAL].reshape(-1, 3); Yc = Rv[fit][:, KCAL].reshape(-1, 3); okc = np.isfinite(Xc).all(1) & np.isfinite(Yc).all(1)
        if okc.sum() < 200: Gc[CYEAR == yv] = Gw[CYEAR == yv]; continue
        Aw = np.linalg.lstsq(np.c_[np.ones(okc.sum()), Xc[okc, :2]], Yc[okc, :2], rcond=None)[0]; Ap = np.linalg.lstsq(np.c_[np.ones(okc.sum()), Xc[okc, 2]], Yc[okc, 2], rcond=None)[0]
        sel = CYEAR == yv; Gc[sel, :, :2] = Aw[0] + Gw[sel][..., :2] @ Aw[1:]; Gc[sel, :, 2] = Ap[0] + Ap[1] * Gw[sel][..., 2]; slopes.append((Aw[1, 0], Aw[2, 1]))
    CALROWS.append(dict(stn=name, speed_ratio_gefs_over_reanalysis=round(float(np.nanmean(np.where(np.isfinite(Rv[:, KCAL, 0]), np.hypot(Gw[:, KCAL, 0], Gw[:, KCAL, 1]), np.nan)) / np.nanmean(np.hypot(Rv[:, KCAL, 0], Rv[:, KCAL, 1]))), 3), u_on_u=round(float(np.mean([x[0] for x in slopes])), 3) if slopes else np.nan, v_on_v=round(float(np.mean([x[1] for x in slopes])), 3) if slopes else np.nan))
    Fc = np.stack([hourly_from_3h(anc_raw[:, 1], Gc[cyc, :, 0]), hourly_from_3h(anc_raw[:, 2], Gc[cyc, :, 1]), hourly_from_3h(anc_raw[:, 3], Gc[cyc, :, 2]), tp], 2); ffc = ((Fc - fmu) / fsd).astype('float32'); ok &= np.isfinite(ffc).all((1, 2))
    ctx, ffe, ffg, ffc, fut_raw, anc_raw, Fg, Fc, i0s, ctx_raw = ctx[ok], ffe[ok], ffg[ok], ffc[ok], fut_raw[ok], anc_raw[ok], Fg[ok], Fc[ok], i0s[ok], ctx_raw[ok]
    sfv = torch.tensor((sfeat(name) - smu) / ssd)[None].expand(len(ctx), -1).float().to(dev); outs = {}
    with torch.no_grad():
        for key, ff in (('era5', ffe), ('gefs', ffg), ('gcal', ffc)):
            o = []
            for j in range(0, len(ctx), 512):
                _, q = m.predict_window(torch.tensor(ctx[j:j+512]).float().transpose(1, 2).to(dev), torch.tensor(ff[j:j+512]).float().transpose(1, 2).to(dev), H, sfv[j:j+512], torch.tensor(anc_raw[j:j+512, 0] / tstd).float().to(dev))
                o.append(q.cpu().numpy())
            outs[key] = np.concatenate(o) * tstd * 100
    tru = fut_raw[:, :, 0].astype('float64') * 100; y0 = anc_raw[:, 0].astype('float64') * 100; F = {'pers': np.repeat(y0[:, None], H, 1), 'model_era5': outs['era5'][:, :, 0].astype('float64'), 'model_gefs': outs['gefs'][:, :, 0].astype('float64'), 'model_gcal': outs['gcal'][:, :, 0].astype('float64')}
    storm = (tru >= thr * 100).any(1); r = dict(stn=name, n_win=len(tru), n_storm=int(storm.sum()))
    if storm.any():                                        # forecast height at the true peak hour of the storm windows (the manuscript's peak capture)
        ipk = tru[storm].argmax(1); rpk = np.arange(int(storm.sum())); PEAK['true'] += list(tru[storm][rpk, ipk])
        for k in METH: PEAK[k] += list(F[k][storm][rpk, ipk])
    for k in METH:
        e = F[k] - tru; SE[k] += (e ** 2).sum(0); SEs[k] += (e[storm] ** 2).sum(0); r[f'{k}|all leads'] = float(np.sqrt((e ** 2).mean())); r.update({f'{k}|{lab}': float(np.sqrt((e[:, L - 1] ** 2).mean())) for L, lab in KEYS})
        r[f'{k}|storm'] = float(np.sqrt((e[storm] ** 2).mean())) if storm.any() else np.nan
    Nw += len(tru); Ns += int(storm.sum()); rows.append(r)
    if (gi + 1) % 20 == 0: print(f'  ...{gi + 1}/{len(gauges)} gauges, {time.time() - t00:.0f} s', flush=True)
P = pd.DataFrame(rows).set_index('stn'); os.makedirs(os.path.dirname(OUT), exist_ok=True); P.to_csv(f'{OUT}_per_gauge.csv')
pd.DataFrame({'lead_h': np.arange(1, H + 1), **{f'rmse_{k}': np.sqrt(SE[k] / Nw) for k in METH}, **{f'storm_rmse_{k}': np.sqrt(SEs[k] / max(Ns, 1)) for k in METH}}).round(4).to_csv(f'{OUT}_by_lead.csv', index=False)
reg = np.array([region(n) for n in P.index]); keys = sorted(set(reg)); blocks = [np.where(reg == k)[0] for k in keys]; rng = np.random.default_rng(0); PICK = [np.concatenate([blocks[j] for j in rng.choice(len(keys), len(keys), replace=True)]) for _ in range(B)]
def sk(a_, b_):
    a_, b_ = P[a_].values, P[b_].values; v = [100 * (1 - np.nanmean(a_[i]) / np.nanmean(b_[i])) for i in PICK]; lo, hi = np.nanpercentile(v, [2.5, 97.5]); ok = np.isfinite(a_) & np.isfinite(b_)
    return round(100 * (1 - np.nanmean(a_) / np.nanmean(b_)), 2), round(lo, 2), round(hi, 2), int((a_[ok] < b_[ok]).sum()), int(ok.sum())
out = []
for lab in [k[1] for k in KEYS] + ['all leads', 'storm']:
    r = dict(row=lab)
    for k in METH[1:]: r[f'skill_vs_persistence_{k}'] = sk(f'{k}|{lab}', f'pers|{lab}')[0]
    for nm, a_, b_ in (('modelcal_vs_model_gefs', 'model_gcal', 'model_gefs'), ('era5_vs_modelcal', 'model_era5', 'model_gcal')):
        s, lo, hi, nlow, n = sk(f'{a_}|{lab}', f'{b_}|{lab}'); r.update({nm: s, f'{nm}_lo': lo, f'{nm}_hi': hi, f'{nm}_gauges': f'{nlow}/{n}'})
    out.append(r)
O = pd.DataFrame(out); O.to_csv(f'{OUT}.csv', index=False); CR = pd.DataFrame(CALROWS); CR.to_csv(f'{OUT}_forcing_map.csv', index=False); pd.set_option('display.width', 300); pd.set_option('display.max_columns', 40)
print(f'\n{len(P)} gauges, {Nw:,} windows at 00 UTC cycles of {sorted(YEARS)}, {Ns} storm windows; gauge-mean skill over persistence, all leads: model reanalysis {sk("model_era5|all leads", "pers|all leads")[0]:+.1f}% | model GEFS {sk("model_gefs|all leads", "pers|all leads")[0]:+.1f}% (scripts/experiments/eval_gefs_season.py reported +37.3% and +30.1%)')
print(O.T.to_string(header=False))
tp_ = np.sum(PEAK['true']); pc = {k: round(float(np.sum(PEAK[k]) / tp_), 3) for k in METH}; pd.DataFrame([pc]).to_csv(f'{OUT}_peak_capture.csv', index=False); print(f"\npeak capture at the true peak hour of {len(PEAK['true'])} storm windows: " + ', '.join(f'{k} {v:.2f}' for k, v in pc.items()))
q = CR.speed_ratio_gefs_over_reanalysis; print(f'\nGEFS wind speed over reanalysis wind speed at the gauges (leads 3-24 h): median {q.median():.2f}, 5th to 95th percentile {q.quantile(0.05):.2f} to {q.quantile(0.95):.2f}; below 0.8 at {int((q < 0.8).sum())} gauges, above 1.25 at {int((q > 1.25).sum())} of {len(q)}')
PG_ = P.copy(); PG_['gain'] = 100 * (1 - PG_['model_gcal|all leads'] / PG_['model_gefs|all leads']); PG_ = PG_.join(CR.set_index('stn')); print('gauges with the largest change from mapping (all leads, % lower RMSE):'); print(PG_.sort_values('gain')[['gain', 'speed_ratio_gefs_over_reanalysis', 'model_gefs|all leads', 'model_gcal|all leads', 'model_era5|all leads']].round(2).iloc[np.r_[0:5, -8:0]].to_string())
print(f"mapping lowers the RMSE at {int((PG_.gain > 0).sum())} of {len(PG_)} gauges; correlation of the gain with |log speed ratio|: {np.corrcoef(PG_.gain, np.abs(np.log(PG_.speed_ratio_gefs_over_reanalysis)))[0, 1]:.2f}")
print(f'\nwrote {OUT}.csv, _per_gauge.csv, _by_lead.csv, _peak_capture.csv, _forcing_map.csv')
