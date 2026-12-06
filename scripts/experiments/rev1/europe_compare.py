"""Forecast against forecast in Europe: the model with operational forecast forcing against the UK Met Office operational
surge model archived in NOOS MATROOS, at the four European test gauges that have it. The method follows
scripts/experiments/rev1/estofs_compare.py (the US comparison with ESTOFS).

Cycles     every 00 UTC cycle of 2022 for which the operational GEFS file, the gauge's observed surge and the 00 UTC run of
           the UK Met Office model exist.
Truth      surge derived from observed water levels with the manuscript's own pipeline (src/data/clean_surge.py), so the
           target is the quantity the model was trained on. Observations: MATROOS (Esbjerg 10-min, Viken hourly, from late
           2021) and the IOC facility (Holyhead, Weymouth, 15-min, 2019-2022); neither is quality controlled.
           Reduction to the hour: samples more than 0.5 m from the centred running median of five samples removed; hourly
           mean of the samples within +-30 min, kept when at least a third of the expected samples are present. Sensor
           faults in 2022: a day with a sample more than 1 m outside the range of all other years of the record (their
           0.01th and 99.99th percentiles) is removed together with the day before and the day after (this removes two
           episodes at Weymouth, 14-15 September and 3-4 October 2022, when the readings fell 2 to 3 m below the tidal
           range). No datum cuts: the monthly medians have no step at any of the four gauges. The MATROOS records are used
           to 2025-09-30 (sensor failure at Esbjerg in late October 2025).
Model      the submitted weights; 208 h of observed surge and reanalysis forcing up to the cycle time, then the operational
           GEFS control forecast of the same cycle (3-hourly, interpolated to hourly, anchored on the reanalysis value at
           the cycle time). 'model_gefs_cal' = GEFS wind components and pressure first mapped onto the reanalysis by a
           per-gauge linear map (leads 3-24 h; each half of the cycles mapped with coefficients from the other half; no
           surge data involved). 'model_era5' = reanalysis forcing over the forecast window (upper bound).
Reference  the UK Met Office operational surge model (MATROOS source ukmo_oper), at all four gauges, as archived (unit
           waterlevel_surge, value at the hour). Versions: raw = as archived; anchored = shifted by its mean error over the
           six hourly values up to and including the cycle hour (the hours before the cycle come from earlier runs).
Skill of A over B = 100 * (1 - mean gauge RMSE of A / mean gauge RMSE of B) on the entries both have. Intervals: moving-block
bootstrap over cycle days (blocks of 15 days, 2,000 redraws, seed 0), all gauges kept. Four gauges: every gauge is listed.
Usage: python3 scripts/experiments/rev1/europe_compare.py [--device cpu]
Output: outputs/rev1/europe_summary.csv, europe_per_gauge.csv, europe_by_lead.csv, europe_windows.npz, europe_surge_check.csv,
        europe_forcing_calibration.csv, europe_observations.csv
"""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..'))
import sys, os, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, torch
ROOT = _ROOT; sys.path.insert(0, f'{ROOT}/src')
from models.baseline_lstm import GlobalLSTM
from data.dataset_v0 import load_station
from data.clean_surge import compute_storm_surge
O = f'{ROOT}/outputs/rev1'; RAW = f'{ROOT}/data/raw/rev1'; Tctx, H, W = 208, 48, 256; YEAR = 2022; DEV = sys.argv[sys.argv.index('--device') + 1] if '--device' in sys.argv else 'cpu'
ST = {'esbjerg-esb-dnk-dmi': dict(loc='esbjerg', obs=('matroos', 'esbjerg'), label='Esbjerg'), 'holyhead-hol-gbr-bodc': dict(loc='holyhead', obs=('ioc', 'holy2'), label='Holyhead'),
      'weymouth-wey-gbr-cmems': dict(loc='weymouth', obs=('ioc', 'weym'), label='Weymouth'), 'viken-vik-swe-cmems': dict(loc='viken', obs=('matroos', 'viken'), label='Viken')}
sa = pd.read_csv(f'{ROOT}/catalog/static_attributes.csv').set_index('name'); sp = pd.read_csv(f'{ROOT}/catalog/exp_split_final.csv'); tr = [n for n in sp[sp.fold == 'train'].name if n in sa.index]; te = [n for n in sp[sp.fold == 'test'].name if n in sa.index]; assert all(n in te for n in ST)
def sfeat(n):
    r = sa.loc[n]; la, lo = np.radians(float(r.lat)), np.radians(float(r.lon)); return np.array([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la), float(r.tidal_range_m), float(r.form_factor)], dtype='float32')
arr = np.stack([sfeat(n) for n in tr]); smu = arr.mean(0); ssd = arr.std(0) + 1e-6
dev = torch.device(DEV if (DEV != 'mps' or torch.backends.mps.is_available()) else 'cpu'); m = GlobalLSTM(n_out=3); m.load_state_dict(torch.load(f'{ROOT}/models/deploy_760_best.pt', map_location='cpu')); m.eval().to(dev)
days = [d for d in pd.date_range(f'{YEAR}-01-01', f'{YEAR}-12-31', freq='D', tz='UTC') if os.path.exists(f'{RAW}/gefs_op/{d:%Y%m%d}00.npz')]
z0 = np.load(f'{RAW}/gefs_op/{days[0]:%Y%m%d}00.npz', allow_pickle=True); ggauges = list(z0['gauges']); hours = list(z0['hours'])
GF = {k: np.stack([np.load(f'{RAW}/gefs_op/{d:%Y%m%d}00.npz')[k] for d in days]) for k in ('u', 'v', 'msl', 'apcp')}; apcp3 = GF['apcp'].copy()
for k, h in enumerate(hours):
    if h % 6 == 0: apcp3[:, k] = GF['apcp'][:, k] - GF['apcp'][:, k - 1]
apcp3 = np.clip(apcp3, 0, None); print(f'{len(days)} cycle days with an operational GEFS file, {days[0].date()} .. {days[-1].date()}', flush=True)
def hourly_from_3h(anchor, vals3):
    x = np.concatenate([[0], hours]).astype(float); y = np.concatenate([anchor[:, None], vals3], 1); xq = np.arange(1, H + 1, dtype=float); out = np.empty((len(anchor), H), 'float32')
    for i in range(len(anchor)): out[i] = np.interp(xq, x, y[i])
    return out
OBSROWS = []
def observed_hourly(kind, code, label):
    if kind == 'matroos': d = pd.read_parquet(f'{RAW}/matroos/observed/{code}.parquet'); s = pd.Series(d.value_m.values, index=pd.DatetimeIndex(d.time).tz_localize('UTC')).sort_index()
    else:
        d = pd.read_parquet(f'{RAW}/ioc_uk/{code}.parquet'); sen = d.sensor.value_counts().index[0]; d = d[d.sensor == sen]; s = pd.Series(d.slevel.values, index=pd.DatetimeIndex(d.stime)).sort_index()
    if kind == 'matroos': s = s[:'2025-09-30']                # Esbjerg: the sensor fails on 2025-10-24 (values stuck at 2.67 m before a two-month outage); both MATROOS records end here
    s = s[~s.index.duplicated()].dropna(); n0 = len(s); step = s.index.to_series().diff().dt.total_seconds().groupby(s.index.floor('D')).median()
    # sensor faults in the evaluated year: a day with a sample more than 1 m outside the range of all the other years (their 0.01th and 99.99th percentiles) is removed with the day before and after
    oth = s[s.index.year != YEAR]; lo, hi = float(oth.quantile(0.0001)) - 1.0, float(oth.quantile(0.9999)) + 1.0; iny = s[s.index.year == YEAR]; fd = sorted(set(iny[(iny < lo) | (iny > hi)].index.floor('D'))); drop_days = sorted(set(d + pd.Timedelta(days=k) for d in fd for k in (-1, 0, 1)))
    s = s[~s.index.floor('D').isin(drop_days)]; nf = n0 - len(s)
    s = s[(s - s.rolling(5, center=True, min_periods=3).median()).abs() <= 0.5]; n1 = len(s) + nf; mm = s.resample('MS').median().dropna()
    hr = (s.index + pd.Timedelta(minutes=30)).floor('h'); g = s.groupby(hr); n = g.count(); exp = 3600.0 / step.reindex(n.index.floor('D')).clip(lower=60, upper=3600).values; mh = g.mean().where(n.values >= np.maximum(1, exp / 3))
    mh = mh.reindex(pd.date_range(mh.index.min(), mh.index.max(), freq='1h'))
    OBSROWS.append(dict(gauge=label, source='MATROOS observed' if kind == 'matroos' else f'IOC {code}', samples=n0, fault_days_in_year='; '.join(str(d)[:10] for d in fd), plausible_range_m=f'{lo:.2f} to {hi:.2f}', samples_removed_as_fault_days=nf, removed_by_spike_filter=n0 - n1, monthly_median_range_m=f'{mm.min():.2f} to {mm.max():.2f}', largest_month_to_month_change_m=round(float(mm.diff().abs().max()), 2), median_step_s=float(step.median()),
                        hours=int(mh.notna().sum()), years=round(mh.notna().sum() / 8766, 2), first=str(mh.dropna().index.min())[:10], last=str(mh.dropna().index.max())[:10], hours_in_2022=int(mh[str(YEAR)].notna().sum())))
    return mh
def cycles_matrix(loc, src):                                # (n_days, 55): the hours t0-6 .. t0+48 in cm; own = the 00 UTC run itself supplied every forecast hour
    f = f'{RAW}/matroos/forecast/{loc}__{src}.parquet'
    if not os.path.exists(f): return None, None
    d = pd.read_parquet(f); d['cycle'] = pd.to_datetime(d.cycle).dt.tz_localize('UTC'); d['valid'] = pd.to_datetime(d.valid).dt.tz_localize('UTC'); d['analysis'] = pd.to_datetime(d.analysis).dt.tz_localize('UTC')
    d['k'] = ((d.valid - d.cycle).dt.total_seconds() // 3600).astype(int) + 6; d = d[(d.k >= 0) & (d.k <= 54) & (d.valid.dt.minute == 0)]; pos = {x: i for i, x in enumerate(days)}; M = np.full((len(days), 55), np.nan); own = np.zeros((len(days), 55), bool)
    i = d.cycle.map(pos); ok = i.notna(); M[i[ok].astype(int).values, d.k[ok].values] = d.value_m[ok].values * 100; own[i[ok].astype(int).values, d.k[ok].values] = (d.analysis[ok] == d.cycle[ok]).values
    return M, own[:, 7:].all(1)                                 # leads 1 to 48 h from the 00 UTC run
KEYS = [(4, '4 h'), (8, '8 h'), (12, '12 h'), (24, '24 h'), (48, '48 h')]; VERS = ('raw', 'anchored'); SYS = ['persistence', 'model_gefs', 'model_gefs_cal', 'model_era5'] + [f'ukmo_{v}' for v in VERS]
WIN = {}; chk = []; rows = []; CALROWS = []
def versions(est, obs_now):                                  # est (n, 55) in cm; returns the two versions over the 48 forecast hours
    fc = est[:, 7:]; nowerr = np.nanmean(obs_now[:, 1:] - est[:, 1:7], 1); P = {'raw': fc, 'anchored': fc + nowerr[:, None]}
    return P
for name, cfg in ST.items():
    kind, code = cfg['obs']; fo = f'{RAW}/matroos/observed/{code}.parquet' if kind == 'matroos' else f'{RAW}/ioc_uk/{code}.parquet'
    if not os.path.exists(fo): print(f'{cfg["label"]}: no observation file yet, skipped', flush=True); continue
    gi = ggauges.index(name); a, t = load_station(name, return_time=True); tstd = float(a[:, 0].std()) + 1e-6; fmu = a[:, 1:].mean(0); fsd = a[:, 1:].std(0) + 1e-6; thr99, thr999 = float(np.percentile(a[:, 0], 99)) * 100, float(np.percentile(a[:, 0], 99.9)) * 100
    wl = observed_hourly(kind, code, cfg['label']); surge, qc = compute_storm_surge(wl, lat=float(sa.loc[name, 'lat']))
    if surge is None: print(f'{cfg["label"]}: the pipeline rejected the observed record ({qc})', flush=True); continue
    surge = surge.astype('float64'); old = pd.read_parquet(f'{ROOT}/data/processed/{name}.parquet')['surge']; old.index = old.index.tz_localize('UTC') if old.index.tz is None else old.index; j = pd.concat([surge.rename('new'), old.rename('old')], axis=1).dropna()
    chk.append(dict(gauge=cfg['label'], pipeline_status=qc.get('status'), new_surge_sd_cm=round(float(surge.std()) * 100, 2), manuscript_surge_sd_cm=round(float(old.std()) * 100, 2), common_hours=len(j), common_from=str(j.index.min())[:10] if len(j) else '', common_to=str(j.index.max())[:10] if len(j) else '',
                    correlation=round(float(j.new.corr(j.old)), 4) if len(j) > 100 else np.nan, rms_difference_cm=round(float(np.sqrt(((j.new - j.old) ** 2).mean())) * 100, 2) if len(j) > 100 else np.nan, M2_cm=qc.get('M2_cm'), M2_leak_cm=qc.get('M2_leak_cm')))
    e = pd.read_parquet(f'{ROOT}/data/raw/era5/{name}.parquet'); ext = pd.read_parquet(f'{RAW}/openmeteo_2022/{name}.parquet'); e = pd.concat([e, ext[ext.index > e.index.max()]]); e.index = e.index.tz_localize('UTC') if e.index.tz is None else e.index
    for c in ['wind_speed_10m', 'wind_direction_10m', 'pressure_msl', 'precipitation']: e[c] = pd.to_numeric(e[c], errors='coerce')
    spd = e['wind_speed_10m'].values; dd = np.deg2rad(e['wind_direction_10m'].values); F = pd.DataFrame({'wu': spd * np.sin(dd), 'wv': spd * np.cos(dd), 'mslp': e['pressure_msl'].values, 'precip': e['precipitation'].values}, index=e.index)
    grid = pd.date_range(f'{YEAR - 1}-11-01', f'{YEAR + 1}-01-15', freq='h', tz='UTC'); S = surge.reindex(grid).values; FF = F.reindex(grid).values; pos0 = {d: i for i, d in enumerate(grid)}
    # forecast forcing mapped onto the reanalysis the model was trained with (no surge data involved)
    kcal = [k for k, h in enumerate(hours) if h <= 24]; half_c = np.arange(len(days)) >= len(days) // 2; Gw = np.stack([-GF['u'][:, :, gi], -GF['v'][:, :, gi], GF['msl'][:, :, gi] / 100.0], 2).astype('float64'); Rv = np.full(Gw.shape, np.nan)
    for ci, d in enumerate(days):
        idx = pos0[d] + np.array(hours); okk = idx < len(grid); Rv[ci, okk] = FF[idx[okk], :3]
    Gc = np.empty_like(Gw); cal = {}
    for fold in (False, True):
        Xc = Gw[half_c != fold][:, kcal].reshape(-1, 3); Yc = Rv[half_c != fold][:, kcal].reshape(-1, 3); okc = np.isfinite(Xc).all(1) & np.isfinite(Yc).all(1)
        Aw = np.linalg.lstsq(np.c_[np.ones(okc.sum()), Xc[okc, :2]], Yc[okc, :2], rcond=None)[0]; Ap = np.linalg.lstsq(np.c_[np.ones(okc.sum()), Xc[okc, 2]], Yc[okc, 2], rcond=None)[0]
        sel = half_c == fold; Gc[sel, :, :2] = Aw[0] + Gw[sel][..., :2] @ Aw[1:]; Gc[sel, :, 2] = Ap[0] + Ap[1] * Gw[sel][..., 2]; cal[fold] = (Aw, Ap, int(okc.sum()))
    CALROWS.append(dict(gauge=cfg['label'], pairs=cal[False][2] + cal[True][2], speed_ratio_gefs_over_reanalysis=round(float(np.nanmean(np.hypot(Gw[:, kcal, 0], Gw[:, kcal, 1])) / np.nanmean(np.hypot(Rv[:, kcal, 0], Rv[:, kcal, 1]))), 2), u_on_u=round(float(np.mean([cal[f][0][1, 0] for f in cal])), 2), v_on_v=round(float(np.mean([cal[f][0][2, 1] for f in cal])), 2), p_on_p=round(float(np.mean([cal[f][1][1] for f in cal])), 3)))
    UK, uk_own = cycles_matrix(cfg['loc'], 'ukmo_oper')
    keep = []; C = {k: [] for k in ('ctx', 'ffg', 'ffc', 'ffe', 'anc', 'tru', 'uk', 'obs_now', 'era_ok')}; drop = dict(truth=0, forcing=0, gefs=0, reference=0)
    for ci, d in enumerate(days):
        i0 = pos0[d]; sw = S[i0 - Tctx + 1:i0 + H + 1]; fw = FF[i0 - Tctx + 1:i0 + 1]
        if not np.isfinite(sw).all(): drop['truth'] += 1; continue
        if not np.isfinite(fw).all(): drop['forcing'] += 1; continue
        if not (uk_own[ci] and np.isfinite(UK[ci]).all()): drop['reference'] += 1; continue
        ctx_raw = np.c_[sw[:Tctx], fw].astype('float32'); anc = ctx_raw[-1]
        wu = hourly_from_3h(anc[None, 1], -GF['u'][ci:ci + 1, :, gi])[0]; wv = hourly_from_3h(anc[None, 2], -GF['v'][ci:ci + 1, :, gi])[0]; ms = hourly_from_3h(anc[None, 3], GF['msl'][ci:ci + 1, :, gi] / 100.0)[0]; tp = hourly_from_3h(anc[None, 4], apcp3[ci:ci + 1, :, gi] / 3.0)[0]; Fg = np.stack([wu, wv, ms, tp], 1)
        if not np.isfinite(Fg).all(): drop['gefs'] += 1; continue
        Fc = np.stack([hourly_from_3h(anc[None, 1], Gc[ci:ci + 1, :, 0])[0], hourly_from_3h(anc[None, 2], Gc[ci:ci + 1, :, 1])[0], hourly_from_3h(anc[None, 3], Gc[ci:ci + 1, :, 2])[0], tp], 1)
        fut = FF[i0 + 1:i0 + H + 1]; eok = bool(np.isfinite(fut).all()); cx = ctx_raw.copy(); cx[:, 1:] = (cx[:, 1:] - fmu) / fsd; mu, sd = cx[:, 0].mean(), cx[:, 0].std() + 1e-6; cx[:, 0] = (cx[:, 0] - mu) / sd
        keep.append(ci); C['ctx'].append(cx); C['ffg'].append(((Fg - fmu) / fsd).astype('float32')); C['ffc'].append(((Fc - fmu) / fsd).astype('float32')); C['ffe'].append(((np.nan_to_num(fut) - fmu) / fsd).astype('float32')); C['anc'].append(anc[0]); C['tru'].append(sw[Tctx:] * 100)
        C['uk'].append(UK[ci]); C['obs_now'].append(S[i0 - 6:i0 + 1] * 100); C['era_ok'].append(eok)
    print(f'  {cfg["label"]}: {len(keep)} complete cycles; dropped for truth {drop["truth"]}, forcing {drop["forcing"]}, GEFS {drop["gefs"]}, main reference {drop["reference"]}', flush=True)
    if len(keep) < 60: print(f'  {cfg["label"]}: fewer than 60 complete cycles, skipped'); continue
    keep = np.array(keep); A = {k: np.array(v) for k, v in C.items()}; n = len(keep); sfv = torch.tensor((sfeat(name) - smu) / ssd)[None].expand(n, -1).float().to(dev); out = {}
    with torch.no_grad():
        for key, ff in (('gefs', A['ffg']), ('gcal', A['ffc']), ('era5', A['ffe'])):
            _, q = m.predict_window(torch.tensor(A['ctx']).float().transpose(1, 2).to(dev), torch.tensor(ff).float().transpose(1, 2).to(dev), H, sfv, torch.tensor(A['anc'] / tstd).float().to(dev)); out[key] = q.cpu().numpy() * tstd * 100
    tru = A['tru'].astype('float64'); y0 = A['anc'].astype('float64') * 100
    P = {'persistence': np.repeat(y0[:, None], H, 1), 'model_gefs': out['gefs'][:, :, 0].astype('float64'), 'model_gefs_cal': out['gcal'][:, :, 0].astype('float64'), 'model_era5': np.where(A['era_ok'][:, None], out['era5'][:, :, 0], np.nan).astype('float64')}
    V = versions(A['uk'].astype('float64'), A['obs_now'].astype('float64'))
    for v in VERS: P[f'ukmo_{v}'] = V[v]
    WIN[name] = dict(day=keep, tru=tru, q90=out['gefs'][:, :, 1], q99=out['gefs'][:, :, 2], thr99=thr99, thr999=thr999, **P)
    r = dict(gauge=cfg['label'], stn=name, cycles=n, windows_reaching_p99=int((tru.max(1) >= thr99).sum()), surge_sd_cm=round(float(tru.std()), 2))
    for k in SYS:
        e_ = P[k] - tru; r[f'{k}|all leads'] = float(np.sqrt(np.nanmean(e_ ** 2))) if np.isfinite(e_).any() else np.nan; r.update({f'{k}|{lab}': (float(np.sqrt(np.nanmean(e_[:, L - 1] ** 2))) if np.isfinite(e_[:, L - 1]).any() else np.nan) for L, lab in KEYS})
    rows.append(r)
if not rows: sys.exit('no gauge could be evaluated')
pd.set_option('display.width', 300); pd.set_option('display.max_columns', 80); pd.set_option('display.max_rows', 200); pd.set_option('display.max_colwidth', 70)
OB = pd.DataFrame(OBSROWS); OB.to_csv(f'{O}/europe_observations.csv', index=False); CHK = pd.DataFrame(chk); CHK.to_csv(f'{O}/europe_surge_check.csv', index=False); PG = pd.DataFrame(rows).set_index('gauge'); PG.to_csv(f'{O}/europe_per_gauge.csv'); CR = pd.DataFrame(CALROWS); CR.to_csv(f'{O}/europe_forcing_calibration.csv', index=False)
np.savez_compressed(f'{O}/europe_windows.npz', stn=np.array(list(WIN)), days=np.array([str(d.date()) for d in days]), **{f'{n}|{k}': v for n, w in WIN.items() for k, v in w.items()})
ND = len(days); names = list(WIN); SE = {k: np.full((len(names), ND, H), np.nan) for k in SYS}
for gi_, n in enumerate(names):
    for k in SYS: SE[k][gi_, WIN[n]['day']] = (WIN[n][k] - WIN[n]['tru']) ** 2
def pair(a_, b_, idx, lead=None):                           # mean over gauges of the RMSE of each system on the entries both have
    x, y = SE[a_][:, idx], SE[b_][:, idx]; x, y = (x, y) if lead is None else (x[:, :, lead - 1:lead], y[:, :, lead - 1:lead]); ok = np.isfinite(x) & np.isfinite(y); g = ok.any(axis=(1, 2))
    if not g.any(): return np.nan, np.nan, 0
    ra = np.sqrt(np.nansum(np.where(ok, x, 0), axis=(1, 2))[g] / ok.sum(axis=(1, 2))[g]); rb = np.sqrt(np.nansum(np.where(ok, y, 0), axis=(1, 2))[g] / ok.sum(axis=(1, 2))[g]); return ra.mean(), rb.mean(), int(g.sum())
rng = np.random.default_rng(0); BLK = 15; starts = np.arange(0, ND - BLK + 1); PICK = [np.concatenate([np.arange(s, s + BLK) for s in rng.choice(starts, int(np.ceil(ND / BLK)))])[:ND] for _ in range(2000)]; AL = np.arange(ND)
def skill(a_, b_, lead=None):
    ra, rb, ng = pair(a_, b_, AL, lead)
    if ng == 0: return (np.nan,) * 6
    v = []
    for i in PICK:
        x, y, _ = pair(a_, b_, i, lead); v.append(100 * (1 - x / y))
    lo, hi = np.nanpercentile(v, [2.5, 97.5]); return round(100 * (1 - ra / rb), 2), round(lo, 2), round(hi, 2), round(ra, 3), round(rb, 3), ng
COMP = [('model, GEFS as archived', 'model_gefs'), ('model, GEFS mapped', 'model_gefs_cal'), ('model, reanalysis forcing', 'model_era5')]
REFS = [('persistence', 'persistence')] + [(f'UK Met Office, {v}', f'ukmo_{v}') for v in VERS]
out = []
for lab, lead in [(k[1], k[0]) for k in KEYS] + [('all leads', None)]:
    for cn, ck in COMP:
        for rn, rk in REFS:
            s_, lo, hi, ra, rb, ng = skill(ck, rk, lead); out.append(dict(lead=lab, system=cn, reference=rn, rmse_system_cm=ra, rmse_reference_cm=rb, system_rmse_lower_pct=s_, lo=lo, hi=hi, gauges=ng))
    for rn, rk in REFS[1:]:
        s_, lo, hi, ra, rb, ng = skill(rk, 'persistence', lead); out.append(dict(lead=lab, system=rn, reference='persistence', rmse_system_cm=ra, rmse_reference_cm=rb, system_rmse_lower_pct=s_, lo=lo, hi=hi, gauges=ng))
SM = pd.DataFrame(out); SM.to_csv(f'{O}/europe_summary.csv', index=False)
def gm(k, lead):
    x = SE[k][:, :, lead - 1]; return float(np.nanmean(np.sqrt(np.nanmean(x, axis=1)))) if np.isfinite(x).any() else np.nan
BL = pd.DataFrame({'lead_h': np.arange(1, H + 1), **{f'rmse_{k}': [gm(k, L) for L in range(1, H + 1)] for k in SYS}}).round(3); BL.to_csv(f'{O}/europe_by_lead.csv', index=False)
print('\nobservations:'); print(OB.to_string(index=False)); print('\nsurge from the new observations against the manuscript surge over their common hours:'); print(CHK.to_string(index=False))
print('\nforecast forcing against the reanalysis (leads 3-24 h):'); print(CR.to_string(index=False))
print(f'\n{len(names)} gauges, {int(PG.cycles.sum()):,} forecasts on the 00 UTC cycles of {YEAR}')
print('\ngauge-mean RMSE (cm) on all cycles of each gauge:'); print(pd.DataFrame({lab: {k: round(float(np.nanmean(PG[f'{k}|{lab}'])), 2) for k in SYS} for lab in [k[1] for k in KEYS] + ['all leads']}).to_string())
q = SM[SM.system.str.startswith('model')]; print('\nmodel against each reference: RMSE of the model lower by (%), on the entries both have'); print(q.pivot_table(index=['system', 'reference'], columns='lead', values='system_rmse_lower_pct', sort=False)[[k[1] for k in KEYS] + ['all leads']].to_string())
print('\nall leads, with intervals:'); print(SM[SM.lead == 'all leads'].to_string(index=False))
cols = ['cycles', 'windows_reaching_p99'] + [f'{k}|{lab}' for lab in ('8 h', '24 h', '48 h', 'all leads') for k in ('persistence', 'model_gefs', 'model_gefs_cal', 'model_era5', 'ukmo_raw', 'ukmo_anchored')]
print('\nper gauge RMSE (cm):'); print(PG[cols].round(2).T.to_string())
print('\nwrote outputs/rev1/europe_summary.csv, europe_per_gauge.csv, europe_by_lead.csv, europe_windows.npz, europe_surge_check.csv, europe_forcing_calibration.csv, europe_observations.csv')
