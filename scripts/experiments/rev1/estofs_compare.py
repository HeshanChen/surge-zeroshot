"""Forecast against forecast: the model with operational forecast forcing against NOAA's operational surge model ESTOFS at
the ten US gauges of the test set.

Cycles     every 00 UTC cycle of the requested years for which the ESTOFS station file and the operational GEFS file exist.
Truth      surge derived from NOAA CO-OPS verified hourly heights (2019-2024) with the manuscript's own pipeline
           (src/data/clean_surge.py: harmonic de-tide, 30-day high-pass, spike removal), so the target is the quantity the
           model was trained on. GESLA-3 ends in mid 2021 at these gauges; the agreement of the two series over their
           common period is written to estofs_surge_check*.csv.
Model      the submitted weights; 208 h of observed surge and reanalysis forcing up to the cycle time, then the operational
           GEFS control forecast of the same cycle (3-hourly, interpolated to hourly, anchored on the reanalysis value at
           the cycle time, as scripts/experiments/eval_gefs_season.py). Per-gauge scalars and static inputs as in the manuscript.
           'model_era5' = the same with reanalysis forcing over the forecast window (where the reanalysis file reaches).
           'model_gefs_cal' = the GEFS wind components and pressure first mapped onto the reanalysis by a per-gauge linear
           map (reanalysis regressed on the GEFS values of leads 3-24 h at the same valid hour; each half of the cycles
           mapped with coefficients from the other half; no surge data involved). The operational GEFS point and the
           reanalysis cell differ (sea point against land cell at several gauges), and the model reads forcing in units of
           the reanalysis.
ESTOFS     the archived station series of the surge-only water level (swl) of the same 00 UTC cycle, interpolated from
           6 min to the hour. Versions: raw = as archived; anchored = shifted by its mean error over the six hourly values
           up to and including the cycle hour (it then uses the gauge observation up to the cycle time, as the model does).
Others     persistence.
Skill of A over B = 100 * (1 - mean gauge RMSE of A / mean gauge RMSE of B). Intervals: moving-block bootstrap over cycle
days (blocks of 15 days, 2,000 redraws, seed 0), all gauges kept. Ten gauges: every gauge is listed.
Usage: python3 scripts/experiments/rev1/estofs_compare.py 2021 2022 [--device cpu]
Output: outputs/rev1/estofs_summary.csv, estofs_per_gauge.csv, estofs_by_lead.csv, estofs_windows.npz, estofs_surge_check.csv,
        estofs_forcing_calibration.csv (2021 alone; other year sets add a suffix such as _2021_2022, and with two years
        each year is mapped with coefficients fitted on the other year, because the halves of the cycles are the years)
"""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..'))
import sys, os, glob, warnings, time; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, torch
ROOT = _ROOT; sys.path.insert(0, f'{ROOT}/src')
from models.baseline_lstm import GlobalLSTM
from data.dataset_v0 import load_station
from data.clean_surge import compute_storm_surge
O = f'{ROOT}/outputs/rev1'; RAW = f'{ROOT}/data/raw/rev1'; Tctx, H, W = 208, 48, 256
YEARS = [int(a) for a in sys.argv[1:] if a.isdigit() and len(a) == 4] or [2021]; DEV = sys.argv[sys.argv.index('--device') + 1] if '--device' in sys.argv else 'cpu'; SUF = ('' if YEARS == [2021] else '_' + '_'.join(str(y) for y in sorted(YEARS)))      # 2021 alone keeps the original file names
ST = {'9455920': 'anchorage', '8534720': 'atlantic_city', '8413320': 'bar_harbor', '9449424': 'cherry_point', '9751381': 'lameshur_bay', '8770613': 'morgans_point', '9415144': 'port_chicago', '8726384': 'port_manatee', '9414863': 'richmond', '9446484': 'tacoma'}
sa = pd.read_csv(f'{ROOT}/catalog/static_attributes.csv').set_index('name'); sp = pd.read_csv(f'{ROOT}/catalog/exp_split_final.csv'); tr = [n for n in sp[sp.fold == 'train'].name if n in sa.index]; te = [n for n in sp[sp.fold == 'test'].name if n in sa.index]
def sfeat(n):
    r = sa.loc[n]; la, lo = np.radians(float(r.lat)), np.radians(float(r.lon))
    return np.array([np.cos(la)*np.cos(lo), np.cos(la)*np.sin(lo), np.sin(la), float(r.tidal_range_m), float(r.form_factor)], dtype='float32')
arr = np.stack([sfeat(n) for n in tr]); smu = arr.mean(0); ssd = arr.std(0) + 1e-6
dev = torch.device(DEV if (DEV != 'mps' or torch.backends.mps.is_available()) else 'cpu')
m = GlobalLSTM(n_out=3); m.load_state_dict(torch.load(f'{ROOT}/models/deploy_760_best.pt', map_location='cpu')); m.eval().to(dev)
days = [d for y in YEARS for d in pd.date_range(f'{y}-01-01', f'{y}-12-31', freq='D', tz='UTC')]
days = [d for d in days if os.path.exists(f'{RAW}/estofs/points/{d:%Y%m%d}.npz') and os.path.exists(f'{RAW}/gefs_op/{d:%Y%m%d}00.npz')]
z0 = np.load(f'{RAW}/gefs_op/{days[0]:%Y%m%d}00.npz', allow_pickle=True); ggauges = list(z0['gauges']); hours = list(z0['hours']); eids = list(np.load(f'{RAW}/estofs/points/{days[0]:%Y%m%d}.npz')['ids'])
GF = {k: np.stack([np.load(f'{RAW}/gefs_op/{d:%Y%m%d}00.npz')[k] for d in days]) for k in ('u', 'v', 'msl', 'apcp')}; apcp3 = GF['apcp'].copy()
for k, h in enumerate(hours):
    if h % 6 == 0: apcp3[:, k] = GF['apcp'][:, k] - GF['apcp'][:, k - 1]
apcp3 = np.clip(apcp3, 0, None); HR = 3600 * 10**9
EST = []                                                   # per cycle: (hourly unix seconds from t0-6 h to t0+48 h, swl in cm at those hours, 55 x 10)
for d in days:
    q = np.load(f'{RAW}/estofs/points/{d:%Y%m%d}.npz'); tq = d.value // 10**9 + 3600 * np.arange(-6, H + 1); EST.append(np.stack([np.interp(tq, q['time'][np.isfinite(q['swl'][:, j])], q['swl'][np.isfinite(q['swl'][:, j]), j]) if np.isfinite(q['swl'][:, j]).sum() > 100 else np.full(len(tq), np.nan) for j in range(len(eids))], 1) * 100)
EST = np.stack(EST); print(f'{len(days)} cycles {days[0].date()} .. {days[-1].date()}; ESTOFS and operational GEFS read', flush=True)
def hourly_from_3h(anchor, vals3):
    x = np.concatenate([[0], hours]).astype(float); y = np.concatenate([anchor[:, None], vals3], 1); xq = np.arange(1, H + 1, dtype=float); out = np.empty((len(anchor), H), 'float32')
    for i in range(len(anchor)): out[i] = np.interp(xq, x, y[i])
    return out
SYS = ['persistence', 'model_gefs', 'model_gefs_cal', 'model_era5', 'estofs_raw', 'estofs_anchored']; KEYS = [(4, '4 h'), (8, '8 h'), (12, '12 h'), (24, '24 h'), (48, '48 h')]
WIN = {}; chk = []; rows = []; CALROWS = []
for sid, nm in ST.items():
    name = next(n for n in te if sid in n); gi = ggauges.index(name); ej = eids.index(sid); a, t = load_station(name, return_time=True)
    tstd = float(a[:, 0].std()) + 1e-6; fmu = a[:, 1:].mean(0); fsd = a[:, 1:].std(0) + 1e-6; thr99, thr999 = float(np.percentile(a[:, 0], 99)) * 100, float(np.percentile(a[:, 0], 99.9)) * 100
    wl = pd.read_parquet(f'{RAW}/coops/{sid}_{nm}_hourly_height.parquet')['v']; surge, qc = compute_storm_surge(wl, lat=float(sa.loc[name, 'lat'])); surge = surge.astype('float64')
    old = pd.read_parquet(f'{ROOT}/data/processed/{name}.parquet')['surge']; old.index = old.index.tz_localize('UTC') if old.index.tz is None else old.index; j = pd.concat([surge.rename('new'), old.rename('old')], axis=1).dropna()
    chk.append(dict(stn=name, common_hours=len(j), common_from=str(j.index.min())[:10], common_to=str(j.index.max())[:10], correlation=round(float(j.new.corr(j.old)), 4), rms_difference_cm=round(float(np.sqrt(((j.new - j.old) ** 2).mean())) * 100, 2), sd_manuscript_cm=round(float(j.old.std()) * 100, 2), sd_coops_cm=round(float(j.new.std()) * 100, 2), mean_difference_cm=round(float((j.new - j.old).mean()) * 100, 2)))
    e = pd.read_parquet(f'{ROOT}/data/raw/era5/{name}.parquet'); x22 = f'{RAW}/openmeteo_2022/{name}.parquet'
    if os.path.exists(x22): ext = pd.read_parquet(x22); e = pd.concat([e, ext[ext.index > e.index.max()]])          # the canonical file ends in 2021; same product fetched for 2022 (scripts/experiments/rev1/dl_openmeteo_2022.py)
    e.index = e.index.tz_localize('UTC') if e.index.tz is None else e.index
    for c in ['wind_speed_10m', 'wind_direction_10m', 'pressure_msl', 'precipitation']: e[c] = pd.to_numeric(e[c], errors='coerce')
    spd = e['wind_speed_10m'].values; dd = np.deg2rad(e['wind_direction_10m'].values); F = pd.DataFrame({'wu': spd * np.sin(dd), 'wv': spd * np.cos(dd), 'mslp': e['pressure_msl'].values, 'precip': e['precipitation'].values}, index=e.index)
    grid = pd.date_range(f'{min(YEARS) - 1}-11-01', f'{max(YEARS) + 1}-01-15', freq='h', tz='UTC'); S = surge.reindex(grid).values; FF = F.reindex(grid).values; pos0 = {d: i for i, d in enumerate(grid)}
    # forecast forcing mapped onto the reanalysis the model was trained with: reanalysis wind components and pressure regressed on the GEFS values of leads 3-24 h
    # at the same valid hour; each half of the cycles is mapped with coefficients fitted on the other half (no surge data involved)
    kcal = [k for k, h in enumerate(hours) if h <= 24]; half_c = np.arange(len(days)) >= len(days) // 2; Gw = np.stack([-GF['u'][:, :, gi], -GF['v'][:, :, gi], GF['msl'][:, :, gi] / 100.0], 2).astype('float64'); Rv = np.full(Gw.shape, np.nan)
    for ci, d in enumerate(days):
        idx = pos0[d] + np.array(hours); okk = idx < len(grid); Rv[ci, okk] = FF[idx[okk], :3]
    Gc = np.empty_like(Gw); cal = {}
    for fold in (False, True):
        Xc = Gw[half_c != fold][:, kcal].reshape(-1, 3); Yc = Rv[half_c != fold][:, kcal].reshape(-1, 3); okc = np.isfinite(Xc).all(1) & np.isfinite(Yc).all(1)
        Aw = np.linalg.lstsq(np.c_[np.ones(okc.sum()), Xc[okc, :2]], Yc[okc, :2], rcond=None)[0]; Ap = np.linalg.lstsq(np.c_[np.ones(okc.sum()), Xc[okc, 2]], Yc[okc, 2], rcond=None)[0]
        sel = half_c == fold; Gc[sel, :, :2] = Aw[0] + Gw[sel][..., :2] @ Aw[1:]; Gc[sel, :, 2] = Ap[0] + Ap[1] * Gw[sel][..., 2]; cal[fold] = (Aw, Ap, int(okc.sum()))
    CALROWS.append(dict(stn=name, pairs=cal[False][2] + cal[True][2], speed_ratio_gefs_over_reanalysis=round(float(np.nanmean(np.hypot(Gw[:, kcal, 0], Gw[:, kcal, 1])) / np.nanmean(np.hypot(Rv[:, kcal, 0], Rv[:, kcal, 1]))), 2), u_on_u=round(float(np.mean([cal[f][0][1, 0] for f in cal])), 2), v_on_v=round(float(np.mean([cal[f][0][2, 1] for f in cal])), 2), u_on_v=round(float(np.mean([cal[f][0][2, 0] for f in cal])), 2), v_on_u=round(float(np.mean([cal[f][0][1, 1] for f in cal])), 2), pressure_slope=round(float(np.mean([cal[f][1][1] for f in cal])), 3)))
    keep = []; C = {k: [] for k in ('ctx', 'ffg', 'ffc', 'ffe', 'anc', 'tru', 'fut', 'est', 'nowerr', 'era_ok')}
    for ci, d in enumerate(days):
        i0 = pos0[d]; sw = S[i0 - Tctx + 1:i0 + H + 1]; fw = FF[i0 - Tctx + 1:i0 + 1]; es = EST[ci][:, ej]
        if not (np.isfinite(sw).all() and np.isfinite(fw).all() and np.isfinite(es).all()): continue
        ctx_raw = np.c_[sw[:Tctx], fw].astype('float32'); anc = ctx_raw[-1]
        wu = hourly_from_3h(anc[None, 1], -GF['u'][ci:ci + 1, :, gi])[0]; wv = hourly_from_3h(anc[None, 2], -GF['v'][ci:ci + 1, :, gi])[0]; ms = hourly_from_3h(anc[None, 3], GF['msl'][ci:ci + 1, :, gi] / 100.0)[0]; tp = hourly_from_3h(anc[None, 4], apcp3[ci:ci + 1, :, gi] / 3.0)[0]
        Fg = np.stack([wu, wv, ms, tp], 1)
        if not np.isfinite(Fg).all(): continue
        Fc = np.stack([hourly_from_3h(anc[None, 1], Gc[ci:ci + 1, :, 0])[0], hourly_from_3h(anc[None, 2], Gc[ci:ci + 1, :, 1])[0], hourly_from_3h(anc[None, 3], Gc[ci:ci + 1, :, 2])[0], tp], 1)
        fut = FF[i0 + 1:i0 + H + 1]; eok = bool(np.isfinite(fut).all()); cx = ctx_raw.copy(); cx[:, 1:] = (cx[:, 1:] - fmu) / fsd; mu, sd = cx[:, 0].mean(), cx[:, 0].std() + 1e-6; cx[:, 0] = (cx[:, 0] - mu) / sd
        obs_now = S[i0 - 6:i0 + 1] * 100                    # observed surge at the seven hours t0-6 .. t0
        keep.append(ci); C['ctx'].append(cx); C['ffg'].append(((Fg - fmu) / fsd).astype('float32')); C['ffc'].append(((Fc - fmu) / fsd).astype('float32')); C['ffe'].append(((np.nan_to_num(fut) - fmu) / fsd).astype('float32')); C['anc'].append(anc[0]); C['tru'].append(sw[Tctx:] * 100)
        C['fut'].append(fut[:, :3]); C['est'].append(es[7:]); C['nowerr'].append(float(np.mean(obs_now[1:] - es[1:7]))); C['era_ok'].append(eok)
    if len(keep) < 20: print(f'{name}: only {len(keep)} complete cycles, skipped'); continue
    keep = np.array(keep); A = {k: np.array(v) for k, v in C.items()}; n = len(keep); sfv = torch.tensor((sfeat(name) - smu) / ssd)[None].expand(n, -1).float().to(dev); out = {}
    with torch.no_grad():
        for key, ff in (('gefs', A['ffg']), ('gcal', A['ffc']), ('era5', A['ffe'])):
            _, q = m.predict_window(torch.tensor(A['ctx']).float().transpose(1, 2).to(dev), torch.tensor(ff).float().transpose(1, 2).to(dev), H, sfv, torch.tensor(A['anc'] / tstd).float().to(dev)); out[key] = q.cpu().numpy() * tstd * 100
    tru = A['tru'].astype('float64'); y0 = A['anc'].astype('float64') * 100; P = {'persistence': np.repeat(y0[:, None], H, 1), 'model_gefs': out['gefs'][:, :, 0].astype('float64'), 'model_gefs_cal': out['gcal'][:, :, 0].astype('float64'), 'model_era5': np.where(A['era_ok'][:, None], out['era5'][:, :, 0], np.nan).astype('float64')}
    est = A['est'].astype('float64'); P['estofs_raw'] = est; P['estofs_anchored'] = est + A['nowerr'][:, None]
    WIN[name] = dict(day=keep, tru=tru, q90=out['gefs'][:, :, 1], q99=out['gefs'][:, :, 2], thr99=thr99, thr999=thr999, **P)
    r = dict(stn=name, cycles=n, storm_windows_p99=int((tru.max(1) >= thr99).sum()), storm_windows_p999=int((tru.max(1) >= thr999).sum()), surge_sd_cm=round(float(tru.std()), 2))
    for k in SYS:
        e_ = P[k] - tru; r[f'{k}|all leads'] = float(np.sqrt(np.nanmean(e_ ** 2))); r.update({f'{k}|{lab}': float(np.sqrt(np.nanmean(e_[:, L - 1] ** 2))) for L, lab in KEYS})
        st_ = tru.max(1) >= thr99; r[f'{k}|storm p99'] = float(np.sqrt(np.nanmean(e_[st_] ** 2))) if st_.any() else np.nan
    rows.append(r); print(f'  {name}: {n} cycles, {r["storm_windows_p99"]} windows reaching the 99th percentile', flush=True)
CHK = pd.DataFrame(chk); CHK.to_csv(f'{O}/estofs_surge_check{SUF}.csv', index=False); PG = pd.DataFrame(rows).set_index('stn'); PG.to_csv(f'{O}/estofs_per_gauge{SUF}.csv')
np.savez_compressed(f'{O}/estofs_windows{SUF}.npz', stn=np.array(list(WIN)), days=np.array([str(d.date()) for d in days]), **{f'{n}|{k}': v for n, w in WIN.items() for k, v in w.items()})
# by lead and the summary with a moving-block bootstrap over cycle days
ND = len(days); names = list(WIN); SE = {k: np.full((len(names), ND, H), np.nan) for k in SYS}; ST99 = np.zeros((len(names), ND), bool)
for gi_, n in enumerate(names):
    w = WIN[n]
    for k in SYS: SE[k][gi_, w['day']] = (w[k] - w['tru']) ** 2
    ST99[gi_, w['day']] = w['tru'].max(1) >= w['thr99']
def gm_rmse(k, idx, lead=None, storm=False):               # mean over gauges of the RMSE over the chosen days
    x = SE[k][:, idx]; x = x if lead is None else x[:, :, lead - 1:lead]
    if storm: x = np.where(ST99[:, idx][:, :, None], x, np.nan)
    return np.nanmean(np.sqrt(np.nanmean(x, axis=(1, 2))))
BL = pd.DataFrame({'lead_h': np.arange(1, H + 1), **{f'rmse_{k}': [gm_rmse(k, np.arange(ND), L) for L in range(1, H + 1)] for k in SYS}}).round(3); BL.to_csv(f'{O}/estofs_by_lead{SUF}.csv', index=False)
rng = np.random.default_rng(0); BLK = 15; starts = np.arange(0, ND - BLK + 1); PICK = [np.concatenate([np.arange(s, s + BLK) for s in rng.choice(starts, int(np.ceil(ND / BLK)))])[:ND] for _ in range(2000)]
def skill(a_, b_, lead=None, storm=False):
    v = [100 * (1 - gm_rmse(a_, i, lead, storm) / gm_rmse(b_, i, lead, storm)) for i in PICK]; lo, hi = np.nanpercentile(v, [2.5, 97.5]); al = np.arange(ND); return round(100 * (1 - gm_rmse(a_, al, lead, storm) / gm_rmse(b_, al, lead, storm)), 2), round(lo, 2), round(hi, 2)
out = []
for lab, lead, storm in [(k[1], k[0], False) for k in KEYS] + [('all leads', None, False), ('windows reaching the 99th percentile, all leads', None, True)]:
    r = dict(row=lab); al = np.arange(ND)
    for k in SYS: r[f'rmse_{k}_cm'] = round(float(gm_rmse(k, al, lead, storm)), 3)
    for nm_, a_, b_ in (('model_vs_persistence', 'model_gefs', 'persistence'), ('estofs_anchored_vs_persistence', 'estofs_anchored', 'persistence'), ('model_vs_estofs_raw', 'model_gefs', 'estofs_raw'), ('model_vs_estofs_anchored', 'model_gefs', 'estofs_anchored'),
                        ('modelcal_vs_persistence', 'model_gefs_cal', 'persistence'), ('modelcal_vs_model', 'model_gefs_cal', 'model_gefs'), ('modelcal_vs_estofs_anchored', 'model_gefs_cal', 'estofs_anchored'), ('era5_vs_modelcal', 'model_era5', 'model_gefs_cal')):
        s_, lo, hi = skill(a_, b_, lead, storm); col = f'{a_}|{lab}' if not storm else f'{a_}|storm p99'; colb = f'{b_}|{lab}' if not storm else f'{b_}|storm p99'; ok = PG[col].notna() & PG[colb].notna()
        r.update({nm_: s_, f'{nm_}_lo': lo, f'{nm_}_hi': hi, f'{nm_}_gauges': f'{int((PG[col][ok] < PG[colb][ok]).sum())}/{int(ok.sum())}'})
    out.append(r)
SM = pd.DataFrame(out); SM.to_csv(f'{O}/estofs_summary{SUF}.csv', index=False); pd.set_option('display.width', 300); pd.set_option('display.max_columns', 60); pd.set_option('display.max_rows', 200)
print('\nsurge from CO-OPS heights against the manuscript surge (GESLA) over their common hours:'); print(CHK.to_string(index=False))
CR = pd.DataFrame(CALROWS); CR.to_csv(f'{O}/estofs_forcing_calibration{SUF}.csv', index=False); print('\nforecast forcing against the reanalysis at the same valid hours (leads 3-24 h) and the fitted map (mean of the two halves):'); print(CR.to_string(index=False))
print(f'\n{len(names)} gauges, {int(PG.cycles.sum()):,} forecasts on {ND} cycle days of {sorted(YEARS)}'); print(SM.T.to_string(header=False))
cols = ['cycles', 'storm_windows_p99'] + [f'{k}|{lab}' for lab in ('8 h', '24 h', '48 h', 'all leads', 'storm p99') for k in ('persistence', 'model_gefs', 'model_gefs_cal', 'model_era5', 'estofs_anchored')]
print('\nper gauge RMSE (cm):'); print(PG[cols].round(2).rename(columns=lambda c: c.replace('persistence', 'pers').replace('model_gefs_cal', 'mcal').replace('model_era5', 'mera').replace('model_gefs', 'model').replace('estofs_anchored', 'est_anch').replace('estofs_raw', 'est_raw')).to_string())
noA = [n for n in PG.index if 'anchorage' not in n]; print('\nwithout Anchorage (9 gauges), ratio of gauge-mean RMSE, model against ESTOFS anchored:')
for lab in ('8 h', '24 h', '48 h', 'all leads', 'storm p99'): print(f"  {lab:>10}: model with mapped forcing {PG.loc[noA, f'model_gefs_cal|{lab}'].mean():.2f} cm ({100 * (1 - PG.loc[noA, f'model_gefs_cal|{lab}'].mean() / PG.loc[noA, f'estofs_anchored|{lab}'].mean()):+.1f}% against anchored) | model {PG.loc[noA, f'model_gefs|{lab}'].mean():.2f} cm | anchored {PG.loc[noA, f'estofs_anchored|{lab}'].mean():.2f} ({100 * (1 - PG.loc[noA, f'model_gefs|{lab}'].mean() / PG.loc[noA, f'estofs_anchored|{lab}'].mean()):+.1f}%) | persistence {PG.loc[noA, f'persistence|{lab}'].mean():.2f}")
print(f'\nwrote outputs/rev1/estofs_summary{SUF}.csv, estofs_per_gauge{SUF}.csv, estofs_by_lead{SUF}.csv, estofs_windows{SUF}.npz, estofs_surge_check{SUF}.csv, estofs_forcing_calibration{SUF}.csv')
