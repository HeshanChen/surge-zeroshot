"""Tropical cyclones against other storms in the storm windows (tropical cyclones).

Each storm window of the canonical evaluation (scripts/eval_full.py dump: 84 test gauges; true 48-h maximum at or above the
gauge's 99.9th percentile, and separately the 99th) is matched with the best tracks of IBTrACS v04r01 (all basins, from 1842;
data/raw/rev1/ibtracs/IBTrACS.ALL.v04r01.nc). With R the search radius and the search time 24 h before to 24 h after the
peak hour of the window:
  tropical cyclone   a best-track position of nature TS (tropical) or SS (subtropical) lies within R km of the gauge
  other cyclone      positions lie within R km, none of them tropical or subtropical (extratropical phase, mixed,
                     disturbance, nature not reported)
  no cyclone         no best-track position within R km: extratropical storms and everything else
Skill in a class = 100 * (1 - RMSE of the model / RMSE of persistence) over all its windows; peak capture = mean forecast
at the true peak hour / mean true peak; q99 covers = share of windows with q99 at the peak hour at or above the true peak.
Intervals: region-block bootstrap over gauges (11 ocean regions, 2,000 redraws, seed 0).
Usage: python3 scripts/experiments/rev1/tc_stratification.py [--radius 300 500 1000] [--hours 24]
Output: outputs/rev1/tc_stratification.csv, tc_stratification_windows.csv, tc_stratification_gauges.csv
"""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..'))
import argparse, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, netCDF4
ROOT = _ROOT; O = f'{ROOT}/outputs/rev1'; H = 48
ap = argparse.ArgumentParser(); ap.add_argument('--radius', type=float, nargs='+', default=[300, 500, 1000]); ap.add_argument('--hours', type=float, default=24); ap.add_argument('--dump', default='S0'); args = ap.parse_args(); RMAX = max(args.radius)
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
nc = netCDF4.Dataset(f'{ROOT}/data/raw/rev1/ibtracs/IBTrACS.ALL.v04r01.nc'); tm = nc.variables['time'][:]; okp = ~np.ma.getmaskarray(tm); si, _ = np.where(okp)
TH = (np.asarray(tm.filled(np.nan))[okp] - 40587.0) * 24.0                                 # hours since 1970-01-01 (the time axis counts days from 1858-11-17)
LA = np.radians(nc.variables['lat'][:].filled(np.nan)[okp].astype('float64')); LO = np.radians(nc.variables['lon'][:].filled(np.nan)[okp].astype('float64')); NAT = netCDF4.chartostring(nc.variables['nature'][:])[okp]
uw = nc.variables['usa_wind'][:].astype('float64').filled(np.nan)[okp]; ww = nc.variables['wmo_wind'][:].astype('float64').filled(np.nan)[okp]; WI = np.where(np.isfinite(uw) & (uw > 0), uw, np.where(ww > 0, ww, np.nan))
NAME = netCDF4.chartostring(nc.variables['name'][:]); SEAS = nc.variables['season'][:].filled(0); TROP = np.isin(NAT, ['TS', 'SS']); print(f'IBTrACS: {len(NAME):,} systems, {len(TH):,} positions, seasons {int(SEAS.min())} to {int(SEAS.max())}', flush=True)
D = dict(np.load(f'{O}/dump_{args.dump}.npz', allow_pickle=True)); stn = [str(s) for s in D['stn']]; G = len(stn); off = np.r_[0, np.cumsum(D['n'])]; rows = []; grow = []
for gi, n in enumerate(stn):
    sl = slice(off[gi], off[gi + 1]); tru = D['tru'][sl]; mx = tru.max(1); la, lo = np.radians(float(sa.loc[n, 'lat'])), np.radians(float(sa.loc[n, 'lon']))
    dist = 6371 * 2 * np.arcsin(np.sqrt(np.sin((LA - la) / 2) ** 2 + np.cos(la) * np.cos(LA) * np.sin((LO - lo) / 2) ** 2)); near = np.where(dist <= RMAX)[0]; o = near[np.argsort(TH[near])]; th = TH[o]; ds = dist[o]
    grow.append(dict(stn=n, region=region(n), lat=float(sa.loc[n, 'lat']), lon=float(sa.loc[n, 'lon']), windows=len(tru), best_track_positions_within_500km=int((ds <= 500).sum())))
    for setname, thr in (('99.9th percentile', float(D['thr999'][gi])), ('99th percentile', float(D['thr99'][gi]))):
        for w in np.where(mx >= thr)[0]:
            pk = int(tru[w].argmax()); tp = float(D['issue'][sl][w]) + pk + 1; a_, b_ = np.searchsorted(th, tp - args.hours), np.searchsorted(th, tp + args.hours, 'right'); ii = o[a_:b_]; dd = ds[a_:b_]
            r = dict(stn=n, set=setname, issue=int(D['issue'][sl][w]), peak_lead=pk + 1, true_peak_cm=float(tru[w, pk]), point_at_peak=float(D['pred'][sl][w, pk]), q99_at_peak=float(D['q99'][sl][w, pk]), pers=float(D['pers'][sl][w]))
            for L in (8, 24, 48): r[f'e{L}'] = float(D['pred'][sl][w, L - 1] - tru[w, L - 1]); r[f'p{L}'] = float(D['pers'][sl][w] - tru[w, L - 1])
            r['se_all'] = float(((D['pred'][sl][w] - tru[w]) ** 2).mean()); r['sp_all'] = float(((D['pers'][sl][w] - tru[w]) ** 2).mean())
            for R in args.radius:
                k = ii[dd <= R]; trop = k[TROP[k]]; r[f'class_{R:g}km'] = 'no cyclone' if not len(k) else ('tropical cyclone' if len(trop) else 'other cyclone')
                if R == 500:
                    kk = trop if len(trop) else k; r['nearest_km'] = float(dist[kk].min()) if len(kk) else np.nan; r['max_wind_kt'] = float(np.nanmax(WI[kk])) if len(kk) and np.isfinite(WI[kk]).any() else np.nan
                    j = kk[np.argmin(dist[kk])] if len(kk) else -1; r['system'] = f"{NAME[si[j]]} {int(SEAS[si[j]])}" if j >= 0 else ''
            rows.append(r)
Wd = pd.DataFrame(rows); Wd.to_csv(f'{O}/tc_stratification_windows.csv', index=False); GD = pd.DataFrame(grow)
reg = np.array([region(n) for n in stn]); keys = sorted(set(reg)); blocks = [np.where(reg == k)[0] for k in keys]; rng = np.random.default_rng(0); PICK = [np.concatenate([blocks[j] for j in rng.choice(len(keys), len(keys), replace=True)]) for _ in range(2000)]
def stats(d):
    o = dict(windows=len(d), gauges=d.stn.nunique())
    if len(d) < 5: return o
    for L in (8, 24, 48): o[f'skill_{L}h'] = 100 * (1 - np.sqrt((d[f'e{L}'] ** 2).mean()) / np.sqrt((d[f'p{L}'] ** 2).mean()))
    o['skill_all_leads'] = 100 * (1 - np.sqrt(d.se_all.mean()) / np.sqrt(d.sp_all.mean())); o['peak_capture'] = d.point_at_peak.sum() / d.true_peak_cm.sum(); o['persistence_peak_capture'] = d.pers.sum() / d.true_peak_cm.sum()
    o['q99_covers_peak_pct'] = 100 * (d.q99_at_peak >= d.true_peak_cm).mean(); o['mean_true_peak_cm'] = d.true_peak_cm.mean(); return o
MK = ('skill_8h', 'skill_24h', 'skill_all_leads', 'peak_capture', 'q99_covers_peak_pct'); out = []
for setname, Ws in Wd.groupby('set', sort=False):
    Ws = Ws.reset_index(drop=True); gix = {g: np.where(Ws.stn.values == g)[0] for g in stn}
    for R in args.radius:
        c = f'class_{R:g}km'; CL = ['tropical cyclone', 'other cyclone', 'no cyclone']; masks = {cl: (Ws[c] == cl).values for cl in CL}; masks['all'] = np.ones(len(Ws), bool)
        if R == 500: masks['tropical cyclone, 64 kt or more'] = masks['tropical cyclone'] & (Ws.max_wind_kt >= 64).values; masks['tropical cyclone, below 64 kt'] = masks['tropical cyclone'] & (Ws.max_wind_kt < 64).values
        BS = {k: [] for k in masks}; DV = []
        for i in PICK:
            ii = np.concatenate([gix[stn[g]] for g in i]); sub = {k: stats(Ws.iloc[ii[m[ii]]]) for k, m in masks.items()}
            for k in masks: BS[k].append(sub[k])
            if 'peak_capture' in sub['tropical cyclone'] and 'peak_capture' in sub['no cyclone']: DV.append([sub['tropical cyclone'][q] - sub['no cyclone'][q] for q in MK])
        for k, m in masks.items():
            s = stats(Ws[m]); r = dict(set=setname, radius_km=R, cls=k, **{q: (round(v, 3) if isinstance(v, float) else v) for q, v in s.items()})
            if 'peak_capture' in s:
                for q in MK: v = [b[q] for b in BS[k] if q in b]; r[f'{q}_lo'], r[f'{q}_hi'] = np.round(np.nanpercentile(v, [2.5, 97.5]), 3) if len(v) > 100 else (np.nan, np.nan)
                if R == 500 and k.startswith('tropical'): r['median_max_wind_kt'] = float(Ws[m].max_wind_kt.median())
            out.append(r)
        a_, b_ = stats(Ws[masks['tropical cyclone']]), stats(Ws[masks['no cyclone']])
        if 'peak_capture' in a_ and 'peak_capture' in b_ and len(DV) > 100:
            lo, hi = np.nanpercentile(np.array(DV), [2.5, 97.5], axis=0); out.append(dict(set=setname, radius_km=R, cls='difference: tropical cyclone minus no cyclone', windows=len(Ws), gauges=Ws.stn.nunique(), **{q: round(a_[q] - b_[q], 3) for q in MK}, **{f'{q}_lo': round(lo[j], 3) for j, q in enumerate(MK)}, **{f'{q}_hi': round(hi[j], 3) for j, q in enumerate(MK)}))
S = pd.DataFrame(out); S.to_csv(f'{O}/tc_stratification.csv', index=False)
t5 = Wd[(Wd.set == '99.9th percentile')]; gt = t5.groupby('stn').apply(lambda d: pd.Series(dict(storm_windows=len(d), tropical=int((d.class_500km == 'tropical cyclone').sum()), other_cyclone=int((d.class_500km == 'other cyclone').sum())))); GD = GD.join(gt, on='stn').fillna(0); GD.to_csv(f'{O}/tc_stratification_gauges.csv', index=False)
pd.set_option('display.width', 330); pd.set_option('display.max_columns', 50); pd.set_option('display.max_rows', 200); pd.set_option('display.max_colwidth', 50)
for setname in S.set.unique():
    print(f'\n=== storm windows at or above the {setname}'); print(S[S.set == setname].drop(columns='set').to_string(index=False))
print('\ngauges with tropical-cyclone storm windows (99.9th percentile, 500 km):'); print(GD[GD.tropical > 0].sort_values('tropical', ascending=False)[['stn', 'region', 'lat', 'storm_windows', 'tropical', 'other_cyclone']].to_string(index=False))
tt = t5[t5.class_500km == 'tropical cyclone'].sort_values('true_peak_cm', ascending=False).head(12); print('\nlargest tropical-cyclone windows:'); print(tt[['stn', 'system', 'max_wind_kt', 'nearest_km', 'peak_lead', 'true_peak_cm', 'point_at_peak', 'q99_at_peak']].round(1).to_string(index=False))
print('\nwrote outputs/rev1/tc_stratification.csv, tc_stratification_windows.csv, tc_stratification_gauges.csv')
