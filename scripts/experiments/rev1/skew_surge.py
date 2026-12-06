"""Skew surge as a complementary score.

Skew surge of a tidal cycle = highest water level of the cycle minus highest predicted tide of the cycle, whatever the hour
of each. It is what matters for flooding and it does not penalise a timing error inside the cycle.
1. Tide. For every test gauge the hourly harmonic tide is rebuilt with the manuscript's own steps (src/data/clean_surge.py:
   hourly means of the flagged GESLA record, utide fits in 8-year blocks with a linear trend), for the blocks that reach the
   evaluated years; cached in data/rev1/tide/. Check printed: water level - tide - 30-day mean reproduces the stored surge.
2. Cycles. In each window of the canonical evaluation (dump of scripts/eval_full.py) the 48 forecast hours are cut at the
   low waters of the predicted tide; a cycle is the stretch between two successive low waters inside the window, kept when it
   lasts 6 h or more and its tide spans 10 cm or more. Its lead is the lead of the predicted high water.
3. Skew surge of a cycle: observed = max(tide + observed surge) - max(tide); forecast = max(tide + forecast surge) - max(tide);
   persistence = the last observed surge. The 30-day mean level is common to all three and drops out.
Scored at gauges whose tidal range (catalogue value, 2 (M2 + S2 + K1 + O1)) is at least --min_range m.
Skill = 100 * (1 - mean gauge RMSE of the model / mean gauge RMSE of persistence); the hourly surge skill of the same windows
and leads is given beside it. Intervals: region-block bootstrap (11 ocean regions, 4,000 redraws, seed 0).
Usage: python3 scripts/experiments/rev1/skew_surge.py [--min_range 0.5] [--dump S0]
Output: outputs/rev1/skew_surge.csv (summary), skew_surge_per_gauge.csv, skew_surge_cycles.npz
"""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..'))
import sys, os, argparse, warnings, time; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
ROOT = _ROOT; O = f'{ROOT}/outputs/rev1'; TD = f'{ROOT}/data/rev1/tide'; sys.path.insert(0, f'{ROOT}/src')
from data.clean_surge import to_hourly, _td64
from utide import solve, reconstruct
ap = argparse.ArgumentParser(); ap.add_argument('--min_range', type=float, default=0.5); ap.add_argument('--dump', default='S0'); ap.add_argument('--only_tide', action='store_true'); args = ap.parse_args(); H = 48; B = 4000
sa = pd.read_csv(f'{ROOT}/catalog/static_attributes.csv').set_index('name'); os.makedirs(TD, exist_ok=True)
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
D = dict(np.load(f'{O}/dump_{args.dump}.npz')); off = np.r_[0, np.cumsum(D['n'])]; stn = [str(s) for s in D['stn']]; t00 = time.time()
def tide_of(n, first_year):
    f = f'{TD}/{n}.parquet'
    if os.path.exists(f): return pd.read_parquet(f)['tide']
    raw = pd.read_parquet(f'{ROOT}/data/raw/gesla/{n}.parquet', columns=['date_time', 'sea_level', 'use_flag', 'lat']); raw = raw.set_index(pd.to_datetime(raw['date_time'])); lat = float(raw['lat'].iloc[0])
    wl, _ = to_hourly(raw['sea_level'].where(raw['use_flag'] == 1)); y0, y1 = int(wl.index.year.min()), int(wl.index.year.max()); tide = pd.Series(index=wl.index, dtype=float); ys = y0
    while ys <= y1:                                           # the blocks of clean_surge._segmented_tide; blocks that end before the evaluated years are skipped
        ye = min(ys + 7, y1); blk = wl.loc[str(ys):str(ye)].dropna(); ys = ye + 1
        if ye < first_year - 1 or len(blk) < 180 * 24: continue
        c = solve(_td64(blk.index), blk.values, lat=lat, method='ols', conf_int='none', trend=True, verbose=False); tide.loc[blk.index] = reconstruct(_td64(blk.index), c, verbose=False).h
    out = pd.DataFrame({'tide': tide, 'wl': wl}).dropna(subset=['tide']).astype('float32'); out.to_parquet(f); return out['tide']
rows = []; CY = {k: [] for k in ('g', 'issue', 'lead', 'obs', 'fc', 'pers', 'q99', 'hw_tide', 'dur')}; chk = []
for gi, n in enumerate(stn):
    sl = slice(off[gi], off[gi + 1]); issue = D['issue'][sl]; fy = int(np.datetime64(int(issue.min()), 'h').astype('datetime64[Y]').astype(int) + 1970); tide = tide_of(n, fy)
    if args.only_tide:
        if (gi + 1) % 10 == 0: print(f'  tide {gi + 1}/{len(stn)} gauges, {time.time() - t00:.0f} s', flush=True)
        continue
    th = tide.index.values.astype('datetime64[h]').astype('int64'); tv = tide.values.astype('float64') * 100; pos = pd.Series(np.arange(len(th)), index=th)
    if gi < 3 or gi % 20 == 0:                                # consistency with the stored surge at the evaluated hours
        w = pd.read_parquet(f'{TD}/{n}.parquet'); res = (w.wl - w.tide).astype('float64'); base = res.rolling(720, center=True, min_periods=360).mean(); s2 = (res - base) * 100; s2.index = th; k = issue[::50] + 8; ok = pos.reindex(k).notna().values; d = s2.reindex(k[ok]).values - D['tru'][sl][::50][ok, 7]; chk.append((n, float(np.nanmedian(np.abs(d))), float(np.nanpercentile(np.abs(d), 95))))
    i0 = pos.reindex(issue).values; okw = np.isfinite(i0); tru = D['tru'][sl].astype('float64'); pred = D['pred'][sl].astype('float64'); q99 = D['q99'][sl].astype('float64'); pers = D['pers'][sl].astype('float64'); nc = 0
    for w in np.where(okw)[0]:
        a = int(i0[w])
        if a + 50 > len(th) or th[a + 49] - th[a] != 49: continue              # the tide must exist at every hour from the issue hour to lead 49
        td = tv[a:a + 50]; lw = [i for i in range(1, 49) if td[i] < td[i - 1] and td[i] <= td[i + 1]]
        for b0, b1 in zip(lw[:-1], lw[1:]):
            seg = td[b0:b1 + 1]
            if b1 - b0 < 6 or seg.max() - seg.min() < 10: continue
            j = slice(b0 - 1, b1); mx = seg.max(); CY['g'].append(gi); CY['issue'].append(int(issue[w])); CY['lead'].append(b0 + int(seg.argmax())); CY['hw_tide'].append(mx); CY['dur'].append(b1 - b0)
            CY['obs'].append((seg + tru[w, j]).max() - mx); CY['fc'].append((seg + pred[w, j]).max() - mx); CY['q99'].append((seg + q99[w, j]).max() - mx); CY['pers'].append(float(pers[w])); nc += 1
    if (gi + 1) % 20 == 0: print(f'  ...{gi + 1}/{len(stn)} gauges, {time.time() - t00:.0f} s', flush=True)
if args.only_tide: print('tides cached in data/rev1/tide/'); sys.exit(0)
C = {k: np.array(v) for k, v in CY.items()}; np.savez_compressed(f'{O}/skew_surge_cycles.npz', stn=np.array(stn), **C)
print('check (stored surge against water level - tide - 30-day mean, cm; median and 95th percentile of the absolute difference): ' + '; '.join(f'{n.split("-")[0]} {a:.3f}/{b:.3f}' for n, a, b in chk))
BINS = [('1-12 h', 1, 12), ('13-24 h', 13, 24), ('25-36 h', 25, 36), ('37-48 h', 37, 48), ('all leads', 1, 48)]; pg = []
for gi, n in enumerate(stn):
    m = C['g'] == gi
    if m.sum() < 200 or float(sa.loc[n, 'tidal_range_m']) < args.min_range: continue
    sl = slice(off[gi], off[gi + 1]); r = dict(stn=n, cycles=int(m.sum()), tidal_range_m=float(sa.loc[n, 'tidal_range_m'])); top = C['obs'][m] >= np.percentile(C['obs'][m], 99)
    for lab, a, b in BINS:
        mm = m & (C['lead'] >= a) & (C['lead'] <= b); r[f'skew_model|{lab}'] = float(np.sqrt(np.mean((C['fc'][mm] - C['obs'][mm]) ** 2))); r[f'skew_pers|{lab}'] = float(np.sqrt(np.mean((C['pers'][mm] - C['obs'][mm]) ** 2)))
        e = D['pred'][sl][:, a - 1:b] - D['tru'][sl][:, a - 1:b]; ep = D['pers'][sl][:, None] - D['tru'][sl][:, a - 1:b]; r[f'hourly_model|{lab}'] = float(np.sqrt(np.mean(e ** 2))); r[f'hourly_pers|{lab}'] = float(np.sqrt(np.mean(ep ** 2)))
    o, f_, p_, q_ = C['obs'][m][top], C['fc'][m][top], C['pers'][m][top], C['q99'][m][top]; r.update(top_cycles=int(top.sum()), top_obs_cm=float(o.mean()), top_capture=float(f_.sum() / o.sum()), top_capture_pers=float(p_.sum() / o.sum()), top_q99_covers_pct=float(100 * (q_ >= o).mean()), top_model=float(np.sqrt(np.mean((f_ - o) ** 2))), top_pers=float(np.sqrt(np.mean((p_ - o) ** 2))), bias_cm=float((C['fc'][m] - C['obs'][m]).mean()))
    pg.append(r)
P = pd.DataFrame(pg).set_index('stn'); P.to_csv(f'{O}/skew_surge_per_gauge.csv'); reg = np.array([region(n) for n in P.index]); keys = sorted(set(reg)); blocks = [np.where(reg == k)[0] for k in keys]; rng = np.random.default_rng(0); PICK = [np.concatenate([blocks[j] for j in rng.choice(len(keys), len(keys), replace=True)]) for _ in range(B)]
def sk(a, b):
    a, b = P[a].values, P[b].values; v = [100 * (1 - a[i].mean() / b[i].mean()) for i in PICK]; lo, hi = np.percentile(v, [2.5, 97.5]); return round(100 * (1 - a.mean() / b.mean()), 2), round(lo, 2), round(hi, 2)
out = []
for lab, a, b in BINS:
    s1, lo1, hi1 = sk(f'skew_model|{lab}', f'skew_pers|{lab}'); s2, lo2, hi2 = sk(f'hourly_model|{lab}', f'hourly_pers|{lab}'); dv = [100 * (1 - P[f'skew_model|{lab}'].values[i].mean() / P[f'skew_pers|{lab}'].values[i].mean()) - 100 * (1 - P[f'hourly_model|{lab}'].values[i].mean() / P[f'hourly_pers|{lab}'].values[i].mean()) for i in PICK]; dlo, dhi = np.percentile(dv, [2.5, 97.5])
    out.append(dict(row=lab, gauges=len(P), rmse_skew_model_cm=round(float(P[f'skew_model|{lab}'].mean()), 3), rmse_skew_persistence_cm=round(float(P[f'skew_pers|{lab}'].mean()), 3), skew_skill=s1, skew_lo=lo1, skew_hi=hi1, hourly_skill=s2, hourly_lo=lo2, hourly_hi=hi2, skew_minus_hourly=round(s1 - s2, 2), diff_lo=round(dlo, 2), diff_hi=round(dhi, 2), gauges_skew_model_lower=int((P[f'skew_model|{lab}'] < P[f'skew_pers|{lab}']).sum())))
s3, lo3, hi3 = sk('top_model', 'top_pers'); out.append(dict(row='largest 1% of observed skew surges at each gauge', gauges=len(P), rmse_skew_model_cm=round(float(P.top_model.mean()), 3), rmse_skew_persistence_cm=round(float(P.top_pers.mean()), 3), skew_skill=s3, skew_lo=lo3, skew_hi=hi3, gauges_skew_model_lower=int((P.top_model < P.top_pers).sum())))
S = pd.DataFrame(out); S.to_csv(f'{O}/skew_surge.csv', index=False); pd.set_option('display.width', 280); pd.set_option('display.max_columns', 40)
print(f"\n{len(P)} gauges with a tidal range of {args.min_range} m or more, {int(P.cycles.sum()):,} tidal cycles (of {len(C['g']):,} at all gauges); mean bias of the forecast skew surge {P.bias_cm.mean():+.2f} cm"); print(S.to_string(index=False))
TO = {k: [] for k in ('o', 'f', 'p', 'q')}                    # the largest 1% of observed skew surges at each scored gauge, pooled over cycles (ratio of sums, as the manuscript's peak capture)
for gi, n in enumerate(stn):
    if n not in P.index: continue
    m = C['g'] == gi; top = C['obs'][m] >= np.percentile(C['obs'][m], 99); TO['o'] += list(C['obs'][m][top]); TO['f'] += list(C['fc'][m][top]); TO['p'] += list(C['pers'][m][top]); TO['q'] += list(C['q99'][m][top])
TO = {k: np.array(v) for k, v in TO.items()}
print(f"largest 1% of skew surges ({len(TO['o']):,} cycles, pooled): mean observed {TO['o'].mean():.1f} cm; forecast / observed {TO['f'].sum() / TO['o'].sum():.2f} (persistence {TO['p'].sum() / TO['o'].sum():.2f}); the q99 envelope reaches the observed skew surge in {100 * (TO['q'] >= TO['o']).mean():.0f}% of them")
print('\nwrote outputs/rev1/skew_surge.csv, skew_surge_per_gauge.csv, skew_surge_cycles.npz')
