"""The five-member GEFS reforecast ensemble as a representation of forcing uncertainty.

Reads outputs/rev1/gefs_ensemble_windows.npz (scripts/experiments/rev1/gefs_ensemble.py): 00 UTC cycles of 2017, the model run once
per member (control c00 and perturbed p01-p04), with the forcing as archived (gefs) and mapped onto the reanalysis (gcal).
  point forecast   the control run, each member, and the mean of the five forecasts
  spread           s.d. of the five point forecasts against the RMSE of their mean
  99% envelope     control q99        q99 of the control run (the manuscript's envelope; no forcing uncertainty in it)
                   mean q99           mean of the five q99
                   mixture            99% quantile of the equal-weight mixture of the five forecast distributions, each built
                                      from its point forecast (taken as the median), q90 and q99 with the standard-normal
                                      score linear in height between and beyond the anchors (the 'three anchors' filling
                                      of scripts/experiments/rev1/warning_metrics.py)
                   largest q99        largest of the five q99
                   scored by hourly coverage (nominal 99%), pinball loss at 0.99, mean height above the control q99, and the
                   share of storm windows whose true peak lies under the envelope at the peak hour
Storm window = true 48-h maximum at or above the gauge's 99.9th percentile of its whole record (99th percentile in the
second set). Skill = 100 * (1 - mean gauge RMSE / mean gauge persistence RMSE). Intervals: region-block bootstrap over
gauges (11 ocean regions, 4,000 redraws, seed 0).
Usage: python3 scripts/experiments/rev1/gefs_ensemble_stats.py
Output: outputs/rev1/gefs_ensemble_skill.csv, gefs_ensemble_spread.csv, gefs_ensemble_envelope.csv, gefs_ensemble_per_gauge.csv
"""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..'))
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from scipy.special import ndtr
ROOT = _ROOT; O = f'{ROOT}/outputs/rev1'; B = 4000; LEADS = [4, 8, 12, 24, 36, 48]; LAB = [f'{L} h' for L in LEADS] + ['all leads']; Z90, Z99 = 1.2815515655446004, 2.3263478740408408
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
Z = dict(np.load(f'{O}/gefs_ensemble_windows.npz', allow_pickle=True)); stn = [str(s) for s in Z['stn']]; G = len(stn); n = Z['n']; off = np.r_[0, np.cumsum(n)]; gid = np.repeat(np.arange(G), n)
tru = Z['tru'].astype('float64'); pers = np.repeat(Z['pers'].astype('float64')[:, None], tru.shape[1], 1); era = Z['era5'].astype('float64'); E = {'as archived': Z['gefs'].astype('float64'), 'mapped': Z['gcal'].astype('float64')}; MEMB = [str(x) for x in Z['members']]; idx = [L - 1 for L in LEADS]
reg = np.array([region(x) for x in stn]); keys = sorted(set(reg)); blocks = [np.where(reg == k)[0] for k in keys]; rng = np.random.default_rng(0); PICK = [np.concatenate([blocks[j] for j in rng.choice(len(keys), len(keys), replace=True)]) for _ in range(B)]
def pg(f):                                                # per-gauge RMSE at the leads and over all leads
    R = np.zeros((G, len(LEADS) + 1))
    for g in range(G):
        e = f[off[g]:off[g + 1]] - tru[off[g]:off[g + 1]]; R[g, :-1] = np.sqrt((e[:, idx] ** 2).mean(0)); R[g, -1] = np.sqrt((e ** 2).mean())
    return R
RP = pg(pers); sk = lambda r, i=slice(None): 100 * (1 - r[i].mean(0) / RP[i].mean(0))
def rel(a, b): d = 100 * (1 - a.mean(0) / b.mean(0)); v = np.array([100 * (1 - a[i].mean(0) / b[i].mean(0)) for i in PICK]); return d, np.percentile(v, 2.5, axis=0), np.percentile(v, 97.5, axis=0), (a < b).sum(0)
rows = []; PGR = {'stn': stn, 'region': reg, 'windows': n}; R_era = pg(era[..., 0])
for v, A in E.items():
    Rm = [pg(A[k, :, :, 0]) for k in range(len(MEMB))]; Rmean = pg(A[..., 0].mean(0)); Sm = np.stack([sk(r) for r in Rm]); d, lo, hi, nb = rel(Rmean, Rm[0]); PGR[f'rmse_all_control_{v}'] = Rm[0][:, -1]; PGR[f'rmse_all_ensemble_mean_{v}'] = Rmean[:, -1]
    for j, lab in enumerate(LAB):
        rows.append(dict(forcing=v, row=lab, skill_reanalysis=sk(R_era)[j], skill_control=Sm[0, j], skill_members_min=Sm.min(0)[j], skill_members_max=Sm.max(0)[j], skill_ensemble_mean=sk(Rmean)[j], ensemble_mean_vs_control_pct=d[j], lo=lo[j], hi=hi[j], gauges_better=f'{int(nb[j])}/{G}',
                         rmse_control_cm=Rm[0].mean(0)[j], rmse_ensemble_mean_cm=Rmean.mean(0)[j], rmse_persistence_cm=RP.mean(0)[j]))
SK = pd.DataFrame(rows).round(3); SK.to_csv(f'{O}/gefs_ensemble_skill.csv', index=False); pd.DataFrame(PGR).round(3).to_csv(f'{O}/gefs_ensemble_per_gauge.csv', index=False)
# spread against error
rows = []
for v, A in E.items():
    pt = A[..., 0]; mean = pt.mean(0); sd = pt.std(0, ddof=1); err = mean - tru
    for L in list(range(1, 49)):
        rows.append(dict(forcing=v, lead_h=L, spread_cm=float(np.sqrt((sd[:, L - 1] ** 2).mean())), rmse_ensemble_mean_cm=float(np.sqrt((err[:, L - 1] ** 2).mean())), corr_spread_abs_error=float(np.corrcoef(sd[:, L - 1], np.abs(err[:, L - 1]))[0, 1])))
SPR = pd.DataFrame(rows); SPR['spread_over_rmse'] = SPR.spread_cm / SPR.rmse_ensemble_mean_cm; SPR.round(4).to_csv(f'{O}/gefs_ensemble_spread.csv', index=False)
# envelopes
def exceed(T, pt, q90, q99):                              # the 'three anchors' filling of scripts/experiments/rev1/warning_metrics.py
    lo_, hi_ = np.minimum(q90, q99), np.maximum(q90, q99); a1 = np.maximum(lo_, pt + 1e-3); a2 = np.maximum(hi_, a1 + 1e-3); z = np.where(T <= a1, Z90 * (T - pt) / (a1 - pt), Z90 + (Z99 - Z90) * (T - a1) / (a2 - a1)); return 1 - ndtr(z)
def mixq(pt, q90, q99, p=0.01, it=40):                    # 99% quantile of the equal-weight mixture; bracketed by the smallest and largest member 99% point
    a2 = np.maximum(np.maximum(q90, q99), np.maximum(np.minimum(q90, q99), pt + 1e-3) + 1e-3); lo = a2.min(0); hi = a2.max(0)
    for _ in range(it):
        mid = 0.5 * (lo + hi); up = exceed(mid[None], pt, q90, q99).mean(0) > p; lo = np.where(up, mid, lo); hi = np.where(up, hi, mid)
    return 0.5 * (lo + hi)
pin = lambda y, q, tau=0.99: np.maximum(tau * (y - q), (tau - 1) * (y - q))
def gmean(x):                                             # per-gauge mean over windows and leads -> (G,)
    return np.array([x[off[g]:off[g + 1]].mean() for g in range(G)])
SETS = {'99.9th percentile': Z['thr999'], '99th percentile': Z['thr99']}; rows = []; bygs = {}
for sname, thr in SETS.items():
    st = tru.max(1) >= thr[gid]; ws = np.where(st)[0]; bygs[sname] = (ws, tru[ws].argmax(1), [np.where(gid[ws] == g)[0] for g in range(G)])
for v, A in E.items():
    pt, q90, q99 = A[..., 0], A[..., 1], A[..., 2]; ENV = {'control q99': q99[0], 'mean q99': q99.mean(0), 'mixture': mixq(pt, q90, q99), 'largest q99': q99.max(0), 'reanalysis q99': era[..., 2]}; PBc = gmean(pin(tru, ENV['control q99']))
    for ename, env in ENV.items():
        cov = (tru <= env).mean(0); PB = gmean(pin(tru, env)); d, lo, hi, nb = rel(PB[:, None], PBc[:, None]); r = dict(forcing=v, envelope=ename, hourly_coverage_all=float((tru <= env).mean()), **{f'hourly_coverage_{L}h': float(cov[L - 1]) for L in (8, 24, 48)},
                 pinball_cm=float(PB.mean()), pinball_vs_control_pct=float(d[0]), pinball_lo=float(lo[0]), pinball_hi=float(hi[0]), gauges_lower_pinball=f'{int(nb[0])}/{G}', mean_height_above_control_q99_cm=float((env - ENV['control q99']).mean()))
        for sname, (ws, pk, byg) in bygs.items():
            tp = tru[ws, pk]; c = env[ws, pk] >= tp; c0 = ENV['control q99'][ws, pk] >= tp; bs = []
            for i in PICK:
                w = np.concatenate([byg[g] for g in i])
                if len(w): bs.append(100 * (c[w].mean() - c0[w].mean()))
            r.update({f'storm windows ({sname})': len(ws), f'covers the peak, % ({sname})': 100 * float(c.mean()), f'minus control ({sname})': 100 * float(c.mean() - c0.mean()), f'minus control lo ({sname})': float(np.percentile(bs, 2.5)), f'minus control hi ({sname})': float(np.percentile(bs, 97.5)),
                      f'envelope / true peak ({sname})': float(env[ws, pk].sum() / tp.sum())})
        rows.append(r)
    for sname, (ws, pk, byg) in bygs.items():
        tp = tru[ws, pk]; rows.append(dict(forcing=v, envelope=f'point forecasts at the peak hour ({sname})', **{'storm windows (' + sname + ')': len(ws), 'peak capture control': float(pt[0][ws, pk].sum() / tp.sum()), 'peak capture ensemble mean': float(pt.mean(0)[ws, pk].sum() / tp.sum()),
                         'peak capture largest member': float(pt.max(0)[ws, pk].sum() / tp.sum()), 'peak capture reanalysis': float(era[ws, pk, 0].sum() / tp.sum()), 'gauges with storm windows': int(sum(len(b) > 0 for b in byg))}))
EV = pd.DataFrame(rows); EV.round(4).to_csv(f'{O}/gefs_ensemble_envelope.csv', index=False)
pd.set_option('display.width', 330); pd.set_option('display.max_columns', 60); pd.set_option('display.max_colwidth', 60)
print(f'{G} gauges, {len(tru):,} windows (00 UTC cycles of 2017), members {MEMB}\n'); print(SK.to_string(index=False)); print()
print(SPR[SPR.lead_h.isin([4, 8, 12, 24, 36, 48])].round(3).to_string(index=False)); print()
e1 = EV[~EV.envelope.str.startswith('point')]; print(e1.dropna(axis=1, how='all').T.to_string(header=False)); print(); print(EV[EV.envelope.str.startswith('point')].dropna(axis=1, how='all').T.to_string(header=False))
print('\nwrote outputs/rev1/gefs_ensemble_skill.csv, gefs_ensemble_spread.csv, gefs_ensemble_envelope.csv, gefs_ensemble_per_gauge.csv')
