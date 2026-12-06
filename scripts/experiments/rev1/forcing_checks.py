"""Two checks of the weather input, from finished evaluations.

1. Ocean cell. The submitted model evaluated with the forcing of the nearest ocean cell at the test gauges
   (scripts/experiments/rev1/eval_full_seacells.py, dump outputs/rev1/dump_S0_seacells.npz) against the canonical evaluation with the
   default cells (outputs/rev1/dump_S0.npz), on the windows both hold (matched by gauge and issue hour). Also: how many gauges have another ocean cell, and how the wind differs.
2. Product change in 2017. The canonical evaluation restricted to windows before 2017 (tag lstmq_rev1_S0_pre2017) and from
   2017 on (tag lstmq_rev1_S0_from2017), paired on the gauges that have both; and how the reanalysis wind at the gauges
   changes across 2017, against the change between the two preceding five-year periods (outputs/rev1/forcing_2017_change.csv).
Skill = 100 * (1 - mean gauge RMSE / mean gauge persistence RMSE). Intervals: region-block bootstrap (11 ocean regions,
4,000 redraws, seed 0), as scripts/experiments/rev1/rev1_summary.py.
Usage: python3 scripts/experiments/rev1/forcing_checks.py
Output: outputs/rev1/forcing_checks.csv, forcing_checks_per_gauge.csv, and outputs/rev1/figures/rev1_forcing_checks.png/.pdf
"""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..'))
import sys, os, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ROOT = _ROOT; O = f'{ROOT}/outputs/rev1'; sys.path.insert(0, f'{ROOT}/scripts/figures'); from pubstyle import apply, save_pub, PAL, W2, MM, panel_label
B = 4000; sa = pd.read_csv(f'{ROOT}/catalog/static_attributes.csv').set_index('name')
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
rd = lambda tag: pd.read_csv(f'{ROOT}/outputs/eval_full_{tag}_cont.csv').set_index('stn')
def boot(j, stat):
    reg = np.array([region(n) for n in j.index]); keys = sorted(set(reg)); blocks = [np.where(reg == k)[0] for k in keys]; rng = np.random.default_rng(0)
    v = [stat(j.iloc[np.concatenate([blocks[i] for i in rng.choice(len(keys), len(keys), replace=True)])]) for _ in range(B)]; lo, hi = np.nanpercentile(v, [2.5, 97.5]); return stat(j), lo, hi
LEADS = [('4 h', 'r4', 'p4'), ('8 h', 'r8', 'p8'), ('12 h', 'r12', 'p12'), ('24 h', 'r24', 'p24'), ('48 h', 'r48', 'p48'), ('all leads', 'rmse_p', 'prmse_p'), ('storm windows, 8 h', 's8_m', 's8_p'), ('storm windows, 24 h', 's24_m', 's24_p')]
def pair(tagA, tagB, labA, labB, sub=None, check=''):
    a, b = rd(tagA), rd(tagB); j = a.join(b, rsuffix='_b', how='inner'); j = j if sub is None else j.loc[[n for n in j.index if n in sub]]; rows = []
    for lab, m, p in LEADS:
        d = j.dropna(subset=[m, m + '_b']); sk = lambda x, m=m, p=p: 100 * (1 - x[m].mean() / x[p].mean()); skb = lambda x, m=m, p=p: 100 * (1 - x[m + '_b'].mean() / x[p + '_b'].mean())
        s, lo, hi = boot(d, lambda x: sk(x) - skb(x)); rr, rlo, rhi = boot(d, lambda x, m=m: 100 * (1 - x[m].mean() / x[m + '_b'].mean()))
        rows.append(dict(check=check, row=lab, gauges=len(d), **{f'skill_{labA}': round(sk(d), 2), f'skill_{labB}': round(skb(d), 2)}, skill_difference_points=round(s, 2), lo=round(lo, 2), hi=round(hi, 2), rmse_A_cm=round(float(d[m].mean()), 3), rmse_B_cm=round(float(d[m + '_b'].mean()), 3),
                         rmse_lower_in_A_pct=round(rr, 2), rmse_lo=round(rlo, 2), rmse_hi=round(rhi, 2), gauges_A_lower_rmse=int((d[m] < d[m + '_b']).sum()), windows_A=int(d.nwin.sum()), windows_B=int(d.nwin_b.sum())))
    return pd.DataFrame(rows), j
SR = pd.read_csv(f'{O}/seacell_forcing_ratio.csv').set_index('stn'); moved = list(SR.index[SR.sea_file])
# ocean cell against default cell on IDENTICAL windows: the two per-window dumps are matched by gauge and issue hour
# (the ocean-cell files have fewer missing hours, so that evaluation holds more windows at some gauges)
DA = dict(np.load(f'{O}/dump_S0_seacells.npz')); DB = dict(np.load(f'{O}/dump_S0.npz')); oa = np.r_[0, np.cumsum(DA['n'])]; ob = np.r_[0, np.cumsum(DB['n'])]; ia = {str(n): k for k, n in enumerate(DA['stn'])}; rows = []; UNP = []
for kb, n in enumerate(DB['stn']):
    n = str(n); ka = ia[n]; sa_ = slice(oa[ka], oa[ka + 1]); sb_ = slice(ob[kb], ob[kb + 1]); common, xa, xb = np.intersect1d(DA['issue'][sa_], DB['issue'][sb_], return_indices=True)
    if len(common) < 0.98 * DB['n'][kb]: UNP.append(n); continue          # the ocean-cell file has other missing hours: windows fall on other hours and cannot be matched
    tru = DB['tru'][sb_][xb]; assert np.abs(DA['tru'][sa_][xa] - tru).max() < 1e-3; ea = DA['pred'][sa_][xa] - tru; eb = DB['pred'][sb_][xb] - tru; ep = DB['pers'][sb_][xb][:, None] - tru; st = tru.max(1) >= DB['thr999'][kb]
    r = dict(stn=n, nwin=len(common), nwin_b=len(common), windows_default=int(DB['n'][kb]), windows_ocean=int(DA['n'][ka]), rmse_p=float(np.sqrt((ea ** 2).mean())), rmse_p_b=float(np.sqrt((eb ** 2).mean())), prmse_p=float(np.sqrt((ep ** 2).mean())), n_storm=int(st.sum()))
    for L in (4, 8, 12, 24, 48): r[f'r{L}'] = float(np.sqrt((ea[:, L - 1] ** 2).mean())); r[f'r{L}_b'] = float(np.sqrt((eb[:, L - 1] ** 2).mean())); r[f'p{L}'] = float(np.sqrt((ep[:, L - 1] ** 2).mean()))
    for L in (8, 24): r[f's{L}_m'] = float(np.sqrt((ea[st][:, L - 1] ** 2).mean())) if st.any() else np.nan; r[f's{L}_m_b'] = float(np.sqrt((eb[st][:, L - 1] ** 2).mean())) if st.any() else np.nan; r[f's{L}_p'] = float(np.sqrt((ep[st][:, L - 1] ** 2).mean())) if st.any() else np.nan
    rows.append(r)
J1 = pd.DataFrame(rows).set_index('stn')
for c in ['prmse_p', 'p4', 'p8', 'p12', 'p24', 'p48', 's8_p', 's24_p']: J1[c + '_b'] = J1[c]
def pair_df(j, check):
    rows = []
    for lab, m, p in LEADS:
        d = j.dropna(subset=[m, m + '_b']); sk = lambda x, m=m, p=p: 100 * (1 - x[m].mean() / x[p].mean()); skb = lambda x, m=m, p=p: 100 * (1 - x[m + '_b'].mean() / x[p + '_b'].mean())
        s, lo, hi = boot(d, lambda x: sk(x) - skb(x)); rr, rlo, rhi = boot(d, lambda x, m=m: 100 * (1 - x[m].mean() / x[m + '_b'].mean()))
        rows.append(dict(check=check, row=lab, gauges=len(d), skill_A=round(sk(d), 2), skill_B=round(skb(d), 2), skill_difference_points=round(s, 2), lo=round(lo, 2), hi=round(hi, 2), rmse_A_cm=round(float(d[m].mean()), 3), rmse_B_cm=round(float(d[m + '_b'].mean()), 3),
                         rmse_lower_in_A_pct=round(rr, 2), rmse_lo=round(rlo, 2), rmse_hi=round(rhi, 2), gauges_A_lower_rmse=int((d[m] < d[m + '_b']).sum()), windows_A=int(d.nwin.sum()), windows_B=int(d.nwin_b.sum())))
    return pd.DataFrame(rows)
strong = list(SR.index[SR.speed_ratio_sea_over_default > 1.25])
T1 = pair_df(J1, f'ocean cell (A) against default cell (B), the {len(J1)} gauges with identical windows'); mv = [n for n in J1.index if n in moved]; T1b = pair_df(J1.loc[mv], f'ocean cell (A) against default cell (B), the {len(mv)} of them with another ocean cell'); sg = [n for n in J1.index if n in strong]; T1c = pair_df(J1.loc[sg], f'ocean cell (A) against default cell (B), the {len(sg)} of them whose ocean-cell wind is more than 1.25 times the default')
ua, ub = rd('lstmq_rev1_S0_seacells').loc[UNP], rd('lstmq_rev1_S0').loc[UNP]; T1u = pd.DataFrame([dict(check=f'NOT paired: the {len(UNP)} gauges whose ocean-cell file has other missing hours, each evaluation on its own windows', row=lab, gauges=len(UNP), skill_A=round(100 * (1 - ua[m].mean() / ua[p].mean()), 2), skill_B=round(100 * (1 - ub[m].mean() / ub[p].mean()), 2), windows_A=int(ua.nwin.sum()), windows_B=int(ub.nwin.sum())) for lab, m, p in LEADS[:6]])
T2, J2 = pair('lstmq_rev1_S0_from2017', 'lstmq_rev1_S0_pre2017', 'A', 'B', check='windows from 2017 on (A) against windows before 2017 (B), gauges with both')
ALL = pd.concat([T1, T1b, T1c, T1u, T2]); ALL.to_csv(f'{O}/forcing_checks.csv', index=False)
J1 = J1.join(SR); J1['sea_file'] = J1.sea_file.astype(bool); J1['d_skill_all'] = 100 * (1 - J1.rmse_p / J1.prmse_p) - 100 * (1 - J1.rmse_p_b / J1.prmse_p_b); J1['d_skill_8'] = 100 * (1 - J1.r8 / J1.p8) - 100 * (1 - J1.r8_b / J1.p8_b)
F17 = pd.read_csv(f'{O}/forcing_2017_change.csv').set_index('stn'); J2 = J2.join(F17); J2['skill_from2017'] = 100 * (1 - J2.rmse_p / J2.prmse_p); J2['skill_pre2017'] = 100 * (1 - J2.rmse_p_b / J2.prmse_p_b)
J1[['nwin', 'windows_default', 'windows_ocean', 'moved_km', 'speed_ratio_sea_over_default', 'corr_speed', 'd_skill_8', 'd_skill_all']].join(J2[['nwin', 'nwin_b', 'skill_pre2017', 'skill_from2017', 'mean_ratio_2017on', 'sd_ratio_2017on']], rsuffix='_2017', how='left').round(3).to_csv(f'{O}/forcing_checks_per_gauge.csv')
pd.set_option('display.width', 280); pd.set_option('display.max_columns', 40); pd.set_option('display.max_rows', 200)
for chk, d in ALL.groupby('check', sort=False): print('\n' + chk); print(d.drop(columns='check').to_string(index=False))
q = SR.speed_ratio_sea_over_default[SR.sea_file]; print(f"\nocean cell differs from the default cell at {int(SR.sea_file.sum())} of {len(SR)} test gauges (median shift {SR.moved_km[SR.sea_file].median():.1f} km); ocean-cell wind speed over default-cell wind speed: median {q.median():.2f}, above 1.25 at {int((q > 1.25).sum())} gauges")
print(f"correlation across gauges between the change in all-lead skill and the wind-speed ratio: {np.corrcoef(J1.d_skill_all[J1.sea_file], J1.speed_ratio_sea_over_default[J1.sea_file])[0, 1]:.2f}; gauges with a gain above 1 point: {int((J1.d_skill_all > 1).sum())}, with a loss above 1 point: {int((J1.d_skill_all < -1).sum())}")
d = J2.dropna(subset=['mean_ratio_2017on']); print(f"2017: {len(J2)} gauges have windows in both periods; reanalysis wind speed 2017-2021 over 2012-2016 (gauges with enough forcing: {len(F17)}): median {F17.mean_ratio_2017on.median():.2f}, outside 0.9-1.1 at {int(((F17.mean_ratio_2017on < 0.9) | (F17.mean_ratio_2017on > 1.1)).sum())}; the same ratio for 2012-2016 over 2007-2011: outside 0.9-1.1 at {int(((F17.mean_ratio_ref < 0.9) | (F17.mean_ratio_ref > 1.1)).sum())}")
if len(d) > 5: print(f"   across {len(d)} gauges, correlation between (skill from 2017 minus skill before) and |log wind ratio|: {np.corrcoef(d.skill_from2017 - d.skill_pre2017, np.abs(np.log(d.mean_ratio_2017on)))[0, 1]:.2f}")
# figure
apply(); fig, axs = plt.subplots(1, 4, figsize=(W2, 58 * MM), gridspec_kw=dict(wspace=0.55))
ax = axs[0]; m = J1[J1.sea_file]; ax.scatter(m.speed_ratio_sea_over_default, m.d_skill_all, s=9, color=PAL['blue'], alpha=0.7, lw=0); ax.axhline(0, color='k', lw=0.5, ls=(0, (3, 2))); ax.axvline(1, color='k', lw=0.5, ls=(0, (3, 2)))
ax.set_xlabel('Ocean-cell wind speed /\ndefault-cell wind speed'); ax.set_ylabel('Skill with the ocean cell minus\nskill with the default cell (points)'); ax.set_title(f'Ocean cell, {len(m)} gauges', fontsize=7.5); ax.text(0.97, 0.05, 'identical windows', transform=ax.transAxes, ha='right', fontsize=6, color='0.35'); panel_label(ax, 'a', dx=-0.42, dy=1.14)
ax = axs[1]; t = T1b.set_index('row').loc[['4 h', '8 h', '12 h', '24 h', '48 h', 'all leads']]; xb = np.arange(len(t)); ax.bar(xb - 0.2, t.skill_B, 0.4, color=PAL['grey'], label='Default cell'); ax.bar(xb + 0.2, t.skill_A, 0.4, color=PAL['blue'], label='Ocean cell')
ax.set_xticks(xb); ax.set_xticklabels(['4', '8', '12', '24', '48', 'all'], fontsize=6.3); ax.set_xlabel('Lead time (h)'); ax.set_ylabel('Skill over persistence (%)'); ax.set_title('Skill by lead', fontsize=7.5); ax.legend(loc='upper left', fontsize=5.8, handlelength=1.0); ax.set_ylim(0, max(t.skill_A.max(), t.skill_B.max()) * 1.32); panel_label(ax, 'b', dx=-0.34, dy=1.14)
ax = axs[2]; bins = np.linspace(0.3, 1.7, 29); ax.hist(F17.mean_ratio_ref, bins=bins, color=PAL['grey'], alpha=0.8, lw=0, label='2012-16 / 2007-11'); ax.hist(F17.mean_ratio_2017on, bins=bins, histtype='step', color=PAL['verm'], lw=1.1, label='2017-21 / 2012-16')
ax.set_xlabel('Ratio of mean wind speed\nbetween five-year periods'); ax.set_ylabel('Gauges'); ax.set_title(f'Reanalysis wind, {len(F17)} gauges', fontsize=7.5); ax.legend(loc='upper left', fontsize=5.8, handlelength=1.0); panel_label(ax, 'c', dx=-0.30, dy=1.14)
ax = axs[3]; lim = [min(J2.skill_pre2017.min(), J2.skill_from2017.min()) - 3, max(J2.skill_pre2017.max(), J2.skill_from2017.max()) + 3]; ax.plot(lim, lim, color='k', lw=0.5, ls=(0, (3, 2))); ax.scatter(J2.skill_pre2017, J2.skill_from2017, s=9, color=PAL['blue'], alpha=0.7, lw=0)
ax.set_xlim(lim); ax.set_ylim(lim); ax.set_xlabel('Skill before 2017 (%)'); ax.set_ylabel('Skill from 2017 on (%)'); ax.set_title(f'All leads, {len(J2)} gauges', fontsize=7.5); panel_label(ax, 'd', dx=-0.34, dy=1.14)
os.makedirs(f'{O}/figures', exist_ok=True); save_pub(fig, f'{O}/figures/rev1_forcing_checks', dpi=400); print(f'\nwrote outputs/rev1/forcing_checks.csv, forcing_checks_per_gauge.csv and outputs/rev1/figures/rev1_forcing_checks.png')
