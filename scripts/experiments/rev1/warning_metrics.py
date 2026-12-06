"""Warning-oriented scores of the submitted model on the canonical evaluation windows (Supplementary Table 12).

Everything is computed from the per-window dump of scripts/eval_full.py (84 test gauges, continuous windows, 48 hourly
leads: point forecast, q90, q99, truth, persistence). Thresholds are each gauge's 99th and 99.9th percentile of its hourly
surge record (as in the manuscript).

1. Detection. Event = observed surge at or above the threshold; warning = forecast at or above the threshold.
   Scored at single leads (the same hour) and in lead bins (any hour of the bin), for the point forecast and the q90 and
   q99 forecasts. Counts are summed over gauges:
   POD = hits / (hits + misses), FAR = false alarms / (hits + false alarms), CSI = hits / (hits + misses + false alarms).
2. Exceedance probability. The model gives two quantiles, so the forecast probability of exceeding a threshold T is known
   in three classes: below 1% (T above q99), 1 to 10% (T between q90 and q99), 10% or more (T at or below q90). The
   observed frequency in each class is reported.
3. Pinball score by lead for q90 and q99 against (a) the gauge's climatological quantile and (b) persistence plus the
   gauge's quantile of the L-hour change; (b) is fitted on the evaluation windows themselves, which favours it.
4. Peak timing and peak magnitude, separately, in the windows whose true 48-h maximum reaches the 99.9th percentile:
   timing error = lead of the forecast maximum minus lead of the true maximum; magnitude at the true peak hour (the
   manuscript's peak capture, which mixes both) and maximum against maximum (magnitude alone); the same for q99.
Intervals: region-block bootstrap (11 ocean regions, 4,000 redraws, seed 0).
Usage: python3 scripts/experiments/rev1/warning_metrics.py [--dumps S0]
Output: outputs/rev1/warning_detection.csv, warning_reliability3.csv, warning_pinball_by_lead.csv, warning_peak_timing.csv
"""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..'))
import sys, os, argparse, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
ROOT = _ROOT; O = f'{ROOT}/outputs/rev1'; sys.path.insert(0, f'{ROOT}/src'); H = 48; B = 4000
from data.dataset_v0 import load_station
ap = argparse.ArgumentParser(); ap.add_argument('--dumps', nargs='+', default=['S0']); args = ap.parse_args()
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
D = {k: dict(np.load(f'{O}/dump_{k}.npz')) for k in args.dumps}; d0 = D[args.dumps[0]]; stn = [str(s) for s in d0['stn']]; off = np.r_[0, np.cumsum(d0['n'])]; G = len(stn)      # dict(): read every array once (an NpzFile decompresses on each access)
for k in args.dumps[1:]: assert (D[k]['issue'] == d0['issue']).all()
reg = np.array([region(n) for n in stn]); keys = sorted(set(reg)); blocks = [np.where(reg == k)[0] for k in keys]; rng = np.random.default_rng(0); PICK = [np.concatenate([blocks[j] for j in rng.choice(len(keys), len(keys), replace=True)]) for _ in range(B)]
THR = {'p99': d0['thr99'], 'p99.9': d0['thr999']}; LEX = [4, 8, 12, 24, 36, 48]; BINS = [(1, 6), (7, 12), (13, 24), (25, 48)]; ROWS = [f'{L} h' for L in LEX] + [f'{a}-{b} h' for a, b in BINS]
def slab(x, row):                                          # value used for a single lead, or the maximum over a lead bin
    if row.endswith(' h') and '-' not in row: return x[:, int(row[:-2]) - 1]
    a, b = map(int, row[:-2].split('-')); return x[:, a - 1:b].max(1)
def fc(dump, kind, sl):
    if kind == 'point': return D[dump]['pred'][sl]
    if kind in ('q90', 'q99'): return D[dump][kind][sl]
KINDS = ['point', 'q90', 'q99']
def detection(dump, kinds):
    C = {}                                                 # (kind, thr, row) -> (G, 3) hits, false alarms, misses
    for gi in range(G):
        sl = slice(off[gi], off[gi + 1]); tru = D[dump]['tru'][sl]
        for kind in kinds:
            f = fc(dump, kind, sl)
            for tk, tv in THR.items():
                for row in ROWS:
                    o = slab(tru, row) >= tv[gi]; w = slab(f, row) >= tv[gi]; C.setdefault((kind, tk, row), np.zeros((G, 3)))[gi] = [(o & w).sum(), (~o & w).sum(), (o & ~w).sum()]
    return C
def scores(c):
    a, b, m = c.sum(0); return (a / max(a + m, 1), b / max(a + b, 1) if (a + b) else np.nan, a / max(a + b + m, 1), (a + b) / max(a + m, 1))
C = detection(args.dumps[0], KINDS); rows = []
for (kind, tk, row), c in C.items():
    pod, far, csi, bias = scores(c); bs = np.array([scores(c[i]) for i in PICK]); lo, hi = np.nanpercentile(bs, [2.5, 97.5], axis=0)
    rows.append(dict(threshold=tk, row=row, forecast=kind, events=int(c[:, 0].sum() + c[:, 2].sum()), warnings=int(c[:, 0].sum() + c[:, 1].sum()), hits=int(c[:, 0].sum()), POD=round(pod, 3), POD_lo=round(lo[0], 3), POD_hi=round(hi[0], 3),
                     FAR=round(far, 3), FAR_lo=round(lo[1], 3), FAR_hi=round(hi[1], 3), CSI=round(csi, 3), CSI_lo=round(lo[2], 3), CSI_hi=round(hi[2], 3), frequency_bias=round(bias, 2)))
DET = pd.DataFrame(rows); DET['o'] = DET.row.map({r: i for i, r in enumerate(ROWS)}); DET = DET.sort_values(['threshold', 'o', 'forecast']).drop(columns='o'); DET.to_csv(f'{O}/warning_detection.csv', index=False)
# 2. exceedance probability
LB = [4, 8, 12, 24, 48]; rel3 = []; dmp = args.dumps[0]
for tk, tv in THR.items():
    for L in LB:
        n3 = np.zeros((G, 3)); e3 = np.zeros((G, 3))
        for gi in range(G):
            sl = slice(off[gi], off[gi + 1]); y = D[dmp]['tru'][sl][:, L - 1]; q90 = D[dmp]['q90'][sl][:, L - 1].astype('float64'); q99 = D[dmp]['q99'][sl][:, L - 1].astype('float64'); T = float(tv[gi]); o = y >= T
            lo_, hi_ = np.minimum(q90, q99), np.maximum(q90, q99); cls = np.where(T > hi_, 0, np.where(T > lo_, 1, 2))
            for c in range(3): n3[gi, c] = (cls == c).sum(); e3[gi, c] = (o & (cls == c)).sum()
        for c, lab in enumerate(['below 1%', '1 to 10%', '10% or more']):
            fr = [e3[i, c].sum() / max(n3[i, c].sum(), 1) for i in PICK]; lo, hi = np.percentile(fr, [2.5, 97.5]); rel3.append(dict(threshold=tk, lead_h=L, forecast_class=lab, cases=int(n3[:, c].sum()), share_of_cases=round(n3[:, c].sum() / n3.sum(), 4), exceedances=int(e3[:, c].sum()), observed_frequency=round(e3[:, c].sum() / max(n3[:, c].sum(), 1), 4), lo=round(lo, 4), hi=round(hi, 4), share_of_all_exceedances=round(e3[:, c].sum() / max(e3.sum(), 1), 3)))
REL3 = pd.DataFrame(rel3); REL3.to_csv(f'{O}/warning_reliability3.csv', index=False)
# 3. pinball by lead
def pin(y, q, tau): u = y - q; return np.maximum(tau * u, (tau - 1) * u).mean(0)
PB = {k: np.zeros((G, H)) for k in ('m90', 'c90', 'p90', 'm99', 'c99', 'p99')}
for gi, n in enumerate(stn):
    sl = slice(off[gi], off[gi + 1]); y = d0['tru'][sl].astype('float64'); pers = d0['pers'][sl].astype('float64')[:, None]; a = load_station(n); rec = a[:, 0].astype('float64') * 100
    for tau, key in ((0.90, '90'), (0.99, '99')):
        PB['m' + key][gi] = pin(y, d0['q' + key][sl], tau); PB['c' + key][gi] = pin(y, np.quantile(rec, tau), tau); PB['p' + key][gi] = pin(y, pers + np.quantile(y - pers, tau, axis=0)[None, :], tau)
rows = []
for L in range(1, H + 1):
    r = dict(lead_h=L)
    for key in ('90', '99'):
        m_, c_, p_ = PB['m' + key][:, L - 1], PB['c' + key][:, L - 1], PB['p' + key][:, L - 1]; r.update({f'pinball_q{key}_model_cm': round(m_.mean(), 4), f'pinball_q{key}_climatology_cm': round(c_.mean(), 4), f'pinball_q{key}_persistence_cm': round(p_.mean(), 4),
                  f'skill_q{key}_vs_climatology': round(100 * (1 - m_.mean() / c_.mean()), 2), f'skill_q{key}_vs_persistence': round(100 * (1 - m_.mean() / p_.mean()), 2), f'gauges_q{key}_below_climatology': int((m_ < c_).sum()), f'gauges_q{key}_below_persistence': int((m_ < p_).sum())})
        if L in (4, 8, 12, 24, 48):
            for nm, b_ in (('climatology', c_), ('persistence', p_)): v = [100 * (1 - m_[i].mean() / b_[i].mean()) for i in PICK]; lo, hi = np.percentile(v, [2.5, 97.5]); r.update({f'skill_q{key}_vs_{nm}_lo': round(lo, 2), f'skill_q{key}_vs_{nm}_hi': round(hi, 2)})
    rows.append(r)
PIN = pd.DataFrame(rows); PIN.to_csv(f'{O}/warning_pinball_by_lead.csv', index=False)
# 4. peak timing and magnitude in the windows whose true maximum reaches the 99.9th percentile
def peaks(dump):
    rows = []
    for gi, n in enumerate(stn):
        sl = slice(off[gi], off[gi + 1]); tru = D[dump]['tru'][sl]; st = tru.max(1) >= d0['thr999'][gi]
        if not st.any(): continue
        t_, p_, q_ = tru[st], D[dump]['pred'][sl][st], D[dump]['q99'][sl][st]; it = t_.argmax(1); ar = np.arange(len(it))
        for j in range(len(it)):
            rows.append(dict(stn=n, gi=gi, issue=int(d0['issue'][sl][st][j]), true_peak_lead=int(it[j] + 1), true_peak_cm=float(t_[j, it[j]]), point_at_true_peak=float(p_[j, it[j]]), point_max=float(p_[j].max()), point_peak_lead=int(p_[j].argmax() + 1),
                             q99_at_true_peak=float(q_[j, it[j]]), q99_max=float(q_[j].max()), q99_peak_lead=int(q_[j].argmax() + 1), persistence=float(D[dump]['pers'][sl][st][j])))
    return pd.DataFrame(rows)
PK = peaks(args.dumps[0])
def peak_stats(P, mask, label):
    d = P[mask]; r = dict(windows=label, n=len(d), gauges=d.stn.nunique())
    if not len(d): return r
    for k, nm in (('point', 'point'), ('q99', 'q99')):
        e = d[f'{k}_peak_lead'] - d.true_peak_lead; r.update({f'{nm}: median timing error (h)': float(e.median()), f'{nm}: mean absolute timing error (h)': round(float(e.abs().mean()), 1), f'{nm}: within 3 h (%)': round(100 * float((e.abs() <= 3).mean()), 1), f'{nm}: within 6 h (%)': round(100 * float((e.abs() <= 6).mean()), 1),
                  f'{nm}: early by more than 6 h (%)': round(100 * float((e < -6).mean()), 1), f'{nm}: late by more than 6 h (%)': round(100 * float((e > 6).mean()), 1), f'{nm}: height at the true peak hour / true peak': round(float(d[f'{k}_at_true_peak'].sum() / d.true_peak_cm.sum()), 3), f'{nm}: maximum / true peak': round(float(d[f'{k}_max'].sum() / d.true_peak_cm.sum()), 3)})
    r['q99 at the true peak hour covers the peak (%)'] = round(100 * float((d.q99_at_true_peak >= d.true_peak_cm).mean()), 1); r['q99 maximum covers the peak (%)'] = round(100 * float((d.q99_max >= d.true_peak_cm).mean()), 1)
    r['point maximum within 10% below the peak or above (%)'] = round(100 * float((d.point_max >= 0.9 * d.true_peak_cm).mean()), 1); r['persistence / true peak'] = round(float(d.persistence.sum() / d.true_peak_cm.sum()), 3); return r
SEL = [('all', np.ones(len(PK), bool)), ('true peak inside the window (leads 2 to 47)', PK.true_peak_lead.between(2, 47).values)] + [(f'true peak at {a}-{b} h', PK.true_peak_lead.between(a, b).values) for a, b in BINS]
PT = pd.DataFrame([peak_stats(PK, m, lab) for lab, m in SEL]); PT.to_csv(f'{O}/warning_peak_timing.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40); pd.set_option('display.max_rows', 400)
print(f'{G} gauges, {int(d0["n"].sum()):,} windows; model = {args.dumps[0]}\n\n1. DETECTION (counts summed over gauges)'); print(DET[DET.row.isin(['8 h', '24 h', '48 h', '1-6 h', '7-12 h', '13-24 h', '25-48 h'])].to_string(index=False))
print('\n2. EXCEEDANCE PROBABILITY, three classes from the two quantiles'); print(REL3.to_string(index=False))
print('\n3. PINBALL by lead'); print(PIN[PIN.lead_h.isin([1, 4, 8, 12, 24, 36, 48])].T.to_string(header=False))
print('\n4. PEAK TIMING AND MAGNITUDE'); print(PT.T.to_string(header=False))
print(f'\nwrote outputs/rev1/warning_detection.csv, warning_reliability3.csv, warning_pinball_by_lead.csv, warning_peak_timing.csv')
