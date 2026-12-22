"""Second cleaning pass for a Brazilian record: remove what independent tide gauges contradict, and isolated jumps.

N1 neighbour screen. Along this coast the day-scale surge travels north-eastward as a shelf wave, so neighbouring gauges of
   other agencies reproduce it with a fixed delay (correlation 0.85-0.94). For each neighbour the target's 25-h mean surge is
   regressed on the neighbour's, at the delay that maximises their correlation; the available predictions are averaged with
   weights 1/variance. Hours where the target departs from that prediction by more than K robust standard deviations of the
   departure (K = 5) for at least 12 consecutive hours are removed, with 12 h on either side. No weather data are used, so
   the screen cannot favour events that the forecast model finds easy.
J1 jump mask. Hours within 3 h of a one-hour change of the surge above max(25 cm, 8 robust s.d. of the gauge's own hourly
   change) are removed (instrument steps, pasted blocks, harbour oscillations; at Imbituba the 99th percentile of the hourly
   change is 13 cm; among the paper's 84 test gauges the median share of hours above 25 cm is 0.007%).
The flags are applied to the LEVEL record and the paper's pipeline is run again, so the tide fit and the 30-day baseline are
not computed from the removed hours.

Usage: python3 scripts/experiments/rev1/brazil_neighbour_screen.py <target name> <level parquet:column> <lat> <out tag> nb1=path nb2=path ...
Outputs: data/rev1/brazil/surge/<target>_<tag>.parquet, outputs/rev1/brazil/screen_<target>_<tag>.csv (removed intervals),
         one row appended to outputs/rev1/brazil/processing_qc_screened.csv
"""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..'))
import sys, os, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
ROOT = _ROOT; sys.path.insert(0, f'{ROOT}/src'); sys.path.insert(0, f'{ROOT}/scripts/rev1')
from data.clean_surge import compute_storm_surge
from brazil_clean import runs
K, MINRUN, PAD, JUMP = 5.0, 12, 12, 0.25
target, levspec, lat, tag = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]; nb = dict(a.split('=', 1) for a in sys.argv[5:])
lp_, lc = levspec.rsplit(':', 1); level = pd.read_parquet(lp_)[lc]; level = level[~level.index.duplicated()]
level = level.loc[level.first_valid_index():level.last_valid_index()]
lp = lambda x: x.rolling(25, center=True, min_periods=20).mean()

def screen(level):
    surge, qc = compute_storm_surge(level, lat=lat); s = surge; sl = lp(s); preds = []; info = []
    for k, p in nb.items():
        x = pd.read_parquet(p).surge; x = lp(x[~x.index.duplicated()]); best = (-9, 0)
        for L in range(-48, 49, 2):
            y = x.copy(); y.index = y.index - pd.Timedelta(hours=L); j = pd.concat([sl, y], axis=1, join='inner').dropna()
            if len(j) > 2000:
                c = np.corrcoef(j.iloc[:, 0], j.iloc[:, 1])[0, 1]
                if c > best[0]: best = (c, L)
        if best[0] < 0.6: continue
        y = x.copy(); y.index = y.index - pd.Timedelta(hours=best[1]); j = pd.concat([sl.rename('t'), y.rename('n')], axis=1, join='inner').dropna()
        d = j.t - j.n * np.median(j.t.abs()) / max(np.median(j.n.abs()), 1e-9)                 # first pass for a robust fit
        keep = (d - d.median()).abs() < 4 * 1.4826 * (d - d.median()).abs().median()
        a, b = np.polyfit(j.n[keep], j.t[keep], 1); e = j.t - (a * j.n + b); sig = 1.4826 * float((e - e.median()).abs().median())
        preds.append(((a * y + b).reindex(sl.index), sig)); info.append((k, best[1], round(best[0], 3), round(a, 2), round(sig * 100, 1), len(j)))
    if not preds: return s, qc, pd.Series(False, index=level.index), pd.Series(False, index=level.index), info, None
    W = pd.concat([pd.Series(1 / sg ** 2, index=p.index).where(p.notna()) for p, sg in preds], axis=1); P = pd.concat([p for p, _ in preds], axis=1)
    pred = (P * W.values).sum(axis=1, min_count=1) / W.sum(axis=1, min_count=1); psig = np.sqrt(1 / W.sum(axis=1, min_count=1))
    e = sl - pred; es = 1.4826 * float((e - e.median()).abs().median())
    bad = runs((e.abs() > K * np.maximum(es, psig.fillna(es))).fillna(False).values, MINRUN)
    n1 = pd.Series(bad, index=sl.index).rolling(2 * PAD + 1, center=True, min_periods=1).max().astype(bool)
    dd = s.diff(); thr = max(JUMP, 8 * 1.4826 * float((dd - dd.median()).abs().median()))              # at least 25 cm, and at least 8 robust s.d. of this gauge's own hourly change
    jmp = (dd.abs() > thr).fillna(False); j1 = jmp.rolling(7, center=True, min_periods=1).max().astype(bool)
    return s, qc, n1.reindex(level.index, fill_value=False), j1.reindex(level.index, fill_value=False), info, (e, es, pred)

s0, qc0, n1, j1, info, dbg = screen(level)
print(f'{target} [{tag}] neighbours used (name, delay h, correlation, slope, robust s.d. of the departure cm, overlap h):'); [print('   ', i) for i in info]
lev2 = level.mask(n1 | j1)
s1, qc1, n1b, j1b, _, _ = screen(lev2)                                   # second pass on the cleaned level: anything left?
lev3 = lev2.mask(n1b | j1b); n1 = n1 | n1b; j1 = j1 | j1b
for _ in range(4):                                                      # masking can expose a new jump next to a removed hour; repeat until none is left
    _, _, n1c, j1c, _, _ = screen(lev3)
    if not (n1c | j1c).any(): break
    lev3 = lev3.mask(n1c | j1c); n1 = n1 | n1c; j1 = j1 | j1c
surge, qc = compute_storm_surge(lev3, lat=lat); s = surge.dropna()
os.makedirs(f'{ROOT}/data/rev1/brazil/surge', exist_ok=True); pd.DataFrame({'surge': s}).to_parquet(f'{ROOT}/data/rev1/brazil/surge/{target}_{tag}.parquet')
pd.DataFrame({'level': level, 'screened': lev3, 'N1_neighbour': n1, 'J1_jump': j1}).to_parquet(f'{ROOT}/data/rev1/brazil/level_backed/{target}_{tag}_flags.parquet')
# removed intervals
v = level.notna(); rows = []
for nm, f in (('N1 neighbour', n1 & v), ('J1 jump', j1 & v & ~n1)):
    m = f.values.astype(np.int8); d = np.diff(np.concatenate([[0], m, [0]])); st, en = np.where(d == 1)[0], np.where(d == -1)[0]
    for a, b in zip(st, en):
        seg = s0.reindex(level.index[a:b]); rows.append(dict(rule=nm, start=str(level.index[a])[:16], end=str(level.index[b - 1])[:16], hours=int(b - a), surge_min_cm=round(float(seg.min()) * 100, 1) if seg.notna().any() else None, surge_max_cm=round(float(seg.max()) * 100, 1) if seg.notna().any() else None))
iv = pd.DataFrame(rows); iv.to_csv(f'{ROOT}/outputs/rev1/brazil/screen_{target}_{tag}.csv', index=False)
n0 = int(v.sum()); nN = int((n1 & v).sum()); nJ = int((j1 & v & ~n1).sum())
print(f'   hours before {n0}; removed by the neighbour screen {nN} in {int((iv.rule == "N1 neighbour").sum()) if len(iv) else 0} intervals; by the jump mask {nJ} in {int((iv.rule == "J1 jump").sum()) if len(iv) else 0} intervals; kept {int(lev3.notna().sum())} ({100 * (n0 - lev3.notna().sum()) / n0:.2f}% removed)')
if len(iv): print(iv[iv.rule == 'N1 neighbour'].to_string(index=False))
qc.update(name=f'{target}_{tag}', lat=lat, hours_before=n0, removed_neighbour=nN, removed_jump=nJ, valid_years=round(len(s) / 8766, 2), calendar_span_rule=int(s.index.year.max() - s.index.year.min() + 1),
          surge_p999_cm=round(float(s.quantile(.999)) * 100, 1), surge_max_cm=round(float(s.max()) * 100, 1), surge_min_cm=round(float(s.min()) * 100, 1))
print('   before:', {k: qc0.get(k) for k in ('gap_frac', 'M2_leak_cm', 'std_cm', 'n_spike_removed')}, '| max/min cm', round(float(s0.max()) * 100, 1), round(float(s0.min()) * 100, 1))
print('   after: ', {k: qc.get(k) for k in ('status', 'span_years', 'gap_frac', 'valid_years', 'M2_cm', 'M2_leak_cm', 'std_cm', 'n_spike_removed', 'surge_p999_cm', 'surge_max_cm', 'surge_min_cm')})
p = f'{ROOT}/outputs/rev1/brazil/processing_qc_screened.csv'; old = pd.read_csv(p) if os.path.exists(p) else pd.DataFrame()
if len(old): old = old[old.name != qc['name']]
pd.concat([old, pd.DataFrame([qc])]).to_csv(p, index=False)
