"""The seismic mask against the NOAA NCEI tsunami catalogue.

The manuscript masks hours after large earthquakes by magnitude and epicentral distance alone (src/data/dataset_v0.py:
M >= 7.0 within 1,000 km -> 72 h; M >= 7.5 within 3,000 km -> 96 h; M >= 8.0 within 8,000 km -> 168 h). Each masked
(gauge, earthquake) pair is classed with the NCEI tsunami events and run-ups (data/raw/rev1/ncei_tsunami):
  run-up near       NCEI lists a run-up of that earthquake's tsunami within --near km of the gauge
  tsunami elsewhere NCEI lists a tsunami (validity 3 or 4: probable or definite) for the earthquake, no run-up near the gauge
  no tsunami        NCEI lists no probable or definite tsunami for the earthquake
An earthquake and an NCEI event match when they are within one day and 500 km of each other.
Counted per gauge on its joined record before masking: masked hours by class, and the hours at or above the gauge's 99.9th
percentile (of the unmasked record) that the mask removes, by class.
Usage: python3 scripts/experiments/rev1/seismic_mask_check.py [--near 1000] [--folds train val test]
Output: outputs/rev1/seismic_mask_check.csv (per gauge), seismic_mask_pairs.csv (per gauge and earthquake),
        catalog/rev1_seismic_confirmed_pairs.csv (the pairs with a run-up near the gauge, for an alternative mask)
"""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..'))
import sys, os, json, argparse, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
ROOT = _ROOT; O = f'{ROOT}/outputs/rev1'; sys.path.insert(0, f'{ROOT}/src'); import data.dataset_v0 as D
ap = argparse.ArgumentParser(); ap.add_argument('--near', type=float, default=1000.0); ap.add_argument('--folds', nargs='+', default=['train', 'val', 'test']); args = ap.parse_args()
sa = pd.read_csv(f'{ROOT}/catalog/static_attributes.csv').set_index('name'); sp = pd.read_csv(f'{ROOT}/catalog/exp_split_final.csv'); sp = sp[sp.fold.isin(args.folds) & sp.name.isin(sa.index)]
q = D._quakes().reset_index(drop=True); qt = q.time.values.astype('datetime64[h]').astype('int64'); qla, qlo, qm = q.latitude.values, q.longitude.values, q.mag.values
E = pd.DataFrame(json.load(open(f'{ROOT}/data/raw/rev1/ncei_tsunami/events.json'))); E = E[E.eventValidity.isin([3, 4]) & E.latitude.notna() & E.month.notna() & E.day.notna()].copy()
E['t'] = pd.to_datetime(dict(year=E.year, month=E.month, day=E.day), errors='coerce', utc=True); E = E[E.t.notna()]; R = pd.DataFrame(json.load(open(f'{ROOT}/data/raw/rev1/ncei_tsunami/runups.json'))); R = R[R.latitude.notna() & (R.doubtful.fillna('n').astype(str).str.lower() != 'y')]
def hav(la1, lo1, la2, lo2):
    la1, lo1, la2, lo2 = map(np.radians, (la1, lo1, la2, lo2)); return 6371 * 2 * np.arcsin(np.sqrt(np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2))
# NCEI event of each earthquake (within one day and 500 km), if any
ev_of = {}
for i in range(len(q)):
    d = E[(np.abs((E.t - q.time[i]).dt.total_seconds()) <= 36 * 3600)]
    if len(d):
        dist = hav(qla[i], qlo[i], d.latitude.values, d.longitude.values); j = int(np.argmin(dist))
        if dist[j] <= 500: ev_of[i] = int(d.id.values[j])
RUN = {eid: g[['latitude', 'longitude']].values for eid, g in R.groupby('tsunamiEventId')}
print(f'{len(q)} earthquakes of M >= 7 in the catalogue; {len(ev_of)} matched to a probable or definite NCEI tsunami; {len(E)} NCEI events and {len(R):,} run-ups read', flush=True)
D.MASK_SEISMIC = False; rows = []; pairs = []
for n, fold in zip(sp.name, sp.fold):
    r_ = D.load_station(n, return_time=True)
    if r_[0] is None: continue
    a, t = r_; la, lo = float(sa.loc[n, 'lat']), float(sa.loc[n, 'lon']); dist = hav(la, lo, qla, qlo); hrs = np.where(qm >= 8.0, 168, np.where(qm >= 7.5, 96, 72)); sel = ((qm >= 8.0) & (dist <= 8000)) | ((qm >= 7.5) & (dist <= 3000)) | ((qm >= 7.0) & (dist <= 1000))
    thr = np.percentile(a[:, 0], 99.9); hi = a[:, 0] >= thr; cls_h = np.zeros(len(t), int)                                # 0 = not masked; 1 run-up near; 2 tsunami elsewhere; 3 no tsunami (the strongest evidence wins where windows overlap)
    for i in np.where(sel)[0]:
        m = (t >= qt[i] - 1) & (t <= qt[i] + hrs[i])
        if not m.any(): continue
        eid = ev_of.get(i); c = 3
        if eid is not None:
            c = 2
            if eid in RUN and (hav(la, lo, RUN[eid][:, 0], RUN[eid][:, 1]) <= args.near).any(): c = 1
        cls_h[m] = np.where((cls_h[m] == 0) | (cls_h[m] > c), c, cls_h[m])
        pairs.append(dict(stn=n, fold=fold, quake_time=str(q.time[i])[:16], mag=float(qm[i]), quake_km=round(float(dist[i])), ncei_event=eid, cls=['', 'run-up near', 'tsunami elsewhere', 'no tsunami'][c], masked_hours=int(m.sum()), masked_p999_hours=int((m & hi).sum()), max_surge_cm_in_window=round(float(a[m, 0].max()) * 100, 1)))
    rows.append(dict(stn=n, fold=fold, hours=len(t), p999_hours=int(hi.sum()), masked=int((cls_h > 0).sum()), masked_runup_near=int((cls_h == 1).sum()), masked_tsunami_elsewhere=int((cls_h == 2).sum()), masked_no_tsunami=int((cls_h == 3).sum()),
                     p999_masked=int((hi & (cls_h > 0)).sum()), p999_masked_runup_near=int((hi & (cls_h == 1)).sum()), p999_masked_tsunami_elsewhere=int((hi & (cls_h == 2)).sum()), p999_masked_no_tsunami=int((hi & (cls_h == 3)).sum())))
G = pd.DataFrame(rows); P = pd.DataFrame(pairs); G['p999_masked_pct'] = (100 * G.p999_masked / G.p999_hours).round(1); G.to_csv(f'{O}/seismic_mask_check.csv', index=False); P.to_csv(f'{O}/seismic_mask_pairs.csv', index=False)
P[P.cls == 'run-up near'][['stn', 'quake_time', 'mag', 'quake_km', 'ncei_event']].to_csv(f'{ROOT}/catalog/rev1_seismic_confirmed_pairs.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
for lab, d in [('all gauges', G)] + [(f, G[G.fold == f]) for f in args.folds]:
    tot = d.masked.sum(); print(f"\n{lab}: {len(d)} gauges, {d.hours.sum():,} joined hours; masked {tot:,} ({100 * tot / d.hours.sum():.2f}%): run-up near {100 * d.masked_runup_near.sum() / tot:.1f}%, tsunami elsewhere {100 * d.masked_tsunami_elsewhere.sum() / tot:.1f}%, no tsunami in the catalogue {100 * d.masked_no_tsunami.sum() / tot:.1f}%")
    pt = d.p999_masked.sum(); print(f"   hours at or above the 99.9th percentile: {d.p999_hours.sum():,}; masked {pt:,} ({100 * pt / d.p999_hours.sum():.2f}%): run-up near {d.p999_masked_runup_near.sum()}, tsunami elsewhere {d.p999_masked_tsunami_elsewhere.sum()}, no tsunami {d.p999_masked_no_tsunami.sum()}; gauges losing more than 10% of these hours: {int((d.p999_masked_pct > 10).sum())}, more than 25%: {int((d.p999_masked_pct > 25).sum())}")
print('\ngauges losing the largest share of their 99.9th-percentile hours:'); print(G.sort_values('p999_masked_pct', ascending=False).head(12)[['stn', 'fold', 'p999_hours', 'p999_masked', 'p999_masked_pct', 'p999_masked_runup_near', 'p999_masked_tsunami_elsewhere', 'p999_masked_no_tsunami']].to_string(index=False))
v = P[P.stn.str.contains('vung_tau')]
if len(v): print('\nVung Tau, the masked earthquakes that remove 99.9th-percentile hours:'); print(v[v.masked_p999_hours > 0].sort_values('masked_p999_hours', ascending=False).head(12).drop(columns=['stn', 'fold']).to_string(index=False)); print(G[G.stn.str.contains('vung_tau')].T.to_string(header=False))
print(f"\npairs (gauge, earthquake): {len(P):,}; with a run-up near the gauge {int((P.cls == 'run-up near').sum()):,}, tsunami elsewhere {int((P.cls == 'tsunami elsewhere').sum()):,}, no tsunami {int((P.cls == 'no tsunami').sum()):,}")
print('\nwrote outputs/rev1/seismic_mask_check.csv, seismic_mask_pairs.csv and catalog/rev1_seismic_confirmed_pairs.csv')
