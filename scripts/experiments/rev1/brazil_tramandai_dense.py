"""Tramandai (corrected SiMCosta record): the ten checkpoints on every continuous window, one per hour.

Why: scripts/experiments/rev1/brazil_eval.py follows the canonical protocol, one window every 48 h, cut by position on the kept rows.
At a single gauge the result depends on where that grid falls: with the same surge in 2025-2026 two grids gave 8-h skills
of 8.5% and 4.6% for the full model. Here every hourly start is evaluated (same 208-h context, 48-h target, only
windows whose 256 rows are consecutive hours, same scalars and statics as brazil_eval.py), so the grid plays no part.
Reported: skill by lead for each run; group ranges, separation and the exact permutation p (as in
scripts/experiments/rev1/brazil_groups.py and brazil_timesplit.py); and the spread of the canonical 48-h grid over its 48 possible phases, to show the size of the grid effect.
Windows overlap, so no interval is drawn from them here; the comparison between groups is by training run.
Usage: python3 scripts/experiments/rev1/brazil_tramandai_dense.py [--name tramandai-simcosta-bra_v2]
Output: outputs/rev1/brazil/tramandai_dense_runs.csv, tramandai_dense_groups.csv, tramandai_dense_phases.csv, tramandai_dense_windows.npz
"""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..'))
import sys, os, itertools, time, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, torch
ROOT = _ROOT; O = f'{ROOT}/outputs/rev1/brazil'; sys.path.insert(0, f'{ROOT}/src'); sys.path.insert(0, f'{ROOT}/scripts/rev1')
from models.baseline_lstm import GlobalLSTM
from brazil_stations import CAND, load_station_br, statics
NAME = sys.argv[sys.argv.index('--name') + 1] if '--name' in sys.argv else 'tramandai-simcosta-bra_v2'; torch.set_num_threads(10); Tctx, H, W = 208, 48, 256
LEADS = {'4 h': 3, '8 h': 7, '12 h': 11, '24 h': 23, '48 h': 47}; B = f'{ROOT}/data/rev1/brazil'
RUNS = [('S0', f'{ROOT}/models/deploy_760_best.pt', '')] + [(f'A{s}', f'{ROOT}/outputs/baseline_lstmq_rev1_A{s}_best.pt', '') for s in (1, 2, 3)] + [(f'F{s}', f'{ROOT}/outputs/baseline_lstmq_rev1_F{s}_best.pt', f'{B}/extra_train_imbituba.csv') for s in (1, 2, 3)] + [(f'G{s}', f'{ROOT}/outputs/baseline_lstmq_rev1_G{s}_best.pt', f'{B}/extra_train_imbituba_to2016.csv') for s in (1, 2, 3)]
GROUPS = {'baseline': ['S0', 'A1', 'A2', 'A3'], 'F (Imbituba, whole record)': ['F1', 'F2', 'F3'], 'G (Imbituba to 2016)': ['G1', 'G2', 'G3']}
sa = pd.read_csv(f'{ROOT}/catalog/static_attributes.csv').set_index('name'); sp = pd.read_csv(f'{ROOT}/catalog/exp_split_final.csv'); tr = [n for n in sp[sp.fold == 'train'].name if n in sa.index]
def sf(la, lo, r_, f_): la, lo = np.radians(la), np.radians(lo); return np.array([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la), r_, f_], dtype='float32')
st = statics(NAME); a, t = load_station_br(NAME, return_time=True); a = a.copy(); tstd = float(a[:, 0].std()) + 1e-6; thr99 = float(np.percentile(a[:, 0], 99)) * 100; a[:, 1:] = (a[:, 1:] - a[:, 1:].mean(0)) / (a[:, 1:].std(0) + 1e-6)
starts = np.arange(0, len(a) - W); starts = starts[(t[starts + W - 1] - t[starts]) == (W - 1)]; idx = starts[:, None] + np.arange(W)[None]; ws = a[idx]; mu = ws[:, :Tctx, 0].mean(1, keepdims=True); sd = ws[:, :Tctx, 0].std(1, keepdims=True) + 1e-6
ctx = torch.tensor(np.concatenate([((ws[:, :Tctx, 0] - mu) / sd)[:, :, None], ws[:, :Tctx, 1:]], 2).transpose(0, 2, 1)).float(); ff = torch.tensor(ws[:, Tctx:, 1:].transpose(0, 2, 1)).float(); last = ws[:, Tctx - 1, 0]; tru = ws[:, Tctx:, 0] * 100; pers = (last * 100)[:, None].repeat(H, 1)
issue = t[starts + Tctx - 1]; print(f'{CAND[NAME][0]}: {len(starts):,} continuous windows with hourly starts ({len(a):,} joined rows); 99th percentile {thr99:.1f} cm', flush=True)
rm = lambda x: float(np.sqrt(np.mean(x ** 2))); P = {}
for k, ck, ex in RUNS:
    t0 = time.time(); EX = pd.read_csv(ex).set_index('name') if ex else pd.DataFrame(); arr = np.stack([sf(sa.loc[n].lat, sa.loc[n].lon, sa.loc[n].tidal_range_m, sa.loc[n].form_factor) for n in tr] + [sf(r.lat, r.lon, r.tidal_range_m, r.form_factor) for _, r in EX.iterrows()]); smu, ssd = arr.mean(0), arr.std(0) + 1e-6
    m = GlobalLSTM(n_out=3); m.load_state_dict(torch.load(ck, map_location='cpu')); m.eval(); s_ = torch.tensor((sf(st['lat'], st['lon'], st['tidal_range_m'], st['form_factor']) - smu) / ssd).float(); outs = []
    with torch.no_grad():
        for i in range(0, len(ws), 1024):
            _, o = m.predict_window(ctx[i:i + 1024], ff[i:i + 1024], H, s_[None].expand(len(ctx[i:i + 1024]), -1), torch.tensor(last[i:i + 1024] / tstd).float()); outs.append(o.numpy()[..., 0] * tstd * 100)
    P[k] = np.concatenate(outs).astype('float32'); print(f'  {k}: {time.time() - t0:.0f} s', flush=True)
np.savez_compressed(f'{O}/tramandai_dense_windows.npz', issue=issue, tru=tru.astype('float32'), pers=(last * 100).astype('float32'), **{f'pred_{k}': v for k, v in P.items()})
def skills(k, m_):
    e = P[k][m_] - tru[m_]; ep = pers[m_] - tru[m_]; r = {lab: 100 * (1 - rm(e[:, j]) / rm(ep[:, j])) for lab, j in LEADS.items()}; r['all leads'] = 100 * (1 - rm(e) / rm(ep)); return r
def perm_p(a_, b_):
    v = np.array(list(a_) + list(b_)); obs = np.mean(a_) - np.mean(b_); c = [np.mean(v[list(i)]) - np.mean(np.delete(v, list(i))) for i in itertools.combinations(range(len(v)), len(a_))]; return float(np.mean(np.array(c) >= obs - 1e-12))
yr = issue.astype('datetime64[h]').astype('datetime64[Y]').astype(int) + 1970; ALL = np.ones(len(starts), bool); w99 = tru.max(1) >= thr99
PER = {'all windows': ALL, '2017 to 2019': yr <= 2019, '2021 to 2023': (yr >= 2020) & (yr <= 2023), '2024 to 2026': yr >= 2024, 'windows reaching the 99th percentile': w99}
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40); pd.set_option('display.max_rows', 200); pd.set_option('display.max_colwidth', 50)
R = pd.DataFrame([dict(run=k, group=g, **skills(k, ALL)) for g, ks in GROUPS.items() for k in ks]); R.round(2).to_csv(f'{O}/tramandai_dense_runs.csv', index=False); print('\nper run, every hourly window (skill %):\n'); print(R.round(1).to_string(index=False))
rows = []
for pn, m_ in PER.items():
    S = {k: skills(k, m_) for k in P}
    for lab in list(LEADS) + ['all leads']:
        b = [S[k][lab] for k in GROUPS['baseline']]; row = dict(period=pn, windows=int(m_.sum()), lead=lab, baseline=f'{min(b):.1f} to {max(b):.1f}', submitted=round(S['S0'][lab], 1))
        for g in ('F (Imbituba, whole record)', 'G (Imbituba to 2016)'):
            v = [S[k][lab] for k in GROUPS[g]]; s = g[0]; row.update({s: f'{min(v):.1f} to {max(v):.1f}', f'{s}_minus_baseline': round(np.mean(v) - np.mean(b), 2), f'{s}_separated': 'higher' if min(v) > max(b) else ('lower' if max(v) < min(b) else 'no'), f'{s}_perm_p': round(perm_p(v, b), 3)})
        rows.append(row)
G = pd.DataFrame(rows); G.to_csv(f'{O}/tramandai_dense_groups.csv', index=False); print('\ngroups (ranges over runs; difference of group means in points; exact permutation p, smallest possible 0.029)\n'); print(G.to_string(index=False))
ph = starts % 48; rows = []                                  # the canonical grid at each of its 48 phases
for lab in list(LEADS) + ['all leads']:
    for k in ('S0', 'A1', 'F1', 'G1'):
        v = np.array([skills(k, ph == p)[lab] for p in range(48)]); rows.append(dict(lead=lab, run=k, every_hourly_window=round(skills(k, ALL)[lab], 1), grid_min=round(v.min(), 1), grid_median=round(float(np.median(v)), 1), grid_max=round(v.max(), 1), grid_sd=round(v.std(), 2), windows_per_grid=f'{int(np.bincount(ph, minlength=48).min())} to {int(np.bincount(ph, minlength=48).max())}'))
PH = pd.DataFrame(rows); PH.to_csv(f'{O}/tramandai_dense_phases.csv', index=False); print('\nthe 48-h grid of the canonical protocol at each of its 48 phases (skill %, one gauge):\n'); print(PH.to_string(index=False))
it = tru[w99].argmax(1); ar = np.arange(len(it)); print(f'\npeaks of the {int(w99.sum())} hourly windows reaching the 99th percentile: persistence capture {pers[w99][ar, it].mean() / tru[w99][ar, it].mean():.2f}; model capture by group: ' + '; '.join(f"{g}: {min(P[k][w99][ar, it].mean() / tru[w99][ar, it].mean() for k in ks):.2f} to {max(P[k][w99][ar, it].mean() / tru[w99][ar, it].mean() for k in ks):.2f}" for g, ks in GROUPS.items()))
main = G[(G.period == 'all windows') & G.lead.isin(['24 h', '48 h', 'all leads'])]; print(f"\npre-specified reading (24 h, 48 h, all leads): F separated {list(main.F_separated)}, G separated {list(main.G_separated)}")
print('\nwrote outputs/rev1/brazil/tramandai_dense_runs.csv, tramandai_dense_groups.csv, tramandai_dense_phases.csv')
