"""Out-of-network evaluation of a trained checkpoint at the cleaned Brazilian records (inference only).

Same protocol as scripts/eval_full.py --model lstmq --residual --continuous_only: 208-h context, 48-h target, windows every
48 h, only windows whose 256 rows are consecutive hours, per-gauge scalars from the gauge's own record, static features
(position, tidal range, form factor) standardised with the training gauges of the checkpoint's split, persistence as the
reference. None of these gauges is in any split file.
Usage: python3 scripts/experiments/rev1/brazil_eval.py [--ckpt models/deploy_760_best.pt] [--split exp_split_final.csv] [--tag v2final]
Output: outputs/rev1/brazil/eval_<tag>.csv (one row per record) and eval_<tag>_windows.npz (per-window forecasts)
"""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..'))
import sys, os, argparse, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, torch
ROOT = _ROOT; sys.path.insert(0, f'{ROOT}/src'); sys.path.insert(0, f'{ROOT}/scripts/rev1')
from models.baseline_lstm import GlobalLSTM
from brazil_stations import CAND, load_station_br, statics
ap = argparse.ArgumentParser(); ap.add_argument('--ckpt', default=f'{ROOT}/models/deploy_760_best.pt'); ap.add_argument('--split', default='exp_split_final.csv'); ap.add_argument('--tag', default='v2final')
ap.add_argument('--names', nargs='*', default=None)
ap.add_argument('--extra_csv', default='', help='extra training gauges of the checkpoint (same file as given to train_lstmq_extra.py): they enter the standardisation of the static features, as in training')
ap.add_argument('--fold', default='', help="also evaluate the catalogue gauges of this fold of --split (e.g. test) and write outputs/rev1/brazil/eval84_<tag>.csv")
args = ap.parse_args()
torch.set_num_threads(6); Tctx, Ttgt, W, H = 208, 48, 256, 48; LEADS = [4, 8, 12, 24, 48]
sa = pd.read_csv(f'{ROOT}/catalog/static_attributes.csv').set_index('name'); sp = pd.read_csv(f'{ROOT}/catalog/{args.split}'); tr = [n for n in sp[sp.fold == 'train'].name if n in sa.index]
def sf(la, lo, r_, f_): la, lo = np.radians(la), np.radians(lo); return np.array([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la), r_, f_], dtype='float32')
EX = pd.read_csv(args.extra_csv).set_index('name') if args.extra_csv else pd.DataFrame()
arr = np.stack([sf(sa.loc[n].lat, sa.loc[n].lon, sa.loc[n].tidal_range_m, sa.loc[n].form_factor) for n in tr] + [sf(r.lat, r.lon, r.tidal_range_m, r.form_factor) for _, r in EX.iterrows()]); smu, ssd = arr.mean(0), arr.std(0) + 1e-6
model = GlobalLSTM(n_out=3); model.load_state_dict(torch.load(args.ckpt, map_location='cpu')); model.eval()
rm = lambda x: float(np.sqrt(np.mean(x ** 2))) if x.size else float('nan'); rows = []; dump = {}
for name in (args.names or list(CAND)):
    label = CAND[name][0]; st = statics(name)
    r = load_station_br(name, return_time=True)
    if r[0] is None: print(label, 'too short after the join'); continue
    a, t = r; a = a.copy(); tstd = float(a[:, 0].std()) + 1e-6; thr999 = float(np.percentile(a[:, 0], 99.9)) * 100; thr99 = float(np.percentile(a[:, 0], 99)) * 100
    a[:, 1:] = (a[:, 1:] - a[:, 1:].mean(0)) / (a[:, 1:].std(0) + 1e-6)
    starts = np.arange(0, len(a) - W, Ttgt); cont = (t[starts + W - 1] - t[starts]) == (W - 1); nall = len(starts); starts = starts[cont]
    if len(starts) < 20: print(label, 'fewer than 20 continuous windows'); continue
    ws = np.stack([a[s:s + W] for s in starts]); mu = ws[:, :Tctx, 0].mean(1, keepdims=True); sd = ws[:, :Tctx, 0].std(1, keepdims=True) + 1e-6
    ctx = np.concatenate([((ws[:, :Tctx, 0] - mu) / sd)[:, :, None], ws[:, :Tctx, 1:]], 2).transpose(0, 2, 1)
    s_ = torch.tensor((sf(st['lat'], st['lon'], st['tidal_range_m'], st['form_factor']) - smu) / ssd).float()[None].expand(len(ws), -1)
    last = ws[:, Tctx - 1, 0]; outs = []
    with torch.no_grad():
        for i in range(0, len(ws), 512):
            _, o = model.predict_window(torch.tensor(ctx[i:i + 512]).float(), torch.tensor(ws[i:i + 512, Tctx:, 1:].transpose(0, 2, 1)).float(), H, s_[i:i + 512], torch.tensor(last[i:i + 512] / tstd).float())
            outs.append(o.numpy() * tstd * 100)
    out = np.concatenate(outs); pred, q90, q99 = out[..., 0], out[..., 1], out[..., 2]; tru = ws[:, Tctx:, 0] * 100; pers = (last * 100)[:, None].repeat(H, 1); e, ep = pred - tru, pers - tru
    row = dict(gauge=label, name=name, in_training=bool(len(EX) and name in EX.index), windows=len(starts), continuous_share=round(100 * len(starts) / nall, 1), first=str(np.datetime64(int(t[starts[0]]), 'h'))[:10], last=str(np.datetime64(int(t[starts[-1] + W - 1]), 'h'))[:10],
               surge_sd_cm=round(tstd * 100, 1), rmse_pooled=round(rm(e), 2), pers_pooled=round(rm(ep), 2), skill_pooled=round(100 * (1 - rm(e) / rm(ep)), 1))
    for L in LEADS:
        row[f'rmse{L}'] = round(rm(e[:, L - 1]), 2); row[f'pers{L}'] = round(rm(ep[:, L - 1]), 2); row[f'skill{L}'] = round(100 * (1 - rm(e[:, L - 1]) / rm(ep[:, L - 1])), 1)
    sst = ((tru[:, 7] - tru[:, 7].mean()) ** 2).sum(); row['nnse8'] = round(1 / (2 - (1 - (e[:, 7] ** 2).sum() / (sst + 1e-9))), 3)
    wm = tru.max(1) >= thr999; row['storm_windows'] = int(wm.sum())
    if wm.sum() >= 3:
        row['storm_skill8'] = round(100 * (1 - rm(e[wm][:, 7]) / rm(ep[wm][:, 7])), 1); it = tru[wm].argmax(1); ar = np.arange(len(it))
        row['peak_true_cm'] = round(float(tru[wm][ar, it].mean()), 1); row['peak_capture'] = round(float(pred[wm][ar, it].mean() / tru[wm][ar, it].mean()), 2); row['pers_capture'] = round(float(pers[wm][ar, it].mean() / tru[wm][ar, it].mean()), 2)
        row['q99_covers_peak_pct'] = round(100 * float((q99[wm][ar, it] >= tru[wm][ar, it]).mean()), 1)
    w99 = tru.max(1) >= thr99; row['windows_p99'] = int(w99.sum()); row['skill8_p99_windows'] = round(100 * (1 - rm(e[w99][:, 7]) / rm(ep[w99][:, 7])), 1) if w99.sum() >= 5 else None
    row['cov_q90'] = round(float((tru <= q90).mean()), 3); row['cov_q99'] = round(float((tru <= q99).mean()), 3)
    rows.append(row); dump[label] = dict(issue=t[starts + Tctx - 1], pred=pred.astype('float32'), q90=q90.astype('float32'), q99=q99.astype('float32'), tru=tru.astype('float32'), pers=(last * 100).astype('float32'))
    print({k: row[k] for k in ('gauge', 'windows', 'surge_sd_cm', 'skill_pooled', 'skill8', 'skill24', 'skill48', 'nnse8', 'storm_windows', 'storm_skill8', 'peak_capture', 'cov_q99') if k in row}, flush=True)
o = pd.DataFrame(rows); os.makedirs(f'{ROOT}/outputs/rev1/brazil', exist_ok=True); o.to_csv(f'{ROOT}/outputs/rev1/brazil/eval_{args.tag}.csv', index=False)
if args.fold:                                           # the catalogue gauges of one fold, per-gauge columns as in outputs/eval_full_*.csv
    from data.dataset_v0 import load_station
    R = []
    for n in [x for x in sp[sp.fold == args.fold].name if x in sa.index]:
        r = load_station(n, return_time=True)
        if r[0] is None: continue
        a, t = r; a = a.copy(); tstd = float(a[:, 0].std()) + 1e-6; thr = float(np.percentile(a[:, 0], 99.9)) * 100
        a[:, 1:] = (a[:, 1:] - a[:, 1:].mean(0)) / (a[:, 1:].std(0) + 1e-6)
        starts = np.arange(0, len(a) - W, Ttgt); starts = starts[(t[starts + W - 1] - t[starts]) == (W - 1)]
        if len(starts) < 20: continue
        ws = np.stack([a[s:s + W] for s in starts]); mu = ws[:, :Tctx, 0].mean(1, keepdims=True); sd = ws[:, :Tctx, 0].std(1, keepdims=True) + 1e-6
        ctx = np.concatenate([((ws[:, :Tctx, 0] - mu) / sd)[:, :, None], ws[:, :Tctx, 1:]], 2).transpose(0, 2, 1)
        q = sa.loc[n]; s_ = torch.tensor((sf(q.lat, q.lon, q.tidal_range_m, q.form_factor) - smu) / ssd).float()[None].expand(len(ws), -1); last = ws[:, Tctx - 1, 0]; outs = []
        with torch.no_grad():
            for i in range(0, len(ws), 512):
                _, o_ = model.predict_window(torch.tensor(ctx[i:i + 512]).float(), torch.tensor(ws[i:i + 512, Tctx:, 1:].transpose(0, 2, 1)).float(), H, s_[i:i + 512], torch.tensor(last[i:i + 512] / tstd).float()); outs.append(o_.numpy()[..., 0] * tstd * 100)
        pred = np.concatenate(outs); tru = ws[:, Tctx:, 0] * 100; pers = (last * 100)[:, None].repeat(H, 1); e, ep = pred - tru, pers - tru; wm = tru.max(1) >= thr
        row = dict(stn=n, nwin=len(starts), rmse_p=rm(e), prmse_p=rm(ep), n_storm=int(wm.sum()))
        for L in (4, 8, 12, 24, 48): row[f'r{L}'] = rm(e[:, L - 1]); row[f'p{L}'] = rm(ep[:, L - 1])
        if wm.sum() >= 1: row['s8_m'] = rm(e[wm][:, 7]); row['s8_p'] = rm(ep[wm][:, 7])
        R.append(row)
    R = pd.DataFrame(R); R.to_csv(f'{ROOT}/outputs/rev1/brazil/eval84_{args.tag}.csv', index=False); m = R.mean(numeric_only=True)
    print(f'catalogue fold {args.fold}: {len(R)} gauges | 8-h skill {100 * (1 - m.r8 / m.p8):.2f}% | 24-h {100 * (1 - m.r24 / m.p24):.2f}% | pooled {100 * (1 - m.rmse_p / m.prmse_p):.2f}% -> outputs/rev1/brazil/eval84_{args.tag}.csv')
np.savez_compressed(f'{ROOT}/outputs/rev1/brazil/eval_{args.tag}_windows.npz', **{f'{k}__{kk}': vv for k, v in dump.items() for kk, vv in v.items()})
pd.set_option('display.width', 260); pd.set_option('display.max_columns', 60); print(o.drop(columns=['name']).T.to_string()); print(f'wrote outputs/rev1/brazil/eval_{args.tag}.csv')
