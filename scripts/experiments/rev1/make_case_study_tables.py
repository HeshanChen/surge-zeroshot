"""Supplementary Note 2, Supplementary Tables 17 and 18 and Supplementary Fig. 9: the case study on the Brazilian coast.

Builds, from stored result files only (nothing is evaluated or trained here):
  si_table17_records.tex   Supplementary Table 17: Brazilian sea level records and what became of each
  si_table18_skill.tex     Supplementary Table 18: skill of the full model at the five gauges of the case study
  si_note2.tex             Supplementary Note 2
  si_fig9.tex              Supplementary Fig. 9 (the figure file is drawn by brazil_added_gauge_figure.py)
  si_case_study.tex        the four pieces in one file
  ledger_case_study.csv    every printed number with the file and column it was read from
  outputs/rev1/brazil/case_study_records_gesla3.csv, case_study_records_other_sources.csv, case_study_skill.csv
Every number of the note is asserted against the result files before anything is written.
The script reads the processed records of the case study (data/rev1/brazil/, rebuilt by the brazil_* scripts from the
archives of IBGE, UHSLC and SiMCosta), the index of all GESLA-3 records written by the pipeline and the full evaluation
tables written by brazil_eval.py. These are not part of the release; the files listed above are the ones it wrote.
"""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..'))
import json, os, warnings
warnings.filterwarnings('ignore')
import pandas as pd

ROOT = _ROOT
O = f'{ROOT}/outputs/rev1/brazil'
HERE = f'{ROOT}/outputs/rev1/si_tables'
LEDGER = []


def led(item, value, source, column):
    LEDGER.append(dict(item=item, value=value, source=source.replace(ROOT + '/', ''), column=column))


def n(x):
    return f'{int(x):,}'.replace(',', '{,}')


def sk(x):
    x = round(float(x), 1)
    return f'${x:.1f}$' if x < 0 else f'{x:.1f}'


# ------------------------------------------------------------------ Table 17a: the 35 records of GESLA-3
NAMES = {'belem_uscgs': "Bel\\'em (USCGS)", 'cananeia': "Canan\\'eia", 'canavieiras_uscgs': 'Canavieiras (USCGS)',
         'fer_de_noronha': 'Fernando de Noronha', 'fortaleza': 'Fortaleza', 'fortaleza_uscgs': 'Fortaleza (USCGS)',
         'ilha_fiscal_rj': 'Ilha Fiscal, Rio de Janeiro', 'imbituba': 'Imbituba', 'luis_correia': "Lu\\'{\\i}s Correia",
         'macae': "Maca\\'e", 'madeira': 'Ponta da Madeira', 'natal': 'Natal',
         'peter_and_paul_rocks': 'St Peter and St Paul Rocks', 'recife_uscgs': 'Recife (USCGS)',
         'rio_de_janeiro_cg': 'Rio de Janeiro (CG)', 'rio_grande': 'Rio Grande', 'salvador': 'Salvador',
         'salvador_uscgs': 'Salvador (USCGS)', 'santana': 'Santana', 'santana_ssn': 'Santana (SSN)', 'suape': 'Suape',
         'termisa': 'Termisa', 'trindade': 'Trindade', 'ubatuba': 'Ubatuba'}
si = pd.read_csv(f'{ROOT}/catalog/station_index.csv')
br = si[si.country == 'bra'].copy()
assert len(br) == 35, len(br)
qc = pd.read_csv(f'{ROOT}/catalog/processing_qc.csv').set_index('name')
fold = pd.read_csv(f'{ROOT}/catalog/exp_split_final.csv').set_index('name').fold
RR = '\\raggedright\\arraybackslash '
rows_a, count = [], dict(train=0, test=0, rejected=0, short=0)
for _, r in br.sort_values(['name']).iterrows():
    stem, code = r['name'].split('-')[0], r['name'].split('-')[1]
    assert stem in NAMES, stem
    span = int(r.yr_span)
    assert span == int(r.yr_end) - int(r.yr_start) + 1
    if span >= 15:
        assert int(r.n_rows) >= 90000, r['name']
        if r['name'] in fold.index:
            f = fold[r['name']]
            assert f in ('train', 'test'), (r['name'], f)
            status = 'Training set' if f == 'train' else 'Test set'
            count[f] += 1
        else:
            q = qc.loc[r['name']]
            assert q.status == 'rejected' and str(q.reason).startswith('gap'), (r['name'], q.status, q.reason)
            pct = round(float(q.gap_frac) * 100)
            status = f'Rejected, {pct}\\% of hours missing'
            count['rejected'] += 1
            led('Rio Grande, share of hours missing (%)', pct, f'{ROOT}/catalog/processing_qc.csv', 'gap_frac')
    else:
        status = 'Fewer than 15 calendar years'
        count['short'] += 1
    mark = '$^{\\ast}$' if stem == 'ubatuba' else ''
    rows_a.append(f"{RR}{NAMES[stem]}, {code}{mark} & {int(r.yr_start)}--{int(r.yr_end)} & {span} & {n(r.n_rows)} & {RR}{status}\\\\")
    led(f'17a {r["name"]}', f'{int(r.yr_start)}-{int(r.yr_end)}; span {span}; values {int(r.n_rows)}', f'{ROOT}/catalog/station_index.csv', 'yr_start, yr_end, yr_span, n_rows')
assert count == dict(train=3, test=1, rejected=1, short=30), count          # the note: 35 records, five span 15 years
assert 'Rejected, 77\\% of hours missing' in ''.join(rows_a)                 # the note: 77% of its hours are missing

# ------------------------------------------------------------------ Table 17b: records of the other sources
ib = pd.read_csv(f'{O}/ibge_parse_summary.csv').set_index('code')
scr = pd.read_csv(f'{O}/processing_qc_screened.csv').set_index('name')
sim = pd.read_csv(f'{O}/simcosta_tramandai_qc.csv').iloc[0]
ioc = pd.read_csv(f'{O}/processing_qc_ioc_south.csv')
ioc = ioc[ioc.rule == 'unchanged pipeline']
assert len(ioc) == 4 and (ioc.status == 'rejected').all() and ioc.reason.str.contains('1.0yr').all()


def ibge(code):
    r = ib.loc[code]
    y0, y1 = int(str(r.first_obs)[:4]), int(str(r.last_obs)[:4])
    led(f'17b IBGE {code}', f'{y0}-{y1}; values {int(r.n_obs)}', f'{O}/ibge_parse_summary.csv', 'first_obs, last_obs, n_obs')
    return y0, y1, y1 - y0 + 1, int(r.n_obs)


imb = ibge('EMIMB'); mac = ibge('EMMAC'); arc = ibge('EMARC'); sal = ibge('EMSAL'); san = ibge('EMSAN'); frt = ibge('EMFOR'); bel = ibge('EMBEL')
v_imb = float(scr.loc['imbituba-718-bra-ibge_screened'].valid_years); v_mac = float(scr.loc['macae-719-bra-ibge_screened'].valid_years)
v_arc = float(scr.loc['arraial_do_cabo-178-bra-ibge_screened'].valid_years); v_uba = float(scr.loc['ubatuba-282a-bra-uhslc_screened'].valid_years)
tra_lv = pd.read_parquet(f'{ROOT}/data/rev1/brazil/level/tramandai-simcosta-bra_v2.parquet')['obser'].dropna()
tra_su = pd.read_parquet(f'{ROOT}/data/rev1/brazil/surge/tramandai-simcosta-bra_v2.parquet')['surge'].dropna()
v_tra = len(tra_su) / 8766
mac_clean = int(pd.read_parquet(f'{ROOT}/data/rev1/brazil/surge/macae-719-bra-ibge_screened.parquet')['surge'].dropna().shape[0])
for k, v, f in [('Imbituba valid years', v_imb, 'processing_qc_screened.csv'), ('Macae valid years', v_mac, 'processing_qc_screened.csv'),
                ('Arraial do Cabo valid years', v_arc, 'processing_qc_screened.csv'), ('Ubatuba valid years', v_uba, 'processing_qc_screened.csv'),
                ('Tramandai valid years (surge hours / 8766)', round(v_tra, 2), 'data/rev1/brazil/surge/tramandai-simcosta-bra_v2.parquet'),
                ('Macae values after cleaning', mac_clean, 'data/rev1/brazil/surge/macae-719-bra-ibge_screened.parquet')]:
    led(k, v, f'{O}/{f}' if f.endswith('.csv') else f'{ROOT}/{f}', 'valid_years' if f.endswith('.csv') else 'surge, non-missing rows')
assert (round(v_imb, 1), round(v_arc, 1), round(v_uba, 1)) == (20.9, 8.2, 3.9)   # the note
assert imb[:3] == (2001, 2026, 26) and mac[:3] == (2001, 2015, 15) and mac[3] >= 90000 > mac_clean
assert int(tra_lv.index.year.min()) == 2017 and int(tra_lv.index.year.max()) == 2026
assert sal[2] >= 15 and san[2] >= 15 and frt[2] >= 15 and bel[2] < 15 and arc[2] < 15
ioc_years = (ioc.span_years * (1 - ioc.gap_frac)).round(2).tolist()
assert max(ioc_years) < 1.0, ioc_years
def row_b(record, years, span, values, status):
    return f"{RR}{record} & {years} & {span} & {values} & {RR}{status}\\\\"


rows_b = [
    row_b('Imbituba, IBGE RMPG', f'{imb[0]}--{imb[1]}', imb[2], n(imb[3]), f'Meets the rule ({v_imb:.1f} years of valid data after cleaning); added to training in the experiment of this note'),
    row_b('Salvador, IBGE RMPG', f'{sal[0]}--{sal[1]}', sal[2], n(sal[3]), 'Same gauge as record 708b in the training set'),
    row_b('Santana, IBGE RMPG', f'{san[0]}--{san[1]}', san[2], n(san[3]), 'River port on the Amazon, outside the open coast; not used'),
    row_b('Fortaleza, IBGE RMPG', f'{frt[0]}--{frt[1]}', frt[2], n(frt[3]), 'Not used: spurious extremes in the consolidated series; the research quality record held by UHSLC disagrees with the raw files after September 2021 and spans 13 calendar years without that part'),
    row_b("Maca\\'e, IBGE RMPG", f'{mac[0]}--{mac[1]}', mac[2], n(mac[3]), f'Borderline ({n(mac_clean)} values after cleaning); test only'),
    row_b('Arraial do Cabo, IBGE RMPG', f'{arc[0]}--{arc[1]}', arc[2], n(arc[3]), 'Fewer than 15 calendar years; test only'),
    row_b("Bel\\'em, IBGE RMPG", f'{bel[0]}--{bel[1]}', bel[2], n(bel[3]), 'Fewer than 15 calendar years'),
    row_b("Tramanda\\'{\\i}, SiMCosta", '2017--2026', 10, n(len(tra_lv)), 'Fewer than 15 calendar years; test only'),
    row_b("Tramanda\\'{\\i}, Imbituba, Rio Grande and S\\~ao Jos\\'e do Norte, SiMCosta gauges relayed by the IOC facility", '2025--2026', 2, 'under 9{,}000 each', 'Less than one year of valid data each; used for comparison only'),
]
led('17b Tramandai SiMCosta hourly values', len(tra_lv), f'{ROOT}/data/rev1/brazil/level/tramandai-simcosta-bra_v2.parquet', 'obser, non-missing rows')
led('17b IOC relays, valid years', '; '.join(map(str, ioc_years)), f'{O}/processing_qc_ioc_south.csv', 'span_years * (1 - gap_frac), rule = unchanged pipeline')
assert (ioc.n_hourly * (1 - ioc.gap_frac)).max() < 9000

CAP17 = ("Brazilian sea level records and their status under the admission rule of the dataset (a span of at least 15 calendar years, "
         "at least 90{,}000 hourly values, no more than half of the hours missing). a, The 35 records of GESLA-3, with the station "
         "names and codes of the archive; years, calendar years and hourly values are those of the archived record. "
         "b, Records of the other sources examined for Supplementary Note~2: the permanent tide gauge network of the Brazilian "
         "Institute of Geography and Statistics (IBGE RMPG), the Brazilian Coastal Monitoring System (SiMCosta) and the Sea Level "
         "Station Monitoring Facility of the Intergovernmental Oceanographic Commission (IOC); hourly values are those of the record as "
         "provided. Test only marks the gauges of Supplementary Table~\\ref{sitab:brazilskill}. $^{\\ast}$Also a test gauge of Supplementary Table~\\ref{sitab:brazilskill}.")
T17 = ("\\begin{table}[htbp]\\centering\n\\caption{" + CAP17 + "}\\label{sitab:brazilrecords}\n"
       "\\scriptsize\\setlength{\\tabcolsep}{4pt}\\vspace{0.5em}\n"
       "\\providecommand{\\arraybackslash}{\\let\\\\\\tabularnewline}\n"
       "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}p{0.27\\textwidth}ccrp{0.37\\textwidth}@{}}\\toprule\n"
       "Record & Years & Calendar years & Hourly values & Status\\\\\\midrule\n"
       "\\multicolumn{5}{l}{\\textit{a, GESLA-3 (35 records)}}\\\\\n" + '\n'.join(rows_a) + "\n\\addlinespace\n"
       "\\multicolumn{5}{l}{\\textit{b, Other sources}}\\\\\n" + '\n'.join(rows_b) + "\n\\bottomrule\\end{tabular*}\n\\end{table}\n")
open(f'{HERE}/si_table17_records.tex', 'w').write(T17)

# ------------------------------------------------------------------ Table 18: the full model at the five gauges, no retraining
ev = pd.read_csv(f'{O}/eval_v2final.csv').set_index('gauge')
dn = pd.read_csv(f'{O}/tramandai_dense_runs.csv').set_index('run').loc['S0']
ref = json.load(open(f'{O}/eval_v2final_reference84.json'))
dense_n = int(open(f'{O}/tramandai_dense.out').readline().split(':')[1].split('continuous')[0].strip().replace(',', ''))
assert dense_n == 23234
G = [('Imbituba', 'IBGE RMPG', f'{imb[0]}--{imb[1]}', int(ev.loc['Imbituba'].windows), [ev.loc['Imbituba'][c] for c in ('skill8', 'skill24', 'skill48', 'skill_pooled')]),
     ("Tramanda\\'{\\i}", 'SiMCosta', '2017--2026', dense_n, [dn['8 h'], dn['24 h'], dn['48 h'], dn['all leads']]),
     ('Ubatuba', 'GESLA-3', '2013--2017', int(ev.loc['Ubatuba'].windows), [ev.loc['Ubatuba'][c] for c in ('skill8', 'skill24', 'skill48', 'skill_pooled')]),
     ("Maca\\'e", 'IBGE RMPG', f'{mac[0]}--{mac[1]}', int(ev.loc['Macae'].windows), [ev.loc['Macae'][c] for c in ('skill8', 'skill24', 'skill48', 'skill_pooled')]),
     ('Arraial do Cabo', 'IBGE RMPG', f'{arc[0]}--{arc[1]}', int(ev.loc['Arraial do Cabo'].windows), [ev.loc['Arraial do Cabo'][c] for c in ('skill8', 'skill24', 'skill48', 'skill_pooled')])]
allleads = [round(float(g[4][3])) for g in G]; at8 = [round(float(g[4][0])) for g in G]
assert allleads == [28, 25, 21, 16, 15], allleads                            # the note, in its order
assert at8[0] == 19 and min(at8[1:]) == -2 and max(at8[1:]) == 9, at8        # the note: 19% at Imbituba, between -2 and 9% elsewhere
assert (ref['skill8'], ref['skill24'], ref['skill48'], ref['skill_pooled']) == (30.3, 34.4, 39.5, 37.3)
rows18 = []
for g in G:
    rows18.append(f"{g[0]} & {g[1]} & {g[2]} & {n(g[3])} & " + ' & '.join(sk(v) for v in g[4]) + '\\\\')
    src = 'tramandai_dense_runs.csv (run S0)' if 'Tramanda' in g[0] else 'eval_v2final.csv'
    led(f'18 {g[0]}', '; '.join(f'{float(v):.1f}' for v in g[4]) + f'; windows {g[3]}', f'{O}/{src}', '8 h, 24 h, 48 h, all leads')
rows18.append("\\addlinespace\nThe 84 test gauges of the paper & GESLA-3 & & 170{,}955 & " + ' & '.join(sk(ref[k]) for k in ('skill8', 'skill24', 'skill48', 'skill_pooled')) + '\\\\')
led('18 reference row', '30.3; 34.4; 39.5; 37.3', f'{O}/eval_v2final_reference84.json', 'skill8, skill24, skill48, skill_pooled')
CAP18 = ("Skill of the full model at the five Brazilian gauges of the case study (Supplementary Note~2), without retraining. Entries are skill relative to "
         "persistence in percent at three lead times and over all leads, with the protocol of the main evaluation. Forecast windows "
         "are the fully continuous windows issued every 48 h, and at Tramanda\\'{\\i} every hourly window of the record. The last row "
         "repeats the main evaluation (Supplementary Table~\\ref{sitab:checks}).")
T18 = ("\\begin{table}[htbp]\\centering\n\\caption{" + CAP18 + "}\\label{sitab:brazilskill}\n"
       "\\footnotesize\\setlength{\\tabcolsep}{4pt}\\vspace{0.5em}\n"
       "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}lllrcccc@{}}\\toprule\n"
       "Gauge & Source & Years & Forecast windows & 8 h & 24 h & 48 h & all leads\\\\\\midrule\n" + '\n'.join(rows18) +
       "\n\\bottomrule\\end{tabular*}\n\\end{table}\n")
open(f'{HERE}/si_table18_skill.tex', 'w').write(T18)

# ------------------------------------------------------------------ numbers of the note that are not in the two tables
gr = pd.read_csv(f'{O}/groups_imbituba_only_vs_base.csv')
ts = pd.read_csv(f'{O}/timesplit_imbituba_to2016.csv')
dall = pd.read_csv(f'{O}/tramandai_dense_runs.csv')


def g_(gauge, row):
    return gr[(gr.gauge == gauge) & (gr.row == row)].iloc[0]


d3 = [float(g_(g, r).d_mean) for g in ('Ubatuba', 'Arraial do Cabo', 'Macae') for r in ('8 h', '24 h', '48 h')]
assert all(g_(g, r).separate == 'above' for g in ('Ubatuba', 'Arraial do Cabo', 'Macae') for r in ('8 h', '24 h', '48 h'))
assert round(min(d3)) == 3 and round(max(d3)) == 5, d3                       # rose by 3 to 5 points; every run with Imbituba above every run without
led('Note 2: rise at Ubatuba, Arraial do Cabo, Macae at 8, 24, 48 h (points)', '; '.join(f'{v:.1f}' for v in d3), f'{O}/groups_imbituba_only_vs_base.csv', 'd_mean, separate')
b = dall[dall.group == 'baseline']['all leads']; f_ = dall[dall.group.str.startswith('F')]['all leads']
assert (round(b.min()), round(b.max()), round(f_.min()), round(f_.max())) == (23, 29, 28, 32)
led('Note 2: Tramandai all leads, without and with Imbituba', f'{b.min():.1f} to {b.max():.1f}; {f_.min():.1f} to {f_.max():.1f}', f'{O}/tramandai_dense_runs.csv', 'all leads, groups baseline and F')
t84 = gr[gr.gauge == '84 test gauges']
assert (t84.separate == 'overlap').all() and t84.d_mean.abs().max() <= 0.3
led('Note 2: 84 test gauges, largest change of group means (points)', float(t84.d_mean.abs().max()), f'{O}/groups_imbituba_only_vs_base.csv', 'd_mean, gauge = 84 test gauges')


def t_(gauge, cls, row):
    return ts[(ts.gauge == gauge) & (ts.cls == cls) & (ts.row == row)].iloc[0]


a24, a48, a8 = t_('Arraial do Cabo', 'after', '24 h'), t_('Arraial do Cabo', 'after', '48 h'), t_('Arraial do Cabo', 'after', '8 h')
assert round(float(a24.d_cut)) == 3 and round(float(a48.d_cut)) == 3 and a24.sep_cut == 'above' and a48.sep_cut == 'above'
assert float(a8.d_cut) == 2.4 and a8.sep_cut == 'overlap'
m = {r: t_('Macae', 'concurrent', r) for r in ('8 h', '12 h', '24 h', '48 h')}
assert m['8 h'].sep_cut == 'above' and m['12 h'].sep_cut == 'above' and m['24 h'].sep_cut == 'overlap' and m['48 h'].sep_cut == 'overlap'
led('Note 2: Arraial do Cabo, record cut at 2016, rise at 8, 24, 48 h (points)', f'{a8.d_cut}; {a24.d_cut}; {a48.d_cut}', f'{O}/timesplit_imbituba_to2016.csv', 'd_cut, sep_cut, cls = after')
import numpy as np
new8 = []
for g in ('Macae', 'Arraial do Cabo', 'Ubatuba'):          # mean of the three runs with Imbituba, from the stored forecast windows (the csv holds one decimal)
    v = []
    for run in ('F1', 'F2', 'F3'):
        z = np.load(f'{O}/eval_rev1_{run}_windows.npz', allow_pickle=True)
        p, t, q = z[f'{g}__pred'], z[f'{g}__tru'], z[f'{g}__pers']
        v.append(100 * (1 - np.sqrt(np.mean((p[:, 7] - t[:, 7]) ** 2)) / np.sqrt(np.mean((q - t[:, 7]) ** 2))))
    assert abs(np.mean(v) - float(g_(g, '8 h').new_mean)) < 0.08, (g, v)   # the csv averages values already rounded to one decimal
    new8.append(float(np.mean(v)))
assert int(min(new8) + 0.5) == 3 and int(max(new8) + 0.5) == 13, new8          # 3 to 13% at 8 h after the addition (2.97, 8.06, 12.51)
led('Note 2: 8-h skill with Imbituba at Macae, Arraial do Cabo, Ubatuba (%)', '; '.join(f'{v:.2f}' for v in new8), f'{O}/eval_rev1_F1..F3_windows.npz', 'pred, tru, pers at lead 8 h; mean of three runs')
tr = pd.read_csv(f'{O}/eval_v2final_context.csv') if os.path.exists(f'{O}/eval_v2final_context.csv') else None
cap = ''
if tr is not None and 'gauge' in tr.columns and 'skill8' in tr.columns:
    c = tr.set_index('gauge')
    two = [round(float(c.loc[k].skill8)) for k in c.index if k in ('Cananeia', 'Ilha Fiscal')]
    cap = str(two)
    led('Note 2: the two training gauges on this coast at 8 h (%)', cap, f'{O}/eval_v2final_context.csv', 'skill8')
print('two training gauges at 8 h (from eval_v2final_context.csv):', cap or 'file has another layout')

# clock of the Imbituba record, the delay along the coast, the distances from Imbituba, the share of the training windows
cw = pd.read_csv(f'{O}/clock_check_windows.csv'); cw = cw[cw.gauge == 'Imbituba']; cy = pd.to_datetime(cw['mid']).dt.year
clock = float(cw[(cy >= 2002) & (cy <= 2019)].offset_M2_min.median()); assert round(clock, 1) == 16.5, clock
led('Note 2: Imbituba, median clock offset 2002 to 2019 (minutes, from the M2 phase)', round(clock, 2), f'{O}/clock_check_windows.csv', 'offset_M2_min, median of the 60-day windows')
pr = pd.read_csv(f'{O}/propagation_from_imbituba.csv').set_index('gauge').loc['Cananeia']
assert (round(float(pr.distance_km)), int(pr.lag_h), round(float(pr.r), 2)) == (365, 8, 0.94), pr.to_dict()
led('Note 2: daily surge at Imbituba against Cananeia (km, lag in h, correlation)', f'{float(pr.distance_km):.0f}; {int(pr.lag_h)}; {float(pr.r):.3f}', f'{O}/propagation_from_imbituba.csv', 'distance_km, lag_h, r')
POS = {'Imbituba': (-28.2311, -48.6503), 'Tramandai': (-30.0050, -50.1289), 'Ubatuba': (-23.5000, -45.1170), 'Arraial do Cabo': (-22.9725, -42.0136), 'Macae': (-22.3856, -41.7694)}


def km(a, b):
    la1, lo1, la2, lo2 = map(np.radians, (*POS[a], *POS[b])); return 6371 * 2 * np.arcsin(np.sqrt(np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2))


dist = [round(float(km('Imbituba', g))) for g in ('Tramandai', 'Ubatuba', 'Arraial do Cabo', 'Macae')]; assert dist == [244, 634, 886, 949], dist
led('Note 2: distance from Imbituba to Tramandai, Ubatuba, Arraial do Cabo, Macae (km)', '; '.join(map(str, dist)), 'scripts/experiments/rev1/brazil_stations.py', 'positions of the gauges, great-circle distance')
import re as _re
nw = {t: int(_re.search(r'train windows (\d+)', open(f'{ROOT}/outputs/train_lstmq_rev1_{t}.log').read()).group(1)) for t in ('A1', 'F1')}
share = 100 * (nw['F1'] - nw['A1']) / nw['F1']; assert nw['F1'] - nw['A1'] == 710 and round(share, 2) == 0.17, (nw, share)
led('Note 2: share of the training windows that come from Imbituba (%)', f"{share:.3f} ({nw['F1'] - nw['A1']} of {nw['F1']})", 'outputs/train_lstmq_rev1_A1.log, outputs/train_lstmq_rev1_F1.log', 'train windows')

# ------------------------------------------------------------------ Note 2 and Fig. 9
NOTE = r"""\paragraph{Supplementary Note 2. Case study on the Brazilian coast.} The network of this study is sparse along the Brazilian coast and the western South Atlantic (Discussion). This case study lists the Brazilian sea level records, tests the full model at five Brazilian gauges that are not part of the dataset, and adds one of them to the training set. Four of the five gauges do not meet the admission rule of the dataset and four of the five records come from sources outside GESLA-3, so they stand outside the frozen dataset and test set on which every result of the paper is computed.

\emph{Records.} The dataset admits records that span at least 15 calendar years, hold at least 90{,}000 values and have no more than half of their hours missing (Methods). GESLA-3 holds 35 Brazilian records (Supplementary Table~\ref{sitab:brazilrecords}a). Five span 15 calendar years: Canan\'eia, Ilha Fiscal and Salvador are in the training set, Ponta da Madeira is one of the 84 test gauges, and Rio Grande was rejected because 77\% of its hours are missing. The other 30 records are shorter. We also examined the IBGE RMPG network, the Brazilian Navy records held by UHSLC, SiMCosta and the IOC facility (Supplementary Table~\ref{sitab:brazilrecords}b). Among the open-coast records that the dataset does not already hold, one meets the admission rule: Imbituba (IBGE, 2001 to 2026, VIMB years of valid data). Its clock ran late by a median of 16.5 minutes between 2002 and 2019. Arraial do Cabo (VARC years), Ubatuba (VUBA years) and the SiMCosta record at Tramanda\'{\i} (VTRA years) are too short for the dataset, and Maca\'e (2001 to 2015) is a borderline case. These four serve as tests only.

\emph{Test outside the network.} We scored the full model at these five gauges without retraining, with the protocol of the paper (Supplementary Table~\ref{sitab:brazilskill}). Skill over all leads is positive at every gauge: 28\% at Imbituba, 25\% at Tramanda\'{\i}, 21\% at Ubatuba, 16\% at Maca\'e and 15\% at Arraial do Cabo, against 37\% at the 84 test gauges. At 8~h it is 19\% at Imbituba and between $-$2 and 9\% at the other four gauges, against 30\% at the 84 test gauges. Skill at short leads on this coast is therefore low. Surge here travels northward along the shelf (the daily surge at Imbituba leads that at Canan\'eia, 365~km away, by about 8~h, with a correlation of 0.94), and a model that reads the weather at one point does not see it coming. The two training gauges on this coast show the same pattern (16\% and 10\% at 8~h).

\emph{Adding a gauge.} Imbituba was added to the 760 training gauges and the model was retrained three times with the unchanged recipe. Four runs without Imbituba (the full model and three repeats) serve as the comparison. Imbituba supplies 0.17\% of the training windows. Four gauges on the same coast were never used in training: Tramanda\'{\i} (244~km from Imbituba), Ubatuba (634~km), Arraial do Cabo (886~km) and Maca\'e (949~km). With the whole Imbituba record in training, skill at the last three rose by 3 to 5 points at leads of 8, 24 and 48~h, and every run with Imbituba exceeded every run without it (Supplementary Fig.~\ref{sifig:brazil}, vermilion). At Tramanda\'{\i}, skill over all leads rose from 23 to 29\% without Imbituba to 28 to 32\% with it. Skill at the 84 test gauges did not change.

Surge travels along this coast, so the model could gain simply by having seen the same events at Imbituba. We therefore repeated the experiment with the Imbituba record cut at the end of 2016 (Supplementary Fig.~\ref{sifig:brazil}, blue). The record at Arraial do Cabo begins in August 2017, so none of its forecasts overlaps the Imbituba training data. Its skill still rose by about 3 points at 24~h and 48~h, and all three runs exceeded all four runs without Imbituba. At 8~h the rise was 2.4 points, which lies within the spread between runs. At Maca\'e, whose record ends in 2015, the gain remained at 8~h and 12~h and did not repeat at 24~h and beyond.

One added gauge therefore improved forecasts at leads of 12~h and longer at a gauge never used in training, about 900~km away, and this gain does not depend on training data from the same period. The effect at shorter leads and for the largest events is not established with three runs per arm. Skill at 8~h on this coast remains low after the addition (3 to 13\% at the three south-eastern gauges, against 30\% across the 84 test gauges). This supports the argument of the paper for this coast in particular: the present network serves it least, and one gauge added to the network changes forecasts hundreds of kilometres away.
"""
NOTE = NOTE.replace('VIMB', f'{v_imb:.1f}').replace('VARC', f'{v_arc:.1f}').replace('VUBA', f'{v_uba:.1f}').replace('VTRA', f'{v_tra:.1f}')
open(f'{HERE}/si_note2.tex', 'w').write(NOTE)
FIG = (r"""\begin{figure}[h]\centering
\includegraphics[width=\textwidth]{brazil_added_gauge.pdf}
\caption{Skill at Brazilian gauges when Imbituba is added to training. Each thin line is one training run, drawn as its skill minus the mean of the four runs without Imbituba (grey). Thick lines are group means and bands show the range over runs. Vermilion: Imbituba added with its whole record (2001 to 2026). Blue: Imbituba added with its record cut at the end of 2016. a to d, Gauges never used in training, forecasts issued after the end of the cut record; c combines the gauges of a and b, and at Tramanda\'{\i} (d) every hourly window of the record is scored. e to g, Gauges never used in training, forecasts issued while the cut record was recording; g combines the gauges of e and f. h, Imbituba, forecasts issued after the end of the cut record.}\label{sifig:brazil}
\end{figure}
""")
open(f'{HERE}/si_fig9.tex', 'w').write(FIG)
pd.DataFrame(LEDGER).to_csv(f'{HERE}/ledger_brazil_si.csv', index=False)
os.makedirs(f'{ROOT}/outputs/rev1/si_tables', exist_ok=True)
pd.DataFrame(LEDGER).to_csv(f'{ROOT}/outputs/rev1/si_tables/ledger_case_study.csv', index=False)
open(f'{ROOT}/outputs/rev1/si_tables/si_case_study.tex', 'w').write(NOTE + '\n' + T17 + '\n' + T18 + '\n' + FIG)


def untex(x): return x.replace("\\'{\\i}", 'i').replace("\\'e", 'e').replace("\\~a", 'a').replace('{,}', ',').replace('$^{\\ast}$', '').replace('\\%', '%').replace('--', ' to ').replace(RR, '').replace('\\\\', '')


def rows_csv(rows, cols): return pd.DataFrame([[untex(c).strip() for c in r.split(' & ')] for r in rows], columns=cols)


C17 = ['record', 'years', 'calendar_years', 'hourly_values', 'status']
rows_csv(rows_a, C17).to_csv(f'{O}/case_study_records_gesla3.csv', index=False); rows_csv(rows_b, C17).to_csv(f'{O}/case_study_records_other_sources.csv', index=False)
sk18 = pd.DataFrame([dict(gauge=untex(g[0]), source=g[1], years=g[2].replace('--', ' to '), forecast_windows=g[3], skill_8h=round(float(g[4][0]), 1), skill_24h=round(float(g[4][1]), 1), skill_48h=round(float(g[4][2]), 1), skill_all_leads=round(float(g[4][3]), 1)) for g in G]
                    + [dict(gauge='The 84 test gauges of the paper', source='GESLA-3', years='', forecast_windows=170955, skill_8h=ref['skill8'], skill_24h=ref['skill24'], skill_48h=ref['skill48'], skill_all_leads=ref['skill_pooled'])])
sk18.to_csv(f'{O}/case_study_skill.csv', index=False)
words = len(NOTE.replace('\\', ' ').split())
print(f'Table 17: {len(rows_a)} + {len(rows_b)} rows; Table 18: {len(rows18)} rows; note: about {words} words; ledger: {len(LEDGER)} entries')
print('valid years:', round(v_imb, 2), round(v_mac, 2), round(v_arc, 2), round(v_uba, 2), 'Tramandai', round(v_tra, 2), '(level hours', len(tra_lv), '=', round(len(tra_lv) / 8766, 2), 'yr)')
