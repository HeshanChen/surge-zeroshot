import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..'))
#!/usr/bin/env python3
"""Eight supplementary tables written from the result files. No experiment, model run or download happens here.

  python3 scripts/experiments/rev1/make_si_tables.py
  -> outputs/rev1/si_tables/si_new_tables.tex      eight table environments (sitab:abs, checks, season, oper, comp, warn,
                                                   forcing, sep) and nothing else
  -> outputs/rev1/si_tables/ledger_si_tables.csv   one row per printed number: table, row, column, printed, unrounded,
                                                   source_file, source_filter, source_column, check_value, note

Where the numbers come from
  Every result number is read from a CSV file (outputs/rev1/*.csv; each table function names its files and the lines of the
  scripts that define the columns) or computed from the columns of one. No result is typed in. The typed numbers are
  constants of the method and of the design that appear in labels and captions (lead times, percentiles, years, 500 km,
  4,000 resamples); each has a ledger row "labels and caption" with the script that fixes it. Counts written as words
  (ten gauges, five runs) are counted from the files as well.

Rounding
  A number is rounded once, half away from zero, from the most precise value the CSV files hold.
  * "unrounded" in the ledger is the cell of the summary CSV, in the unit printed.
  * Where a per-gauge or per-window CSV holds the same quantity at full precision, the script recomputes it, checks that it
    agrees with the summary cell at the precision of that cell, and rounds the recomputed value ("check_value"). This
    decides the last digit when the summary cell sits exactly on a rounding boundary (34.55 printed with one decimal).
    Rates that the summary file gives with their counts (warning scores, observed frequencies) are rounded from the counts.
  * A cell on a rounding boundary that no file settles is rounded half away from zero, marked in the ledger note and listed
    at the end of the run.

Checks made on every run (exit code 1 if one fails): files that hold the same quantity agree; recomputed values agree with
the summary cells; the season table reproduces the evaluation logs of the single years and of both years
(outputs/eval_gefs_season_2012.log, _2017.log, eval_gefs_season.log); no banned word, plus sign or em-dash is in the tables;
every number in a table is in the ledger rows of that table.

To change: the captions are in CAPTION below; the switches follow them.
"""
import os, re, sys, csv
from decimal import Decimal, ROUND_HALF_UP, ROUND_HALF_DOWN
import numpy as np, pandas as pd

ROOT = _ROOT
TEX_OUT = 'outputs/rev1/si_tables/si_new_tables.tex'
LEDGER_OUT = 'outputs/rev1/si_tables/ledger_si_tables.csv'
SEASON_LOGS = {'2012': 'outputs/eval_gefs_season_2012.log', '2017': 'outputs/eval_gefs_season_2017.log', 'both years': 'outputs/eval_gefs_season.log'}      # scripts/experiments/eval_gefs_season.py

# ---------------------------------------------------------------------------------------------------------------- switches
USE_PER_GAUGE_TABLES = True      # also read outputs/eval_full_lstmq_*_cont.csv, outputs/eval_gefs_season_*.csv and the per-gauge and
                                 # per-window CSV files of outputs/rev1 to (a) settle the last printed digit and (b) fill the few
                                 # cells that no summary CSV holds; every such use first reproduces the summary cells it can
EXISTING_TABLE_FALLBACK = True   # cells of the season table that no CSV holds are read from the evaluation logs (SEASON_LOGS)
RMSE_DECIMALS_ABS = 1            # sitab:abs, RMSE in cm
RMSE_DECIMALS_OPER = 2           # sitab:oper, RMSE in cm (in both blocks two rows differ by less than 0.1 cm at some lead)

# ---------------------------------------------------------------------------------------------------------------- captions
# Two to five sentences each. A name in braces is filled by the table function with a number read from a CSV file or with a
# constant of the method (ledger rows "caption" and "labels and caption"). The wording can be changed here.
CAPTION = {
    'sitab:abs': (
        'Error of the model and of {n_references} reference forecasts at the {gauges} test gauges, on the {windows} forecast windows of the main evaluation. '
        'a, RMSE in cm as the mean of the gauges, at {n_leads} lead times and over all leads, and the normalized Nash-Sutcliffe efficiency (NNSE) of persistence and of the model. '
        'Climatology is the mean of the gauge record; damped persistence moves the last observation towards that mean with one coefficient per lead time fitted on the training gauges; '
        'the inverse barometer plus wind regression is fitted on the record of each test gauge and does not use the last observation; a further regression starts from the last observation and is fitted '
        'on the {context_hours} h before each forecast, with a configuration chosen on the validation gauges. '
        'b, Percentage by which the RMSE of the model is lower than that of each reference forecast, and the number of gauges where the model has the lower RMSE. '
        'Intervals are 95\\% intervals from a bootstrap over {regions} ocean regions with {resamples} resamples.'),
    'sitab:checks': (
        'Checks of the main evaluation at the test gauges. '
        'Entries are skill relative to persistence in percent, from the mean RMSE of the gauges, at {n_leads} lead times, over all leads, and at 8 h in storm windows, '
        "which are the forecast windows whose observed maximum reaches the gauge's 99.9th percentile. "
        'An entry of the form x to y gives the lowest and the highest value of the training runs of that row. '
        'The constants of a gauge are the standard deviation of its surge and the mean and standard deviation of its weather input; they come from the whole record in the first and last block, '
        'from the years outside 2012 to 2014 in the second block, and from the other half of the record in the third block, where each record is cut at its midpoint. '
        'The interval of the difference is a 95\\% interval from a bootstrap over {regions} ocean regions with {resamples} resamples.'),
    'sitab:season': (
        'The model driven by forecast forcing, the control member of the GEFSv12 reforecast at every 00~UTC cycle of {year1} and {year2}, compared with the same model with reanalysis forcing '
        'and with persistence on the same windows, at the test gauges with continuous records. '
        'Skill is relative to persistence, in percent, from the mean RMSE of the gauges. '
        "Storm windows are the windows whose observed maximum reaches the gauge's 99.9th percentile, and their RMSE is over all leads; "
        'peak capture is the point forecast at the hour of the observed peak as a share of the peak height, and peak covered is the share of storm windows whose true peak lies under the 99th-percentile envelope. '
        'Where a cell holds two or three values, they follow the order given in the row label. '
        'For the last column the forecast wind and pressure were first rescaled to the reanalysis with a linear fit at each gauge, with the coefficients for each year fitted on the other year.'),
    'sitab:oper': (
        'RMSE of the model and of operational surge forecasts on the same 00~UTC forecast cycles, in cm, as the mean of the gauges. '
        'The operational models are ESTOFS of the US National Oceanic and Atmospheric Administration and the surge model of the UK Met Office (Met Office model). '
        'The model reads {context_hours} h of observed surge and reanalysis weather up to issue time and then the operational GEFS forecast of the same cycle, as archived or rescaled to the reanalysis '
        'with a linear fit at each gauge; in the row with reanalysis forcing the reanalysis replaces the forecast weather. '
        'Each operational forecast is given as archived and shifted by its mean error over the {shift_hours} hours before issue time.'),
    'sitab:comp': (
        'Skill of models trained on {training_gauges} gauges of different composition. '
        'Entries are skill relative to persistence in percent, from the mean RMSE of the test gauges of a group, and give the lowest and the highest value of the training runs of a row. '
        'a, {n_diverse} training sets drawn from many countries and {n_two} runs with the gauges of the United States and Japan. '
        'b, {n_narrow} training sets without any gauge on a continental shelf wider than {wide_km} km, and {n_matched} sets with the same number of gauges from each of the same countries and any shelf width.'),
    'sitab:warn': (
        'Warning scores of the full model at the {gauges} test gauges. '
        'a, Probability of detection (POD), false alarm ratio (FAR) and critical success index (CSI), where an event is an hour with observed surge at or above the threshold, '
        'a warning is a forecast at or above the threshold at the same hour, and hits, misses and false alarms are summed over the gauges. '
        'b, Pinball loss of the two percentile forecasts, from the mean loss of the gauges. '
        "c, Storm windows are the forecast windows whose observed maximum reaches the gauge's 99.9th percentile. "
        'd, The forecast probability is below 1\\% where the threshold lies above the 99th percentile forecast, 1 to 10\\% where it lies between the two percentile forecasts, '
        'and 10\\% or more where it lies at or below the 90th percentile forecast.'),
    'sitab:forcing': (
        'Checks of the weather input of the full model. '
        'Skill is relative to persistence, in percent, from the mean RMSE of the gauges; differences of skill are in percentage points, and a statement that the RMSE is lower gives the change '
        'in percent of the RMSE of the comparison. '
        'Values in parentheses are 95\\% intervals from a bootstrap over {regions} ocean regions. '
        "Storm windows are the forecast windows whose observed maximum reaches the gauge's 99.9th percentile; peak capture is the point forecast at the hour of the observed peak as a share "
        'of the peak height, and in the row on tropical cyclones skill is computed over all windows of a group together. '
        'The reanalysis changes its wind over land in 2017, which the first three rows examine.'),
    'sitab:sep': (
        'Separation between training and test data. '
        'Skill is relative to persistence in percent, and peak capture is the point forecast at the hour of the observed peak as a share of the peak height. '
        "a, Storm windows, which are the forecast windows whose observed maximum reaches the gauge's 99.9th percentile, in two groups; skill is computed over all windows of a group together. "
        'b, The same two groups for the windows inside 2012 to 2014, for two training runs with the same seed. '
        'c, Skill from the mean RMSE of the gauges of each class; values in parentheses are 95\\% intervals from a bootstrap over test gauges in a and over {regions} ocean regions in c, each with {resamples} resamples.'),
}

# ---------------------------------------------------------------------------------------------------------------- bookkeeping
LEDGER, CHECKS, TIES, OMITTED = [], [], [], []
_TXT, _NUM, OTHER_READ = {}, {}, set()
WORD = {2: 'two', 3: 'three', 4: 'four', 5: 'five', 6: 'six', 7: 'seven', 10: 'ten'}

def T(rel, sep=','):
    """a CSV as text, cell by cell exactly as written"""
    if rel not in _TXT: _TXT[rel] = pd.read_csv(os.path.join(ROOT, rel), dtype=str, keep_default_na=False, sep=sep)
    return _TXT[rel]
def F(rel):
    """a CSV as numbers, for means over gauges or windows"""
    if rel not in _NUM: _NUM[rel] = pd.read_csv(os.path.join(ROOT, rel))
    return _NUM[rel]
def have(rel): return os.path.exists(os.path.join(ROOT, rel))
def one(rel, **kw):
    """the single row of a CSV that matches every key"""
    df = T(rel); m = np.ones(len(df), bool)
    for k, v in kw.items(): m &= (df[k].values == v)
    assert m.sum() == 1, f'{rel}: {kw} matches {int(m.sum())} rows'
    return df[m].iloc[0]
def where(**kw): return '; '.join(f'{k} = {v}' for k, v in kw.items())
def chk(name, ok, detail=''): CHECKS.append((name, bool(ok), detail))
def places(s): s = str(s).strip(); return len(s.split('.')[1]) if '.' in s else 0
def unit(nd): return Decimal(1).scaleb(-nd)
def dstr(d, nd=None):
    """a Decimal as plain text; trailing zeros dropped unless nd is given"""
    if nd is not None: d = d.quantize(unit(nd), ROUND_HALF_UP)
    s = format(d, 'f')
    if nd is None and '.' in s: s = s.rstrip('0').rstrip('.')
    return '0' if s in ('-0', '') else s
def fdec(x): return Decimal(repr(float(x)))

class Cell(str):
    """LaTeX text of one number; .p is the printed value"""
    p = None

def num(t, row, col, value, nd, src, flt, column, *, scale=1, exact=None, exact_src='', bounds=None, bounds_src='', note=''):
    """Format one number for the table and enter it in the ledger.
    value   the CSV cell as text (None when the number exists only as a computation from CSV columns, given in exact)
    nd      decimals printed; scale 100 turns a fraction into percent
    exact   the same quantity recomputed at full precision from another CSV (used for rounding if it agrees with value)
    bounds  (low, high) limits of the same quantity derived from other cells, used only on a rounding boundary"""
    notes = [note] if note else []; check = ''; sc = Decimal(scale)
    if value is None or str(value).strip() == '':
        assert exact is not None, f'{t} | {row} | {col}: no value'
        x = fdec(exact); unr = dstr((x * sc).quantize(unit(6), ROUND_HALF_UP))
    else:
        v = Decimal(str(value).strip()); half = Decimal(5).scaleb(-(places(value) + 1)); x = v; unr = dstr(v * sc); used = False
        if exact is not None:
            e = fdec(exact); ok = abs(e - v) <= half + Decimal('1e-9'); check = dstr((e * sc).quantize(unit(6), ROUND_HALF_UP))
            chk(f'{t} | {row} | {col}: recomputed value agrees with the CSV cell', ok, f'CSV {v}, recomputed {check} from {exact_src}')
            if ok: x = e; used = True; notes.append(f'rounded from the value recomputed from {exact_src}')
            else: notes.append(f'value recomputed from {exact_src} disagrees with the CSV cell and was not used')
        if not used and (v * sc).quantize(unit(nd), ROUND_HALF_UP) != (v * sc).quantize(unit(nd), ROUND_HALF_DOWN):
            settled = False
            if bounds is not None:
                lo, hi = max(v - half, fdec(bounds[0])), min(v + half, fdec(bounds[1]))
                if lo <= hi and (lo * sc).quantize(unit(nd), ROUND_HALF_UP) == (hi * sc).quantize(unit(nd), ROUND_HALF_UP):
                    x = (lo + hi) / 2; settled = True; check = f'{dstr((lo * sc).quantize(unit(6), ROUND_HALF_UP))} to {dstr((hi * sc).quantize(unit(6), ROUND_HALF_UP))}'
                    notes.append(f'CSV cell on a rounding boundary; digit settled by {bounds_src}')
            if not settled:
                notes.append('CSV cell on a rounding boundary; rounded half away from zero, not settled by another file'); TIES.append((t, row, col, str(value), nd, src))
    p = (x * sc).quantize(unit(nd), ROUND_HALF_UP)
    if p == 0: p = abs(p)
    ip, _, fp = format(abs(p), 'f').partition('.')
    grp = lambda s, sep: re.sub(r'(?<=\d)(?=(\d{3})+$)', lambda m: sep, s) if len(s) > 3 else s
    body = grp(ip, '{,}') + ('.' + fp if fp else ''); txt = grp(ip, ',') + ('.' + fp if fp else '')
    LEDGER.append(dict(table=t, row=row, column=col, printed=('-' if p < 0 else '') + txt, unrounded=unr, source_file=src, source_filter=flt, source_column=column, check_value=check, note='; '.join(notes)))
    c = Cell('$-' + body + '$' if p < 0 else body); c.p = p; return c

def const(t, what, text, src, at):
    """a constant of the method that is typed here (not a result); entered in the ledger once per table"""
    LEDGER.append(dict(table=t, row='labels and caption', column=what, printed=text, unrounded=text, source_file=src, source_filter=at, source_column='', check_value='', note='constant of the method, typed in make_si_tables.py; not a result'))
    return text.replace(',', '{,}')
def labels(t, items):
    """numbers that appear only in labels (lead times, percentiles, years); one ledger row each"""
    for what, text, src, at in items: LEDGER.append(dict(table=t, row='labels and caption', column=what, printed=text, unrounded=text, source_file=src, source_filter=at, source_column='', check_value='', note='label; constant of the method or of the design, typed in make_si_tables.py; not a result'))
def omit(t, row, col, why): OMITTED.append((t, row, col, why)); return ''
def rng(a, b): return f'{a} to {b}'
def par(a, b): return f'({a} to {b})'
def stack(*lines, pos='b'): return '\\begin{tabular}[' + pos + ']{@{}c@{}}' + '\\\\'.join(lines) + '\\end{tabular}'
RR = '\\raggedright\\arraybackslash '
ARRB = '\\providecommand{\\arraybackslash}{\\let\\\\\\tabularnewline}\n'
def panel(letter, title): return '\\parbox{\\textwidth}{\\raggedright\\textbf{' + letter + '}\\quad ' + title + '}\\\\[0.3em]\n'
def table_env(label, caption, body, colsep='4pt'):
    return '\\begin{table}[htbp]\\centering\n\\caption{' + caption + '}\\label{' + label + '}\n\\footnotesize\\setlength{\\tabcolsep}{' + colsep + '}\\vspace{0.5em}\n' + body + '\\end{table}\n'
def cap(s): return s[0].upper() + s[1:]

# ---------------------------------------------------------------------------------------------------------------- per-gauge tables
PGKEY = {'4 h': ('r4', 'p4'), '8 h': ('r8', 'p8'), '12 h': ('r12', 'p12'), '24 h': ('r24', 'p24'), '48 h': ('r48', 'p48'), 'all leads': ('rmse_p', 'prmse_p'), 'storm windows 8 h': ('s8_m', 's8_p')}
def pg_file(tag): return f'outputs/eval_full_lstmq_{tag}_cont.csv'
def pg_skill(tag, col, keep=None):
    """skill of one run from its per-gauge table, as scripts/experiments/rev1/rev1_checks_figure.py: 100 * (1 - mean gauge RMSE / mean gauge
    persistence RMSE); in storm windows over the gauges that have any. Returns (value, description) or (None, '')"""
    f = pg_file(tag)
    if not (USE_PER_GAUGE_TABLES and have(f)): return None, ''
    d = F(f); m, p = PGKEY[col]
    if keep is not None: d = d[[keep(n) for n in d.stn]]
    if col.startswith('storm'): d = d.dropna(subset=[m])
    return 100 * (1 - d[m].mean() / d[p].mean()), f'{f}: 100*(1-mean({m})/mean({p})) over {len(d)} gauges'
def skill_of(d, m, p): return 100 * (1 - np.nanmean(d[m]) / np.nanmean(d[p]))

# ================================================================================================================ 1. sitab:abs
def table_abs():
    """Sources: outputs/rev1/baselines_by_lead.csv, baselines_summary.csv (scripts/experiments/rev1/baselines_eval.py) and
    baselines_context_summary.csv (scripts/experiments/rev1/baselines_context.py). Columns of the references:
      persistence          rmse_persistence   f = last observation                                (baselines_eval.py)
      climatology          rmse_climatology   f = mean of the gauge record                       
      damped persistence   rmse_damped_global f = m + rho_L (y0 - m), rho_L from the training gauges
      inverse barometer plus wind regression  rmse_reg_gauge  f = S(t0+L), S fitted at the gauge, no last observation
      regression on the 208 h before each forecast   key 'selected' of baselines_context_summary.csv (baselines_context.py)
      model                rmse_model_S0      the full model
    NNSE = 1 / (2 - NSE) per gauge and lead, mean of gauges (baselines_eval.py); not given over all leads."""
    t = 'sitab:abs'; f_bl, f_bs, f_cs, f_ck = 'outputs/rev1/baselines_by_lead.csv', 'outputs/rev1/baselines_summary.csv', 'outputs/rev1/baselines_context_summary.csv', 'outputs/rev1/checks_760.csv'
    LEADS = [('4', '4 h'), ('8', '8 h'), ('12', '12 h'), ('24', '24 h'), ('48', '48 h'), ('all', 'all leads')]
    S0 = F(pg_file('rev1_S0')) if USE_PER_GAUGE_TABLES and have(pg_file('rev1_S0')) else None
    def s0mean(col): return (float(S0[col].mean()), f"{pg_file('rev1_S0')}: mean({col}) over {len(S0)} gauges") if S0 is not None and col in S0 else (None, '')
    BYLEAD = [('persistence', 'rmse_persistence'), ('climatology', 'rmse_climatology'), ('damped persistence', 'rmse_damped_global'), ('inverse barometer plus wind regression', 'rmse_reg_gauge')]
    CTX = [('regression on the 208 h before each forecast', 'selected')]
    body_a = []
    for key, lab in LEADS:
        b = one(f_bl, lead_h=key); rl = f'a | {lab}'; cells = [lab]; L = key if key != 'all' else None
        for nm, c in BYLEAD:
            ex, es = s0mean(f'p{L}' if L else 'prmse_p') if c == 'rmse_persistence' else (None, '')
            cells.append(num(t, rl, f'RMSE (cm), {nm}', b[c], RMSE_DECIMALS_ABS, f_bl, where(lead_h=key), c, exact=ex, exact_src=es))
        for nm, k in CTX:
            r = one(f_cs, row=lab, key=k); cells.append(num(t, rl, f'RMSE (cm), {nm}', r['rmse_reference_cm'], RMSE_DECIMALS_ABS, f_cs, where(row=lab, key=k), 'rmse_reference_cm'))
        ex, es = s0mean(f'r{L}' if L else 'rmse_p'); cells.append(num(t, rl, 'RMSE (cm), model', b['rmse_model_S0'], RMSE_DECIMALS_ABS, f_bl, where(lead_h=key), 'rmse_model_S0', exact=ex, exact_src=es))
        for nm, c in (('persistence', 'nnse_persistence'), ('model', 'nnse_model_S0')):
            if b[c] == '': cells.append(omit(t, rl, f'NNSE, {nm}', f'{f_bl} has no NNSE in the row lead_h = all (the script writes NNSE by lead only)'))
            else:
                ex, es = s0mean(f'n{L}') if c == 'nnse_model_S0' else (None, ''); cells.append(num(t, rl, f'NNSE, {nm}', b[c], 3, f_bl, where(lead_h=key), c, exact=ex, exact_src=es))
        body_a.append(' & '.join(cells) + '\\\\')
        # the three files must hold the same numbers where they overlap
        for ref, c in (('persistence', 'rmse_persistence'), ('climatology', 'rmse_climatology'), ('damped_global', 'rmse_damped_global'), ('reg_gauge', 'rmse_reg_gauge')):
            s = one(f_bs, row=lab, reference=ref); chk(f'{t}: {c} at {lab} equal in baselines_by_lead.csv and baselines_summary.csv', Decimal(s['rmse_reference_cm']) == Decimal(b[c]), f"{s['rmse_reference_cm']} / {b[c]}")
        s = one(f_bs, row=lab, reference='persistence'); cm = one(f_cs, row=lab, key='persistence')
        chk(f'{t}: model RMSE at {lab} equal in the three baseline files', Decimal(s['rmse_model_cm']) == Decimal(b['rmse_model_S0']) == Decimal(cm['rmse_model_cm']), f"{s['rmse_model_cm']} / {b['rmse_model_S0']} / {cm['rmse_model_cm']}")
    # part b
    REFS = [(['persistence'], f_bs, 'reference', 'persistence'), (['climatology'], f_bs, 'reference', 'climatology'),
            (['damped persistence, coefficients', 'fitted on the training gauges'], f_bs, 'reference', 'damped_global'),
            (['inverse barometer plus wind regression', 'fitted at each gauge, without the last', 'observation'], f_bs, 'reference', 'reg_gauge'),
            (['regression on the 208 h before', 'each forecast'], f_cs, 'key', 'selected')]
    BL4 = ['8 h', '24 h', '48 h', 'all leads']; body_b = []; G = set()
    for lines, f, kc, kv in REFS:
        name = ' '.join(lines)
        for i, lab in enumerate(BL4):
            r = one(f, row=lab, **{kc: kv}); rl = f'b | {name} | {lab}'; fl = where(row=lab, **{kc: kv}); G.add(r['gauges']); ex, es = (None, '')
            if kv == 'persistence': ex, es = pg_skill('rev1_S0', lab)
            v = num(t, rl, 'RMSE of the model lower by (%)', r['model_skill_vs_reference'], 1, f, fl, 'model_skill_vs_reference', exact=ex, exact_src=es)
            lo = num(t, rl, '95% interval, lower', r['ci_lo'], 1, f, fl, 'ci_lo'); hi = num(t, rl, '95% interval, upper', r['ci_hi'], 1, f, fl, 'ci_hi')
            n = num(t, rl, 'gauges with lower model RMSE', r['gauges_model_lower'], 0, f, fl, 'gauges_model_lower')
            body_b.append(f"{lines[i] if i < len(lines) else ''} & {lab} & {v} & {par(lo, hi)} & {n}\\\\")
        body_b.append('\\addlinespace')
    assert len(G) == 1, G; fl = where(row='8 h', reference='persistence')
    g_cap = num(t, 'caption', 'test gauges', G.pop(), 0, f_bs, fl, 'gauges'); g_a = num(t, 'a | heading', 'test gauges', one(f_bs, row='8 h', reference='persistence')['gauges'], 0, f_bs, fl, 'gauges'); g_b = num(t, 'b | column heading', 'test gauges', one(f_bs, row='8 h', reference='persistence')['gauges'], 0, f_bs, fl, 'gauges')
    ck = one(f_ck, scoring='whole record, scalars from the whole record', run='S0 (submitted model)')
    nwin = num(t, 'caption', 'forecast windows', ck['windows'], 0, f_ck, where(scoring='whole record, scalars from the whole record', run='S0 (submitted model)'), 'windows', note='scripts/experiments/rev1/baselines_eval.py scores the windows of this evaluation (it stops if they differ)')
    h208 = const(t, 'hours of record read before each forecast', '208', 'scripts/experiments/rev1/baselines_context.py', 'docstring')
    reg = const(t, 'ocean regions of the bootstrap', '11', 'scripts/experiments/rev1/baselines_eval.py', 'docstring'); nb = const(t, 'bootstrap resamples', '4,000', 'scripts/experiments/rev1/baselines_eval.py', 'docstring')
    head_a = (' & \\multicolumn{6}{c}{RMSE (cm)} & \\multicolumn{2}{c}{NNSE}\\\\\\cmidrule(lr){2-7}\\cmidrule(lr){8-9}\n'
              'Lead time & persistence & climatology & ' + stack('damped', 'persistence') + ' & ' + stack('inverse', 'barometer plus', 'wind regression') + ' & ' + stack('regression on', f'the {h208} h before', 'each forecast')
              + ' & model & persistence & model\\\\\\midrule\n')
    a = panel('a', f'Mean RMSE of the {g_a} test gauges and NNSE') + '\\begin{tabular}{lcccccccc}\\toprule\n' + head_a + '\n'.join(body_a) + '\n\\bottomrule\\end{tabular}\\\\[1.0em]\n'
    b = (panel('b', 'RMSE of the model relative to each reference forecast') + '\\begin{tabular}{llccc}\\toprule\nReference forecast & Lead time & ' + stack('RMSE of the model', 'lower by (\\%)') + ' & 95\\% interval & '
         + stack('Gauges with lower', f'model RMSE (of {g_b})') + '\\\\\\midrule\n' + '\n'.join(body_b[:-1]) + '\n\\bottomrule\\end{tabular}\n')
    caption = CAPTION[t].format(n_references=WORD[len(REFS)], gauges=g_cap, windows=nwin, n_leads=WORD[len(LEADS) - 1], context_hours=h208, regions=reg, resamples=nb)
    labels(t, [('lead times shown (h)', '4, 8, 12, 24, 48', f_bl, 'rows lead_h = 4, 8, 12, 24, 48 (part b: rows 8 h, 24 h, 48 h of the two summary files)'), ('level of the intervals (%)', '95', 'scripts/experiments/rev1/baselines_eval.py', '2.5th and 97.5th percentile of the bootstrap')])
    return table_env(t, caption, a + b, colsep='3pt')

# ================================================================================================================ 2. sitab:checks
def table_checks():
    """Source: outputs/rev1/checks_760.csv (scripts/experiments/rev1/rev1_checks_figure.py): skill = 100 * (1 - mean gauge RMSE / mean gauge
    persistence RMSE); 'storm windows 8 h' = the same ratio at 8 h inside windows whose true 48-h maximum reaches the gauge's
    99.9th percentile, over the gauges that have such windows. Rows of that file used here: S0 full model; A1-A3 seeds 1-3;
    B1 trained without 2012-2014; 'inside 2012-2014, scalars from outside those years';
    'scalars from the other half of each record' with its paired difference and region-block interval.
    Last row: outputs/rev1/mask_retrain_summary.csv, run M1, evaluation a (scripts/experiments/rev1/mask_retrain_summary.py);
    48 h from mask_retrain_pairs.csv; 4 h and 12 h only in the per-gauge table of that run."""
    t = 'sitab:checks'; f = 'outputs/rev1/checks_760.csv'; f_m = 'outputs/rev1/mask_retrain_summary.csv'; f_mp = 'outputs/rev1/mask_retrain_pairs.csv'; f_s = 'outputs/rev1/summary.tsv'
    S1, S2, S3 = 'whole record, scalars from the whole record', 'inside 2012-2014, scalars from outside those years', 'scalars from the other half of each record'
    COLS = ['4 h', '8 h', '12 h', '24 h', '48 h', 'all leads', 'storm windows 8 h']; CN = {c: c for c in COLS}; CN['storm windows 8 h'] = 'storm windows at 8 h'
    RUN = {'S0': 'S0 (submitted model)', 'A1': 'A1 (seed 1)', 'A2': 'A2 (seed 2)', 'A3': 'A3 (seed 3)', 'B1': 'B1 (trained without 2012-2014)'}
    SUF = {S1: '', S2: '_y1214', S3: '_crossfit'}
    def single(rl, scoring, k):
        r = one(f, scoring=scoring, run=RUN[k]); out = []
        for c in COLS:
            ex, es = pg_skill(f'rev1_{k}{SUF[scoring]}', c)
            if r[c] == '':                                   # the file leaves the storm column of this scoring empty; summary.tsv holds it
                s = one(f_s, tag=f'lstmq_rev1_{k}{SUF[scoring]}_cont') if have(f_s) and f'lstmq_rev1_{k}{SUF[scoring]}_cont' in T(f_s, sep='\t').tag.values else None
                if s is None and ex is None: out.append(omit(t, rl, CN[c], f'{f} leaves this cell empty')); continue
                out.append(num(t, rl, CN[c], s['storm8'] if s is not None else None, 1, f_s if s is not None else es.split(':')[0], where(tag=s['tag']) if s is not None else 'all gauges with storm windows', 'storm8' if s is not None else es.split(': ')[1], exact=ex, exact_src=es, note=f'{f} leaves this cell empty'))
            else: out.append(num(t, rl, CN[c], r[c], 1, f, where(scoring=scoring, run=RUN[k]), c, exact=ex, exact_src=es))
        return out
    def spread(rl, scoring, keys, lo_run=None, hi_run=None):
        """lowest to highest over runs; from the rows 'baseline minimum' and 'baseline maximum' when all four runs are asked"""
        out = []
        for c in COLS:
            vals = {k: Decimal(one(f, scoring=scoring, run=RUN[k])[c]) for k in keys}; ex = {k: pg_skill(f'rev1_{k}{SUF[scoring]}', c) for k in keys}
            order = lambda k: (ex[k][0] if ex[k][0] is not None else float(vals[k]), k); kmin, kmax = min(keys, key=order), max(keys, key=order)
            chk(f'{t}: {rl}, {c}: lowest and highest run agree between the CSV cells and the per-gauge tables', vals[kmin] == min(vals.values()) and vals[kmax] == max(vals.values()), f'{kmin} {vals[kmin]}, {kmax} {vals[kmax]}')
            cells = []
            for end, k, agg in (('lowest', kmin, lo_run), ('highest', kmax, hi_run)):
                if agg is not None:
                    r = one(f, scoring=scoring, run=agg); chk(f'{t}: {rl}, {c}: row {agg} equals the {end} of the four runs', Decimal(r[c]) == vals[k], f'{r[c]} / {vals[k]}')
                    cells.append(num(t, rl, f'{CN[c]}, {end}', r[c], 1, f, where(scoring=scoring, run=agg), c, exact=ex[k][0], exact_src=ex[k][1], note=f'{end} run: {RUN[k]}'))
                else: cells.append(num(t, rl, f'{CN[c]}, {end}', one(f, scoring=scoring, run=RUN[k])[c], 1, f, where(scoring=scoring, run=RUN[k]), c, exact=ex[k][0], exact_src=ex[k][1], note=f'{end} of ' + ', '.join(RUN[x] for x in keys)))
            out.append(stack(f'{cells[0]} to', str(cells[1]), pos='t'))
        return out
    def heading(scoring, text, extra=''):
        r = one(f, scoring=scoring, run=RUN['S0']); fl = where(scoring=scoring, run=RUN['S0']); hl = f'heading | {text}'
        return (f"\\multicolumn{{8}}{{l}}{{\\textit{{{text} ({num(t, hl, 'gauges', r['gauges'], 0, f, fl, 'gauges')} gauges, {num(t, hl, 'forecast windows', r['windows'], 0, f, fl, 'windows')} forecast windows, "
                f"{num(t, hl, 'storm windows', r['storm_windows'], 0, f, fl, 'storm_windows')} storm windows){extra}}}}}\\\\")
    L = lambda s: RR + s
    rows = [heading(S1, 'All years scored')]
    rows.append(L('Full model') + ' & ' + ' & '.join(single('all years scored | full model', S1, 'S0')) + '\\\\')
    SEEDS, FOUR = ['A1', 'A2', 'A3'], ['S0', 'A1', 'A2', 'A3']
    rows.append(L(f'{cap(WORD[len(SEEDS)])} further training runs, random seeds 1 to 3') + ' & ' + ' & '.join(spread('all years scored | further training runs, random seeds 1 to 3', S1, SEEDS)) + '\\\\')
    rows.append(L(f'All {WORD[len(FOUR)]} runs') + ' & ' + ' & '.join(spread('all years scored | all runs of the final configuration', S1, FOUR, 'baseline minimum', 'baseline maximum')) + '\\\\')
    rows.append(L('One run trained without the years 2012 to 2014') + ' & ' + ' & '.join(single('all years scored | one run trained without the years 2012 to 2014', S1, 'B1')) + '\\\\')
    rows += ['\\addlinespace', heading(S2, 'Only 2012 to 2014 scored')]
    rows.append(L(f'{cap(WORD[len(FOUR)])} runs trained on those years') + ' & ' + ' & '.join(spread('only 2012 to 2014 scored | runs trained on those years', S2, FOUR, 'baseline minimum', 'baseline maximum')) + '\\\\')
    rows.append(L('Run trained without 2012 to 2014') + ' & ' + ' & '.join(single('only 2012 to 2014 scored | run trained without 2012 to 2014', S2, 'B1')) + '\\\\')
    rows += ['\\addlinespace', heading(S3, 'Constants from the other half of each record')]
    rows.append(L('Full model') + ' & ' + ' & '.join(single('constants from the other half of each record | full model', S3, 'S0')) + '\\\\')
    d, lo, hi = (one(f, scoring=S3, run=r) for r in ('minus whole-record scalars', '95% interval, lower', '95% interval, upper')); rl = 'constants from the other half of each record | difference from the full model with all years scored'
    rows.append(L('Difference from the full model in the first block (points)') + ' & ' + ' & '.join(num(t, rl, CN[c], d[c], 2, f, where(scoring=S3, run='minus whole-record scalars'), c) for c in COLS) + '\\\\')
    rows.append(L('95\\% interval of the difference') + ' & ' + ' & '.join(stack('(' + num(t, rl, f'{CN[c]}, 95% interval, lower', lo[c], 2, f, where(scoring=S3, run='95% interval, lower'), c) + ' to', num(t, rl, f'{CN[c]}, 95% interval, upper', hi[c], 2, f, where(scoring=S3, run='95% interval, upper'), c) + ')', pos='t') for c in COLS) + '\\\\')
    # run with the mask restricted to catalogue-confirmed tsunamis
    m = one(f_m, **{'Unnamed: 0': 'M1'}); assert m['evaluation'].startswith('a:'), m['evaluation']; rl = 'seismic mask restricted to catalogue-confirmed tsunamis in training | one training run'; cells = []
    for c in COLS:
        ex, es = pg_skill('rev1_M1', c); mc = {'8 h': '8 h', '24 h': '24 h', 'all leads': 'all leads', 'storm windows 8 h': 'storm 8 h'}.get(c)
        if mc is not None: cells.append(num(t, rl, CN[c], m[mc], 1, f_m, 'first column = M1; evaluation = a: manuscript mask at test', mc, exact=ex, exact_src=es))
        elif c == '48 h': p = one(f_mp, evaluation='M1 minus A1, manuscript mask at test', lead='48 h'); cells.append(num(t, rl, CN[c], p['skill_A'], 1, f_mp, where(evaluation='M1 minus A1, manuscript mask at test', lead='48 h'), 'skill_A', exact=ex, exact_src=es))
        elif ex is not None: cells.append(num(t, rl, CN[c], None, 1, es.split(':')[0], f'all {len(F(pg_file("rev1_M1")))} gauges', es.split(': ')[1], exact=ex, note='no summary CSV holds this lead for this run; the same computation reproduces its other cells (see the checks of this row)'))
        else: cells.append(omit(t, rl, CN[c], 'no summary CSV holds this lead for the run with the restricted mask'))
    rows += ['\\addlinespace', '\\multicolumn{8}{l}{\\textit{Seismic mask restricted to catalogue-confirmed tsunamis in training, all years scored}}\\\\', L('One training run') + ' & ' + ' & '.join(cells) + '\\\\']
    reg = const(t, 'ocean regions of the bootstrap', '11', 'scripts/experiments/rev1/rev1_checks_figure.py', 'ten named regions and one for all other gauges; scripts/experiments/rev1/rev1_summary.py docstring'); nb = const(t, 'bootstrap resamples', '4,000', 'scripts/experiments/rev1/rev1_checks_figure.py', 'docstring; B = 4000')
    head = ' & 4 h & 8 h & 12 h & 24 h & 48 h & all leads & ' + stack('storm windows', 'at 8 h') + '\\\\\\midrule\n'
    body = ARRB + '\\begin{tabular}{p{0.28\\textwidth}ccccccc}\\toprule\n' + head + '\n'.join(rows) + '\n\\bottomrule\\end{tabular}\n'
    caption = CAPTION[t].format(n_leads=WORD[len(COLS) - 2], regions=reg, resamples=nb)
    labels(t, [('lead times shown (h)', '4, 8, 12, 24, 48', f, 'columns 4 h, 8 h, 12 h, 24 h, 48 h; storm windows 8 h'), ('percentile of surge that defines a storm window', '99.9', 'scripts/eval_full.py', 'PEAKP = 99.9'), ('years withheld from training in one run', '2012 to 2014', f, 'scoring = inside 2012-2014, scalars from outside those years'),
               ('random seeds of the three further runs', '1 to 3', f, 'run = A1 (seed 1), A2 (seed 2), A3 (seed 3)'), ('level of the interval (%)', '95', 'scripts/experiments/rev1/rev1_checks_figure.py', '2.5th and 97.5th percentile of the bootstrap')])
    return table_env(t, caption, body, colsep='4pt')

# ================================================================================================================ 3. sitab:season
def old_season_table():
    """the season table as printed at the end of the logs of scripts/experiments/eval_gefs_season.py (SEASON_LOGS):
    [(line, [numbers of 2012], [2017], [both years])], one entry per row of the table"""
    LINES = ['gauges evaluated', 'windows', 'storm windows', 'pooled RMSE skill vs persistence', '8-h skill', '48-h skill', 'gauges where the model beats persistence, pooled (reanalysis)',
             'storm-window RMSE (all leads)', 'peak capture at the true peak hour', 'q99 above the true peak']
    S_ = r'([-+]?\d+(?:\.\d+)?)'; cols = []
    for k in ('2012', '2017', 'both years'):
        OTHER_READ.add(SEASON_LOGS[k]); tx = open(os.path.join(ROOT, SEASON_LOGS[k]), encoding='utf-8').read(); tx = tx[tx.rindex('SEASON-SCALE REAL-FORECAST FORCING'):]
        def g(pat): m = re.search(pat, tx); assert m, (SEASON_LOGS[k], pat[:60]); return [Decimal(x) for x in m.groups()]
        cols.append([g(r'gauges evaluated (\d+);'), g(r'; windows (\d+) '), g(r'storm windows \(p99\.9\) (\d+)'), g(r'pooled RMSE skill vs persistence \(gauge-mean\): reanalysis ' + S_ + r'% \| GEFS ' + S_ + '%'),
                     g(r'8-h skill: reanalysis ' + S_ + r'% \| GEFS ' + S_ + '%'), g(r'48-h skill: reanalysis ' + S_ + r'% \| GEFS ' + S_ + '%'), g(r'persistence: pooled (\d+)/(\d+),.*?\(reanalysis: (\d+)/(\d+),'),
                     g(r'storm-window RMSE \(all leads\): reanalysis ' + S_ + r' \| GEFS ' + S_ + r' \| persistence ' + S_ + ' cm'), g(r'peak capture at the true peak hour \(n=\d+ storm windows\): reanalysis ' + S_ + r' \| GEFS ' + S_ + r' \| persistence ' + S_),
                     g(r'q99 above the true peak: reanalysis ' + S_ + r'% \| GEFS ' + S_ + '%')])
    return [(LINES[i], [c[i] for c in cols]) for i in range(10)]

def table_season():
    """The season table (forecast forcing of 2012 and 2017) with a fourth column for the forecast forcing rescaled to the reanalysis.
    Sources: single years, outputs/eval_gefs_season_2012.csv, _2017.csv and their _perlead.csv (scripts/experiments/eval_gefs_season.py);
    both years, outputs/rev1/baselines_gefs.csv, baselines_gefs_per_gauge.csv, baselines_gefs_by_lead.csv,
    baselines_gefs_peak_capture.csv (scripts/experiments/rev1/baselines_gefs.py; suffix gcal = rescaled forcing) and gefs_ops_peaks.csv
    (scripts/experiments/rev1/gefs_ensemble.py: share of storm windows with the 99th percentile forecast at or above the
    peak at the peak hour). Storm-window RMSE over all leads = sqrt(mean over the 48 leads of the squared per-lead storm RMSE),
    because every lead holds the same windows (eval_gefs_season.py: SEs / Ns). The 2017 values of the last two rows are also
    in outputs/rev1/gefs_ensemble_envelope.csv; the 2012 values and the persistence value of 2017 are in no CSV and are read from
    outputs/eval_gefs_season_2012.log and _2017.log."""
    t = 'sitab:season'; OLD = old_season_table(); COLN = ['2012', '2017', 'both years']; NEW = 'both years, forecast forcing rescaled to the reanalysis'
    f_pg, f_sm, f_bl, f_pk, f_op, f_en = ('outputs/rev1/' + x for x in ('baselines_gefs_per_gauge.csv', 'baselines_gefs.csv', 'baselines_gefs_by_lead.csv', 'baselines_gefs_peak_capture.csv', 'gefs_ops_peaks.csv', 'gefs_ensemble_envelope.csv'))
    RL = ['gauges with continuous records', 'forecast windows', 'storm windows', 'skill over all leads (%)', 'skill at 8 h (%)', 'skill at 48 h (%)', 'gauges outperforming persistence', 'RMSE in storm windows (cm)', 'peak capture (%)', 'storm peaks at or below the 99th percentile forecast (%)']
    def same(i, j, cells, scale=1):
        """do the printed numbers equal the evaluation log (row i, column j) at the precision of that log? (not asked where a cell was left out)"""
        if not all(isinstance(c, Cell) for c in cells): return False
        old = OLD[i][1][j]; new = [c.p / scale for c in cells]; ok = len(old) == len(new) and all(o == n.quantize(unit(places(o)), ROUND_HALF_UP) if scale == 1 else o == n for o, n in zip(old, new))
        chk(f'{t}: {RL[i]}, {COLN[j]}: reproduces the evaluation log', ok, f'log {[str(o) for o in old]}, here {[str(n) for n in new]}'); return ok
    PARTS = {6: ['forecast forcing', 'forecast forcing, of gauges', 'reanalysis forcing', 'reanalysis forcing, of gauges'], 7: ['reanalysis forcing', 'forecast forcing', 'persistence'], 8: ['reanalysis forcing', 'forecast forcing', 'persistence']}
    def from_old(i, j, k, nd, scale=1):
        nm = COLN[j] if i < 3 else f"{COLN[j]}, {PARTS.get(i, ['reanalysis forcing', 'forecast forcing'])[k]}"
        if not EXISTING_TABLE_FALLBACK: return omit(t, RL[i], nm, 'no CSV holds this value')
        return num(t, RL[i], nm, str(OLD[i][1][j][k]), nd, SEASON_LOGS[COLN[j]], f'last block; line "{OLD[i][0]}"', f'number {k + 1} of the line', scale=scale, note='no CSV holds this value; read from the evaluation log')
    cells = [[None] * 4 for _ in range(10)]; gate = {}
    for j, y in enumerate(('2012', '2017')):                                   # ---- single years
        f_y, f_l = f'outputs/eval_gefs_season_{y}.csv', f'outputs/eval_gefs_season_{y}_perlead.csv'
        if not (USE_PER_GAUGE_TABLES and have(f_y) and have(f_l)):
            fmt = [(0, 0, 1), (0, 0, 1), (0, 0, 1), (1, 1, 1), (1, 1, 1), (1, 1, 1), (0, 0, 1), (1, 1, 1), (0, 100, 100), (0, 0, 1)]
            parts = [[from_old(i, j, k, fmt[i][0], fmt[i][1] or 1) for k in range(len(OLD[i][1][j]))] for i in range(10)]
        else:
            d, pl = F(f_y), F(f_l); n = len(d); allg = f'all {n} gauges'; sk = lambda m, i_: num(t, RL[i_], f'{y}, {m[1]}', None, 1, f_y, allg, f'100*(1-mean({m[0]}_{m[2]})/mean({m[0]}_pers))', exact=skill_of(d, f'{m[0]}_{m[2]}', f'{m[0]}_pers'))
            parts = [[num(t, RL[0], y, None, 0, f_y, 'all rows', 'number of rows', exact=n)], [num(t, RL[1], y, None, 0, f_y, allg, 'sum(n_win)', exact=int(d.n_win.sum()))], [num(t, RL[2], y, None, 0, f_y, allg, 'sum(n_storm)', exact=int(d.n_storm.sum()))]]
            for i_, c in ((3, 'rmse_p'), (4, 'r8'), (5, 'r48')): parts.append([sk((c, 'reanalysis forcing', 'era5'), i_), sk((c, 'forecast forcing', 'gefs'), i_)])
            g = lambda k, nm: num(t, RL[6], f'{y}, {nm}', None, 0, f_y, allg, f'count(rmse_p_{k} < rmse_p_pers)', exact=int((d[f'rmse_p_{k}'] < d.rmse_p_pers).sum())); tot = lambda nm: num(t, RL[6], f'{y}, {nm}, of gauges', None, 0, f_y, 'all rows', 'number of rows', exact=n)
            parts.append([g('gefs', 'forecast forcing'), tot('forecast forcing'), g('era5', 'reanalysis forcing'), tot('reanalysis forcing')])
            parts.append([num(t, RL[7], f'{y}, {nm}', None, 1, f_l, 'all 48 leads', f'sqrt(mean(storm_rmse_{k}^2))', exact=float(np.sqrt((pl[f'storm_rmse_{k}'] ** 2).mean()))) for k, nm in (('era5', 'reanalysis forcing'), ('gefs', 'forecast forcing'), ('pers', 'persistence'))])
            if y == '2017' and have(f_en):                                     # the five-member run of 2017 scored the control member and the reanalysis on the same storm windows
                e = one(f_en, forcing='as archived', envelope='point forecasts at the peak hour (99.9th percentile)'); fl = where(forcing='as archived', envelope='point forecasts at the peak hour (99.9th percentile)')
                chk(f'{t}: storm windows of 2017 equal in eval_gefs_season_2017.csv and gefs_ensemble_envelope.csv', Decimal(e['storm windows (99.9th percentile)']) == int(d.n_storm.sum()), e['storm windows (99.9th percentile)'])
                parts.append([num(t, RL[8], f'{y}, reanalysis forcing', e['peak capture reanalysis'], 0, f_en, fl, 'peak capture reanalysis', scale=100), num(t, RL[8], f'{y}, forecast forcing', e['peak capture control'], 0, f_en, fl, 'peak capture control', scale=100), from_old(8, j, 2, 0, 100)])
                cv = lambda env, nm: num(t, RL[9], f'{y}, {nm}', one(f_en, forcing='as archived', envelope=env)['covers the peak, % (99.9th percentile)'], 0, f_en, where(forcing='as archived', envelope=env), 'covers the peak, % (99.9th percentile)')
                parts.append([cv('reanalysis q99', 'reanalysis forcing'), cv('control q99', 'forecast forcing')])
            else:
                parts.append([from_old(8, j, k, 0, 100) for k in range(3)]); parts.append([from_old(9, j, k, 0, 1) for k in range(2)])
            for i in range(10): same(i, j, parts[i], 100 if i == 8 else 1)
        for i in range(10): cells[i][j] = parts[i]
    # ---- both years, and the rescaled forcing
    P = F(f_pg); n = len(P); allg = f'all {n} gauges'; j = 2
    def cnt(col, c, f_col, v): return num(t, RL[col], c, None, 0, f_pg, allg if f_col != 'number of rows' else 'all rows', f_col, exact=v)
    for i, (fc, v) in enumerate((('number of rows', n), ('sum(n_win)', int(P.n_win.sum())), ('sum(n_storm)', int(P.n_storm.sum())))):
        cells[i][2] = [cnt(i, COLN[2], fc, v)]; cells[i][3] = [cnt(i, NEW, fc, v)]
    for i, lab in ((3, 'all leads'), (4, '8 h'), (5, '48 h')):
        s = one(f_sm, row=lab); sk = lambda k, nm, c: num(t, RL[i], f'{c}, {nm}' if nm else c, s[f'skill_vs_persistence_model_{k}'], 1, f_sm, where(row=lab), f'skill_vs_persistence_model_{k}', exact=skill_of(P, f'model_{k}|{lab}', f'pers|{lab}'), exact_src=f'{f_pg}: 100*(1-mean(model_{k}|{lab})/mean(pers|{lab})) over {n} gauges')
        cells[i][2] = [sk('era5', 'reanalysis forcing', COLN[2]), sk('gefs', 'forecast forcing', COLN[2])]; cells[i][3] = [sk('gcal', '', NEW)]
    g = lambda k, nm, c: cnt(6, f'{c}, {nm}' if nm else c, f'count(model_{k}|all leads < pers|all leads)', int((P[f'model_{k}|all leads'] < P['pers|all leads']).sum())); tot = lambda nm, c: cnt(6, f'{c}, {nm}, of gauges' if nm else f'{c}, of gauges', 'number of rows', n)
    cells[6][2] = [g('gefs', 'forecast forcing', COLN[2]), tot('forecast forcing', COLN[2]), g('era5', 'reanalysis forcing', COLN[2]), tot('reanalysis forcing', COLN[2])]
    BLd = F(f_bl); st = lambda k, nm, c: num(t, RL[7], f'{c}, {nm}' if nm else c, None, 1, f_bl, 'all 48 leads', f'sqrt(mean(storm_rmse_{k}^2))', exact=float(np.sqrt((BLd[f'storm_rmse_{k}'] ** 2).mean())))
    cells[7][2] = [st('model_era5', 'reanalysis forcing', COLN[2]), st('model_gefs', 'forecast forcing', COLN[2]), st('pers', 'persistence', COLN[2])]
    pk = T(f_pk).iloc[0]; cp = lambda k, nm, c: num(t, RL[8], f'{c}, {nm}' if nm else c, pk[k], 0, f_pk, 'the single row', k, scale=100)
    cells[8][2] = [cp('model_era5', 'reanalysis forcing', COLN[2]), cp('model_gefs', 'forecast forcing', COLN[2]), cp('pers', 'persistence', COLN[2])]; cells[8][3] = [cp('model_gcal', '', NEW)]
    op = T(f_op).iloc[0]; nst = int(op['storm_windows']); chk(f'{t}: storm windows equal in gefs_ops_peaks.csv and baselines_gefs_per_gauge.csv', nst == int(P.n_storm.sum()), f'{nst} / {int(P.n_storm.sum())}')
    def cov(k, nm, c):
        col = f'q99 covers the peak, % {k}'; v = Decimal(op[col]); ks = [x for x in range(nst + 1) if (Decimal(100 * x) / nst).quantize(unit(places(op[col])), ROUND_HALF_UP) == v or (Decimal(100 * x) / nst).quantize(unit(places(op[col])), ROUND_HALF_DOWN) == v]
        ex, es = (100 * ks[0] / nst, f'the only count of {nst} storm windows that gives {op[col]}% is {ks[0]}') if len(ks) == 1 else (None, '')
        return num(t, RL[9], f'{c}, {nm}' if nm else c, op[col], 0, f_op, 'the single row', col, exact=ex, exact_src=es)
    cells[9][2] = [cov('era5', 'reanalysis forcing', COLN[2]), cov('std_gefs', 'forecast forcing', COLN[2])]
    for i in range(10): gate[i] = same(i, 2, cells[i][2], 100 if i == 8 else 1)
    # two cells of the new column are filled only if the same computation reproduces the logged values for the other forcings
    cells[6][3] = [g('gcal', '', NEW), tot('', NEW)] if gate[6] else [omit(t, RL[6], NEW, 'the count for reanalysis and forecast forcing does not reproduce the evaluation log')]
    cells[7][3] = [st('model_gcal', '', NEW)] if gate[7] else [omit(t, RL[7], NEW, 'the storm-window RMSE for reanalysis and forecast forcing does not reproduce the evaluation log')]
    cells[9][3] = [cov('std_gcal', '', NEW)]
    sl = lambda p: ' / '.join(p); fr = lambda p: f'{p[0]}/{p[1]}'
    def show(i, p):
        if not all(isinstance(c, Cell) for c in p): return sl([c for c in p if isinstance(c, Cell)])       # a cell with parts left out shows what remains
        if len(p) == 1 or i in (3, 4, 5, 7, 9): return sl(p)
        if i == 6: return f'{fr(p[:2])} ({fr(p[2:])})' if len(p) == 4 else fr(p)
        return f'{p[0]} / {p[1]} ({p[2]})'                                                     # row 8, three values
    LAB = ['Gauges with continuous records', 'Forecast windows', 'Storm windows', 'Skill (\\%) over all leads, reanalysis / forecast forcing', 'Skill (\\%) at 8 h', 'Skill (\\%) at 48 h', 'Gauges outperforming persistence, forecast forcing (reanalysis forcing)',
           'RMSE (cm) in storm windows, reanalysis / forecast forcing / persistence', 'Peak capture (\\%), reanalysis / forecast forcing (persistence)', 'Peak covered (\\%), reanalysis / forecast forcing']
    rows = [RR + LAB[i] + ' & ' + ' & '.join(show(i, cells[i][j]) for j in range(4)) + '\\\\' for i in range(10)]
    y1 = const(t, 'first year of the reforecast cycles', '2012', 'scripts/experiments/rev1/baselines_gefs.py', 'docstring'); y2 = const(t, 'second year of the reforecast cycles', '2017', 'scripts/experiments/rev1/baselines_gefs.py', 'docstring')
    body = (ARRB + '\\begin{tabular}{p{0.34\\textwidth}cccc}\\toprule\n & ' + y1 + ' & ' + y2 + ' & both years & ' + stack('both years, forecast', 'forcing rescaled', 'to the reanalysis') + '\\\\\\midrule\n' + '\n'.join(rows) + '\n\\bottomrule\\end{tabular}\n')
    caption = CAPTION[t].format(year1=y1, year2=y2)
    labels(t, [('lead times shown (h)', '8, 48', f_sm, 'rows 8 h and 48 h'), ('percentile of surge that defines a storm window', '99.9', 'scripts/experiments/rev1/baselines_gefs.py', 'PCT = 99.9'), ('percentile forecast', '99', 'scripts/experiments/rev1/gefs_ensemble.py', ''), ('issue hour of the forecast cycles (UTC)', '00', 'scripts/experiments/rev1/baselines_gefs.py', 'docstring')])
    return table_env(t, caption, body)

# ================================================================================================================ 4. sitab:oper
def table_oper():
    """Sources: outputs/rev1/estofs_summary_2021_2022.csv (scripts/experiments/rev1/estofs_compare.py: rmse_<system>_cm = mean over gauges of
    the RMSE over the cycles of each gauge) and outputs/rev1/europe_summary.csv (scripts/experiments/rev1/europe_compare.py: rows with
    reference = persistence; rmse_system_cm and rmse_reference_cm on the entries both hold). Systems:
      model_gefs      model, operational GEFS control forecast as archived     model_gefs_cal / 'GEFS mapped'   the same, wind and
      pressure mapped onto the reanalysis by a linear fit at each gauge        model_era5   reanalysis forcing over the forecast hours
      *_raw           operational model as archived      *_anchored   shifted by its mean error over the six hourly values up to
      and including the cycle hour (estofs_compare.py; europe_compare.py).
    Per-gauge RMSE at full precision: estofs_per_gauge_2021_2022.csv and europe_per_gauge.csv."""
    t = 'sitab:oper'; nd = RMSE_DECIMALS_OPER; LEADS = ['8 h', '24 h', '48 h', 'all leads']; rows = []
    f_es, f_ep, f_el = 'outputs/rev1/estofs_summary_2021_2022.csv', 'outputs/rev1/estofs_per_gauge_2021_2022.csv', 'outputs/rev1/estofs_by_lead_2021_2022.csv'
    f_us, f_up, f_ul = 'outputs/rev1/europe_summary.csv', 'outputs/rev1/europe_per_gauge.csv', 'outputs/rev1/europe_by_lead.csv'
    six = const(t, 'hours of the shift of the operational forecast', 'six', 'scripts/experiments/rev1/estofs_compare.py', 'europe_compare.py: mean error over the six hourly values up to and including the cycle hour')
    NAMES = ['Persistence', 'Model, GEFS forecast as archived', 'Model, GEFS forecast rescaled to the reanalysis', 'Model, reanalysis forcing', '{op} as archived', '{op} shifted by its mean error over the ' + six + ' hours before issue time']
    # United States
    PG = F(f_ep); ng, nf = len(PG), int(PG.cycles.sum()); blk = 'US gauges'
    hd = f"{cap(WORD[ng])} US gauges, 00~UTC forecasts of 2021 and 2022 ({num(t, f'{blk} | heading', 'forecasts', None, 0, f_ep, f'all {ng} gauges', 'sum(cycles)', exact=nf)} forecasts)"
    LEDGER.append(dict(table=t, row=f'{blk} | heading', column='gauges (printed as a word)', printed=cap(WORD[ng]), unrounded=str(ng), source_file=f_ep, source_filter='all rows', source_column='number of rows', check_value='', note=''))
    rows.append(f'\\multicolumn{{5}}{{l}}{{\\textit{{{hd}}}}}\\\\')
    for nm, k in zip(NAMES, ['persistence', 'model_gefs', 'model_gefs_cal', 'model_era5', 'estofs_raw', 'estofs_anchored']):
        lab = nm.format(op='ESTOFS'); cells = []
        for L in LEADS:
            s = one(f_es, row=L); ex, es = (float(PG[f'{k}|{L}'].mean()), f'{f_ep}: mean({k}|{L}) over {ng} gauges') if USE_PER_GAUGE_TABLES else (None, '')
            cells.append(num(t, f'{blk} | {lab}', f'RMSE (cm), {L}', s[f'rmse_{k}_cm'], nd, f_es, where(row=L), f'rmse_{k}_cm', exact=ex, exact_src=es))
            if L != 'all leads': chk(f'{t}: {blk}, {k}, {L}: equal in estofs_summary and estofs_by_lead', Decimal(one(f_el, lead_h=L[:-2])[f'rmse_{k}']) == Decimal(s[f'rmse_{k}_cm']))
        rows.append(RR + lab + ' & ' + ' & '.join(cells) + '\\\\')
    # Europe
    PG = F(f_up); ng, nf = len(PG), int(PG.cycles.sum()); blk = 'European gauges'
    hd = f"{cap(WORD[ng])} gauges on the north-west European shelf, 00~UTC forecasts of 2022 ({num(t, f'{blk} | heading', 'forecasts', None, 0, f_up, f'all {ng} gauges', 'sum(cycles)', exact=nf)} forecasts)"
    LEDGER.append(dict(table=t, row=f'{blk} | heading', column='gauges (printed as a word)', printed=cap(WORD[ng]), unrounded=str(ng), source_file=f_up, source_filter='all rows', source_column='number of rows', check_value='', note=''))
    rows += ['\\addlinespace', f'\\multicolumn{{5}}{{l}}{{\\textit{{{hd}}}}}\\\\']
    SYS = [('model, GEFS as archived', 'model_gefs'), ('model, GEFS mapped', 'model_gefs_cal'), ('model, reanalysis forcing', 'model_era5'), ('UK Met Office, raw', 'ukmo_raw'), ('UK Met Office, anchored', 'ukmo_anchored')]
    for i, nm in enumerate(NAMES):
        lab = nm.format(op='Met Office model'); cells = []
        for L in LEADS:
            sysn, k = SYS[0] if i == 0 else SYS[i - 1]; s = one(f_us, lead=L, system=sysn, reference='persistence'); col = 'rmse_reference_cm' if i == 0 else 'rmse_system_cm'; k = 'persistence' if i == 0 else k
            ex, es = (float(PG[f'{k}|{L}'].mean()), f'{f_up}: mean({k}|{L}) over {ng} gauges') if USE_PER_GAUGE_TABLES else (None, '')
            cells.append(num(t, f'{blk} | {lab}', f'RMSE (cm), {L}', s[col], nd, f_us, where(lead=L, system=sysn, reference='persistence'), col, exact=ex, exact_src=es))
            chk(f'{t}: {blk}, {sysn}, {L}: scored at all {ng} gauges on the forecasts that persistence holds', s['gauges'] == str(ng) and Decimal(s['rmse_reference_cm']) == Decimal(one(f_us, lead=L, system=SYS[0][0], reference='persistence')['rmse_reference_cm']), f"gauges {s['gauges']}, persistence {s['rmse_reference_cm']}")
            if L != 'all leads': chk(f'{t}: {blk}, {k}, {L}: equal in europe_summary and europe_by_lead', Decimal(one(f_ul, lead_h=L[:-2])[f'rmse_{k}']) == Decimal(s[col]))
        rows.append(RR + lab + ' & ' + ' & '.join(cells) + '\\\\')
    h208 = const(t, 'hours of observed surge read by the model', '208', 'scripts/experiments/rev1/estofs_compare.py', 'docstring')
    body = ARRB + '\\begin{tabular}{p{0.62\\textwidth}cccc}\\toprule\n & \\multicolumn{4}{c}{RMSE (cm)}\\\\\\cmidrule(lr){2-5}\n & 8 h & 24 h & 48 h & all leads\\\\\\midrule\n' + '\n'.join(rows) + '\n\\bottomrule\\end{tabular}\n'
    caption = CAPTION[t].format(context_hours=h208, shift_hours=six)
    labels(t, [('lead times shown (h)', '8, 24, 48', f_es, 'rows 8 h, 24 h, 48 h'), ('years of the US forecast cycles', '2021 and 2022', f_es, 'file name; scripts/experiments/rev1/estofs_compare.py docstring'), ('year of the European forecast cycles', '2022', 'scripts/experiments/rev1/europe_compare.py', 'YEAR = 2022'), ('issue hour of the forecast cycles (UTC)', '00', 'scripts/experiments/rev1/estofs_compare.py', 'docstring')])
    return table_env(t, caption, body)

# ================================================================================================================ 5. sitab:comp
def table_comp():
    """a  outputs/rev1/composition_c1_c10.csv: lowest and highest skill of the five runs of each group (columns diverse_min/max,
       two_min/max); runs in composition_c1_c10_runs.csv (scripts/experiments/rev1/composition_figure.py: skill from the per-gauge tables,
       European gauges by the grouping of Table 1, function continent() of scripts/audit2_numbers.py). Countries per training set:
       regime_checks_training_sets.csv.
    b  outputs/rev1/regime_intervention_summary.csv (scripts/experiments/rev1/regime_intervention.py): text 'low to high' with
       one decimal, written from the unrounded run values; arm 'narrow shelves only (RN)' = 298 gauges with a shelf narrower
       than 100 km, arm 'same countries, any shelf (RK)' = same countries and gauges per country; test gauges with a shelf of
       100 km or more (21) and the others (63). Runs in regime_intervention_runs.csv."""
    t = 'sitab:comp'; f_c, f_r, f_ts, f_s, f_rr = ('outputs/rev1/' + x for x in ('composition_c1_c10.csv', 'composition_c1_c10_runs.csv', 'regime_checks_training_sets.csv', 'regime_intervention_summary.csv', 'regime_intervention_runs.csv'))
    RUNS = T(f_r); TS = T(f_ts); continent = None
    if USE_PER_GAUGE_TABLES and have('scripts/audit2_numbers.py'):             # the grouping of the European gauges (Table 1), taken from the script that defines it
        m = re.search(r"def continent\(n\):.*?return 'Pacific islands'", open(os.path.join(ROOT, 'scripts/audit2_numbers.py')).read(), re.S)
        if m: ns = {}; exec(m.group(0), ns); continent = ns['continent']; OTHER_READ.add('scripts/audit2_numbers.py')
    def countries(keys): v = [int(one(f_ts, training_set=k)['countries']) for k in keys]; return min(v), max(v), keys[v.index(min(v))], keys[v.index(max(v))]
    def label_range(rl, keys): lo, hi, klo, khi = countries(keys); return rng(num(t, rl, 'row label, countries, lowest', str(lo), 0, f_ts, where(training_set=klo), 'countries'), num(t, rl, 'row label, countries, highest', str(hi), 0, f_ts, where(training_set=khi), 'countries'))
    ARMS = [('diverse', 'diverse'), ('two', 'two-country')]; GRP = [('all 84 test gauges', 'all 84'), ('European test gauges (18)', 'Europe 18')]; rows = []
    nrun = {a: RUNS[(RUNS.arm == a) & (RUNS.gauges == 'all 84') & (RUNS.lead == '8 h')].run.tolist() for _, a in ARMS}
    for gl, gr in GRP:
        ng = re.findall(r'\d+', gl)[0]; hl = f'a | heading | {gl}'
        nt = num(t, hl, 'test gauges', ng, 0, f_c, where(gauges=gl), 'gauges (number in the group name)')
        rows.append('\\multicolumn{5}{l}{\\textit{' + (f'All {nt} test gauges' if gr == 'all 84' else f'The {nt} European test gauges') + '}}\\\\')
        for arm, an in ARMS:
            keys = [f'C{i}' for i in range(1, 6)]; rl = f"a | {gl} | {'training sets drawn from many countries' if arm == 'diverse' else 'United States and Japan'}"
            n5 = WORD[len(nrun[an])]; LEDGER.append(dict(table=t, row=rl, column='row label, runs (printed as a word)', printed=n5, unrounded=str(len(nrun[an])), source_file=f_r, source_filter=where(arm=an, gauges='all 84', lead='8 h'), source_column='number of rows', check_value='', note=''))
            lab = f'{label_range(rl, keys)} countries ({n5} draws)' if arm == 'diverse' else f'United States and Japan ({n5} runs)'; cells = []
            for L in ['8 h', '24 h', '48 h', 'all leads']:
                s = one(f_c, gauges=gl, lead=L); rr = RUNS[(RUNS.arm == an) & (RUNS.gauges == gr) & (RUNS.lead == ('All leads' if L == 'all leads' else L))]; vals = {r: Decimal(v) for r, v in zip(rr.run, rr.skill)}
                chk(f'{t}: a, {gl}, {an}, {L}: lowest and highest of the runs file equal the summary file', min(vals.values()) == Decimal(s[f'{arm}_min']) and max(vals.values()) == Decimal(s[f'{arm}_max']) and len(vals) == len(nrun[an]), f"{min(vals.values())} to {max(vals.values())} / {s[f'{arm}_min']} to {s[f'{arm}_max']}")
                keep = (lambda n: continent(n) == 'Europe') if gr != 'all 84' else None; ex = {r: (pg_skill(r, L, keep) if (keep is None or continent is not None) else (None, '')) for r in vals}
                order = lambda r: (ex[r][0] if ex[r][0] is not None else float(vals[r])); rmin, rmax = min(vals, key=order), max(vals, key=order)
                cells.append(rng(num(t, rl, f'{L}, lowest', s[f'{arm}_min'], 1, f_c, where(gauges=gl, lead=L), f'{arm}_min', exact=ex[rmin][0], exact_src=ex[rmin][1], note=f'lowest run: {rmin}'), num(t, rl, f'{L}, highest', s[f'{arm}_max'], 1, f_c, where(gauges=gl, lead=L), f'{arm}_max', exact=ex[rmax][0], exact_src=ex[rmax][1], note=f'highest run: {rmax}')))
            rows.append(RR + lab + ' & ' + ' & '.join(cells) + '\\\\')
        rows.append('\\addlinespace')
    a = panel('a', 'Number of countries') + ARRB + '\\begin{tabular}{p{0.40\\textwidth}cccc}\\toprule\n & 8 h & 24 h & 48 h & all leads\\\\\\midrule\n' + '\n'.join(rows[:-1]) + '\n\\bottomrule\\end{tabular}\\\\[1.0em]\n'
    # part b
    km = const(t, 'shelf width that defines a wide shelf (km)', '100', 'scripts/experiments/rev1/regime_intervention.py', 'docstring; WIDE = 100.0'); rows = []; RR_ = T(f_rr)
    ARMB = [('narrow shelves only (RN)', ['RN1', 'RN2', 'RN3']), ('same countries, any shelf (RK)', ['RK1', 'RK2', 'RK3'])]; nb = {arm: len(RR_[(RR_.arm == arm) & (RR_.group == 'all 84')]) for arm, _ in ARMB}
    for grp, text in (('wide shelf (100 km or more)', 'The {n} test gauges on a shelf of ' + km + ' km or more'), ('other test gauges', 'The other {n} test gauges')):
        s8 = one(f_s, group=grp, lead='8 h'); nt = num(t, f'b | heading | {grp}', 'test gauges', s8['gauges'], 0, f_s, where(group=grp, lead='8 h'), 'gauges'); rows.append('\\multicolumn{4}{l}{\\textit{' + text.format(n=nt) + '}}\\\\')
        for arm, keys in ARMB:
            rl = f"b | {grp} | {'no gauge on a wide shelf' if 'RN' in arm else 'same countries, any shelf width'}"; nr = RR_[(RR_.arm == arm) & (RR_.group == grp)].run.tolist()
            n3 = WORD[len(nr)]; LEDGER.append(dict(table=t, row=rl, column='row label, runs (printed as a word)', printed=n3, unrounded=str(len(nr)), source_file=f_rr, source_filter=where(arm=arm, group=grp), source_column='number of rows', check_value='', note=''))
            lab = f'{label_range(rl, keys)} countries, no gauge on a shelf wider than {km} km ({n3} runs)' if 'RN' in arm else f'same countries, any shelf width ({n3} runs)'
            if 'RN' not in arm: chk(f'{t}: b, both groups of training sets cover the same numbers of countries', countries(keys)[:2] == countries(ARMB[0][1])[:2], f'{countries(keys)[:2]} / {countries(ARMB[0][1])[:2]}')
            cells = []
            for L in ['8 h', '24 h', 'all leads']:
                s = one(f_s, group=grp, lead=L); lo, hi = s[arm].split(' to '); rv = [Decimal(v) for v in RR_[(RR_.arm == arm) & (RR_.group == grp)][L]]
                chk(f'{t}: b, {grp}, {arm}, {L}: the text range equals the runs file within rounding', abs(Decimal(lo) - min(rv)) <= Decimal('0.0501') and abs(Decimal(hi) - max(rv)) <= Decimal('0.0501') and len(rv) == len(keys), f'{s[arm]} / {min(rv)} to {max(rv)}')
                nt_ = f'part of the text "{s[arm]}", written with one decimal from the unrounded run values'
                cells.append(rng(num(t, rl, f'{L}, lowest', lo, 1, f_s, where(group=grp, lead=L), arm, note=nt_), num(t, rl, f'{L}, highest', hi, 1, f_s, where(group=grp, lead=L), arm, note=nt_)))
            rows.append(RR + lab + ' & ' + ' & '.join(cells) + '\\\\')
        rows.append('\\addlinespace')
    b = panel('b', 'Width of the continental shelf') + '\\begin{tabular}{p{0.52\\textwidth}ccc}\\toprule\n & 8 h & 24 h & all leads\\\\\\midrule\n' + '\n'.join(rows[:-1]) + '\n\\bottomrule\\end{tabular}\n'
    sizes = {one(f_ts, training_set=k)['gauges'] for k in [f'C{i}' for i in range(1, 6)] + ['C6-C10 (USA and Japan)', 'RN1', 'RN2', 'RN3', 'RK1', 'RK2', 'RK3']}; assert len(sizes) == 1, sizes
    n298 = num(t, 'caption', 'gauges in each training set', sizes.pop(), 0, f_ts, 'training_set in C1 to C5, C6-C10 (USA and Japan), RN1 to RN3, RK1 to RK3 (all equal)', 'gauges')
    caption = CAPTION[t].format(training_gauges=n298, n_diverse=cap(WORD[len(nrun['diverse'])]), n_two=WORD[len(nrun['two-country'])], n_narrow=cap(WORD[nb[ARMB[0][0]]]), n_matched=WORD[nb[ARMB[1][0]]], wide_km=km)
    labels(t, [('lead times shown (h)', '8, 24, 48', f_c, 'rows 8 h, 24 h, 48 h')])
    return table_env(t, caption, a + b)

# ================================================================================================================ 6. sitab:warn
def table_warn():
    """Sources (scripts/experiments/rev1/warning_metrics.py): warning_detection.csv, counts summed over gauges: event = observed surge at or
    above the gauge's 99th (p99) or 99.9th (p99.9) percentile, warning = forecast at or above it at the same lead (rows '8 h' ...);
    forecast 'point' = point forecast, 'q90' = 90th percentile forecast; POD = hits / events, FAR = (warnings - hits) / warnings,
    CSI = hits / (events + warnings - hits). warning_pinball_by_lead.csv: skill_q90_vs_climatology,
    skill_q99_vs_climatology = 100 * (1 - mean gauge pinball loss of the model / of the gauge's climatological quantile)
   . warning_peak_timing.csv, row 'all'. warning_reliability3.csv: classes below 1% (threshold
    above the 99th percentile forecast), 1 to 10% (between the two percentile forecasts), 10% or more (at or below the 90th
    percentile forecast); observed frequency = exceedances / cases."""
    t = 'sitab:warn'; f_d, f_p, f_t, f_r = ('outputs/rev1/' + x for x in ('warning_detection.csv', 'warning_pinball_by_lead.csv', 'warning_peak_timing.csv', 'warning_reliability3.csv'))
    TH = [('p99', '99th percentile of surge at the gauge'), ('p99.9', '99.9th percentile of surge at the gauge')]; TR = [('point', 'point forecast'), ('q90', '90th percentile forecast')]; LEADS = ['8 h', '24 h', '48 h']; rows = []      # the percentile trigger of the paper is the 90th percentile forecast
    for th, tn in TH:
        for i, (fc, fn) in enumerate(TR):
            cells = []
            for L in LEADS:
                r = one(f_d, threshold=th, row=L, forecast=fc); ev, w, h = int(r['events']), int(r['warnings']), int(r['hits']); fl = where(threshold=th, row=L, forecast=fc)
                for nm, v, how in (('POD', h / ev, f'hits/events = {h}/{ev}'), ('FAR', (w - h) / w, f'(warnings-hits)/warnings = {w - h}/{w}'), ('CSI', h / (ev + w - h), f'hits/(events+warnings-hits) = {h}/{ev + w - h}')):
                    cells.append(num(t, f'a | {tn} | {fn}', f'{L}, {nm}', r[nm], 2, f_d, fl, nm, exact=v, exact_src=f'the counts of the same row, {how}'))
            rows.append((tn if i == 0 else '') + f' & {fn} & ' + ' & '.join(cells) + '\\\\')
        rows.append('\\addlinespace')
    a = (panel('a', 'Detection of hours at or above a threshold') + '\\begin{tabular}{llccccccccc}\\toprule\n & & \\multicolumn{3}{c}{8 h} & \\multicolumn{3}{c}{24 h} & \\multicolumn{3}{c}{48 h}\\\\\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\\cmidrule(lr){9-11}\n'
         'Threshold & Trigger of the warning' + ' & POD & FAR & CSI' * 3 + '\\\\\\midrule\n' + '\n'.join(rows[:-1]) + '\n\\bottomrule\\end{tabular}\\\\[1.0em]\n')
    rows = []
    for k, nm in (('90', '90th percentile forecast'), ('99', '99th percentile forecast')):
        cells = []
        for L in LEADS:
            r = one(f_p, lead_h=L[:-2]); m, c = float(r[f'pinball_q{k}_model_cm']), float(r[f'pinball_q{k}_climatology_cm']); hm, hc = 0.5 * 10 ** -places(r[f'pinball_q{k}_model_cm']), 0.5 * 10 ** -places(r[f'pinball_q{k}_climatology_cm'])
            cells.append(num(t, f'b | {nm}', L, r[f'skill_q{k}_vs_climatology'], 1, f_p, where(lead_h=L[:-2]), f'skill_q{k}_vs_climatology', bounds=(100 * (1 - (m + hm) / (c - hc)), 100 * (1 - (m - hm) / (c + hc))), bounds_src=f'the two loss columns of the same row (pinball_q{k}_model_cm {r[f"pinball_q{k}_model_cm"]}, pinball_q{k}_climatology_cm {r[f"pinball_q{k}_climatology_cm"]}, each rounded to four decimals)'))
        rows.append(f'{cap(nm)} & ' + ' & '.join(cells) + '\\\\')
    b = panel('b', 'Pinball loss lower than that of the climatological quantile of each gauge (\\%)') + '\\begin{tabular}{lccc}\\toprule\n & 8 h & 24 h & 48 h\\\\\\midrule\n' + '\n'.join(rows) + '\n\\bottomrule\\end{tabular}\\\\[1.0em]\n'
    r = one(f_t, windows='all'); fl = where(windows='all'); nw = num(t, 'c | heading', 'storm windows', r['n'], 0, f_t, fl, 'n'); h6 = const(t, 'hours between the forecast peak and the observed peak', '6', 'scripts/experiments/rev1/warning_metrics.py', '')
    PK = [(f'Windows with the forecast peak within {h6} h of the observed peak', 'windows with the forecast peak within 6 h of the observed peak (%)', 'point: within 6 h (%)', 1),
          ('Forecast at the hour of the observed peak, as a share of the peak height', 'forecast at the hour of the observed peak, as a share of the peak height (%)', 'point: height at the true peak hour / true peak', 100),
          ('Maximum of the forecast, as a share of the observed maximum', 'maximum of the forecast, as a share of the observed maximum (%)', 'point: maximum / true peak', 100),
          ('Peak covered: windows whose true peak lies under the 99th-percentile envelope', 'windows with the 99th percentile forecast at or above the observed peak at the same hour (%)', 'q99 at the true peak hour covers the peak (%)', 1)]
    rows = [f"{lab} & {num(t, 'c | ' + rl, 'value', r[c], 1, f_t, fl, c, scale=sc, note='ratio of sums over the windows, printed in percent' if sc == 100 else '')}\\\\" for lab, rl, c, sc in PK]
    c_ = panel('c', f'Peak of the forecast in the {nw} storm windows') + '\\begin{tabular}{lc}\\toprule\n & \\%\\\\\\midrule\n' + '\n'.join(rows) + '\n\\bottomrule\\end{tabular}\\\\[1.0em]\n'
    rows = []
    for th, tn in TH:
        for i, cl in enumerate(['below 1%', '1 to 10%', '10% or more']):
            cells = []
            for L in LEADS:
                r = one(f_r, threshold=th, lead_h=L[:-2], forecast_class=cl); ex, ca = int(r['exceedances']), int(r['cases']); v = ex / ca
                cells.append(num(t, f'd | {tn} | {cl}', L, r['observed_frequency'], 2 if 100 * v < 1 else 1, f_r, where(threshold=th, lead_h=L[:-2], forecast_class=cl), 'observed_frequency', scale=100, exact=v, exact_src=f'the counts of the same row, exceedances/cases = {ex}/{ca}'))
            rows.append((tn if i == 0 else '') + ' & ' + cl.replace('%', '\\%') + ' & ' + ' & '.join(cells) + '\\\\')
        rows.append('\\addlinespace')
    d = (panel('d', 'Observed frequency of hours at or above the threshold, by forecast probability (\\%)') + '\\begin{tabular}{llccc}\\toprule\nThreshold & Forecast probability & 8 h & 24 h & 48 h\\\\\\midrule\n' + '\n'.join(rows[:-1]) + '\n\\bottomrule\\end{tabular}\n')
    g = one('outputs/rev1/baselines_summary.csv', row='8 h', reference='persistence')['gauges']; ng = num(t, 'caption', 'test gauges', g, 0, 'outputs/rev1/baselines_summary.csv', where(row='8 h', reference='persistence'), 'gauges', note='the warning scores use the windows of the same evaluation (scripts/experiments/rev1/warning_metrics.py)')
    caption = CAPTION[t].format(gauges=ng)
    labels(t, [('lead times shown (h)', '8, 24, 48', f_d, 'rows 8 h, 24 h, 48 h'), ('percentiles of surge used as thresholds', '99 and 99.9', 'scripts/experiments/rev1/warning_metrics.py', 'THR'), ('percentile forecasts of the model', '90 and 99', 'scripts/experiments/rev1/warning_metrics.py', 'docstring'),
               ('limits of the classes of forecast probability (%)', '1 and 10', 'scripts/experiments/rev1/warning_metrics.py', 'docstring;')])
    return table_env(t, caption, a + b + c_ + d)

# ================================================================================================================ 7. sitab:forcing
def table_forcing():
    """One row per check. Sources and definitions:
    forcing_2017_change.csv   mean_ratio_2017on = mean reanalysis wind speed 2017-2021 over 2012-2016 at a gauge, mean_ratio_ref =
                              2012-2016 over 2007-2011 (scripts/experiments/rev1/forcing_checks.py; no script that writes
                              the file is in scripts/rev1, and the rule that selects its gauges is not documented)
    forcing_checks.csv        (forcing_checks.py) skill_A, skill_B, skill_difference_points with region-block interval lo, hi;
                              check 'windows from 2017 on (A) against windows before 2017 (B), gauges with both' and
                              'ocean cell (A) against default cell (B), the N gauges with identical windows'
    outputs/eval_full_lstmq_rev1_S0_from2017_periodscalars_cont.csv   the windows from 2017 on with the forcing standardised by the
                              mean and s.d. of those years (scripts/experiments/rev1/eval_full_periodscalars.py); in no summary CSV
    seacell_forcing_ratio.csv sea_file = the gauge has another ocean cell; speed_ratio_sea_over_default (forcing_checks.py)
    precip_checks.csv, precip_checks_storm.csv   (scripts/experiments/rev1/precip_checks.py) S0 = submitted, 'switched off at use' =
                              standardised precipitation set to zero in context and forecast hours, D1 = retrained without, A1 = same seed with
    tc_stratification.csv     (scripts/experiments/rev1/tc_stratification.py) set '99.9th percentile', radius 500 km
    gefs_ops_checks.csv       (scripts/experiments/rev1/gefs_ensemble.py) noanc = no anchor at issue time, ops = no
                              reanalysis in the last 120 h, [s] = the cycles that have five previous cycles; x_vs_y = RMSE of x lower by %
    gefs_ensemble_skill.csv   (scripts/experiments/rev1/gefs_ensemble_stats.py) 2017, five members"""
    t = 'sitab:forcing'; O = 'outputs/rev1/'; f_fc, f_17, f_sc, f_p, f_ps, f_ck, f_tc, f_go, f_gp, f_ge, f_gg = (O + x for x in ('forcing_checks.csv', 'forcing_2017_change.csv', 'seacell_forcing_ratio.csv', 'precip_checks.csv', 'precip_checks_storm.csv', 'checks_760.csv', 'tc_stratification.csv', 'gefs_ops_checks.csv', 'gefs_ops_per_gauge.csv', 'gefs_ensemble_skill.csv', 'gefs_ensemble_per_gauge.csv'))
    rows = []; N = lambda rl, col, v, nd, src, flt, column, **kw: num(t, rl, col, v, nd, src, flt, column, **kw)
    def fc_check(start, has): labs = [c for c in T(f_fc).check.unique() if c.startswith(start) and has in c]; assert len(labs) == 1, labs; return labs[0]
    C17 = fc_check('windows from 2017 on (A) against windows before 2017 (B)', 'gauges with both'); COC = fc_check('ocean cell (A) against default cell (B)', 'gauges with identical windows'); CMV = fc_check('ocean cell (A) against default cell (B)', 'with another ocean cell')
    def paired(rl, check, exA=None, exB=None):
        """skill at 8 h, 24 h and over all leads of evaluation A against B, with the difference and its interval"""
        out = []
        for L, pre in (('8 h', 'Skill at 8 h'), ('24 h', 'at 24 h'), ('all leads', 'over all leads')):
            r = one(f_fc, check=check, row=L); fl = where(check=check, row=L); a_ = exA(L) if exA else (None, ''); b_ = exB(L) if exB else (None, '')
            out.append(f"{pre} {N(rl, f'{L}, skill', r['skill_A'], 1, f_fc, fl, 'skill_A', exact=a_[0], exact_src=a_[1])} against {N(rl, f'{L}, skill of the comparison', r['skill_B'], 1, f_fc, fl, 'skill_B', exact=b_[0], exact_src=b_[1])}{', difference' if L == '8 h' else ','} {N(rl, f'{L}, difference', r['skill_difference_points'], 2, f_fc, fl, 'skill_difference_points')} "
                       + par(N(rl, f'{L}, difference, 95% interval, lower', r['lo'], 2, f_fc, fl, 'lo'), N(rl, f'{L}, difference, 95% interval, upper', r['hi'], 2, f_fc, fl, 'hi')))
        return '; '.join(out) + '.'
    # 1. change of the reanalysis wind in 2017
    W = F(f_17); rl = 'mean wind speed of the reanalysis, 2017 to 2021 relative to 2012 to 2016'; lo_, hi_ = const(t, 'lower limit of an unchanged wind speed ratio', '0.9', 'scripts/experiments/rev1/forcing_checks.py', ''), const(t, 'upper limit of an unchanged wind speed ratio', '1.1', 'scripts/experiments/rev1/forcing_checks.py', '')
    out_ = lambda c: int(((W[c] < float(lo_)) | (W[c] > float(hi_))).sum()); chk(f'{t}: every gauge of forcing_2017_change.csv is one of the test gauges listed in seacell_forcing_ratio.csv', set(W.stn) <= set(T(f_sc).stn), str(sorted(set(W.stn) - set(T(f_sc).stn))[:3]))
    res = (f"Median ratio {N(rl, 'median ratio', None, 2, f_17, f'all {len(W)} gauges', 'median(mean_ratio_2017on)', exact=float(W.mean_ratio_2017on.median()))}; outside {lo_} to {hi_} at {N(rl, 'gauges outside 0.9 to 1.1', None, 0, f_17, f'all {len(W)} gauges', 'count(mean_ratio_2017on < 0.9 or > 1.1)', exact=out_('mean_ratio_2017on'))} gauges. "
           f"Between the two preceding five-year periods, 2012 to 2016 relative to 2007 to 2011: median ratio {N(rl, 'median ratio, preceding periods', None, 2, f_17, f'all {len(W)} gauges', 'median(mean_ratio_ref)', exact=float(W.mean_ratio_ref.median()))}, outside {lo_} to {hi_} at {N(rl, 'gauges outside 0.9 to 1.1, preceding periods', None, 0, f_17, f'all {len(W)} gauges', 'count(mean_ratio_ref < 0.9 or > 1.1)', exact=out_('mean_ratio_ref'))} gauges.")
    rows.append(('Mean wind speed of the reanalysis at the gauge, 2017 to 2021 relative to 2012 to 2016', f"{N(rl, 'sample, gauges', None, 0, f_17, 'all rows', 'number of rows', exact=len(W))} test gauges", res))
    # 2. forecasts from 2017 on against forecasts before 2017
    rl = 'forecasts issued from 2017 on, compared with forecasts issued before 2017'; r = one(f_fc, check=C17, row='all leads'); fl = where(check=C17, row='all leads'); J = None
    fA, fB, fS = pg_file('rev1_S0_from2017'), pg_file('rev1_S0_pre2017'), pg_file('rev1_S0_from2017_periodscalars')
    if USE_PER_GAUGE_TABLES and have(fA) and have(fB): J = F(fA).set_index('stn').join(F(fB).set_index('stn'), rsuffix='_b', how='inner')
    exA = (lambda L: (skill_of(J, PGKEY[L][0], PGKEY[L][1]), f'{fA}: 100*(1-mean({PGKEY[L][0]})/mean({PGKEY[L][1]})) over the {len(J)} gauges also in {fB}')) if J is not None else None
    exB = (lambda L: (skill_of(J, PGKEY[L][0] + '_b', PGKEY[L][1] + '_b'), f'{fB}: 100*(1-mean({PGKEY[L][0]})/mean({PGKEY[L][1]})) over the {len(J)} gauges also in {fA}')) if J is not None else None
    smp = f"{N(rl, 'sample, gauges', r['gauges'], 0, f_fc, fl, 'gauges')} gauges with forecasts in both periods; {N(rl, 'sample, forecasts from 2017 on', r['windows_A'], 0, f_fc, fl, 'windows_A')} and {N(rl, 'sample, forecasts before 2017', r['windows_B'], 0, f_fc, fl, 'windows_B')} forecasts"
    rows.append(('Forecasts issued from 2017 on, compared with forecasts issued before 2017', smp, paired(rl, C17, exA, exB)))
    # 3. the later period standardised with its own mean and standard deviation (per-gauge tables only)
    rl = 'weather input from 2017 on standardized with its mean and standard deviation in that period'; lab3 = 'Weather input from 2017 on standardized with its own mean and standard deviation'
    if J is not None and have(fS):
        Sd = F(fS).set_index('stn'); A = F(fA).set_index('stn'); ok = list(Sd.index) == list(A.index) and (Sd.nwin == A.nwin).all() and np.allclose(Sd.prmse_p, A.prmse_p); chk(f'{t}: the two evaluations of the windows from 2017 on hold the same gauges, windows and persistence errors', ok)
        Js = Sd.loc[J.index]; res = []
        for L, pre in (('8 h', 'Skill at 8 h'), ('24 h', 'at 24 h'), ('all leads', 'over all leads')):
            m, p = PGKEY[L]; r_ = one(f_fc, check=C17, row=L)
            res.append(f"{pre} {N(rl, f'{L}, skill', None, 1, fS, f'the {len(Js)} gauges of the row above', f'100*(1-mean({m})/mean({p}))', exact=skill_of(Js, m, p), note='no summary CSV holds this evaluation; the same computation on the per-gauge table of the default evaluation reproduces forcing_checks.csv (see the checks of the row above)')} against "
                       f"{N(rl, f'{L}, skill with the constants of the whole record', r_['skill_A'], 1, f_fc, where(check=C17, row=L), 'skill_A', exact=exA(L)[0], exact_src=exA(L)[1])}")
        smp = f"the same {N(rl, 'sample, gauges', None, 0, fS, f'gauges also in {fB}', 'number of rows', exact=len(Js))} gauges; {N(rl, 'sample, forecasts', None, 0, fS, f'the {len(Js)} gauges', 'sum(nwin)', exact=int(Js.nwin.sum()))} forecasts from 2017 on"
        rows.append((lab3, smp, '; '.join(res).replace(';', ' with the mean and standard deviation of the whole record;', 1) + '.'))
    else: omit(t, rl, 'whole row', 'the evaluation with the later period standardised on its own exists only as a per-gauge table (outputs/eval_full_lstmq_rev1_S0_from2017_periodscalars_cont.csv) and a log (outputs/rev1/eval_from2017_ps.out), in no summary CSV')
    # 4. nearest ocean cell
    rl = 'weather input from the nearest ocean grid cell in place of the default grid cell'; r = one(f_fc, check=COC, row='all leads'); fl = where(check=COC, row='all leads'); mv = one(f_fc, check=CMV, row='all leads'); SC = T(f_sc); sea = SC[SC.sea_file == 'True']
    assert set(SC.sea_file) <= {'True', 'False'} and r['windows_A'] == r['windows_B']
    smp = (f"{N(rl, 'sample, gauges', r['gauges'], 0, f_fc, fl, 'gauges')} gauges with the same forecasts in both evaluations, {N(rl, 'sample, forecasts', r['windows_A'], 0, f_fc, fl, 'windows_A')} forecasts; "
           f"the ocean cell is another cell at {N(rl, 'sample, gauges with another ocean cell', mv['gauges'], 0, f_fc, where(check=CMV, row='all leads'), 'gauges')} of them")
    res = paired(rl, COC) + (f" Among all {N(rl, 'test gauges', None, 0, f_sc, 'all rows', 'number of rows', exact=len(SC))} test gauges the ocean cell differs from the default cell at {N(rl, 'test gauges with another ocean cell', None, 0, f_sc, 'sea_file = True', 'number of rows', exact=len(sea))}, "
                             f"where its wind speed is {N(rl, 'median wind speed ratio, ocean cell over default cell', None, 2, f_sc, 'sea_file = True', 'median(speed_ratio_sea_over_default)', exact=float(sea.speed_ratio_sea_over_default.astype(float).median()))} times that of the default cell at the median.")
    rows.append(('Weather input from the nearest ocean grid cell in place of the default cell', smp, res))
    # 5 and 6. precipitation
    ck = one(f_ck, scoring='whole record, scalars from the whole record', run='S0 (submitted model)'); fk = where(scoring='whole record, scalars from the whole record', run='S0 (submitted model)'); PS = {k: one(f_ps, run=k) for k in ('S0', 'A1', 'D1', 'S0off', 'S0off minus S0', 'D1 minus A1')}
    def storm(rl, a, b, dk):
        """peak capture and coverage of the peak in storm windows, run a against run b, difference row dk"""
        c1, c2 = 'peak capture', 'q99 covers the peak, %'; g = lambda k, c, nm, nd, sc=1: N(rl, nm, PS[k][c], nd, f_ps, where(run=k), c, scale=sc)
        return (f"Storm windows: peak capture {g(a, c1, 'storm windows, peak capture (%)', 1, 100)}\\% against {g(b, c1, 'storm windows, peak capture of the comparison (%)', 1, 100)}\\%, difference {g(dk, c1, 'storm windows, peak capture, difference (points)', 1, 100)} "
                + par(g(dk, c1 + ' lo', 'storm windows, peak capture, difference, 95% interval, lower', 1, 100), g(dk, c1 + ' hi', 'storm windows, peak capture, difference, 95% interval, upper', 1, 100))
                + f"; 99th percentile forecast at or above the peak in {g(a, c2, 'storm windows, peaks at or below the 99th percentile forecast (%)', 1)}\\% against {g(b, c2, 'storm windows, the same share of the comparison (%)', 1)}\\% of windows, difference {g(dk, c2, 'storm windows, the same share, difference (points)', 1)} "
                + par(g(dk, c2 + ' lo', 'storm windows, the same share, difference, 95% interval, lower', 1), g(dk, c2 + ' hi', 'storm windows, the same share, difference, 95% interval, upper', 1)) + '.')
    rl = 'precipitation input of the full model set to zero after standardization'; res = []
    for L, pre in (('8 h', 'Skill at 8 h'), ('24 h', 'at 24 h'), ('all leads', 'over all leads')):
        r = one(f_p, row=L); fl = where(row=L); g = lambda c, nm, nd: N(rl, f'{L}, {nm}', r[c], nd, f_p, fl, c)
        chk(f'{t}: submitted model at {L} equal in precip_checks.csv and checks_760.csv', Decimal(r['S0 (submitted)']).quantize(unit(2), ROUND_HALF_UP) == Decimal(ck[L]) or abs(Decimal(r['S0 (submitted)']) - Decimal(ck[L])) <= Decimal('0.0051'), f"{r['S0 (submitted)']} / {ck[L]}")
        res.append(f"{pre} {g('S0 switched off at use', 'skill', 1)} against {g('S0 (submitted)', 'skill of the full model', 1)}{', difference' if L == '8 h' else ','} {g('switched off minus S0', 'difference', 2)} " + par(g('switched off minus S0 lo', 'difference, 95% interval, lower', 2), g('switched off minus S0 hi', 'difference, 95% interval, upper', 2)))
    smp = (f"{N(rl, 'sample, gauges', ck['gauges'], 0, f_ck, fk, 'gauges')} gauges, {N(rl, 'sample, forecasts', ck['windows'], 0, f_ck, fk, 'windows')} forecasts, {N(rl, 'sample, storm windows', PS['S0off']['windows'], 0, f_ps, where(run='S0off'), 'windows')} storm windows")
    rows.append(('Full model run with the precipitation input set to its mean at the gauge, before and after issue time', smp, '; '.join(res) + '. ' + storm(rl, 'S0off', 'S0', 'S0off minus S0')))
    rl = 'one run trained and scored without the precipitation input'; res = []; d1 = one(f_ck, scoring='whole record, scalars from the whole record', run='D1 (no precipitation input)')
    for L, pre in (('8 h', 'Skill at 8 h'), ('24 h', 'at 24 h'), ('all leads', 'over all leads')):
        r = one(f_p, row=L); fl = where(row=L); g = lambda c, nm, nd: N(rl, f'{L}, {nm}', r[c], nd, f_p, fl, c)
        chk(f'{t}: run without precipitation at {L} equal in precip_checks.csv and the D1 row of checks_760.csv', abs(Decimal(r['D1 retrained without']) - Decimal(d1[L])) <= Decimal('0.0051'), f"{r['D1 retrained without']} / {d1[L]}")
        first = L == '8 h'
        res.append(f"{pre} {g('D1 retrained without', 'skill', 1)}, {'four runs with precipitation ' if first else ''}{rng(g('four runs with precipitation, min', 'four runs with precipitation, lowest', 1), g('four runs with precipitation, max', 'four runs with precipitation, highest', 1))}"
                   f"{', difference from the run with the same seed' if first else ' and'} {g('D1 minus A1 (same seed)', 'difference from the run with the same seed', 2)} " + par(g('D1 minus A1 lo', 'difference, 95% interval, lower', 2), g('D1 minus A1 hi', 'difference, 95% interval, upper', 2)))
    smp = f"{N(rl, 'sample, gauges', d1['gauges'], 0, f_ck, where(scoring='whole record, scalars from the whole record', run='D1 (no precipitation input)'), 'gauges')} gauges, {N(rl, 'sample, forecasts', d1['windows'], 0, f_ck, where(scoring='whole record, scalars from the whole record', run='D1 (no precipitation input)'), 'windows')} forecasts, {N(rl, 'sample, storm windows', PS['D1']['windows'], 0, f_ps, where(run='D1'), 'windows')} storm windows"
    rows.append(('One run trained and scored without the precipitation input', smp, '; '.join(res) + '. ' + storm(rl, 'D1', 'A1', 'D1 minus A1').replace('Storm windows:', 'Storm windows, against the run with the same seed:')))
    # 7. tropical cyclones
    rl = 'storm windows with a tropical cyclone within 500 km, compared with storm windows without a cyclone track within 500 km'; TC = {k: one(f_tc, set='99.9th percentile', radius_km='500', cls=k) for k in ('tropical cyclone', 'other cyclone', 'no cyclone', 'all', 'difference: tropical cyclone minus no cyclone')}; ft = lambda k: where(set='99.9th percentile', radius_km='500', cls=k)
    g = lambda k, c, nm, nd, sc=1: N(rl, nm, TC[k][c], nd, f_tc, ft(k), c, scale=sc); iv = lambda k, c, nm, nd, sc=1: par(g(k, c + '_lo', nm + ', 95% interval, lower', nd, sc), g(k, c + '_hi', nm + ', 95% interval, upper', nd, sc)); res = []; a, b, dd = 'tropical cyclone', 'no cyclone', 'difference: tropical cyclone minus no cyclone'
    for c, L, pre in (('skill_8h', '8 h', 'Skill at 8 h'), ('skill_24h', '24 h', 'at 24 h'), ('skill_all_leads', 'all leads', 'over all leads')):
        res.append(f"{pre} {g(a, c, f'{L}, skill', 1)} {iv(a, c, f'{L}, skill', 1)} against {g(b, c, f'{L}, skill without a cyclone', 1)} {iv(b, c, f'{L}, skill without a cyclone', 1)}{', difference' if L == '8 h' else ','} {g(dd, c, f'{L}, difference', 1)} {iv(dd, c, f'{L}, difference', 1)}")
    res = '; '.join(res) + (f". Peak capture {g(a, 'peak_capture', 'peak capture (%)', 1, 100)}\\% {iv(a, 'peak_capture', 'peak capture (%)', 1, 100)} against {g(b, 'peak_capture', 'peak capture without a cyclone (%)', 1, 100)}\\% {iv(b, 'peak_capture', 'peak capture without a cyclone (%)', 1, 100)}; "
                            f"99th percentile forecast at or above the peak in {g(a, 'q99_covers_peak_pct', 'peaks at or below the 99th percentile forecast (%)', 1)}\\% {iv(a, 'q99_covers_peak_pct', 'peaks at or below the 99th percentile forecast (%)', 1)} against {g(b, 'q99_covers_peak_pct', 'the same share without a cyclone (%)', 1)}\\% {iv(b, 'q99_covers_peak_pct', 'the same share without a cyclone (%)', 1)} of windows.")
    km = const(t, 'search radius for cyclone tracks (km)', '500', 'scripts/experiments/rev1/tc_stratification.py', 'docstring; rows with radius_km = 500'); hh = const(t, 'search time around the peak (h)', '24', 'scripts/experiments/rev1/tc_stratification.py', 'docstring; argument --hours, default 24')
    chk(f'{t}: the three classes of storm windows add up to all storm windows', sum(int(TC[k]['windows']) for k in (a, 'other cyclone', b)) == int(TC['all']['windows']), str([TC[k]['windows'] for k in TC]))
    smp = (f"{g(a, 'windows', 'sample, windows with a tropical cyclone', 0)} and {g(b, 'windows', 'sample, windows without a cyclone track', 0)} of the {g('all', 'windows', 'sample, storm windows', 0)} storm windows, at {g(a, 'gauges', 'sample, gauges with a tropical cyclone', 0)} and {g(b, 'gauges', 'sample, gauges without a cyclone track', 0)} gauges; "
           f"{g('other cyclone', 'windows', 'sample, windows with another cyclone track', 0)} windows with a track that is not tropical are in neither group")
    rows.append((f'Storm windows with a tropical or subtropical cyclone track within {km} km of the gauge and {hh} h of the peak, compared with storm windows without a cyclone track within {km} km', smp, res))
    # 8 to 10. forecast forcing in real time
    go = one(f_go, row='all leads'); fl = where(row='all leads'); GP = F(f_gp) if USE_PER_GAUGE_TABLES else None
    def gsk(k, ref): return (skill_of(GP, f'{k}|all leads', f'{ref}|all leads'), f'{f_gp}: 100*(1-mean({k}|all leads)/mean({ref}|all leads)) over {len(GP)} gauges') if GP is not None else (None, '')
    def gline(rl, intro, new, old, cmp_, ref, tail):
        e1, e2 = gsk(new, ref), gsk(old, ref)
        return (f"{intro}: skill over all leads {N(rl, f'{intro}, skill', go[f'skill_vs_persistence_{new}'], 1, f_go, fl, f'skill_vs_persistence_{new}', exact=e1[0], exact_src=e1[1])} against {N(rl, f'{intro}, skill of the standard set-up', go[f'skill_vs_persistence_{old}'], 1, f_go, fl, f'skill_vs_persistence_{old}', exact=e2[0], exact_src=e2[1])} {tail}; "
                f"RMSE lower by {N(rl, f'{intro}, RMSE lower by (%)', go[cmp_], 2, f_go, fl, cmp_)}\\% " + par(N(rl, f'{intro}, RMSE lower by, 95% interval, lower', go[cmp_ + '_lo'], 2, f_go, fl, cmp_ + '_lo'), N(rl, f'{intro}, RMSE lower by, 95% interval, upper', go[cmp_ + '_hi'], 2, f_go, fl, cmp_ + '_hi')))
    gg = lambda c: go[c].split('/')[1]; rl = 'forecast forcing not joined to the reanalysis value at issue time'; ng = {gg(c) for c in ('noanc_vs_std_gefs_gauges', 'noanc_vs_std_gcal_gauges', 'ops_vs_std_gefs_gauges', 'ops_vs_std_gcal_gauges')}; assert len(ng) == 1
    PGs = F(f_gp); smp = f"{N(rl, 'sample, gauges', None, 0, f_gp, 'all rows', 'number of rows', exact=len(PGs))} gauges, {N(rl, 'sample, forecasts', None, 0, f_gp, f'all {len(PGs)} gauges', 'sum(n_win)', exact=int(PGs.n_win.sum()))} forecasts at 00~UTC in 2012 and 2017"; chk(f'{t}: gauges in gefs_ops_per_gauge.csv equal the gauges compared in gefs_ops_checks.csv', str(len(PGs)) == list(ng)[0])
    rows.append(('Forecast forcing not joined to the reanalysis value at issue time', smp, gline(rl, 'Forcing as archived', 'noanc_gefs', 'std_gefs', 'noanc_vs_std_gefs', 'pers', 'with the join') + '. ' + gline(rl, 'Forcing rescaled to the reanalysis', 'noanc_gcal', 'std_gcal', 'noanc_vs_std_gcal', 'pers', 'with the join') + '.'))
    rl = 'no reanalysis in the last 120 h before issue time'; h120 = const(t, 'hours before issue time without reanalysis', '120', 'scripts/experiments/rev1/gefs_ensemble.py', 'docstring; LAG = 120')
    smp = f"{N(rl, 'sample, gauges', None, 0, f_gp, 'all rows', 'number of rows', exact=len(PGs))} gauges, {N(rl, 'sample, forecasts', None, 0, f_gp, f'all {len(PGs)} gauges', 'sum(n_win_s)', exact=int(PGs.n_win_s.sum()))} forecasts that have the forecasts of the five previous days"
    rows.append((f'No reanalysis in the last {h120} h before issue time; those hours are filled with the forecasts of the five previous days', smp, gline(rl, 'Forcing as archived', 'ops_gefs', 'std_gefs [s]', 'ops_vs_std_gefs', 'pers [s]', f'with reanalysis up to issue time') + '. ' + gline(rl, 'Forcing rescaled to the reanalysis', 'ops_gcal', 'std_gcal [s]', 'ops_vs_std_gcal', 'pers [s]', 'with reanalysis up to issue time') + '.'))
    rl = 'mean of the forecasts driven by the five members of the reforecast'; EG = F(f_gg); res = []
    for fv, intro in (('as archived', 'Forcing as archived'), ('mapped', 'Forcing rescaled to the reanalysis')):
        e = one(f_ge, forcing=fv, row='all leads'); fe = where(forcing=fv, row='all leads'); nb_, nt_ = e['gauges_better'].split('/'); g = lambda c, nm, nd: N(rl, f'{intro}, {nm}', e[c], nd, f_ge, fe, c)
        res.append(f"{intro}: skill over all leads {g('skill_ensemble_mean', 'skill', 1)} against {g('skill_control', 'skill of the control member', 1)} for the control member; RMSE lower by {g('ensemble_mean_vs_control_pct', 'RMSE lower by (%)', 2)}\\% " + par(g('lo', 'RMSE lower by, 95% interval, lower', 2), g('hi', 'RMSE lower by, 95% interval, upper', 2))
                   + f", and lower at {N(rl, f'{intro}, gauges with lower RMSE', nb_, 0, f_ge, fe, 'gauges_better (first number)')} of {N(rl, f'{intro}, gauges', nt_, 0, f_ge, fe, 'gauges_better (second number)')} gauges")
    smp = f"{N(rl, 'sample, gauges', None, 0, f_gg, 'all rows', 'number of rows', exact=len(EG))} gauges, {N(rl, 'sample, forecasts', None, 0, f_gg, f'all {len(EG)} gauges', 'sum(windows)', exact=int(EG.windows.sum()))} forecasts at 00~UTC in 2017"
    n5 = const(t, 'members of the reforecast', 'five', 'scripts/experiments/rev1/gefs_ensemble.py', 'docstring; MEMB')
    rows.append((f'Mean of the forecasts driven by the {n5} members of the reforecast, compared with the control member', smp, '. '.join(res) + '.'))
    reg = const(t, 'ocean regions of the bootstrap', '11', 'scripts/experiments/rev1/forcing_checks.py', 'docstring')
    body = (ARRB + '\\begin{tabular}{p{0.22\\textwidth}p{0.16\\textwidth}p{0.54\\textwidth}}\\toprule\nCheck & Sample & Result\\\\\\midrule\n' + '\n\\addlinespace[3pt]\n'.join(RR + c + ' & ' + RR + s + ' & ' + RR + r_ + '\\\\' for c, s, r_ in rows) + '\n\\bottomrule\\end{tabular}\n')
    caption = CAPTION[t].format(regions=reg)
    labels(t, [('lead times shown (h)', '8, 24', f_fc, 'rows 8 h, 24 h'), ('year in which the reanalysis changes', '2017', 'scripts/experiments/rev1/forcing_checks.py', 'docstring'), ('five-year periods of the wind comparison', '2017 to 2021, 2012 to 2016, 2007 to 2011', 'scripts/experiments/rev1/forcing_checks.py', ''),
               ('percentile of surge that defines a storm window', '99.9', 'scripts/experiments/rev1/precip_checks.py', 'docstring'), ('percentile forecast', '99', 'scripts/experiments/rev1/precip_checks.py', 'docstring'), ('level of the intervals (%)', '95', 'scripts/experiments/rev1/forcing_checks.py', '2.5th and 97.5th percentile of the bootstrap'),
               ('years and issue hour of the reforecast cycles', '00 UTC, 2012 and 2017', 'scripts/experiments/rev1/gefs_ensemble.py', 'docstring; YEARS')])
    return table_env(t, caption, body)

# ================================================================================================================ 8. sitab:sep
def table_sep():
    """a  outputs/rev1/storm_separation.csv, radius_km = 500 (scripts/experiments/rev1/storm_separation.py): class 'shared' = at least
       one training gauge within 500 km was at or above its own 99th percentile within 48 h of the peak hour; 'not in training
       nearby' = every other storm window. Skill = 100 * (1 - RMSE of the model / RMSE of persistence) over all windows of the
       class; intervals from a bootstrap over test gauges. Per-window values: storm_separation_windows.csv.
    b  outputs/rev1/storm_separation_yearblock.csv: the same classes inside 2012-2014 for run A1 (trained on all years) and run
       B1 (same seed, trained without 2012-2014) (scripts/experiments/rev1/storm_separation_figure.py; the script that wrote the
       file is not in scripts/rev1, so the intervals it gives are left out; its skill and peak capture are recomputed from
       storm_separation_yearblock_windows.csv with the formulas of a).
    c  outputs/rev1/regime_checks_submitted_model_distance.csv (scripts/experiments/rev1/regime_intervention_checks.py):
       text 'skill [low, high]', skill from the mean RMSE of the gauges of a class, region-block bootstrap."""
    t = 'sitab:sep'; O = 'outputs/rev1/'; f_s, f_w, f_y, f_yw, f_d = (O + x for x in ('storm_separation.csv', 'storm_separation_windows.csv', 'storm_separation_yearblock.csv', 'storm_separation_yearblock_windows.csv', 'regime_checks_submitted_model_distance.csv'))
    km = const(t, 'radius around the test gauge (km)', '500', 'scripts/experiments/rev1/storm_separation.py', 'docstring; rows with radius_km = 500'); h48 = const(t, 'hours before and after the peak', '48', 'scripts/experiments/rev1/storm_separation.py', 'docstring; argument --halfwidth, default 48')
    W = F(f_w) if USE_PER_GAUGE_TABLES and have(f_w) else None; rows = []; tot = 0
    def wstat(d, e, p): return 100 * (1 - np.sqrt((d[e] ** 2).mean()) / np.sqrt((d[p] ** 2).mean()))
    for cls, lab in (('shared', f'A training gauge within {km} km was at or above its own 99th percentile within {h48} h of the peak'), ('not in training nearby', f'No training gauge within {km} km did so')):
        r = one(f_s, radius_km='500', cls=cls); fl = where(radius_km='500', cls=cls); rl = 'a | ' + ('a training gauge within 500 km was at or above its own 99th percentile within 48 h of the peak' if cls == 'shared' else 'no training gauge within 500 km did so'); tot += int(r['windows'])
        d = (W[W.class_500km == 'shared'] if cls == 'shared' else W[W.class_500km != 'shared']) if W is not None else None; src = f"{f_w}, class_500km {'=' if cls == 'shared' else 'other than'} shared"
        ex = {'skill_8h': (wstat(d, 'e8', 'p8'), f'{src}: 100*(1-rms(e8)/rms(p8))'), 'skill_24h': (wstat(d, 'e24', 'p24'), f'{src}: 100*(1-rms(e24)/rms(p24))'), 'peak_capture': (float(d.point_at_peak.sum() / d.true_peak_cm.sum()), f'{src}: sum(point_at_peak)/sum(true_peak_cm)')} if d is not None else {}
        cells = [num(t, rl, 'storm windows', r['windows'], 0, f_s, fl, 'windows')]
        for c, nm, nd, sc in (('skill_8h', 'skill at 8 h (%)', 1, 1), ('skill_24h', 'skill at 24 h (%)', 1, 1), ('peak_capture', 'peak capture (%)', 0, 100)):
            e = ex.get(c, (None, '')); cells.append(str(num(t, rl, nm, r[c], nd, f_s, fl, c, scale=sc, exact=e[0], exact_src=e[1])) + ' ' + par(num(t, rl, nm + ', 95% interval, lower', r[c + '_lo'], nd, f_s, fl, c + '_lo', scale=sc), num(t, rl, nm + ', 95% interval, upper', r[c + '_hi'], nd, f_s, fl, c + '_hi', scale=sc)))
        rows.append(RR + lab + ' & ' + ' & '.join(cells) + '\\\\')
    chk(f'{t}: a, the two groups add up to all storm windows', tot == int(one(f_s, radius_km='500', cls='difference: shared minus not in training nearby')['windows']), str(tot))
    a = (panel('a', 'Storm windows at the test gauges, by the surge at nearby training gauges') + ARRB + '\\begin{tabular}{p{0.38\\textwidth}cccc}\\toprule\n & ' + stack('storm', 'windows') + ' & skill at 8 h (\\%) & skill at 24 h (\\%) & peak capture (\\%)\\\\\\midrule\n' + '\n'.join(rows) + '\n\\bottomrule\\end{tabular}\\\\[1.0em]\n')
    # part b
    b = ''
    if have(f_y):
        Y = F(f_yw) if USE_PER_GAUGE_TABLES and have(f_yw) else None; rows = []
        for th, head in (('p99.9', "Windows whose observed maximum reaches the gauge's 99.9th percentile (the storm windows of a)"), ('p99', "Windows whose observed maximum reaches the gauge's 99th percentile")):
            rows.append('\\multicolumn{8}{l}{\\textit{' + head + '}}\\\\')
            for cls, lab in (('shared', f'a training gauge within {km} km was at or above its 99th percentile'), ('not in training nearby', 'no such training gauge')):
                r = one(f_y, threshold=th, radius_km='500', cls=cls); fl = where(threshold=th, radius_km='500', cls=cls); rl = f"b | windows reaching the {'99.9th' if th == 'p99.9' else '99th'} percentile | {'a training gauge within 500 km was at or above its 99th percentile' if cls == 'shared' else lab}"
                d = Y[(Y.thr == th) & (Y.shared_500 == (cls == 'shared'))] if Y is not None else None; src = f'{f_yw}, thr = {th}, shared_500 = {cls == "shared"}'; cells = [num(t, rl, 'windows', r['windows'], 0, f_y, fl, 'windows')]
                for c, nm, nd, sc, e_, p_ in (('8h', 'skill at 8 h (%)', 1, 1, '8', 'p8'), ('24h', 'skill at 24 h (%)', 1, 1, '24', 'p24'), ('peak', 'peak capture (%)', 0, 100, None, None)):
                    for run, k, rn in (('A1', 'a', 'run trained on all years'), ('B1', 'b', 'run trained without 2012 to 2014')):
                        ex = (None, '') if d is None else ((wstat(d, k + e_, p_), f'{src}: 100*(1-rms({k}{e_})/rms({p_}))') if e_ else (float(d[f'{k}_peak'].sum() / d.true_peak.sum()), f'{src}: sum({k}_peak)/sum(true_peak)'))
                        cells.append(num(t, rl, f'{nm}, {rn}', r[f'{run}_{c}'], nd, f_y, fl, f'{run}_{c}', scale=sc, exact=ex[0], exact_src=ex[1]))
                rows.append(RR + cap(lab) + ' & ' + ' & '.join(cells) + '\\\\')
            rows.append('\\addlinespace')
        OMITTED.append((t, 'b | all rows', 'interval of the difference between the two runs', f'{f_y} gives a difference with an interval (columns B1_minus_A1_*), but no script in scripts/rev1 writes this file, so how the interval was computed is not documented'))
        b = (panel('b', 'Windows inside 2012 to 2014, for a run trained on all years (with) and a run trained without those years (without)') + '\\begin{tabular}{p{0.33\\textwidth}ccccccc}\\toprule\n & & \\multicolumn{2}{c}{skill at 8 h (\\%)} & \\multicolumn{2}{c}{skill at 24 h (\\%)} & \\multicolumn{2}{c}{peak capture (\\%)}\\\\\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\n'
             ' & windows & with & without & with & without & with & without\\\\\\midrule\n' + '\n'.join(rows[:-1]) + '\n\\bottomrule\\end{tabular}\\\\[1.0em]\n')
    else: omit(t, 'b', 'whole part', f'{f_y} is missing')
    # part c
    rows = []; D = T(f_d); pat = re.compile(r'^(-?\d+(?:\.\d+)?) \[(-?\d+(?:\.\d+)?), (-?\d+(?:\.\d+)?)\]$'); ng = 0
    for grp, lab in (('nearest training gauge within 100 km', 'within 100 km'), ('100 to 250 km', '100 to 250 km'), ('250 to 500 km', '250 to 500 km'), ('beyond 500 km', 'beyond 500 km')):
        r = one(f_d, group=grp); fl = where(group=grp); rl = f'c | {lab}'; cells = [num(t, rl, 'gauges', r['gauges'], 0, f_d, fl, 'gauges')]; ng += int(r['gauges'])
        for L in ('8 h', '24 h'):
            v, lo, hi = pat.match(r[L]).groups(); nt = f'part of the text "{r[L]}"'
            cells.append(str(num(t, rl, f'skill at {L} (%)', v, 1, f_d, fl, L, note=nt)) + ' ' + par(num(t, rl, f'skill at {L} (%), 95% interval, lower', lo, 1, f_d, fl, L, note=nt), num(t, rl, f'skill at {L} (%), 95% interval, upper', hi, 1, f_d, fl, L, note=nt)))
        rows.append(cap(lab) + ' & ' + ' & '.join(cells) + '\\\\')
    chk(f'{t}: c, the four distance classes add up to all test gauges', ng == int(one(f_d, group='all 84')['gauges']), str(ng))
    for x in ('100', '250'): const(t, f'limit of a distance class (km): {x}', x, 'scripts/experiments/rev1/regime_intervention_checks.py', '')
    c_ = panel('c', 'Test gauges by the distance to the nearest training gauge') + '\\begin{tabular}{lccc}\\toprule\nNearest training gauge & gauges & skill at 8 h (\\%) & skill at 24 h (\\%)\\\\\\midrule\n' + '\n'.join(rows) + '\n\\bottomrule\\end{tabular}\n'
    reg = const(t, 'ocean regions of the bootstrap in c', '11', 'scripts/experiments/rev1/regime_intervention_checks.py', 'docstring')
    nb = const(t, 'bootstrap resamples in a and in c', '4,000', 'scripts/experiments/rev1/storm_separation.py', 'B = 4000 and scripts/experiments/rev1/regime_intervention_checks.py for c')
    caption = CAPTION[t].format(regions=reg, resamples=nb)
    labels(t, [('lead times shown (h)', '8, 24', f_s, 'columns skill_8h, skill_24h'), ('percentile of surge that defines a storm window', '99.9', 'scripts/experiments/rev1/storm_separation.py', 'docstring'), ('percentile that a training gauge must reach, and second set of windows in b', '99', 'scripts/experiments/rev1/storm_separation.py', 'docstring; rows threshold = p99 of storm_separation_yearblock.csv'),
               ('years of part b', '2012 to 2014', 'scripts/experiments/rev1/storm_separation_figure.py', 'docstring'), ('level of the intervals (%)', '95', 'scripts/experiments/rev1/storm_separation.py', '2.5th and 97.5th percentile of the bootstrap'), ('limit of the last distance class (km)', '500', 'scripts/experiments/rev1/regime_intervention_checks.py', '')])
    return table_env(t, caption, a + b + c_)

# ================================================================================================================ main
BANNED = [r'pooled', r'zero-shot', r'flagship', r'delivered', r'ladder', r'\bbeats?\b', r'regime', r'p99', r'q90', r'q99', r'anchored', r'gcal', r'\bS0\b', r'\bA1\b', r'\bB1\b', r'\bC1\b', r'\bD1\b', r'\bM1\b', r'\bRN\b', r'\bRK\b',
          r'\u2014', r'---', r'rather than', r'\bnot\b[^.;]{0,60}\bbut\b', r'\+\s?\d', r'\$\+']
def main():
    tables = [table_abs(), table_checks(), table_season(), table_oper(), table_comp(), table_warn(), table_forcing(), table_sep()]
    tex = '% Written by scripts/experiments/rev1/make_si_tables.py from the CSV files of outputs/. Every number is traced in ledger_si_tables.csv beside this file. Change the script, not this file.\n' + '\n'.join(tables)
    os.makedirs(os.path.dirname(os.path.join(ROOT, TEX_OUT)), exist_ok=True); os.makedirs(os.path.dirname(os.path.join(ROOT, LEDGER_OUT)), exist_ok=True)
    for pat in BANNED:
        hits = [m.group(0) for m in re.finditer(pat, tex.split('\n', 1)[1], flags=0 if pat.startswith(r'\b') and pat[2].isupper() else re.I)]
        chk(f'wording: no match of {pat!r} in the tables', not hits, str(hits[:5]))
    # every number that the tables print must be in the ledger (layout commands are taken out first)
    strip = lambda x: re.sub(r'\\begin\{tabular\}(\[[bt]\])?\{(?:[^{}]|\{[^{}]*\})*\}|\\multicolumn\{\d+\}|\\cmidrule\(lr\)\{\d+-\d+\}|\\\\\[[\d.]+em\]|\\vspace\{[\d.]+em\}|\\setlength\{\\tabcolsep\}\{[\d.]+pt\}|\\addlinespace\[\d+pt\]', ' ', x).replace('{,}', ',')
    NUMBER = r'(?<![A-Za-z0-9])\d+(?:,\d{3})*(?:\.\d+)?'
    for tb in tables:
        lab = re.search(r'\\label\{(.*?)\}', tb).group(1); known = {x for r in LEDGER if r['table'] == lab for x in re.findall(NUMBER, r['printed'])}; stray = sorted({x for x in re.findall(NUMBER, strip(tb.replace('\\label{' + lab + '}', ''))) if x not in known})
        chk(f'{lab}: every number printed in the table is in its ledger rows', not stray, 'not in the ledger: ' + ', '.join(stray))
    with open(os.path.join(ROOT, TEX_OUT), 'w', encoding='utf-8', newline='\n') as fh: fh.write(tex)
    cols = ['table', 'row', 'column', 'printed', 'unrounded', 'source_file', 'source_filter', 'source_column', 'check_value', 'note']
    with open(os.path.join(ROOT, LEDGER_OUT), 'w', encoding='utf-8', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=cols, lineterminator='\n'); w.writeheader(); [w.writerow(r) for r in LEDGER]
    bad = [c for c in CHECKS if not c[1]]; read = sorted(set(_TXT) | set(_NUM) | OTHER_READ); out1 = [f for f in read if not f.startswith('outputs/rev1/')]
    print(f'wrote {TEX_OUT} ({len(tables)} tables, {len(tex):,} characters) and {LEDGER_OUT} ({len(LEDGER):,} rows)')
    print(f'files read: {len(read)}, of which {len(read) - len(out1)} in outputs/rev1 and {len(out1)} elsewhere')
    for f in out1: print('  ' + f)
    print(f'checks: {len(CHECKS) - len(bad)} of {len(CHECKS)} passed')
    for n_, _, d_ in bad: print(f'  FAILED  {n_}  [{d_}]')
    print(f'cells left out: {len(OMITTED)}')
    for o in OMITTED: print('  ' + ' | '.join(o))
    print(f'cells on a rounding boundary that no file settles (rounded half away from zero): {len(TIES)}')
    for x in TIES: print(f'  {x[0]} | {x[1]} | {x[2]} | CSV cell {x[3]} printed with {x[4]} decimals | {x[5]}')
    return 1 if bad else 0

if __name__ == '__main__':
    sys.exit(main())
