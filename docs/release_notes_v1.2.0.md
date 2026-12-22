# v1.2.0: second revision (December 2026)

Release accompanying the second revision of the manuscript *Storm surge forecasts from a global tide-gauge network* (Heshan
Chen and Andrew Kruczkiewicz). Everything of v1.1.0 is kept; this release adds the case study on the Brazilian coast
(Supplementary Note 2, Supplementary Tables 17 and 18, Supplementary Fig. 9). The Zenodo concept DOI 10.5281/zenodo.22787673
covers every version and resolves to the latest one.

## Added

- `scripts/experiments/rev1/brazil_*.py`, `dl_ibge_daily.py`, `dl_ioc_brazil_full.py`: download, cleaning and processing of
  the Brazilian records, the evaluation at the gauges, the comparison of the groups of training runs and the figure.
  `train_extra_gauge.py` is `scripts/train.py` with one addition, a list of extra training gauges; `run_brazil_added.sh` and
  `run_brazil_to2016.sh` train and score the six runs. `make_case_study_tables.py` writes the two tables and the note.
- `models/`: six trained checkpoints (43 in all), the recipe of the submitted model with the gauge Imbituba added to the
  training set, three with its whole record and three with the record cut at the end of 2016. `docs/REVISION_RUNS.md` lists
  them (F1 to F3, G1 to G3). `catalog/extra_train_imbituba.csv` and `catalog/extra_train_imbituba_to2016.csv` name the
  extra gauge and its files; `outputs/train_lstmq_rev1_{F,G}{1,2,3}.log` are the training logs.
- `outputs/rev1/brazil/`: the result tables of the case study. `case_study_records_gesla3.csv`,
  `case_study_records_other_sources.csv` and `case_study_skill.csv` are Supplementary Tables 17a, 17b and 18. The other
  tables are outputs of the scripts cut to the rows and columns that the paper prints or draws.
- `outputs/rev1/paper_figures/brazil_added_gauge.pdf` (Supplementary Fig. 9) with the values drawn, and
  `outputs/rev1/si_tables/si_case_study.tex` with `ledger_case_study.csv` (every printed number with its source).

## Changed

- README, `NUMBERS.md`, `docs/REVISION_RUNS.md`, `CITATION.cff` and the Zenodo metadata name the new release. No script,
  table or model of v1.1.0 was changed.

## What is not in the release

- The Brazilian records. They belong to IBGE, the University of Hawaii Sea Level Center, SiMCosta and the IOC Sea Level
  Station Monitoring Facility; the README names each source, and the scripts rebuild the records from them.
- The evaluation tables of single runs and the per-window forecasts of the case study: `brazil_eval.py` and
  `brazil_tramandai_dense.py` write them from the rebuilt records.

## Checks

```bash
python scripts/verify_numbers_cont.py                              # numbers of the submitted manuscript, continuous windows
python scripts/experiments/rev1/make_si_tables.py                  # tables of the first revision
python scripts/experiments/rev1/brazil_added_gauge_figure.py       # redraws Supplementary Fig. 9 from the released tables
```
