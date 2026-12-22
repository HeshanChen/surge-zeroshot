# Storm surge forecasts from a global tide-gauge network

Code, frozen splits, model checkpoints and evaluation artifacts for the manuscript *Storm surge forecasts from a global
tide-gauge network* (Heshan Chen and Andrew Kruczkiewicz, 2026). An earlier draft of the same work (July 2026, never posted or submitted anywhere) carried the title
*Zero-shot probabilistic storm-surge forecasting from gauged to ungauged coasts*; its artifacts are kept here as the record
of that version.

Release v1.1.0 (December 2026) accompanies the first revision of the manuscript. It adds the experiments of the revision:
22 further trained models with their split files, training logs and evaluation tables, the scripts and result tables behind
the supplementary tables added in the revision, and the figures redrawn for it. `docs/release_notes_v1.1.0.md` lists the
additions and `docs/REVISION_RUNS.md` the new training runs.

Release v1.2.0 (December 2026) accompanies the second revision. It adds the case study on the Brazilian coast (Supplementary
Note 2, Supplementary Tables 17 and 18, Supplementary Fig. 9): the scripts that clean and process the Brazilian records, the
evaluation at five gauges outside the dataset, six further trained models with the gauge Imbituba added to the training set,
the result tables and the figure. `docs/release_notes_v1.2.0.md` lists the additions.

The numbers of the submitted manuscript are asserted from the committed artifacts by two audit gates:

```bash
python scripts/verify_numbers_cont.py   # manuscript: continuous evaluation windows (the primary set), 168 checks
python scripts/verify_numbers.py        # July 2026 draft: all evaluation windows, 69 checks
```

`NUMBERS.md` maps every manuscript claim to its artifact and to the script that produced it. The supplementary tables added
in the revision are written by `scripts/experiments/rev1/make_si_tables.py`, which checks every number it prints against the
result tables and records the source of each in `outputs/rev1/si_tables/ledger_si_tables.csv`.

## What the manuscript uses and where it lives

| Manuscript element | Artifacts and models |
|---|---|
| Main evaluation: 84 pre-specified marine test gauges, model trained on 760 gauges (Table 1, Fig. 2, Supplementary Table 4) | `outputs/eval_full_lstmq_v2final_cont.{csv,log}` (all windows: `eval_full_lstmq_v2final.*`), `outputs/perlead_full_cont.csv`, `models/deploy_760_best.pt` |
| Four withheld regions (Fig. 4, Supplementary Table 8) | `outputs/eval_full_lstmq_v2rot{jp,eu,na,ocr2}_cont.*`, `models/rot_*_best.pt`; composition of the test sets (lake, river and inner-estuary gauges) in `catalog/rotation_test_domain.csv` |
| Europe intervention, composition at 298 gauges, matched-update control (Results, Methods) | `outputs/eval_full_lstmq_v2eu299_cont.*`, `v2c298strat_cont.*`, `v2c298usjp_cont.*`, `v2g64ms_cont.*`, `v2g256ms_cont.*`; checkpoints under `models/`; training logs `outputs/train_lstmq_v2{eu299,c298strat,c298usjp,g64ms,g256ms}.log` |
| Training-set size, 64 to 760 gauges (Fig. 5, Supplementary Table 9) | `outputs/eval_full_lstmq_v2g{64,128,256,384,512,512r2,640}_cont.*` |
| Model without local observations and comparison with the hydrodynamic reanalysis (Table 2, Supplementary Note 1, Supplementary Fig. 6, Supplementary Table 11) | `outputs/eval_forcing_only_*_cont.csv`, `outputs/eval_gtsm_symmetric_cont.{csv,log}`, `outputs/gtsm_mapping.csv`, `models/gaugefree_760_best.pt` |
| Percentile forecasts and pinball scores (Results, Supplementary Table 12b) | `outputs/eval_full_lstmq_v2final_cont.log`, `outputs/eval_pinball_cont.{csv,log}` |
| Forecast forcing (Supplementary Tables 5 and 6, Supplementary Fig. 4) | `outputs/eval_gefs_season*.{csv,log}`, `outputs/gefs_season/*.npz` (sampled GEFSv12 reforecast forcing, one file per 00 UTC cycle of 2012 and 2017), `outputs/eval_gefs_v3.{csv,log}` |
| Architecture comparison (Supplementary Table 14) | `outputs/eval_full_lstmq_v2n298_cont.*`, `outputs/eval_full_v7e_n298v_cont.*`, `outputs/eval_chronos_bolt-small_masked_cont.*`, `outputs/train_v7e_*.log` |
| Block-bootstrap intervals (Methods) | `outputs/bootstrap_cis_cont.txt` |
| Dataset chain, effective fold sizes, join share, seismic mask (Methods, Supplementary Table 16, Supplementary Fig. 8) | `outputs/audit_universe_loadability.csv`, `outputs/join_share_audit.csv`, `outputs/audit_window_count.csv`, `outputs/seismic_exceedance_audit.csv`, `outputs/tsunami_mask_annex.csv`, `outputs/tsunami_mask_annex_table.tex`, `outputs/figS3_tsunami_mask.pdf` |
| **Added in the first revision (v1.1.0)** | |
| Reference forecasts and absolute errors (Supplementary Table 2; Methods, further reference forecasts) | `outputs/rev1/baselines_by_lead.csv`, `outputs/rev1/baselines_summary.csv`, `outputs/rev1/baselines_context_summary.csv`, `outputs/rev1/baselines_context_configs.csv`, `outputs/rev1/context_regression_storms.csv`, `outputs/rev1/local_regression_storms.csv`; `scripts/experiments/rev1/baselines_eval.py`, `baselines_context.py`, `context_regression_storms.py`, `local_regression_storms.py` |
| Checks of the main evaluation: three further training runs, a run trained without 2012 to 2014, per-gauge constants from the other half of each record, restricted seismic mask (Supplementary Table 3; Table 1, last row) | `outputs/eval_full_lstmq_rev1_{S0,A1,A2,A3,B1,M1}_cont.{csv,log}`, `outputs/eval_full_lstmq_rev1_{S0,A1,A2,A3,B1}_y1214_cont.*`, `outputs/eval_full_lstmq_rev1_S0_crossfit_cont.*`, `outputs/eval_full_lstmq_rev1_S0_crossfit_tides_cont.*`, `outputs/eval_full_lstmq_rev1_{S0,A1,M1}_cmask_cont.*`, `outputs/rev1/checks_760.csv`, `outputs/rev1/summary.tsv`, `outputs/rev1/mask_retrain_summary.csv`, `outputs/rev1/seismic_mask_check.csv`, `outputs/rev1/tidal_halves.csv`, `catalog/rev1_seismic_confirmed_pairs.csv`; `models/deploy_760_seed{1,2,3}_best.pt`, `models/deploy_760_without_2012_2014_seed1_best.pt`, `models/deploy_760_confirmed_seismic_mask_seed1_best.pt` |
| Forecast forcing rescaled to the reanalysis (Supplementary Table 5, last column) | `outputs/rev1/baselines_gefs*.csv`, `outputs/rev1/gefs_ops_peaks.csv`, `outputs/rev1/gefs_ensemble_envelope.csv`; `scripts/experiments/rev1/baselines_gefs.py` |
| Comparison with operational surge forecasts (Supplementary Table 7) | `outputs/rev1/estofs_{summary,per_gauge,by_lead}_2021_2022.csv`, `outputs/rev1/europe_{summary,per_gauge,by_lead}.csv`; `scripts/experiments/rev1/estofs_compare.py`, `europe_compare.py` and the download scripts `dl_*.py` |
| Composition and shelf width at 298 training gauges (Supplementary Table 10) | `outputs/eval_full_lstmq_rev1_C{1,2,3,4,5,6,7,8,9,10}_cont.*`, `outputs/eval_full_lstmq_rev1_R{N,K}{1,2,3}_cont.*`, `outputs/rev1/composition_c1_c10.csv`, `outputs/rev1/composition_c1_c10_runs.csv`, `outputs/rev1/regime_intervention_summary.csv`, `outputs/rev1/regime_intervention_runs.csv`, `outputs/rev1/regime_checks_training_sets.csv`, `outputs/regime_shelf_descriptors.csv`; split files `catalog/exp_split_rev1_*.csv`; `models/composition_298_*`, `models/shelf_298_*` |
| Warning scores, reliability by class, pinball score by lead, timing and height of the peak (Supplementary Table 12) | `outputs/rev1/warning_detection.csv`, `outputs/rev1/warning_pinball_by_lead.csv`, `outputs/rev1/warning_peak_timing.csv`, `outputs/rev1/warning_reliability3.csv`; `scripts/experiments/rev1/warning_metrics.py` |
| Separation between training and test data (Supplementary Table 13) | `outputs/rev1/storm_separation.csv`, `outputs/rev1/storm_separation_windows.csv`, `outputs/rev1/storm_separation_yearblock.csv`, `outputs/rev1/storm_separation_yearblock_windows.csv`, `outputs/rev1/regime_checks_submitted_model_distance.csv`; `scripts/experiments/rev1/storm_separation.py`, `storm_separation_yearblock.py`, `regime_intervention_checks.py` |
| Checks of the weather input (Supplementary Table 15) | `outputs/rev1/forcing_checks.csv`, `outputs/rev1/forcing_2017_change.csv`, `outputs/rev1/seacell_forcing_ratio.csv`, `outputs/rev1/precip_checks.csv`, `outputs/rev1/precip_checks_storm.csv`, `outputs/rev1/tc_stratification.csv`, `outputs/rev1/gefs_ops_checks.csv`, `outputs/rev1/gefs_ensemble_skill.csv`, `outputs/eval_full_lstmq_rev1_S0_{pre2017,from2017,from2017_periodscalars,seacells,precipoff_infer}_cont.*`, `outputs/eval_full_lstmq_rev1_D1_cont.*`, `outputs/gefs_members/p0{1,2,3,4}/*.npz` (the four perturbed members of the reforecast, 2017); `models/deploy_760_no_precipitation_seed1_best.pt` |
| Skew surge (Methods) | `outputs/rev1/skew_surge.csv`; `scripts/experiments/rev1/skew_surge.py` |
| Figures as printed in the revised manuscript | `outputs/rev1/paper_figures/*.pdf` with their scripts in `scripts/figures/rev1/`; the five figures that did not change are the files of v1.0.0 in `outputs/` |
| The supplementary tables added in the revision | `scripts/experiments/rev1/make_si_tables.py` writes `outputs/rev1/si_tables/si_new_tables.tex` and `outputs/rev1/si_tables/ledger_si_tables.csv` (every printed number with the file and cell it comes from) |
| **Added in the second revision (v1.2.0)** | |
| Case study on the Brazilian coast: the records, skill at five gauges outside the dataset, one gauge added to training (Supplementary Note 2, Supplementary Tables 17 and 18, Supplementary Fig. 9) | `outputs/rev1/brazil/case_study_records_gesla3.csv`, `case_study_records_other_sources.csv`, `case_study_skill.csv`, `groups_imbituba_only_vs_base.csv`, `timesplit_imbituba_to2016{,_runs}.csv`, `tramandai_dense_runs.csv` and the tables of the record checks beside them; `outputs/rev1/paper_figures/brazil_added_gauge.pdf` with `brazil_added_gauge_values.csv`; `outputs/rev1/si_tables/si_case_study.tex` and `ledger_case_study.csv`; `models/deploy_760_plus_imbituba{,_to2016}_seed{1,2,3}_best.pt`; `catalog/extra_train_imbituba{,_to2016}.csv`; `scripts/experiments/rev1/brazil_*.py`, `train_extra_gauge.py`, `run_brazil_{added,to2016}.sh`, `make_case_study_tables.py` |

Training logs exist for the seven runs made after run logging was added (September 2026) and for the 28 runs of the two revisions
(`outputs/train_lstmq_rev1_*.log`); the earlier runs are represented by their checkpoints and evaluation logs. Per-window predictions of the hydrodynamic comparison (160 MB) are
regenerable with `scripts/experiments/eval_gtsm_symmetric.py` and are not committed.

## Repository map

```
src/               model (encoder-decoder LSTM, 6.35M parameters), attention model of the factor study, data loading, surge extraction
scripts/
  pipeline/        GESLA-3 download, point forcing via Open-Meteo, segmented detide and QC, static attributes, split construction
  train.py         training (validation-fold checkpoint selection; --forcing_only for the gauge-free variant)
  eval_full.py     canonical evaluation ([A] per-lead, [B] event-conditioned, [C] peak buckets, [D] quantiles, [W] window continuity)
  experiments/     gauge-free ladder, hydrodynamic head-to-head, GEFSv12 forcing checks, trailing-window causality check,
                   pinball scores, ENSO stratification, Chronos baseline, attention model training
  experiments/rev1/  experiments of the first revision: training chains (run_*.sh), reference forecasts, warning scores,
                   comparison with operational forecasts, checks of the weather input, separation of training and test
                   data, shelf-width experiment, download scripts (dl_*), and the generator of the new supplementary tables;
                   from v1.2.0 the case study on the Brazilian coast (brazil_*.py, train_extra_gauge.py, make_case_study_tables.py)
  figures/         every figure of the submitted manuscript, including the seismic-mask annex (tsunami_mask_annex.py)
  figures/rev1/    the figures redrawn for the revised manuscript
  verify_numbers_cont.py, verify_numbers.py   audit gates
  bootstrap_cis.py, compare_cont.py, audit2_numbers.py, summarize_eval_logs.py   derived tables and intervals
catalog/           frozen splits (deployment, four rotations, ladder, ablations), station attributes, QC table,
                   cleaned station list, M7+ earthquake catalogue, rotation test-set domain classification
models/            43 checkpoints of record: fifteen of the submitted version, the 22 runs of the first revision and the six
                   runs of the case study (docs/REVISION_RUNS.md)
outputs/           evaluation artifacts of record (per-gauge tables and full logs), provenance tables, figures
  rev1/            result tables of the revision, the figures as printed (paper_figures/), the generated tables (si_tables/)
docs/              how the splits were built (SPLITS.md), experiment ledger, protocol and evaluation audits
```

## Running the code

Every script resolves the repository root from its own location (or from `SURGE_ROOT` if set), so the scripts run from
any working directory; checkpoints are referenced by their names under `models/`. Raw data (`data/`) is not included;
steps 1 to 3 rebuild it from public sources (hours of download plus CPU time).

1. `python scripts/pipeline/download_gesla.py` (GESLA-3 water levels, public S3 bucket)
2. `python scripts/pipeline/fetch_era5.py` (point forcing via the Open-Meteo historical archive, open, no registration)
3. `python scripts/pipeline/batch_detide.py` (segmented harmonic detide, 30-day high-pass, QC)
4. `python scripts/train.py --split exp_split_final.csv` (12 epochs; checkpoint selected by zero-shot skill on the 40-gauge validation fold, never the test fold)
5. `python scripts/eval_full.py --model lstmq --ckpt models/deploy_760_best.pt --split exp_split_final.csv --tag myrun --continuous_only --residual`
   (output format matches `outputs/eval_full_lstmq_v2final_cont.{csv,log}`)

Steps 4 and 5 reproduce the deployment result from the frozen splits. `scripts/compare_cont.py` and
`scripts/audit2_numbers.py` regenerate `outputs/compare_cont.txt` and `outputs/audit2_numbers.txt` from the committed
evaluation tables; `extract_eot20_statics.py` and `fit_sigma_hat.py` regenerate their artifacts byte-identically.

### Experiments of the first revision

- Training. `scripts/experiments/rev1/run_must.sh`, `run_regime.sh` and `run_maskretrain.sh` train and evaluate the 22 new runs
  with fixed seeds (functions in `chain_lib.sh`; zsh). They write checkpoints to `outputs/baseline_lstmq_rev1_<run>_best.pt`;
  the weights of these runs as used in the manuscript are in `models/` under the names listed in `docs/REVISION_RUNS.md`.
- Per-window forecasts. Several analysis scripts read a store of every forecast window of a run
  (`outputs/rev1/dump_<run>.npz`, 120 MB each). The stores are not part of the release; `scripts/eval_full.py --dump FILE`
  writes one in a few minutes per run, and the chains show the exact calls.
- Third-party data. The comparison with operational forecasts, the tropical-cyclone stratification and the check of the
  seismic mask read data of other providers, which are not redistributed here. The table below names each source; the
  scripts `scripts/experiments/rev1/dl_*.py` fetch them where a script exists.
- Tables. `python scripts/experiments/rev1/make_si_tables.py` rebuilds the supplementary tables added in the revision from
  the result tables in `outputs/` and stops if a printed number does not match its source.

### Case study on the Brazilian coast (v1.2.0)

- Figure. `python scripts/experiments/rev1/brazil_added_gauge_figure.py` redraws Supplementary Fig. 9 from the released tables
  in `outputs/rev1/brazil/`.
- Records. The Brazilian records are not redistributed. `dl_ibge_daily.py`, `brazil_ibge_parse.py`, `brazil_ibge_daily.py`,
  `brazil_ibge_composite.py`, `brazil_neighbour_screen.py` and `brazil_process.py` rebuild the IBGE records from the public
  archive, `brazil_simcosta_hourly.py` and `brazil_simcosta_process.py` the Tramandaí record from a file of the SiMCosta data
  portal, and `brazil_fetch_era5.py` fetches the forcing. `brazil_stations.py` lists the records and loads them.
- Evaluation and training. `brazil_eval.py` scores a checkpoint at the gauges and `brazil_tramandai_dense.py` scores every
  hourly window at Tramandaí. `run_brazil_added.sh` and `run_brazil_to2016.sh` train and score the six runs with Imbituba in
  training (`train_extra_gauge.py`), and `brazil_groups.py` and `brazil_timesplit.py` compare the groups of runs. These
  scripts need the rebuilt records.
- Tables. `make_case_study_tables.py` wrote Supplementary Tables 17 and 18 and the note
  (`outputs/rev1/si_tables/si_case_study.tex`) and checked every printed number against its source
  (`outputs/rev1/si_tables/ledger_case_study.csv`); it also needs the rebuilt records. The result tables in
  `outputs/rev1/brazil/` hold the rows and columns that the paper prints or draws.

## Data sources (all open)

| Source | Use | Access |
|---|---|---|
| GESLA-3 tide gauges | water levels, surge targets | public |
| Open-Meteo historical archive (ERA5, ERA5-Land, IFS) | point atmospheric forcing | open, no registration |
| EOT20 (SEANOE) | gauge-free tidal statics | open, no registration |
| USGS M7+ catalogue | seismic (tsunami and seiche) masking | open |
| GEFSv12 reforecast (AWS) | real-forecast forcing checks | open |
| GTSM v3 surge reanalysis (Copernicus CDS) | hydrodynamic baseline, comparison only | registration (not part of the forecasting pipeline) |
| NOAA ESTOFS station forecasts (AWS bucket `noaa-gestofs-pds`) | operational surge forecasts at ten US test gauges | open; `dl_estofs_points.py` |
| NOAA CO-OPS water levels and tide predictions (API) | observations at the ten US gauges of that comparison | open; `dl_coops.py` |
| NOAA GEFS operational forecasts (AWS bucket `noaa-gefs-pds`) | forcing of the model in the comparison with operational forecasts | open; `dl_gefs_op.py` |
| GEFSv12 reforecast, perturbed members (AWS bucket `noaa-gefs-retrospective`) | five-member forcing, 2017 | open; `dl_gefs_members.py`; sampled values at the test gauges in `outputs/gefs_members/` |
| NOOS MATROOS (Rijkswaterstaat) | UK Met Office surge forecasts and observations at four European test gauges | open access to the series used; `dl_matroos_europe.py` |
| IOC Sea Level Station Monitoring Facility | observations at Holyhead and Weymouth | open; `dl_ioc_uk.py` |
| NOAA NCEI/WDS global historical tsunami database | check of the seismic mask | open; `dl_ncei_tsunami.py` |
| IBTrACS v04r01 (NOAA NCEI) | tropical-cyclone tracks | open; file `IBTrACS.ALL.v04r01.nc` |
| ETOPO 2022 (NOAA NCEI) | shelf width at each gauge | open |
| IBGE RMPG, the permanent tide gauge network of Brazil (consolidated hourly series and raw daily files) | records of the case study on the Brazilian coast | open; `dl_ibge_daily.py` for the daily files |
| UHSLC research quality hourly data | second copy of the IBGE records | open |
| SiMCosta data portal | Tramandaí record of the case study | registration (not part of the forecasting pipeline) |
| IOC Sea Level Station Monitoring Facility, Brazilian stations | comparison only | open; `dl_ioc_brazil_full.py` |

## License

Code and artifacts: MIT. The underlying third-party datasets retain their own licences and terms.

## How to cite

Each GitHub release of this repository is archived on Zenodo. The concept DOI 10.5281/zenodo.22787673 always resolves to
the latest archived version; v1.0.0 (the submission release, September 2026) is 10.5281/zenodo.22787674, and v1.1.0 (first
revision) and v1.2.0 (second revision), both of December 2026, are archived under the same concept DOI.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22787673.svg)](https://doi.org/10.5281/zenodo.22787673)

Software: Chen, H. and Kruczkiewicz, A. (2026). surge-zeroshot: code, frozen splits, evaluation protocol and trained models
for "Storm surge forecasts from a global tide-gauge network" (v1.2.0). Zenodo. https://doi.org/10.5281/zenodo.22787673

Manuscript: Chen, H. and Kruczkiewicz, A. (2026). Storm surge forecasts from a global tide-gauge network. Submitted.

`CITATION.cff` carries the same metadata for GitHub's "Cite this repository" button; `.zenodo.json` sets the metadata of the
Zenodo record.
