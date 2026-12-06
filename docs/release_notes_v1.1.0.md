# v1.1.0: first revision (December 2026)

Release accompanying the first revision of the manuscript *Storm surge forecasts from a global tide-gauge network* (Heshan
Chen and Andrew Kruczkiewicz). Everything of v1.0.0 is kept; this release adds the experiments made for the revision. The
Zenodo concept DOI 10.5281/zenodo.22787673 covers every version and resolves to the latest one.

## Added

- `models/`: 22 trained checkpoints (37 in all). Three further runs of the full model, one run trained without 2012 to 2014,
  one without the precipitation input, one with the restricted seismic mask, ten runs of the composition experiment at 298
  gauges and six of the shelf-width experiment. `docs/REVISION_RUNS.md` lists each run with its training set and seed.
- `catalog/`: the eleven split files of the new training sets (`exp_split_rev1_*.csv`) with their manifests, and the list of
  gauge and earthquake pairs with a recorded tsunami run-up (`rev1_seismic_confirmed_pairs.csv`).
- `outputs/`: the evaluation tables and logs of the new runs and of the new evaluations of the submitted model
  (`eval_full_lstmq_rev1_*`), the training logs (`train_lstmq_rev1_*.log`), and the sampled perturbed members of the GEFSv12
  reforecast for 2017 (`gefs_members/`).
- `outputs/rev1/`: the result tables behind the supplementary tables added in the revision, the figures as printed in the
  revised manuscript (`paper_figures/`), and the generated tables with their ledger (`si_tables/`).
- `scripts/experiments/rev1/`: the scripts of these experiments, the training chains and the download scripts.
  `scripts/figures/rev1/`: the scripts of the redrawn figures.

## Changed

- `scripts/train.py` and `scripts/eval_full.py` gained optional switches used by the revision (seed, years left out of
  training, precipitation off, source of the per-gauge constants, restriction of the evaluation to a period, per-window
  store). The training recipe is unchanged, and without the switches the evaluation reproduces the tables of v1.0.0: the
  re-evaluation of the submitted model (`outputs/eval_full_lstmq_rev1_S0_cont.csv`) equals
  `outputs/eval_full_lstmq_v2final_cont.csv` in every column the two files share.
- README: the table of manuscript elements follows the numbering of the revised manuscript, which has no Extended Data
  items; the data sources of the revision are listed.

## What is not in the release

- Per-window stores of forecasts (120 MB per run): `scripts/eval_full.py --dump` regenerates them.
- Data of other providers (operational forecasts, observations, tropical-cyclone tracks, tsunami records, bathymetry): the
  README names each source.

## Checks

```bash
python scripts/verify_numbers_cont.py                    # numbers of the submitted manuscript, continuous windows
python scripts/experiments/rev1/make_si_tables.py        # rebuilds the tables added in the revision and checks every number
```
