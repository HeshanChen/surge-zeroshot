# Training runs of the revisions (v1.1.0 and v1.2.0)

All runs use the training recipe of the submitted model (`scripts/train.py`), with the seed fixed. The codes below appear in
the names of the result tables: `outputs/eval_full_lstmq_rev1_<code>_cont.{csv,log}` is the evaluation on continuous windows
at the 84 test gauges, and `outputs/train_lstmq_rev1_<code>.log` the training log.

| Code | Training run | Training set | Seed | Weights |
|---|---|---|---|---|
| S0 | the submitted model, evaluated again with the scripts of the revision | `catalog/exp_split_final.csv` |  | `models/deploy_760_best.pt` |
| A1, A2, A3 | the recipe of the submitted model, seeds 1 to 3 | `catalog/exp_split_final.csv` | 1, 2, 3 | `models/deploy_760_seed{1,2,3}_best.pt` |
| B1 | trained without the years 2012 to 2014 at every training gauge | `catalog/exp_split_final.csv` | 1 | `models/deploy_760_without_2012_2014_seed1_best.pt` |
| C1 to C5 | 298 gauges drawn from 49 to 51 countries, a new draw for each run | `catalog/exp_split_rev1_c298strat_s{1,2,3,4,5}.csv` | 1 to 5 | `models/composition_298_49countries_draw{1,2,3,4,5}_seed{1,2,3,4,5}_best.pt` |
| C6 to C10 | the 298 gauges of the United States and Japan | `catalog/exp_split_c298usjp.csv` | 1 to 5 | `models/composition_298_usa_japan_seed{1,2,3,4,5}_best.pt` |
| D1 | trained without the precipitation input | `catalog/exp_split_final.csv` | 1 | `models/deploy_760_no_precipitation_seed1_best.pt` |
| M1 | seismic mask restricted to earthquakes with a recorded tsunami run-up near the gauge | `catalog/exp_split_final.csv` | 1 | `models/deploy_760_confirmed_seismic_mask_seed1_best.pt` |
| RN1 to RN3 | 298 gauges, none on a continental shelf wider than 100 km | `catalog/exp_split_rev1_r298narrow_s{1,2,3}.csv` | 1 to 3 | `models/shelf_298_narrow_only_draw{1,2,3}_seed{1,2,3}_best.pt` |
| RK1 to RK3 | the same number of gauges from each of the same countries, any shelf width | `catalog/exp_split_rev1_r298matched_s{1,2,3}.csv` | 1 to 3 | `models/shelf_298_matched_any_shelf_draw{1,2,3}_seed{1,2,3}_best.pt` |
| F1 to F3 | v1.2.0: the recipe of the submitted model with one gauge added to the training set, Imbituba (Brazil), whole record | `catalog/exp_split_final.csv` and `catalog/extra_train_imbituba.csv` | 1 to 3 | `models/deploy_760_plus_imbituba_seed{1,2,3}_best.pt` |
| G1 to G3 | v1.2.0: as F1 to F3, with the Imbituba record cut at the end of 2016 | `catalog/exp_split_final.csv` and `catalog/extra_train_imbituba_to2016.csv` | 1 to 3 | `models/deploy_760_plus_imbituba_to2016_seed{1,2,3}_best.pt` |

Draw k of a composition or shelf experiment was trained with seed k. The runs F and G belong to the case study on the Brazilian
coast: they were scored with `scripts/experiments/rev1/brazil_eval.py`, their results are in `outputs/rev1/brazil/`, and they
have no table `eval_full_lstmq_rev1_<code>_cont`.

Suffixes of the evaluation tables:

| Suffix | Evaluation |
|---|---|
| (none) | every continuous window of the test gauges |
| `_y1214` | only the windows issued in 2012 to 2014, with per-gauge constants computed outside those years |
| `_crossfit` | per-gauge constants (surge scale, mean and standard deviation of the forcing) computed from the other half of each record |
| `_crossfit_tides` | as `_crossfit`, with the two tidal attributes also fitted on the other half |
| `_cmask` | seismic mask at the test gauges restricted to earthquakes with a recorded run-up near the gauge |
| `_pre2017`, `_from2017` | windows issued before 2017, and from 2017 on |
| `_from2017_periodscalars` | windows from 2017 on, forcing standardized with the mean and standard deviation of that period |
| `_seacells` | forcing taken from the nearest ocean grid cell |
| `_precipoff_infer` | precipitation input set to its mean at the gauge, model unchanged |

The chains that trained and evaluated the runs are `scripts/experiments/rev1/run_must.sh` (A, B, C, D), `run_regime.sh` (RN, RK)
and `run_maskretrain.sh` (M1).
