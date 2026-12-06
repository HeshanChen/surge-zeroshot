#!/bin/zsh
# Catalogue-confirmed seismic mask: one retraining.
#   M1  760 gauges (exp_split_final.csv), seed 1, recipe unchanged. The seismic mask of every gauge the trainer loads keeps only
#       the (gauge, earthquake) pairs confirmed by the NOAA NCEI catalogue. Pairs with A1 (same split and seed, manuscript mask).
# Evaluations: canonical (manuscript mask at the test gauges), and with the confirmed mask at the test gauges (M1, A1, S0).
# Resumable: finished steps are skipped.
# Start from the repository root:  nohup zsh scripts/experiments/rev1/run_maskretrain.sh > outputs/rev1/run_maskretrain.out 2>&1 &
# Stop after the step in progress:  touch outputs/rev1/STOP
LOG=outputs/rev1/maskretrain.log
source "${0:A:h}/chain_lib.sh"
preflight
say "===== CONFIRMED-MASK RETRAIN START (M1 = 760 gauges, seed 1, seismic mask limited to catalogue-confirmed pairs) ====="
FIN=exp_split_final.csv
CM=scripts/experiments/rev1/eval_full_confirmedmask.py
CK() { echo outputs/baseline_lstmq_rev1_$1_best.pt; }
halt() { say "===== CHAIN STOPPED: $* ====="; finish; exit 3; }
# existing checkpoints under the corrected confirmed mask first (about 40 s each)
EVAL_PY=$CM
ev S0c $FIN lstmq_rev1_S0_cmask models/deploy_760_best.pt --dump outputs/rev1/dump_S0_cmask.npz || halt "S0 evaluation under the confirmed mask did not finish"
ev A1c $FIN lstmq_rev1_A1_cmask $(CK A1) --dump outputs/rev1/dump_A1_cmask.npz || halt "A1 evaluation under the confirmed mask did not finish"
unset EVAL_PY
TRAIN_PY=scripts/experiments/rev1/train_confirmedmask.py
train M1 $FIN rev1_M1 --seed 1 || halt "M1 training did not finish"
unset TRAIN_PY
ev M1 $FIN lstmq_rev1_M1 $(CK M1) --dump outputs/rev1/dump_M1.npz || halt "M1 canonical evaluation did not finish"
EVAL_PY=$CM
ev M1c $FIN lstmq_rev1_M1_cmask $(CK M1) --dump outputs/rev1/dump_M1_cmask.npz || halt "M1 evaluation under the confirmed mask did not finish"
unset EVAL_PY
[[ -n $DRY ]] && exit 0
say "M1 minus A1, canonical evaluation (manuscript mask at the test gauges):"; sm --pair lstmq_rev1_M1_cont lstmq_rev1_A1_cont
say "M1 minus A1, confirmed mask at the test gauges:"; sm --pair lstmq_rev1_M1_cmask_cont lstmq_rev1_A1_cmask_cont
say "checking that no earlier checkpoint, table or split file changed:"
if shasum -a 256 -c outputs/rev1/inventory_before.sha256 2>/dev/null | grep -v ': OK$' | tee -a $LOG | grep -q .; then say "WARNING: files listed above differ from the inventory"; else say "all $(wc -l < outputs/rev1/inventory_before.sha256 | tr -d ' ') earlier files unchanged"; fi
say "===== CONFIRMED-MASK RETRAIN DONE ====="
finish
