#!/bin/zsh
# Coast-type intervention: six trainings of the 298-gauge
# recipe, identical to C1-C10 except for the training set.
#   RN1-RN3  298 gauges with a shelf narrower than 100 km, country-stratified (no wide-shelf gauge), seeds 1-3
#   RK1-RK3  the same countries and the same number of gauges per country, drawn from all gauges of each country, seeds 1-3
# Training sets: scripts/experiments/rev1/make_regime_splits.py -> catalog/exp_split_rev1_r298{narrow,matched}_s{1,2,3}.csv.
# Order RN1 RK1 RN2 RK2 RN3 RK3, so a stopped chain leaves complete pairs. Resumable: finished steps are skipped.
# Start from the repository root:  nohup zsh scripts/experiments/rev1/run_regime.sh > outputs/rev1/run_regime.out 2>&1 &
# Stop after the step in progress:  touch outputs/rev1/STOP
LOG=outputs/rev1/regime.log
source "${0:A:h}/chain_lib.sh"
preflight
say "===== COAST-TYPE INTERVENTION START (RN = narrow shelves only, RK = same countries and counts, any shelf) ====="
CK() { echo outputs/baseline_lstmq_rev1_$1_best.pt; }
halt() { say "===== CHAIN STOPPED: $* ====="; finish; exit 3; }
for s in 1 2 3; do
  train RN$s exp_split_rev1_r298narrow_s$s.csv rev1_RN$s --seed $s || halt "RN$s training did not finish"
  ev RN$s exp_split_rev1_r298narrow_s$s.csv lstmq_rev1_RN$s $(CK RN$s) || halt "RN$s evaluation did not finish"
  train RK$s exp_split_rev1_r298matched_s$s.csv rev1_RK$s --seed $s || halt "RK$s training did not finish"
  ev RK$s exp_split_rev1_r298matched_s$s.csv lstmq_rev1_RK$s $(CK RK$s) || halt "RK$s evaluation did not finish"
done
[[ -n $DRY ]] && exit 0
say "checking that no earlier checkpoint, table or split file changed:"
if shasum -a 256 -c outputs/rev1/inventory_before.sha256 2>/dev/null | grep -v ': OK$' | tee -a $LOG | grep -q .; then say "WARNING: files listed above differ from the inventory"; else say "all $(wc -l < outputs/rev1/inventory_before.sha256 | tr -d ' ') earlier files unchanged"; fi
say "===== COAST-TYPE INTERVENTION DONE ====="
finish
