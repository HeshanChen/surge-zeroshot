#!/bin/zsh
# Added-gauge experiment of the case study on the Brazilian coast: the recipe of the full model (760 gauges) plus Imbituba
# in training, seeds 1-3 (F1-F3). Touches no file of scripts/experiments/rev1/run_must.sh. Resumable.
# Stop before the next run with: touch outputs/rev1/STOP_BRAZIL
cd "${SURGE_ROOT:-${0:A:h}/../../..}" || exit 1
PY=${PY:-python3}; LOG=outputs/rev1/brazil_added.log; EX=catalog/extra_train_imbituba.csv
export OMP_NUM_THREADS=6
say() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a $LOG; }
say "===== BRAZIL ADDED-GAUGE REPLICATES START (Imbituba only; seeds ${SEEDS:-1 2 3}) ====="
for s in ${=SEEDS:-1 2 3}; do
  if [ -f outputs/rev1/STOP_BRAZIL ]; then say "STOP file found, stopping before F$s"; exit 0; fi
  tag=_rev1_F$s
  if grep -q "BEST val RMSE@8h" outputs/train_lstmq${tag}.log 2>/dev/null; then say "F$s already trained, skipping"
  else
    say "F$s train START | seed $s | extra $EX"
    if [ -n "$DRY" ]; then say "DRY: $PY -u scripts/experiments/rev1/train_extra_gauge.py --split exp_split_final.csv --tag $tag --seed $s --extra_csv $EX --overwrite"
    else $PY -u scripts/experiments/rev1/train_extra_gauge.py --split exp_split_final.csv --tag $tag --seed $s --extra_csv $EX --overwrite >> outputs/rev1/brazil_added.train.out 2>&1 || { say "F$s train FAILED"; exit 2; }; fi
    say "F$s train END"
  fi
  if [ -f outputs/rev1/brazil/eval84_rev1_F$s.csv ]; then say "F$s already evaluated, skipping"
  else
    say "F$s eval START"
    if [ -n "$DRY" ]; then say "DRY: $PY -W ignore scripts/experiments/rev1/brazil_eval.py --ckpt outputs/baseline_lstmq${tag}_best.pt --tag rev1_F$s --extra_csv $EX --fold test"
    else $PY -W ignore scripts/experiments/rev1/brazil_eval.py --ckpt outputs/baseline_lstmq${tag}_best.pt --tag rev1_F$s --extra_csv $EX --fold test 2>&1 | grep -E "catalogue fold|Traceback|Error|wrote" | tee -a $LOG; fi
    say "F$s eval END"
  fi
done
say "===== BRAZIL ADDED-GAUGE REPLICATES DONE ====="
