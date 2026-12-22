#!/bin/zsh
# Time-separated version of the added-gauge experiment: the recipe of the full model (760 gauges) plus
# Imbituba in training with its record cut at the end of 2016 (last training hour 2016-11-29 22:00 UTC), seeds 1-3 (G1-G3).
# Evaluation windows at Arraial do Cabo (2017-2025) and Tramandai (2025-2026) then share no period with the Imbituba training
# data; Macae (2001-2015) and Ubatuba (2013-2016) stay concurrent and serve as the contrast.
# The window classes were fixed before any result. Touches no file of scripts/experiments/rev1/run_must.sh. Resumable.
# Stop before the next run with: touch outputs/rev1/STOP_BRAZIL
cd "${SURGE_ROOT:-${0:A:h}/../../..}" || exit 1
PY=${PY:-python3}; LOG=${LOG:-outputs/rev1/brazil_to2016.log}; EX=catalog/extra_train_imbituba_to2016.csv
export OMP_NUM_THREADS=6
say() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a $LOG; }
say "===== BRAZIL TIME-SEPARATED REPLICATES START (Imbituba up to 2016 only; seeds ${SEEDS:-1 2 3}) ====="
for s in ${=SEEDS:-1 2 3}; do
  if [ -f outputs/rev1/STOP_BRAZIL ]; then say "STOP file found, stopping before G$s"; exit 0; fi
  tag=_rev1_G$s
  if grep -q "BEST val RMSE@8h" outputs/train_lstmq${tag}.log 2>/dev/null; then say "G$s already trained, skipping"
  else
    say "G$s train START | seed $s | extra $EX"
    if [ -n "$DRY" ]; then say "DRY: $PY -u scripts/experiments/rev1/train_extra_gauge.py --split exp_split_final.csv --tag $tag --seed $s --extra_csv $EX --overwrite"
    else $PY -u scripts/experiments/rev1/train_extra_gauge.py --split exp_split_final.csv --tag $tag --seed $s --extra_csv $EX --overwrite >> outputs/rev1/brazil_to2016.train.out 2>&1 || { say "G$s train FAILED"; exit 2; }; fi
    say "G$s train END"
  fi
  if [ -f outputs/rev1/brazil/eval84_rev1_G$s.csv ]; then say "G$s already evaluated, skipping"
  else
    say "G$s eval START"
    if [ -n "$DRY" ]; then say "DRY: $PY -W ignore scripts/experiments/rev1/brazil_eval.py --ckpt outputs/baseline_lstmq${tag}_best.pt --tag rev1_G$s --extra_csv $EX --fold test"
    else $PY -W ignore scripts/experiments/rev1/brazil_eval.py --ckpt outputs/baseline_lstmq${tag}_best.pt --tag rev1_G$s --extra_csv $EX --fold test 2>&1 | grep -E "catalogue fold|Traceback|Error|wrote" | tee -a $LOG; fi
    say "G$s eval END"
  fi
done
say "===== BRAZIL TIME-SEPARATED REPLICATES DONE ====="
