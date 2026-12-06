#!/bin/zsh
# Training and evaluation chain of the seed, year-block, precipitation and composition runs. Training recipe of the full model.
#
#   S0       inference only: the archived 760-gauge checkpoint is evaluated again and must reproduce its September per-gauge
#            table (tolerance 0.02 cm). A failure stops the chain before any training.
#   A1-A3    final recipe, 760 gauges, seeds 1-3                         (run-to-run spread of every headline number)
#   B1       760 gauges, calendar years 2012-2014 withheld, seed 1       (evaluated only inside 2012-2014, paired with A1)
#   D1       760 gauges, precipitation channel zeroed, seed 1            (paired with A1)
#   C1-C5    five new country-stratified draws of 298 gauges, seeds 1-5  (draw and training seed share the number)
#   C6-C10   the 298 USA and Japan gauges, training seeds 1-5            (exhaustive set, so only the seed varies)
#
# Order: S0 | A1 B1 D1 A2 A3 | C1 C6 C2 C7 C3 C8 C4 C9 C5 C10.  PART=night1 stops after A3; PART=night2 runs only C.
# Start from the repository root:  nohup zsh scripts/experiments/rev1/run_must.sh > outputs/rev1/run_must.out 2>&1 &
# Stop after the current step:  touch outputs/rev1/STOP
source "${0:A:h}/chain_lib.sh"
PART=${PART:-all}
preflight
say "===== CHAIN START (PART=$PART) ====="
FIN=exp_split_final.csv
CK() { echo outputs/baseline_lstmq_rev1_$1_best.pt; }
halt() { say "===== CHAIN STOPPED: $* ====="; finish; exit 3; }

if [[ $PART != night2 ]]; then
  # --- environment check, inference only ---
  ev S0 $FIN lstmq_rev1_S0 models/deploy_760_best.pt --dump outputs/rev1/dump_S0.npz || halt "S0 evaluation did not finish"
  sm --repro lstmq_rev1_S0_cont lstmq_v2final_cont --tol 0.02 || halt "S0: the archived 760-gauge checkpoint no longer reproduces its September table"

  # --- A1: final recipe, seed 1 (also the paired control of B1 and D1) ---
  train A1 $FIN rev1_A1 --seed 1 && {
    ev A1 $FIN lstmq_rev1_A1 $(CK A1) --dump outputs/rev1/dump_A1.npz
    ev A1 $FIN lstmq_rev1_A1_y1214 $(CK A1) --years 2012 2014 --scalars outside --dump outputs/rev1/dump_A1_y1214.npz
  }
  # --- B1: years 2012-2014 withheld from training and validation ---
  train B1 $FIN rev1_B1 --seed 1 --exclude_years 2012 2014 && {
    ev B1 $FIN lstmq_rev1_B1_y1214 $(CK B1) --years 2012 2014 --scalars outside --dump outputs/rev1/dump_B1_y1214.npz
    ev B1 $FIN lstmq_rev1_B1 $(CK B1)
    say "B1 minus A1, windows inside 2012-2014 only:"; sm --pair lstmq_rev1_B1_y1214_cont lstmq_rev1_A1_y1214_cont
  }
  # --- D1: precipitation channel zeroed ---
  train D1 $FIN rev1_D1 --seed 1 --zero_precip && {
    ev D1 $FIN lstmq_rev1_D1 $(CK D1) --zero_precip --dump outputs/rev1/dump_D1.npz
    say "D1 (no precipitation) minus A1:"; sm --pair lstmq_rev1_D1_cont lstmq_rev1_A1_cont
  }
  # --- A2, A3: seeds 2 and 3 ---
  for s in 2 3; do
    train A$s $FIN rev1_A$s --seed $s && ev A$s $FIN lstmq_rev1_A$s $(CK A$s) --dump outputs/rev1/dump_A$s.npz
  done
  # --- inference only: the archived checkpoint inside 2012-2014, and with cross-fitted per-gauge scalars ---
  ev S0 $FIN lstmq_rev1_S0_y1214 models/deploy_760_best.pt --years 2012 2014 --scalars outside
  ev S0 $FIN lstmq_rev1_S0_crossfit models/deploy_760_best.pt --scalars crossfit && { say "full model, cross-fitted scalars minus full-record scalars:"; sm --pair lstmq_rev1_S0_crossfit_cont lstmq_rev1_S0_cont; }
  say "----- summary after the 760-gauge runs -----"; sm
fi

if [[ $PART != night1 ]]; then
  # --- C: composition at 298 gauges, five runs per arm, arms interleaved ---
  for s in 1 2 3 4 5; do
    train C$s exp_split_rev1_c298strat_s$s.csv rev1_C$s --seed $s && ev C$s exp_split_rev1_c298strat_s$s.csv lstmq_rev1_C$s $(CK C$s)
    u=$((s+5))
    train C$u exp_split_c298usjp.csv rev1_C$u --seed $s && ev C$u exp_split_c298usjp.csv lstmq_rev1_C$u $(CK C$u)
  done
  say "----- summary after the composition runs -----"; sm
fi

[[ -n $DRY ]] && exit 0
say "checking that no earlier checkpoint, table or split file changed:"
if shasum -a 256 -c outputs/rev1/inventory_before.sha256 2>/dev/null | grep -v ': OK$' | tee -a $LOG | grep -q .; then say "WARNING: files listed above differ from the inventory"; else say "all $(wc -l < outputs/rev1/inventory_before.sha256 | tr -d ' ') earlier files unchanged"; fi
say "===== CHAIN DONE (PART=$PART) ====="
finish
