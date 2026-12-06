#!/bin/zsh
# Shared functions for the training chains of the first revision. Source this file, do not run it.
#   train CODE SPLIT TAG [training switches]        -> outputs/baseline_lstmq_<TAG>_best.pt, outputs/train_lstmq_<TAG>.log
#   ev    CODE SPLIT EVALTAG CHECKPOINT [switches]  -> outputs/eval_full_<EVALTAG>_cont.{csv,log}   (canonical evaluation)
#   sm    [rev1_summary.py arguments]               -> gate, reproduction check, paired comparison, summary table
# A finished step is skipped when the chain is started again, so a stopped chain resumes where it left off.
# To stop cleanly after the step in progress:  touch outputs/rev1/STOP
# TRAIN_PY / EVAL_PY (optional): run a wrapper in place of the training or evaluation script (used for the
# catalogue-confirmed seismic mask; unset = the standard scripts).
cd "${SURGE_ROOT:-${0:A:h}/../../..}" || exit 1
mkdir -p outputs/rev1
LOG=${LOG:-outputs/rev1/chain.log}
FILT='cpu_info\|InitGoogleLogging\|OMP: Warning\|bottleneck\|from pandas.core'
LEADS="4 6 8 10 12 24 36 48"
PY=${PY:-python3}     # the interpreter the September runs used (numpy 1.26.4, pandas 2.2.0)

say() { echo "[$(date '+%F %T')] $*" | tee -a $LOG; }
stop_requested() { [[ -f outputs/rev1/STOP ]]; }

preflight() {
  if [[ -n $DRY ]]; then LOG=/dev/null; echo "DRY RUN: commands are printed, nothing is executed"; return 0; fi
  if [[ -f outputs/rev1/chain.pid ]] && kill -0 "$(cat outputs/rev1/chain.pid)" 2>/dev/null; then
    echo "another chain is running (pid $(cat outputs/rev1/chain.pid)); not starting a second one"; exit 2
  fi
  echo $$ > outputs/rev1/chain.pid
  rm -f outputs/rev1/STOP
  $PY -c "import torch, sys; sys.exit(0 if torch.backends.mps.is_available() else 1)" 2>/dev/null || {
    say "PREFLIGHT FAILED: the GPU backend (MPS) is not available to this process. Start the chain from a normal terminal."; rm -f outputs/rev1/chain.pid; exit 2; }
  if [[ ! -f outputs/rev1/inventory_before.sha256 ]]; then
    say "writing checksums of every existing checkpoint, evaluation table and split file (outputs/rev1/inventory_before.sha256)"
    { ls outputs/*.pt outputs/eval_full_*.csv outputs/train_*.log 2>/dev/null | grep -v rev1; ls catalog/exp_split_*.csv catalog/rev1_splits_manifest.csv; } | xargs shasum -a 256 > outputs/rev1/inventory_before.sha256
  fi
  say "preflight ok | $($PY -c 'import torch, numpy, pandas; print("torch", torch.__version__, "numpy", numpy.__version__, "pandas", pandas.__version__)' 2>/dev/null) | power: $(pmset -g batt | head -1 | sed 's/Now drawing from //')"
}

finish() { [[ -n $DRY ]] || rm -f outputs/rev1/chain.pid; }

train() {
  local code=$1 split=$2 tag=$3; shift 3
  local tlog=outputs/train_lstmq_${tag}.log
  if [[ -n $DRY ]]; then echo "DRY $code: python3 -u ${TRAIN_PY:-scripts/train.py} --split $split --tag _$tag --overwrite $*"; [[ -f catalog/$split ]] || echo "   MISSING SPLIT catalog/$split"; return 0; fi
  if [[ -f outputs/baseline_lstmq_${tag}_best.pt ]] && grep -q "BEST val RMSE@8h" $tlog 2>/dev/null; then say "$code train: finished earlier, skipped"; return 0; fi
  if stop_requested; then say "$code train: STOP file present, not started"; return 9; fi
  say "$code train START | split $split | tag _$tag | $* | script ${TRAIN_PY:-scripts/train.py}"
  $PY -u ${TRAIN_PY:-scripts/train.py} --split $split --tag _$tag --overwrite "$@" 2>&1 | grep -v "$FILT" \
    | grep --line-buffered -E "^device|CONFIRMED-MASK|rev1 switches|^train windows|val stations|^year block|^validation fold|^budget|^ep [0-9]+/|BEST val|Traceback|Error|skipped|refusing" | tee -a $LOG
  if grep -q "BEST val RMSE@8h" $tlog 2>/dev/null; then say "$code train END"; return 0; fi
  say "$code train FAILED (see $tlog)"; return 1
}

ev() {
  local code=$1 split=$2 etag=$3 ck=$4; shift 4
  if [[ -n $DRY ]]; then echo "DRY $code: python3 -u ${EVAL_PY:-scripts/eval_full.py} --model lstmq --ckpt $ck --residual --device mps --continuous_only --split $split --tag $etag --leads ${=LEADS} $*"; [[ -f catalog/$split ]] || echo "   MISSING SPLIT catalog/$split"; return 0; fi
  if [[ -f outputs/eval_full_${etag}_cont.csv ]] && grep -q "^done" outputs/eval_full_${etag}_cont.log 2>/dev/null; then say "$code eval $etag: finished earlier, skipped"; return 0; fi
  if stop_requested; then say "$code eval $etag: STOP file present, not started"; return 9; fi
  [[ -f $ck ]] || { say "$code eval $etag: checkpoint $ck is missing"; return 1; }
  say "$code eval START $etag | $* | script ${EVAL_PY:-scripts/eval_full.py}"
  $PY -u ${EVAL_PY:-scripts/eval_full.py} --model lstmq --ckpt $ck --residual --device mps --continuous_only --split $split --tag $etag --leads ${=LEADS} "$@" 2>&1 | grep -v "$FILT" \
    | grep -E "^device|\[R\]|\[W\]|^  L=8 |^  L=24 |^  pooled|EVENT-LEVEL|^wrote|Traceback|Error" | tee -a $LOG
  if grep -q "^done" outputs/eval_full_${etag}_cont.log 2>/dev/null; then say "$code eval END $etag"; return 0; fi
  say "$code eval FAILED $etag"; return 1
}

sm() {
  if [[ -n $DRY ]]; then echo "DRY: python3 scripts/experiments/rev1/rev1_summary.py $*"; return 0; fi
  $PY scripts/experiments/rev1/rev1_summary.py "$@" 2>&1 | grep -v "$FILT" | tee -a $LOG
  return ${pipestatus[1]}
}
