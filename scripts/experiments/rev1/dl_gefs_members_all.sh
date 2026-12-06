#!/bin/zsh
# GEFSv12 reforecast, perturbed members p01-p04 for 2017, at the test gauges.
# GRIB decoding keeps about 2.5 cores busy for hours. Start from the repository root:  nohup zsh scripts/experiments/rev1/dl_gefs_members_all.sh > /dev/null 2>&1 &
cd "${SURGE_ROOT:-${0:A:h}/../../..}" || exit 1; L=data/raw/rev1/logs
for m in p01 p02 p03 p04; do python3 -W ignore scripts/experiments/rev1/dl_gefs_members.py 2017 $m --workers 16 > $L/gefs_members_$m.log 2>&1; done
echo GEFS_MEMBERS_DONE > $L/gefs_members_done.flag
