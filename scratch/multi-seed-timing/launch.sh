#!/bin/zsh
# usage: launch.sh <label> <seed> [threads]
T=${0:a:h}; label=$1; seed=$2; th=$3
d=$T/runs/$label/seed$seed; mkdir -p $d/data
ln -sfn /Users/taylorschley/Projects/shadow-trader/data/bars $d/data/bars
cd $d && THREADS=$th /usr/bin/time -l uv run --project /Users/taylorschley/Projects/shadow-trader python $T/run_seed.py $seed > log.txt 2>&1
