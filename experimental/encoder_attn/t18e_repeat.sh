#!/usr/bin/env bash
# T18e: rect R0 vs packed R4, alternated, 3 rounds per traffic, pinned (non-profiler) torch-spyre.
source /etc/profile.d/ibm-aiu-setup.sh >/dev/null 2>&1
cd /home/senuser/spyre-inference
OUT=${1:-encoder-sweep-t18e}; mkdir -p $OUT
M=ibm-granite/granite-embedding-278m-multilingual
run() {
  local name=$1 len=$2 ratio=$3 mns=$4; shift 4
  local dir=$OUT/$name
  env "$@" timeout 3600 uv run --no-sync python scripts/encoder_model_sweep.py --models $M \
    --max-num-seqs $mns --max-concurrency 64 --num-prompts 1000 --input-len $len --range-ratio $ratio \
    --outdir $dir > $dir.log 2>&1
  echo "$name | $(grep -E '^\| `ibm' $dir/summary.md 2>/dev/null | sed -n 3p) | $(grep -o 'Failed requests: *[0-9]*' $dir.log)"
}
for i in 1 2 3; do
  for t in "A 512 0.5" "B 256 0.9"; do
    set -- $t
    if [ $((i % 2)) = 1 ]; then
      run $1-R0-$i $2 $3 4 X=0; run $1-R4-$i $2 $3 32 SPYRE_ENCODER_BINPACK=1
    else
      run $1-R4-$i $2 $3 32 SPYRE_ENCODER_BINPACK=1; run $1-R0-$i $2 $3 4 X=0
    fi
  done
done
