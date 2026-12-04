#!/usr/bin/env bash
# T16: incremental ragged-path changes, granite-278m, concurrency 64, 1000 prompts, two traffics.
# One server at a time. Usage: bash t16_sweep.sh [outdir]

source /etc/profile.d/ibm-aiu-setup.sh >/dev/null 2>&1
cd /home/senuser/spyre-inference
OUT=${1:-encoder-sweep-t16}
M=ibm-granite/granite-embedding-278m-multilingual
run() {  # name traffic(len ratio) mns env...
  local name=$1 len=$2 ratio=$3 mns=$4; shift 4
  local dir=$OUT/$name
  env "$@" timeout 3600 uv run --no-sync python scripts/encoder_model_sweep.py --models $M \
    --max-num-seqs $mns --max-concurrency 64 --num-prompts 1000 --input-len $len --range-ratio $ratio \
    --outdir $dir > $dir.log 2>&1
  local row stats
  row=$(grep -E '^\| `ibm' $dir/summary.md 2>/dev/null | sed -n 3p)
  stats=$(grep -o 'Encoder dispatch over.*' $dir/*.server.log 2>/dev/null | tail -1)
  echo "$name | $row | $stats"
}
for t in "A 512 0.5" "B 256 0.9"; do
  set -- $t; T=$1 L=$2 R=$3
  run $T-R0-rect-mns4        $L $R 4  X=0
  run $T-R1-ragged-mns4      $L $R 4  SPYRE_ENCODER_RAGGED=1
  run $T-R2-today-mns32      $L $R 32 X=0
  run $T-R3-pack-noadmit-mns32 $L $R 32 SPYRE_ENCODER_BINPACK=1 T16_NO_ADMIT=1
  run $T-R4-pack-mns32       $L $R 32 SPYRE_ENCODER_BINPACK=1
  run $T-R5-pack-mns64       $L $R 64 SPYRE_ENCODER_BINPACK=1
done
