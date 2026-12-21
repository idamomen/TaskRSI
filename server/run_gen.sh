#!/bin/bash
# run_gen.sh <jobs name> <first shard> <shards in all> <cap> <batch> <chunk> [GPUs]: Qwen3-4B answers the problems of jobs/<jobs name>.jsonl on the GPUs of this
# machine (GPU g runs shard <first shard> + g of <shards in all>; default GPUs "0 1 2 3"). The generation script is the one of the earlier benchmarks, unchanged
# (pipeline/cogeval_generate_b.py: temperature .8, top-k 50, top-p .95). A shard takes every <shards in all>-th problem, so every task has responses from every
# GPU and both machines. The script skips the problems already in the traces, so a shard that failed (out of memory) is run again with half the batch.
cd $HOME/TaskRSI; PY=$HOME/reasoning-env/bin/python; export HF_HUB_OFFLINE=1; J=$1; S0=$2; NS=$3; CAP=$4; BATCH=$5; CHUNK=$6; GPUS=${7:-"0 1 2 3"}; OUT=runs/${J}_qwen; mkdir -p $OUT
# runs/override_<jobs name>, if present, is read here and can set NS, S0 or BATCH for this machine. It is used to hand part of one machine's share to the other:
# with NS=16 this machine runs shards S0 .. S0+3 of 16, half of what shards S0 .. S0+3 of 8 hold, and the other machine runs shards S0+8 .. S0+11 of 16.
[ -f runs/override_$J ] && { source runs/override_$J; echo "$(date +%H:%M) $(hostname) gen $J: override read, shards $S0 .. $((S0 + 3)) of $NS, batch $BATCH" >> runs/driver.txt; }
read -a SH <<< "$SHARDS"; i=0       # SHARDS (environment), if set: the shards to run, one per GPU in order, in place of <first shard> + GPU
for g in $GPUS; do
  S=${SH[$i]:-$((S0 + g))}; i=$((i + 1))
  ( B=$BATCH; rc=1
    for try in 1 2 3; do
      CUDA_VISIBLE_DEVICES=$g $PY pipeline/cogeval_generate_b.py --model Qwen/Qwen3-4B --all-new --jobs jobs/$J.jsonl --out $OUT --cap $CAP --batch $B --chunk $CHUNK --shard $S --n-shards $NS < /dev/null >> $OUT/log_shard$S.txt 2>&1; rc=$?
      [ $rc -eq 0 ] && break
      echo "$(date +%H:%M) $(hostname) gen $J shard $S failed with batch $B (exit $rc), next try with half the batch" >> runs/driver.txt; B=$((B / 2))
    done
    n=$(cat $OUT/traces_shard$S.jsonl 2>/dev/null | wc -l); echo "$(date +%H:%M) $(hostname) gen $J shard $S exit $rc batch $B rows $n" >> runs/driver.txt ) &
done; wait; echo "$(date +%H:%M) $(hostname) gen $J finished" >> runs/driver.txt
