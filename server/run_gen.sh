#!/bin/bash
# run_gen.sh <jobs name> <first shard> <shards in all> <cap> <batch> <chunk>: Qwen3-4B answers the problems of jobs/<jobs name>.jsonl on the 4 GPUs of this
# machine (shards <first shard> .. +3 of <shards in all>). The generation script is the one of the earlier benchmarks, unchanged (pipeline/cogeval_generate_b.py:
# temperature .8, top-k 50, top-p .95). A shard takes every <shards in all>-th problem, so every task has responses from every GPU and both machines.
cd $HOME/TaskRSI; PY=$HOME/reasoning-env/bin/python; export HF_HUB_OFFLINE=1; J=$1; S0=$2; NS=$3; CAP=$4; BATCH=$5; CHUNK=$6; OUT=runs/${J}_qwen; mkdir -p $OUT
for g in 0 1 2 3; do
  ( CUDA_VISIBLE_DEVICES=$g $PY pipeline/cogeval_generate_b.py --model Qwen/Qwen3-4B --all-new --jobs jobs/$J.jsonl --out $OUT --cap $CAP --batch $BATCH --chunk $CHUNK --shard $((S0 + g)) --n-shards $NS < /dev/null >> $OUT/log_shard$((S0 + g)).txt 2>&1
    echo "$(date +%H:%M) $(hostname) gen $J shard $((S0 + g)) exit $? rows $(cat $OUT/traces_shard$((S0 + g)).jsonl 2>/dev/null | wc -l)" >> runs/driver.txt ) &
done; wait; echo "$(date +%H:%M) $(hostname) gen $J finished" >> runs/driver.txt
