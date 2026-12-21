#!/bin/bash
# run_states.sh <jobs name> [own|x96]: layer states (layers 8, 16, 24) of the responses this machine generated for jobs/<jobs name>.jsonl, with the script of the
# earlier benchmarks, unchanged (pipeline/field_states_c.py, float32, --norm-cut 3 as for Qwen before).
#   default: step 2 in the CogEval coordinates and clusters of Qwen (pipeline/cogeval_basis_qwen.npz) -> runs/<jobs name>_fieldcb_qwen/states/<key>.npz
#   own:     step 1 only (mean and covariance of the states of this sample)                           -> runs/<jobs name>_field_qwen/acc_shard*.npz
#   x96:     step 2 in 96 coordinates: the 48 of CogEval, then 48 fitted on the pilot (pipeline/basis96_qwen.npz; same clusters) -> runs/<jobs name>_field96_qwen/states/<key>.npz
cd $HOME/TaskRSI; PY=$HOME/reasoning-env/bin/python; export HF_HUB_OFFLINE=1; J=$1; MODE=${2:-cb}
$PY server/make_states_jobs.py $J || exit 1
if [ "$MODE" = "own" ]; then OUT=runs/${J}_field_qwen; STEP=1; mkdir -p $OUT
elif [ "$MODE" = "x96" ]; then OUT=runs/${J}_field96_qwen; STEP=2; mkdir -p $OUT; cp pipeline/basis96_qwen.npz $OUT/basis.npz
else OUT=runs/${J}_fieldcb_qwen; STEP=2; mkdir -p $OUT; cp pipeline/cogeval_basis_qwen.npz $OUT/basis.npz; fi
for g in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$g $PY pipeline/field_states_c.py --model Qwen/Qwen3-4B --jobs jobs/states_$J.jsonl --out $OUT --dtype float32 --norm-cut 3 --step $STEP --shard $g --n-shards 4 < /dev/null > $OUT/log_step${STEP}_$g.txt 2>&1 & done; wait
echo "$(date +%H:%M) $(hostname) states $J $MODE finished: $(grep -l "^STEP $STEP DONE" $OUT/log_step${STEP}_*.txt | wc -l) of 4 shards done" >> runs/driver.txt
