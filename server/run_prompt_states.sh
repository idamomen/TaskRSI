#!/bin/bash
# run_prompt_states.sh: the states during prompt reading. The model reads the prompt of every problem this machine answered (no generation), and the state at
# every prompt token is stored at layers 8, 16 and 24 in the same 96 coordinates as the responses (pipeline/field_states_c.py, unchanged, float32).
# -> runs/prompt_field96_qwen/states/<key>.npz
cd $HOME/TaskRSI; PY=$HOME/reasoning-env/bin/python; export HF_HUB_OFFLINE=1
$PY server/make_prompt_jobs.py || exit 1
OUT=runs/prompt_field96_qwen; mkdir -p $OUT; cp pipeline/basis96_qwen.npz $OUT/basis.npz
for g in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$g $PY pipeline/field_states_c.py --model Qwen/Qwen3-4B --jobs jobs/states_prompt.jsonl --out $OUT --dtype float32 --step 2 --shard $g --n-shards 4 < /dev/null > $OUT/log_step2_$g.txt 2>&1 & done; wait
echo "$(date +%H:%M) $(hostname) prompt states finished: $(grep -l "^STEP 2 DONE" $OUT/log_step2_*.txt | wc -l) of 4 shards done, $(ls $OUT/states | wc -l) prompts" >> runs/driver.txt
