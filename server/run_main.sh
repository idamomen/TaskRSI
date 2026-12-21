#!/bin/bash
# run_main.sh <first shard> <batch a> <batch b> <batch c>: the main run on the 4 GPUs of this machine (shards <first shard> .. +3 of 8). For each of the three
# files of problems (short, middle, long responses): generation, then the states of every response in 96 coordinates (the 48 of CogEval, then 48 fitted on the
# pilot). The token limit is 8,000 new tokens, as in the pilot. A shard that runs out of memory is run again with half the batch (run_gen.sh).
cd $HOME/TaskRSI; S0=$1
bash server/run_gen.sh main_a $S0 8 8000 $2 1500; bash server/run_states.sh main_a x96
bash server/run_gen.sh main_b $S0 8 8000 $3 2500; bash server/run_states.sh main_b x96
bash server/run_gen.sh main_c $S0 8 8000 $4 3000; bash server/run_states.sh main_c x96
echo "$(date +%H:%M) $(hostname) main run finished" >> runs/driver.txt
