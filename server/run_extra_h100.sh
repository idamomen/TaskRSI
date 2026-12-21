#!/bin/bash
# run_extra_h100.sh: the H100 machine is faster than the A100 machine. When it has finished its own share, it takes over half of the A100 machine's share of the
# long responses (main_c): the A100 machine runs shards 4 .. 7 of 16 (runs/override_main_c there sets NS=16), this machine runs shards 12 .. 15 of 16.
cd $HOME/TaskRSI; until grep -q "main run finished" runs/driver.txt; do sleep 60; done
bash server/run_gen.sh main_c 12 16 8000 32 3000; bash server/run_states.sh main_c x96
echo "$(date +%H:%M) $(hostname) main_c extra finished" >> runs/driver.txt
