#!/bin/bash
# run_extra.sh "<shards of 32>" <batch>: after this machine's own share is done (line "main run finished"), it runs more shards of the long responses (main_c).
# The split of main_c between the two machines, in shards of the same list of problems:
#   H100 machine: shards 0 .. 3 of 8, then 14, 30, 15, 31 of 32      (62.5% of the problems)
#   A100 machine: shards 4 .. 7 of 16, then 12, 28, 13, 29 of 32     (37.5%)
# Every problem is in exactly one of them (checked by check_complete.py).
cd $HOME/TaskRSI; until grep -q "main run finished" runs/driver.txt; do sleep 60; done
rm -f runs/override_main_c
SHARDS="$1" bash server/run_gen.sh main_c 0 32 8000 $2 3000; bash server/run_states.sh main_c x96
echo "$(date +%H:%M) $(hostname) main_c extra finished" >> runs/driver.txt
