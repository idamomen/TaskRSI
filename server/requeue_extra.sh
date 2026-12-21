#!/bin/bash
# requeue_extra.sh "<shards of 32>" <batch>: replaces a waiting extra script by run_extra.sh with these shards
cd $HOME/TaskRSI; pkill -f run_extra_h100.sh; pkill -f "server/run_extra.sh"; sleep 1
nohup bash server/run_extra.sh "$1" $2 > runs/extra_nohup.txt 2>&1 < /dev/null &
sleep 1; pgrep -af "run_extra" | grep -v pgrep | grep -v requeue | cut -c1-90
