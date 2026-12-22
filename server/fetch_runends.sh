#!/bin/bash
# fetch_runends.sh <jobs name>: makes the run ends of a part on both servers and copies them, with the traces and logs, to the laptop
# (runs/runends/<server>_<jobs name>.npz, runs/<jobs name>_qwen/<server>/).
cd "$(dirname "$0")/.."; J=$1          # SSHO (environment): more ssh options, for example -F <a config file> when a server must be reached by its address; mkdir -p runs/runends
for h in h100 a100; do
  ssh $SSHO -o ConnectTimeout=15 -o BatchMode=yes ida-$h "bash ~/TaskRSI/server/runends.sh $J" < /dev/null | tail -1
  rsync -a -e "ssh $SSHO -o ConnectTimeout=15" ida-$h:TaskRSI/runs/runends_$J.npz runs/runends/${h}_$J.npz < /dev/null
done; bash server/fetch.sh $J | tail -1; ls -la runs/runends | grep $J | cut -c25-100
