#!/bin/bash
# fetch.sh <jobs name> [states]: copies the traces and logs of a part from the two servers to runs/<jobs name>_qwen/<server>/ on the laptop.
# With "states": also the stored states (runs/<jobs name>_fieldcb_qwen/<server>/states) and the state logs.
cd "$(dirname "$0")/.."; J=$1          # SSHO (environment): more ssh options, for example -F <a config file> when a server must be reached by its address
for h in h100 a100; do
  mkdir -p runs/${J}_qwen/$h; rsync -a -e "ssh $SSHO -o ConnectTimeout=15" --include "traces_shard*.jsonl" --include "log_shard*.txt" --include "manifest_shard*.json" --exclude "*" ida-$h:TaskRSI/runs/${J}_qwen/ runs/${J}_qwen/$h/ < /dev/null
  if [ "$2" = "states" ]; then mkdir -p runs/${J}_fieldcb_qwen/$h; rsync -a -e "ssh $SSHO -o ConnectTimeout=15" --exclude "basis.npz" ida-$h:TaskRSI/runs/${J}_fieldcb_qwen/ runs/${J}_fieldcb_qwen/$h/ < /dev/null; fi
done; ls runs/${J}_qwen/*/traces_shard*.jsonl | wc -l
