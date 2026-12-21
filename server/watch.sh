#!/bin/bash
# watch.sh <text to wait for in runs/driver.txt of both servers>: returns when both servers have the line, or when a server reports a shard whose last try
# failed, or when a server wrote no new response and no new state file for 25 minutes. Prints the driver files.
PAT="$1"; last=""; still=0
count() { for h in ida-h100 ida-a100; do ssh -o ConnectTimeout=15 -o BatchMode=yes $h 'cat ~/TaskRSI/runs/main_*_qwen/traces_shard*.jsonl 2>/dev/null | wc -l; ls ~/TaskRSI/runs/main_*_field96_qwen/states 2>/dev/null | wc -l' < /dev/null 2>/dev/null | tr "\n" " "; done; }
while true; do
  ok=0; for h in ida-h100 ida-a100; do ssh -o ConnectTimeout=15 -o BatchMode=yes $h "grep -q \"$PAT\" ~/TaskRSI/runs/driver.txt" < /dev/null 2>/dev/null && ok=$((ok + 1)); done
  [ $ok -eq 2 ] && { echo "BOTH SERVERS: $PAT"; break; }
  bad=0; for h in ida-h100 ida-a100; do n=$(ssh -o ConnectTimeout=15 -o BatchMode=yes $h 'grep -c "shard [0-9]* exit [1-9]" ~/TaskRSI/runs/driver.txt' < /dev/null 2>/dev/null); [ "${n:-0}" -gt 0 ] && bad=1; done
  [ $bad -eq 1 ] && { echo "A SHARD ENDED WITH AN ERROR"; break; }
  now=$(count); if [ "$now" = "$last" ]; then still=$((still + 1)); else still=0; last="$now"; fi
  [ $still -ge 5 ] && { echo "NO PROGRESS FOR 25 MINUTES: $now"; break; }
  sleep 300
done
for h in ida-h100 ida-a100; do ssh -o ConnectTimeout=15 -o BatchMode=yes $h 'hostname; grep "main" ~/TaskRSI/runs/driver.txt | tail -14 | cut -c1-150' < /dev/null 2>/dev/null; done; echo "counts (responses, states per server): $(count)"
