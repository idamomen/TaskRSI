#!/bin/bash
# runends.sh <jobs name>: the run ends of this machine's responses to jobs/<jobs name>.jsonl, with the script of the earlier benchmarks (layer 16, runs of the
# 8 CogEval metaclusters of Qwen; all 96 stored coordinates) -> runs/runends_<jobs name>.npz
cd $HOME/TaskRSI; $HOME/reasoning-env/bin/python pipeline/runends_extract.py runs/${1}_field96_qwen pipeline/maps/algotrace_map_qwen.npz runs/runends_$1.npz
