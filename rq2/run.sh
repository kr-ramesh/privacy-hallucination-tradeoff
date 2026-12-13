#!/bin/bash
# Run the experiment; outputs go to results/<timestamp>/.
# ./run.sh            count every hallucinated generation (what is reported in the paper i.e.)
# ./run.sh --unique   count each distinct hallucinated string once
OUT=results/$(date +%Y%m%d_%H%M%S)
mkdir -p "$OUT"
cd "$OUT"
python3 -u ../../dp_vs_upweight.py "$@" | tee run.log
