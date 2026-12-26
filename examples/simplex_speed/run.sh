#!/bin/sh
# Runs the three benchmarks and writes results.csv next to this script.
# Python needs NumPy: PYTHON=/path/to/python sh run.sh
set -e
cd "$(dirname "$0")"

{
  echo "language,variant,n,microseconds"
  julia --startup-file=no simplex.jl
  "${PYTHON:-python3}" simplex.py
  Rscript simplex.R
} > results.csv

cat results.csv
