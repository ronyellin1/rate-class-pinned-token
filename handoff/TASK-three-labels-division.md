# Task: run `three_labels_division.py` and return its result file

Cluster paper, round 15 of its checks. 25 December 2026. Same kind of task as round 14.

## What this is

One simulation script for the toy model of the paper (tokens on a sphere, three pinned labels at 120°, 24 free tokens). In round 14 the free tokens started at random. Here they start at random with a set division among the three labels: 8-8-8, 4-10-10 and 2-11-11, in dimensions 8 and 16. The script tests three registered predictions, written in its header and committed before any run. It computes the verdicts itself.

## What to run

1. Put `three_labels_division.py` in an empty folder.
2. Environment: Python 3.9 or later with `numpy` and `scipy`, as in round 14.
3. Test: `python3 three_labels_division.py --smoke`. It takes seconds and writes `three_labels_division_smoke.json`.
4. Full run, with the screen output saved: `python3 three_labels_division.py | tee run.log`. It uses all cores and prints one line per finished run (960 runs). Expected time on the round-14 machine: a few minutes.

## What to return

- `three_labels_division_result.json`
- `run.log`

Nothing else.

## Rules for this task

- Run the script exactly as given. Do not change a parameter, a seed, a division, the grid of sharpness values, a tolerance or the rule for the end of a run. The registration is only valid for this file.
- If it fails or stops, return the error text and what was done up to that point. Do not repair it and rerun silently.
- If a run takes very long, leave it: the script stops each run at a fixed limit and records it as unsettled.
- Report the numbers as they come out. A prediction that is not met is a result.
- If anything in the script looks wrong, say so in the reply; do not act on it.
- In the reply, state the machine, the run time, whether the script was run unchanged, and anything that was stopped or rerun.
