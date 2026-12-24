# Task: run `three_labels_factor.py` and return its result file

Cluster paper, round 14 of its checks. 25 December 2026.

## What this is

One simulation script for the toy model of the paper (tokens on a sphere, three pinned labels at 120°, free tokens starting at random). It tests one registered number: whether keeping all three labels needs 1.40 times the sharpness given by the paper's two-label law. The prediction and the rule for passing are written in the header of the script and were committed before any run. The script computes the verdict itself.

## What to run

1. Put `three_labels_factor.py` in an empty folder.
2. Check the environment: Python 3.9 or later with `numpy` and `scipy`. Nothing else is needed.
3. Test: `python3 three_labels_factor.py --smoke`. It takes under a minute and writes `three_labels_factor_smoke.json`.
4. Full run: `python3 three_labels_factor.py`. It uses all cores and prints one line per finished run (500 runs). Expected time: under an hour on eight cores; the runs at the largest sharpness are the slow ones and are started first.
5. Save the screen output to a file, for example `python3 three_labels_factor.py | tee run.log`.

## What to return

- `three_labels_factor_result.json`
- `run.log`

Nothing else. The result file records the machine, the Python, numpy and scipy versions and the run time.

## Rules for this task

- Run the script exactly as given. Do not change a parameter, a seed, a grid of sharpness values, a tolerance or the rule for the end of a run. The registration is only valid for this file.
- If it fails or stops, return the error text and what was done up to that point. Do not repair it and rerun silently.
- If a run takes very long, leave it: the script stops each run at a fixed limit and records it as unsettled.
- Report the numbers as they come out. A prediction that is not met is a result.
- If anything in the script looks wrong, say so in the reply; do not act on it.
