# Rate, class, and a pinned token

Code and data for the paper

**"Rate, class, and a pinned token: an exact stability threshold in the attention flow"**
R. Yellin Bergovoy, Y. David, D. Gower — Core AI Research, KMS Lighthouse.

It is the second paper of a series. The first is "Rate, class, and the missing conserved quantity in language models: contraction, metastability and a measured memory horizon", arXiv:2612.07486, with its code at https://github.com/ronyellin1/rate-vs-class.

## What is here

| Folder or file | Contents |
|---|---|
| `check/` | Every script of the paper and the result file each one wrote (JSON). The header of each script states what was predicted, and the pass condition, before its first run. |
| `handoff/` | The two runs that were made on the corresponding author's computer: the scripts, the task notes and the results. |
| `paper/` | The submitted version: `rate-class-pinned-token.tex`, the figures `fig-*.png`, and `rate-class-pinned-token.pdf`. |
| `TRACE.md` | For each passage, table and figure of the paper, the result file its numbers come from. |
| `LICENSE` | MIT, for the code. |
| `LICENSE-CC-BY-4.0.md` | CC BY 4.0, for the text and figures. |

The paper as submitted to arXiv on 29 December 2026 (submission 8603757; the arXiv number is added here when the paper is announced) is in `paper/`: the LaTeX source, the six figures and the PDF.

## Predictions before runs

Each prediction and pass condition was committed before the run it refers to. The commit history of this repository keeps that order: a commit that registers a check comes before the commit that adds its result. A check that was not met is reported as not met in the paper.

## Running the checks

Python 3 with `numpy`, `scipy` and `matplotlib`. Each script runs from inside `check/`, for example

    cd check
    python3 round22_three_labels_m.py

and writes its result file next to itself. Most scripts finish in seconds to a few minutes on two cores. The long simulation rounds (8, 9, 9b, 10, 11, 12, 13) take from several minutes to a few hours. One script, `check5_paper1_plateaus.py`, and one part of `round23_powerfit_correction.py` need the code of the first paper; they take its folder as their argument.

## Contact

Corresponding author: R. Yellin Bergovoy, rony@kmslh.com.
