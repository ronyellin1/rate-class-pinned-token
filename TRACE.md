# Trace: where each number of the paper comes from

Section, table and figure numbers are those of the version submitted to arXiv on 29 December 2026 (`paper/`). The appendix "The registered checks" of the paper lists every check, row by row, with its rule and its outcome; this file gives, for each passage and figure, the result file its numbers come from. All files are in `check/` unless a folder is given; `handoff/` holds the two runs made on the author's computer. Each script's header states what was predicted, and the pass condition, before its first run.

| Where in the text | Result file |
|---|---|
| §2: 24 axis states | `axis_rule_check.json` (A) |
| §2: Lemma 10 list, 12 cases; §3.4: slow pinned token, kicks under steps; §4.1: edges, f_3, capture; §4.2: tokens at pi/2; §7.1: 18 plateaus; §7.2: simplex k=3--8 | `round2_checks.json` |
| §3.1: 28-point grid | `check6_threshold_grid.json` |
| §3.2: labels at an angle to the directions of the value map | `round16_value_misaligned.json`, `round16b_value_fold.json`, `round17_value_general.json`, `round18_split.json` |
| §3.3: the threshold on the axis under the mask for m pinned tokens per label | `round26_mask_axis_general_m.json` |
| §3.3: three labels; §7.1: asymptotic form | `pack_reruns_18dec.json` |
| §3.3: three labels with m pinned tokens | `round22_three_labels_m.json` |
| §3.4: slow pinned token, four cases; §5.2: full Jacobian at nine angles; App. B: h, lambda' | `round5_checks.json` |
| §3.4: steps; the slow pinned token followed to the merge; §6.2: three more configurations | `round8_limits.json` |
| §4.1 slope; Table 1 | `ghost_scaling_check.json` |
| §4.2: two labels alone at 100 degrees; §5.2: the rise at 1 and 10 degrees | `round24_three_numbers.json` |
| §4.2: prefactor, counts, three labels in general position; §5.1: next order; §5.2: the 2/3 law; §6.1: kicks; §6.2: random starts | `round4_growth.json` |
| §4.2: tokens at 2pi/3 | `ghost_tokens_check.json` |
| §4.2: three labels, ten arrangements | `round19_three_general.json` |
| §5.1: C_c, deviations | `small_angle_law.json` |
| §5.2: unequal counts | `round6_unequal.json`, `round7_Cc_unequal.json` |
| §5.2: under the causal mask | `round20_mask_angle.json` |
| §6.1: kicks in d=8, 32, 64 | `round10_kicks_dimension.json` |
| §6.1: kicks with other counts (row 31 of the second table of checks of §6) | `round28_kicks_counts.json`; the finer run cited there, an exploration that is not a check of the paper: `round29_kicks_fine_exploration.json` |
| §6.2, Table 2: d=32, 64 | `round9_dimension.json`, `round9b_longer.json` |
| §6.2, Table 2 and §6.4: random starts under the mask | `round21_mask_basin.json` |
| §6.2: the clump and the two rates; §6.3: the first estimate and its two tests | `round11_basin_estimate.json` |
| §6.3: the second estimate and its four tests; the fitted power law, its corrected inputs and the simpler forms; §7.1: the 23 of 30 | `round12_race.json`, `round12b_powerlaw.json`, `round23_powerfit_correction.json` |
| §6.3 and Fig. 5a: error bars of the half-points | `round27_halfpoint_errors.json` |
| §6.4: three labels | `round13_three_labels.json`, `round13b_unsettled.json` |
| §6.4: third label, one factor | `round14_three_labels_factor_result.json` (the run of `handoff/three_labels_factor.py`) |
| §6.4: three labels from a set division | `round15_three_labels_division_result.json` (the run of `handoff/three_labels_division.py`) |
| §6.5, Fig. 6 | `staircase_pins_seeds.json` |
| §7.1: 120 random states | `check4_random_clusters.json` |
| §7.1: the 30 plateaus of paper 1, drift and eigenvalue readings | `check5_paper1_plateaus.json` |
| §7.2: the simplex rates against the multipliers of Gao, Yang and Chen | `round25_simplex_vs_repulsive_map.json` |
| §7.2 and App. A: symmetric value map | `axis_rule_check.json` (B) |
| App. A: orbit counts | `orbit_counts.json` |
| Fig. 1 | drawn from the formulas of §3 (`fig_claim.py`) |
| Fig. 2 | `fig_mask_value.json` (`fig_value.py`) |
| Fig. 3 | `fig_ghost.json`, `round4_growth.json` (`fig_ghost.py`) |
| Fig. 4 | `round4_growth.json`, `fig_mask_value.json` (`fig_all_angles.py`) |
| Fig. 5 | the half-points and counts of the rounds named above for §6.2 and §6.3, `round27_halfpoint_errors.json` (`fig_basin.py`) |
| Fig. 6 | `staircase_pins_seeds.json` (`fig_staircase.py`) |
