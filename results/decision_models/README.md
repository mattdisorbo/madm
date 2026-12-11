# Decision-model (Jev) results

- `full_logged/`, `full_nohint_logged/`: **current.** Jev 1.13 (`typesafe/jev-1.13-20260917`), 4 datasets x 10 conditions x 250 cases. Signal run at no cost statement and R in {2, 4, 8, 10, 20, 50}; no-signal run at no cost statement. Each condition has a per-case CSV and a `_raw.jsonl.gz` with the exact state text, every request, and every full API response. LendingClub uses the normalized loader (2026-12-09).
- `jev-1.14/full_logged/`, `jev-1.14/full_nohint_logged/`: **current.** Jev 1.14 (`typesafe/jev-1.14-20261014`), run 2026-12-10 with `scripts/run_jev114.sh`: same protocol, cases, cost settings and fixed LendingClub loader as the 1.13 runs above. 20,000 cases, no failures, every call in the `_raw.jsonl.gz` files; $2.76. Logs: `logs/jev114_*.log`.
- `full/`, `full_nohint/`: **superseded.** First run, without raw logs; its LendingClub prompts leaked the label through formatting, and `p_pred` holds Jev's `confidence` field rather than P(chosen label).
- `pilot_*`, `smoke_*`: pilot and smoke tests (20 cases per condition), old LendingClub format.
- `figures/`: from `scripts/jev_figs.py` (Jev 1.13); `figures/jev-1.14/` from `JEV_VERSION=1.14 scripts/jev_figs.py`. The paper's version comparison (`paper/ds/figures/jev_pstar_vs_R_versions.png`) comes from `scripts/fig_jev_versions.py`. Note: the LLM bars in `jev_pstar_bars.png` use GPT-5-mini's medium-reasoning files, not the paper's minimal-reasoning baseline.
- Run logs: `logs/jev_*.log`.
