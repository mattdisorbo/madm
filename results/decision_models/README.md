# Decision-model (Jev) results

- `full_logged/`, `full_nohint_logged/`: **current.** Jev 1.13 (`typesafe/jev-1.13-20260917`), 4 datasets x 10 conditions x 250 cases. Signal run at no cost statement and R in {2, 4, 8, 10, 20, 50}; no-signal run at no cost statement. Each condition has a per-case CSV and a `_raw.jsonl.gz` with the exact state text, every request, and every full API response. LendingClub uses the normalized loader (2026-12-09).
- `full/`, `full_nohint/`: **superseded.** First run, without raw logs; its LendingClub prompts leaked the label through formatting, and `p_pred` holds Jev's `confidence` field rather than P(chosen label).
- `pilot_*`, `smoke_*`: pilot and smoke tests (20 cases per condition), old LendingClub format.
- `figures/`: from `scripts/jev_figs.py`, reading the current runs.
- Run logs: `logs/jev_*.log`.
