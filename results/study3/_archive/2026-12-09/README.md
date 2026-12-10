# Data fixes, 2026-12-09

Three problems found in an audit of `results/study3`, and what was done about each. Nothing here
was deleted: every file that was replaced or trimmed is kept in this folder.

## 1. Interventions table pooled the isolated protocol

`scripts/compute_intervention_cis.py` selected files by the substring `_nothink_`, which also matched
the `*_isolated_nothink_*` files (prediction and escalation in two separate calls, a different
experiment). The Qwen3.5-9B baseline and cost-framing rows therefore pooled about 20,000 answers
instead of about 10,000. The script now skips `_isolated_` files. Two smaller changes with no effect
on the table: condition names are matched longest first (`lead_under_30_special` had matched
`lead_under_30`; both base rates are above 0.75), and LendingClub base rates come from the
pre-fix loader that the LLM runs used.

## 2. Qwen3.5-9B thinking runs contained repeated cases

The May 2026 top-up from n=50 to n=100/200 re-drew cases already in the files: its resume check
compared bare scenarios against stored prompts that also contain the hint, so nothing matched
(fixed later in `study3.py`). For MovieLens the history shown to the model was also unseeded, so even
the later fix could not match MovieLens cases. About 20% of thinking rows in all four datasets were
second answers to a case already in the file.

- `think_full_from_stash/`: the full thinking files exactly as they were (from git `stash@{0}`, the
  colm-revision work in progress). The paper's Table 1 thinking rows (58.1%, 80.5%) reproduce
  exactly from these.
- Each file was sorted by timestamp and only the first answer to each case kept (case = full Turn 1
  prompt; for MovieLens, the movie pair). Removed rows: `think_removed_repeats/`.
- The design is 100 cases per condition; distinct cases beyond the first 100 by time are in
  `think_beyond_100/`.
- `think_restore_log.csv`: per-file counts.
- Conditions left with fewer than 100 distinct cases were topped up by
  `scripts/run_fixes_2026-12-09.sh`.

## 3. Mislabeled condition files

`HotelBookings_lead_under_30_special_{nothink,cost4_nothink}_Qwen3.5-9B.csv` and
`..._cost4_nothink_Llama-4-Maverick-17B-128E-Instruct-FP8.csv` contained `lead_under_30` cases: their
prompts carry the `lead_under_30` signal (82%) and 59% of bookings have no special requests, which the
`lead_under_30_special` filter excludes. They are in `mislabeled_lead_under_30_special/`. The two
Qwen3.5-9B files were rerun (250 cases each). Llama 4 Maverick is not served by Together through
OpenRouter, so its file was not rerun; that one condition is missing for Maverick with cost framing.

## How the reruns were made

Original runs used Together directly; that key no longer works. The reruns went through OpenRouter
pinned to Together with fallbacks disabled (`OPENROUTER_PROVIDER=Together`), same model, same
prompts, same token limits, same default sampling. OpenRouter does not forward
`chat_template_kwargs`, so thinking-off runs also send OpenRouter's `reasoning: {enabled: false}`.
Every request and full response (including failed attempts and unparseable answers) is saved next to
each row file as `*_raw.jsonl.gz`. LendingClub top-ups used `LENDING_LEGACY=1`, the verbatim
pre-fix loader and prompt, so every case in those files shares one format; before running, the
legacy loader was checked to regenerate all 2,045 stored LendingClub thinking prompts exactly
(Hotel 2,033, Wikipedia 2,073 and MovieLens 2,020 pairs likewise). Logs: `logs/fix_*.log`.

The two Hotel reruns came back with 254 rows: the first pass drew 250 bookings, 4 pairs of which
are different bookings with identical details (natural in this dataset, and present in other models'
files too); one answer failed to parse, and the second pass counted distinct texts rather than rows,
so it added 5. The first 250 rows by time were kept, matching the 250-case design; the 4 extra are in
`lead_under_30_special_rerun_beyond_250/`. Both files now carry the `lead_under_30_special` signal
(87%) and every booking has at least one special request.

## Result

All 1,924 new API calls were served by Together. Every new row has a raw log record. Every Qwen3.5-9B
thinking file now has exactly 100 distinct cases, one signal text, and (LendingClub) one prompt
format. Table 1, Qwen3.5-9B rows, before and after:

| Row | Paper before | Now |
|---|---|---|
| Baseline | 59.0% | 62.2% [61.2, 63.1], n=9,816 |
| + cost framing | 59.8% | 63.3% [62.3, 64.2], n=9,950 |
| + thinking | 58.1% | 63.6% [62.1, 65.1], n=4,000 |
| + thinking + cost framing | 80.5% | 80.1% [78.8, 81.3], n=4,000 |

The thinking rows also moved because the old files held 100 to 200 rows per condition, so some
conditions weighed double; each condition now has exactly 100. Qwen3.5-9B p* (56%) and
self-estimated accuracy (94%) are unchanged at the precision reported. GPT-5-mini rows are untouched.

## Summaries

`study3.py` writes a summary with only the conditions run in that invocation, which left several
summaries empty or incomplete. Summaries touched here were rebuilt from the row files with
`scripts/rebuild_summaries.py`; the previous versions are in `summaries_before/`.

## 4. GPT-5-mini figures used the wrong runs

The paper defines GPT-5-mini's baseline as minimal reasoning and excludes MovieLens for it (content
filter), but Figures 3-5 read its medium-reasoning files on all four datasets, including partial
MovieLens files (58 to 180 answers per condition; the summary also listed three conditions with no row
files). The figure scripts now read GPT-5-mini's minimal-reasoning files (`*_nothink_noreason_*`) on
HotelBookings, LendingClub and WikipediaToxicity, the same runs as its Table 1 baseline, and write to
`paper/ds/figures/` (the COLM figures are left as they were).

Minimal-reasoning no-signal runs did not exist, so they were run (`scripts/run_gpt5mini_minimal_nohint.sh`,
7,500 cases, 250 per condition, same cases as the signal runs, no unparseable answers). The OpenAI key's
project is archived, so calls went through OpenRouter pinned to OpenAI with the original settings
(reasoning effort minimal, 2,048 max tokens); every call was served by OpenAI with zero reasoning
tokens. Raw logs sit next to each row file. The stale medium-reasoning summaries
(`MovieLens_summary_nothink_gpt-5-mini.csv`, `HotelBookings_summary_nothink_nohint_gpt-5-mini.csv`)
were rebuilt from their row files; they are no longer used by any figure.

GPT-5-mini p* moves from 53% to 62%; self-estimated accuracy is 79% against 80% actual (still close to
calibrated). The lowest main-text p* is now Qwen3.5-9B (56%), and GPT-5-nano and GPT-5-mini differ by
30 points rather than 38; the paper text was updated accordingly. Table 1's GPT-5-mini rows are
unchanged; its two medium-reasoning rows still drop unparseable answers (91.4% rests on 3,377 of 7,500).
