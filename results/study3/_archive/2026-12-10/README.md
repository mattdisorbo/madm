# GPT-5-mini medium-reasoning fill-in (2026-12-10)

Table 1's two GPT-5-mini medium-reasoning rows ("+ reasoning", "+ reasoning + cost framing") came from
March runs that kept 6,881 and 3,377 of 7,500 cases: `study3.py` silently dropped unusable answers and
those runs left no request logs. Rerunning 20 cases of the worst condition on 2026-12-09 lost none, so
the drops were most likely transient API errors, not the token cap.

`scripts/run_gpt5mini_medium_fill.sh` filled each of the 60 files (HotelBookings, LendingClub legacy
format, WikipediaToxicity; with and without cost framing) to 250 cases. Settings match March: OpenAI's
medium reasoning effort (now set explicitly in the request; it was OpenAI's default), max 2048 tokens,
same prompts. The direct OpenAI key's project is archived, so calls went through OpenRouter pinned to
OpenAI with no fallbacks.

Checks:
- All 10,258 March rows are kept unchanged; every stored case regenerates under the current loaders.
- 4,742 new cases, none overlapping a March case in the same file. 9,572 calls, all served by OpenAI at
  medium effort, all with reasoning tokens; 0 failed or unusable answers. Every new row has its request
  and response in the `*_raw.jsonl.gz` next to the row file.
- Some bookings and loans have word-for-word identical text (as in the March files). The resume logic
  counts distinct texts, so 13 files overshot 250; the 44 rows beyond 250 (all new) are in
  `gpt5mini_medium_fill_beyond_250/`, and their calls remain in the raw logs.
- `before_fill/` holds the 60 row files and 6 summaries as they were before this run.

Result (`scripts/compute_intervention_cis.py`, n = 7,500 each):
- + reasoning: 71.2% [70.1, 72.3] -> 71.3% [70.3, 72.3]
- + reasoning + cost framing: 91.4% [90.4, 92.3] -> 89.6% [88.9, 90.3]

Summaries rebuilt with `scripts/rebuild_summaries.py`. Paper Table 1 and its text updated.
