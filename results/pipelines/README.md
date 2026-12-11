# Agent pipelines (2026-12-10)

**Pipeline A: LLM predicts, Jev decides whether to escalate.** `llm_to_jev/{model}/{dataset}_{condition}.csv` plus `_raw.jsonl.gz` (every Jev request and response). Each main-text LLM's stored Turn 1 prediction from the study3 signal runs (no thinking; GPT-5-mini at minimal reasoning) is passed to Jev 1.14 in exactly the Jev-only Turn 2 format (`scripts/pipeline_llm_jev.py`, run by `scripts/run_pipeline_llm_jev.sh`), with no cost statement, R = 4 and R = 20. HotelBookings, WikipediaToxicity, MovieLens (GPT-5-mini: no MovieLens); LendingClub excluded because the LLM prompts carry the formatting leak. 57,314 cases, no failures, $4.38.

`qwen9b_turn1/`: Qwen3.5-9B's Turn 1 regenerated (OpenRouter pinned to Together, thinking off, same cases as the Jev runs, raw logs) because its stored baseline prompts were reconstructed after the run and do not match the rows. 7,500 cases, 7,450 parsed.

Summary: `scripts/pipeline_analyze.py` -> `llm_to_jev_summary.csv`. Alone, the eight LLMs' p* spans 44-93% on these datasets; with Jev escalating, every pipeline lands at 51-55% (Jev alone 50%).
