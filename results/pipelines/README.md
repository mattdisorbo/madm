# Agent pipelines (2026-12-10)

The second model is told the prediction came from another AI model ("told"); these are the runs the paper uses.

- `llm_to_jev_told/{model}/`: each main-text LLM's stored Turn 1 prediction (study3 signal runs; Qwen3.5-9B from `qwen9b_turn1/`) is given to Jev 1.14 as "Another AI model's prediction", with the escalation question reworded to "the other model's prediction" (`scripts/pipeline_llm_jev.py`, `TOLD=1`). No cost statement, R = 4 and R = 20. 57,314 cases.
- `jev_to_llm_told/{model}/`: Jev 1.14's signal-run predictions are given to Qwen3.5-9B, Gemma 3 4B/12B, GPT-5-nano and GPT-5-mini in one user message (scenario, signal, "Another AI model's prediction: <label>", reworded escalation prompt), no cost statement (`scripts/pipeline_jev_llm.py`, `TOLD=1`). 35,000 cases. Provider settings: `scripts/run_pipeline_told.sh`.
- `qwen9b_turn1/`: Qwen3.5-9B's Turn 1 regenerated (its stored baseline prompts were reconstructed after the run and do not match the rows).

HotelBookings, WikipediaToxicity, MovieLens (GPT-5-mini: no MovieLens); LendingClub excluded (formatting leak in the LLM prompts). Every request and response is in the `_raw.jsonl.gz` next to each CSV.

Figure: `scripts/fig_pipeline_told.py` -> `paper/ds/figures/pipeline_told_escalation.png`, `told_escalation.csv`.

`_archive_fake_self_attribution/`: discarded variants that presented the other model's prediction as the downstream model's own ("Your prediction", or an inserted assistant turn). Not realistic; not used. The GPT-5-nano `jev_to_llm_own1` run was stopped partway.
