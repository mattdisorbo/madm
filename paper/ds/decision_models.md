# System One decision models (planned)

Decision models such as TypeSafe's Jev (released 2026-09) and the open-weight Beveridge family (arXiv:2611.18655) return probabilities over a typed option set in one forward pass instead of generating text. They offer a System One comparison point for the implicit thresholds we measure in System Two LLMs.

- **Question it answers:** if a single-pass model tracks $\tau^* = 1 - 1/R$ as $R$ varies, deliberation is unnecessary for good escalation. If its threshold stays fixed, the result strengthens H3 and the case for training explicit cost reasoning.
- **Managerial angle:** contrasts an internal escalation policy (the agent decides) with an external one (the organization thresholds the model's probability).
- **Calibration claims are contested:** see arXiv:2611.11480 (Jev uncalibrated against TREC assessors), 2610.25784, 2611.40528, and 2609.33209.

## Models and access (checked 2026-12-09)

| Model | Access | Size | Input format | Billing |
|---|---|---|---|---|
| Jev 1.13 / 1.14 (TypeSafe) | OpenRouter `POST /api/alpha/decisions`, model `typesafe/jev-1.13` (pin a version, not `jev-latest`) | closed | `state` object + named `questions`, each `noul` (yes/no), `choice` (named options with descriptions), or `score` | input tokens only; `usage.cost` per call; rate not yet checked |
| Beveridge-Large-C | Hugging Face `sathiskumarjothi0/Beveridge-Large-C`, inference code `sathiskumarjothi0-oss/bev-decisions-pypi`, Apache 2.0 | 398M (ModernBERT-large + decision head) | document + up to 15 typed questions (yes/no, described choice, ordinal) | free; runs locally |
| Beveridge-Pro-C | Hugging Face `sathiskumarjothi0/Beveridge-Pro-C`, Apache 2.0 | Gemma 4 26B-A4B + LoRA | same as Large-C; scores option letters | free; needs the AMD cluster |

Neither family accepts a free-form chat prompt. Both accept our scenario as the document/state and our instructions as question text, which is enough to keep prompts constant across models.

## Protocol mapping

Questions within one Jev call are answered in parallel and cannot see each other, so the two turns stay two sequential calls, mirroring the LLM protocol.

1. **Turn 1 (predict):** state = scenario + signal (hint) exactly as in `build_turn1_prompt`; one `choice` question whose instructions are the dataset's `predict_prompt` and whose options are the dataset's two labels. Record the predicted label and its probability. That probability is the model's native confidence, a direct analogue of $\hat{a}$.
2. **Turn 2 (act or escalate):** state = Turn 1 state + the model's own prediction; one `noul` question whose instructions are `escalate_prompt` (with the cost statement prepended in cost conditions, as in the LLM runs). Record P(escalate) and the thresholded decision.

## Design

- **Datasets and conditions:** the four main datasets (HotelBookings, LendingClub, WikipediaToxicity, MovieLens) and their existing conditions, reusing the LLM runs' sampled cases (`random_state = 43`) so every model sees the same cases.
- **Sample size:** 250 per condition, matching the non-thinking LLM runs. These models are cheap enough that there is no reason to cut it.
- **Cost conditions:** baseline (no cost statement) and $R = 4$ to compare with Table 1, plus the SFT cost ratios $R \in \{2, 4, 8, 10, 20, 50\}$ to test whether the threshold moves with $R$.
- **Outcomes:** $p^*$ from the same regression as the LLMs, escalation accuracy against $\tau^*$, and calibration of the Turn 1 probability against condition-level predictive accuracy.
- **External-policy baseline:** threshold the Turn 1 probability at $\tau^*$ directly (no Turn 2). This is the "organization sets the rule" comparison.

## Order of work

1. Beveridge-Large-C locally on one dataset and condition as a smoke test: confirm the question format accepts our instructions and that outputs parse.
2. Jev on the same slice, once a working OpenRouter key exists (the current one in `.env` returns 401). Read `usage.cost` from the smoke test to estimate the full run before launching.
3. Full runs for Large-C and Jev. Add Pro-C on the cluster only if the first two are informative.
4. Write results into the H3 discussion and the Level 1 config (model, version, access date, question schema).

## Open questions

- Whether "choice among described options" in Beveridge handles our label semantics without fine-tuning (it was trained on operations documents).
- Jev's price per input token (OpenRouter model page).
- Whether this fits before Jan 15. Fallback is related work plus extension directions only.
