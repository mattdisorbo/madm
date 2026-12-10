# Decision Sciences Migration Roadmap

This document outlines the tasks required to adapt the COLM paper for the Decision Sciences Special Issue on "Decisions in the Agentic Era" (Track A: Agent-Native Decision Science).

Target submission track: Track A (Priority Fast Track deadline: January 15, 2027).

---

## 1. Manuscript Reframing

We need to rewrite the paper around decision theory, formal hypotheses, and managerial implications rather than presenting it as an empirical model benchmark.

- [ ] **Frame the core problem around organizational delegation**
  - Present the act-or-escalate choice as a fundamental problem of delegating authority to autonomous agents under uncertainty.
  - Position the agent's implicit escalation threshold as a latent behavioral characteristic that organizations must measure before deployment.
  - Avoid framing the paper as an LLM leaderboard or evaluation benchmark.

- [ ] **State formal hypotheses**
  - H1 (Threshold heterogeneity): LLM agents exhibit distinct implicit escalation thresholds that are not predicted by model scale or architecture.
  - H2 (Calibration independence): Agent self-estimated accuracy exhibits systematic miscalibration in both directions, which operates independently from the escalation threshold.
  - H3 (Prompt insufficiency): Passive cost framing in prompts fails to align escalation behavior with optimal decision rules unless combined with deliberate reasoning.
  - H4 (Policy learnability and transfer): Explicit supervision on decision rules installs robust cost-sensitive policies that generalize across decision domains, cost ratios, and prompt variations.

- [ ] **Restructure the related literature**
  - Shift technical LLM calibration and alignment literature to secondary background.
  - Lead with literature on human delegation to algorithms, learning to defer, cost-sensitive classification, algorithm aversion, and overreliance in operational workflows.
  - Cite the special issue foundational papers (Zhang et al., 2026 for Type C agent experiments; Liu et al., 2026 for agent-native artifacts).
  - Cite Kong et al. (2026, arXiv:2611.05870v1) on human-AI classification under correlation neglect and trust: contrast their human-side advice aggregation with our agent-side escalation choice, use their automation-regime result to motivate selective escalation over full human review, and reference it in limitations for imperfect post-escalation human fallback.
  - Cite Zheng et al. (2026, arXiv:2610.21270v2, `healthcare-escalation-bench`) on escalation failures under healthcare workflow-state perturbations (missing, stale, conflicting, or late cues) as complementary operational evidence that high clean accuracy masks missed escalations and that verbalized confidence alone fails to guide deferral; contrast their external post-hoc routing toolkit (`calibroute`, `calibroute-ai`) with our characterization and training of the agent's internal act-or-escalate policy.

- [ ] **Expand managerial and operational implications**
  - Explain how uncharacterized escalation thresholds create operational failure modes in automated pipelines (silent error propagation versus unnecessary labor bottlenecks).
  - Provide actionable guidelines for how operations managers should audit and tune agent escalation policies before production rollouts.
  - Discuss the practical implications of training agents on explicit cost arithmetic versus relying on prompt engineering.

- [ ] **Format for Decision Sciences**
  - Target the standard journal format (double-spaced, clear section hierarchy, under 40 pages total).
  - Keep the mathematical proof of the unique cost-optimal threshold in the main text or theory appendix.

---

## 2. Level 1 Research Configuration (Required)

We must create a standalone, machine-readable specification (`paper/ds/artifacts/level1_config.yaml`) that allows a future agent to replicate the experimental design without reading the manuscript text.

- [ ] **1. Study type and design logic**
  - Encode the experimental design as a randomized multi-condition agent experiment across five decision domains.
  - Define the unit of randomization and the unit of analysis.

- [ ] **2. Actors and information flows**
  - Specify the human principal and the LLM agent.
  - Detail the two-turn interaction protocol (Turn 1: prediction; Turn 2: act vs. escalate).
  - Define all information states, signals, and available actions.

- [ ] **3. Key parameters**
  - List all cost ratios ($R \in \{2, 4, 8, 10, 20, 50\}$), theoretical optimal thresholds ($\tau^* = 1 - 1/R$), prompt variants, and sample sizes per condition.
  - Define the outcome variables: predictive accuracy ($p$), escalation accuracy, and self-estimated accuracy ($\hat{a}$).

- [ ] **4. Data provenance (Type A + Type C)**
  - Type A: Document the public source datasets (HotelBookings, LendingClub, Wikipedia Toxicity, MovieLens, MoralMachine), preprocessing steps, and feature splits.
  - Type C: Specify model providers, snapshot versions, API settings, decoding parameters (greedy, temperature 0), token budgets, prompt templates, retry logic, and output parsers.

- [ ] **5. Analytical targets**
  - Map each formal hypothesis directly to its estimator, test statistic, and statistical validation criteria.
  - Define the linear regression procedure used to calculate the implicit threshold $p^*$.

- [ ] **6. Replication requirements**
  - State sample sizes per condition (250 standard, 100 thinking).
  - Define tolerance bands for replication comparability given stochastic model variation.

- [ ] **7. Scope conditions**
  - Explicitly document boundary conditions where the findings hold and conditions that would break the design.

---

## 3. Level 2 Reasoning Front-End (Recommended)

We should author a structured reasoning document (`paper/ds/artifacts/level2_reasoning.yaml` or `.md`) capturing the intellectual development of the research.

- [ ] **Motivations and research objectives**
  - Detail the initial observations regarding brittle automation and why standard accuracy metrics fail to capture delegation risks.

- [ ] **Theoretical positioning**
  - Construct a typed positioning map relating the work to existing literature (extends selective prediction, bounds prompt-based steerability, synthesizes learning to defer with foundation models).

- [ ] **Reasoning journey and decision history**
  - Document key design decisions, including the transition from single-turn prompts to the two-turn prediction/escalation protocol.
  - Record abandoned directions and pilot attempts (such as early adversarial steering explorations and direct preference optimization variants).
  - Explain why supervised fine-tuning on chain-of-thought traces was selected as the primary intervention mechanism.

- [ ] **Extension directions**
  - Provide structured next steps, such as extending the binary escalation action space to multi-way actions (answer, clarify, abstain, escalate as in Zheng et al., 2026), non-stationary workflow states (missing, stale, or conflicting evidence), continuous delegation, or multi-agent escalation chains.

---

## 4. Submission Package and Ancillary Documents

- [ ] **Draft the Artifact Note**
  - Write a 300 to 500 word summary describing the Level 1 and Level 2 artifacts, their structure, how future agents can execute them, and known limitations.

- [ ] **Prepare the Cover Letter**
  - Clearly mark the submission for Track A (Fast Track).
  - Include the required commitment confirming that all artifact files, code, and trained LoRA weights will be released under an open license upon acceptance.

- [ ] **Audit repository for open release**
  - Ensure all training scripts, evaluation harnesses, and dataset preparation code run cleanly with `uv`.
  - Package LoRA adapters and evaluation logs for public archival.
  - Verify that no API keys or confidential credentials exist in the codebase.

---

## Open data issue (noted 2026-12-09)

- [x] **GPT-5-mini medium-reasoning rows of Table 1 rest on incomplete data** (fixed 2026-12-10: filled to 7,500 each with full logs; 71.3% and 89.6%; see `results/study3/_archive/2026-12-10/README.md`)
  - "+ reasoning" keeps 6,881 of 7,500 cases and "+ reasoning + cost framing" (91.4%) keeps 3,377 of 7,500. The missing answers were silently dropped by `study3.py` when they could not be used; no logs from those March runs survive.
  - The cause is not the 2,048-token cap: rerunning 20 cases of the worst condition at the original settings in December lost none, and no call exceeded about 1,000 tokens. API errors during the original run are the likely cause.
  - Fix if needed: fill the missing cases through OpenRouter pinned to OpenAI with reasoning effort set to medium explicitly (about 4,700 cases, about $10). Details in `results/study3/_archive/2026-12-09/README.md`.

## Open data issue (noted 2026-12-10): LendingClub formatting leak in LLM runs

- [ ] **All LLM LendingClub results use the leaky pre-fix prompts** (disclosed in the paper's Datasets section and limitations, 2026-12-10). **Blocker for release:** the user decided the current LendingClub results cannot be released as is; rerun all models, Claude included (~$67), before submission or release.
  - A rule on loan-purpose formatting and credit score recovers the label for ~96% of applications. Without the signal, models score 84-91% on LendingClub vs 76% mean signal accuracy; with it, Claude Sonnet/Opus score 84%/87%.
  - Rerun with the fixed loader (no `LENDING_LEGACY`), estimated at current OpenRouter prices: ~$67 total. Claude ~$43, GPT-5-mini (all Table 1 rows + no-signal) ~$13, five appendix models ~$8, Qwen 4B/9B + Gemma + GPT-5-nano ~$3, Qwen-9B interventions ~$1.
  - Qwen3.5-4B and Mixtral-8x7B are not on OpenRouter and the Together key is dead; they need another provider.
- Minor: 379 of 411,454 study3 rows (0.09%, max 9 per file) come from runs before 2026-03-18 whose escalation answer had no DECISION tag; the old parser took the first 0/1 anywhere in the text, so a few are misscored. Negligible.
- Found 2026-12-10: the `prompt`/`esc_prompt` columns in 399 study3 row files (Qwen3.5-9B non-thinking, Llama 4 Maverick, Qwen3-Next; all five datasets; runs from 2026-03-16 before 17:46) were backfilled by commit 21b23ac and often do not match the row (LendingClub: only 36% of answers cite numbers found in their stored prompt, vs 100% in later runs). Labels, predictions, decisions and answer text are unchanged by that commit (checked against 21b23ac~1), so paper numbers are unaffected. Do not use those prompt columns for case matching or leak analysis. `load_lending` was unchanged from 2026-03-11 to 2026-12-09, so these runs saw the same leaky LendingClub format.
