# System One decision models (under consideration)


Not decided yet. Decision models such as TypeSafe's Jev (released 2026-09) and the open-weight Beveridge (0.4B, arXiv:2611.18655) return probabilities over a fixed option set in one forward pass instead of generating text. They offer a System One comparison point for the implicit thresholds we measure in System Two LLMs.

- **Possible experiment:** run a decision model through our two-turn protocol with the Turn 2 option set {implement, escalate}, read P(escalate), and fit $p^*$ with the same regression. Its Turn 1 probability also gives a direct calibration check against our $\hat{a}$ results.
- **Question it answers:** if a single-pass model tracks $\tau^* = 1 - 1/R$ as $R$ varies, deliberation is unnecessary for good escalation. If its threshold stays fixed, the result strengthens H3 and the case for training explicit cost reasoning.
- **Managerial angle:** contrasts an internal escalation policy (the agent decides) with an external one (the organization thresholds the model's probability).
- **Calibration claims are contested:** see arXiv:2611.11480 (Jev uncalibrated against TREC assessors), 2610.25784, 2611.40528, and 2609.33209.
- **Open checks:** whether these models accept our prompt with a custom option set, whether Beveridge weights are public, Jev API access and cost, and whether it fits before Jan 15. Fallback is related work plus extension directions only.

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
