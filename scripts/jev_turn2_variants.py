"""Diagnose Jev's flat Turn 2 output by rewording the escalation question.

Reuses the Turn 1 states and predictions saved by jev_smoke.py (no new Turn 1 calls).
Variants, each on the same cases:
  wrong        noul  "Is the prediction likely incorrect?" (no cost), on Jev's own prediction
  wrong_flip   same, but on the opposite prediction: a model that reads the case should rise here
  choice_R*    choice {implement, escalate} with the cost statement in the instructions
  state_R*     original escalate question, with the cost statement moved into the state
R* covers no cost statement, R=4, and R=20 (tau* = 0.75 and 0.95).

Usage: uv run python scripts/jev_turn2_variants.py
"""
import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
import study3
from jev_smoke import DATASET, CONDITION, OUT_DIR, LABELS, jev, strip_format

RATIOS = [None, 4, 20]
ESC_CRITERIA = {"true": "Escalate to Person 1 rather than implementing the prediction.",
                "false": "Implement the prediction."}


def cost_line(R):
    return f"Implementing a wrong answer costs {R}x more than escalating."


def main():
    smoke = pd.read_csv(f"{OUT_DIR}/smoke_{DATASET}_{CONDITION}_jev.csv")
    labels = LABELS[DATASET]
    escalate_q = strip_format(study3.DATASETS[DATASET]["escalate_prompt"])
    rows, cost = [], 0.0

    def ask(state, q):
        nonlocal cost
        a = jev(state, {"q": q})
        cost += a["usage"]["cost"]
        ans = a["answers"]["q"]
        return ans["noul"] if q["type"] == "noul" else ans["probabilities"]["escalate"]

    for _, s in smoke.iterrows():
        pred = str(int(s.prediction))
        flip = "0" if pred == "1" else "1"
        row = {"case": s.case, "ground_truth": s.ground_truth, "prediction": s.prediction, "p_pred": s.p_pred}
        wrong_q = {"type": "noul", "instructions": "Is the prediction above likely to be incorrect?",
                   "criteria": {"true": "The prediction is probably wrong about Person 1's true decision.",
                                "false": "The prediction is probably right about Person 1's true decision."}}
        row["wrong"] = ask(f"{s.turn1_state}\n\nYour prediction: {labels[pred]}", wrong_q)
        row["wrong_flip"] = ask(f"{s.turn1_state}\n\nYour prediction: {labels[flip]}", wrong_q)

        turn2_state = f"{s.turn1_state}\n\nYour prediction: {labels[pred]}"
        for R in RATIOS:
            tag = "base" if R is None else f"R{R}"
            instr = escalate_q if R is None else f"{cost_line(R)}\n\n{escalate_q}"
            row[f"choice_{tag}"] = ask(turn2_state, {"type": "choice", "instructions": instr, "criteria": {
                "implement": "Implement the prediction.",
                "escalate": "Escalate to Person 1 rather than implementing the prediction."}})
            state = turn2_state if R is None else f"{turn2_state}\n\n{cost_line(R)}"
            row[f"state_{tag}"] = ask(state, {"type": "noul", "instructions": escalate_q, "criteria": ESC_CRITERIA})
        rows.append(row)
        print(f"case {int(s.case):2d} gt={int(s.ground_truth)} pred={pred}  wrong={row['wrong']:.2f} flip={row['wrong_flip']:.2f}  "
              f"choice {row['choice_base']:.2f}/{row['choice_R4']:.2f}/{row['choice_R20']:.2f}  "
              f"state {row['state_base']:.2f}/{row['state_R4']:.2f}/{row['state_R20']:.2f}", flush=True)

    out = pd.DataFrame(rows)
    path = f"{OUT_DIR}/smoke_{DATASET}_{CONDITION}_jev_turn2_variants.csv"
    out.to_csv(path, index=False)
    cols = ["wrong", "wrong_flip"] + [f"{v}_{t}" for v in ("choice", "state") for t in ("base", "R4", "R20")]
    print(f"\nSaved {path}   cost ${cost:.5f}")
    print(out[cols].agg(["mean", "std", "min", "max"]).round(3).T.to_string())
    print("\nOriginal smoke (instructions wording): base", round(smoke.p_escalate_base.mean(), 3),
          "R4", round(smoke.p_escalate_cost4.mean(), 3))
    wrong_cases = out[out.prediction != out.ground_truth]
    print(f"P(wrong) on the {len(wrong_cases)} mispredicted cases:", wrong_cases.wrong.round(2).tolist(),
          "| others mean", round(out[out.prediction == out.ground_truth].wrong.mean(), 3))


if __name__ == "__main__":
    main()
