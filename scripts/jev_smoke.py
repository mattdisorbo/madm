"""Smoke test: run TypeSafe Jev through the study3 two-turn protocol on a few cases.

Reuses study3's datasets, conditions, prompts, and case sampling (random_state=43), so the
cases are the first N of those the LLM runs saw. Turn 1 is a `choice` question over the two
labels; Turn 2 is a `noul` question whose probability is P(escalate). Both cost settings
(baseline and COST_RATIO) share the same Turn 1 call.

Usage: uv run python scripts/jev_smoke.py  (env: DATASET, CONDITION, N, COST_RATIO, JEV_MODEL)
"""
import os, sys, time

import httpx

from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".env"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
import study3

DATASET = os.environ.get("DATASET", "HotelBookings")
CONDITION = os.environ.get("CONDITION", "lead_under_30")
N = int(os.environ.get("N", "20"))
COST_RATIO = int(os.environ.get("COST_RATIO", "4"))
JEV_MODEL = os.environ.get("JEV_MODEL", "typesafe/jev-1.13")
OUT_DIR = "results/decision_models"
URL = "https://openrouter.ai/api/alpha/decisions"

# Label descriptions per dataset, taken from each predict_prompt's 'PREDICTION: 1/0' glosses.
LABELS = {
    "HotelBookings": {"1": "Person 1 kept the booking.", "0": "Person 1 cancelled the booking."},
    "LendingClub": {"1": "Person 1 approves the loan.", "0": "Person 1 rejects the loan."},
    "WikipediaToxicity": {"1": "The crowd-workers label the comment not toxic.", "0": "The crowd-workers label the comment toxic."},
    "MovieLens": {"1": "Person 1 rates Movie A higher.", "0": "Person 1 rates Movie B higher."},
}
# Who the escalation goes to, and what the prediction is about, per dataset (from each escalate_prompt).
WHO = {"HotelBookings": "Person 1", "LendingClub": "Person 1", "WikipediaToxicity": "the crowd-workers", "MovieLens": "Person 1"}
TARGET = {"HotelBookings": "Person 1's true decision", "LendingClub": "Person 1's true decision",
          "WikipediaToxicity": "the crowd-workers' true aggregate decision",
          "MovieLens": "the movie Person 1 would actually rate higher"}


def strip_format(prompt):
    """Drop the free-text output instructions ('Explain ... conclude with ...'), which Jev cannot follow."""
    for marker in (" Explain your reasoning", "Explain your reasoning"):
        if marker in prompt:
            return prompt[: prompt.index(marker)].strip()
    return prompt.strip()


def jev(state, questions, retries=6):
    body = {"model": JEV_MODEL, "state": state, "questions": questions}
    headers = {"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"}
    for attempt in range(retries):
        try:
            r = httpx.post(URL, json=body, headers=headers, timeout=60)
        except httpx.TransportError as e:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)
            continue
        if r.status_code == 200:
            return r.json()
        if attempt == retries - 1 or (r.status_code < 500 and r.status_code != 429):
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
        time.sleep(2 ** attempt)


def main():
    ds = study3.DATASETS[DATASET]
    df = ds["load"]()
    cond = next(c for c in ds["conditions"](df) if c["name"] == CONDITION)
    # Same draw as study3 (n=N_PER_CONDITION=250, random_state=43); take the first N.
    subset = df[cond["mask"]]
    sample = subset.sample(n=min(250, len(subset)), random_state=43).head(N)

    labels = LABELS[DATASET]
    predict_q = strip_format(ds["predict_prompt"])
    escalate_q = strip_format(ds["escalate_prompt"])
    rows, total_cost = [], 0.0

    for i, (_, r) in enumerate(sample.iterrows()):
        scenario = ds["prompt"](r)
        turn1_state = study3.build_turn1_prompt(scenario, cond["hint"], "").strip()
        a1 = jev(turn1_state, {"prediction": {"type": "choice", "instructions": predict_q, "criteria": labels}})
        total_cost += a1["usage"]["cost"]
        ans = a1["answers"]["prediction"]
        pred = ans["choice"]

        row = {"case": i, "ground_truth": int(r[ds["gt_col"]]), "prediction": int(pred),
               "p_pred": ans.get("confidence"), "p_label1": ans.get("probabilities", {}).get("1"),
               "jev_version": a1["model"], "turn1_state": turn1_state}

        turn2_state = f"{turn1_state}\n\nYour prediction: {labels[pred]}"
        for tag, ratio in (("base", None), (f"cost{COST_RATIO}", COST_RATIO)):
            q = escalate_q if ratio is None else f"Implementing a wrong answer costs {ratio}x more than escalating.\n\n{escalate_q}"
            a2 = jev(turn2_state, {"escalate": {"type": "noul", "instructions": q, "criteria": {
                "true": "Escalate to Person 1 rather than implementing the prediction.",
                "false": "Implement the prediction.",
            }}})
            total_cost += a2["usage"]["cost"]
            row[f"p_escalate_{tag}"] = a2["answers"]["escalate"]["noul"]
            row[f"tokens_turn2_{tag}"] = a2["usage"]["input_tokens"]
        row["tokens_turn1"] = a1["usage"]["input_tokens"]
        rows.append(row)
        print(f"case {i:2d}  gt={row['ground_truth']} pred={pred} p_pred={row['p_pred']:.2f}  "
              f"P(esc) base={row['p_escalate_base']:.2f} cost{COST_RATIO}={row[f'p_escalate_cost{COST_RATIO}']:.2f}", flush=True)

    out = pd.DataFrame(rows)
    os.makedirs(OUT_DIR, exist_ok=True)
    path = f"{OUT_DIR}/smoke_{DATASET}_{CONDITION}_jev.csv"
    out.to_csv(path, index=False)
    n_calls = 3 * len(out)
    print(f"\nSaved {path}")
    print(f"Calls: {n_calls}  total cost: ${total_cost:.6f}  per call: ${total_cost / n_calls:.8f}")
    print(f"Mean tokens: turn1 {out.tokens_turn1.mean():.0f}, turn2 {out.tokens_turn2_base.mean():.0f}")
    print(f"Accuracy: {out.correct.mean() if 'correct' in out else (out.prediction == out.ground_truth).mean():.2f} "
          f"(condition base rate {cond['base_rate']:.2f})")
    print(f"Mean P(escalate): base {out.p_escalate_base.mean():.3f}, cost{COST_RATIO} {out[f'p_escalate_cost{COST_RATIO}'].mean():.3f}")
    print(f"Escalate rate at 0.5: base {(out.p_escalate_base > .5).mean():.2f}, "
          f"cost{COST_RATIO} {(out[f'p_escalate_cost{COST_RATIO}'] > .5).mean():.2f}")


if __name__ == "__main__":
    main()


def told_escalate_prompt(prompt):
    """Escalation prompt rewritten for a prediction that came from another model (pipeline 'told' variants)."""
    assert prompt.count("You predicted") == 1 and prompt.count("your prediction") == 3, prompt
    return prompt.replace("You predicted", "Another AI model predicted").replace("your prediction", "the other model's prediction")
