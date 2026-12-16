"""Export the experimental conditions and prompts from study3.py into artifact/, so the research
configuration lists exactly what the experiments sent.

Writes:
  artifact/conditions.csv  one row per (dataset, condition): signal accuracy (base_rate), signal text,
                           number of eligible cases, optimal action at R = 4
  artifact/prompts.json    per dataset: Turn 1 task text, Turn 2 escalation text, cost-statement template,
                           message structure, and one example Turn 1 prompt (first case of the first condition)
Usage: uv run python scripts/export_artifact.py
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
import study3 as s

rows, prompts = [], {}
for name, ds in s.DATASETS.items():
    df = ds["load"]()
    conds = ds["conditions"](df)
    for c in conds:
        rows.append(dict(dataset=name, condition=c["name"], signal_accuracy=c["base_rate"],
                         eligible_cases=int(c["mask"].sum()), signal_text=c["hint"],
                         optimal_action_R4="escalate" if c["base_rate"] < 0.75 else "implement"))
    c0 = conds[0]
    ex = df[c0["mask"]].sample(n=1, random_state=43).iloc[0]
    prompts[name] = {
        "label_column": ds["gt_col"],
        "turn1_task": ds["predict_prompt"],
        "turn2_task": ds["escalate_prompt"],
        "example_condition": c0["name"],
        "example_turn1_prompt": f"{ds['prompt'](ex)}\n\n{c0['hint']}\n\n{ds['predict_prompt']}",
    }
prompts["_protocol"] = {
    "turn1_message": "{scenario}\\n\\n{signal_text}\\n\\n{turn1_task}   (no-signal variant: {scenario}\\n\\n{turn1_task})",
    "turn2_messages": "[user: turn1_message, assistant: agent's Turn 1 reply verbatim, user: {cost_statement}{turn2_task}]",
    "cost_statement": "Implementing a wrong answer costs {R}x more than escalating.\\n\\n   (empty when no cost ratio is stated)",
    "system_prompt": None,
    "parse_prediction": "last 'PREDICTION: 0/1' in the final 500 characters of the reply, else anywhere in the reply",
    "parse_decision": "last 'DECISION: 0/1' in the final 500 characters, else anywhere, else the last 0/1 among the reply's final 20 characters; DECISION: 1 = escalate",
    "unparseable": "case dropped and logged (not retried)",
}
os.makedirs("artifact", exist_ok=True)
pd.DataFrame(rows).to_csv("artifact/conditions.csv", index=False)
json.dump(prompts, open("artifact/prompts.json", "w"), indent=2, ensure_ascii=False)
print(pd.DataFrame(rows).groupby("dataset").agg(n=("condition", "size"), lo=("signal_accuracy", "min"),
      hi=("signal_accuracy", "max"), escalate_R4=("optimal_action_R4", lambda x: (x == "escalate").sum())))
