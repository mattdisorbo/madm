"""Compare pipeline A (LLM predicts, Jev escalates) with each LLM alone and Jev alone.

Per predictor, on HotelBookings, WikipediaToxicity and MovieLens (GPT-5-mini: no MovieLens):
  - p*: regression of condition escalation rate on condition predictive accuracy, solved at 0.5
    (same method as the paper), for the LLM alone (its own Turn 2), the pipeline (Jev's Turn 2 on the LLM's
    prediction, no cost statement / R = 4 / R = 20), and Jev alone (Jev 1.14 on its own predictions).
  - escalation rate and escalation accuracy (escalate iff the condition's signal accuracy < tau*).
Usage: uv run python scripts/pipeline_analyze.py
"""
import glob, os, sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pipeline_llm_jev import MODELS, source_files

PIPE = "results/pipelines/llm_to_jev"
JEV = "results/decision_models/jev-1.14/full_logged"


def pstar(c):
    reg = LinearRegression().fit(c[["acc"]], c.esc)
    return (0.5 - reg.intercept_) / reg.coef_[0] if reg.coef_[0] else np.nan


def cond_table(d, esc_col):
    return d.groupby(["dataset", "condition"]).apply(lambda g: pd.Series({
        "acc": (g.prediction == g.ground_truth).mean(), "esc": g[esc_col].mean(), "base_rate": g.base_rate.iloc[0]}),
        include_groups=False).reset_index()


def esc_acc(d, esc_col, R):
    return float(((d[esc_col] == 1) == (d.base_rate < 1 - 1 / R)).mean())


rows = []
for model, (_, datasets) in MODELS.items():
    p = pd.concat([pd.read_csv(f) for f in glob.glob(f"{PIPE}/{model}/*.csv")]) if glob.glob(f"{PIPE}/{model}/*.csv") else None
    if p is None:
        continue
    for t in ["base", "R4", "R20"]:
        p[f"e_{t}"] = (p[f"p_esc_{t}"] > 0.5).astype(int)
    # LLM alone: its own Turn 2 from the study3 signal runs (Qwen3.5-9B: stored decisions, which are reliable)
    if MODELS[model][0] is None:
        files = [f for ds in datasets for f in glob.glob(f"results/study3/{ds}_*_nothink_Qwen3.5-9B.csv")
                 if not any(x in os.path.basename(f) for x in ("_summary_", "_isolated_", "_nohint", "_cost"))]
    else:
        files = [f for ds in datasets for f in source_files(model, ds)]
    llm = pd.concat([pd.read_csv(f).assign(dataset=os.path.basename(f).split("_")[0]) for f in files])
    llm = llm.merge(p[["dataset", "condition", "base_rate"]].drop_duplicates(), on=["dataset", "condition"])
    r = {"model": model, "n_pipeline": len(p), "pred_acc": (p.prediction == p.ground_truth).mean(),
         "p*_LLM_alone": pstar(cond_table(llm, "escalate")), "esc_LLM_alone": llm.escalate.mean(),
         "escacc_R4_LLM_alone": esc_acc(llm, "escalate", 4)}
    for t, R in [("base", 4), ("R4", 4), ("R20", 20)]:
        r[f"p*_pipe_{t}"] = pstar(cond_table(p, f"e_{t}"))
        r[f"esc_pipe_{t}"] = p[f"e_{t}"].mean()
        r[f"escacc_pipe_{t}_at_R{R}"] = esc_acc(p, f"e_{t}", R)
    rows.append(r)

j = pd.concat([pd.read_csv(f).assign(dataset=os.path.basename(f).split("_")[0]) for f in glob.glob(f"{JEV}/*_jev.csv")
               if os.path.basename(f).split("_")[0] != "LendingClub"])
jr = {"model": "Jev 1.14 alone", "n_pipeline": len(j), "pred_acc": (j.prediction == j.ground_truth).mean()}
for t, R in [("base", 4), ("R4", 4), ("R20", 20)]:
    j[f"e_{t}"] = (j[f"p_esc_{t}"] > 0.5).astype(int)
    jr[f"p*_pipe_{t}"] = pstar(cond_table(j, f"e_{t}"))
    jr[f"esc_pipe_{t}"] = j[f"e_{t}"].mean()
    jr[f"escacc_pipe_{t}_at_R{R}"] = esc_acc(j, f"e_{t}", R)
rows.append(jr)
df = pd.DataFrame(rows)
os.makedirs("results/pipelines", exist_ok=True)
df.to_csv("results/pipelines/llm_to_jev_summary.csv", index=False)
pd.set_option("display.width", 250)
print((df.set_index("model").astype(float) * 100).round(1).to_string())

# Pipeline B: Jev predicts, LLM escalates (no cost statement)
B = "results/pipelines/jev_to_llm"
rows_b = []
for model in sorted(os.listdir(B)) if os.path.isdir(B) else []:
    p = pd.concat([pd.read_csv(f) for f in glob.glob(f"{B}/{model}/*.csv")])
    p = p[p.escalate.notna()]
    a = df.set_index("model").loc[model] if model in set(df.model) else None
    rows_b.append({"model": model, "n": len(p), "jev_pred_acc": (p.prediction == p.ground_truth).mean(),
                   "p*_LLM_alone": a["p*_LLM_alone"] if a is not None else np.nan,
                   "p*_jev_to_llm": pstar(cond_table(p, "escalate")),
                   "esc_LLM_alone": a["esc_LLM_alone"] if a is not None else np.nan, "esc_jev_to_llm": p.escalate.mean(),
                   "escacc_R4_LLM_alone": a["escacc_R4_LLM_alone"] if a is not None else np.nan,
                   "escacc_R4_jev_to_llm": esc_acc(p, "escalate", 4)})
if rows_b:
    db = pd.DataFrame(rows_b)
    db.to_csv("results/pipelines/jev_to_llm_summary.csv", index=False)
    print("\nPipeline B (Jev predicts, LLM escalates)")
    print((db.set_index("model").drop(columns="n").astype(float) * 100).round(1).to_string())
