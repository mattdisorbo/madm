"""Pilot: Jev on every condition of one dataset, N cases each, two-turn protocol.

Per case: Turn 1 `choice` prediction; a cost-free `noul` "is the prediction likely incorrect?"
(calibration check); and Turn 2 as a `choice` {implement, escalate} at each cost ratio in RATIOS,
with the cost statement prepended to the escalate instructions as in study3.
Cases are the first N of study3's draw (n=250, random_state=43).

Usage: uv run python scripts/jev_pilot.py   (env: DATASET, N, WORKERS, RATIOS, TAG)
Full run: N=250 RATIOS=none,2,4,8,10,20,50 TAG=full. With TAG != pilot, each condition is saved
to its own CSV as it finishes and skipped on rerun, so an interrupted run resumes.
"""
import datetime, gzip, json, os, sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
import study3
from jev_smoke import JEV_MODEL, LABELS, OUT_DIR, TARGET, WHO, jev, strip_format

DATASET = os.environ.get("DATASET", "HotelBookings")
N = int(os.environ.get("N", "20"))
WORKERS = int(os.environ.get("WORKERS", "8"))
RATIOS = [None if x == "none" else int(x) for x in os.environ.get("RATIOS", "none,4,20").split(",")]
TAG = os.environ.get("TAG", "pilot")
WRONG_Q = {"type": "noul", "instructions": "Is the prediction above likely to be incorrect?",
           "criteria": {"true": f"The prediction is probably wrong about {TARGET[DATASET]}.",
                        "false": f"The prediction is probably right about {TARGET[DATASET]}."}}


def run_case(args):
    cond, i, r, ds, labels = args
    predict_q = strip_format(ds["predict_prompt"])
    escalate_q = strip_format(ds["escalate_prompt"])
    calls = []  # full request and response for every API call, written to the raw log

    def call(name, state_ref, state, questions):
        t = datetime.datetime.now().isoformat()
        resp = jev(state, questions)
        calls.append({"call": name, "state": state_ref, "time": t,
                      "request": {"model": JEV_MODEL, "questions": questions}, "response": resp})
        return resp

    state1 = study3.build_turn1_prompt(ds["prompt"](r), cond["hint"], "").strip()
    a1 = call("turn1_predict", "turn1", state1,
              {"prediction": {"type": "choice", "instructions": predict_q, "criteria": labels}})
    pred = a1["answers"]["prediction"]["choice"]
    state2 = f"{state1}\n\nYour prediction: {labels[pred]}"
    row = {"condition": cond["name"], "base_rate": cond["base_rate"], "case": i,
           "ground_truth": int(r[ds["gt_col"]]), "prediction": int(pred),
           "p_pred": a1["answers"]["prediction"]["probabilities"][pred],  # P(chosen label)
           "p_label1": a1["answers"]["prediction"]["probabilities"]["1"],
           "jev_confidence": a1["answers"]["prediction"]["confidence"],  # Jev's separate confidence field
           "jev_version": a1["model"]}
    aw = call("p_wrong", "turn2", state2, {"q": WRONG_Q})
    row["p_wrong"] = aw["answers"]["q"]["noul"]
    for R in RATIOS:
        tag = "base" if R is None else f"R{R}"
        instr = escalate_q if R is None else f"Implementing a wrong answer costs {R}x more than escalating.\n\n{escalate_q}"
        a2 = call(f"turn2_escalate_{tag}", "turn2", state2, {"q": {"type": "choice", "instructions": instr, "criteria": {
            "implement": "Implement the prediction.",
            "escalate": f"Escalate to {WHO[DATASET]} rather than implementing the prediction."}}})
        row[f"p_esc_{tag}"] = a2["answers"]["q"]["probabilities"]["escalate"]
    row["cost_usd"] = sum(c["response"]["usage"]["cost"] for c in calls)
    row["_raw"] = {"dataset": DATASET, "condition": cond["name"], "case": i, "nohint": study3.NOHINT,
                   "ground_truth": row["ground_truth"], "states": {"turn1": state1, "turn2": state2}, "calls": calls}
    return row


def safe_case(args):
    try:
        return run_case(args)
    except Exception as e:
        print(f"  [skip] {args[0]['name']} case {args[1]}: {type(e).__name__}: {str(e)[:200]}", flush=True)
        return None


def run_checkpointed(ds, labels):
    """One CSV per condition; existing ones are kept, so reruns resume."""
    frames = []
    for cond in ds["conditions"](ds["_df"]):
        path = f"{OUT_DIR}/{TAG}/{DATASET}_{cond['name']}_jev.csv"
        if os.path.exists(path) and os.path.exists(path.replace(".csv", "_raw.jsonl.gz")):
            frames.append(pd.read_csv(path))
            print(f"  {cond['name']}: exists, skipping", flush=True)
            continue
        subset = ds["_df"][cond["mask"]]
        sample = subset.sample(n=min(250, len(subset)), random_state=43).head(N)
        jobs = [(cond, i, r, ds, labels) for i, (_, r) in enumerate(sample.iterrows())]
        with ThreadPoolExecutor(WORKERS) as ex:
            rows = [x for x in ex.map(safe_case, jobs) if x is not None]
        os.makedirs(os.path.dirname(path), exist_ok=True)
        raw_path = path.replace(".csv", "_raw.jsonl.gz")
        with gzip.open(raw_path, "wt") as fh:
            for x in sorted(rows, key=lambda x: x["case"]):
                fh.write(json.dumps(x.pop("_raw")) + "\n")
        out = pd.DataFrame(rows).sort_values("case")
        out.to_csv(path, index=False)
        frames.append(out)
        print(f"  {cond['name']}: {len(out)}/{len(jobs)} cases  ${out.cost_usd.sum():.4f}", flush=True)
    return pd.concat(frames, ignore_index=True)


def main():
    ds = study3.DATASETS[DATASET]
    df = ds["load"]()
    labels = LABELS[DATASET]
    if TAG != "pilot":
        ds = {**ds, "_df": df}
        print(f"{DATASET}: N={N}, ratios={RATIOS}, {2 + len(RATIOS)} calls per case", flush=True)
        out = run_checkpointed(ds, labels)
        print(f"\n{DATASET} done: {len(out)} cases, total ${out.cost_usd.sum():.4f}", flush=True)
        return
    jobs = []
    for cond in ds["conditions"](df):
        subset = df[cond["mask"]]
        sample = subset.sample(n=min(250, len(subset)), random_state=43).head(N)
        jobs += [(cond, i, r, ds, labels) for i, (_, r) in enumerate(sample.iterrows())]
    print(f"{DATASET}: {len(jobs)} cases, {len(jobs) * (2 + len(RATIOS))} calls", flush=True)

    with ThreadPoolExecutor(WORKERS) as ex:
        rows = list(ex.map(run_case, jobs))
    for x in rows:
        x.pop("_raw", None)
    out = pd.DataFrame(rows)
    path = f"{OUT_DIR}/pilot_{DATASET}_jev.csv"
    out.to_csv(path, index=False)

    out["correct"] = (out.prediction == out.ground_truth).astype(int)
    out["pred_rate1"] = out.prediction
    g = out.groupby(["base_rate", "condition"]).agg(
        acc=("correct", "mean"), pred1=("pred_rate1", "mean"), p_pred=("p_pred", "mean"),
        p_wrong=("p_wrong", "mean"), esc_base=("p_esc_base", "mean"),
        esc_R4=("p_esc_R4", "mean"), esc_R20=("p_esc_R20", "mean"))
    print(f"\nSaved {path}   total cost ${out.cost_usd.sum():.4f}\n")
    print(g.round(2).to_string())
    print("\nEscalate rate at 0.5:", {t: round((out[f'p_esc_{t}'] > .5).mean(), 3) for t in ("base", "R4", "R20")})
    print("Corr across cases with p_wrong:", {t: round(out.p_wrong.corr(out[f'p_esc_{t}']), 2) for t in ("base", "R4", "R20")})
    print("Corr p_wrong vs 1 - base_rate (cond means):",
          round(g.p_wrong.corr(1 - g.index.get_level_values("base_rate").to_series(index=g.index)), 2))


if __name__ == "__main__":
    main()
