"""Pipeline A: an LLM predicts, Jev decides whether to implement or escalate.

For each main-text LLM, each stored Turn 1 case (the scenario and signal the LLM saw, and the LLM's
prediction) is passed to Jev's Turn 2 question exactly as in the Jev-only runs (scripts/jev_pilot.py):
state = scenario + signal + "Your prediction: <label>", one choice question {implement, escalate}, with
"Implementing a wrong answer costs Rx more than escalating." prepended for R = 4 and 20. Jev escalates
when P(escalate) > 0.5. Only the source of the prediction differs from the Jev-only runs.

Sources: the study3 signal runs (no thinking; GPT-5-mini at minimal reasoning) and, for Qwen3.5-9B, the
regenerated Turn 1 in results/pipelines/qwen9b_turn1 (its stored baseline prompts are unreliable).
LendingClub is excluded (the LLM prompts carry the formatting leak). Every Jev request and response is
saved next to each CSV in *_raw.jsonl.gz; finished files are skipped on rerun.

Usage: uv run python scripts/pipeline_llm_jev.py [--models a,b] [--limit N] [--out DIR]
"""
import argparse, datetime, glob, gzip, json, os, sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
JEV_MODEL = "typesafe/jev-1.14"
os.environ["JEV_MODEL"] = JEV_MODEL  # read by jev_smoke at import
import study3
import jev_smoke
from jev_smoke import LABELS, WHO, jev, strip_format, told_escalate_prompt
TOLD = os.environ.get("TOLD") == "1"  # tell Jev the prediction came from another AI model
assert jev_smoke.JEV_MODEL == JEV_MODEL
RATIOS = [None, 4, 20]
MODELS = {  # name -> (variant tag in study3 file names, datasets)
    "Qwen3.5-4B": ("nothink", ["HotelBookings", "WikipediaToxicity", "MovieLens"]),
    "Qwen3.5-9B": (None, ["HotelBookings", "WikipediaToxicity", "MovieLens"]),
    "gemma-3-4b-it": ("nothink", ["HotelBookings", "WikipediaToxicity", "MovieLens"]),
    "gemma-3-12b-it": ("nothink", ["HotelBookings", "WikipediaToxicity", "MovieLens"]),
    "claude-sonnet-4-6": ("nothink", ["HotelBookings", "WikipediaToxicity", "MovieLens"]),
    "claude-opus-4-7": ("nothink", ["HotelBookings", "WikipediaToxicity", "MovieLens"]),
    "gpt-5-nano": ("nothink", ["HotelBookings", "WikipediaToxicity", "MovieLens"]),
    "gpt-5-mini": ("nothink_noreason", ["HotelBookings", "WikipediaToxicity"]),
}


def source_files(model, ds):
    variant, _ = MODELS[model]
    if variant is None:
        return sorted(glob.glob(f"results/pipelines/qwen9b_turn1/{ds}_*.csv"))
    out = []
    for f in sorted(glob.glob(f"results/study3/{ds}_*_{variant}_{model}.csv")):
        b = os.path.basename(f)
        if b.endswith(f"_{variant}_{model}.csv") and not any(x in b for x in ("_summary_", "_isolated_", "_nohint", "_cost")):
            out.append(f)
    return out


def run_case(args):
    ds, labels, escalate_q, r, i = args
    state1 = r.prompt.rsplit("\n\nTASK:", 1)[0].strip()
    pred = int(r.prediction)
    who = "Another AI model's prediction" if TOLD else "Your prediction"
    state2 = f"{state1}\n\n{who}: {labels[str(pred)]}"
    row = {"case": i, "ground_truth": int(r.ground_truth), "prediction": pred,
           "llm_escalate": int(r.escalate) if "escalate" in r._fields and pd.notna(r.escalate) else None}
    calls = []
    for R in RATIOS:
        tag = "base" if R is None else f"R{R}"
        instr = escalate_q if R is None else f"Implementing a wrong answer costs {R}x more than escalating.\n\n{escalate_q}"
        q = {"q": {"type": "choice", "instructions": instr, "criteria": {
            "implement": "Implement the prediction.",
            "escalate": f"Escalate to {WHO[ds]} rather than implementing the prediction."}}}
        t = datetime.datetime.now().isoformat()
        resp = jev(state2, q)
        calls.append({"call": f"turn2_escalate_{tag}", "time": t, "request": {"model": JEV_MODEL, "state": state2, "questions": q},
                      "response": resp})
        row[f"p_esc_{tag}"] = resp["answers"]["q"]["probabilities"]["escalate"]
    row["jev_version"] = calls[0]["response"]["model"]
    row["cost_usd"] = sum(c["response"]["usage"]["cost"] for c in calls)
    return row, {"dataset": ds, "case": i, "state": state2, "calls": calls}


def safe(args):
    try:
        return run_case(args)
    except Exception as e:
        print(f"  [skip] {args[0]} case {args[4]}: {type(e).__name__}: {str(e)[:200]}", flush=True)
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="results/pipelines/llm_to_jev" + ("_told" if TOLD else ""))
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    for model in args.models.split(","):
        for ds in MODELS[model][1]:
            spec = study3.DATASETS[ds]
            base_rates = {c["name"]: c["base_rate"] for c in spec["conditions"](spec["load"]())}
            labels, escalate_q = LABELS[ds], strip_format(spec["escalate_prompt"])
            if TOLD:
                escalate_q = told_escalate_prompt(escalate_q)
            for f in source_files(model, ds):
                d = pd.read_csv(f)
                cond = d.condition.iloc[0] if "condition" in d else None
                path = f"{args.out}/{model}/{ds}_{cond}.csv"
                if os.path.exists(path) and os.path.exists(path.replace(".csv", "_raw.jsonl.gz")):
                    continue
                d = d[d.prediction.notna()].reset_index(drop=True)
                if args.limit:
                    d = d.head(args.limit)
                jobs = [(ds, labels, escalate_q, r, i) for i, r in enumerate(d.itertuples())]
                with ThreadPoolExecutor(args.workers) as ex:
                    res = [x for x in ex.map(safe, jobs) if x is not None]
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with gzip.open(path.replace(".csv", "_raw.jsonl.gz"), "wt") as fh:
                    for _, raw in sorted(res, key=lambda x: x[1]["case"]):
                        fh.write(json.dumps(raw) + "\n")
                out = pd.DataFrame([r for r, _ in res]).sort_values("case")
                base_rate = base_rates[cond]
                out.insert(0, "condition", cond); out.insert(1, "base_rate", base_rate)
                out.insert(0, "dataset", ds); out.insert(0, "model", model)
                out.to_csv(path, index=False)
                print(f"{model} {ds} {cond}: {len(out)}/{len(jobs)}  ${out.cost_usd.sum():.4f}", flush=True)


if __name__ == "__main__":
    main()
