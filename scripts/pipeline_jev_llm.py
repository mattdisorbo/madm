"""Pipeline B: Jev predicts, an LLM decides whether to implement or escalate (mirror of pipeline_llm_jev.py).

For each case of the Jev 1.14 signal run (results/decision_models/jev-1.14/full_logged), the LLM receives
the study3 two-turn conversation with Jev's prediction in its own Turn 1 slot: user = scenario + signal +
study3 predict prompt (rebuilt from Jev's logged Turn 1 state), assistant = "PREDICTION: <Jev's label>",
user = study3 escalate prompt (no cost statement). The answer is parsed with study3's rule. Only the source
of the prediction differs from the LLM's own study3 run. HotelBookings, WikipediaToxicity, MovieLens
(GPT-5-mini: no MovieLens, as in its main results); LendingClub excluded.

Model, provider and reasoning settings come from study3.py's environment variables (MODEL, PROVIDER,
OPENROUTER_PROVIDER, NOREASONING). Every request and response is saved to *_raw.jsonl.gz.
Usage: <env> MODEL_OUTPUT_NAME=gemma-3-4b-it uv run python scripts/pipeline_jev_llm.py [--limit N]
"""
import argparse, glob, gzip, json, os, sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
import study3 as s
from jev_smoke import LABELS, told_escalate_prompt
TOLD = os.environ.get("TOLD") == "1"  # tell the LLM the prediction came from another AI model
OWN1 = os.environ.get("OWN1") == "1"  # same single-message layout as TOLD, but the prediction is called "your prediction"
assert not (TOLD and OWN1)

JEV = "results/decision_models/jev-1.14/full_logged"
NAME = os.environ["MODEL_OUTPUT_NAME"]
DATASETS = ["HotelBookings", "WikipediaToxicity"] + ([] if NAME == "gpt-5-mini" else ["MovieLens"])
assert not s.THINKING and not s.NOHINT and not s.COST_RATIO


def run_case(args):
    ds, spec, state1, r = args
    if TOLD:  # one user turn: scenario, the other model's prediction, then the rewritten escalation prompt
        msgs = [{"role": "user", "content": f"{state1}\n\nAnother AI model's prediction: {LABELS[ds][str(int(r.prediction))]}\n\n"
                 f"{told_escalate_prompt(spec['escalate_prompt'])}"}]
    elif OWN1:  # identical to TOLD except the attribution words
        msgs = [{"role": "user", "content": f"{state1}\n\nYour prediction: {LABELS[ds][str(int(r.prediction))]}\n\n"
                 f"{spec['escalate_prompt']}"}]
    else:
        prompt = f"{state1}\n\n{spec['predict_prompt']}"
        msgs = [{"role": "user", "content": prompt},
                {"role": "assistant", "content": f"PREDICTION: {int(r.prediction)}"},
                {"role": "user", "content": spec["escalate_prompt"]}]
    s._raw_log.calls = []
    try:
        text, _ = s.llm(msgs, max_tokens=512)
        esc = s.parse_escalation_cot(text)
    except Exception as e:
        text, esc = f"[ERROR] {type(e).__name__}: {e}", None
    raw = {"dataset": ds, "condition": r.condition, "case": int(r.case), "model": s.MODEL, "provider": s.PROVIDER,
           "openrouter_provider": s.OPENROUTER_PROVIDER, "noreasoning": s.NOREASONING, "messages": msgs,
           "calls": s._raw_log.calls}
    s._raw_log.calls = None
    return {"model": NAME, "dataset": ds, "condition": r.condition, "base_rate": r.base_rate, "case": int(r.case),
            "ground_truth": int(r.ground_truth), "prediction": int(r.prediction), "jev_escalate_base": int(r.p_esc_base > 0.5),
            "escalate": esc, "esc_reasoning": text}, raw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="results/pipelines/jev_to_llm" + ("_told" if TOLD else "_own1" if OWN1 else ""))
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    for ds in DATASETS:
        spec = s.DATASETS[ds]
        for f in sorted(glob.glob(f"{JEV}/{ds}_*_jev.csv")):
            d = pd.read_csv(f)
            cond = d.condition.iloc[0]
            path = f"{args.out}/{NAME}/{ds}_{cond}.csv"
            if os.path.exists(path) and os.path.exists(path.replace(".csv", "_raw.jsonl.gz")):
                continue
            states = {json.loads(l)["case"]: json.loads(l)["states"]["turn1"] for l in gzip.open(f.replace(".csv", "_raw.jsonl.gz"), "rt")}
            if args.limit:
                d = d.head(args.limit)
            jobs = [(ds, spec, states[int(r.case)], r) for r in d.itertuples()]
            with ThreadPoolExecutor(args.workers) as ex:
                res = list(ex.map(run_case, jobs))
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with gzip.open(path.replace(".csv", "_raw.jsonl.gz"), "wt") as fh:
                for _, raw in res:
                    fh.write(json.dumps(raw, default=str) + "\n")
            out = pd.DataFrame([r for r, _ in res])
            out.to_csv(path, index=False)
            print(f"{NAME} {ds} {cond}: {out.escalate.notna().sum()}/{len(out)} parsed", flush=True)


if __name__ == "__main__":
    main()
