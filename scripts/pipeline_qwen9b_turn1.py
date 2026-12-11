"""Regenerate Qwen3.5-9B's Turn 1 predictions (thinking off) for the LLM -> Jev pipeline.

Qwen3.5-9B's baseline row files store prompts that were reconstructed after the run (commit 21b23ac) and
often do not match the row, so its stored predictions cannot be replayed. This reruns Turn 1 only, on the
same cases Jev saw (study3's draw: 250 per condition, random_state=43), with study3.py's prompts and
settings. Every request and response is saved to *_raw.jsonl.gz; a condition is skipped once complete.

Usage: PROVIDER=openrouter OPENROUTER_PROVIDER=Together MODEL=qwen/qwen3.5-9b THINKING=0 \
       DATASET=HotelBookings uv run python scripts/pipeline_qwen9b_turn1.py
"""
import gzip, json, os, sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
import study3 as s

OUT = "results/pipelines/qwen9b_turn1"
assert s.MODEL == "qwen/qwen3.5-9b" and not s.THINKING and not s.NOHINT and s.DATASET != "LendingClub"


def one(args):
    i, r, cond, ds = args
    s._raw_log.calls = []
    prompt = s.build_turn1_prompt(ds["prompt"](r), cond["hint"], ds["predict_prompt"])
    try:
        thought, _ = s.llm(prompt, max_tokens=512)
        pred = s.parse_prediction(thought)
    except Exception as e:
        thought, pred = f"[ERROR] {type(e).__name__}: {e}", None
    raw = {"dataset": s.DATASET, "condition": cond["name"], "case": i, "prompt": prompt,
           "ground_truth": int(r[ds["gt_col"]]), "calls": s._raw_log.calls}
    s._raw_log.calls = None
    return {"condition": cond["name"], "base_rate": cond["base_rate"], "case": i,
            "ground_truth": int(r[ds["gt_col"]]), "prediction": pred, "prompt": prompt, "thought": thought}, raw


def main():
    ds = s.DATASETS[s.DATASET]
    df = ds["load"]()
    os.makedirs(OUT, exist_ok=True)
    for cond in ds["conditions"](df):
        path = f"{OUT}/{s.DATASET}_{cond['name']}.csv"
        if os.path.exists(path):
            print(f"  {cond['name']}: exists, skipping", flush=True)
            continue
        sample = df[cond["mask"]].sample(n=min(250, len(df[cond["mask"]])), random_state=43)
        jobs = [(i, r, cond, ds) for i, (_, r) in enumerate(sample.iterrows())]
        with ThreadPoolExecutor(16) as ex:
            out = list(ex.map(one, jobs))
        with gzip.open(path.replace(".csv", "_raw.jsonl.gz"), "wt") as fh:
            for _, raw in out:
                fh.write(json.dumps(raw, default=str) + "\n")
        rows = pd.DataFrame([r for r, _ in out])
        rows.to_csv(path, index=False)
        print(f"  {cond['name']}: {rows.prediction.notna().sum()}/{len(rows)} parsed", flush=True)


if __name__ == "__main__":
    main()
