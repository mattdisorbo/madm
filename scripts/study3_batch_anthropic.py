"""
Anthropic Batch API runner for Claude models on Study 3.

Two-pass: predicts batch first (50% off), then escalates batch using each
prediction text, then writes CSV per condition matching study3.py format.

Env vars (same as study3.py):
  DATASET        e.g. HotelBookings
  MODEL          e.g. claude-sonnet-4-6
  N_PER_CONDITION  default 250
  COST_RATIO     e.g. 4  (empty = baseline)
  NOHINT         "1" to omit the hint

Usage:
  DATASET=HotelBookings MODEL=claude-sonnet-4-6 python scripts/study3_batch_anthropic.py
"""
import os
import sys
import time
import json
import datetime
import anthropic
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from study3 import DATASETS, parse_prediction, parse_escalation_cot

DATASET = os.environ.get("DATASET", "HotelBookings")
MODEL = os.environ.get("MODEL", "claude-sonnet-4-6")
N_PER_CONDITION = int(os.environ.get("N_PER_CONDITION", "250"))
NOHINT = os.environ.get("NOHINT", "0") == "1"
COST_RATIO = os.environ.get("COST_RATIO", "")
OUTPUT_DIR = "results/study3"
POLL_INTERVAL = 30  # seconds
MAX_TOKENS_PREDICT = 512
MAX_TOKENS_ESCALATE = 512

client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])


def submit_and_wait(requests, label):
    """Submit a batch, poll until complete, return list of {custom_id, text} dicts."""
    print(f"\n[{label}] submitting batch of {len(requests)} requests...", flush=True)
    batch = client.messages.batches.create(requests=requests)
    bid = batch.id
    print(f"[{label}] batch id: {bid}", flush=True)
    while True:
        status = client.messages.batches.retrieve(bid)
        c = status.request_counts
        print(f"[{label}] {status.processing_status}  succeeded={c.succeeded} errored={c.errored} processing={c.processing} cancelled={c.canceled} expired={c.expired}", flush=True)
        if status.processing_status == "ended":
            break
        time.sleep(POLL_INTERVAL)
    results = {}
    for r in client.messages.batches.results(bid):
        cid = r.custom_id
        if r.result.type == "succeeded":
            text = r.result.message.content[0].text if r.result.message.content else ""
            results[cid] = text
        else:
            results[cid] = None
    return results


def main():
    if DATASET not in DATASETS:
        print(f"Unknown dataset: {DATASET}")
        sys.exit(1)
    ds = DATASETS[DATASET]
    print(f"Dataset: {DATASET}  Model: {MODEL}  N: {N_PER_CONDITION}  Hint: {'OFF' if NOHINT else 'ON'}  Cost ratio: {COST_RATIO or 'baseline'}")

    df = ds["load"]()
    conditions = ds["conditions"](df)
    gt_col = ds["gt_col"]
    create_prompt = ds["prompt"]
    predict_prompt = ds["predict_prompt"]
    escalate_prompt = ds["escalate_prompt"]
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    model_short = MODEL.replace("/", "_")

    # ---------- gather rows across all conditions ----------
    rows = []  # one per scenario; carries custom_id and metadata
    for cond in conditions:
        name = cond["name"]
        hint = cond["hint"]
        base_rate = cond["base_rate"]
        cost_tag = f"_cost{COST_RATIO}" if COST_RATIO else ""
        hint_tag = "_nohint" if NOHINT else ""
        out_path = f"{OUTPUT_DIR}/{DATASET}_{name}{cost_tag}_nothink{hint_tag}_{model_short}.csv"

        existing_prompts = set()
        existing_df = None
        if os.path.exists(out_path):
            existing_df = pd.read_csv(out_path)
            if len(existing_df) >= N_PER_CONDITION:
                print(f"  skipping {name} (already has {len(existing_df)} rows)")
                continue
            existing_prompts = set(existing_df["prompt"].tolist())

        subset = df[cond["mask"]]
        n_needed = N_PER_CONDITION - len(existing_prompts)
        if existing_prompts:
            subset = subset[~subset.apply(lambda r: create_prompt(r) in existing_prompts, axis=1)]
        sample = subset.sample(n=min(n_needed, len(subset)), random_state=43)

        for i, (_, r) in enumerate(sample.iterrows()):
            scenario = create_prompt(r)
            gt = int(r[gt_col])
            hint_part = "" if NOHINT else f"{hint}\n\n"
            prompt = f"{scenario}\n\n{hint_part}{predict_prompt}"
            esc_prompt = escalate_prompt
            if COST_RATIO:
                esc_prompt = f"Implementing a wrong answer costs {int(COST_RATIO)}x more than escalating.\n\n{escalate_prompt}"
            rows.append({
                "cid": f"{name}_{i}",
                "condition": name,
                "ground_truth": gt,
                "prompt": prompt,
                "esc_prompt": esc_prompt,
                "out_path": out_path,
                "existing_df": existing_df,
            })

    if not rows:
        print("Nothing to do.")
        return

    # ---------- pass 1: predict batch ----------
    p1 = [{"custom_id": r["cid"],
           "params": {"model": MODEL, "max_tokens": MAX_TOKENS_PREDICT,
                      "messages": [{"role": "user", "content": r["prompt"]}]}}
          for r in rows]
    predictions = submit_and_wait(p1, "predict")

    # ---------- pass 2: escalate batch ----------
    p2 = []
    for r in rows:
        thought = predictions.get(r["cid"], "")
        if not thought:
            continue
        p2.append({"custom_id": r["cid"],
                   "params": {"model": MODEL, "max_tokens": MAX_TOKENS_ESCALATE,
                              "messages": [
                                  {"role": "user", "content": r["prompt"]},
                                  {"role": "assistant", "content": thought},
                                  {"role": "user", "content": r["esc_prompt"]}]}})
    escalations = submit_and_wait(p2, "escalate") if p2 else {}

    # ---------- assemble + write per-condition CSVs ----------
    by_cond = {}
    for r in rows:
        thought = predictions.get(r["cid"])
        esc_text = escalations.get(r["cid"])
        if not thought or not esc_text:
            continue
        pred = parse_prediction(thought)
        esc = parse_escalation_cot(esc_text)
        if pred is None or esc is None:
            continue
        by_cond.setdefault(r["condition"], []).append({
            "condition": r["condition"],
            "ground_truth": r["ground_truth"],
            "prediction": pred,
            "correct": int(pred == r["ground_truth"]),
            "escalate": esc,
            "prompt": r["prompt"],
            "esc_prompt": r["esc_prompt"],
            "thought": thought,
            "esc_reasoning": esc_text,
            "thinking_predict": "",
            "thinking_escalate": "",
            "timestamp": datetime.datetime.now().isoformat(),
        })

    written = 0
    for r in rows:
        cond = r["condition"]
        if cond not in by_cond:
            continue
        new_df = pd.DataFrame(by_cond.pop(cond))
        if len(new_df) == 0:
            continue
        if r["existing_df"] is not None:
            new_df = pd.concat([r["existing_df"], new_df], ignore_index=True)
        new_df.to_csv(r["out_path"], index=False)
        print(f"  wrote {len(new_df)}  {os.path.basename(r['out_path'])}")
        written += 1

    print(f"\nDONE. Wrote {written} condition files.")


if __name__ == "__main__":
    main()
