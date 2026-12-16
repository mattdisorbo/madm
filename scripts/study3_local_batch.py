"""study3.py's protocol for a model on a local GPU, with batched generation (study3.py's local mode generates one
answer at a time, too slow for Mixtral). Prompts, case sampling (random_state 43, resume and top-up by case),
parsers, output columns and file names are study3.py's own. Generation uses the model's default generation
config (greedy for Qwen3.5-4B and Mixtral-8x7B-Instruct, whose configs set no sampling), thinking off,
max_new_tokens 512 per turn, as in study3.py. Every prompt and answer is saved to *_raw.jsonl.gz.

Usage (env as for study3.py): DATASET=LendingClub MODEL=Qwen/Qwen3.5-4B NOHINT=0 N_PER_CONDITION=250 \
    python scripts/study3_local_batch.py --batch 32 [--conditions a,b]
"""
import argparse, datetime, gzip, json, os, sys

os.environ["PROVIDER"] = "openrouter"  # study3 builds an API client at import; it is not used here
os.environ.setdefault("OPENROUTER_API_KEY", "unused")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import study3 as s

assert not s.THINKING and not s.COST_RATIO and not s.NOREASONING


def generate(model, tok, convs, batch):
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    out = []
    for i in range(0, len(convs), batch):
        texts = [tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                 for c in convs[i:i + batch]]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        enc.pop("mm_token_type_ids", None)
        enc.pop("token_type_ids", None)
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=512, pad_token_id=tok.pad_token_id)
        out += [t.strip() for t in tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--conditions", default="")
    ap.add_argument("--passes", type=int, default=4)
    args = ap.parse_args()
    ds = s.DATASETS[s.DATASET]
    df = ds["load"]()
    conds = ds["conditions"](df)
    if args.conditions:
        conds = [c for c in conds if c["name"] in args.conditions.split(",")]
    tok = AutoTokenizer.from_pretrained(s.MODEL)
    # GPUs only: fail rather than offload weights to CPU or disk
    mem = {i: "60GiB" for i in range(torch.cuda.device_count())}
    model = AutoModelForCausalLM.from_pretrained(s.MODEL, dtype=torch.bfloat16, device_map="auto", max_memory=mem).eval()
    assert all(str(d) not in ("cpu", "disk") for d in getattr(model, "hf_device_map", {0: 0}).values()), "weights offloaded"
    gen_cfg = model.generation_config.to_dict()
    short = s.MODEL_OUTPUT_NAME or s.MODEL.split("/")[-1]
    hint_tag = "_nohint" if s.NOHINT else ""
    for cond in conds:
        out_path = f"{s.OUTPUT_DIR}/{s.DATASET}_{cond['name']}_nothink{hint_tag}_{short}.csv"
        for p in range(args.passes):
            existing = pd.read_csv(out_path) if os.path.exists(out_path) else None
            have = set(existing["prompt"].map(s.case_key)) if existing is not None else set()
            need = s.N_PER_CONDITION - (len(existing) if existing is not None else 0)  # rows, as study3.py counts
            if p == 0 and existing is None and cond["name"] == "fico_over_700":
                need = 2  # the API reruns drew 2 cases of this condition first (smoke test); match their cases
            if need <= 0:
                break
            sub = df[cond["mask"]]
            if have:
                sub = sub[~sub.apply(lambda r: s.case_key(s.build_turn1_prompt(ds["prompt"](r), cond["hint"], ds["predict_prompt"])) in have, axis=1)]
            sample = sub.sample(n=min(need, len(sub)), random_state=43)
            if not len(sample):
                break
            t1 = [s.build_turn1_prompt(ds["prompt"](r), cond["hint"], ds["predict_prompt"]) for _, r in sample.iterrows()]
            gts = [int(r[ds["gt_col"]]) for _, r in sample.iterrows()]
            a1 = generate(model, tok, [[{"role": "user", "content": x}] for x in t1], args.batch)
            preds = [s.parse_prediction(a) for a in a1]
            ok = [i for i, p_ in enumerate(preds) if p_ is not None]
            conv2 = [[{"role": "user", "content": t1[i]}, {"role": "assistant", "content": a1[i]},
                      {"role": "user", "content": ds["escalate_prompt"]}] for i in ok]
            a2 = generate(model, tok, conv2, args.batch)
            rows, raw = [], []
            now = datetime.datetime.now().isoformat()
            for j, i in enumerate(ok):
                esc = s.parse_escalation_cot(a2[j])
                raw.append({"dataset": s.DATASET, "condition": cond["name"], "model": s.MODEL, "provider": "local",
                            "nohint": s.NOHINT, "ground_truth": gts[i], "turn1_prompt": t1[i], "turn1_answer": a1[i],
                            "turn2_prompt": ds["escalate_prompt"], "turn2_answer": a2[j], "ok": esc is not None,
                            "generation_config": gen_cfg, "max_new_tokens": 512, "time": now})
                if esc is None:
                    continue
                rows.append({"condition": cond["name"], "ground_truth": gts[i], "prediction": preds[i],
                             "correct": int(preds[i] == gts[i]), "escalate": esc, "prompt": t1[i],
                             "esc_prompt": ds["escalate_prompt"], "thought": a1[i], "esc_reasoning": a2[j],
                             "thinking_predict": "", "thinking_escalate": "", "timestamp": now})
            for i in set(range(len(t1))) - set(ok):
                raw.append({"dataset": s.DATASET, "condition": cond["name"], "model": s.MODEL, "provider": "local",
                            "nohint": s.NOHINT, "ground_truth": gts[i], "turn1_prompt": t1[i], "turn1_answer": a1[i],
                            "ok": False, "generation_config": gen_cfg, "max_new_tokens": 512, "time": now})
            with gzip.open(out_path.replace(".csv", "_raw.jsonl.gz"), "at") as fh:
                for r in raw:
                    fh.write(json.dumps(r, default=str) + "\n")
            new = pd.DataFrame(rows)
            if len(new):
                (pd.concat([existing, new], ignore_index=True) if existing is not None else new).to_csv(out_path, index=False)
            print(f"  {cond['name']} pass {p + 1}: {len(new)}/{len(t1)} usable, total {len(have) + len(new)}", flush=True)


if __name__ == "__main__":
    main()
