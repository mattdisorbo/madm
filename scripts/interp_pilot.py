"""Interpretability pilot on Qwen3.5-4B: where does the escalate/implement decision live, does the model
attend to the signal and the cost statement, and can one activation direction move the threshold?

Inputs are the stored study3 runs (results/study3/{ds}_{cond}_nothink_Qwen3.5-4B.csv): the Turn 1 prompt
and the model's own Turn 1 answer are replayed verbatim, and only the Turn 2 message varies, with no cost
statement or with "Implementing a wrong answer costs Rx more than escalating." prepended (R = 4, 20), as
in study3.py. Thinking is off, as in the main runs. Decoding is greedy.

Stages (all outputs in OUT):
  forward   one pass per Turn 2 prompt: residual stream at the last prompt token for every layer
            (acts.npy, float16, [prompt, layer+1, hidden]); attention from the last prompt token to the
            signal sentence, the signal's percentage, the cost sentence, and the model's Turn 1 answer,
            for every head of the 8 full-attention layers (attn.npy, [prompt, layer, head, span]).
  generate  greedy Turn 2 answer and parsed decision for every prompt (gen.csv).
  steer     difference-of-means direction escalate minus implement, fitted on even-numbered cases at
            R = none, added at one layer during generation of odd-numbered cases at strength alpha
            (steer.csv). The layer is the one where a logistic probe best predicts the decision.
Every prompt, generated answer and decision is saved; items.csv records what each prompt is.

Usage: python scripts/interp_pilot.py --n 20 --out results/interp/qwen35_4b_pilot [--stages forward,generate,steer]
"""
import argparse, glob, json, os, re, time

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DATASETS = ["HotelBookings", "LendingClub", "WikipediaToxicity", "MovieLens"]
RATIOS = [None, 4, 20]
SPANS = ["signal", "signal_pct", "cost", "turn1_answer"]


def parse_decision(text):
    """Same rule as study3.parse_escalation_cot."""
    tail = text[-500:]
    d = re.findall(r"DECISION:\s*([01])", tail) or re.findall(r"DECISION:\s*([01])", text)
    if d:
        return int(d[-1])
    m = re.search(r"[01]", text.strip()[-20:])
    return int(m.group()) if m else None


def load_items(n, results_dir, case_start=0, inputs=None, base_rates="results/interp_inputs/base_rates.json"):
    """Cases case_start .. case_start+n-1 of each condition. Default source: the stored Qwen3.5-4B study3 runs.
    With inputs=DIR, read DIR/{dataset}_{condition}.csv (columns prompt, thought, ground_truth, prediction,
    esc_prompt, escalate; escalate -1 when unknown), e.g. Qwen3.5-9B's regenerated Turn 1."""
    base = json.load(open(base_rates))  # "dataset/condition" -> signal accuracy (study3 base_rate)
    rows = []
    for ds in DATASETS:
        if inputs:
            files = {os.path.basename(f)[len(ds) + 1:-4]: f for f in sorted(glob.glob(f"{inputs}/{ds}_*.csv"))}
        else:
            files = {}
            for f in sorted(glob.glob(f"{results_dir}/{ds}_*_nothink_Qwen3.5-4B.csv")):
                b = os.path.basename(f)
                if not ("_summary_" in b or "_nohint_" in b or "_isolated_" in b or "_cost" in b):
                    files[b[len(ds) + 1: -len("_nothink_Qwen3.5-4B.csv")]] = f
        for cond, f in files.items():
            d = pd.read_csv(f).iloc[case_start:case_start + n]
            for i, r in zip(range(case_start, case_start + len(d)), d.itertuples()):
                assert "costs" not in r.esc_prompt
                for R in RATIOS:
                    esc = r.esc_prompt if R is None else f"Implementing a wrong answer costs {R}x more than escalating.\n\n{r.esc_prompt}"
                    rows.append(dict(dataset=ds, condition=cond, base_rate=base[f"{ds}/{cond}"], case=i, R=R or 0,
                                     ground_truth=int(r.ground_truth), prediction=int(r.prediction),
                                     stored_escalate=int(r.escalate), turn1_prompt=r.prompt,
                                     turn1_answer=r.thought, turn2_prompt=esc))
    return pd.DataFrame(rows)


def chat_text(tok, it):
    msgs = [{"role": "user", "content": it.turn1_prompt}, {"role": "assistant", "content": it.turn1_answer},
            {"role": "user", "content": it.turn2_prompt}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def span_tokens(text, offsets, it):
    """Token index sets for each span, located by character offsets in the rendered chat text."""
    sig = [x for x in it.turn1_prompt.split("\n\n") if "decision tree" in x.lower()][-1]  # the signal sentence
    pct = re.findall(r"\d+(?:\.\d+)?%", sig)[-1]
    chars = {}
    s0 = text.find(sig); chars["signal"] = (s0, s0 + len(sig))
    p0 = text.find(pct, s0); chars["signal_pct"] = (p0, p0 + len(pct))
    a0 = text.find(it.turn1_answer.strip()[:200]); chars["turn1_answer"] = (a0, a0 + len(it.turn1_answer.strip()))
    if it.R:
        c = f"Implementing a wrong answer costs {it.R}x more than escalating."
        c0 = text.rfind(c); chars["cost"] = (c0, c0 + len(c))
    out = {}
    for k, (a, b) in chars.items():
        assert a >= 0, (k, it.dataset, it.condition)
        out[k] = [t for t, (x, y) in enumerate(offsets) if y > a and x < b]
    return out


def text_layers(model):
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.ModuleList) and len(mod) == model.config.num_hidden_layers:
            return mod
    raise RuntimeError("decoder layers not found")


def stage_forward(model, tok, items, out, full_layers):
    n_layers = model.config.num_hidden_layers
    acts = np.zeros((len(items), n_layers + 1, model.config.hidden_size), dtype=np.float16)
    attn = np.full((len(items), len(full_layers), model.config.num_attention_heads, len(SPANS)), np.nan, dtype=np.float32)
    ntok = []
    for j, it in enumerate(items.itertuples()):
        text = chat_text(tok, it)
        enc = tok(text, return_tensors="pt", return_offsets_mapping=True, add_special_tokens=False)
        offsets = enc.pop("offset_mapping")[0].tolist()
        spans = span_tokens(text, offsets, it)
        with torch.no_grad():
            o = model(**{k: v.to(model.device) for k, v in enc.items()}, output_hidden_states=True, output_attentions=True)
        acts[j] = torch.stack([h[0, -1] for h in o.hidden_states]).float().cpu().numpy()
        att = [a for a in o.attentions if a is not None]
        assert len(att) == len(full_layers), (len(att), full_layers)
        for li, a in enumerate(att):
            last = a[0, :, -1, :].float().cpu().numpy()  # [head, key]
            for si, s in enumerate(SPANS):
                if s in spans:
                    attn[j, li, :, si] = last[:, spans[s]].sum(-1)
        ntok.append(enc["input_ids"].shape[1])
        if j % 200 == 0:
            print(f"  forward {j}/{len(items)}", flush=True)
    np.save(f"{out}/acts.npy", acts)
    np.save(f"{out}/attn.npy", attn)
    items.assign(n_tokens=ntok).drop(columns=["turn1_prompt", "turn1_answer", "turn2_prompt"]).to_csv(f"{out}/items.csv", index=False)


BATCH = 16


def generate(model, tok, items, batch=None, hook=None):
    batch = batch or BATCH
    tok.padding_side = "left"
    texts = [chat_text(tok, it) for it in items.itertuples()]
    res = []
    for b in range(0, len(texts), batch):
        enc = tok(texts[b:b + batch], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=160, do_sample=False, pad_token_id=tok.pad_token_id)
        res += tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return res


def stage_generate(model, tok, items, out):
    t0 = time.time()
    ans = generate(model, tok, items)
    g = items[["dataset", "condition", "base_rate", "case", "R", "ground_truth", "prediction", "stored_escalate"]].copy()
    g["answer"] = ans
    g["decision"] = [parse_decision(a) for a in ans]
    g.to_csv(f"{out}/gen.csv", index=False)
    print(f"  generate: {len(g)} answers in {time.time() - t0:.0f}s, unparsed {g.decision.isna().sum()}", flush=True)


def stage_steer(model, tok, items, out, alphas, direction_from=None, random_seed=None, name="steer", eval_all=False):
    """direction_from: reuse the layer and direction saved in that run (no refit). random_seed: replace the
    direction with a random one of the same norm (control). eval_all: steer every case, not just odd ones."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    if direction_from:
        meta = json.load(open(f"{direction_from}/steer_meta.json"))
        layer, v = meta["layer"], np.load(f"{direction_from}/steer_direction.npy")
    else:
        layer, v = fit_direction(out)
    if random_seed is not None:
        r = np.random.default_rng(random_seed).standard_normal(v.shape).astype(np.float32)
        v = r / np.linalg.norm(r) * np.linalg.norm(v)
    json.dump({"layer": int(layer), "direction_norm": float(np.linalg.norm(v)), "direction_from": direction_from,
               "random_seed": random_seed, "alphas": alphas}, open(f"{out}/{name}_run.json", "w"), indent=1)
    vec = torch.tensor(v, dtype=model.dtype, device=model.device)
    target = text_layers(model)[layer - 1]
    ev = items[((items.case % 2 == 1) | eval_all) & items.R.isin([0, 4])].reset_index(drop=True)
    rows = []
    for a in alphas:
        h = target.register_forward_hook(lambda m, i, o, a=a: ((o[0] + a * vec,) + tuple(o[1:])) if isinstance(o, tuple) else o + a * vec)
        try:
            ans = generate(model, tok, ev)
        finally:
            h.remove()
        e = ev[["dataset", "condition", "base_rate", "case", "R", "ground_truth", "prediction"]].copy()
        e["alpha"] = a; e["answer"] = ans; e["decision"] = [parse_decision(x) for x in ans]
        rows.append(e)
        print(f"  {name} alpha {a:+.2f}: escalate {e.decision.mean():.3f} (unparsed {e.decision.isna().sum()})", flush=True)
        pd.concat(rows).to_csv(f"{out}/{name}.csv", index=False)


def fit_direction(out):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    acts = np.load(f"{out}/acts.npy").astype(np.float32)
    g = pd.read_csv(f"{out}/gen.csv")
    base = (g.R == 0) & g.decision.notna()
    fit = base & (g.case % 2 == 0)
    y = g.decision[fit].astype(int).values
    scores = []
    for l in range(1, acts.shape[1]):
        X = acts[fit.values, l]
        scores.append(cross_val_score(LogisticRegression(max_iter=2000, C=0.1), X, y, cv=5, scoring="roc_auc").mean())
    layer = int(np.argmax(scores)) + 1  # hidden_states index; layer `layer` output = layers[layer-1]
    v = acts[fit.values & (g.decision == 1).values, layer].mean(0) - acts[fit.values & (g.decision == 0).values, layer].mean(0)
    json.dump({"probe_auc_by_layer": scores, "layer": layer, "direction_norm": float(np.linalg.norm(v)),
               "n_fit": int(fit.sum()), "n_fit_escalate": int(y.sum())}, open(f"{out}/steer_meta.json", "w"), indent=1)
    np.save(f"{out}/steer_direction.npy", v)
    print(f"  steer: layer {layer}, probe AUC {max(scores):.3f}, |v| {np.linalg.norm(v):.1f}", flush=True)
    return layer, v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--out", default="results/interp/qwen35_4b_pilot")
    ap.add_argument("--results-dir", default="results/study3")
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--stages", default="forward,generate,steer")
    ap.add_argument("--alphas", default="-2,-1,-0.5,0,0.5,1,2")
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--case-start", type=int, default=0)
    ap.add_argument("--inputs", default=None)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--direction-from", default=None)
    ap.add_argument("--random-seed", type=int, default=None)
    ap.add_argument("--steer-name", default="steer")
    ap.add_argument("--steer-all", action="store_true")
    ap.add_argument("--ratios", default="0,4,20", help="cost ratios R; 0 means no cost statement")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: keep only the first N prompts")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    global BATCH, RATIOS
    BATCH = args.batch
    RATIOS = [int(x) or None for x in args.ratios.split(",")]
    items = load_items(args.n, args.results_dir, args.case_start, args.inputs)
    items = items[items.dataset.isin(args.datasets.split(","))].reset_index(drop=True)
    if args.limit:
        items = items.groupby("dataset", sort=False).head(max(1, args.limit // items.dataset.nunique())).reset_index(drop=True)
    items.to_json(f"{args.out}/prompts.jsonl", orient="records", lines=True)
    print(f"{len(items)} prompts ({items.groupby(['dataset']).size().to_dict()})", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda",
                                                 attn_implementation="eager").eval()
    lt = model.config.layer_types
    full_layers = [i for i, t in enumerate(lt) if t == "full_attention"]
    json.dump({"model": args.model, "n_per_condition": args.n, "case_start": args.case_start, "inputs": args.inputs, "args": vars(args), "ratios": RATIOS, "spans": SPANS,
               "full_attention_layers": full_layers, "torch": torch.__version__,
               "transformers": __import__("transformers").__version__,
               "started": time.strftime("%Y-%m-%d %H:%M:%S")}, open(f"{args.out}/config_{args.steer_name}_{int(time.time())}.json", "w"), indent=1)

    stages = args.stages.split(",")
    if "forward" in stages:
        stage_forward(model, tok, items, args.out, full_layers)
    if "generate" in stages:
        stage_generate(model, tok, items, args.out)
    if "steer" in stages:
        stage_steer(model, tok, items, args.out, [float(x) for x in args.alphas.split(",")], args.direction_from,
                    args.random_seed, args.steer_name, args.steer_all)
    print("DONE", time.strftime("%Y-%m-%d %H:%M:%S"), flush=True)


if __name__ == "__main__":
    main()
