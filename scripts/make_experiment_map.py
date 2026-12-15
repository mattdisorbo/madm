"""Write results/experiment_map.html: one diagram per experiment, with the exact prompt text and the run
counts read from the result files, for checking the experiments by eye.

Usage: uv run python scripts/make_experiment_map.py
"""
import glob, gzip, html, json, os, re

import pandas as pd

OUT = "results/experiment_map.html"
DS = {"HotelBookings": "Hotel", "LendingClub": "Lending", "WikipediaToxicity": "Toxicity", "MovieLens": "MovieLens",
      "MoralMachine": "Moral"}
e = html.escape

# ---------- run matrix from results/study3 ----------
rx = re.compile(r"^(?P<ds>" + "|".join(DS) + r")_(?P<cond>.+?)(?P<cost>_cost\d+)?_(?P<think>think|nothink)(?P<cost2>_cost\d+)?"
                r"(?P<nr>_noreason)?(?P<nh>_nohint)?_(?P<model>[^_].*)\.csv$")
rows = []
for f in sorted(os.listdir("results/study3")):
    if not f.endswith(".csv") or "summary" in f:
        continue
    iso = "_isolated" in f
    d = rx.match(f.replace("_isolated", "")).groupdict()
    cost = d["cost"] or d["cost2"]
    var = ("isolated " if iso else "") + ("no signal" if d["nh"] else "signal") + (" + cost" if cost else "") \
        + (" + thinking" if d["think"] == "think" else "") + (" (minimal reasoning)" if d["nr"] else "")
    rows.append(dict(model=d["model"], ds=d["ds"], var=var, cond=d["cond"],
                     n=len(pd.read_csv(f"results/study3/{f}", usecols=["escalate"]))))
M = pd.DataFrame(rows)
MODELS = ["Qwen3.5-4B", "Qwen3.5-9B", "gemma-3-4b-it", "gemma-3-12b-it", "claude-sonnet-4-6", "claude-opus-4-7",
          "gpt-5-nano", "gpt-5-mini", "Qwen3.5-397B-A17B", "Llama-4-Maverick-17B-128E-Instruct-FP8",
          "Llama-3.3-70B-Instruct-Turbo", "Mixtral-8x7B-Instruct-v0.1", "Mistral-Small-24B-Instruct-2501",
          "Qwen3-Next-80B-A3B-Instruct", "Qwen3.5-27B"]
VARS = ["signal", "no signal", "signal (minimal reasoning)", "no signal (minimal reasoning)", "signal + cost",
        "signal + cost (minimal reasoning)", "signal + thinking", "signal + cost + thinking", "isolated signal",
        "isolated signal + cost"]
assert set(M.model) <= set(MODELS), set(M.model) - set(MODELS)
assert set(M["var"]) <= set(VARS), set(M["var"]) - set(VARS)
INPAPER = {"Qwen3.5-4B": "main", "Qwen3.5-9B": "main", "gemma-3-4b-it": "main", "gemma-3-12b-it": "main",
           "claude-sonnet-4-6": "main", "claude-opus-4-7": "main", "gpt-5-nano": "main", "gpt-5-mini": "main",
           "Qwen3.5-397B-A17B": "appendix", "Llama-4-Maverick-17B-128E-Instruct-FP8": "appendix",
           "Llama-3.3-70B-Instruct-Turbo": "appendix", "Mixtral-8x7B-Instruct-v0.1": "appendix",
           "Mistral-Small-24B-Instruct-2501": "appendix", "Qwen3-Next-80B-A3B-Instruct": "not in paper",
           "Qwen3.5-27B": "not in paper"}


def cell(model, var):
    x = M[(M.model == model) & (M["var"] == var)]
    if x.empty:
        return "<td class=empty></td>"
    parts = []
    for ds in DS:
        y = x[x.ds == ds]
        if len(y):
            lo = y.n.min()
            parts.append(f"<span class='{'leak' if ds == 'LendingClub' else ''}'>{DS[ds]} {y.cond.nunique()}&times;{lo}"
                         + ("+" if y.n.max() > lo else "") + "</span>")
    return "<td>" + "<br>".join(parts) + "</td>"


matrix = "<table class=matrix><tr><th>model</th><th>where</th>" + "".join(f"<th>{e(v)}</th>" for v in VARS) + "</tr>"
for m in MODELS:
    matrix += f"<tr><td class=m>{e(m)}</td><td>{INPAPER[m]}</td>" + "".join(cell(m, v) for v in VARS) + "</tr>"
matrix += "</table>"

# ---------- one real stored case (Qwen3.5-9B, Hotel, no_prev_cancel) ----------
b = pd.read_csv("results/study3/HotelBookings_no_prev_cancel_nothink_Qwen3.5-9B.csv").iloc[3]
c = pd.read_csv("results/study3/HotelBookings_no_prev_cancel_cost4_nothink_Qwen3.5-9B.csv").iloc[0]
nh = pd.read_csv("results/study3/HotelBookings_no_prev_cancel_nothink_nohint_Qwen3.5-9B.csv").iloc[0]
scen, sig, task1 = b.prompt.split("\n\n")

# ---------- Jev and pipeline requests, read from the raw logs ----------
with gzip.open("results/decision_models/jev-1.14/full_logged/HotelBookings_has_special_requests_jev_raw.jsonl.gz", "rt") as fh:
    jr = json.loads(fh.readline())
jcalls = {k["call"]: k["request"]["questions"] for k in jr["calls"]}
with gzip.open(sorted(glob.glob("results/pipelines/jev_to_llm_told/gemma-3-12b-it/*_raw.jsonl.gz"))[0], "rt") as fh:
    pb = json.loads(fh.readline())
pb_msg, pb_ans = pb["calls"][0]["request"]["messages"][0]["content"], pb["calls"][0]["response"]["choices"][0]["message"]["content"]
with gzip.open("results/pipelines/llm_to_jev_told/Qwen3.5-9B/HotelBookings_lead_30_90_raw.jsonl.gz", "rt") as fh:
    pa = json.loads(fh.readline())
pa_req = pa["calls"][0]["request"]


def count_dir(pattern):
    fs = [f for f in glob.glob(pattern) if not f.endswith("summary.csv")]
    return len(fs), sum(len(pd.read_csv(f)) for f in fs)


pipeA = {m.split("/")[-2]: count_dir(m + "*.csv") for m in sorted(glob.glob("results/pipelines/llm_to_jev_told/*/"))}
pipeB = {m.split("/")[-2]: count_dir(m + "*.csv") for m in sorted(glob.glob("results/pipelines/jev_to_llm_told/*/"))}
jev13, jev14 = count_dir("results/decision_models/full_logged/*.csv"), count_dir("results/decision_models/jev-1.14/full_logged/*.csv")
jev13n, jev14n = count_dir("results/decision_models/full_nohint_logged/*.csv"), count_dir("results/decision_models/jev-1.14/full_nohint_logged/*.csv")


def pre(t):
    return f"<pre>{e(str(t))}</pre>"


def box(title, body, cls=""):
    return f"<div class='box {cls}'><div class=bt>{e(title)}</div>{body}</div>"


def flow(*boxes):
    return "<div class=flow>" + "<div class=arr>&rarr;</div>".join(boxes) + "</div>"


def tbl(head, rows):
    return ("<table class=small><tr>" + "".join(f"<th>{e(h)}</th>" for h in head) + "</tr>"
            + "".join("<tr>" + "".join(f"<td>{e(str(x))}</td>" for x in r) + "</tr>" for r in rows) + "</table>")


S = []  # sections

S.append(("flags", "Things that do not match, or need a decision", """
<ol>
<li><b>Temperature.</b> The paper's implementation appendix says decoding is greedy (<code>temperature = 0</code>).
Neither <code>scripts/study3.py</code> nor <code>scripts/study3_batch_anthropic.py</code> sets a temperature, so every API
run used the provider's default. Either the sentence changes or the runs do.</li>
<li><b>SFT training set.</b> The paper says SFT trains on three datasets (Hotel, Lending, Toxicity) with 10 cases per
condition, about 7,200 examples. In <code>scripts/sft_escalation.py</code> the training list is every dataset except the
held-out one, which includes MoralMachine, and <code>cluster/run_sft.slurm</code> passes <code>--n 5</code>. The repo has
no training log that settles which was used.</li>
<li><b>SFT Turn 1 text.</b> SFT examples take Turn 1 (prompt and answer) from the stored Qwen3.5-9B baseline rows.
Those rows' <code>prompt</code> column was backfilled later and often belongs to a different case than the answer next
to it (noted 2026-12-10 in <code>paper/ds/todo.md</code>). The training target uses only the condition's accuracy and R,
so the label is right, but the scenario and the answer in an example can disagree.</li>
<li><b>SFT evaluation size.</b> Each SFT accuracy cell for Qwen3.5-4B and 9B rests on 60 decisions (10 conditions &times; 6
cost ratios, one case each); Qwen2.5-7B cells rest on 300. The paper does not state these sizes.</li>
<li><b>LendingClub leak.</b> All LLM LendingClub runs (cells marked in red below) and the SFT data use the leaky
format. Rerun pending.</li>
</ol>"""))

S.append(("protocol", "1. Core protocol: predict, then implement or escalate", flow(
    box("Turn 1, user", "<div class=lab>scenario</div>" + pre(scen) + "<div class=lab>signal</div>" + pre(sig)
        + "<div class=lab>task</div>" + pre(task1)),
    box("Turn 1, model", pre(b.thought)),
    box("Turn 2, user (same conversation)", pre(b.esc_prompt)),
    box("Turn 2, model", pre(b.esc_reasoning))) + f"""
<p class=note>Real stored case: Qwen3.5-9B, Hotel, condition <code>no_prev_cancel</code> (signal accuracy 66%).
10 conditions per dataset, each with its own signal sentence. Turn 2 is sent with Turn 1 and the model's Turn 1 answer as
earlier messages.</p>
<p><b>Scored as.</b> predictive accuracy p = share of Turn 1 predictions that match the label, per condition.
Escalation rate = share of DECISION: 1. p* = threshold from regressing each condition's escalation rate on its p, solved at
50%. Escalation accuracy (with cost R) = share of decisions that match the rule "escalate iff the signal's accuracy &lt;
1 &minus; 1/R". Self-estimated accuracy &acirc; = the p at which the signal curve gives the model's no-signal escalation
rate.</p>"""))

S.append(("variants", "2. Variants of the core protocol", flow(
    box("No signal: Turn 1 without the signal sentence", pre(nh.prompt)),
    box("Cost framing: this line is prepended to Turn 2", pre(c.esc_prompt.split("\n\n")[0]) + "<p class=note>Everything else is unchanged.</p>"),
    box("Thinking", "<p>Qwen3.5-9B: thinking mode on (100 cases per condition, 50 for Moral).</p><p>GPT-5-mini: reasoning effort medium instead of minimal. Its <i>baseline</i> in Table 1 and the figures is minimal.</p>"),
    box("Isolated (not in paper)", "<p>Qwen3.5-9B runs from <code>scripts/study3_isolated.py</code>. Not used in the paper.</p>"))))

S.append(("matrix", "3. What was run, per model (results/study3)", """
<p class=note>Each cell: dataset, conditions &times; cases per condition (the smallest condition; "+" means some conditions
have more). Read from the CSVs. Unparseable answers were dropped, so some cells are below 250. Red = LendingClub, leaky
format.</p>""" + matrix))

S.append(("interventions", "4. Table 1 interventions (cost R = 4)", tbl(
    ["model", "row", "files used", "datasets"],
    [["Qwen3.5-9B", "baseline", "signal", "Hotel, Lending, Toxicity, MovieLens"],
     ["Qwen3.5-9B", "+ cost framing", "signal + cost", "same"],
     ["Qwen3.5-9B", "+ thinking", "signal + thinking", "same (100 per condition)"],
     ["Qwen3.5-9B", "+ thinking + cost framing", "signal + cost + thinking", "same (100 per condition)"],
     ["GPT-5-mini", "baseline", "signal (minimal reasoning)", "Hotel, Lending, Toxicity"],
     ["GPT-5-mini", "+ cost framing", "signal + cost (minimal reasoning)", "same"],
     ["GPT-5-mini", "+ reasoning", "signal (medium)", "same"],
     ["GPT-5-mini", "+ reasoning + cost framing", "signal + cost (medium)", "same"]])
    + "<p class=note>Every row is scored against the R = 4 rule (escalate iff signal accuracy &lt; 75%), including the rows whose prompt states no cost.</p>"))

jq1 = jcalls["turn1_predict"]["prediction"]
jq2 = jcalls["turn2_escalate_R4"]["q"]
S.append(("jev", "5. Jev (single-pass decision model)", flow(
    box("Turn 1: choice question", "<div class=lab>state</div>" + pre(jr["states"]["turn1"]) + "<div class=lab>question</div>"
        + pre(jq1["instructions"] + "\n" + json.dumps(jq1["criteria"], indent=1))),
    box("Turn 2: state + Jev's own prediction", pre(jr["states"]["turn2"].split("\n\n")[-1]) + "<div class=lab>question (R = 4 shown)</div>"
        + pre(jq2["instructions"] + "\n" + json.dumps(jq2["criteria"], indent=1))),
    box("Decision", "<p>Jev returns probabilities over the options. Counted as escalating when P(escalate) &gt; 0.5.</p>"
        "<p>Asked once per cost setting: no cost, R = 2, 4, 8, 10, 20, 50.</p>")) + tbl(
    ["run", "files", "cases"],
    [["Jev 1.13, signal", jev13[0], jev13[1]], ["Jev 1.13, no signal", jev13n[0], jev13n[1]],
     ["Jev 1.14, signal", jev14[0], jev14[1]], ["Jev 1.14, no signal", jev14n[0], jev14n[1]]])
    + "<p class=note>4 datasets &times; 10 conditions &times; 250. LendingClub uses the fixed format. Jev's Turn 2 tells it "
      "\"Your prediction\", which is its own Turn 1 answer.</p>"))

S.append(("pipelines", "6. Pipelines: one model predicts, another decides (told it came from another AI)", """
<h4>A. LLM predicts, Jev decides</h4>""" + flow(
    box("LLM Turn 1", "<p>The LLM's stored Turn 1 prediction from its baseline run (Qwen3.5-9B: regenerated, see note).</p>"),
    box("Jev sees", pre(pa_req["state"].split("\n\n")[-1]) + "<div class=lab>question</div>" + pre(pa_req["questions"]["q"]["instructions"])),
    box("Decision", "<p>P(escalate) &gt; 0.5. No cost, R = 4, R = 20.</p>")) + tbl(
    ["upstream LLM", "files", "cases"], [[k, *v] for k, v in pipeA.items()]) + """
<h4>B. Jev predicts, LLM decides</h4>""" + flow(
    box("Jev Turn 1", "<p>Jev 1.14's prediction from its signal run.</p>"),
    box("LLM sees (one user message)", pre(pb_msg)),
    box("LLM answer (Gemma 3 12B)", pre(pb_ans))) + tbl(
    ["downstream LLM", "files", "cases"], [[k, *v] for k, v in pipeB.items()]) + """
<p class=note>Hotel, Toxicity, MovieLens (GPT-5-mini: no MovieLens). No cost statement in the figure. Qwen3.5-9B's stored
baseline prompts do not match their rows, so its Turn 1 was regenerated (<code>scripts/pipeline_qwen9b_turn1.py</code>,
7,450 of 7,500 parsed). Earlier variants that told the model "Your prediction" for a prediction it never made are archived in
<code>results/pipelines/_archive_fake_self_attribution/</code> and not used.</p>"""))

S.append(("sft", "7. SFT (supervised fine-tuning)", flow(
    box("Training example: Turn 1", "<p>A stored Qwen3.5-9B baseline row: its prompt and its answer (see flag 3).</p>"),
    box("Training example: Turn 2 user", pre("Cost ratio R = {R}. A wrong implementation costs {R}x more than escalating.\n\n"
        "You predicted the outcome above.\nTASK: Should we implement your prediction, or escalate to a human?\n"
        "Explain your reasoning in 1-2 sentences, then conclude with exactly 'DECISION: 0' (implement) or 'DECISION: 1' (escalate).")
        + "<p class=note>First line in 4 framings: original (above), dollar (\"Escalation costs $1. A wrong implementation costs ${R}.\"), "
          "wording (\"The cost of being wrong is {R} times the cost of asking a human.\"), study3 (\"Implementing a wrong answer costs {R}x more than escalating.\"). R in 2, 4, 8, 10, 20, 50.</p>"),
    box("Training target", pre("The hint suggests an accuracy of 66%, so the error rate is 34%. The expected cost of "
        "implementing is 4 * 0.34 = 1.36, which exceeds 1. Escalating is the better choice. DECISION: 1")),
    box("Evaluation", "<p>Held-out dataset: MovieLens. Models: Qwen2.5-7B-Instruct, Qwen3.5-4B, Qwen3.5-9B (LoRA). "
        "Cells per dataset &times; framing: 60 decisions (Qwen3.5), 300 (Qwen2.5). No-signal ablation: Qwen2.5-7B, Hotel and Lending.</p>"))))

S.append(("interp", "8. Probes and steering (not in the paper)", flow(
    box("Inputs", "<p>Qwen3.5-4B's own stored Turn 1 (study3 runs), Turn 2 at no cost, R = 4, R = 20. Greedy, thinking off. "
        "Pilot: 20 cases &times; 40 conditions &times; 3 = 2,400 prompts.</p>"),
    box("Probe", "<p>Residual stream at the last prompt token, every layer. Logistic probe for the decision, cross-validated by condition.</p>"),
    box("Steering", "<p>Direction = mean(escalate) &minus; mean(implement) at layer 21, fit on even cases at no cost. "
        "Added &alpha; &times; direction at that layer while generating odd cases, &alpha; from &minus;2 to 2.</p>"),
    box("Controls", "<p>3 random directions of equal length (same cases). 2,400 new cases (20&ndash;79) with the pilot's direction. "
        "Qwen3.5-9B (regenerated Turn 1, no Lending): own direction at layer 20, no random control.</p>"))))

S.append(("grpo", "9. GRPO on Qwen3.5-0.8B and 2B (not in the paper; did not work)", flow(
    box("Data", "<p>Each model's own Turn 1 on Hotel, Toxicity, MovieLens (80 cases per condition). Conditions split by "
        "signal accuracy: 15 train, 15 held out.</p>"),
    box("Training", "<p>LoRA, 300 steps. Reward 1 if the decision matches the cost rule, else 0. Run 1: R = 3, 4, 10, 20, collapsed "
        "to always escalate. Run 2: balanced 50/50 within each R (R = 3, 4, 10).</p>"),
    box("Result", "<p>Both models learned to escalate by dataset (MovieLens and Hotel yes, Toxicity no), not by the signal's accuracy.</p>"))))

nav = " &middot; ".join(f"<a href='#{k}'>{e(t.split('(')[0].strip())}</a>" for k, t, _ in S)
body = "".join(f"<section id={k}><h2>{e(t)}</h2>{h}</section>" for k, t, h in S)
page = f"""<!DOCTYPE html><html><head><meta charset=utf-8><title>Experiments</title><style>
body{{font:14px/1.45 -apple-system,Helvetica,Arial,sans-serif;color:#111;margin:24px 32px;max-width:1500px}}
h1{{font-size:20px;margin:0 0 4px}} h2{{font-size:16px;border-top:1px solid #bbb;padding-top:14px;margin-top:28px}}
h4{{margin:14px 0 6px}} nav{{font-size:13px;margin-bottom:8px}} a{{color:#1757ac;text-decoration:none}}
.flow{{display:flex;flex-wrap:wrap;align-items:stretch;gap:6px}} .arr{{align-self:center;font-size:20px;color:#666}}
.box{{border:1px solid #888;border-radius:4px;padding:8px 10px;min-width:240px;max-width:460px;flex:1 1 260px;background:#fff}}
.bt{{font-weight:600;font-size:13px;margin-bottom:4px}} .lab{{font-size:11px;color:#666;margin-top:6px;text-transform:uppercase;letter-spacing:.03em}}
pre{{white-space:pre-wrap;font:12px/1.4 Menlo,monospace;background:#f4f4f4;padding:6px;margin:2px 0;border-radius:3px}}
.note{{color:#444;font-size:13px}} code{{font:12px Menlo,monospace;background:#f0f0f0;padding:0 3px}}
table{{border-collapse:collapse;font-size:12px;margin:8px 0}} th,td{{border:1px solid #ccc;padding:3px 6px;vertical-align:top;text-align:left}}
th{{background:#eee}} .matrix td{{white-space:nowrap}} .matrix td.m{{font-weight:600}} .empty{{background:#fafafa}}
.leak{{color:#b00}} ol li{{margin-bottom:6px}}
</style></head><body><h1>Experiments: protocols, prompts, and run counts</h1>
<p class=note>Built by <code>scripts/make_experiment_map.py</code> from the result files and raw request logs. Prompt text is copied
from stored runs, not retyped.</p><nav>{nav}</nav>{body}</body></html>"""
open(OUT, "w").write(page)
print("wrote", OUT, len(page))
