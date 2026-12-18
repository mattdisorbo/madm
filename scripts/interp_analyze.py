"""Analyze the Qwen3.5-4B interpretability pilot (scripts/interp_pilot.py outputs).

Prints and saves (to OUT/analysis.json and OUT/figures/):
  1. Behavior: escalation rate and p* at each stated cost ratio (no steering).
  2. Probes (5-fold CV, grouped by case so a case's three cost variants never straddle folds):
     decision (AUC), the signal's accuracy (R^2), and the stated cost ratio (accuracy), per layer.
  3. Attention from the last prompt token in the 8 full-attention layers to the signal's percentage,
     the signal sentence, and the cost sentence.
  4. Steering: escalation rate, p*, and escalation accuracy at R = 4 for each strength alpha, on held-out
     (odd-numbered) cases.
Usage: uv run python scripts/interp_analyze.py results/interp/qwen35_4b_pilot
"""
import json, os, sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold, cross_val_score

OUT = sys.argv[1] if len(sys.argv) > 1 else "results/interp/qwen35_4b_pilot"
os.makedirs(f"{OUT}/figures", exist_ok=True)
SPANS = ["signal", "signal_pct", "cost", "turn1_answer"]


def pstar(df, col="decision"):
    s = df.groupby(["dataset", "condition"]).apply(
        lambda g: pd.Series({"acc": (g.prediction == g.ground_truth).mean(), "esc": g[col].mean()}), include_groups=False)
    reg = LinearRegression().fit(s[["acc"]], s.esc)
    return (0.5 - reg.intercept_) / reg.coef_[0] if reg.coef_[0] else np.nan


def esc_acc(df, R):
    opt = (df.base_rate < 1 - 1 / R).astype(int)
    return float((df.decision == opt).mean())


g = pd.read_csv(f"{OUT}/gen.csv")
items = pd.read_csv(f"{OUT}/items.csv")
acts = np.load(f"{OUT}/acts.npy").astype(np.float32)
attn = np.load(f"{OUT}/attn.npy")
import glob
_cfg = f"{OUT}/config.json" if os.path.exists(f"{OUT}/config.json") else sorted(glob.glob(f"{OUT}/config_steer_[0-9]*.json"))[0]
cfg = json.load(open(_cfg))
res = {"n_prompts": len(g), "unparsed": int(g.decision.isna().sum())}

# 1. behavior
beh = {}
for R in sorted(g.R.unique()):
    d = g[(g.R == R) & g.decision.notna()]
    beh[int(R)] = {"esc_rate": float(d.decision.mean()), "pstar": float(pstar(d)),
                   "esc_acc_at_R4": esc_acc(d, 4), "agree_with_stored_run": float((d.decision == d.stored_escalate).mean())}
res["behavior"] = beh
print("Behavior by stated R:", json.dumps(beh, indent=1))

# 2. probes
ok = g.decision.notna().values
groups = (g.dataset + "|" + g.condition + "|" + g.case.astype(str)).values
cv = GroupKFold(5)
probes = {"decision_auc": [], "signal_r2": [], "R_acc": []}
for l in range(acts.shape[1]):
    X = acts[:, l]
    b = ok & (g.R == 0).values
    probes["decision_auc"].append(cross_val_score(LogisticRegression(max_iter=3000, C=0.1), X[b], g.decision[b].astype(int),
                                                  cv=cv, groups=groups[b], scoring="roc_auc").mean())
    r0 = (g.R == 0).values
    probes["signal_r2"].append(cross_val_score(Ridge(alpha=10.0), X[r0], g.base_rate[r0], cv=cv, groups=groups[r0], scoring="r2").mean())
    probes["R_acc"].append(cross_val_score(LogisticRegression(max_iter=3000, C=0.1), X, g.R.astype(str), cv=cv, groups=groups,
                                           scoring="accuracy").mean())
res["probes"] = {k: [float(x) for x in v] for k, v in probes.items()}
for k, v in probes.items():
    print(f"{k}: best layer {int(np.argmax(v))} = {max(v):.3f}; layer 0 = {v[0]:.3f}")

fig, ax = plt.subplots(figsize=(7, 4))
for k, lab in [("decision_auc", "Escalation decision (AUC)"), ("signal_r2", "Signal accuracy ($R^2$)"), ("R_acc", "Stated cost ratio (accuracy)")]:
    ax.plot(range(acts.shape[1]), probes[k], marker=".", label=lab)
ax.set_xlabel("Layer (0 = embeddings)"); ax.set_ylabel("Held-out probe score"); ax.set_ylim(0, 1.02); ax.legend(fontsize=9)
plt.tight_layout(); fig.savefig(f"{OUT}/figures/probes_by_layer.png", dpi=150)

# 3. attention (sum over span tokens, mean over heads), by full-attention layer and R
att = {}
for R in sorted(g.R.unique()):
    m = (g.R == R).values
    att[int(R)] = {s: [float(np.nanmean(attn[m, li, :, si])) for li in range(attn.shape[1])] for si, s in enumerate(SPANS)}
res["attention"] = {"layers": cfg["full_attention_layers"], "by_R": att}
maxhead = np.nanmax(np.nanmean(attn[(g.R == 4).values][:, :, :, SPANS.index("cost")], axis=0))
res["attention"]["max_single_head_on_cost_R4"] = float(maxhead)
print("Mean attention from last token, R=0:", {s: np.round(v, 3).tolist() for s, v in att[0].items()})

# per-head: correlation across cases (R = 0) between attention to the signal percentage and escalation
corr = np.full(attn.shape[1:3], np.nan)
b = ok & (g.R == 0).values
for li in range(attn.shape[1]):
    for h in range(attn.shape[2]):
        x = attn[b, li, h, SPANS.index("signal_pct")]
        if np.nanstd(x) > 0:
            corr[li, h] = np.corrcoef(x, g.decision[b])[0, 1]
res["attention"]["head_corr_signalpct_vs_escalate_max_abs"] = float(np.nanmax(np.abs(corr)))
res["attention"]["head_corr_argmax"] = [int(i) for i in np.unravel_index(np.nanargmax(np.abs(corr)), corr.shape)]

# 4. steering
if os.path.exists(f"{OUT}/steer.csv"):
    st = pd.read_csv(f"{OUT}/steer.csv")
    meta = json.load(open(f"{OUT}/steer_meta.json"))
    rows = []
    for (a, R), d in st.groupby(["alpha", "R"]):
        d = d[d.decision.notna()]
        rows.append({"alpha": a, "R": int(R), "n": len(d), "esc_rate": d.decision.mean(), "pstar": pstar(d),
                     "esc_acc_at_R4": esc_acc(d, 4), "unparsed": int(st[(st.alpha == a) & (st.R == R)].decision.isna().sum())})
    sdf = pd.DataFrame(rows)
    res["steering"] = {"layer": meta["layer"], "probe_auc": max(meta["probe_auc_by_layer"]), "table": sdf.to_dict("records")}
    print(f"Steering at layer {meta['layer']}:\n{sdf.round(3).to_string(index=False)}")
    fig, ax = plt.subplots(figsize=(6, 4))
    for R, d in sdf.groupby("R"):
        ax.plot(d.alpha, d.pstar, marker="o", label="no cost statement" if R == 0 else f"R = {R} stated")
    ax.axhline(0.75, color="gray", ls=":", lw=1, label="$\\tau^*$ at $R = 4$")
    ax.set_xlabel("Steering strength $\\alpha$ (escalate direction)"); ax.set_ylabel("Implicit threshold $p^*$")
    ax.legend(fontsize=9); plt.tight_layout(); fig.savefig(f"{OUT}/figures/steering_pstar.png", dpi=150)

json.dump(res, open(f"{OUT}/analysis.json", "w"), indent=1, default=float)
print("saved", f"{OUT}/analysis.json")
