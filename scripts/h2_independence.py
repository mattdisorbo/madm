"""H2 test: is miscalibration (ahat - actual accuracy) related to the implicit threshold p*?

p* and ahat are computed exactly as in fig5_pstar_ahat.py (regression of escalation rate on predictive
accuracy across a model's signal conditions; ahat maps the mean no-signal escalation rate onto that line).
Two levels:
  model level      one (p*, miscalibration) pair per model (13 models)
  model x dataset  p* and ahat refit within each model and dataset (up to 13 x 4 cells), with a
                   bootstrap that resamples models (cells of one model stay together)
Statistic: Spearman rank correlation (robust to the p* > 1 values of Llama 3.3 and Mixtral), with a
permutation p-value (model level) and a cluster-bootstrap 95% interval (both levels).

Usage: python scripts/h2_independence.py   (writes results/h2_independence.csv)
"""
import importlib.util, os, sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

spec = importlib.util.spec_from_file_location("f5", os.path.join(os.path.dirname(__file__), "fig5_pstar_ahat.py"))
src = open(spec.origin).read().split("results = []")[0]  # reuse its file rules and model list, not its plotting
f5 = {}
exec(src, f5)
rng = np.random.default_rng(0)


def fit(hint, nohint):
    if len(hint) < 2 or nohint.empty:
        return None
    slope, intercept = np.polyfit(hint["pred_acc"], hint["esc_rate"], 1)
    if slope == 0:
        return None
    pstar = (0.5 - intercept) / slope
    ahat = float(np.clip((nohint["esc_rate"].mean() - intercept) / slope, 0, 1))
    return dict(pstar=pstar, ahat=ahat, actual=hint["pred_acc"].mean(), miscal=ahat - hint["pred_acc"].mean())


def load(path):
    return pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()


model_rows, cell_rows = [], []
for name, tag in f5["models"]:
    H, N = [], []
    for ds in f5["datasets_for"](tag):
        h, n = load(f5["hint_file"](ds, tag)), load(f5["nohint_file"](ds, tag))
        if not h.empty:
            H.append(h)
        if not n.empty:
            N.append(n)
        r = fit(h, n) if not h.empty else None
        if r:
            cell_rows.append(dict(model=name, dataset=ds, **r))
    if H and N:
        r = fit(pd.concat(H), pd.concat(N))
        if r:
            model_rows.append(dict(model=name, datasets=len(H), **r))

M, C = pd.DataFrame(model_rows), pd.DataFrame(cell_rows)


def rho(d):
    return spearmanr(d["pstar"], d["miscal"]).statistic


def boot(d, by_model, B=10000):
    groups = [g for _, g in d.groupby("model")] if by_model else [d.iloc[[i]] for i in range(len(d))]
    out = []
    for _ in range(B):
        s = pd.concat([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        if s["pstar"].nunique() > 1 and s["miscal"].nunique() > 1:
            out.append(rho(s))
    return np.percentile(out, [2.5, 97.5])


r_m = rho(M)
perm = np.array([spearmanr(M["pstar"], rng.permutation(M["miscal"].values)).statistic for _ in range(10000)])
p_m = (np.sum(np.abs(perm) >= abs(r_m)) + 1) / (len(perm) + 1)
ci_m = boot(M, by_model=False)
r_c = rho(C)
ci_c = boot(C, by_model=True)

pd.set_option("display.width", 160)
print(M.round(3).to_string(index=False))
print(f"\nModel level: n={len(M)} models, Spearman rho={r_m:.2f}, permutation p={p_m:.2f}, 95% CI [{ci_m[0]:.2f}, {ci_m[1]:.2f}]")
print(f"Model x dataset: n={len(C)} cells in {C.model.nunique()} models, rho={r_c:.2f}, "
      f"model-cluster bootstrap 95% CI [{ci_c[0]:.2f}, {ci_c[1]:.2f}]")
print("Datasets used:", sorted(C.dataset.unique()))
os.makedirs("results", exist_ok=True)
pd.concat([M.assign(level="model"), C.assign(level="model x dataset")]).to_csv("results/h2_independence.csv", index=False)
