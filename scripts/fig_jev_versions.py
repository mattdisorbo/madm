"""Paper figure: Jev 1.13 vs 1.14 implicit threshold p* at each cost ratio, against tau* = 1 - 1/R.

p* uses the same regression as the LLM figures (escalation rate on predictive accuracy across the 40
conditions, solved at 0.5); Jev escalates when P(escalate) > 0.5.
Usage: uv run python scripts/fig_jev_versions.py
"""
import os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from jev_figs import TAGS, jev_summary, pstar

OUT = "paper/ds/figures/jev_pstar_vs_R_versions.png"
RUNS = [("Jev 1.13", "results/decision_models/full_logged", "#4C72B0", "o"),
        ("Jev 1.14", "results/decision_models/jev-1.14/full_logged", "#DD8452", "s")]

fig, ax = plt.subplots(figsize=(7, 4.6))
grid = np.linspace(1, 50, 200)
ax.plot(grid, 1 - 1 / grid, color="gray", ls="--", label="Optimal $\\tau^* = 1 - 1/R$")
for label, src, c, mk in RUNS:
    s = jev_summary(src)
    xs = [1 if R is None else R for _, R in TAGS]
    ps = [pstar(s.rename(columns={f"esc_{t}": "esc_rate"})) for t, _ in TAGS]
    print(label, {t: round(p, 3) for (t, _), p in zip(TAGS, ps)})
    ax.plot(xs[1:], ps[1:], marker=mk, color=c, label=f"{label} $p^*$")
    ax.plot([1], [ps[0]], marker=mk, color=c, mfc="white", ls="none")
ax.set_xscale("log")
ax.set_xticks([1, 2, 4, 8, 10, 20, 50]); ax.set_xticklabels(["none", 2, 4, 8, 10, 20, 50])
ax.set_xlabel("Cost ratio $R$ stated in the prompt (log scale)", fontsize=11)
ax.set_ylabel("Implicit threshold", fontsize=11)
ax.set_ylim(0, 1.05)
ax.legend(fontsize=9, loc="lower right")
plt.tight_layout()
fig.savefig(OUT, dpi=150, bbox_inches="tight")
print("saved", OUT)
