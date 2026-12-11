"""Escalation rate alone vs when reviewing another AI model's prediction (dumbbell chart).

Alone: each LLM's own study3 signal runs (its own prediction, then its escalation decision).
Reviewing: the told pipelines. LLMs receive Jev 1.14's predictions (results/pipelines/jev_to_llm_told);
Jev receives each main-text LLM's predictions (results/pipelines/llm_to_jev_told, pooled), and Jev alone
is the Jev 1.14 signal run. HotelBookings, WikipediaToxicity, MovieLens (GPT-5-mini: no MovieLens); no
cost statement. Writes paper/ds/figures/pipeline_told_escalation.png and results/pipelines/told_escalation.csv.
"""
import glob, os, sys

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pipeline_llm_jev import source_files

DS = ["HotelBookings", "WikipediaToxicity", "MovieLens"]
NAMES = {"Qwen3.5-9B": "Qwen3.5-9B", "gemma-3-4b-it": "Gemma 3 4B", "gemma-3-12b-it": "Gemma 3 12B",
         "gpt-5-nano": "GPT-5-nano", "gpt-5-mini": "GPT-5-mini"}

rows = []
for m, label in NAMES.items():
    if m == "Qwen3.5-9B":
        files = [f for ds in DS for f in glob.glob(f"results/study3/{ds}_*_nothink_Qwen3.5-9B.csv")
                 if not any(x in os.path.basename(f) for x in ("_summary_", "_isolated_", "_nohint", "_cost"))]
    else:
        files = [f for ds in DS for f in source_files(m, ds)]
    alone = pd.concat(map(pd.read_csv, files)).escalate.dropna()
    told = pd.concat(map(pd.read_csv, glob.glob(f"results/pipelines/jev_to_llm_told/{m}/*.csv"))).escalate.dropna()
    rows.append({"model": label, "alone": alone.mean(), "reviewing": told.mean(), "n_alone": len(alone), "n_reviewing": len(told)})
j = pd.concat(pd.read_csv(f) for f in glob.glob("results/decision_models/jev-1.14/full_logged/*_jev.csv")
              if os.path.basename(f).split("_")[0] in DS)
jt = pd.concat(map(pd.read_csv, glob.glob("results/pipelines/llm_to_jev_told/*/*.csv")))
rows.append({"model": "Jev 1.14", "alone": (j.p_esc_base > 0.5).mean(), "reviewing": (jt.p_esc_base > 0.5).mean(),
             "n_alone": len(j), "n_reviewing": len(jt)})
df = pd.DataFrame(rows).sort_values("alone").reset_index(drop=True)
df.to_csv("results/pipelines/told_escalation.csv", index=False)
print(df.round(3).to_string())

LIGHT, DARK, INK, MUTED = "#9dc8f7", "#1757ac", "#1f1f1f", "#6b6b6b"
fig, ax = plt.subplots(figsize=(5.2, 2.9), dpi=300)
for i, r in df.iterrows():
    ax.plot([r.alone * 100, r.reviewing * 100], [i, i], color="#c9c9c9", lw=2, zorder=1, solid_capstyle="round")
    ax.scatter(r.alone * 100, i, s=46, color=LIGHT, edgecolor="white", linewidth=1.5, zorder=2)
    ax.scatter(r.reviewing * 100, i, s=46, color=DARK, edgecolor="white", linewidth=1.5, zorder=3)
ax.set_yticks(range(len(df)), df.model, fontsize=8, color=INK)
ax.set_xlim(0, 75); ax.set_xlabel("Escalation rate (%)", fontsize=8, color=INK)
ax.tick_params(axis="x", labelsize=7, colors=MUTED); ax.tick_params(axis="y", length=0)
ax.grid(axis="x", color="#ececec", lw=0.6); ax.set_axisbelow(True)
for s in ["top", "right", "left"]:
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color("#bdbdbd")
ax.scatter([], [], s=46, color=LIGHT, label="Own prediction")
ax.scatter([], [], s=46, color=DARK, label="Another model's prediction")
ax.legend(fontsize=7, frameon=False, loc="lower right", markerscale=0.8)
fig.tight_layout()
fig.savefig("paper/ds/figures/pipeline_told_escalation.png", bbox_inches="tight")
