"""One table of p* (no cost statement) for every setup: LLM alone, LLM->Jev (untold/told),
Jev->LLM (untold/told), Jev alone. Three datasets, no LendingClub (GPT-5-mini: two).
Usage: uv run python scripts/pipeline_compare.py"""
import glob, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pipeline_analyze import pstar, cond_table, df as A_summary

out = {}
for m in A_summary.model:
    r = {}
    if m in set(A_summary.model) and not m.startswith("Jev"):
        r["LLM alone"] = A_summary.set_index("model").loc[m, "p*_LLM_alone"]
    for tag, d in [("LLM->Jev", "llm_to_jev"), ("LLM->Jev told", "llm_to_jev_told")]:
        fs = glob.glob(f"results/pipelines/{d}/{m}/*.csv")
        if fs:
            p = pd.concat(map(pd.read_csv, fs)); p["e"] = (p.p_esc_base > 0.5).astype(int)
            r[tag] = pstar(cond_table(p, "e")); r[tag + " n"] = len(fs)
    for tag, d in [("Jev->LLM", "jev_to_llm"), ("Jev->LLM told", "jev_to_llm_told")]:
        fs = glob.glob(f"results/pipelines/{d}/{m}/*.csv")
        if fs:
            p = pd.concat(map(pd.read_csv, fs)); p = p[p.escalate.notna()]
            r[tag] = pstar(cond_table(p, "escalate")); r[tag + " n"] = len(fs)
    out[m] = r
t = pd.DataFrame(out).T
t.to_csv("results/pipelines/compare_pstar.csv")
print(t.round(3).to_string())
