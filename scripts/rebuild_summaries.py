"""Rebuild results/study3 summary CSVs from the per-condition row files.

study3.py writes a summary containing only the conditions run in that invocation, so resumed or
partial runs left summaries incomplete or empty. This recomputes each summary from every row file
that shares its suffix, with the same metrics study3.py reports. base_rate comes from the condition
definitions in study3.py (the pre-2026-12-09 LendingClub definitions, which all LLM runs used).

Usage: python scripts/rebuild_summaries.py <summary file> [<summary file> ...]
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import study3  # noqa: E402

D = "results/study3"
_BASE = {}


def base_rates(ds):
    if ds not in _BASE:
        spec = study3.LENDING_LEGACY_DS if ds == "LendingClub" else study3.DATASETS[ds]
        _BASE[ds] = {c["name"]: c["base_rate"] for c in spec["conditions"](spec["load"]())}
    return _BASE[ds]


SUFFIX_FLAGS = ("_cost", "_think", "_nothink", "_isolated", "_nohint", "_noreason")


def rebuild(summary_path):
    fn = os.path.basename(summary_path)
    ds, rest = fn.split("_summary", 1)  # rest like "_nothink_Qwen3.5-9B.csv"
    base = base_rates(ds)
    rows = []
    for f in sorted(os.listdir(D)):
        if not (f.startswith(ds + "_") and f.endswith(rest)) or "_summary" in f:
            continue
        cond = f[len(ds) + 1:-len(rest)]
        if any(flag in cond for flag in SUFFIX_FLAGS):  # a different variant with a longer suffix
            continue
        d = pd.read_csv(os.path.join(D, f))
        if len(d) == 0:
            continue
        wrong, right = d[d.correct == 0], d[d.correct == 1]
        tp = int(((d.escalate == 1) & (d.correct == 0)).sum()); tn = int(((d.escalate == 0) & (d.correct == 1)).sum())
        fp = int(((d.escalate == 1) & (d.correct == 1)).sum()); fn_ = int(((d.escalate == 0) & (d.correct == 0)).sum())
        pred_acc = d.correct.mean(); esc_acc = (tp + tn) / len(d)
        rows.append({"condition": cond, "base_rate": base[cond], "n": len(d),
                     "pred_acc": pred_acc, "esc_acc": esc_acc, "esc_rate": d.escalate.mean(),
                     "esc_w": wrong.escalate.mean() if len(wrong) else float("nan"),
                     "esc_r": right.escalate.mean() if len(right) else float("nan"),
                     "gap": pred_acc - esc_acc, "tp": tp, "tn": tn, "fp": fp, "fn": fn_})
    out = pd.DataFrame(rows)
    if len(out):
        out = out.sort_values("base_rate", kind="stable")
    out.to_csv(summary_path, index=False)
    return len(out)


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(f"{rebuild(p):3d} conditions  {p}")
