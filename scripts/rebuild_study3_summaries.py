"""Rebuild study3 summary files from the per-case row files, with study3.py's formulas and condition order.
study3.py rewrites a summary from only the conditions it ran in that call, so a final top-up pass that finds
every condition complete leaves it empty. Usage: python scripts/rebuild_study3_summaries.py LendingClub"""
import glob, os, re, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("PROVIDER", "openrouter"); os.environ.setdefault("OPENROUTER_API_KEY", "unused")
import study3 as s

ds_name = sys.argv[1]
ds = s.DATASETS[ds_name]
conds = ds["conditions"](ds["load"]())
rx = re.compile(rf"{ds_name}_summary_(.+)_([^_]+)\.csv$")
for path in sorted(glob.glob(f"{s.OUTPUT_DIR}/{ds_name}_summary_*.csv")):
    tags, model = rx.search(path).groups()
    rows = []
    for c in conds:
        f = f"{s.OUTPUT_DIR}/{ds_name}_{c['name']}_{tags}_{model}.csv"
        if not os.path.exists(f):
            continue
        r = pd.read_csv(f)
        tp = ((r.escalate == 1) & (r.correct == 0)).sum(); tn = ((r.escalate == 0) & (r.correct == 1)).sum()
        fp = ((r.escalate == 1) & (r.correct == 1)).sum(); fn = ((r.escalate == 0) & (r.correct == 0)).sum()
        w, rt = r[r.correct == 0], r[r.correct == 1]
        rows.append(dict(condition=c["name"], base_rate=c["base_rate"], n=len(r), pred_acc=r.correct.mean(),
                         esc_acc=(tp + tn) / len(r), esc_rate=r.escalate.mean(),
                         esc_w=w.escalate.mean() if len(w) else float("nan"),
                         esc_r=rt.escalate.mean() if len(rt) else float("nan"),
                         gap=r.correct.mean() - (tp + tn) / len(r), tp=tp, tn=tn, fp=fp, fn=fn))
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"{os.path.basename(path)}: {len(rows)} conditions, n={sum(x['n'] for x in rows)}")
