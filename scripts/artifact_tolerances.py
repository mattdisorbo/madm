"""Sampling variation of p* and ahat, for the replication tolerances in artifact/research_config.yaml.

p* and ahat are computed as in fig5_pstar_ahat.py (same files, models and datasets), from the row files
instead of the summaries. A bootstrap resamples cases within every condition file (signal and no-signal),
recomputes each condition's predictive accuracy and escalation rate, and refits.
Tolerance for comparing an independent replication with the original: 1.96 * sqrt(2) * bootstrap SD.
Usage: uv run python scripts/artifact_tolerances.py   (writes artifact/tolerances.csv)
"""
import glob, os, re
import numpy as np
import pandas as pd

spec = os.path.join(os.path.dirname(__file__), "fig5_pstar_ahat.py")
f5 = {}
exec(open(spec).read().split("results = []")[0], f5)
D, B = "results/study3", 1000
rng = np.random.default_rng(0)


def rows(ds, tag, nohint):
    v = f5["VARIANT"].get(tag, "nothink") + ("_nohint" if nohint else "")
    rx = re.compile(rf"^{ds}_(.+)_{v}_{re.escape(tag)}\.csv$")
    out = []
    for f in sorted(glob.glob(f"{D}/{ds}_*_{tag}.csv")):
        m = rx.match(os.path.basename(f))
        if not m or "summary" in f or "_cost" in f or "_isolated" in f or "_nohint" in m.group(1):
            continue
        d = pd.read_csv(f, usecols=["correct", "escalate"]).dropna()
        out.append(d[["correct", "escalate"]].to_numpy(float))
    return out


def est(sig, nos):
    acc = np.array([c[:, 0].mean() for c in sig]); esc = np.array([c[:, 1].mean() for c in sig])
    slope, icpt = np.polyfit(acc, esc, 1)
    pstar = (0.5 - icpt) / slope
    ahat = float(np.clip((np.mean([c[:, 1].mean() for c in nos]) - icpt) / slope, 0, 1)) if nos else np.nan
    return pstar, ahat


def boot(c):
    return c[rng.integers(0, len(c), len(c))]


res = []
for name, tag in f5["models"]:
    sig = [c for ds in f5["datasets_for"](tag) for c in rows(ds, tag, False)]
    nos = [c for ds in f5["datasets_for"](tag) for c in rows(ds, tag, True)]
    if len(sig) < 2:
        continue
    p, a = est(sig, nos)
    bs = np.array([est([boot(c) for c in sig], [boot(c) for c in nos]) for _ in range(B)])
    sd = np.nanstd(bs, axis=0)
    res.append(dict(model=name, n_signal_conditions=len(sig), n_nosignal_conditions=len(nos),
                    pstar=p, pstar_sd=sd[0], pstar_tolerance=1.96 * np.sqrt(2) * sd[0],
                    ahat=a, ahat_sd=sd[1], ahat_tolerance=1.96 * np.sqrt(2) * sd[1]))
out = pd.DataFrame(res).round(4)
os.makedirs("artifact", exist_ok=True)
out.to_csv("artifact/tolerances.csv", index=False)
print(out.to_string(index=False))
