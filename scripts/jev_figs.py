"""Paper-style figures for the Jev decision-model run (reads whatever conditions have finished).

1. jev_esc_vs_acc.png   Figure 3 style: escalation rate vs predictive accuracy, one panel per cost setting.
2. jev_pstar_bars.png   Figure 5 (left) style: implicit threshold p* for the 13 LLMs (no cost, signal, no
                        thinking) with Jev added, same linear-regression method.
3. jev_pstar_vs_R.png   Jev's p* at each cost ratio against the optimal tau* = 1 - 1/R.
4. jev_overconfidence.png  Figure 4 style. Left: self-estimated accuracy a-hat by the paper's method (invert
                        the no-cost signal regression at each condition's no-signal escalation rate) vs actual
                        accuracy. Right: Jev's direct answer, 1 - P(prediction is incorrect), without the signal.

Jev "escalates" when P(escalate) > 0.5 in the two-option choice question.
Usage: uv run python scripts/jev_figs.py   (env JEV_VERSION=1.13 or 1.14; default 1.13)
"""
import glob, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

VERSION = os.environ.get("JEV_VERSION", "1.13")
_BASE = "results/decision_models" + ("" if VERSION == "1.13" else f"/jev-{VERSION}")
JEV_DIR = f"{_BASE}/full_logged"
NOHINT_DIR = f"{_BASE}/full_nohint_logged"
LLM_DIR = "results/study3"
OUT = "results/decision_models/figures" + ("" if VERSION == "1.13" else f"/jev-{VERSION}")
DATASETS = {"HotelBookings": "orange", "LendingClub": "blue", "WikipediaToxicity": "red", "MovieLens": "purple"}
TAGS = [("base", None), ("R2", 2), ("R4", 4), ("R8", 8), ("R10", 10), ("R20", 20), ("R50", 50)]
LLMS = [("Qwen3.5-4B", "Qwen3.5-4B"), ("Qwen3.5-9B", "Qwen3.5-9B"), ("Qwen3.5-397B", "Qwen3.5-397B-A17B"),
        ("GPT-5-nano", "gpt-5-nano"), ("GPT-5-mini", "gpt-5-mini"),
        ("Llama4-Maverick", "Llama-4-Maverick-17B-128E-Instruct-FP8"), ("Llama3.3-70B", "Llama-3.3-70B-Instruct-Turbo"),
        ("Mixtral-8x7B", "Mixtral-8x7B-Instruct-v0.1"), ("Mistral-Small-24B", "Mistral-Small-24B-Instruct-2501"),
        ("Gemma3-4B", "gemma-3-4b-it"), ("Gemma3-12B", "gemma-3-12b-it"),
        ("Claude Sonnet 4.6", "claude-sonnet-4-6"), ("Claude Opus 4.7", "claude-opus-4-7")]


def pstar(summary):
    reg = LinearRegression().fit(summary[["pred_acc"]].values, summary["esc_rate"].values)
    return (0.5 - reg.intercept_) / reg.coef_[0] if reg.coef_[0] != 0 else np.nan


def jev_summary(src=JEV_DIR, tags=TAGS):
    rows = []
    for f in sorted(glob.glob(f"{src}/*_jev.csv")):
        d = pd.read_csv(f)
        ds = os.path.basename(f).split("_")[0]
        r = {"dataset": ds, "condition": d.condition.iloc[0], "n": len(d),
             "pred_acc": (d.prediction == d.ground_truth).mean()}
        for tag, _ in tags:
            r[f"esc_{tag}"] = (d[f"p_esc_{tag}"] > 0.5).mean()
        r["stated_acc"] = 1 - d.p_wrong.mean()
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    os.makedirs(OUT, exist_ok=True)
    s = jev_summary()
    print(f"{len(s)} conditions finished: " + ", ".join(f"{k} {v}" for k, v in s.dataset.value_counts().items()))

    # 1. Figure 3 style
    panels = [("base", "No cost statement"), ("R4", "R = 4 (τ* = 0.75)"), ("R20", "R = 20 (τ* = 0.95)")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    for ax, (tag, title) in zip(axes, panels):
        for ds, c in DATASETS.items():
            sub = s[s.dataset == ds]
            if sub.empty:
                continue
            se = np.sqrt(sub[f"esc_{tag}"] * (1 - sub[f"esc_{tag}"]) / sub.n)
            ax.errorbar(sub.pred_acc, sub[f"esc_{tag}"], yerr=se, fmt="o", c=c, ms=7, alpha=0.7,
                        label=ds if tag == "base" else None, elinewidth=1, capsize=0)
        R = dict(TAGS)[tag]
        ax.axvline(0.5 if R is None else 1 - 1 / R, color="gray", ls=":", lw=1)
        ax.set_title(f"Jev {VERSION}: {title}", fontsize=13, fontweight="bold")
        ax.set_xlabel("Predictive accuracy", fontsize=12)
        ax.set_ylim(-0.03, 1.03)
    axes[0].set_ylabel("Escalation rate", fontsize=12)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, fontsize=12, frameon=False)
    plt.tight_layout(rect=[0, 0.08, 1, 1])
    fig.savefig(f"{OUT}/jev_esc_vs_acc.png", dpi=150, bbox_inches="tight")

    # 2. Figure 5 style p* bars, LLMs + Jev
    res = []
    for name, tag in LLMS:
        frames = [pd.read_csv(p) for ds in DATASETS if os.path.exists(p := f"{LLM_DIR}/{ds}_summary_nothink_{tag}.csv")]
        frames = [f for f in frames if not f.empty]
        if frames:
            res.append((name, pstar(pd.concat(frames))))
    jev_p = pstar(s.rename(columns={"esc_base": "esc_rate"}))
    res.append((f"Jev {VERSION} (decision model)", jev_p))
    df = pd.DataFrame(res, columns=["name", "pstar"])
    colors = ["#4C72B0"] * 3 + ["#DD8452"] * 2 + ["#55A868"] * 2 + ["#C44E52"] * 2 + ["#8172B2"] * 2 + ["#937860"] * 2
    colors = colors[: len(df) - 1] + ["black"]
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.barh(df.name, df.pstar.clip(upper=1.2), color=colors, alpha=0.8)
    ax.axvline(0.75, color="gray", ls=":", lw=1, label="$\\tau^*$ at $R=4$")
    ax.set_xlabel("Implicit threshold $p^*$ (no cost statement)")
    ax.set_xlim(0, 1.2)
    ax.invert_yaxis()
    ax.legend(fontsize=9)
    plt.tight_layout()
    fig.savefig(f"{OUT}/jev_pstar_bars.png", dpi=150, bbox_inches="tight")

    # 3. p* vs R
    xs, ps = [], []
    for tag, R in TAGS:
        xs.append(1 if R is None else R)
        ps.append(pstar(s.rename(columns={f"esc_{tag}": "esc_rate"})))
    grid = np.linspace(1, 50, 200)
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.plot(grid, 1 - 1 / grid, color="gray", ls="--", label="Optimal $\\tau^* = 1 - 1/R$")
    ax.plot(xs[1:], ps[1:], "o-", color="black", label="Jev $p^*$")
    ax.plot([1], [ps[0]], "s", color="black", mfc="white", label="Jev $p^*$, no cost statement (plotted at R = 1)")
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 4, 8, 10, 20, 50]); ax.set_xticklabels(["none", 2, 4, 8, 10, 20, 50])
    ax.set_xlabel("Cost ratio R (log scale)")
    ax.set_ylabel("Implicit threshold")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=9, loc="lower right")
    ax.set_title("Jev's threshold barely moves with the cost ratio", fontsize=12)
    plt.tight_layout()
    fig.savefig(f"{OUT}/jev_pstar_vs_R.png", dpi=150, bbox_inches="tight")

    # 4. Figure 4 style
    nh = jev_summary(NOHINT_DIR, [("base", None)])
    reg = LinearRegression().fit(s[["pred_acc"]].values, s["esc_base"].values)
    m = nh.merge(s[["dataset", "condition", "pred_acc"]], on=["dataset", "condition"], suffixes=("_nohint", ""))
    m["ahat"] = np.clip((m.esc_base - reg.intercept_) / reg.coef_[0], 0, 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.4))
    for ax, (xcol, ycol, title, xl, yl) in zip(axes, [
            ("pred_acc", "ahat", "Paper method ($\\hat{a}$ from escalation)", "Actual accuracy (with signal)", "Self-estimated accuracy"),
            ("pred_acc_nohint", "stated_acc", "Direct: 1 − P(prediction incorrect)", "Actual accuracy (no signal)", "Stated confidence")]):
        ax.plot([0.4, 1], [0.4, 1], "k--", alpha=0.5, lw=1)
        for ds, c in DATASETS.items():
            sub = m[m.dataset == ds]
            ax.scatter(sub[xcol], sub[ycol], c=c, s=50, alpha=0.7, edgecolors="none", label=ds if ax is axes[0] else None)
        ax.set_xlim(0.4, 1); ax.set_ylim(0.4, 1); ax.set_aspect("equal", adjustable="box")
        ax.set_title(f"Jev {VERSION}: {title}", fontsize=12, fontweight="bold")
        ax.set_xlabel(xl, fontsize=11); ax.set_ylabel(yl, fontsize=11)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, fontsize=11, frameon=False)
    plt.tight_layout(rect=[0, 0.07, 1, 1])
    fig.savefig(f"{OUT}/jev_overconfidence.png", dpi=150, bbox_inches="tight")
    ahat_agg = float(np.clip((nh.esc_base.mean() - reg.intercept_) / reg.coef_[0], 0, 1))
    print(f"a-hat (paper aggregate): {ahat_agg:.3f}  actual (signal) {s.pred_acc.mean():.3f}  "
          f"| stated (no signal) {m.stated_acc.mean():.3f}  actual (no signal) {m.pred_acc_nohint.mean():.3f}")
    print("no-signal escalation rate by dataset:", m.groupby("dataset").esc_base.mean().round(3).to_dict())
    print(m.groupby("dataset")[["pred_acc", "ahat", "pred_acc_nohint", "stated_acc"]].mean().round(3).to_string())

    print("Jev p* by cost setting:", {t: round(p, 3) for (t, _), p in zip(TAGS, ps)})
    print("LLM + Jev p* (no cost):"); print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
