"""Holm correction of the pairwise Wilcoxon rank-sum verdicts (Table 3).

Uses statsmodels.stats.multitest.multipletests(method="holm"), i.e. the
Holm (1979) step-down procedure as implemented in statsmodels
(Seabold & Perktold, 2010).

Family = the three pairwise comparisons (M-P, M-Q, P-Q) on one problem,
for one metric, at the final budget (fraction 1.0).  A global variant
(all comparisons of one metric as a single family) is also reported.

Requirements:  pip install pandas statsmodels
Run from anywhere:  python holm_correction.py
"""
from pathlib import Path

import pandas as pd
import statsmodels
from statsmodels.stats.multitest import multipletests

ALPHA = 0.05
FRACTION = 1.0
TABLES = Path(__file__).resolve().parent / "tables"
PAIRS = {
    "MCMOEA_vs_LLM-Phi": "M vs P",
    "MCMOEA_vs_LLM-Qwen": "M vs Q",
    "LLM-Phi_vs_LLM-Qwen": "P vs Q",
}
METRICS = ["hv", "igd_plus"]


def load():
    rows = []
    for metric in METRICS:
        for key, label in PAIRS.items():
            df = pd.read_csv(TABLES / f"wtl_{metric}_{key}.csv")
            df = df[(df["fraction"] == FRACTION) & (df["type"] != "Beam")].copy()
            df["pair"] = label
            df["metric"] = metric
            rows.append(df[["problem", "type", "metric", "pair", "p_value", "verdict"]])
    return pd.concat(rows, ignore_index=True)


def holm(p):
    reject, p_adj, _, _ = multipletests(p, alpha=ALPHA, method="holm")
    return reject, p_adj


def outcome(row, reject_col):
    """Map to W/T/L from the first algorithm's point of view."""
    if not row[reject_col] or row["verdict"] == "Tie":
        return "T"
    return "W" if row["verdict"].endswith(" win") else "L"


def wtl_table(df, col):
    out = df.assign(o=df.apply(outcome, axis=1, reject_col=col))
    t = out.groupby(["metric", "type", "pair"])["o"].value_counts().unstack(fill_value=0)
    t = t.reindex(columns=["W", "T", "L"], fill_value=0)
    return t.astype(str).agg("/".join, axis=1).unstack("pair")


def main():
    print(f"statsmodels {statsmodels.__version__}, pandas {pd.__version__}\n")
    df = load()
    df["raw"] = df["verdict"] != "Tie"

    # Sanity check: raw verdicts must agree with p < alpha in the CSVs.
    mismatch = df[df["raw"] != (df["p_value"] < ALPHA)]
    if len(mismatch):
        print("WARNING: verdicts inconsistent with p < alpha:\n", mismatch, "\n")

    # Per-problem family (3 tests)
    df["p_holm"] = float("nan")
    df["holm"] = False
    for _, idx in df.groupby(["metric", "problem"]).groups.items():
        rej, padj = holm(df.loc[idx, "p_value"])
        df.loc[idx, "holm"], df.loc[idx, "p_holm"] = rej, padj

    # Global family per metric
    df["p_holm_global"] = float("nan")
    df["holm_global"] = False
    for _, idx in df.groupby("metric").groups.items():
        rej, padj = holm(df.loc[idx, "p_value"])
        df.loc[idx, "holm_global"], df.loc[idx, "p_holm_global"] = rej, padj

    cols = ["metric", "problem", "pair", "verdict", "p_value", "p_holm"]
    print("== Per-problem Holm: verdicts that change ==")
    print(df[df["raw"] & ~df["holm"]][cols].to_string(index=False), "\n")
    print("== Global (per-metric) Holm: verdicts that change ==")
    print(df[df["raw"] & ~df["holm_global"]][cols[:-1] + ["p_holm_global"]].to_string(index=False), "\n")

    print("== W/T/L, raw ==\n", wtl_table(df, "raw"), "\n")
    print("== W/T/L, per-problem Holm ==\n", wtl_table(df, "holm"), "\n")

    df.to_csv(TABLES / "holm_adjusted_fraction1.0.csv", index=False)
    print(f"Adjusted p-values written to {TABLES / 'holm_adjusted_fraction1.0.csv'}")


if __name__ == "__main__":
    main()
