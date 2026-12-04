"""Generalized N-way results report: tables (median HV/IGD/IGD+, pairwise Wilcoxon
rank-sum W/T/L), convergence plots, median-run PF-front plots, and allocation-
trajectory case studies for any number of algorithm "sources" (e.g. Algo B alone,
a single Algorithm-A model alone, or all three together for the final comparison).

A source is `Label:Algorithm:ResultsDir`, e.g. "LLM-Phi:A:results/phi4-14b".
Algorithm B is model-independent and lives in its own results/algo-B/ (see
experiments/config.B_RESULTS_DIR); each Algorithm-A model has its own
results/<model>/ (see experiments/config.results_dir_for_model).

With one source: just tables + plots for that source (no W/T/L -- nothing to
compare against yet). With 2+ sources: adds pairwise Wilcoxon rank-sum W/T/L
tables and a type-summary verdict chart for every pair.

Plain IGD is only available at the 100%-budget checkpoint (recomputed from each
run's saved `final_population`, since it wasn't part of the original per-checkpoint
metrics recorded during the sweep); HV and IGD+ are available at all 5 checkpoints.

Usage:
    python analysis/report.py --phase algo-B --source "Algo B:B:results/algo-B"
    python analysis/report.py --phase phi4-14b --source "LLM-Phi:A:results/phi4-14b"
    python analysis/report.py --phase qwen2.5-14b --source "LLM-Qwen:A:results/qwen2.5-14b"
    python analysis/report.py --phase final-3way \\
        --source "Algo B:B:results/algo-B" \\
        --source "LLM-Phi:A:results/phi4-14b" \\
        --source "LLM-Qwen:A:results/qwen2.5-14b"
"""
import argparse
import glob
import itertools
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pymoo.indicators.igd import IGD
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
from scipy.stats import ranksums

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from experiments.config import PROBLEMS, RESULTS_ROOT, Y_SEEDS
from mcmop.problems import build_concepts
from mcmop.reference_pf import ideal_nadir, load_reference_pf

CHECKPOINTS = ["0.2", "0.4", "0.6", "0.8", "1.0"]
METRICS = ["hv", "igd_plus", "igd"]  # igd only populated at the 1.0 checkpoint

TYPE_MAP = {}
for _p in ["MCMOP_I1", "MCMOP_I2", "MCMOP_I3", "MCMOP_I4", "MCMOP_I5", "MCMOP_I6", "MCMOP_I7"]:
    TYPE_MAP[_p] = "Type-I"
for _p in ["MCMOP_II1", "MCMOP_II2", "MCMOP_II3", "MCMOP_II4", "MCMOP_II5", "MCMOP_II6",
           "MCMOP_II7", "MCMOP_II8", "MCMOP_II9"]:
    TYPE_MAP[_p] = "Type-II"
for _p in ["MCMOP_III1", "MCMOP_III2", "MCMOP_III3", "MCMOP_III4", "MCMOP_III5", "MCMOP_III6",
           "MCMOP_III7", "MCMOP_III8", "MCMOP_III9"]:
    TYPE_MAP[_p] = "Type-III"
TYPE_MAP["MCMOP_MCWB"] = "Beam"

# One representative problem per type, plus the flagship MCMOP_I5 trap case and
# the real-world beam problem, for allocation-trajectory case studies.
CASE_STUDY_PROBLEMS = ["MCMOP_I1", "MCMOP_I5", "MCMOP_I6", "MCMOP_II3", "MCMOP_III1", "MCMOP_MCWB"]

GROUP_COLORS_FALLBACK = ["tab:gray", "tab:blue", "tab:orange", "tab:green", "tab:red"]

_ref_pf_cache = {}


def reference_pf(problem: str) -> np.ndarray:
    if problem not in _ref_pf_cache:
        _ref_pf_cache[problem] = load_reference_pf(problem)
    return _ref_pf_cache[problem]


def parse_source(spec: str):
    label, algorithm, results_dir = spec.split(":", 2)
    return label, algorithm.strip().upper(), results_dir


def _igd_at_100(result_json: dict, problem: str) -> float:
    """Recomputes plain IGD (not IGD+) from the run's saved final_population,
    normalized against the same reference PF used for HV/IGD+."""
    fp = result_json.get("final_population")
    if not fp:
        return np.nan
    all_F = np.vstack([np.array(c["F"]) for c in fp])
    nd_idx = NonDominatedSorting().do(all_F, only_non_dominated_front=True)
    F_nd = all_F[nd_idx]

    ref_pf = reference_pf(problem)
    ideal, nadir = ideal_nadir(ref_pf)
    span = nadir - ideal
    span[span == 0] = 1.0
    ref_norm = (ref_pf - ideal) / span
    F_norm = (F_nd - ideal) / span
    return float(IGD(pf=ref_norm)(F_norm))


def load_group(label: str, algorithm: str, results_dir: str) -> pd.DataFrame:
    rows = []
    for path in glob.glob(os.path.join(results_dir, f"*__{algorithm}__seed*.json")):
        with open(path) as f:
            r = json.load(f)
        if r["problem"] not in TYPE_MAP:
            continue
        for frac, m in r["checkpoint_metrics"].items():
            row = {"problem": r["problem"], "type": TYPE_MAP.get(r["problem"], ""),
                   "group": label, "seed": r["seed"], "fraction": frac,
                   "hv": m["hv"], "igd_plus": m["igd_plus"], "igd": np.nan}
            if frac == "1.0":
                row["igd"] = _igd_at_100(r, r["problem"])
            rows.append(row)
    return pd.DataFrame(rows)


def load_all(sources) -> pd.DataFrame:
    frames = [load_group(label, algo, results_dir) for label, algo, results_dir in sources]
    return pd.concat(frames, ignore_index=True)


def wtl_table(df: pd.DataFrame, metric: str, group_a: str, group_b: str,
              alpha: float = 0.05, checkpoints=CHECKPOINTS) -> pd.DataFrame:
    """Pairwise Wilcoxon rank-sum Win/Tie/Loss of group_a vs group_b, matching the
    W/T/L convention used throughout this project (and the source benchmark papers)."""
    higher_better = metric == "hv"
    out = []
    for problem in sorted(df["problem"].unique()):
        for frac in checkpoints:
            sub = df[(df.problem == problem) & (df.fraction == frac)]
            a = sub[sub.group == group_a][metric].dropna().values
            b = sub[sub.group == group_b][metric].dropna().values
            if len(a) == 0 or len(b) == 0:
                continue
            _, p = ranksums(a, b)
            med_a, med_b = np.median(a), np.median(b)
            if p >= alpha:
                verdict = "Tie"
            else:
                a_better = (med_a > med_b) if higher_better else (med_a < med_b)
                verdict = f"{group_a} win" if a_better else f"{group_a} loss"
            out.append({"problem": problem, "type": TYPE_MAP.get(problem, ""), "fraction": frac,
                        "metric": metric, f"median_{group_a}": med_a, f"median_{group_b}": med_b,
                        "p_value": p, "verdict": verdict, "n_a": len(a), "n_b": len(b)})
    return pd.DataFrame(out)


def build_summary100(df: pd.DataFrame, group_labels: list[str]) -> pd.DataFrame:
    """One row per problem: median HV/IGD+/IGD for every group, plus pairwise
    verdicts (only when there's more than one group to compare)."""
    pairs = list(itertools.combinations(group_labels, 2))
    wtl_cache = {}
    if len(pairs) > 0:
        for metric in METRICS:
            for ga, gb in pairs:
                wtl_cache[(metric, ga, gb)] = wtl_table(df, metric, ga, gb, checkpoints=["1.0"])

    rows = []
    problems = sorted(df["problem"].unique(), key=lambda p: (TYPE_MAP.get(p, ""), p))
    for problem in problems:
        sub = df[(df.problem == problem) & (df.fraction == "1.0")]
        row = {"problem": problem, "type": TYPE_MAP.get(problem, "")}
        for metric in METRICS:
            for group in group_labels:
                vals = sub[sub.group == group][metric].dropna().values
                row[f"{metric}_{group.replace(' ', '')}"] = np.median(vals) if len(vals) else np.nan
        for metric in METRICS:
            for ga, gb in pairs:
                wtl = wtl_cache[(metric, ga, gb)]
                match = wtl[wtl.problem == problem]
                col = f"{metric}_{ga.replace(' ', '')}_vs_{gb.replace(' ', '')}"
                row[col] = match.iloc[0]["verdict"] if len(match) else ""
        rows.append(row)
    return pd.DataFrame(rows)


def save_tables(df: pd.DataFrame, group_labels: list[str], out_dir: str) -> pd.DataFrame:
    tables_dir = os.path.join(out_dir, "tables")
    os.makedirs(tables_dir, exist_ok=True)
    pairs = list(itertools.combinations(group_labels, 2))

    for metric in ["hv", "igd_plus"]:
        for ga, gb in pairs:
            wtl = wtl_table(df, metric, ga, gb)
            fname = f"wtl_{metric}_{ga.replace(' ', '')}_vs_{gb.replace(' ', '')}.csv"
            wtl.to_csv(os.path.join(tables_dir, fname), index=False)

    summary = build_summary100(df, group_labels)
    summary.to_csv(os.path.join(tables_dir, "summary_100pct_budget.csv"), index=False)

    if pairs:
        rollup_rows = []
        for metric in ["hv", "igd_plus"]:
            for ga, gb in pairs:
                wtl = wtl_table(df, metric, ga, gb)
                counts = wtl.groupby("type")["verdict"].value_counts().unstack(fill_value=0)
                counts["metric"] = metric
                counts["comparison"] = f"{ga}_vs_{gb}"
                rollup_rows.append(counts.reset_index())
        pd.concat(rollup_rows, ignore_index=True).to_csv(
            os.path.join(tables_dir, "wtl_by_type_summary.csv"), index=False)

    print(f"Tables written to {tables_dir}/")
    return summary


def plot_type_summary(df: pd.DataFrame, group_labels: list[str], out_dir: str):
    pairs = list(itertools.combinations(group_labels, 2))
    if not pairs:
        return
    plots_dir = os.path.join(out_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)
    fig, axes = plt.subplots(2, len(pairs), figsize=(6.5 * len(pairs), 8.5), squeeze=False)
    for row, metric in enumerate(["hv", "igd_plus"]):
        for col, (ga, gb) in enumerate(pairs):
            ax = axes[row][col]
            wtl = wtl_table(df, metric, ga, gb)
            verdict_cols = [f"{ga} win", "Tie", f"{ga} loss"]
            colors = {verdict_cols[0]: "#2f9e44", "Tie": "#e8a33d", verdict_cols[2]: "#c0362c"}
            counts = wtl.groupby("type")["verdict"].value_counts().unstack(fill_value=0)
            counts = counts.reindex(columns=verdict_cols, fill_value=0)
            types = [t for t in ["Type-I", "Type-II", "Type-III", "Beam"] if t in counts.index]
            counts = counts.reindex(types)
            bottom = np.zeros(len(types))
            for v in verdict_cols:
                vals = counts[v].values
                ax.bar(types, vals, bottom=bottom, label=v, color=colors[v])
                bottom += vals
            ax.set_title(f"{metric.upper()}: {ga} vs {gb}")
            ax.set_ylabel("# of (problem, checkpoint) comparisons")
            ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, "type_summary.png"), dpi=130)
    plt.close(fig)


def plot_convergence(df: pd.DataFrame, group_labels: list[str], out_dir: str):
    conv_dir = os.path.join(out_dir, "plots", "convergence")
    os.makedirs(conv_dir, exist_ok=True)
    colors = {g: GROUP_COLORS_FALLBACK[i % len(GROUP_COLORS_FALLBACK)] for i, g in enumerate(group_labels)}
    fracs = [float(f) for f in CHECKPOINTS]
    for problem in sorted(df["problem"].unique()):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
        for ax, metric in zip(axes, ["hv", "igd_plus"]):
            for group in group_labels:
                sub = df[(df.problem == problem) & (df.group == group)]
                if sub.empty:
                    continue
                med = [sub[sub.fraction == f][metric].median() for f in CHECKPOINTS]
                q1 = [sub[sub.fraction == f][metric].quantile(0.25) for f in CHECKPOINTS]
                q3 = [sub[sub.fraction == f][metric].quantile(0.75) for f in CHECKPOINTS]
                ax.plot(fracs, med, label=group, color=colors[group], marker="o")
                ax.fill_between(fracs, q1, q3, color=colors[group], alpha=0.12)
            ax.set_xlabel("Fraction of NFE_max")
            ax.set_ylabel(metric.upper())
            ax.set_title(f"{problem} ({TYPE_MAP.get(problem, '?')}): median {metric}")
            ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(conv_dir, f"{problem}_convergence.png"), dpi=130)
        plt.close(fig)
    print(f"Convergence plots written to {conv_dir}/")


def median_seed(problem: str, algorithm: str, metric: str, results_dir: str) -> int:
    vals = []
    for seed in Y_SEEDS:
        path = os.path.join(results_dir, f"{problem}__{algorithm}__seed{seed}.json")
        if not os.path.exists(path):
            continue
        with open(path) as f:
            r = json.load(f)
        vals.append((seed, r["checkpoint_metrics"]["1.0"][metric]))
    if not vals:
        raise FileNotFoundError(f"No saved results for {problem} {algorithm} in {results_dir}")
    vals.sort(key=lambda x: x[1])
    return vals[len(vals) // 2][0]


def front_from_saved_population(problem: str, algorithm: str, seed: int, metric: str,
                                 results_dir: str) -> dict:
    path = os.path.join(results_dir, f"{problem}__{algorithm}__seed{seed}.json")
    with open(path) as f:
        r = json.load(f)
    all_F = np.vstack([np.array(c["F"]) for c in r["final_population"]])
    labels = np.concatenate([[c["name"]] * len(c["F"]) for c in r["final_population"]])
    nd_idx = NonDominatedSorting().do(all_F, only_non_dominated_front=True)
    return {
        "problem": problem, "algorithm": algorithm, "seed": seed,
        "F_nd": all_F[nd_idx].tolist(), "labels": labels[nd_idx].tolist(),
        "concept_names": r["concept_names"],
        "recomputed_metric": r["checkpoint_metrics"]["1.0"][metric],
    }


def plot_pf_problem(problem: str, fronts: list[dict], metric: str, pf_dir: str):
    concepts = build_concepts(problem)
    ref_pf = reference_pf(problem)
    n_obj = concepts[0].n_obj
    concept_names = fronts[0]["front"]["concept_names"]
    cmap = plt.get_cmap("tab10")
    color_map = {name: cmap(i % 10) for i, name in enumerate(concept_names)}
    os.makedirs(pf_dir, exist_ok=True)
    n = len(fronts)

    if n_obj == 2:
        fig, axes = plt.subplots(1, n, figsize=(5.7 * n, 5.4), sharex=True, sharey=True, squeeze=False)
        for ax, entry in zip(axes[0], fronts):
            front = entry["front"]
            F = np.array(front["F_nd"])
            labels = np.array(front["labels"])
            ax.scatter(ref_pf[:, 0], ref_pf[:, 1], s=6, c="lightgray", label="True PF", zorder=1)
            for name in concept_names:
                mask = labels == name
                if mask.any():
                    ax.scatter(F[mask, 0], F[mask, 1], s=20, label=name,
                               color=color_map[name], zorder=2, edgecolors="none")
            ax.set_title(f"{entry['label']} (median {metric}, seed={front['seed']})")
            ax.set_xlabel("f1")
            ax.set_ylabel("f2")
            ax.legend(fontsize=7, loc="best")
        fig.suptitle(problem)
    else:
        fig = plt.figure(figsize=(5.9 * n, 6.5))
        for i, entry in enumerate(fronts):
            front = entry["front"]
            ax = fig.add_subplot(1, n, i + 1, projection="3d")
            F = np.array(front["F_nd"])
            labels = np.array(front["labels"])
            ax.scatter(ref_pf[:, 0], ref_pf[:, 1], ref_pf[:, 2], s=4, c="lightgray", label="True PF")
            for name in concept_names:
                mask = labels == name
                if mask.any():
                    ax.scatter(F[mask, 0], F[mask, 1], F[mask, 2], s=16, label=name,
                               color=color_map[name])
            ax.set_title(f"{entry['label']} (median {metric}, seed={front['seed']})")
            ax.legend(fontsize=6, loc="best")
        fig.suptitle(problem)

    fig.tight_layout()
    fig.savefig(os.path.join(pf_dir, f"{problem}_pf_fronts.png"), dpi=130)
    plt.close(fig)


def plot_pf_fronts(sources, out_dir: str, metric: str):
    pf_dir = os.path.join(out_dir, "plots", "pf_fronts")
    problems = [p for p in PROBLEMS if p in TYPE_MAP]
    n_done = 0
    for problem in problems:
        fronts = []
        missing = False
        for label, algorithm, results_dir in sources:
            try:
                seed = median_seed(problem, algorithm, metric, results_dir)
                front = front_from_saved_population(problem, algorithm, seed, metric, results_dir)
            except FileNotFoundError:
                print(f"SKIP {problem} {label}: no saved results in {results_dir}")
                missing = True
                break
            fronts.append({"label": label, "front": front})
        if missing:
            continue
        plot_pf_problem(problem, fronts, metric, pf_dir)
        n_done += 1
    print(f"{n_done}/{len(problems)} PF-front plots written to {pf_dir}/")


def plot_allocation_case_study(sources, problem: str, seed: int, out_dir: str):
    plots_dir = os.path.join(out_dir, "plots", "case_studies")
    os.makedirs(plots_dir, exist_ok=True)
    n = len(sources)
    fig, axes = plt.subplots(1, n, figsize=(5.5 * n, 4.5), sharey=True, squeeze=False)
    any_found = False
    for ax, (label, algorithm, results_dir) in zip(axes[0], sources):
        path = os.path.join(results_dir, f"{problem}__{algorithm}__seed{seed}.json")
        if not os.path.exists(path):
            ax.set_title(f"{label} (no data)")
            continue
        any_found = True
        with open(path) as f:
            r = json.load(f)
        names = r["concept_names"]
        traj = np.array([h["pop_sizes"] for h in r["allocation_trajectory"]])
        cycles = [h["cycle"] for h in r["allocation_trajectory"]]
        for i, name in enumerate(names):
            ax.plot(cycles, traj[:, i], label=name)
        ax.set_title(label)
        ax.set_xlabel("Cycle")
        ax.legend(fontsize=7)
    axes[0][0].set_ylabel("Population size")
    if not any_found:
        plt.close(fig)
        return
    fig.suptitle(f"{problem} (seed={seed}): per-concept population size over cycles")
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, f"{problem}_seed{seed}_allocation_case_study.png"), dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter,
                                      description=__doc__)
    parser.add_argument("--phase", required=True,
                         help="Output subfolder name under results/, e.g. algo-B, "
                              "phi4-14b, qwen2.5-14b, final-3way.")
    parser.add_argument("--source", action="append", required=True, dest="sources",
                         help='Repeatable. "Label:Algorithm:ResultsDir", e.g. '
                              '"LLM-Phi:A:results/phi4-14b".')
    parser.add_argument("--metric", choices=["hv", "igd_plus"], default="igd_plus",
                         help="Metric used to pick each problem's median-run seed for "
                              "PF-front plots and case studies.")
    args = parser.parse_args()

    sources = [parse_source(s) for s in args.sources]
    group_labels = [label for label, _, _ in sources]
    out_dir = os.path.join(RESULTS_ROOT, args.phase)

    print(f"Phase: {args.phase}  ->  {out_dir}")
    for label, algo, results_dir in sources:
        print(f"  {label}: algorithm={algo}, results_dir={results_dir}")

    df = load_all(sources)
    print(f"Loaded {len(df)} (problem,group,seed,checkpoint) rows across "
          f"{df['problem'].nunique()} problems.")
    if not len(df):
        print("No results found -- run experiments/run_experiment.py first.")
        return

    save_tables(df, group_labels, out_dir)
    plot_type_summary(df, group_labels, out_dir)
    plot_convergence(df, group_labels, out_dir)
    plot_pf_fronts(sources, out_dir, args.metric)
    for problem in CASE_STUDY_PROBLEMS:
        plot_allocation_case_study(sources, problem, seed=1, out_dir=out_dir)

    print(f"\nAll done. See {out_dir}/tables/ and {out_dir}/plots/.")


if __name__ == "__main__":
    main()
