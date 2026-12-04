# LLM-Guided Resource Allocation in Multi-Concept Multi-Objective Optimization

Code and data accompanying the paper:

> H. K. Singh and T. Ray, "LLM-Guided Resource Allocation in Multi-Concept
> Multi-Objective Optimization", *Evolutionary Multi-Criterion Optimization
> (EMO 2027)*, Lecture Notes in Computer Science, Springer.

The repository contains the multi-concept optimization framework,
the baseline ND-share allocator (MCMOEA), the LLM-guided allocator
(LLM-MCMOEA), the 25 benchmark MCMOPs and the multi-concept welded beam
problem, the reference Pareto fronts, the raw results of all 2,418 runs, and the tables and plots used in the paper.

## Naming used in the code vs. the paper

The code was developed with internal algorithm labels that differ from the paper:

| Paper | Code flag / folder | Result folder | Label in `results/final-3way-paper` |
|---|---|---|---|
| MCMOEA (baseline, ND-share allocation) | `--algorithms B` | `results/algo-B` | `MCMOEA` |
| LLM-MCMOEA with Phi-4 14B | `--algorithms A --model phi4:14b` | `results/phi4-14b` | `LLM-Phi` |
| LLM-MCMOEA with Qwen2.5 14B | `--algorithms A --model qwen2.5:14b` | `results/qwen2.5-14b` | `LLM-Qwen` |

In the code and the raw result files, the baseline is algorithm `B` and the
LLM-guided allocator is algorithm `A`. The labels used in the tables and plots
are set by the `--source` arguments of `analysis/report.py` (step 3 below).

## Repository layout

```
mcmop/                  Core library
  mco_framework.py        Cycle-based MCO loop, ND-share allocator, apportionment
  allocator_a.py          LLM allocator: state summary and system prompt
  ollama_client.py        Ollama structured-output (JSON schema) client
  problems.py             The 25 MCMOP instances (concepts, scaling, NFE multipliers)
  custom_problems.py      Functions re-implemented from PlatEMO (CDTLZ2, IDTLZ2, MaF1, MaF4, UF5-UF7)
  mcwb*.py                Multi-concept welded beam (MCWB) concepts and helpers
  momc_problem.py         Multi-concept problem wrapper
  metrics.py              HV / IGD / IGD+ at budget checkpoints
  reference_pf.py         Reference-front construction (DSS subset selection)
  reference_pf_files/     101-point reference fronts used for all indicators
  pf_files/               MCWB per-concept fronts
experiments/
  config.py               Problems, seeds (31), generations per cycle, K, paths
  run_experiment.py       Runs all problem x seed x algorithm combinations (resumable)
analysis/
  report.py               Indicator tables, Wilcoxon win/tie/loss, plots
Ref-gen-PF-all/         Script (and record) for generating the MCMOP reference fronts
Ref-gen-PF-beam/        Script (and record) for generating the MCWB reference fronts
results/
  algo-B.zip              Baseline MCMOEA runs (one JSON per problem and seed)
  phi4-14b.zip            LLM-MCMOEA (Phi-4) runs + per-cycle LLM logs (*__llm_log.jsonl)
  qwen2.5-14b.zip         LLM-MCMOEA (Qwen2.5) runs + per-cycle LLM logs
  final-3way-paper/       Tables and plots reported in the paper
    holm_correction.py      Holm-corrected Wilcoxon verdicts (Table 3)
  run_log_*.txt           Console logs of the three experiment sweeps
```

The raw results are provided as zip archives to keep the number of files
manageable. Before running the analysis (steps 3 and 4 below), extract each
archive into a folder of the same name under `results/`, e.g.:

```
cd results
unzip algo-B.zip -d algo-B
unzip phi4-14b.zip -d phi4-14b
unzip qwen2.5-14b.zip -d qwen2.5-14b
```

On Windows, right-click each archive, choose "Extract All…", and keep the
suggested destination folder (`results\algo-B`, etc.).

Each run JSON stores the checkpoint indicators (HV, IGD+) at 20/40/60/80/100%
of the budget, the per-cycle allocation history and the wall-clock time. Each
`*__llm_log.jsonl` stores, for every cycle, the weights and rationale returned
by the LLM, whether the call succeeded, and any error or fallback.

## Requirements

- Python 3.13 (experiments in the paper used Python 3.13.12)
- Packages in `requirements.txt` (pymoo 0.6.2 was used in the paper)
- For LLM-MCMOEA only: [Ollama](https://ollama.com) (0.31.2 used in the paper)
  serving the models `phi4:14b` and `qwen2.5:14b` at `http://localhost:11434`

```
pip install -r requirements.txt
ollama pull phi4:14b
ollama pull qwen2.5:14b
```

## Reproducing the experiments

All commands are run from the repository root. Each sweep is resumable: runs
whose result file already exists are skipped. To rerun from scratch, move or
delete the corresponding results folder first.

**1. Baseline MCMOEA** (CPU only, 26 problems x 31 seeds = 806 runs)

```
python experiments/run_experiment.py --algorithms B
```

**2. LLM-MCMOEA with Phi-4 14B and Qwen2.5 14B** (806 runs each)

```
python experiments/run_experiment.py --algorithms A --model phi4:14b
python experiments/run_experiment.py --algorithms A --model qwen2.5:14b
```

The LLM temperature is 0.2 and the per-cycle seed is
`base_seed * 10^5 + cycle`. Each LLM call has a 180 s timeout, as in the
paper. If a call fails or times out, that cycle falls back to the baseline
ND-share rule and the run log reports the error (e.g. "Read timed out"). To
avoid fallbacks:

- Load the model before starting a sweep, e.g. `ollama run qwen2.5:14b "hi"`,
  as the first call otherwise includes model loading time.
- The LLM sweeps use 8 parallel workers; set Ollama's `OLLAMA_NUM_PARALLEL`
  to at least 8 so that requests do not queue beyond the timeout.
- On slower hardware, check the run log for "Read timed out" and, if needed,
  raise the timeout based on the observed call times, e.g. `--timeout 300`.
  Successful calls are unaffected by this setting.

**3. Three-way comparison, tables and plots**

```
python analysis/report.py --phase final-3way-paper \
    --source "MCMOEA:B:results/algo-B" \
    --source "LLM-Phi:A:results/phi4-14b" \
    --source "LLM-Qwen:A:results/qwen2.5-14b"
```

This writes the indicator summaries, per-problem and per-checkpoint Wilcoxon
rank-sum win/tie/loss tables, and the convergence and Pareto-front plots to
`results/final-3way-paper/`.

**4. Holm correction (Table 3 of the paper)**

```
python results/final-3way-paper/holm_correction.py
```

Applies the Holm procedure (via `statsmodels.stats.multitest.multipletests`)
to the three pairwise comparisons on each problem at the final budget, prints
the corrected win/tie/loss counts, and writes the adjusted p-values to
`results/final-3way-paper/tables/holm_adjusted_fraction1.0.csv`.

**Reference fronts** are already included. To regenerate them:

```
python Ref-gen-PF-beam/generate_reference_pf.py   # MCWB per-concept fronts
python Ref-gen-PF-all/generate_reference_pf.py    # 101-point fronts for all 26 problems
```

## Reproducibility

- **Baseline (MCMOEA):** runs are deterministic for a given seed on a given
  platform. Across operating systems, CPU architectures and library versions,
  individual runs can differ, because small floating-point differences change
  survival decisions and the search diverges from there. The results remain
  statistically consistent: rerunning 31 seeds on Windows (x86) gave no
  significant difference (Wilcoxon rank-sum, p > 0.1) from the stored runs
  produced on macOS (Apple Silicon).
- **LLM-MCMOEA:** in addition, LLM outputs can vary with hardware, Ollama
  version and model build, even with a fixed seed and temperature, so
  individual runs are not expected to repeat exactly on another machine. The
  per-cycle logs (`*__llm_log.jsonl`) record the exact allocation decisions
  behind the reported results.
- **Analysis:** the tables in `results/final-3way-paper/tables` are regenerated
  exactly from the stored run files by `analysis/report.py` (step 3) and
  `holm_correction.py` (step 4).

## Notes

- The benchmark problems are reconstructed from Niloy et al.'s MCMOP suite.
  Base functions come from pymoo where available and are otherwise
  re-implemented from PlatEMO. WFG instances use the variable counts stated in
  the paper because of pymoo's WFG parameter constraints.
- The MCWB problem follows Kenny, Ray and Singh (EMO 2025), and the concept
  definitions are adapted from their published package
  (https://www.mdolab.net/Ray/Research-Data/mcwb_problem.zip, October 2024
  version). One correction was made: the second moment of area of the tapered
  channel concept (`MCWB_TaperedChannel.calculate_moment_of_inertia`). The
  original expression added a term to the solid rectangle, so the section came
  out stiffer than a solid block (and equal to it when there is no taper). The
  corrected expression subtracts the area between the flanges, whose height
  varies linearly from the web to the tip:
  `Ix = b*h^3/12 - (b - t)/48 * (X^4 - Y^4)/(X - Y)`, with `X = h - 2u` and
  `Y = h - 2v`, written in expanded form to avoid division by zero when
  `u = v`. The weld-height upper bound of the equilateral T-beam now refers to
  `a_max` instead of `t_max`; both equal 0.25 m, so this has no numerical
  effect. All other constants, bounds, objectives and constraints are
  unchanged. The per-concept reference fronts in `mcmop/pf_files` were
  regenerated with the corrected definitions (`Ref-gen-PF-beam/`) and differ
  from those in the original package.
- Wall-clock times in the run JSONs were measured on an Apple MacBook Pro
  (M5 Max, 128 GB RAM).

## Citation

If you use this code or data, please cite the paper above. GitHub's "Cite
this repository" button (from `CITATION.cff`) provides the reference.

## License

This repository (code, data, results, tables and figures) is licensed under the
[Creative Commons Attribution-NonCommercial 4.0 International License
(CC BY-NC 4.0)](https://creativecommons.org/licenses/by-nc/4.0/). You may use,
share and adapt it for non-commercial purposes, including research and
teaching, with appropriate credit, which should include a citation of the
paper above. See [LICENSE](LICENSE) for the full terms. For commercial use,
please contact the authors.
