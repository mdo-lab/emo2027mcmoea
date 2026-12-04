"""Parallel, resumable experiment runner: (problem x seed x algorithm) -> results/*.json

Algorithm B is model-independent and is run exactly once into the shared
results/algo-B/ folder. Algorithm A is run per-model into its own
results/{sanitized_model}/ folder. Use --algorithms to pick which one(s) a given
invocation runs.

Usage:
    python experiments/run_experiment.py --algorithms B                     # shared Algo-B sweep -> results/algo-B/
    python experiments/run_experiment.py --algorithms A --model phi4:14b    # -> results/phi4-14b/
    python experiments/run_experiment.py --algorithms A --model qwen2.5:14b # -> results/qwen2.5-14b/
"""
import argparse
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from experiments.config import (ALGORITHMS, B_RESULTS_DIR, K_INIT, M_GENERATIONS,
                                 N_WORKERS, N_WORKERS_LLM, OLLAMA_MODEL, PROBLEMS,
                                 results_dir_for_model, Y_SEEDS)
from mcmop.allocator_a import make_llm_allocator
from mcmop.mco_framework import allocator_b, run_mco
from mcmop.metrics import compute_checkpoint_metrics
from mcmop.problems import NFE_MULTIPLIER, build_concepts
from mcmop.reference_pf import load_reference_pf


def result_path(problem: str, algorithm: str, seed: int, results_dir: str) -> str:
    return os.path.join(results_dir, f"{problem}__{algorithm}__seed{seed}.json")


def llm_log_path(problem: str, algorithm: str, seed: int, results_dir: str) -> str:
    return os.path.join(results_dir, f"{problem}__{algorithm}__seed{seed}__llm_log.jsonl")


def run_one(problem: str, algorithm: str, seed: int, model: str, results_dir: str,
            timeout: float = 180.0) -> dict:
    concepts = build_concepts(problem)
    sum_n_init = sum(K_INIT * c.n_var for c in concepts)
    nfe_max = NFE_MULTIPLIER[problem] * sum_n_init

    reference_pf = load_reference_pf(problem)  # fixed, pre-generated ref set (Ref-gen-PF-all/)

    llm_records = []
    if algorithm == "B":
        allocator_fn = allocator_b
    else:
        allocator_fn = make_llm_allocator(nfe_max=nfe_max, model=model, base_seed=seed,
                                           timeout=timeout, log_fn=llm_records.append)

    t0 = time.time()
    res = run_mco(concepts, nfe_max=nfe_max, M=M_GENERATIONS, K=K_INIT, seed=seed,
                  allocator_fn=allocator_fn)
    elapsed = time.time() - t0

    checkpoint_metrics = compute_checkpoint_metrics(res, reference_pf)

    final_population = [
        {"name": s.concept.name, "X": s.X.tolist(), "F": s.F.tolist(), "CV": s.CV.tolist()}
        for s in res.final_states
    ]

    result = {
        "problem": problem,
        "algorithm": algorithm,
        "seed": seed,
        "model": model if algorithm == "A" else None,
        "nfe_max": nfe_max,
        "n_cycles": len(res.history),
        "elapsed_sec": elapsed,
        "checkpoint_metrics": {str(k): v for k, v in checkpoint_metrics.items()},
        "allocation_trajectory": res.history,
        "concept_names": [c.name for c in concepts],
        "final_population": final_population,
    }

    os.makedirs(results_dir, exist_ok=True)
    with open(result_path(problem, algorithm, seed, results_dir), "w") as f:
        json.dump(result, f)

    if llm_records:
        with open(llm_log_path(problem, algorithm, seed, results_dir), "w") as f:
            for rec in llm_records:
                f.write(json.dumps(rec) + "\n")

    return {"problem": problem, "algorithm": algorithm, "seed": seed,
            "elapsed": elapsed, "n_cycles": len(res.history)}


def _worker(task):
    problem, algorithm, seed, model, results_dir, timeout = task
    try:
        return run_one(problem, algorithm, seed, model, results_dir, timeout)
    except Exception as e:  # noqa: BLE001
        return {"problem": problem, "algorithm": algorithm, "seed": seed,
                "error": str(e), "traceback": traceback.format_exc()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algorithms", default=",".join(ALGORITHMS),
                         help="Comma-separated subset of {A,B} to run this invocation "
                              "(default: both, legacy behavior). B is model-independent "
                              "and always writes to the shared results/algo-B/ folder "
                              "regardless of --model; A writes to results/<model>/.")
    parser.add_argument("--model", default=OLLAMA_MODEL,
                         help=f"Ollama model tag for Algorithm A (default: {OLLAMA_MODEL}). "
                              f"Results are written to results/<sanitized-model-name>/. "
                              f"Ignored if --algorithms doesn't include A.")
    parser.add_argument("--timeout", type=float, default=180.0,
                         help="Per-call Ollama client timeout in seconds (default: 180). "
                              "Raise this for bigger/slower models if you see 'Read timed out' "
                              "errors in the log -- those mean a cycle silently fell back to "
                              "Algorithm B's rule instead of using the LLM.")
    args = parser.parse_args()
    algorithms = [a.strip().upper() for a in args.algorithms.split(",") if a.strip()]
    model = args.model
    a_results_dir = results_dir_for_model(model)

    tasks_b, tasks_a = [], []
    if "B" in algorithms:
        os.makedirs(B_RESULTS_DIR, exist_ok=True)
        for problem in PROBLEMS:
            for seed in Y_SEEDS:
                if not os.path.exists(result_path(problem, "B", seed, B_RESULTS_DIR)):
                    tasks_b.append((problem, "B", seed, model, B_RESULTS_DIR, args.timeout))
    if "A" in algorithms:
        os.makedirs(a_results_dir, exist_ok=True)
        for problem in PROBLEMS:
            for seed in Y_SEEDS:
                if not os.path.exists(result_path(problem, "A", seed, a_results_dir)):
                    tasks_a.append((problem, "A", seed, model, a_results_dir, args.timeout))

    total_all = len(PROBLEMS) * len(algorithms) * len(Y_SEEDS)
    total_remaining = len(tasks_b) + len(tasks_a)
    print(f"Algorithms: {algorithms}  Model: {model}")
    if tasks_b or "B" in algorithms:
        print(f"  B -> {B_RESULTS_DIR}")
    if tasks_a or "A" in algorithms:
        print(f"  A -> {a_results_dir}")
    print(f"per-call timeout: {args.timeout}s")
    print(f"{total_remaining} / {total_all} runs remaining (others already on disk). "
          f"B pool={N_WORKERS} workers (CPU-bound), A pool={N_WORKERS_LLM} workers "
          f"(capped to match Ollama's num_parallel, so requests don't queue past the "
          f"client timeout and silently fall back to r_i).")

    if not tasks_b and not tasks_a:
        print("Nothing to do.")
        return

    done = 0
    t_start = time.time()
    # Two separate pools: B is CPU-bound and can use many workers; A is LLM-bound and
    # MUST be capped at (or below) Ollama's OLLAMA_NUM_PARALLEL, otherwise requests
    # queue longer than the client timeout and silently fall back to Algorithm B's rule.
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex_b, \
         ProcessPoolExecutor(max_workers=N_WORKERS_LLM) as ex_a:
        futures = {ex_b.submit(_worker, t): t for t in tasks_b}
        futures.update({ex_a.submit(_worker, t): t for t in tasks_a})
        for fut in as_completed(futures):
            r = fut.result()
            done += 1
            elapsed_total = time.time() - t_start
            if "error" in r:
                print(f"[{done}/{total_remaining}] FAILED {r['problem']} {r['algorithm']} "
                      f"seed={r['seed']}: {r['error']}")
            else:
                print(f"[{done}/{total_remaining}] {r['problem']} {r['algorithm']} "
                      f"seed={r['seed']} cycles={r['n_cycles']} took={r['elapsed']:.1f}s "
                      f"(total wall={elapsed_total:.0f}s)")

    print(f"Done. Total wall time: {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
