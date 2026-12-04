"""Full-scale experiment configuration (Y=31 seeds, matching the source papers' convention)."""
import os

PROBLEMS = [
    "MCMOP_I1", "MCMOP_I2", "MCMOP_I3", "MCMOP_I4", "MCMOP_I5", "MCMOP_I6", "MCMOP_I7",
    "MCMOP_II1", "MCMOP_II2", "MCMOP_II3", "MCMOP_II4", "MCMOP_II5", "MCMOP_II6",
    "MCMOP_II7", "MCMOP_II8", "MCMOP_II9",
    "MCMOP_III1", "MCMOP_III2", "MCMOP_III3", "MCMOP_III4", "MCMOP_III5", "MCMOP_III6",
    "MCMOP_III7", "MCMOP_III8", "MCMOP_III9",
    "MCMOP_MCWB",
]  # all 25 bi-objective MCMOP problems (Table 3/4) + MCMOP_MCWB (real constrained
   # welded-beam problem, Kenny/Ray/Singh EMO'25) = 26 bi-objective problems.
   # MCMOP_III10 (the one tri-objective problem) is intentionally excluded -- this
   # suite is bi-objective only.
Y_SEEDS = list(range(1, 32))          # 31 independent runs
M_GENERATIONS = 10                     # generations per cycle
K_INIT = 10                            # N_i_init = K * n_i
OLLAMA_MODEL = "qwen2.5:14b"            # default; override with --model on the CLI
ALGORITHMS = ["B", "A"]

RESULTS_ROOT = os.path.join(os.path.dirname(__file__), "..", "results")
RESULTS_ROOT = os.path.abspath(RESULTS_ROOT)


def sanitize_model_name(model: str) -> str:
    """Turn an Ollama model tag (e.g. "qwen3.6:35b-mlx") into a filesystem-safe,
    human-readable folder name (e.g. "qwen3.6-35b-mlx")."""
    return model.replace(":", "-").replace("/", "-")


def results_dir_for_model(model: str) -> str:
    """Each model gets its own self-contained results folder for its Algorithm-A
    runs, so runs for different models never collide and are easy to tell apart
    at a glance -- e.g. results/qwen2.5-14b/, results/phi4-14b/."""
    return os.path.join(RESULTS_ROOT, sanitize_model_name(model))


B_RESULTS_DIR = os.path.join(RESULTS_ROOT, "algo-B")
# Algorithm B never touches an LLM, so it doesn't belong under any model folder --
# it's run exactly once (26 problems x 31 seeds) and reused as the shared baseline
# for every Algorithm-A model comparison, rather than being duplicated per model.


N_WORKERS = min(16, max(1, (os.cpu_count() or 4) - 2))  # for CPU-bound Algorithm-B runs
N_WORKERS_LLM = 8   # must match (or be <=) Ollama's OLLAMA_NUM_PARALLEL, else requests
                     # queue past the client timeout and silently fall back to r_i
