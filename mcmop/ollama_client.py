"""Thin REST client for local Ollama structured-output calls."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
import requests

logger = logging.getLogger(__name__)

OLLAMA_HOST = "http://localhost:11434"

ALLOCATION_SCHEMA_TEMPLATE = {
    "type": "object",
    "properties": {
        "weights": {
            "type": "array",
            "items": {"type": "number", "minimum": 0},
        },
        "rationale": {"type": "string"},
    },
    "required": ["weights", "rationale"],
}

SYSTEM_PROMPT = """You are an expert allocator for a multi-concept multi-objective \
evolutionary optimization run. Several competing design "concepts" are each being \
evolved by an independent NSGA-II population. Your job: given the state of the search \
so far, propose a relative allocation weight for each concept's population size in the \
next cycle. Concepts you believe are more likely to contribute to the final combined \
Pareto front (now or with more evaluations) should get higher weights. Be especially \
careful not to starve a concept purely because it looks weak early -- some concepts \
start slow (e.g. due to a harder-to-converge landscape) but are the true optimum given \
enough resources; look for trends rather than only the current snapshot. Each concept \
includes "ideal_distance_history": its recent trend of (normalized) distance from the \
shared ideal point, independent of its current share of the combined front. A shrinking \
distance means the concept is still making real progress and may be worth protecting \
even at a low current share; a flat, non-shrinking distance over several cycles means it \
has likely plateaued and is safe to deprioritize even if it once looked promising. A \
concept with a low share AND a flat distance trend is a genuinely safe concept to starve; \
a low share with a still-shrinking distance is the case to protect. A hard floor and \
total-budget \
conservation are enforced by the calling code regardless of your weights, so you do not \
need to worry about exact bookkeeping -- just express relative merit. Respond with a \
JSON object: "weights" (one non-negative number per concept, in the order given, \
higher = more resources) and a brief "rationale" (1-3 sentences)."""


@dataclass
class AllocationResponse:
    weights: Optional[np.ndarray]
    rationale: str
    success: bool
    error: Optional[str] = None


def call_ollama_allocator(state_summary: dict, n_concepts: int, model: str = "qwen2.5:14b",
                           temperature: float = 0.2, seed: Optional[int] = None,
                           timeout: float = 180.0, host: str = OLLAMA_HOST) -> AllocationResponse:
    schema = dict(ALLOCATION_SCHEMA_TEMPLATE)
    schema["properties"] = dict(schema["properties"])
    schema["properties"]["weights"] = dict(schema["properties"]["weights"],
                                            minItems=n_concepts, maxItems=n_concepts)

    options = {"temperature": temperature}
    if seed is not None:
        options["seed"] = int(seed)

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(state_summary)},
        ],
        "format": schema,
        "options": options,
        "stream": False,
    }

    try:
        r = requests.post(f"{host}/api/chat", json=payload, timeout=timeout)
        r.raise_for_status()
        content = r.json()["message"]["content"]
        parsed = json.loads(content)
        weights = np.asarray(parsed["weights"], dtype=float)
        rationale = str(parsed.get("rationale", ""))

        if weights.shape != (n_concepts,) or not np.all(np.isfinite(weights)) or np.any(weights < 0):
            return AllocationResponse(None, rationale, False,
                                       error=f"malformed weights: {weights}")
        return AllocationResponse(weights, rationale, True)
    except Exception as e:  # noqa: BLE001 - any failure mode falls back gracefully
        logger.warning("Ollama allocation call failed: %s", e)
        return AllocationResponse(None, "", False, error=str(e))
