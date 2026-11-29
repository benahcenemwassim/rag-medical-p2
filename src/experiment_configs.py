"""Definitions of the five experiment configurations (B0, B1, C1, C2, C3).

This file only says WHAT distinguishes the configurations. How they are run is
in pipeline.py, and how they are measured is in evaluate.py.

B0 is special: it bypasses retrieval and the pipeline and calls
generate.generate_plain() (no context, no citations, no gate).
"""

import config

CONFIGS = {
    "B0": {"model": config.DEFAULT_LLM, "retrieval": "none",          "k": 0,            "use_refusal_gate": False},
    "B1": {"model": config.DEFAULT_LLM, "retrieval": "dense",         "k": config.TOP_K, "use_refusal_gate": False},
    "C1": {"model": config.DEFAULT_LLM, "retrieval": "dense",         "k": config.TOP_K, "use_refusal_gate": True},
    "C2": {"model": config.DEFAULT_LLM, "retrieval": "hybrid",        "k": config.TOP_K, "use_refusal_gate": True},
    "C3": {"model": config.DEFAULT_LLM, "retrieval": "hybrid_rerank", "k": config.TOP_K, "use_refusal_gate": True},
}