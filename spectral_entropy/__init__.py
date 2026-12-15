"""
spectral_entropy: Spectral Inconsistency Entropy and Combinatorial Hodge Diagnostics
for Pairwise Comparison Graphs.
"""

from .hodge_entropy import (
    HodgeOperators,
    SpectralEntropyResult,
    build_hodge_operators,
    compute_spectral_entropy,
    verify_complete_graph_degeneracy,
    single_edge_spectral_profile,
    systemic_spectral_capacity,
    localize_corrupted_edge,
    exact_single_fault_localization_accuracy,
    compute_roc_auc,
    run_matched_rho_benchmark,
    audit_comparison_graph,
    run_graph_edit_distance_curve,
    run_edit_distance_experiment,
)
from .datasets import (
    load_chatbot_arena_55k,
    load_nfl_regular_season,
    load_preflib_sushi,
)

__all__ = [
    "HodgeOperators",
    "SpectralEntropyResult",
    "build_hodge_operators",
    "compute_spectral_entropy",
    "verify_complete_graph_degeneracy",
    "single_edge_spectral_profile",
    "systemic_spectral_capacity",
    "localize_corrupted_edge",
    "exact_single_fault_localization_accuracy",
    "compute_roc_auc",
    "run_matched_rho_benchmark",
    "audit_comparison_graph",
    "run_graph_edit_distance_curve",
    "run_edit_distance_experiment",
    "load_chatbot_arena_55k",
    "load_nfl_regular_season",
    "load_preflib_sushi",
]
