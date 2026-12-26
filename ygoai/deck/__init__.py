"""Offline deck analysis, multivariate hypergeometric pre-filter, and meta-game solvers."""
from .hypergeom import (
    ARCHETYPE_SPECS,
    STAPLE_CANDIDATE_CODES,
    analyze_opening_hand,
    auto_archetype_spec,
    build_arch_tags,
)
from .meta_game import (
    psro_best_response,
    replicator_dynamics,
    solve_alpha_rank,
    solve_nash_zero_sum,
)

__all__ = [
    "ARCHETYPE_SPECS",
    "STAPLE_CANDIDATE_CODES",
    "analyze_opening_hand",
    "auto_archetype_spec",
    "build_arch_tags",
    "psro_best_response",
    "replicator_dynamics",
    "solve_alpha_rank",
    "solve_nash_zero_sum",
]

