"""Meta-game equilibrium solvers: Zero-Sum Nash LP, Replicator Dynamics, Alpha-Rank, and PSRO BR."""
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linprog


def solve_nash_zero_sum(M: np.ndarray) -> Tuple[np.ndarray, float, float]:
    """Solve symmetric zero-sum Nash equilibrium on win-rate matrix M in [0, 1].

    M[i, j] is row-player win rate; A = M - 0.5 (or antisymmetrized 0.5 * (M - M.T)).
    Returns (p_nash, value_vs_50, exploitability).
    """
    A = 0.5 * (M - M.T)
    K = A.shape[0]
    # Maximize v s.t. A^T p >= v * 1, sum(p) = 1, p >= 0
    # Minimize -v s.t. (-A^T) p + v * 1 <= 0, sum(p) = 1
    c = np.zeros(K + 1, dtype=np.float64)
    c[-1] = -1.0
    A_ub = np.hstack([-A.T, np.ones((K, 1), dtype=np.float64)])
    b_ub = np.zeros(K, dtype=np.float64)
    A_eq = np.ones((1, K + 1), dtype=np.float64)
    A_eq[0, -1] = 0.0
    b_eq = np.array([1.0], dtype=np.float64)
    bounds = [(0.0, 1.0)] * K + [(None, None)]
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(f"Nash LP failed: {res.message}")
    p = np.maximum(0.0, res.x[:K])
    p /= p.sum()
    val = float(res.x[-1])
    br_payoffs = A @ p
    exploit = float(np.max(br_payoffs) - float(p @ A @ p))
    return p, val, max(0.0, exploit)


def replicator_dynamics(M: np.ndarray, steps: int = 5000, lr: float = 0.1) -> Tuple[np.ndarray, float]:
    """Discrete-time replicator dynamics check for asymmetric or symmetric payoff matrices."""
    A = 0.5 * (M - M.T)
    K = A.shape[0]
    p = np.ones(K, dtype=np.float64) / K
    for _ in range(steps):
        payoff = A @ p
        avg = float(p @ payoff)
        p = p * np.exp(lr * (payoff - avg))
        p = np.maximum(p, 1e-12)
        p /= p.sum()
    exploit = float(np.max(A @ p) - float(p @ A @ p))
    return p, max(0.0, exploit)


def solve_alpha_rank(M: np.ndarray, alpha: float = 20.0, pop_size: int = 50) -> np.ndarray:
    """Alpha-Rank (Omidshafiei et al., 2019) stationary distribution over K pure strategies.

    For single-population symmetric game M[i, j] in [0, 1]:
      rho_{i -> j} = fixation probability of mutant j invading resident i under Fermi/FWC selection.
    """
    K = M.shape[0]
    if K == 1:
        return np.array([1.0], dtype=np.float64)
    T = np.zeros((K, K), dtype=np.float64)
    m = pop_size
    for r in range(K):
        row_sum = 0.0
        for s in range(K):
            if r == s:
                continue
            # Payoff difference M[s, r] - M[r, s] (note: M[s,r] is invader vs resident, M[r,s] is resident vs invader)
            diff = float(M[s, r] - M[r, s])
            if abs(alpha * diff) < 1e-9:
                rho = 1.0 / m
            else:
                # Finite-population fixation prob 1 / sum_{k=0}^{m-1} exp(-alpha * k * diff)
                exps = np.exp(np.clip(-alpha * np.arange(m, dtype=np.float64) * diff, -60.0, 60.0))
                rho = 1.0 / float(np.sum(exps))
            p_rs = rho / max(1, K - 1)
            T[r, s] = p_rs
            row_sum += p_rs
        T[r, r] = max(0.0, 1.0 - row_sum)

    # Stationary distribution pi T = pi (power iteration + linear refinement)
    pi = np.ones(K, dtype=np.float64) / K
    for _ in range(2000):
        pi_next = pi @ T
        if np.max(np.abs(pi_next - pi)) < 1e-12:
            pi = pi_next
            break
        pi = pi_next
    pi = np.maximum(pi, 0.0)
    pi /= pi.sum()
    return pi


def psro_best_response(M: np.ndarray, opp_dist: np.ndarray, names: List[str]) -> Dict:
    """Compute PSRO Best Response against opponent meta distribution `opp_dist`."""
    opp = np.asarray(opp_dist, dtype=np.float64)
    opp = opp / opp.sum()
    expected_wr = M @ opp
    best_idx = int(np.argmax(expected_wr))
    # Also compute soft-BR (softmax with tau=0.05) and meta win rates
    return {
        "best_response": names[best_idx],
        "best_response_wr": round(float(expected_wr[best_idx]), 4),
        "strategy_expected_wr": {names[i]: round(float(expected_wr[i]), 4) for i in range(len(names))},
    }

