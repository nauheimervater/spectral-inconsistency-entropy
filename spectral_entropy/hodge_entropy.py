"""
Core implementation of Spectral Inconsistency Entropy (H) on the cycle-restricted
1-up-Laplacian of pairwise comparison graphs.

Author: Thomas Nauheimer (2026)
License: MIT
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, Hashable, List, Optional, Sequence, Tuple
import numpy as np
import networkx as nx
from scipy.linalg import null_space, eigh
from scipy.special import digamma


@dataclass
class HodgeOperators:
    """Combinatorial Hodge operators and spectral decomposition on the cycle space."""
    nodes: List[Any]
    edges: List[Tuple[Any, Any]]
    triangles: List[Tuple[Any, Any, Any]]
    B0: np.ndarray                 # |V| x |E| node-to-edge coboundary/incidence matrix
    B1: np.ndarray                 # |E| x |T| edge-to-triangle curl matrix
    Z: np.ndarray                  # |E| x beta_1 orthonormal basis of cycle space ker(B0)
    L1_down: np.ndarray            # |E| x |E| down-Laplacian B0^T B0
    L1_up: np.ndarray              # |E| x |E| up-Laplacian B1 B1^T
    L_Z: np.ndarray                # beta_1 x beta_1 cycle-restricted 1-up-Laplacian Z^T L1_up Z
    unique_eigenvalues: np.ndarray # |Lambda| distinct eigenvalues of L_Z
    multiplicities: List[int]      # dimension d_lambda of each eigenspace
    projectors_Z: List[np.ndarray] # orthogonal projectors P_lambda (populated when store_projectors=True)
    harmonic_dim: int              # dimension of H^1(K_2(G)) = ker(B0) cap ker(B1^T)
    eigenvectors_Z: np.ndarray     # beta_1 x beta_1 orthonormal eigenbasis ordered by eigenspace
    eigenspace_slices: List[Tuple[int, int]]  # (start, end) column ranges in eigenvectors_Z
    min_eigenvalue_gap: float      # minimum spacing between adjacent distinct eigenvalues
    eig_tol: float                 # tolerance used to cluster degenerate eigenvalues


@dataclass
class SpectralEntropyResult:
    """Result of HodgeRank + Spectral Inconsistency Entropy analysis for an edge flow w."""
    rho: float                      # Classical inconsistency ratio ||r||^2 / ||w||^2
    entropy_bits: float             # Spectral Inconsistency Entropy H(G, w) in bits (log2)
    entropy_nats: float             # Spectral Inconsistency Entropy in nats (ln)
    normalized_entropy: float       # H(G, w) / log2(|Lambda|) in [0, 1] (0 if |Lambda| <= 1)
    harmonic_energy_fraction: float # Energy fraction in the lambda=0 harmonic subspace
    curl_energy_fraction: float     # Energy fraction in the lambda>0 triangular curl space
    energy_distribution: np.ndarray # p_lambda across unique_eigenvalues
    scores: np.ndarray              # Least-squares HodgeRank node potentials s*
    gradient_flow: np.ndarray       # Consistent component grad(s*) = B0^T s*
    cyclic_residual: np.ndarray     # Inconsistent cyclic residual r = w - grad(s*)


def build_hodge_operators(
    G: nx.Graph,
    eig_tol: float = 1e-5,
    store_projectors: Optional[bool] = None,
) -> HodgeOperators:
    """
    Construct the combinatorial Hodge operators B0, B1, cycle basis Z = ker(B0),
    cycle-restricted 1-up-Laplacian L_Z = Z^T B1 B1^T Z, and eigenspace decomposition.

    Nodes may be any mutually comparable hashable labels (integers or strings).
    Edges are oriented canonically as (u, v) with u < v, and triangles as (u, v, w)
    with u < v < w.

    Parameters
    ----------
    G : nx.Graph
        Undirected comparison graph.
    eig_tol : float
        Absolute tolerance for grouping degenerate eigenvalues of L_Z (and treating
        near-zero eigenvalues as harmonic lambda = 0).
    store_projectors : bool or None
        Whether to materialize dense beta_1 x beta_1 projectors P_lambda in projectors_Z.
        Defaults to True when beta_1 <= 120 and False for larger real-world graphs
        (where O(beta_1^2) evaluation via eigenvectors_Z is used automatically).
    """
    nodes = sorted(G.nodes())
    node_to_idx = {v: i for i, v in enumerate(nodes)}

    edge_set = set()
    for u, v in G.edges():
        if u == v:
            continue
        a, b = (u, v) if u < v else (v, u)
        edge_set.add((a, b))
    edges: List[Tuple[Any, Any]] = sorted(edge_set)
    edge_to_idx = {e: i for i, e in enumerate(edges)}

    n = len(nodes)
    m = len(edges)

    # B0: |V| x |E| with (B0^T s)_{(u,v)} = s(v) - s(u)
    B0 = np.zeros((n, m), dtype=np.float64)
    for j, (u, v) in enumerate(edges):
        B0[node_to_idx[u], j] = -1.0
        B0[node_to_idx[v], j] = 1.0

    # Clique 2-simplices (triangles) u < v < w
    adj = {u: set(G.neighbors(u)) - {u} for u in nodes}
    triangles: List[Tuple[Any, Any, Any]] = []
    for idx_u, u in enumerate(nodes):
        for idx_v in range(idx_u + 1, n):
            v = nodes[idx_v]
            if v not in adj[u]:
                continue
            common = adj[u].intersection(adj[v])
            for w in sorted(common):
                if w > v:
                    triangles.append((u, v, w))

    t = len(triangles)
    B1 = np.zeros((m, t), dtype=np.float64)
    for j, (u, v, w) in enumerate(triangles):
        B1[edge_to_idx[(u, v)], j] = 1.0
        B1[edge_to_idx[(v, w)], j] = 1.0
        B1[edge_to_idx[(u, w)], j] = -1.0

    L1_down = B0.T @ B0
    L1_up = B1 @ B1.T

    # Orthonormal basis Z for cycle space ker(B0)
    Z = null_space(B0)
    beta_1 = Z.shape[1]

    if beta_1 == 0:
        return HodgeOperators(
            nodes=nodes,
            edges=edges,
            triangles=triangles,
            B0=B0,
            B1=B1,
            Z=Z,
            L1_down=L1_down,
            L1_up=L1_up,
            L_Z=np.zeros((0, 0), dtype=np.float64),
            unique_eigenvalues=np.array([], dtype=np.float64),
            multiplicities=[],
            projectors_Z=[],
            harmonic_dim=0,
            eigenvectors_Z=np.zeros((0, 0), dtype=np.float64),
            eigenspace_slices=[],
            min_eigenvalue_gap=float("inf"),
            eig_tol=eig_tol,
        )

    L_Z = Z.T @ L1_up @ Z
    L_Z = 0.5 * (L_Z + L_Z.T)
    evals, evecs = eigh(L_Z)

    # evals from scipy.linalg.eigh are sorted in ascending order
    unique_evals: List[float] = []
    eigenspace_slices: List[Tuple[int, int]] = []
    multiplicities: List[int] = []
    harmonic_dim = 0

    i = 0
    while i < beta_1:
        lam_clean = 0.0 if abs(evals[i]) < eig_tol else float(evals[i])
        j = i + 1
        while j < beta_1:
            lam_j = 0.0 if abs(evals[j]) < eig_tol else float(evals[j])
            if abs(lam_j - lam_clean) < eig_tol:
                j += 1
            else:
                break
        # Representative eigenvalue: 0.0 for harmonic cluster, mean for positive cluster
        rep = 0.0 if lam_clean == 0.0 else float(np.mean(evals[i:j]))
        unique_evals.append(rep)
        eigenspace_slices.append((i, j))
        mult = j - i
        multiplicities.append(mult)
        if rep == 0.0:
            harmonic_dim += mult
        i = j

    if store_projectors is None:
        store_projectors = beta_1 <= 120

    projectors_Z: List[np.ndarray] = []
    if store_projectors:
        for start, end in eigenspace_slices:
            V = evecs[:, start:end]
            projectors_Z.append(V @ V.T)

    min_gap = (
        min(unique_evals[k + 1] - unique_evals[k] for k in range(len(unique_evals) - 1))
        if len(unique_evals) > 1
        else float("inf")
    )

    return HodgeOperators(
        nodes=nodes,
        edges=edges,
        triangles=triangles,
        B0=B0,
        B1=B1,
        Z=Z,
        L1_down=L1_down,
        L1_up=L1_up,
        L_Z=L_Z,
        unique_eigenvalues=np.array(unique_evals, dtype=np.float64),
        multiplicities=multiplicities,
        projectors_Z=projectors_Z,
        harmonic_dim=harmonic_dim,
        eigenvectors_Z=evecs,
        eigenspace_slices=eigenspace_slices,
        min_eigenvalue_gap=float(min_gap),
        eig_tol=eig_tol,
    )


def _spectral_distribution_from_c(
    ops: HodgeOperators,
    c: np.ndarray,
    eps: float = 1e-12,
) -> Tuple[np.ndarray, float, float, float, float, float]:
    """
    Fast O(beta_1^2) eigenspace energy projection for cycle coordinate c = Z^T w.
    Uses ||P_lambda c||_2^2 = ||V_lambda^T c||_2^2 via a single matvec eigenvectors_Z.T @ c.
    """
    num_spaces = len(ops.eigenspace_slices)
    p = np.zeros(num_spaces, dtype=np.float64)
    r_norm_sq = float(np.dot(c, c))

    if r_norm_sq > eps and num_spaces > 0:
        proj = ops.eigenvectors_Z.T @ c
        proj_sq = proj * proj
        for idx, (start, end) in enumerate(ops.eigenspace_slices):
            p[idx] = max(0.0, float(np.sum(proj_sq[start:end])) / r_norm_sq)
        p_sum = float(np.sum(p))
        if p_sum > eps:
            p /= p_sum

    mask = p > eps
    entropy_bits = float(-np.sum(p[mask] * np.log2(p[mask]))) if np.any(mask) else 0.0
    entropy_nats = float(-np.sum(p[mask] * np.log(p[mask]))) if np.any(mask) else 0.0
    if abs(entropy_bits) < eps:
        entropy_bits = 0.0
        entropy_nats = 0.0
    max_bits = np.log2(num_spaces) if num_spaces > 1 else 0.0
    normalized_entropy = (entropy_bits / max_bits) if max_bits > 0 else 0.0

    harmonic_frac = 0.0
    curl_frac = 0.0
    for u_lam, prob in zip(ops.unique_eigenvalues, p):
        if abs(u_lam) < ops.eig_tol:
            harmonic_frac += float(prob)
        else:
            curl_frac += float(prob)

    return p, entropy_bits, entropy_nats, normalized_entropy, harmonic_frac, curl_frac


def compute_spectral_entropy(
    ops: HodgeOperators,
    w: np.ndarray,
    eps: float = 1e-12,
    compute_scores: bool = True,
) -> SpectralEntropyResult:
    """
    Decompose an antisymmetric edge flow w in R^{|E|} into gradient and cyclic components
    and compute its Spectral Inconsistency Entropy H(G, w).
    """
    w = np.asarray(w, dtype=np.float64)
    if ops.Z.shape[1] == 0:
        if compute_scores:
            s_star, _, _, _ = np.linalg.lstsq(ops.B0.T, w, rcond=None)
            s_star = s_star - np.mean(s_star)
            grad_flow = ops.B0.T @ s_star
        else:
            s_star = np.zeros(len(ops.nodes), dtype=np.float64)
            grad_flow = w.copy()
        return SpectralEntropyResult(
            rho=0.0,
            entropy_bits=0.0,
            entropy_nats=0.0,
            normalized_entropy=0.0,
            harmonic_energy_fraction=0.0,
            curl_energy_fraction=0.0,
            energy_distribution=np.array([], dtype=np.float64),
            scores=s_star,
            gradient_flow=grad_flow,
            cyclic_residual=np.zeros_like(w),
        )

    c = ops.Z.T @ w
    r = ops.Z @ c
    grad_flow = w - r
    if compute_scores:
        s_star, _, _, _ = np.linalg.lstsq(ops.B0.T, grad_flow, rcond=None)
        s_star = s_star - np.mean(s_star)
    else:
        s_star = np.zeros(len(ops.nodes), dtype=np.float64)

    w_norm_sq = float(np.dot(w, w))
    r_norm_sq = float(np.dot(c, c))
    rho = (r_norm_sq / w_norm_sq) if w_norm_sq > eps else 0.0

    p, entropy_bits, entropy_nats, normalized_entropy, harmonic_frac, curl_frac = (
        _spectral_distribution_from_c(ops, c, eps=eps)
    )

    return SpectralEntropyResult(
        rho=rho,
        entropy_bits=entropy_bits,
        entropy_nats=entropy_nats,
        normalized_entropy=normalized_entropy,
        harmonic_energy_fraction=harmonic_frac,
        curl_energy_fraction=curl_frac,
        energy_distribution=p,
        scores=s_star,
        gradient_flow=grad_flow,
        cyclic_residual=r,
    )


def verify_complete_graph_degeneracy(n: int) -> Dict[str, object]:
    """
    Verify Theorem 1 (Eckmann Identity & Complete Graph Degeneracy) on K_n:
      1. B0^T B0 + B1 B1^T = n * I_{|E|}
      2. L_Z = n * I_{beta_1(K_n)} with beta_1(K_n) = (n-1)(n-2)/2
      3. H(K_n, w) == 0 for arbitrary inconsistent edge flows w.
    """
    if n < 3:
        raise ValueError("n must be >= 3")
    G = nx.complete_graph(n)
    ops = build_hodge_operators(G)
    m = len(ops.edges)
    full_hodge = ops.L1_down + ops.L1_up
    eckmann_err = float(np.max(np.abs(full_hodge - n * np.eye(m))))
    beta_1 = ops.Z.shape[1]
    expected_beta_1 = (n - 1) * (n - 2) // 2
    lz_err = float(np.max(np.abs(ops.L_Z - n * np.eye(beta_1))))

    rng = np.random.default_rng(12345 + n)
    max_H = 0.0
    for _ in range(10):
        w = rng.standard_normal(m)
        res = compute_spectral_entropy(ops, w, compute_scores=False)
        max_H = max(max_H, res.entropy_bits)

    return {
        "n": n,
        "num_edges": m,
        "num_triangles": len(ops.triangles),
        "beta_1": beta_1,
        "expected_beta_1": expected_beta_1,
        "unique_eigenvalues": ops.unique_eigenvalues.tolist(),
        "multiplicities": ops.multiplicities,
        "eckmann_identity_max_error": eckmann_err,
        "lz_scalar_identity_max_error": lz_err,
        "max_entropy_bits_over_random_flows": max_H,
    }


def single_edge_spectral_profile(ops: HodgeOperators) -> Dict[str, object]:
    """
    Compute the deterministic single-edge spectral entropy H(G, e_j) for every edge e_j
    that participates in at least one cycle.
    """
    m = len(ops.edges)
    entropies: List[float] = []
    cyclic_norms: List[float] = []
    cyclic_edge_indices: List[int] = []
    for j in range(m):
        c = ops.Z[j, :]
        norm_sq = float(np.dot(c, c))
        cyclic_norms.append(norm_sq)
        if norm_sq > 1e-10:
            cyclic_edge_indices.append(j)
            _, h_bits, _, _, _, _ = _spectral_distribution_from_c(ops, c)
            entropies.append(h_bits)

    arr = np.array(entropies, dtype=np.float64) if entropies else np.array([], dtype=np.float64)
    return {
        "num_cyclic_edges": len(entropies),
        "cyclic_edge_indices": cyclic_edge_indices,
        "mean_single_edge_entropy_bits": float(np.mean(arr)) if len(arr) else 0.0,
        "std_single_edge_entropy_bits": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "min_single_edge_entropy_bits": float(np.min(arr)) if len(arr) else 0.0,
        "max_single_edge_entropy_bits": float(np.max(arr)) if len(arr) else 0.0,
        "single_edge_entropies": entropies,
        "cyclic_leverages": cyclic_norms,
    }


def systemic_spectral_capacity(ops: HodgeOperators) -> Dict[str, float]:
    """
    Compute the theoretical systemic entropy limits of a graph G (Theorem 3):
      1. H_iso_bits: Exact expected entropy E[H(p)] under isotropic Gaussian cycle noise
         c ~ N(0, I_{beta_1}), where p ~ Dirichlet(d_1/2, ..., d_{|Lambda|}/2):
           H_iso(G) = (1 / ln 2) * sum_{lambda} (d_lambda / beta_1) * [psi(beta_1/2 + 1) - psi(d_lambda/2 + 1)]
      2. H_sys_bits: Jensen upper bound H(E[p]) = -sum (d_lambda / beta_1) log2(d_lambda / beta_1)
      3. H_max_bits: Combinatorial upper bound log2(|Lambda|).
    """
    beta_1 = ops.Z.shape[1]
    if beta_1 == 0 or len(ops.multiplicities) <= 1:
        return {
            "beta_1": float(beta_1),
            "num_eigenspaces": float(len(ops.multiplicities)),
            "H_iso_bits": 0.0,
            "H_sys_bits": 0.0,
            "H_max_bits": 0.0,
        }
    d_arr = np.array(ops.multiplicities, dtype=np.float64)
    p_sys = d_arr / float(beta_1)
    h_iso = float(
        np.sum(p_sys * (digamma(0.5 * beta_1 + 1.0) - digamma(0.5 * d_arr + 1.0))) / np.log(2.0)
    )
    h_sys = float(-np.sum(p_sys * np.log2(p_sys)))
    h_max = float(np.log2(len(ops.multiplicities)))
    return {
        "beta_1": float(beta_1),
        "num_eigenspaces": float(len(ops.multiplicities)),
        "H_iso_bits": h_iso,
        "H_sys_bits": h_sys,
        "H_max_bits": h_max,
    }


def localize_corrupted_edge(ops: HodgeOperators, w: np.ndarray) -> Tuple[int, float, np.ndarray]:
    """
    Identify the most likely single corrupted edge e* by maximizing the cosine alignment
    between the observed cyclic residual r = Pi_Z w and the cycle-space leverage signature
    Pi_Z e_j of each edge j:
        score(j) = |<Z^T w, Z^T e_j>| / (||Z^T w|| * ||Z^T e_j||).

    Returns (best_edge_index, best_cosine_similarity, all_cosine_scores).
    """
    c = ops.Z.T @ np.asarray(w, dtype=np.float64)
    c_norm = float(np.linalg.norm(c))
    m = len(ops.edges)
    scores = np.zeros(m, dtype=np.float64)
    if c_norm < 1e-12:
        return -1, 0.0, scores

    row_norms = np.linalg.norm(ops.Z, axis=1)
    valid = row_norms > 1e-10
    scores[valid] = np.abs(ops.Z[valid] @ c) / (row_norms[valid] * c_norm)
    best_idx = int(np.argmax(scores))
    return best_idx, float(scores[best_idx]), scores


def exact_single_fault_localization_accuracy(ops: HodgeOperators) -> float:
    """
    Compute the exact deterministic Top-1 single-fault localization accuracy over all
    cyclic edges of G. An edge j is uniquely identifiable under any single-edge corruption
    if and only if no distinct edge i != j has collinear cycle-space projection
    (|<Pi_Z e_i, Pi_Z e_j>| / (||Pi_Z e_i|| ||Pi_Z e_j||) < 1).
    """
    row_norms = np.linalg.norm(ops.Z, axis=1)
    cyclic_idx = np.where(row_norms > 1e-10)[0]
    if len(cyclic_idx) == 0:
        return 0.0
    Zn = ops.Z[cyclic_idx] / row_norms[cyclic_idx, None]
    gram = np.abs(Zn @ Zn.T)
    np.fill_diagonal(gram, -1.0)
    unique_mask = np.max(gram, axis=1) < (1.0 - 1e-9)
    return float(np.mean(unique_mask))


def compute_roc_auc(
    pos_scores: Sequence[float],
    neg_scores: Sequence[float],
    tie_tol: float = 1e-12,
) -> float:
    """
    Exact Mann-Whitney U ROC-AUC measuring P(pos > neg) + 0.5 * P(|pos - neg| <= tie_tol).
    """
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    diff = pos[:, None] - neg[None, :]
    wins = float(np.sum(diff > tie_tol))
    ties = float(np.sum(np.abs(diff) <= tie_tol))
    return (wins + 0.5 * ties) / float(len(pos) * len(neg))


def _scale_perturbation_to_rho(
    ops: HodgeOperators,
    g_vec: np.ndarray,
    delta_vec: np.ndarray,
    target_rho: float,
) -> Optional[np.ndarray]:
    """
    Solve ||Pi_Z(alpha * delta)||^2 / ||g + alpha * delta||^2 = target_rho for alpha > 0,
    where g lies in the gradient subspace im(B0^T). Returns w = g + alpha * delta, or None
    if target_rho exceeds the asymptotic leverage ||Pi_Z delta||^2 / ||delta||^2.
    """
    c_d = ops.Z.T @ delta_vec
    r_d_sq = float(np.dot(c_d, c_d))
    g_d = delta_vec - ops.Z @ c_d
    gd_sq = float(np.dot(g_d, g_d))
    gg_d = float(np.dot(g_vec, g_d))
    gg = float(np.dot(g_vec, g_vec))

    A = r_d_sq * (1.0 - target_rho) - target_rho * gd_sq
    B = -2.0 * target_rho * gg_d
    C = -target_rho * gg
    if A <= 1e-12:
        return None
    disc = B * B - 4.0 * A * C
    if disc < 0.0:
        return None
    alpha = (-B + math.sqrt(disc)) / (2.0 * A)
    if alpha <= 0.0:
        return None
    return g_vec + alpha * delta_vec


def run_matched_rho_benchmark(
    ops: HodgeOperators,
    gradient_flow: Optional[np.ndarray] = None,
    target_rho: Optional[float] = None,
    n_trials: int = 1000,
    seed: int = 2026,
) -> Dict[str, float]:
    """
    Controlled matched-rho regime classification benchmark (localized k=1 fault vs.
    systemic Gaussian perturbation).

    Both fault regimes are scaled analytically via _scale_perturbation_to_rho so that
    every sample has the exact same classical HodgeRank inconsistency ratio rho(G, w) = target_rho.
    Under matched rho, classical rho has ROC-AUC = 0.5000 by construction, isolating the
    pure topological diagnostic power of Spectral Inconsistency Entropy H(G, w).
    """
    m = len(ops.edges)
    rng = np.random.default_rng(seed)
    if gradient_flow is None:
        s = rng.standard_normal(len(ops.nodes))
        g_vec = ops.B0.T @ s
    else:
        g_raw = np.asarray(gradient_flow, dtype=np.float64)
        g_vec = g_raw - ops.Z @ (ops.Z.T @ g_raw)
    if float(np.dot(g_vec, g_vec)) < 1e-12:
        s = rng.standard_normal(len(ops.nodes))
        g_vec = ops.B0.T @ s

    row_norms = np.linalg.norm(ops.Z, axis=1)
    cyclic_idx = np.where(row_norms > 1e-10)[0]
    leverages = row_norms[cyclic_idx] ** 2
    if target_rho is None:
        target_rho = min(0.10, 0.5 * float(np.percentile(leverages, 10)))

    # Keep only cyclic edges whose leverage strictly exceeds target_rho so the exact root exists
    feasible_idx = cyclic_idx[leverages > target_rho + 1e-4]
    if len(feasible_idx) == 0:
        feasible_idx = cyclic_idx
        target_rho = 0.5 * float(np.min(leverages))

    h_k1: List[float] = []
    rho_k1: List[float] = []
    h_sys: List[float] = []
    rho_sys: List[float] = []

    for _ in range(n_trials):
        j = int(rng.choice(feasible_idx))
        e_j = np.zeros(m, dtype=np.float64)
        e_j[j] = 1.0 if rng.random() >= 0.5 else -1.0
        w1 = _scale_perturbation_to_rho(ops, g_vec, e_j, target_rho)
        if w1 is not None:
            r1 = compute_spectral_entropy(ops, w1, compute_scores=False)
            h_k1.append(r1.entropy_bits)
            rho_k1.append(r1.rho)

        d_sys = rng.standard_normal(m)
        ws = _scale_perturbation_to_rho(ops, g_vec, d_sys, target_rho)
        if ws is not None:
            rs = compute_spectral_entropy(ops, ws, compute_scores=False)
            h_sys.append(rs.entropy_bits)
            rho_sys.append(rs.rho)

    # Higher H predicts systemic (positive class = systemic, negative class = localized k=1)
    auc_H = compute_roc_auc(h_sys, h_k1, tie_tol=1e-12)
    auc_rho = compute_roc_auc(rho_sys, rho_k1, tie_tol=1e-12)

    return {
        "target_rho": float(target_rho),
        "n_k1": float(len(h_k1)),
        "n_sys": float(len(h_sys)),
        "mean_rho_k1": float(np.mean(rho_k1)) if rho_k1 else 0.0,
        "mean_rho_sys": float(np.mean(rho_sys)) if rho_sys else 0.0,
        "mean_H_k1": float(np.mean(h_k1)) if h_k1 else 0.0,
        "std_H_k1": float(np.std(h_k1, ddof=1)) if len(h_k1) > 1 else 0.0,
        "mean_H_sys": float(np.mean(h_sys)) if h_sys else 0.0,
        "std_H_sys": float(np.std(h_sys, ddof=1)) if len(h_sys) > 1 else 0.0,
        "roc_auc_rho": float(auc_rho),
        "roc_auc_H": float(auc_H),
    }


def audit_comparison_graph(
    G: nx.Graph,
    edge_flow_map: Dict[Tuple[Any, Any], float],
    eig_tol: float = 1e-5,
    n_null_trials: int = 2000,
    top_k: int = 5,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Full real-world pairwise comparison audit:
      1. Extracts the giant connected component and builds Hodge operators.
      2. Computes observed HodgeRank decomposition (rho, H_obs, harmonic/curl split).
      3. Compares H_obs against exact single-edge H(k=1), analytical Dirichlet-Digamma
         H_iso(G), Jensen bound H_sys(G), and empirical Monte Carlo null p-value / z-score.
      4. Runs matched-rho ROC-AUC separation (H vs. rho) and exact Top-1 localization check.
      5. Reports the top-k highest cycle-leverage edges explaining the observed cyclic residual.
    """
    if not nx.is_connected(G):
        cc = max(nx.connected_components(G), key=len)
        G_use = G.subgraph(cc).copy()
    else:
        G_use = G.copy()

    ops = build_hodge_operators(G_use, eig_tol=eig_tol)
    m = len(ops.edges)
    w = np.array([edge_flow_map[e] for e in ops.edges], dtype=np.float64)
    obs = compute_spectral_entropy(ops, w, compute_scores=True)
    cap = systemic_spectral_capacity(ops)
    prof = single_edge_spectral_profile(ops)
    loc_acc = exact_single_fault_localization_accuracy(ops)

    # Monte Carlo isotropic cycle-noise null distribution for exact z-score / p-value
    beta_1 = ops.Z.shape[1]
    rng = np.random.default_rng(seed)
    iso_samples = np.zeros(n_null_trials, dtype=np.float64)
    if beta_1 > 0 and len(ops.eigenspace_slices) > 1:
        for t in range(n_null_trials):
            c_iso = rng.standard_normal(beta_1)
            _, h_t, _, _, _, _ = _spectral_distribution_from_c(ops, c_iso)
            iso_samples[t] = h_t

    iso_mean = float(np.mean(iso_samples))
    iso_std = float(np.std(iso_samples, ddof=1)) if n_null_trials > 1 else 0.0
    z_score = ((obs.entropy_bits - iso_mean) / iso_std) if iso_std > 1e-12 else 0.0
    p_lower = float(np.mean(iso_samples <= obs.entropy_bits)) if iso_std > 1e-12 else 1.0

    # Top-k observed cycle-leverage edges
    _, _, cos_scores = localize_corrupted_edge(ops, w)
    top_indices = np.argsort(cos_scores)[::-1][:top_k]
    top_edges = []
    for idx in top_indices:
        u, v = ops.edges[int(idx)]
        cos_val = float(cos_scores[int(idx)])
        top_edges.append({
            "edge": (u, v),
            "flow": float(w[int(idx)]),
            "cosine": cos_val,
            "explained_residual_var_frac": cos_val * cos_val,
        })

    # Matched-rho ROC benchmark on this exact real-world topology + real gradient flow
    matched = (
        run_matched_rho_benchmark(ops, gradient_flow=obs.gradient_flow, n_trials=600, seed=seed + 100)
        if len(ops.eigenspace_slices) > 1
        else {
            "target_rho": 0.10,
            "roc_auc_rho": 0.5,
            "roc_auc_H": 0.5,
            "mean_H_k1": 0.0,
            "mean_H_sys": 0.0,
        }
    )

    return {
        "ops": ops,
        "w": w,
        "observed": obs,
        "capacity": cap,
        "single_edge": prof,
        "iso_mc_mean": iso_mean,
        "iso_mc_std": iso_std,
        "z_obs_vs_iso": float(z_score),
        "p_lower_vs_iso": float(p_lower),
        "exact_top1_localization_acc": float(loc_acc),
        "top_edges": top_edges,
        "matched_rho": matched,
    }


def run_graph_edit_distance_curve(
    ops: HodgeOperators,
    gradient_flow: Optional[np.ndarray] = None,
    k_values: Sequence[int] = (1, 2, 3, 5, 10, 20, 40),
    n_trials: int = 500,
    fault_scale: float = 5.0,
    seed: int = 42,
) -> List[Dict[str, float]]:
    """
    Evaluate H(G, w) vs. L0 edit distance k on any fixed graph topology (synthetic or real).
    """
    m = len(ops.edges)
    rng = np.random.default_rng(seed)
    valid_k = [int(k) for k in k_values if 1 <= int(k) <= m]
    rows: List[Dict[str, float]] = []

    if gradient_flow is not None:
        g_raw = np.asarray(gradient_flow, dtype=np.float64)
        g_base = g_raw - ops.Z @ (ops.Z.T @ g_raw)
    else:
        g_base = None

    for k in valid_k:
        h_vals: List[float] = []
        rho_vals: List[float] = []
        top1_hits = 0
        for _ in range(n_trials):
            if g_base is None:
                s = rng.standard_normal(len(ops.nodes))
                w = ops.B0.T @ s
            else:
                w = g_base.copy()
            edges_to_perturb = rng.choice(m, size=k, replace=False)
            perturb = rng.standard_normal(k) * fault_scale
            w[edges_to_perturb] += perturb
            res = compute_spectral_entropy(ops, w, compute_scores=False)
            if float(np.dot(res.cyclic_residual, res.cyclic_residual)) >= 1e-8:
                h_vals.append(res.entropy_bits)
                rho_vals.append(res.rho)
                if k == 1:
                    pred_idx, _, _ = localize_corrupted_edge(ops, w)
                    if pred_idx == int(edges_to_perturb[0]):
                        top1_hits += 1
        arr = np.array(h_vals, dtype=np.float64)
        rows.append({
            "k": float(k),
            "mean_H": float(np.mean(arr)) if len(arr) else 0.0,
            "std_H": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
            "ci95_H": float(1.96 * np.std(arr, ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0,
            "mean_rho": float(np.mean(rho_vals)) if rho_vals else 0.0,
            "top1_localization_acc": (top1_hits / len(h_vals)) if (k == 1 and h_vals) else float("nan"),
        })
    return rows


def run_edit_distance_experiment(
    n_nodes: int = 15,
    p_edge: float = 0.4,
    k_values: Sequence[int] = (1, 2, 3, 4, 5, 6, 9, 14),
    n_trials: int = 1000,
    graph_seed: int = 42,
) -> Tuple[HodgeOperators, List[Dict[str, float]]]:
    """
    Run the L0 edit-distance vs. Spectral Inconsistency Entropy experiment on G(n, p)
    with deterministic graph seed and Monte Carlo trials.
    """
    rng = np.random.default_rng(graph_seed)
    G_undir = nx.erdos_renyi_graph(n_nodes, p_edge, seed=graph_seed, directed=False)
    ops = build_hodge_operators(G_undir)
    m = len(ops.edges)
    valid_k = [k for k in k_values if 1 <= k <= m]
    rows: List[Dict[str, float]] = []
    for k in valid_k:
        h_vals: List[float] = []
        rho_vals: List[float] = []
        top1_hits = 0
        for _ in range(n_trials):
            s = rng.standard_normal(n_nodes)
            w = ops.B0.T @ s
            w_noisy = w.copy()
            edges_to_perturb = rng.choice(m, size=k, replace=False)
            perturb = rng.standard_normal(k) * 5.0
            w_noisy[edges_to_perturb] += perturb
            res = compute_spectral_entropy(ops, w_noisy, compute_scores=False)
            if np.dot(res.cyclic_residual, res.cyclic_residual) >= 1e-8:
                h_vals.append(res.entropy_bits)
                rho_vals.append(res.rho)
                if k == 1:
                    pred_idx, _, _ = localize_corrupted_edge(ops, w_noisy)
                    if pred_idx == int(edges_to_perturb[0]):
                        top1_hits += 1
        arr = np.array(h_vals)
        rows.append({
            "k": float(k),
            "mean_H": float(np.mean(arr)),
            "std_H": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
            "ci95_H": float(1.96 * np.std(arr, ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0,
            "mean_rho": float(np.mean(rho_vals)),
            "top1_localization_acc": (top1_hits / len(h_vals)) if (k == 1 and h_vals) else float("nan"),
        })
    return ops, rows
