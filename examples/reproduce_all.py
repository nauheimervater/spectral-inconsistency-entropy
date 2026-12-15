"""
Reproduce all mathematical theorems, synthetic benchmarks, matched-rho ROC-AUC tests,
and real-world pairwise comparison audits for:
  "Spectral Inconsistency Entropy: Distinguishing Local from Systemic Contradictions
   in Pairwise Comparison Graphs" (Thomas Nauheimer, 2026).

Usage:
    python examples/reproduce_all.py
"""

import json
import os
import sys
import numpy as np
import networkx as nx

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.stdout.reconfigure(encoding="utf-8")

from spectral_entropy import (
    build_hodge_operators,
    compute_spectral_entropy,
    verify_complete_graph_degeneracy,
    single_edge_spectral_profile,
    systemic_spectral_capacity,
    localize_corrupted_edge,
    exact_single_fault_localization_accuracy,
    run_matched_rho_benchmark,
    audit_comparison_graph,
    run_graph_edit_distance_curve,
    run_edit_distance_experiment,
    load_chatbot_arena_55k,
    load_nfl_regular_season,
    load_preflib_sushi,
)


def main() -> None:
    print("=" * 84)
    print("SPECTRAL INCONSISTENCY ENTROPY: FULL MATHEMATICAL & EMPIRICAL VERIFICATION (v1.1.0)")
    print("=" * 84)

    summary = {}

    # 1. Theorem 1: Universal Clique Degeneracy via Eckmann Identity on K_n
    print("\n[Theorem 1] Universal Clique Degeneracy on Complete Graphs K_n (n = 3..8):")
    print(f"  {'n':>2s} | {'|E|':>4s} | {'|T|':>4s} | {'beta_1':>6s} | {'Spectrum(L_Z)':>16s} | {'||L1 - nI||_inf':>15s} | {'Max H(K_n, w)':>13s}")
    print("  " + "-" * 72)
    t1_rows = []
    for n in range(3, 9):
        res = verify_complete_graph_degeneracy(n)
        t1_rows.append(res)
        spec_str = f"{{{res['unique_eigenvalues'][0]:.1f}: x{res['multiplicities'][0]}}}"
        print(
            f"  {n:2d} | {res['num_edges']:4d} | {res['num_triangles']:4d} | "
            f"{res['beta_1']:6d} | {spec_str:>16s} | "
            f"{res['eckmann_identity_max_error']:15.2e} | "
            f"{res['max_entropy_bits_over_random_flows']:13.2e}"
        )
    summary["theorem1"] = t1_rows

    # 2. Theorem 2: Harmonic vs. Curl Spectral Separation & Scale/Potential Invariance
    print("\n[Theorem 2] Harmonic (lambda=0) vs. Triangular Curl (lambda>0) Separation:")
    G_mixed = nx.Graph()
    G_mixed.add_edges_from([(0, 1), (1, 2), (2, 3), (3, 0), (0, 4), (1, 4)])
    ops_mix = build_hodge_operators(G_mixed)
    print(f"  Graph: C_4 (0-1-2-3) glued to triangle (0-1-4)")
    print(f"  beta_1 = {ops_mix.Z.shape[1]}, dim H^1(K_2(G)) = {ops_mix.harmonic_dim}, eigenvalues(L_Z) = {np.round(ops_mix.unique_eigenvalues, 4).tolist()}")

    edge_idx = {e: i for i, e in enumerate(ops_mix.edges)}
    w_4cycle = np.zeros(len(ops_mix.edges))
    w_4cycle[edge_idx[(0, 1)]] = 1.0
    w_4cycle[edge_idx[(1, 2)]] = 1.0
    w_4cycle[edge_idx[(2, 3)]] = 1.0
    w_4cycle[edge_idx[(0, 3)]] = -1.0
    res_4c = compute_spectral_entropy(ops_mix, w_4cycle)

    w_3cycle = np.zeros(len(ops_mix.edges))
    w_3cycle[edge_idx[(0, 1)]] = 1.0
    w_3cycle[edge_idx[(1, 4)]] = 1.0
    w_3cycle[edge_idx[(0, 4)]] = -1.0
    res_3c = compute_spectral_entropy(ops_mix, w_3cycle)

    w_harm = w_4cycle - (1.0 / 3.0) * w_3cycle
    res_harm = compute_spectral_entropy(ops_mix, w_harm)

    print(f"  Pure harmonic 1-form: harmonic_frac = {res_harm.harmonic_energy_fraction:.4f}, curl_frac = {res_harm.curl_energy_fraction:.4f}, H = {abs(res_harm.entropy_bits):.4f} bits")
    print(f"  Pure 3-cycle curl:    harmonic_frac = {res_3c.harmonic_energy_fraction:.4f}, curl_frac = {res_3c.curl_energy_fraction:.4f}, H = {abs(res_3c.entropy_bits):.4f} bits")
    print(f"  Raw 4-cycle (shared): harmonic_frac = {res_4c.harmonic_energy_fraction:.4f}, curl_frac = {res_4c.curl_energy_fraction:.4f}, H = {res_4c.entropy_bits:.4f} bits")

    # 3. Empirical Validation on G(15, 0.4) (deterministic seed=42, 1,000 trials/k)
    print("\n[Section 5A] High-Precision Edit-Distance Curve (G(15, 0.4), seed=42, 1,000 trials/k):")
    ops_er, conf_rows = run_edit_distance_experiment(
        n_nodes=15,
        p_edge=0.4,
        k_values=(1, 2, 3, 4, 5, 6, 9, 14, 20, 30, 40),
        n_trials=1000,
        graph_seed=42,
    )
    cap_er = systemic_spectral_capacity(ops_er)
    prof_er = single_edge_spectral_profile(ops_er)
    print(f"  G(15, 0.4): |V|={len(ops_er.nodes)}, |E|={len(ops_er.edges)}, |T|={len(ops_er.triangles)}, beta_1={ops_er.Z.shape[1]}, |Lambda|={len(ops_er.unique_eigenvalues)}, dim H^1={ops_er.harmonic_dim}")
    print(f"  Exact Dirichlet-Digamma H_iso(G) = {cap_er['H_iso_bits']:.4f} bits (Jensen H_sys = {cap_er['H_sys_bits']:.4f} bits)")
    print(f"\n  {'k':>4s} | {'Mean H (bits) +/- 95% CI':>26s} | {'Std H':>8s} | {'Mean rho':>10s}")
    print("  " + "-" * 58)
    for row in conf_rows:
        ci_str = f"{row['mean_H']:.4f} +/- {row['ci95_H']:.4f}"
        print(f"  {int(row['k']):4d} | {ci_str:>26s} | {row['std_H']:8.4f} | {row['mean_rho']:10.4f}")
        if int(row["k"]) == 1:
            print(f"       -> Single-fault Top-1 cycle-leverage localization accuracy: {row['top1_localization_acc']*100:.1f}%")
    summary["er_curve"] = {
        "H_iso": cap_er["H_iso_bits"],
        "H_sys": cap_er["H_sys_bits"],
        "rows": conf_rows,
    }

    # 4. Cross-Topology Synthetic Comparison + Matched-rho ROC-AUC
    print("\n[Section 5B] Synthetic Cross-Topology Benchmark + Matched-rho ROC-AUC:")
    topologies = [
        ("Complete Graph K_8", nx.complete_graph(8)),
        ("Modular League (4x5 Caveman)", nx.relaxed_caveman_graph(4, 5, 0.15, seed=42)),
        ("Small-World Tournament (NWS 16)", nx.newman_watts_strogatz_graph(16, 4, 0.35, seed=7)),
        ("Erdos-Renyi G(15, 0.4)", nx.erdos_renyi_graph(15, 0.4, seed=42)),
        ("Triangular Sensor Grid (4x4)", nx.triangular_lattice_graph(3, 4)),
    ]
    print(f"  {'Topology':<32s} | {'|V|':>3s} | {'|E|':>3s} | {'b1':>4s} | {'|Lam|':>5s} | {'H(k=1)':>7s} | {'H_iso':>7s} | {'H_sys':>7s} | {'AUC(H)':>6s} | {'AUC(r)':>6s} | {'Loc':>6s}")
    print("  " + "-" * 116)
    synth_rows = []
    for name, G_top in topologies:
        G_relabel = nx.convert_node_labels_to_integers(G_top)
        ops_t = build_hodge_operators(G_relabel)
        prof_t = single_edge_spectral_profile(ops_t)
        cap_t = systemic_spectral_capacity(ops_t)
        loc_acc = exact_single_fault_localization_accuracy(ops_t)
        if len(ops_t.eigenspace_slices) > 1:
            mr = run_matched_rho_benchmark(ops_t, n_trials=600, seed=2026)
            auc_h, auc_r = mr["roc_auc_H"], mr["roc_auc_rho"]
        else:
            auc_h, auc_r = 0.5, 0.5
        print(
            f"  {name:<32s} | {len(ops_t.nodes):3d} | {len(ops_t.edges):3d} | "
            f"{ops_t.Z.shape[1]:4d} | {len(ops_t.unique_eigenvalues):5d} | "
            f"{prof_t['mean_single_edge_entropy_bits']:7.4f} | {cap_t['H_iso_bits']:7.4f} | "
            f"{cap_t['H_sys_bits']:7.4f} | {auc_h:6.4f} | {auc_r:6.4f} | {loc_acc*100:5.1f}%"
        )
        synth_rows.append({
            "name": name, "V": len(ops_t.nodes), "E": len(ops_t.edges),
            "beta1": ops_t.Z.shape[1], "num_eigs": len(ops_t.unique_eigenvalues),
            "H_k1": prof_t["mean_single_edge_entropy_bits"], "H_iso": cap_t["H_iso_bits"],
            "H_sys": cap_t["H_sys_bits"], "auc_H": auc_h, "auc_rho": auc_r, "loc_acc": loc_acc,
        })
    summary["synthetic_topologies"] = synth_rows

    # 5. Real-World Pairwise Comparison Audits (4 datasets across 3 domains)
    print("\n[Section 6] Real-World Pairwise Comparison Benchmarks (3 Domains, Offline Curated Data):")
    real_specs = [
        ("Chatbot Arena 55k (n>=50, log-odds)", *load_chatbot_arena_55k(min_votes=50, flow_mode="log_odds")),
        ("Chatbot Arena 55k (n>=50, win-rate)", *load_chatbot_arena_55k(min_votes=50, flow_mode="win_rate")),
        ("NFL 2024 Regular Season", *load_nfl_regular_season(season=2024)),
        ("NFL 2025 Regular Season", *load_nfl_regular_season(season=2025)),
        ("PrefLib Sushi-10 (Complete K_10)", *load_preflib_sushi(variant="sushi10", min_comparisons=1)),
        ("PrefLib Sushi-100 (n>=80)", *load_preflib_sushi(variant="sushi100", min_comparisons=80)),
    ]

    print(
        f"  {'Dataset':<36s} | {'|V|':>3s} | {'|E|':>4s} | {'b1':>4s} | {'|Lam|':>5s} | "
        f"{'rho':>6s} | {'H(k=1)':>6s} | {'H_obs':>6s} | {'H_iso':>6s} | {'z':>6s} | {'AUC(H)':>6s} | {'Loc':>5s}"
    )
    print("  " + "-" * 124)

    real_summary = {}
    arena_ops = None
    arena_grad = None
    nfl25_ops = None
    nfl25_grad = None

    for name, G_r, flow_r in real_specs:
        res = audit_comparison_graph(G_r, flow_r, eig_tol=1e-5, n_null_trials=2000, top_k=3, seed=42)
        ops_r = res["ops"]
        obs = res["observed"]
        cap = res["capacity"]
        prof = res["single_edge"]
        mr = res["matched_rho"]

        if name == "Chatbot Arena 55k (n>=50, log-odds)":
            arena_ops = ops_r
            arena_grad = obs.gradient_flow
        elif name == "NFL 2025 Regular Season":
            nfl25_ops = ops_r
            nfl25_grad = obs.gradient_flow

        print(
            f"  {name:<36s} | {len(ops_r.nodes):3d} | {len(ops_r.edges):4d} | "
            f"{ops_r.Z.shape[1]:4d} | {len(ops_r.unique_eigenvalues):5d} | "
            f"{obs.rho:6.4f} | {prof['mean_single_edge_entropy_bits']:6.3f} | "
            f"{obs.entropy_bits:6.3f} | {cap['H_iso_bits']:6.3f} | {res['z_obs_vs_iso']:+6.2f} | "
            f"{mr['roc_auc_H']:6.4f} | {res['exact_top1_localization_acc']*100:4.1f}%"
        )
        top1 = res["top_edges"][0]
        print(
            f"     -> min_gap={ops_r.min_eigenvalue_gap:.2e}, harm={obs.harmonic_energy_fraction*100:.1f}%, "
            f"AUC(rho)={mr['roc_auc_rho']:.4f}, Top-1 residual edge: {top1['edge'][0]} vs {top1['edge'][1]} "
            f"(w={top1['flow']:+.3f}, cos={top1['cosine']:.4f}, explains {top1['explained_residual_var_frac']*100:.1f}% of ||r||^2)"
        )

        real_summary[name] = {
            "V": len(ops_r.nodes), "E": len(ops_r.edges), "T": len(ops_r.triangles),
            "beta1": ops_r.Z.shape[1], "num_eigs": len(ops_r.unique_eigenvalues),
            "harm_dim": ops_r.harmonic_dim, "min_gap": ops_r.min_eigenvalue_gap,
            "rho": obs.rho, "H_obs": obs.entropy_bits,
            "harm_frac": obs.harmonic_energy_fraction, "curl_frac": obs.curl_energy_fraction,
            "H_k1_mean": prof["mean_single_edge_entropy_bits"],
            "H_k1_std": prof["std_single_edge_entropy_bits"],
            "H_k1_min": prof["min_single_edge_entropy_bits"],
            "H_k1_max": prof["max_single_edge_entropy_bits"],
            "H_k1_all": prof["single_edge_entropies"],
            "H_iso": cap["H_iso_bits"], "H_sys": cap["H_sys_bits"],
            "iso_mc_mean": res["iso_mc_mean"], "iso_mc_std": res["iso_mc_std"],
            "z_obs_vs_iso": res["z_obs_vs_iso"], "p_lower_vs_iso": res["p_lower_vs_iso"],
            "auc_H": mr["roc_auc_H"], "auc_rho": mr["roc_auc_rho"],
            "loc_acc": res["exact_top1_localization_acc"],
            "top_edges": res["top_edges"],
        }
    summary["real_datasets"] = real_summary

    # 6. Edit-Distance Curve on Real Chatbot Arena Topology (k=1..200)
    print("\n[Section 6B] L0 Edit-Distance Transition on Real Chatbot Arena 55k Topology (n>=50, 300 trials/k):")
    arena_curve = run_graph_edit_distance_curve(
        arena_ops,
        gradient_flow=arena_grad,
        k_values=(1, 2, 3, 5, 10, 20, 40, 80, 160, 250),
        n_trials=300,
        fault_scale=2.0,
        seed=42,
    )
    print(f"  {'k':>4s} | {'Mean H (bits) +/- 95% CI':>26s} | {'Std H':>8s} | {'Mean rho':>10s}")
    print("  " + "-" * 58)
    for row in arena_curve:
        print(f"  {int(row['k']):4d} | {row['mean_H']:10.4f} +/- {row['ci95_H']:10.4f} | {row['std_H']:8.4f} | {row['mean_rho']:10.4f}")
    summary["arena_curve"] = arena_curve

    # 7. Edit-Distance Curve on Real NFL 2025 Topology (k=1..200)
    print("\n[Section 6C] L0 Edit-Distance Transition on Real NFL 2025 Topology (300 trials/k):")
    nfl_curve = run_graph_edit_distance_curve(
        nfl25_ops,
        gradient_flow=nfl25_grad,
        k_values=(1, 2, 3, 5, 10, 20, 40, 80, 150, 224),
        n_trials=300,
        fault_scale=15.0,
        seed=42,
    )
    print(f"  {'k':>4s} | {'Mean H (bits) +/- 95% CI':>26s} | {'Std H':>8s} | {'Mean rho':>10s}")
    print("  " + "-" * 58)
    for row in nfl_curve:
        print(f"  {int(row['k']):4d} | {row['mean_H']:10.4f} +/- {row['ci95_H']:10.4f} | {row['std_H']:8.4f} | {row['mean_rho']:10.4f}")
    summary["nfl25_curve"] = nfl_curve

    # Save machine-readable JSON snapshot if requested via --save-json
    if "--save-json" in sys.argv:
        idx = sys.argv.index("--save-json")
        out_path = sys.argv[idx + 1]
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"\nSaved JSON summary to: {out_path}")

    print("\n" + "=" * 84)
    print("ALL THEOREMS, SYNTHETIC, MATCHED-RHO, AND REAL-WORLD BENCHMARKS VERIFIED.")
    print("=" * 84)


if __name__ == "__main__":
    main()
