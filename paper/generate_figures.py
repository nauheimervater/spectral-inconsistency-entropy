"""
Generate publication-quality figures for:
  "Spectral Inconsistency Entropy: Distinguishing Local from Systemic Contradictions
   in Pairwise Comparison Graphs" (v1.1.0, Thomas Nauheimer, 2026).

Usage:
    python paper/generate_figures.py
"""

from __future__ import annotations

import os
import sys
import numpy as np
import networkx as nx
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)

from spectral_entropy import (
    build_hodge_operators,
    systemic_spectral_capacity,
    run_matched_rho_benchmark,
    audit_comparison_graph,
    run_graph_edit_distance_curve,
    run_edit_distance_experiment,
    load_chatbot_arena_55k,
    load_nfl_regular_season,
    load_preflib_sushi,
)


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 300,
        "savefig.dpi": 300,
    })


def generate_figures() -> None:
    configure_style()
    fig_dir = os.path.join(os.path.dirname(__file__), "figures")
    os.makedirs(fig_dir, exist_ok=True)

    # --- Compute real & synthetic data reproducibly ---
    G_ar_log, fl_ar_log = load_chatbot_arena_55k(min_votes=50, flow_mode="log_odds")
    G_ar_lin, fl_ar_lin = load_chatbot_arena_55k(min_votes=50, flow_mode="win_rate")
    G_nfl24, fl_nfl24 = load_nfl_regular_season(season=2024)
    G_nfl25, fl_nfl25 = load_nfl_regular_season(season=2025)
    G_su100, fl_su100 = load_preflib_sushi(variant="sushi100", min_comparisons=80)

    aud_ar_log = audit_comparison_graph(G_ar_log, fl_ar_log, n_null_trials=2000, top_k=8, seed=42)
    aud_ar_lin = audit_comparison_graph(G_ar_lin, fl_ar_lin, n_null_trials=2000, top_k=8, seed=42)
    aud_nfl24 = audit_comparison_graph(G_nfl24, fl_nfl24, n_null_trials=2000, top_k=5, seed=42)
    aud_nfl25 = audit_comparison_graph(G_nfl25, fl_nfl25, n_null_trials=2000, top_k=5, seed=42)
    aud_su100 = audit_comparison_graph(G_su100, fl_su100, n_null_trials=2000, top_k=5, seed=42)

    arena_curve = run_graph_edit_distance_curve(
        aud_ar_log["ops"],
        gradient_flow=aud_ar_log["observed"].gradient_flow,
        k_values=(1, 2, 3, 5, 10, 20, 40, 80, 160, 250),
        n_trials=300,
        fault_scale=2.0,
        seed=42,
    )
    nfl25_curve = run_graph_edit_distance_curve(
        aud_nfl25["ops"],
        gradient_flow=aud_nfl25["observed"].gradient_flow,
        k_values=(1, 2, 3, 5, 10, 20, 40, 80, 150, 224),
        n_trials=300,
        fault_scale=15.0,
        seed=42,
    )
    ops_er, er_curve = run_edit_distance_experiment(
        n_nodes=15,
        p_edge=0.4,
        k_values=(1, 2, 3, 4, 5, 6, 9, 14, 20, 30, 40),
        n_trials=1000,
        graph_seed=42,
    )
    cap_er = systemic_spectral_capacity(ops_er)

    # Matched-rho AUCs for synthetic topologies
    synth_specs = [
        ("Modular League (4x5)", nx.relaxed_caveman_graph(4, 5, 0.15, seed=42)),
        ("Small-World (NWS 16)", nx.newman_watts_strogatz_graph(16, 4, 0.35, seed=7)),
        ("Erdős–Rényi G(15,0.4)", nx.erdos_renyi_graph(15, 0.4, seed=42)),
        ("Triangular Grid (4x4)", nx.triangular_lattice_graph(3, 4)),
    ]
    synth_aucs = {}
    for nm, G_s in synth_specs:
        ops_s = build_hodge_operators(nx.convert_node_labels_to_integers(G_s))
        mr = run_matched_rho_benchmark(ops_s, n_trials=600, seed=2026)
        synth_aucs[nm] = mr["roc_auc_H"]

    # =========================================================================
    # FIGURE 1: Edit-Distance Convergence (Real & Synthetic) + Matched-rho ROC
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.0), constrained_layout=True)

    # Panel (a): Chatbot Arena 55k L0 edit-distance curve
    ax = axes[0]
    ks = [r["k"] for r in arena_curve]
    ms = [r["mean_H"] for r in arena_curve]
    cis = [r["ci95_H"] for r in arena_curve]
    ax.errorbar(ks, ms, yerr=cis, fmt="o-", color="#1B4F72", linewidth=1.8, markersize=4.5, capsize=3, label=r"$H(G, w)$ vs. $L_0$ edit distance $k$")
    ax.axhline(aud_ar_log["capacity"]["H_iso_bits"], color="#C0392B", linestyle="--", linewidth=1.5, label=rf"Dirichlet–Digamma $H_{{\mathrm{{iso}}}}={aud_ar_log['capacity']['H_iso_bits']:.3f}$")
    ax.axhline(aud_ar_log["observed"].entropy_bits, color="#D68910", linestyle=":", linewidth=1.6, label=rf"Observed (log-odds) $H_{{\mathrm{{obs}}}}={aud_ar_log['observed'].entropy_bits:.3f}$")
    ax.axhline(aud_ar_lin["observed"].entropy_bits, color="#1E8449", linestyle="-.", linewidth=1.4, label=rf"Observed (win-rate) $H_{{\mathrm{{obs}}}}={aud_ar_lin['observed'].entropy_bits:.3f}$")
    ax.set_xscale("log")
    ax.set_xlabel(r"Corrupted Edges $k$ ($L_0$ edit distance)")
    ax.set_ylabel("Spectral Inconsistency Entropy $H$ (bits)")
    ax.set_title("(a) Chatbot Arena 55k ($|V|=54, |E|=323$)")
    ax.set_ylim(3.8, 7.5)
    ax.grid(alpha=0.25, linestyle="--")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92)

    # Panel (b): NFL 2025 & Erdos-Renyi L0 edit-distance curves
    ax = axes[1]
    ks_n = [r["k"] for r in nfl25_curve]
    ms_n = [r["mean_H"] for r in nfl25_curve]
    cis_n = [r["ci95_H"] for r in nfl25_curve]
    ax.errorbar(ks_n, ms_n, yerr=cis_n, fmt="s-", color="#117864", linewidth=1.8, markersize=4.5, capsize=3, label="NFL 2025 ($|V|=32, |E|=224$)")
    ax.axhline(aud_nfl25["capacity"]["H_iso_bits"], color="#117864", linestyle="--", linewidth=1.3, alpha=0.85, label=rf"NFL $H_{{\mathrm{{iso}}}}={aud_nfl25['capacity']['H_iso_bits']:.3f}$")
    ax.axhline(aud_nfl25["observed"].entropy_bits, color="#0B5345", linestyle=":", linewidth=1.5, label=rf"NFL $H_{{\mathrm{{obs}}}}={aud_nfl25['observed'].entropy_bits:.3f}$")

    ks_e = [r["k"] for r in er_curve]
    ms_e = [r["mean_H"] for r in er_curve]
    cis_e = [r["ci95_H"] for r in er_curve]
    ax.errorbar(ks_e, ms_e, yerr=cis_e, fmt="^-", color="#6C3483", linewidth=1.7, markersize=4.5, capsize=3, label=r"Erdős–Rényi $G(15, 0.4)$")
    ax.axhline(cap_er["H_iso_bits"], color="#6C3483", linestyle="--", linewidth=1.3, alpha=0.85, label=rf"$G(15,0.4)$ $H_{{\mathrm{{iso}}}}={cap_er['H_iso_bits']:.3f}$")

    ax.set_xscale("log")
    ax.set_xlabel(r"Corrupted Edges $k$ ($L_0$ edit distance)")
    ax.set_ylabel("Spectral Inconsistency Entropy $H$ (bits)")
    ax.set_title("(b) NFL 2025 & Erdős–Rényi Convergence")
    ax.set_ylim(3.2, 5.25)
    ax.grid(alpha=0.25, linestyle="--")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.5)

    # Panel (c): Matched-rho ROC-AUC bar chart (H vs classical rho = 0.500)
    ax = axes[2]
    labels = [
        "Chatbot Arena 55k\n(Real ML/RLHF)",
        "PrefLib Sushi-100\n(Real Prefs)",
        "NFL 2025 Season\n(Real League)",
        "Modular League\n(Synthetic)",
        "NFL 2024 Season\n(Real League)",
        "Small-World NWS\n(Synthetic)",
        "Erdős–Rényi\n(Synthetic)",
        "Triangular Grid\n(Bloch Inverted)",
    ]
    vals = [
        aud_ar_log["matched_rho"]["roc_auc_H"],
        aud_su100["matched_rho"]["roc_auc_H"],
        aud_nfl25["matched_rho"]["roc_auc_H"],
        synth_aucs["Modular League (4x5)"],
        aud_nfl24["matched_rho"]["roc_auc_H"],
        synth_aucs["Small-World (NWS 16)"],
        synth_aucs["Erdős–Rényi G(15,0.4)"],
        synth_aucs["Triangular Grid (4x4)"],
    ]
    bar_colors = [
        "#1B4F72", "#1B4F72", "#1B4F72", "#5D6D7E",
        "#1B4F72", "#5D6D7E", "#5D6D7E", "#C0392B",
    ]
    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, vals, color=bar_colors, height=0.62, edgecolor="black", linewidth=0.5)
    ax.axvline(0.50, color="black", linestyle="--", linewidth=1.3, label=r"Classical HodgeRank $\rho$ (AUC $= 0.500$)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=7.8)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 1.15)
    ax.set_xlabel(r"Matched-$\rho$ ROC-AUC ($k=1$ vs. Systemic)")
    ax.set_title(r"(c) Regime Classification at Identical $\rho$")
    ax.grid(axis="x", alpha=0.25, linestyle="--")
    for bar, v in zip(bars, vals):
        ax.text(v + 0.02, bar.get_y() + bar.get_height() / 2.0, f"{v:.3f}", va="center", ha="left", fontsize=7.8, fontweight="bold")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.4)

    fig1_png = os.path.join(fig_dir, "fig1_edit_distance_and_roc.png")
    fig1_pdf = os.path.join(fig_dir, "fig1_edit_distance_and_roc.pdf")
    fig.savefig(fig1_png, bbox_inches="tight")
    fig.savefig(fig1_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {fig1_png} & .pdf")

    # =========================================================================
    # FIGURE 2: Real-World Spectral Audit & Chatbot Arena Cycle-Leverage Spotlight
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4), constrained_layout=True, gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel (a): Normalized H(k=1) distributions vs H_iso vs H_obs across real datasets
    ax = axes[0]
    ds_items = [
        ("Chatbot Arena\n(log-odds)", aud_ar_log),
        ("Chatbot Arena\n(win-rate)", aud_ar_lin),
        ("NFL 2024\n(point diff)", aud_nfl24),
        ("NFL 2025\n(point diff)", aud_nfl25),
        ("PrefLib Sushi-100\n(n>=80)", aud_su100),
    ]
    x_pos = np.arange(len(ds_items))
    k1_norm_lists = []
    obs_norm = []
    sys_norm = []
    iso_band_low = []
    iso_band_high = []
    for _, aud in ds_items:
        h_iso = aud["capacity"]["H_iso_bits"]
        k1_arr = np.array(aud["single_edge"]["single_edge_entropies"], dtype=float) / h_iso
        k1_norm_lists.append(k1_arr)
        obs_norm.append(aud["observed"].entropy_bits / h_iso)
        sys_norm.append(aud["capacity"]["H_sys_bits"] / h_iso)
        iso_band_low.append((aud["iso_mc_mean"] - 2.0 * aud["iso_mc_std"]) / h_iso)
        iso_band_high.append((aud["iso_mc_mean"] + 2.0 * aud["iso_mc_std"]) / h_iso)

    bp = ax.boxplot(
        k1_norm_lists,
        positions=x_pos,
        widths=0.42,
        patch_artist=True,
        showfliers=True,
        flierprops={"marker": ".", "markersize": 3.5, "alpha": 0.45, "markerfacecolor": "#5499C7"},
        medianprops={"color": "#154360", "linewidth": 1.8},
        boxprops={"facecolor": "#AED6F1", "edgecolor": "#1B4F72", "linewidth": 1.0},
        whiskerprops={"color": "#1B4F72", "linewidth": 1.0},
        capprops={"color": "#1B4F72", "linewidth": 1.0},
    )
    ax.axhline(1.0, color="#C0392B", linestyle="--", linewidth=1.5, label=r"Analytical Isotropic Null $H / H_{\mathrm{iso}} = 1$")
    # Plot 95% null interval per dataset
    for idx in range(len(ds_items)):
        ax.plot([idx - 0.25, idx + 0.25], [iso_band_low[idx], iso_band_low[idx]], color="#C0392B", alpha=0.5, linewidth=1.0)
        ax.plot([idx - 0.25, idx + 0.25], [iso_band_high[idx], iso_band_high[idx]], color="#C0392B", alpha=0.5, linewidth=1.0)
        ax.fill_between([idx - 0.25, idx + 0.25], iso_band_low[idx], iso_band_high[idx], color="#F5B7B1", alpha=0.45)

    ax.scatter(x_pos, obs_norm, color="#D68910", edgecolor="black", s=65, zorder=6, marker="D", label=r"Observed Real Data $H_{\mathrm{obs}} / H_{\mathrm{iso}}$")
    ax.scatter(x_pos, sys_norm, color="#566573", s=38, zorder=5, marker="_", linewidths=2.2, label=r"Jensen Capacity $H_{\mathrm{sys}} / H_{\mathrm{iso}}$")

    ax.set_xticks(x_pos)
    ax.set_xticklabels([x[0] for x in ds_items], fontsize=8.0)
    ax.set_ylabel(r"Normalized Entropy $H(G, w) \, / \, H_{\mathrm{iso}}(G)$")
    ax.set_title(r"(a) Real-World Audits: Single-Edge $H(k=1)$ vs. $H_{\mathrm{obs}}$ & $H_{\mathrm{iso}}$")
    ax.set_ylim(-0.05, 1.38)
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.95, fontsize=7.4)

    # Panel (b): Top-6 Cycle-Leverage Residual Contributors in Chatbot Arena (log-odds vs win-rate)
    ax = axes[1]
    top_log = aud_ar_log["top_edges"][:6]
    # Also look up each of those exact edges in linear win-rate audit
    _, _, cos_lin_all = (
        aud_ar_lin["ops"],
        aud_ar_lin["w"],
        None,
    )
    from spectral_entropy import localize_corrupted_edge
    _, _, cos_lin_scores = localize_corrupted_edge(aud_ar_lin["ops"], aud_ar_lin["w"])
    edge_to_idx_lin = {e: i for i, e in enumerate(aud_ar_lin["ops"].edges)}

    pair_labels = []
    pct_log = []
    pct_lin = []
    for item in top_log:
        u, v = item["edge"]
        short_u = u.replace("-tuned-alpha", "").replace("-preview", "")
        short_v = v.replace("-tuned-alpha", "").replace("-preview", "")
        pair_labels.append(f"{short_u}\nvs. {short_v}")
        pct_log.append(100.0 * item["explained_residual_var_frac"])
        idx_l = edge_to_idx_lin[(u, v)]
        pct_lin.append(100.0 * float(cos_lin_scores[idx_l]) ** 2)

    y_p = np.arange(len(pair_labels))
    h_bar = 0.36
    b1 = ax.barh(y_p - h_bar / 2, pct_log, height=h_bar, color="#C0392B", edgecolor="black", linewidth=0.5, label=r"Bradley–Terry log-odds ($z=-2.58, p=0.007$)")
    b2 = ax.barh(y_p + h_bar / 2, pct_lin, height=h_bar, color="#2E86C1", edgecolor="black", linewidth=0.5, label=r"Bounded linear win-rate ($z=-1.02, p=0.158$)")

    ax.set_yticks(y_p)
    ax.set_yticklabels(pair_labels, fontsize=7.6)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 12.6)
    ax.set_xlabel(r"Explained Squared Cyclic Residual $\cos^2(\Pi_{\mathcal{Z}} w, \Pi_{\mathcal{Z}} \mathbf{e}_e)$ (%)")
    ax.set_title("(b) Chatbot Arena: Log-Odds Saturation Anomaly")
    ax.grid(axis="x", alpha=0.25, linestyle="--")
    for bar, v in zip(b1, pct_log):
        ax.text(v + 0.18, bar.get_y() + bar.get_height() / 2.0, f"{v:.1f}%", va="center", ha="left", fontsize=7.4, color="#922B21", fontweight="bold")
    for bar, v in zip(b2, pct_lin):
        ax.text(v + 0.18, bar.get_y() + bar.get_height() / 2.0, f"{v:.1f}%", va="center", ha="left", fontsize=7.4, color="#1B4F72")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.4)

    fig2_png = os.path.join(fig_dir, "fig2_real_world_audits.png")
    fig2_pdf = os.path.join(fig_dir, "fig2_real_world_audits.pdf")
    fig.savefig(fig2_png, bbox_inches="tight")
    fig.savefig(fig2_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {fig2_png} & .pdf")


if __name__ == "__main__":
    generate_figures()
