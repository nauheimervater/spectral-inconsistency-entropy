"""
Loaders for curated real-world pairwise comparison datasets shipped in data/.

Edge flow convention matches build_hodge_operators:
for canonical edge (u, v) with u < v, (B0^T s)_{(u,v)} = s(v) - s(u),
so positive flow w_{(u,v)} > 0 indicates preference/victory for v over u.
"""

from __future__ import annotations

import csv
import math
import os
from typing import Dict, Tuple
import networkx as nx


def default_data_dir() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))


def load_chatbot_arena_55k(
    min_votes: int = 50,
    flow_mode: str = "log_odds",
    data_dir: str | None = None,
) -> Tuple[nx.Graph, Dict[Tuple[str, str], float]]:
    """
    Load the aggregated LMArena Chatbot Arena 55k human-preference comparison graph.

    Parameters
    ----------
    min_votes : int
        Minimum total pairwise votes required to include an edge (default 50).
    flow_mode : {'log_odds', 'win_rate'}
        'log_odds' uses Haldane-Anscombe smoothed Bradley-Terry log-odds
        ln((wins_v + 0.5*ties + 0.5) / (wins_u + 0.5*ties + 0.5));
        'win_rate' uses bounded linear net win-rate (wins_v - wins_u) / total_votes.
    """
    d = data_dir or default_data_dir()
    path = os.path.join(d, "chatbot_arena_55k_pairs.csv")
    G = nx.Graph()
    flow: Dict[Tuple[str, str], float] = {}
    with open(path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            n_tot = int(r["total_votes"])
            if n_tot < min_votes:
                continue
            u, v = r["model_u"], r["model_v"]
            wu, wv, ties = int(r["wins_u"]), int(r["wins_v"]), int(r["ties"])
            if u > v:
                u, v, wu, wv = v, u, wv, wu
            G.add_edge(u, v, total_votes=n_tot, wins_u=wu, wins_v=wv, ties=ties)
            if flow_mode == "log_odds":
                flow[(u, v)] = math.log((wv + 0.5 * ties + 0.5) / (wu + 0.5 * ties + 0.5))
            elif flow_mode == "win_rate":
                flow[(u, v)] = (wv - wu) / float(n_tot)
            else:
                raise ValueError(f"Unknown flow_mode: {flow_mode}")
    return G, flow


def load_nfl_regular_season(
    season: int = 2025,
    data_dir: str | None = None,
) -> Tuple[nx.Graph, Dict[Tuple[str, str], float]]:
    """
    Load an NFL regular-season pairwise comparison graph (32 teams, 224 matchups),
    with edge flow equal to mean point differential (score_v - score_u).
    """
    d = data_dir or default_data_dir()
    path = os.path.join(d, "nfl_2024_2025_reg_pairs.csv")
    G = nx.Graph()
    flow: Dict[Tuple[str, str], float] = {}
    with open(path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if int(r["season"]) != int(season):
                continue
            u, v = r["team_u"], r["team_v"]
            diff = float(r["mean_diff_v_minus_u"])
            if u > v:
                u, v, diff = v, u, -diff
            G.add_edge(u, v, games=int(r["games"]))
            flow[(u, v)] = diff
    return G, flow


def load_preflib_sushi(
    variant: str = "sushi10",
    min_comparisons: int = 1,
    data_dir: str | None = None,
) -> Tuple[nx.Graph, Dict[Tuple[str, str], float]]:
    """
    Load PrefLib Sushi-10 (complete K_10) or Sushi-100 (incomplete 100-item rankings)
    with Haldane-Anscombe smoothed pairwise log-odds.
    """
    d = data_dir or default_data_dir()
    if variant == "sushi10":
        path = os.path.join(d, "preflib_sushi10_pairs.csv")
    elif variant == "sushi100":
        path = os.path.join(d, "preflib_sushi100_pairs.csv")
    else:
        raise ValueError(f"Unknown sushi variant: {variant}")

    G = nx.Graph()
    flow: Dict[Tuple[str, str], float] = {}
    with open(path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            n_tot = int(r["total_comparisons"])
            if n_tot < min_comparisons:
                continue
            u, v = r["item_u"], r["item_v"]
            wu, wv = int(r["wins_u"]), int(r["wins_v"])
            if u > v:
                u, v, wu, wv = v, u, wv, wu
            G.add_edge(u, v, total_comparisons=n_tot, wins_u=wu, wins_v=wv)
            flow[(u, v)] = math.log((wv + 0.5) / (wu + 0.5))
    return G, flow
