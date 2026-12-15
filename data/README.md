# Curated Real-World Pairwise Comparison Datasets

All files in this directory are compact, aggregated pairwise comparison tables derived from publicly available research datasets. They contain **only** aggregated vote counts or factual game score differentials (no raw user prompts, no personal data, no proprietary text) so that every real-world benchmark in the paper reproduces offline in seconds.

## Datasets, Provenance, and Licenses

1. **`chatbot_arena_55k_pairs.csv`** (`sha256: b8974e1d1203c91d`, 55 KB)
   - **Source:** LMArena / LMSYS Chatbot Arena Human Preference 55k (`lmarena-ai/arena-human-preference-55k`, Hugging Face Parquet `train/0.parquet`), 57,477 human pairwise comparisons across 64 LLMs (1,275 unique unordered model pairs).
   - **Reference:** W.-L. Chiang, L. Zheng, Y. Sheng, A. N. Angelopoulos, T. Li, D. Li, B. Zhu, H. Zhang, M. Jordan, J. E. Gonzalez, and I. Stoica, *"Chatbot Arena: An Open Platform for Evaluating LLMs by Human Preference,"* ICML 2024 (arXiv:2403.04132).
   - **License:** CC-BY-4.0 / Apache-2.0 (model-pair vote counts aggregated canonically by lexicographical pair `(model_u, model_v)` with `model_u < model_v`).
   - **Edge Flows Tested:**
     - Bradley–Terry Haldane–Anscombe smoothed log-odds: $w_{u \to v} = \ln\frac{\text{wins}_v + 0.5\,\text{ties} + 0.5}{\text{wins}_u + 0.5\,\text{ties} + 0.5}$.
     - Bounded linear net win-rate: $w_{u \to v} = (\text{wins}_v - \text{wins}_u) / (\text{wins}_u + \text{wins}_v + \text{ties}) \in [-1, 1]$.

2. **`nfl_2024_2025_reg_pairs.csv`** (`sha256: 056c11c588c8f91e`, 13.7 KB)
   - **Source:** `nflverse/nfldata` (`data/games.csv`), 2024 and 2025 NFL regular seasons (`game_type == "REG"`, 32 teams, 272 games, 224 unique unordered matchups per season).
   - **Reference:** nflverse open sports data repository (`https://github.com/nflverse/nfldata`).
   - **License:** CC-BY-4.0 / public factual game outcomes.
   - **Edge Flow:** Mean point differential $w_{u \to v} = \overline{\text{score}(v) - \text{score}(u)}$ over the regular-season games played between `team_u` and `team_v` (`team_u < team_v`).

3. **`preflib_sushi10_pairs.csv`** (`sha256: c1654d943e74c6ad`, 2.3 KB) & **`preflib_sushi100_pairs.csv`** (`sha256: 7732c4c196475254`, 285 KB)
   - **Source:** PrefLib Dataset `00014` (`00014-00000001.soc`: 5,000 complete strict rankings over 10 sushi items; `00014-00000002.soi`: 5,000 incomplete top-10 rankings drawn from 100 sushi items).
   - **References:** T. Kamishima, *"Nantonac Collaborative Filtering: Recommendation Based on Order Responses,"* KDD 2003; N. Mattei and T. Walsh, *"PrefLib: A Library for Preferences,"* ADT 2013 (`https://github.com/PrefLib/PrefLib-Data`).
   - **License:** Open academic benchmark data (PrefLib).
   - **Edge Flow:** Smoothed pairwise log-odds $w_{u \to v} = \ln\frac{\text{wins}_v + 0.5}{\text{wins}_u + 0.5}$, where `wins_v` counts ballots ranking `item_v` strictly above `item_u`.
