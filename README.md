# Spectral Inconsistency Entropy: Distinguishing Local from Systemic Contradictions in Pairwise Comparison Graphs

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25233827.svg)](https://doi.org/10.5281/zenodo.25233827)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0007--4317--9302-A6CE39.svg)](https://orcid.org/0009-0007-4317-9302)
[![Release v1.1.0](https://img.shields.io/badge/Release-v1.1.0-orange.svg)](https://github.com/nauheimervater/spectral-inconsistency-entropy/releases/tag/v1.1.0)
[![Paper: PDF](https://img.shields.io/badge/Paper-PDF-red.svg)](paper/Spectral_Inconsistency_Entropy.pdf)

> **Spectral Inconsistency Entropy: Distinguishing Local from Systemic Contradictions in Pairwise Comparison Graphs**  
> Thomas Nauheimer ([`github.com/nauheimervater`](https://github.com/nauheimervater)), December 2026 (v1.1.0).  
> Paper: [`paper/Spectral_Inconsistency_Entropy.pdf`](paper/Spectral_Inconsistency_Entropy.pdf) · Source: [`paper/Spectral_Inconsistency_Entropy.md`](paper/Spectral_Inconsistency_Entropy.md) · LaTeX: [`paper/Spectral_Inconsistency_Entropy.tex`](paper/Spectral_Inconsistency_Entropy.tex)

---

## Summary of Main Results

Classical HodgeRank (Jiang et al., 2011) decomposes an antisymmetric edge comparison flow $w \in \mathbb{R}^{|E|}$ into a consistent gradient flow $B_0^T s^*$ and a cyclic residual $r = \Pi_{\mathcal{Z}} w \in \mathcal{Z} = \ker(B_0)$. While the classical inconsistency ratio $\rho(G, w) = \|r\|_2^2 / \|w\|_2^2$ measures the *total magnitude* of inconsistency, it confounds the ground-truth score scale with fault topology and has **ROC-AUC = 0.500** when distinguishing a single corrupted comparison ($k = 1$) from systemic network-wide noise at matched $\rho$.

This repository introduces **Spectral Inconsistency Entropy ($H$)**—the Shannon entropy of the cyclic residual's energy distribution across the distinct eigenspaces $\Lambda(G)$ of the cycle-restricted 1-up-Laplacian $L_{\mathcal{Z}} = Z^T B_1 B_1^T Z$—paired with a **cycle-leverage cosine localizer** for pinpointing corrupted matchups.

1. **Theorem 1 (Universal Clique Degeneracy via Eckmann Identity):** On every complete graph $K_n$ ($n \ge 3$), $B_0^T B_0 + B_1 B_1^T = n I_{|E|}$, forcing $L_{\mathcal{Z}} = n I_{\beta_1(K_n)}$ with single eigenvalue $\lambda = n$ of multiplicity $\beta_1(K_n) = (n-1)(n-2)/2$, so $H(K_n, w) \equiv 0$ identically (confirmed on real complete human preference data: PrefLib Sushi-10).
2. **Theorem 2 (Harmonic–Curl Separation & Scale/Potential Invariance):** The $\lambda = 0$ eigenspace of $L_{\mathcal{Z}}$ is canonically isomorphic to $\mathcal{H}^1(\mathcal{K}_2(G)) = \ker(B_0) \cap \ker(B_1^T)$, while $\lambda > 0$ spans $\operatorname{im}(B_1)$, and $H(G, B_0^T s + \alpha \delta) = H(G, \delta)$ is strictly invariant to node potentials $s$ and fault scale $\alpha \neq 0$.
3. **Theorem 3 (Exact Isotropic Dirichlet–Digamma Asymptote):** Under isotropic Gaussian cycle noise $c \sim \mathcal{N}(0, \sigma^2 I_{\beta_1})$, eigenspace energy fractions follow $\operatorname{Dirichlet}(d_1/2, \dots, d_{|\Lambda|}/2)$ with closed-form expected entropy:
   $$H_{\text{iso}}(G) = \frac{1}{\ln 2} \sum_{\lambda \in \Lambda(G)} \frac{d_\lambda}{\beta_1(G)} \left[ \psi\!\left(\frac{\beta_1(G)}{2} + 1\right) - \psi\!\left(\frac{d_\lambda}{2} + 1\right) \right] \le H_{\text{sys}}(G) = -\sum_{\lambda \in \Lambda(G)} \frac{d_\lambda}{\beta_1(G)} \log_2 \frac{d_\lambda}{\beta_1(G)}.$$
4. **Matched-$\rho$ Separability & Real-World Empirical Audits (new in v1.1.0):**
   - On four curated real-world pairwise datasets bundled in [`data/`](data/) (**LMArena Chatbot Arena 55k**, **NFL 2024 & 2025 Regular Seasons**, **PrefLib Sushi-10 & Sushi-100**), $H(G, w)$ separates localized ($k=1$) from systemic faults at **identical classical $\rho$** with **ROC-AUC = 0.881–1.000** (vs. **0.500** for classical $\rho$) and **$99.4\%$–$100.0\%$ unique Top-1 localization**.
   - On **Chatbot Arena 55k ($n \ge 50$, $|V|=54, |E|=323$)**, the diagnostic automatically detects a real **Bradley–Terry log-odds boundary saturation artifact** (`dolly-v2-12b vs. gpt-4-0314`, 0–53–3 votes, explaining **$10.6\%$ of $\|r\|_2^2$**, $z = -2.58, p = 0.007$) that disappears when switching to bounded linear net win-rates ($z = -1.02, p = 0.158$).
   - **Spectral-gap stability:** Chatbot Arena ($n \ge 50$), NFL 2024, and NFL 2025 yield bit-for-bit identical $|\Lambda|$, $H_{\text{obs}}$, and $H_{\text{iso}}$ across four orders of magnitude of `eig_tol` ($10^{-8}$ to $10^{-4}$).

![Edit-Distance Convergence and Matched-rho ROC-AUC](paper/figures/fig1_edit_distance_and_roc.png)

![Real-World Audits and Chatbot Arena Cycle-Leverage Spotlight](paper/figures/fig2_real_world_audits.png)

---

## Real-World Benchmark Summary

| Real-World Dataset | $|V|$ | $|E|$ | $\beta_1$ | $|\Lambda|$ | $\rho_{\text{obs}}$ | $H(k=1)$ | $H_{\text{obs}}$ | $H_{\text{iso}}$ | $z$-score | Matched-$\rho$ AUC($H$) | Unique Loc. |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Chatbot Arena 55k** ($n \ge 50$, log-odds) | 54 | 323 | 270 | 266 | $0.0740$ | $4.281$ | **$6.811$** | $7.013$ | **$-2.58$** | **$1.0000$** | **99.4%** |
| **Chatbot Arena 55k** ($n \ge 50$, win-rate) | 54 | 323 | 270 | 266 | $0.0755$ | $4.281$ | $6.933$ | $7.013$ | $-1.02$ | **$1.0000$** | **99.4%** |
| **NFL 2024 Regular Season** (point diff) | 32 | 224 | 193 | 52 | $0.5674$ | $3.514$ | $4.711$ | $4.537$ | $+1.09$ | **$0.8812$** | **100.0%** |
| **NFL 2025 Regular Season** (point diff) | 32 | 224 | 193 | 59 | $0.6156$ | $3.407$ | $4.963$ | $4.767$ | $+1.26$ | **$0.9998$** | **100.0%** |
| **PrefLib Sushi-10** (Complete $K_{10}$) | 10 | 45 | 36 | 1 | $0.0439$ | $0.000$ | **$0.000$** | $0.000$ | Thm. 1 | $0.5000$ | **100.0%** |
| **PrefLib Sushi-100** ($n \ge 80$, incomplete) | 54 | 849 | 796 | 318 | $0.0507$ | $1.781$ | $6.990$ | $7.008$ | $-0.26$ | **$1.0000$** | **100.0%** |

*(Classical HodgeRank $\rho$ has $\text{AUC}(\rho) = 0.5000$ on every dataset at matched $\rho$.)*

---

## Quickstart & Offline Reproduction

```bash
git clone https://github.com/nauheimervater/spectral-inconsistency-entropy.git
cd spectral-inconsistency-entropy
pip install -r requirements.txt

# Run all 10 unit tests (Theorems 1-3, invariance, matched-rho, real datasets)
python -m unittest discover -s tests -v

# Reproduce all synthetic, matched-rho, and real-world tables offline
python examples/reproduce_all.py

# Regenerate publication figures and PDF
python paper/generate_figures.py
python paper/generate_paper_pdf.py
```

### Changelog (v1.1.0)
- Added four curated offline real-world datasets in [`data/`](data/) (Chatbot Arena 55k, NFL 2024 & 2025, PrefLib Sushi-10 & Sushi-100) and `audit_comparison_graph()`.
- Added controlled matched-$\rho$ ROC-AUC benchmark (`run_matched_rho_benchmark()`) demonstrating $\text{AUC}(\rho) = 0.500$ vs. $\text{AUC}(H) \in [0.758, 1.000]$.
- Upgraded `compute_spectral_entropy()` to fast $O(\beta_1^2)$ eigenvector projections (`eigenvectors_Z`), supporting string node labels and large real-world graphs.
- **v1.0.0 fix:** Stripped two NetworkX rewiring self-loops `[(2, 2), (11, 11)]` in `relaxed_caveman_graph(4, 5, 0.15, seed=42)` (updating Modular League from $|E|=40$ to the true simple graph $|E|=38, \beta_1=19$) and switched localization reporting to strict unique identifiability (`exact_single_fault_localization_accuracy()`).

---

## Citation

```bibtex
@misc{nauheimer2026spectral,
  author       = {Thomas Nauheimer},
  title        = {Spectral Inconsistency Entropy: Distinguishing Local from Systemic Contradictions in Pairwise Comparison Graphs},
  year         = {2026},
  month        = dec,
  version      = {1.1.0},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25233827},
  url          = {https://doi.org/10.5281/zenodo.25233827}
}
```
