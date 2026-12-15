# Spectral Inconsistency Entropy: Distinguishing Local from Systemic Contradictions in Pairwise Comparison Graphs

**Thomas Nauheimer**  
Independent Researcher · [`github.com/nauheimervater`](https://github.com/nauheimervater)  
December 2026 (v1.1.0; first released November 2026)

---

## Abstract

Pairwise comparison data—arising in sports rankings, autonomous sensor fusion, peer review, and RLHF preference modeling—frequently exhibits cyclic inconsistencies. While classical combinatorial Hodge theory (HodgeRank) quantifies the total magnitude of inconsistency via the cyclic residual ratio $\rho(G, w) = \|r\|_2^2 / \|w\|_2^2$, it confounds the ground-truth score scale with fault topology and cannot distinguish a single corrupted comparison ($L_0$ edit distance $k = 1$) from network-wide systemic contradictions when $\rho$ is matched.

In this paper, we introduce **Spectral Inconsistency Entropy ($H$)**, a scale- and potential-invariant diagnostic defined as the Shannon entropy of the cyclic residual's energy projection across the distinct eigenspaces $\Lambda(G)$ of the cycle-restricted 1-up-Laplacian $L_{\mathcal{Z}} = Z^T B_1 B_1^T Z$, paired with a **cycle-leverage cosine localizer** for pinpointing individual corrupted comparisons. We establish five main results:

1. **Universal Clique Degeneracy (Theorem 1):** Using the simplicial Eckmann identity $B_0^T B_0 + B_1 B_1^T = n I_{|E|}$ on the clique 2-complex of $K_n$, we prove that $L_{\mathcal{Z}} = n I_{\beta_1(K_n)}$ possesses a single eigenvalue $\lambda = n$ of multiplicity $\beta_1(K_n) = (n-1)(n-2)/2$ for every $n \ge 3$, so $H(K_n, w) \equiv 0$ identically.
2. **Harmonic–Curl Separation and Scale/Potential Invariance (Theorem 2):** On any graph $G$, the $\lambda = 0$ eigenspace of $L_{\mathcal{Z}}$ is canonically isomorphic to $\mathcal{H}^1(\mathcal{K}_2(G)) = \ker(B_0) \cap \ker(B_1^T)$ (non-triangular global cycles of length $\ge 4$), while $\lambda > 0$ eigenspaces span triangular curl $\operatorname{im}(B_1)$. Moreover, $H(G, B_0^T s + \alpha \delta) = H(G, \delta)$ is strictly invariant to ground-truth node potentials $s$ and perturbation scale $\alpha \neq 0$.
3. **Exact Isotropic Dirichlet–Digamma Asymptote (Theorem 3):** Under isotropic Gaussian cycle noise $c \sim \mathcal{N}(0, \sigma^2 I_{\beta_1})$, the eigenspace energy fractions follow $\operatorname{Dirichlet}(d_1/2, \dots, d_{|\Lambda|}/2)$ with closed-form expected entropy
   $$H_{\text{iso}}(G) = \frac{1}{\ln 2} \sum_{\lambda \in \Lambda(G)} \frac{d_\lambda}{\beta_1(G)} \left[ \psi\!\left(\frac{\beta_1(G)}{2} + 1\right) - \psi\!\left(\frac{d_\lambda}{2} + 1\right) \right] \le H_{\text{sys}}(G) = -\sum_{\lambda \in \Lambda(G)} \frac{d_\lambda}{\beta_1(G)} \log_2 \frac{d_\lambda}{\beta_1(G)}.$$
4. **Matched-$\rho$ Regime Separability & Structural Boundaries:** When localized ($k=1$) and systemic faults are scaled to have the **exact same classical $\rho(G, w)$** (forcing $\rho$'s ROC-AUC $= 0.5000$), $H(G, w)$ separates localized from systemic contradictions with ROC-AUC $= 0.758\text{–}0.897$ on heterogeneous/modular synthetic graphs and **$0.881\text{–}1.000$ on sparse real-world comparison networks**, while inverting on regular lattices (`Triangular Sensor Grid`, AUC $= 0.175$) due to Bloch-wave delocalization.
5. **Real-World Empirical Audits across Three Domains:** Evaluating four public real-world pairwise datasets—**LMArena Chatbot Arena 55k** (57,477 human LLM votes), **NFL 2024 & 2025 Regular Seasons**, and **PrefLib Sushi-10 / Sushi-100** (5,000 human ballots)—confirms Theorem 1 directly on complete human preference data ($K_{10}$, $H = 0$, 100% localization), verifies exact convergence to $H_{\text{iso}}(G)$ along real graph topologies, reveals conference-induced spectral degeneracy in the NFL schedule ($|\Lambda| \in \{52, 59\}$ vs. $\beta_1 = 193$), and **automatically detects a localized Bradley–Terry log-odds saturation artifact** in Chatbot Arena (`dolly-v2-12b vs. gpt-4-0314`, 0–53–3 votes, explaining $10.6\%$ of $\|r\|_2^2$, $z = -2.58, p = 0.007$) that disappears under bounded linear net win-rates ($z = -1.02, p = 0.158$).

---

## 1. Introduction

Deriving a global ranking or scalar potential from noisy pairwise comparisons is a foundational problem across statistics, machine learning, and control theory, with direct applications to sports tournaments, peer review, autonomous sensor fusion, and reinforcement learning from human feedback (RLHF). Given a simple undirected comparison graph $G = (V, E)$ with $|V| = n$ vertices and $|E| = m$ oriented edges, an antisymmetric edge flow $w \in \mathbb{R}^m$ ($w(i \to j) = -w(j \to i)$) records the observed preference margin between items $i$ and $j$.

The flow $w$ is globally consistent if and only if there exists a node potential $s: V \to \mathbb{R}$ such that $w = B_0^T s$, where $B_0 \in \mathbb{R}^{n \times m}$ is the signed vertex-edge incidence matrix. Combinatorial Hodge theory (Jiang, Lim, Yao, and Ye, 2011) decomposes $\mathbb{R}^m$ orthogonally into three subspaces:
$$w = \underbrace{B_0^T s^*}_{\text{gradient (consistent)}} \oplus \underbrace{r_{\text{curl}}}_{\text{triangular curl } \in \operatorname{im}(B_1)} \oplus \underbrace{r_{\text{harm}}}_{\text{harmonic } \in \ker(B_0) \cap \ker(B_1^T)},$$
where $r = r_{\text{curl}} \oplus r_{\text{harm}} = \Pi_{\mathcal{Z}} w \in \mathcal{Z} = \ker(B_0)$ is the total cyclic residual. The classical HodgeRank inconsistency index
$$\rho(G, w) = \frac{\|r\|_2^2}{\|w\|_2^2} \in [0, 1]$$
quantifies the *fraction of total flow energy* that is inconsistent.

However, $\rho(G, w)$ suffers from two structural limitations:
1. **Confounding of scale and topology:** Because $\|w\|_2^2 = \|B_0^T s^*\|_2^2 + \|r\|_2^2$, rescaling the ground-truth potential $s^*$ or the perturbation amplitude $\alpha$ arbitrarily shifts $\rho(G, w)$ even when the topological structure of the contradictions is unchanged.
2. **Topological blindness at matched $\rho$:** Two comparison datasets with the exact same $\rho(G, w)$ can arise from opposite regimes—one caused by a single corrupted sensor, log-odds outlier, or rogue evaluator ($L_0$ edit distance $k = 1$), and the other caused by diffuse network-wide contradictions ($k \sim m$).

To separate localized faults from systemic contradictions independently of ground-truth score scales and fault magnitudes, we analyze the spectral distribution of the cyclic residual $r$ over the eigenspaces of the cycle-restricted 1-up-Laplacian.

---

## 2. Mathematical Framework

### 2.1 Simplicial Boundary Operators and the Cycle Space

Let $\mathcal{K}_2(G) = (V, E, T)$ denote the clique 2-complex of a simple graph $G$ (no self-loops or parallel edges), where $E$ is the set of edges oriented canonically as $(u, v)$ with $u < v$ and $T$ is the set of 3-cliques (triangles $(u, v, w)$ with $u < v < w$).
- The vertex-to-edge incidence matrix $B_0 \in \mathbb{R}^{|V| \times |E|}$ has entries $(B_0)_{u, (u,v)} = -1$ and $(B_0)_{v, (u,v)} = +1$, so $(B_0^T s)_{(u,v)} = s(v) - s(u)$.
- The edge-to-triangle boundary matrix $B_1 \in \mathbb{R}^{|E| \times |T|}$ has entries $(B_1)_{(u,v), (u,v,w)} = +1$, $(B_1)_{(v,w), (u,v,w)} = +1$, and $(B_1)_{(u,w), (u,v,w)} = -1$.

Since $B_0 B_1 = 0$, we have $\operatorname{im}(B_1) \subseteq \mathcal{Z} := \ker(B_0)$. If $G$ has $c(G)$ connected components, the cycle space $\mathcal{Z}$ has dimension equal to the first Betti number of the 1-skeleton:
$$\beta_1(G) = \dim \mathcal{Z} = |E| - |V| + c(G).$$
Let $Z \in \mathbb{R}^{|E| \times \beta_1(G)}$ be a matrix whose columns form an orthonormal basis of $\mathcal{Z}$ ($Z^T Z = I_{\beta_1(G)}$, $B_0 Z = 0$), so $\Pi_{\mathcal{Z}} = Z Z^T$ is the orthogonal projector onto $\mathcal{Z}$.

### 2.2 The Cycle-Restricted 1-Up-Laplacian and Spectral Inconsistency Entropy

The combinatorial 1-Hodge Laplacian on $\mathbb{R}^{|E|}$ splits into the down-Laplacian $L_1^{\text{down}} = B_0^T B_0$ and the up-Laplacian $L_1^{\text{up}} = B_1 B_1^T$. Because $L_1^{\text{down}}$ vanishes identically on $\mathcal{Z} = \ker(B_0)$, the action of the Hodge 1-Laplacian on the cycle space is governed entirely by the symmetric positive semi-definite **cycle-restricted 1-up-Laplacian**:
$$L_{\mathcal{Z}} := Z^T L_1^{\text{up}} Z = (B_1^T Z)^T (B_1^T Z) \in \mathbb{R}^{\beta_1(G) \times \beta_1(G)}.$$

Let $\Lambda(G) = \{\lambda_1 < \lambda_2 < \dots < \lambda_{|\Lambda|}\}$ denote the set of **distinct** eigenvalues of $L_{\mathcal{Z}}$, with corresponding eigenspace multiplicities $d_\lambda = \dim V_\lambda$ ($\sum_{\lambda \in \Lambda} d_\lambda = \beta_1(G)$) and orthogonal eigenspace projectors $P_\lambda = V_\lambda V_\lambda^T \in \mathbb{R}^{\beta_1(G) \times \beta_1(G)}$ ($\sum_{\lambda \in \Lambda} P_\lambda = I_{\beta_1(G)}$).

**Definition 1 (Spectral Inconsistency Entropy):** For any edge flow $w \in \mathbb{R}^{|E|}$ with non-zero cyclic residual $c = Z^T w \neq 0$ ($r = Z c$), the spectral energy distribution over $\Lambda(G)$ is
$$p_\lambda(G, w) = \frac{\|P_\lambda c\|_2^2}{\|c\|_2^2} = \frac{\|V_\lambda^T c\|_2^2}{\|c\|_2^2}, \qquad \lambda \in \Lambda(G), \qquad \sum_{\lambda \in \Lambda(G)} p_\lambda(G, w) = 1.$$
The **Spectral Inconsistency Entropy** (in bits) is the Shannon entropy of $p(G, w)$:
$$H(G, w) = -\sum_{\lambda \in \Lambda(G)} p_\lambda(G, w) \log_2 p_\lambda(G, w) \in [0, \log_2 |\Lambda(G)|].$$
By convention, $H(G, w) = 0$ if $c = 0$ or $|\Lambda(G)| \le 1$. Evaluating $p_\lambda$ via a single matrix–vector product $V^T c$ followed by per-eigenspace squared-norm aggregation requires $O(\beta_1^2)$ time and avoids materializing $|\Lambda|$ dense $\beta_1 \times \beta_1$ projectors, scaling smoothly to real-world networks with hundreds of edges.

---

## 3. Theoretical Results

### 3.1 Universal Degeneracy on Complete Graphs ($K_n$)

Defining $H(G, w)$ over distinct eigenspaces $V_\lambda$ rather than arbitrary eigenvector bases guarantees invariance under the graph automorphism group $\operatorname{Aut}(G)$. On every complete graph $K_n$ ($n \ge 3$), $\operatorname{Aut}(K_n) = S_n$ collapses the spectrum of $L_{\mathcal{Z}}$ to a single eigenvalue.

**Theorem 1 (Universal Clique Degeneracy via Eckmann Identity):** *For every complete graph $K_n$ with $n \ge 3$ vertices, the 1-Hodge Laplacian on the clique 2-complex $\mathcal{K}_2(K_n)$ satisfies the exact scalar identity*
$$L_1 = B_0^T B_0 + B_1 B_1^T = n \, I_{|E|}.$$
*Consequently, the cycle-restricted 1-up-Laplacian is a scalar multiple of the identity,*
$$L_{\mathcal{Z}} = n \, I_{\beta_1(K_n)}, \qquad \beta_1(K_n) = \frac{(n-1)(n-2)}{2},$$
*possessing a single distinct eigenvalue $\lambda = n$ of multiplicity $\beta_1(K_n)$. Therefore, $H(K_n, w) \equiv 0$ identically for all $n \ge 3$ and all edge flows $w \in \mathbb{R}^{\binom{n}{2}}$.*

**Proof:** Let $e = (u, v)$ and $e' = (u', v')$ be two canonically oriented edges in $K_n$ ($u < v$, $u' < v'$).
1. **Diagonal entries ($e = e'$):** Edge $e$ has 2 endpoints, contributing $(B_0^T B_0)_{e, e} = 2$, and belongs to $n - 2$ triangles $(u, v, w)$, contributing $(B_1 B_1^T)_{e, e} = n - 2$. Thus $(B_0^T B_0 + B_1 B_1^T)_{e, e} = n$.
2. **Disjoint edges ($\{u, v\} \cap \{u', v'\} = \emptyset$):** Neither a shared vertex nor a shared triangle exists, so $(B_0^T B_0)_{e, e'} = (B_1 B_1^T)_{e, e'} = 0$.
3. **Adjacent edges ($|\{u, v\} \cap \{u', v'\}| = 1$):** Suppose $u = u'$ with $v < v'$. Then $(B_0^T B_0)_{e, e'} = (-1)(-1) = +1$, whereas in their unique common triangle $t = (u, v, v')$, $(B_1)_{(u,v), t} = +1$ and $(B_1)_{(u,v'), t} = -1$, giving $(B_1 B_1^T)_{e, e'} = -1$. The two terms cancel identically (and symmetrically for every relative orientation).

Hence $B_0^T B_0 + B_1 B_1^T = n I_{|E|}$. Restricting to $\mathcal{Z} = \ker(B_0)$, where $B_0 Z = 0$, yields $L_{\mathcal{Z}} = Z^T B_1 B_1^T Z = n Z^T Z = n I_{\beta_1(K_n)}$. Since $|\Lambda(K_n)| = 1$, $H(K_n, w) = 0$. $\square$

### 3.2 Harmonic–Curl Separation and Scale/Potential Invariance

**Theorem 2 (Harmonic–Curl Separation & Potential/Scale Invariance):** *Let $G = (V, E)$ be any simple graph with cycle space $\mathcal{Z} = \ker(B_0)$.*
1. *The kernel of $L_{\mathcal{Z}}$ (the $\lambda = 0$ eigenspace $V_0$) is canonically isomorphic via $c \mapsto Z c$ to the harmonic subspace $\mathcal{H}^1(\mathcal{K}_2(G)) = \ker(B_0) \cap \ker(B_1^T)$, whose dimension is $\beta_1(\mathcal{K}_2(G)) = \beta_1(G) - \operatorname{rank}(B_1)$. The strictly positive eigenspaces $\bigoplus_{\lambda > 0} V_\lambda$ map isomorphically onto the triangular curl subspace $\operatorname{im}(B_1)$.*
2. *For any ground-truth score vector $s \in \mathbb{R}^{|V|}$, any perturbation $\delta \notin \operatorname{im}(B_0^T)$, and any non-zero scalar $\alpha \in \mathbb{R} \setminus \{0\}$,*
   $$H(G, B_0^T s + \alpha \delta) = H(G, \delta).$$

**Proof:** (1) Since $L_{\mathcal{Z}} = (B_1^T Z)^T (B_1^T Z)$, $L_{\mathcal{Z}} c = 0 \iff B_1^T (Z c) = 0$. As $Z$ maps $\mathbb{R}^{\beta_1(G)}$ isometrically onto $\ker(B_0)$, $Z(V_0) = \ker(B_0) \cap \ker(B_1^T) = \mathcal{H}^1(\mathcal{K}_2(G))$ and $Z(\bigoplus_{\lambda > 0} V_\lambda) = \operatorname{im}(B_1)$. (2) Because $B_0 Z = 0$, $Z^T (B_0^T s + \alpha \delta) = \alpha Z^T \delta$, so $p_\lambda(G, B_0^T s + \alpha \delta) = \frac{\alpha^2 \|P_\lambda Z^T \delta\|_2^2}{\alpha^2 \|Z^T \delta\|_2^2} = p_\lambda(G, \delta)$. $\square$

### 3.3 Exact Isotropic Dirichlet–Digamma Asymptote and Concavity Mixing

When $k = 1$ edge $e_j$ is corrupted by $\delta = \alpha \mathbf{e}_j$, Theorem 2 implies that $H(G, B_0^T s + \alpha \mathbf{e}_j) = H(G, \mathbf{e}_j)$ is completely deterministic and depends only on the topology around edge $e_j$. As $k$ independent corruptions accumulate across the network, the cyclic residual approaches an isotropic Gaussian vector in $\mathcal{Z}$.

**Theorem 3 (Dirichlet–Digamma Isotropic Asymptote & Expected Energy Concavity):**
1. *Suppose $k$ edges $S \subseteq E$ are perturbed by independent zero-mean variables $\delta = \sum_{j \in S} \alpha_j \mathbf{e}_j$ with $\mathbb{E}[\alpha_j] = 0$ and $\mathbb{E}[\alpha_j^2] = \sigma^2$. Then the expected spectral energy distribution $\bar{p}_\lambda(S) = \frac{\mathbb{E}[\|P_\lambda Z^T \delta\|_2^2]}{\mathbb{E}[\|Z^T \delta\|_2^2]} = \sum_{j \in S} \gamma_j p_\lambda(G, \mathbf{e}_j)$ (where $\gamma_j = \|Z^T \mathbf{e}_j\|_2^2 / \sum_{i \in S} \|Z^T \mathbf{e}_i\|_2^2$) satisfies*
   $$H(\bar{p}(S)) \ge \sum_{j \in S} \gamma_j H(G, \mathbf{e}_j),$$
   *with strict inequality whenever at least two edges in $S$ have distinct spectral profiles. For $S = E$, $\bar{p}_\lambda(E) = d_\lambda / \beta_1(G)$ attains the Jensen structural capacity*
   $$H_{\text{sys}}(G) = -\sum_{\lambda \in \Lambda(G)} \frac{d_\lambda}{\beta_1(G)} \log_2 \frac{d_\lambda}{\beta_1(G)} \le \log_2 |\Lambda(G)|.$$
2. *For a single realization of isotropic Gaussian cycle noise $c \sim \mathcal{N}(0, \sigma^2 I_{\beta_1(G)})$, the independent chi-squared norms $\|P_\lambda c\|_2^2 \sim \sigma^2 \chi^2_{d_\lambda}$ induce $(p_\lambda)_{\lambda \in \Lambda} \sim \operatorname{Dirichlet}(d_1/2, \dots, d_{|\Lambda|}/2)$ on the simplex. The exact expected Spectral Inconsistency Entropy is*
   $$H_{\text{iso}}(G) := \mathbb{E}_{c \sim \mathcal{N}(0, I_{\beta_1})}[H(G, Z c)] = \frac{1}{\ln 2} \sum_{\lambda \in \Lambda(G)} \frac{d_\lambda}{\beta_1(G)} \left[ \psi\!\left(\frac{\beta_1(G)}{2} + 1\right) - \psi\!\left(\frac{d_\lambda}{2} + 1\right) \right],$$
   *where $\psi(z) = \Gamma'(z)/\Gamma(z)$ is the digamma function. When all $\beta_1(G)$ eigenvalues are simple ($d_\lambda = 1$), $H_{\text{iso}}(G) = \frac{\psi(\beta_1(G)/2 + 1) - \psi(3/2)}{\ln 2} \approx \log_2 \beta_1(G) - 0.7296\text{ bits}$.*

**Proof:** (1) By independence and zero mean, $\mathbb{E}[\|P_\lambda Z^T \delta\|_2^2] = \sigma^2 \sum_{j \in S} \|P_\lambda Z^T \mathbf{e}_j\|_2^2$. Summing over $S = E$ yields $\operatorname{Tr}(P_\lambda Z^T I_{|E|} Z P_\lambda) = \operatorname{Tr}(P_\lambda) = d_\lambda$, and strict concavity of Shannon entropy gives the Jensen inequality. (2) Under $c \sim \mathcal{N}(0, I_{\beta_1})$, $Y_\lambda = \|P_\lambda c\|_2^2 \sim \operatorname{Gamma}(d_\lambda/2, 1/2)$ are independent, so $(p_\lambda) \sim \operatorname{Dirichlet}(\alpha_1, \dots, \alpha_{|\Lambda|})$ with $\alpha_\lambda = d_\lambda/2$ and $\alpha_0 = \beta_1/2$. Substituting the exact Dirichlet identity $\mathbb{E}[p_\lambda \ln p_\lambda] = \frac{\alpha_\lambda}{\alpha_0}[\psi(\alpha_\lambda + 1) - \psi(\alpha_0 + 1)]$ proves the formula. $\square$

---

## 4. Single-Fault Localization via Cycle-Leverage Alignment

Once a localized contradiction or spectral anomaly is flagged, an auditor needs to identify *which* edge drives the cyclic residual. Under a single-edge fault $w = B_0^T s + \alpha \mathbf{e}_{j^*}$, the cyclic residual is $r = \alpha \Pi_{\mathcal{Z}} \mathbf{e}_{j^*}$. We therefore pair $H(G, w)$ with the **cycle-leverage cosine localizer**:
$$\hat{j}(G, w) = \arg\max_{j \in E,\; \|\Pi_{\mathcal{Z}} \mathbf{e}_j\|_2 > 0} \frac{|\langle Z^T w, Z^T \mathbf{e}_j \rangle|}{\|Z^T w\|_2 \, \|Z^T \mathbf{e}_j\|_2}.$$
The squared cosine $\cos^2(\Pi_{\mathcal{Z}} w, \Pi_{\mathcal{Z}} \mathbf{e}_j)$ equals the exact fraction of total cyclic residual variance $\|r\|_2^2$ explained by edge $j$ alone. A cyclic edge $j^*$ is **strictly uniquely identifiable** under any single-edge corruption if and only if no distinct edge $i \neq j^*$ has a collinear cycle projection ($|\langle \Pi_{\mathcal{Z}} \mathbf{e}_i, \Pi_{\mathcal{Z}} \mathbf{e}_j \rangle| < \|\Pi_{\mathcal{Z}} \mathbf{e}_i\|_2 \|\Pi_{\mathcal{Z}} \mathbf{e}_j\|_2$, i.e., $i$ and $j$ do not belong to the same degree-2 series ear). Notice that this localizer operates at full accuracy even on complete graphs $K_n$ ($n \ge 4$) where $H(K_n, w) \equiv 0$.

---

## 5. Synthetic Validation and Matched-$\rho$ Regime Separability

All experiments are deterministic and reproducible offline via `python examples/reproduce_all.py`.

### 5.1 Verification of Theorem 1 on Complete Graphs $K_n$ ($3 \le n \le 8$)

| $n$ | $|E|$ | $|T|$ | $\beta_1(K_n)$ | Spectrum of $L_{\mathcal{Z}}$ | $\|B_0^T B_0 + B_1 B_1^T - nI\|_\infty$ | $\max_w H(K_n, w)$ (bits) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 3 | 3 | 1 | 1 | $\{3.0^{\times 1}\}$ | $0.00 \times 10^0$ | $0.00 \times 10^0$ |
| 4 | 6 | 4 | 3 | $\{4.0^{\times 3}\}$ | $0.00 \times 10^0$ | $0.00 \times 10^0$ |
| 5 | 10 | 10 | 6 | $\{5.0^{\times 6}\}$ | $0.00 \times 10^0$ | $0.00 \times 10^0$ |
| 6 | 15 | 20 | 10 | $\{6.0^{\times 10}\}$ | $0.00 \times 10^0$ | $0.00 \times 10^0$ |
| 7 | 21 | 35 | 15 | $\{7.0^{\times 15}\}$ | $0.00 \times 10^0$ | $0.00 \times 10^0$ |
| 8 | 28 | 56 | 21 | $\{8.0^{\times 21}\}$ | $0.00 \times 10^0$ | $0.00 \times 10^0$ |

### 5.2 $L_0$ Edit Distance vs. Spectral Inconsistency Entropy on $G(15, 0.4)$

On the Erdős–Rényi benchmark $G(15, 0.4)$ (`seed=42`, $|V|=15, |E|=49, |T|=50, \beta_1=35, |\Lambda|=35, \dim \mathcal{H}^1 = 1$), Theorem 3 predicts $H_{\text{iso}}(G) = (\psi(18.5) - \psi(1.5))/\ln 2 = 4.1175$ bits (Jensen bound $H_{\text{sys}} = \log_2 35 = 5.1293$ bits). Across 1,000 Monte Carlo trials per edit distance $k$, $H(G, w)$ rises strictly monotonically toward $H_{\text{iso}}$:

| $L_0$ Edit Distance ($k$) | Mean $H(G, w)$ $\pm$ 95% CI (bits) | Std $H$ (bits) | Mean $\rho(G, w)$ | Top-1 Fault Localization |
|:---:|:---:|:---:|:---:|:---:|
| 1 | $3.7641 \pm 0.0394$ | $0.6363$ | $0.1217$ | **100.0%** |
| 2 | $3.8806 \pm 0.0275$ | $0.4432$ | $0.2174$ | — |
| 3 | $3.9308 \pm 0.0233$ | $0.3765$ | $0.2839$ | — |
| 4 | $3.9459 \pm 0.0200$ | $0.3235$ | $0.3387$ | — |
| 5 | $3.9826 \pm 0.0179$ | $0.2889$ | $0.3845$ | — |
| 6 | $3.9928 \pm 0.0186$ | $0.3001$ | $0.4186$ | — |
| 9 | $4.0308 \pm 0.0152$ | $0.2445$ | $0.4939$ | — |
| 14 | $4.0795 \pm 0.0142$ | $0.2288$ | $0.5581$ | — |
| 20 | $4.0925 \pm 0.0137$ | $0.2203$ | $0.5986$ | — |
| 30 | $4.0965 \pm 0.0130$ | $0.2098$ | $0.6360$ | — |
| 40 | $4.1274 \pm 0.0124$ | $0.2007$ | $0.6540$ | — |

### 5.3 Matched-$\rho$ Regime Classification & Cross-Topology Regimes

A key objection to evaluating $H$ and $\rho$ on fixed-amplitude perturbations is that $\rho$ also increases with $k$ when fault magnitudes are held constant. To isolate pure topological diagnostic power, we introduce a **matched-$\rho$ benchmark**: for every localized ($k=1$) and systemic ($k=|E|$ Gaussian) perturbation $\delta$, we solve the exact quadratic equation $\|\Pi_{\mathcal{Z}}(\alpha \delta)\|_2^2 / \|g + \alpha \delta\|_2^2 = \rho_0$ for $\alpha > 0$ so that **every sample in both classes has the identical classical inconsistency ratio $\rho(G, w) = \rho_0$** (guaranteeing $\text{ROC-AUC}(\rho) = 0.5000$ to machine precision).

| Network Topology | $|V|$ | $|E|$ | $\beta_1$ | $|\Lambda|$ | Mean $H(k=1)$ | $H_{\text{iso}}$ | $H_{\text{sys}}$ | Matched-$\rho$ AUC($H$) | Matched-$\rho$ AUC($\rho$) | Unique Loc. |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Complete Graph $K_8$ | 8 | 28 | 21 | 1 | $0.0000$ | $0.0000$ | $0.0000$ | $0.5000$ | $0.5000$ | **100.0%** |
| Modular League ($4 \times 5$ Caveman)* | 20 | 38 | 19 | 5 | **$0.4913$** | **$1.3275$** | $1.5627$ | **$0.8966$** | $0.5000$ | **94.3%** |
| Small-World Tournament (NWS 16) | 16 | 45 | 30 | 26 | **$2.9614$** | **$3.6453$** | $4.5199$ | **$0.8427$** | $0.5000$ | **100.0%** |
| Erdős–Rényi $G(15, 0.4)$ | 15 | 49 | 35 | 35 | **$3.7512$** | **$4.1175$** | $5.1293$ | **$0.7580$** | $0.5000$ | **100.0%** |
| Triangular Sensor Grid ($4 \times 4$) | 12 | 23 | 12 | 10 | $2.7750$ | $2.4634$ | $3.2516$ | $0.1746^\dagger$ | $0.5000$ | **82.6%** (91.3% tie-break) |

*\*Note (v1.1.0 correction):* In v1.0.0, `nx.relaxed_caveman_graph(4, 5, 0.15, seed=42)` contained two NetworkX rewiring self-loops `[(2, 2), (11, 11)]`, giving $|E|=40, \beta_1=20, H(k=1)=0.4809, H_{\text{iso}}=1.4392$. Self-loops are invalid in antisymmetric pairwise comparison graphs and are now stripped in `build_hodge_operators`, giving the exact simple-graph values above. Likewise, we report **strict unique identifiability** (`82.6%` on the 4×4 triangular grid due to 2 degree-2 corner ears of 2 edges each) alongside arbitrary-tie-break Top-1 accuracy (`91.3%`).  
*$^\dagger$Bloch Delocalization Inversion:* On the regular 2D lattice, delocalized Bloch eigenmodes spread a single-edge delta spike across all spatial frequencies ($H(k=1) = 2.7750 > H_{\text{iso}} = 2.4634$ due to Porter–Thomas $\chi^2_1$ zeros in single Gaussian realizations, while respecting the Jensen bound $H_{\text{sys}} = 3.2516$). Consequently, the ordering reverses ($\text{AUC} = 0.1746$, or $0.8254$ in the inverted direction).

![Edit-Distance Convergence and Matched-rho ROC-AUC](figures/fig1_edit_distance_and_roc.png)

---

## 6. Real-World Empirical Audits across Three Domains

To test whether the theoretical regimes and diagnostic guarantees hold outside synthetic benchmarks, we audit four public real-world pairwise comparison datasets spanning **RLHF / LLM human preferences**, **modular professional sports schedules**, and **crowdsourced consumer preferences** (all aggregated pairwise CSVs are bundled in `data/` with full provenance and checksums for offline reproduction).

### 6.1 Summary Table across Real-World Comparison Networks

| Real-World Dataset | $|V|$ | $|E|$ | $\beta_1$ | $|\Lambda|$ | $\rho_{\text{obs}}$ | $H(k=1)$ | $H_{\text{obs}}$ | $H_{\text{iso}}$ | $z$-score ($p_{\text{low}}$) | Matched-$\rho$ AUC($H$) | Unique Loc. |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Chatbot Arena 55k** ($n \ge 50$, log-odds) | 54 | 323 | 270 | 266 | $0.0740$ | $4.281$ | **$6.811$** | $7.013$ | **$-2.58$ ($0.007$)** | **$1.0000$** | **99.4%** |
| **Chatbot Arena 55k** ($n \ge 50$, win-rate) | 54 | 323 | 270 | 266 | $0.0755$ | $4.281$ | $6.933$ | $7.013$ | $-1.02$ ($0.158$) | **$1.0000$** | **99.4%** |
| **NFL 2024 Regular Season** (point diff) | 32 | 224 | 193 | 52 | $0.5674$ | $3.514$ | $4.711$ | $4.537$ | $+1.09$ ($0.873$) | **$0.8812$** | **100.0%** |
| **NFL 2025 Regular Season** (point diff) | 32 | 224 | 193 | 59 | $0.6156$ | $3.407$ | $4.963$ | $4.767$ | $+1.26$ ($0.900$) | **$0.9998$** | **100.0%** |
| **PrefLib Sushi-10** ($K_{10}$, complete) | 10 | 45 | 36 | 1 | $0.0439$ | $0.000$ | **$0.000$** | $0.000$ | $0.00$ (Thm. 1) | $0.5000$ | **100.0%** |
| **PrefLib Sushi-100** ($n \ge 80$, incomplete) | 54 | 849 | 796 | 318 | $0.0507$ | $1.781$ | $6.990$ | $7.008$ | $-0.26$ ($0.395$) | **$1.0000$** | **100.0%** |

*(Classical HodgeRank $\rho$ has $\text{AUC}(\rho) = 0.5000$ on every dataset above at matched $\rho$.)*

![Real-World Audits and Chatbot Arena Cycle-Leverage Spotlight](figures/fig2_real_world_audits.png)

### 6.2 Case Study 1: LMArena Chatbot Arena 55k — Detecting a Real Log-Odds Saturation Artifact

Aggregating all 57,477 human pairwise battles from `lmarena-ai/arena-human-preference-55k` (Chiang et al., 2024) and retaining well-sampled matchups ($n \ge 50$ votes) produces a sparse, heterogeneous preference network of $|V| = 54$ LLMs, $|E| = 323$ matchups, $|T| = 905$ triangles, $\beta_1 = 270$, $|\Lambda| = 266$, and $\dim \mathcal{H}^1 = 2$ (harmonic energy $2.4\%$, triangular curl $97.6\%$).

Three empirical findings emerge:
1. **Perfect Matched-$\rho$ Regime Separation & Real-Topology Convergence:** Single-edge corruptions average $H(k=1) = 4.281 \pm 1.222$ bits (maximum $6.122$ bits), completely disjoint from the isotropic systemic null $H_{\text{iso}} = 7.013 \pm 0.078$ bits—yielding **$\text{ROC-AUC}(H) = 1.0000$** at matched $\rho$ and **$99.4\%$ unique single-fault localization**. Along the real Chatbot Arena graph, injecting $k \in \{1, 2, 3, 5, 10, 20, 40, 80, 160, 250\}$ corrupted matchups drives $H$ strictly monotonically from $4.266 \pm 0.139$ bits to $6.987 \pm 0.009$ bits, converging straight to the exact Dirichlet–Digamma prediction $7.013$ bits (Figure 1a).
2. **Automatic Detection of a Bradley–Terry Boundary Blow-Up:** Under Haldane–Anscombe smoothed log-odds ($w_{u \to v} = \ln\frac{w_v + 0.5t + 0.5}{w_u + 0.5t + 0.5}$), the observed entropy is $H_{\text{obs}} = 6.811$ bits—far above any single-edge fault (ruling out a single broken model matchup as the sole source of cycles), yet **significantly below isotropic systemic noise ($z = -2.58, p = 0.007$, replicated at $n \ge 30$ and $n \ge 100$)**. Querying the cycle-leverage cosine localizer immediately identifies why: a single edge, `dolly-v2-12b vs. gpt-4-0314`, has cosine similarity $0.3249$ and accounts for **$10.6\%$ of the entire 323-edge network's squared cyclic residual**. Inspecting the raw votes reveals a **0–53–3 blowout** (zero wins for `dolly-v2-12b`, 53 for `gpt-4-0314`, 3 ties): the extreme log-odds ($w = +3.314$) creates a localized nonlinear saturation spike against transitive intermediate paths through mid-tier models.
3. **Flow-Transform Verification:** Replacing log-odds with bounded linear net win-rates ($w_{u \to v} = (w_v - w_u)/n \in [-1, 1]$) on the exact same graph eliminates the saturation spike: $H_{\text{obs}}$ rises to $6.933$ bits ($z = -1.02, p = 0.158$, consistent with systemic human preference noise) and no single matchup explains more than $4.2\%$ of $\|r\|_2^2$ (Figure 2b). Thus $H(G, w)$ and cycle-leverage alignment act together as a practical statistical-model auditor.

### 6.3 Case Study 2: NFL 2024 & 2025 Regular Seasons — Modular Conference Degeneracy and Systemic Parity

In each NFL regular season (`nflverse/nfldata`, 32 teams across 8 four-team divisions, 272 games, 224 unique matchups, $\beta_1 = 193$), the real-world modular division structure—eight intra-division $K_4$ cliques coupled by sparse inter-division schedules—induces massive spectral degeneracy: only **$|\Lambda| = 52$** (2024) and **$|\Lambda| = 59$** (2025) distinct eigenvalues exist out of $\beta_1 = 193$ cycle dimensions.

- **Observed Real Contradictions:** Classical inconsistency is high ($\rho = 0.5674$ in 2024, $0.6156$ in 2025), and observed spectral entropy sits slightly above $H_{\text{iso}}$ ($4.711$ vs. $4.537$ bits in 2024, $z = +1.09$; $4.963$ vs. $4.767$ bits in 2025, $z = +1.26$, below the Jensen bound $H_{\text{sys}} = 4.858 / 5.130$ bits). This quantitatively confirms that NFL intransitivity is **genuinely systemic** (*"Any Given Sunday"* parity across all matchups) rather than driven by isolated blowouts (the largest single-edge leverage explains only $2.9\%$ in 2024 and $5.0\%$ in 2025).
- **Fault Separability & Localization:** Under matched $\rho$, $H$ achieves $\text{ROC-AUC} = 0.8812$ (2024) and **$0.9998$ (2025)** with **$100.0\%$ unique Top-1 localization** on both seasons, and the real-topology $L_0$ curve converges from $3.408 \pm 0.080$ bits ($k=1$) to $4.776 \pm 0.017$ bits ($k=224$), matching $H_{\text{iso}} = 4.767$ bits within $0.009$ bits (Figure 1b).

### 6.4 Case Study 3: PrefLib Sushi-10 ($K_{10}$) & Sushi-100 — Live Theorem 1 Confirmation and Spectral-Gap Sensitivity

Evaluating Kamishima's classic 5,000-voter human sushi ranking benchmarks (`PrefLib 00014`) illustrates both a direct real-world confirmation of Theorem 1 and an important numerical-stability boundary:
- **Sushi-10 (`00014-00000001.soc`, complete $K_{10}$):** Despite genuine cyclic preference inconsistency ($\rho = 0.0439$), the complete comparison graph has $|\Lambda| = 1$ ($\lambda = 10^{\times 36}$) and $H_{\text{obs}} = H_{\text{iso}} = H(k=1) = 0.0000$ bits identically—directly confirming Theorem 1 on real human data—while the cycle-leverage localizer still achieves **$100.0\%$ unique localization** and identifies `(ika [squid] vs. tekka-maki [tuna roll])` as the largest cyclic contributor ($20.6\%$ of $\|r\|_2^2$).
- **Sushi-100 (`00014-00000002.soi`, incomplete top-10 rankings, $n \ge 80$):** The resulting graph ($|V|=54, |E|=849, \beta_1=796$) exhibits observed entropy $H_{\text{obs}} = 6.990$ bits—matching the exact Dirichlet–Digamma asymptote $H_{\text{iso}} = 7.008$ bits to within $0.018$ bits ($z = -0.26, p = 0.395$)—with a $>5.2$-bit gap over $H(k=1) = 1.781$ bits ($\text{AUC} = 1.0000$, $100.0\%$ unique localization).

### 6.5 Numerical Spectral-Gap Stability (`eig_tol` Sensitivity)

Because $H(G, w)$ clusters degenerate eigenvalues within a numerical tolerance `eig_tol`, practitioners must verify that reported entropies are not tolerance artifacts. Sweeping `eig_tol` across four orders of magnitude ($10^{-8}, 10^{-6}, 10^{-5}, 10^{-4}$) shows:
- **Sparse and modular real graphs are completely invariant:** Chatbot Arena 55k ($n \ge 50$, $\Delta\lambda_{\min} = 1.17 \times 10^{-3}$), NFL 2024 ($\Delta\lambda_{\min} = 5.98 \times 10^{-4}$), and NFL 2025 ($\Delta\lambda_{\min} = 3.63 \times 10^{-3}$) produce **bit-for-bit identical** $|\Lambda|$, $H_{\text{obs}}$, and $H_{\text{iso}}$ across every tolerance from $10^{-8}$ to $10^{-4}$.
- **Dense near-cliques exhibit clustered near-degeneracies:** On PrefLib Sushi-100 ($n \ge 80$, edge density $0.59$), near-degenerate eigenvalue clusters cause $|\Lambda|$ to vary smoothly with `eig_tol` ($436 \to 318 \to 289$ from $10^{-8}$ to $10^{-4}$), shifting $H_{\text{obs}}$ and $H_{\text{iso}}$ together ($7.424/7.553 \to 6.990/7.008 \to 6.846/6.838$ bits) while preserving both the diagnostic null agreement ($|H_{\text{obs}} - H_{\text{iso}}| \le 0.13$ bits) and $\text{ROC-AUC}(H) = 1.0000$. Reporting $\Delta\lambda_{\min}$ alongside $H$ is therefore recommended practice on dense graphs.

---

## 7. Limitations and Future Work

1. **Unweighted combinatorial operators:** The current theory uses unweighted incidence matrices $(B_0, B_1)$ on edges passing a minimum support threshold $n_{\min}$. Extending Spectral Inconsistency Entropy to sample-weighted Hodge Laplacians $L_{\mathcal{Z}}^{(W)} = Z^T W_1^{1/2} B_1 W_2 B_1^T W_1^{1/2} Z$ (weighting edges by comparison counts $n_{ij}$) is a natural next step when comparison sampling is highly imbalanced.
2. **Complete and lattice regimes:** As proved in Theorem 1 and demonstrated on the triangular grid, $H(G, w)$ vanishes on complete graphs and inverts on regular spatial lattices. In both regimes, the companion cycle-leverage cosine localizer remains effective for single-fault identification.

---

## 8. Conclusion

Spectral Inconsistency Entropy $H(G, w)$ equips combinatorial Hodge theory with a scale- and potential-invariant spectral lens on the cycle space $\mathcal{Z} = \ker(B_0)$. Combining three exact theorems (Eckmann clique degeneracy, harmonic–curl separation and scale invariance, and the closed-form Dirichlet–Digamma isotropic asymptote) with matched-$\rho$ ROC evaluation, cycle-leverage cosine localization, and real-world audits across LLM human preferences, modular sports schedules, and crowdsourced rankings, this framework provides a rigorous, reproducible toolkit for diagnosing *how*—not merely *how much*—pairwise comparison data contradicts itself.

---

## References

1. X. Jiang, L.-H. Lim, Y. Yao, and Y. Ye, "Statistical ranking and combinatorial Hodge theory," *Mathematical Programming*, vol. 127, no. 1, pp. 203–244, 2011.
2. B. Eckmann, "Harmonische Funktionen und Randwertaufgaben in einem Komplex," *Commentarii Mathematici Helvetici*, vol. 17, no. 1, pp. 240–255, 1944.
3. D. Horak and J. Jost, "Spectra of combinatorial Laplace operators on simplicial complexes," *Advances in Mathematics*, vol. 244, pp. 303–336, 2013.
4. A. N. Hirani, *Discrete Exterior Calculus*, Ph.D. thesis, California Institute of Technology, 2003.
5. M. T. Schaub, A. R. Benson, P. Horn, G. Lippner, and A. Jadbabaie, "Random walks on simplicial complexes and the normalized Hodge 1-Laplacian," *SIAM Review*, vol. 62, no. 2, pp. 353–391, 2020.
6. W.-L. Chiang, L. Zheng, Y. Sheng, A. N. Angelopoulos, T. Li, D. Li, B. Zhu, H. Zhang, M. Jordan, J. E. Gonzalez, and I. Stoica, "Chatbot Arena: An Open Platform for Evaluating LLMs by Human Preference," *Proceedings of ICML 2024* (arXiv:2403.04132), 2024.
7. T. Kamishima, "Nantonac Collaborative Filtering: Recommendation Based on Order Responses," *Proceedings of ACM SIGKDD*, pp. 583–588, 2003.
8. N. Mattei and T. Walsh, "PrefLib: A Library for Preferences," *Algorithmic Decision Theory (ADT 2013)*, LNCS 8176, pp. 259–270, 2013.
9. nflverse, "nfldata: Open NFL Game and Schedule Data," GitHub repository `nflverse/nfldata`, 2024–2025.
