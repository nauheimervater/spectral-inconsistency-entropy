"""
Generate the publication PDF for:
  "Spectral Inconsistency Entropy: Distinguishing Local from Systemic Contradictions
   in Pairwise Comparison Graphs" (v1.1.0, Thomas Nauheimer, December 2026).
"""

import os
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image,
)


def _scaled_image(path: str, max_width_mm: float) -> Image:
    img = Image(path)
    aspect = img.imageHeight / float(img.imageWidth)
    w = max_width_mm * mm
    img.drawWidth = w
    img.drawHeight = w * aspect
    return img


def build_pdf(output_path: str) -> None:
    fig_dir = os.path.join(os.path.dirname(__file__), "figures")
    fig1_path = os.path.join(fig_dir, "fig1_edit_distance_and_roc.png")
    fig2_path = os.path.join(fig_dir, "fig2_real_world_audits.png")

    doc = SimpleDocTemplate(
        output_path,
        pagesize=A4,
        leftMargin=16.5 * mm,
        rightMargin=16.5 * mm,
        topMargin=15.5 * mm,
        bottomMargin=15.5 * mm,
        title="Spectral Inconsistency Entropy: Distinguishing Local from Systemic Contradictions in Pairwise Comparison Graphs",
        author="Thomas Nauheimer",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "PaperTitle",
        parent=styles["Heading1"],
        fontName="Times-Bold",
        fontSize=14.5,
        leading=18.5,
        alignment=TA_CENTER,
        spaceAfter=6,
    )
    author_style = ParagraphStyle(
        "PaperAuthor",
        parent=styles["Normal"],
        fontName="Times-Roman",
        fontSize=10.5,
        leading=13.5,
        alignment=TA_CENTER,
        spaceAfter=10,
    )
    abstract_style = ParagraphStyle(
        "PaperAbstract",
        parent=styles["Normal"],
        fontName="Times-Italic",
        fontSize=9.2,
        leading=12.6,
        alignment=TA_JUSTIFY,
        leftIndent=12,
        rightIndent=12,
        spaceAfter=10,
    )
    h1_style = ParagraphStyle(
        "SectionH1",
        parent=styles["Heading2"],
        fontName="Times-Bold",
        fontSize=11.5,
        leading=14.5,
        spaceBefore=9,
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "PaperBody",
        parent=styles["Normal"],
        fontName="Times-Roman",
        fontSize=9.6,
        leading=12.6,
        alignment=TA_JUSTIFY,
        spaceAfter=4,
    )
    caption_style = ParagraphStyle(
        "PaperCaption",
        parent=styles["Normal"],
        fontName="Times-Italic",
        fontSize=8.4,
        leading=11.0,
        alignment=TA_JUSTIFY,
        spaceBefore=2.5,
        spaceAfter=6,
    )
    eq_style = ParagraphStyle(
        "PaperEq",
        parent=styles["Normal"],
        fontName="Times-Italic",
        fontSize=9.8,
        leading=13.5,
        alignment=TA_CENTER,
        spaceBefore=3,
        spaceAfter=5,
    )
    thm_style = ParagraphStyle(
        "PaperThm",
        parent=body_style,
        leftIndent=8,
        rightIndent=8,
        spaceBefore=3,
        spaceAfter=5,
    )
    ref_style = ParagraphStyle(
        "PaperRef",
        parent=styles["Normal"],
        fontName="Times-Roman",
        fontSize=8.6,
        leading=11.5,
        leftIndent=14,
        firstLineIndent=-14,
        spaceAfter=2.5,
    )

    story = []

    story.append(
        Paragraph(
            "Spectral Inconsistency Entropy: Distinguishing Local from Systemic Contradictions in Pairwise Comparison Graphs",
            title_style,
        )
    )
    story.append(
        Paragraph(
            "<b>Thomas Nauheimer</b><br/>Independent Researcher (github.com/nauheimervater)<br/>December 2026 (Version 1.1.0)",
            author_style,
        )
    )

    story.append(
        Paragraph(
            "<b>Abstract.</b> Pairwise comparison data—arising in sports rankings, autonomous sensor fusion, peer review, and RLHF preference modeling—frequently exhibits cyclic inconsistencies. While classical combinatorial Hodge theory (HodgeRank) quantifies total inconsistency via &rho;(G, w) = ||r||<sup>2</sup> / ||w||<sup>2</sup>, it confounds the ground-truth potential scale with fault topology and achieves only random-chance classification (ROC-AUC = 0.500) when distinguishing a single corrupted comparison (k = 1) from systemic network-wide noise at matched &rho;. We introduce <b>Spectral Inconsistency Entropy (H)</b>, defined as the Shannon entropy of the cyclic residual's energy projection across the distinct eigenspaces &Lambda;(G) of the cycle-restricted 1-up-Laplacian L<sub>Z</sub> = Z<sup>T</sup> B<sub>1</sub> B<sub>1</sub><sup>T</sup> Z, paired with a <b>cycle-leverage cosine localizer</b>. We prove three exact theorems—(1) universal Eckmann clique degeneracy H(K<sub>n</sub>, w) &equiv; 0 for all n &ge; 3, (2) canonical harmonic–curl separation and strict scale/potential invariance H(G, B<sub>0</sub><sup>T</sup> s + &alpha; &delta;) = H(G, &delta;), and (3) the closed-form Dirichlet–Digamma isotropic noise asymptote H<sub>iso</sub>(G)—and validate the framework on both matched-&rho; synthetic benchmarks and four public real-world pairwise datasets spanning LLM human preferences (LMArena Chatbot Arena 55k), modular sports schedules (NFL 2024 &amp; 2025), and crowdsourced rankings (PrefLib Sushi-10/100). At identical &rho;, H achieves ROC-AUC = 0.881–1.000 on sparse real networks with 99.4%–100.0% unique Top-1 localization, confirms Theorem 1 directly on real complete preference data (K<sub>10</sub>), and automatically detects a localized Bradley–Terry log-odds saturation artifact in Chatbot Arena (dolly-v2-12b vs. gpt-4-0314, 0–53–3 votes, 10.6% of ||r||<sup>2</sup>, z = -2.58, p = 0.007) that disappears under bounded linear net win-rates (z = -1.02, p = 0.158).",
            abstract_style,
        )
    )

    story.append(Paragraph("1. Introduction and Mathematical Framework", h1_style))
    story.append(
        Paragraph(
            "Given a simple undirected comparison graph G = (V, E) with |V| = n and |E| = m, an antisymmetric edge flow w &isin; R<sup>m</sup> is consistent if and only if w = B<sub>0</sub><sup>T</sup> s for a scalar node potential s &isin; R<sup>n</sup>. Combinatorial Hodge theory (Jiang et al., 2011) decomposes R<sup>m</sup> orthogonally into gradient flows im(B<sub>0</sub><sup>T</sup>), triangular curl flows im(B<sub>1</sub>), and harmonic 1-forms H<sup>1</sup>(K<sub>2</sub>(G)) = ker(B<sub>0</sub>) &cap; ker(B<sub>1</sub><sup>T</sup>). While the classical inconsistency index &rho;(G, w) = ||r||<sup>2</sup> / ||w||<sup>2</sup> measures total cyclic energy, rescaling s or fault magnitude &alpha; shifts &rho; arbitrarily without altering contradiction topology; two graphs with the exact same &rho; can reflect either a single corrupted comparison (L<sub>0</sub> edit distance k = 1) or diffuse systemic noise.",
            body_style,
        )
    )
    story.append(
        Paragraph(
            "Let Z &isin; R<sup>|E| &times; &beta;<sub>1</sub>(G)</sup> be an orthonormal basis of the cycle space Z = ker(B<sub>0</sub>), where &beta;<sub>1</sub>(G) = |E| - |V| + c(G). Restricting the 1-up-Laplacian L<sub>1</sub><sup>up</sup> = B<sub>1</sub> B<sub>1</sub><sup>T</sup> to Z yields L<sub>Z</sub> = Z<sup>T</sup> B<sub>1</sub> B<sub>1</sub><sup>T</sup> Z. Let &Lambda;(G) be its distinct eigenvalues with multiplicities d<sub>&lambda;</sub>, orthonormal eigenspace bases V<sub>&lambda;</sub>, and projectors P<sub>&lambda;</sub> = V<sub>&lambda;</sub> V<sub>&lambda;</sub><sup>T</sup>. For c = Z<sup>T</sup> w &ne; 0, the spectral energy fractions and Spectral Inconsistency Entropy are:",
            body_style,
        )
    )
    story.append(
        Paragraph(
            "p<sub>&lambda;</sub>(G, w) = ||P<sub>&lambda;</sub> c||<sup>2</sup> / ||c||<sup>2</sup> = ||V<sub>&lambda;</sub><sup>T</sup> c||<sup>2</sup> / ||c||<sup>2</sup>, &nbsp;&nbsp;&nbsp;&nbsp; H(G, w) = - &Sigma;<sub>&lambda; &isin; &Lambda;(G)</sub> p<sub>&lambda;</sub>(G, w) log<sub>2</sub> p<sub>&lambda;</sub>(G, w) &isin; [0, log<sub>2</sub> |&Lambda;(G)|].",
            eq_style,
        )
    )

    story.append(Paragraph("2. Main Theoretical Results & Cycle-Leverage Localization", h1_style))
    story.append(
        Paragraph(
            "<b>Theorem 1 (Universal Clique Degeneracy via Eckmann Identity).</b> <i>For every complete graph K<sub>n</sub> (n &ge; 3), the 1-Hodge Laplacian on the clique 2-complex satisfies B<sub>0</sub><sup>T</sup> B<sub>0</sub> + B<sub>1</sub> B<sub>1</sub><sup>T</sup> = n I<sub>|E|</sub>. Consequently, L<sub>Z</sub> = n I<sub>&beta;<sub>1</sub>(K<sub>n</sub>)</sub> with &beta;<sub>1</sub>(K<sub>n</sub>) = (n-1)(n-2)/2 and a single eigenvalue &lambda; = n. Therefore, H(K<sub>n</sub>, w) &equiv; 0 identically for all n &ge; 3 and all flows w.</i>",
            thm_style,
        )
    )
    story.append(
        Paragraph(
            "<i>Proof.</i> Every edge e = (u, v) in K<sub>n</sub> has 2 endpoints and lies in n - 2 triangles, yielding diagonal entry 2 + (n - 2) = n in B<sub>0</sub><sup>T</sup> B<sub>0</sub> + B<sub>1</sub> B<sub>1</sub><sup>T</sup>. Disjoint edges have off-diagonal entry 0; adjacent edges sharing one vertex contribute +1 in B<sub>0</sub><sup>T</sup> B<sub>0</sub> and -1 in B<sub>1</sub> B<sub>1</sub><sup>T</sup> from their unique common triangle, canceling identically. Restricting to Z = ker(B<sub>0</sub>) gives L<sub>Z</sub> = n I<sub>&beta;<sub>1</sub></sub>, so |&Lambda;(K<sub>n</sub>)| = 1 and H = 0. Q.E.D.",
            body_style,
        )
    )
    story.append(
        Paragraph(
            "<b>Theorem 2 (Harmonic–Curl Separation &amp; Scale/Potential Invariance).</b> <i>(1) The &lambda; = 0 eigenspace of L<sub>Z</sub> maps via Z isomorphically onto H<sup>1</sup>(K<sub>2</sub>(G)) = ker(B<sub>0</sub>) &cap; ker(B<sub>1</sub><sup>T</sup>) (non-triangular global cycles of length &ge; 4), while &oplus;<sub>&lambda;&gt;0</sub> V<sub>&lambda;</sub> maps onto im(B<sub>1</sub>). (2) For all s &isin; R<sup>|V|</sup>, &delta; &notin; im(B<sub>0</sub><sup>T</sup>), and &alpha; &ne; 0, H(G, B<sub>0</sub><sup>T</sup> s + &alpha; &delta;) = H(G, &delta;).</i>",
            thm_style,
        )
    )
    story.append(
        Paragraph(
            "<b>Theorem 3 (Exact Isotropic Dirichlet–Digamma Asymptote).</b> <i>Under isotropic Gaussian cycle noise c ~ N(0, &sigma;<sup>2</sup> I<sub>&beta;<sub>1</sub>(G)</sub>), squared eigenspace norms ||P<sub>&lambda;</sub> c||<sup>2</sup> ~ &sigma;<sup>2</sup> &chi;<sup>2</sup><sub>d<sub>&lambda;</sub></sub> induce (p<sub>&lambda;</sub>) ~ Dirichlet(d<sub>1</sub>/2, ..., d<sub>|&Lambda;|</sub>/2) with exact expected entropy:</i>",
            thm_style,
        )
    )
    story.append(
        Paragraph(
            "H<sub>iso</sub>(G) = (1 / ln 2) &Sigma;<sub>&lambda; &isin; &Lambda;(G)</sub> (d<sub>&lambda;</sub> / &beta;<sub>1</sub>(G)) [ &psi;(&beta;<sub>1</sub>(G)/2 + 1) - &psi;(d<sub>&lambda;</sub>/2 + 1) ] &le; H<sub>sys</sub>(G) = - &Sigma; (d<sub>&lambda;</sub> / &beta;<sub>1</sub>) log<sub>2</sub>(d<sub>&lambda;</sub> / &beta;<sub>1</sub>).",
            eq_style,
        )
    )
    story.append(
        Paragraph(
            "To pinpoint individual corrupted matchups, we pair H with the <b>cycle-leverage cosine localizer</b> j* = argmax<sub>j</sub> |&lt;Z<sup>T</sup> w, Z<sup>T</sup> e<sub>j</sub>&gt;| / (||Z<sup>T</sup> w|| ||Z<sup>T</sup> e<sub>j</sub>||). Its squared value cos<sup>2</sup> equals the exact fraction of total cyclic residual energy ||r||<sup>2</sup> explained by edge j alone, and an edge is strictly uniquely identifiable under single-edge corruption whenever no distinct edge shares a collinear cycle-space projection (i.e., outside degree-2 series ears).",
            body_style,
        )
    )

    story.append(Paragraph("3. Synthetic Validation & Matched-rho Regime Classification", h1_style))
    story.append(
        Paragraph(
            "On Erd&ouml;s–R&eacute;nyi G(15, 0.4) (seed=42, |V|=15, |E|=49, |T|=50, &beta;<sub>1</sub>=35, |&Lambda;|=35), Theorem 3 predicts H<sub>iso</sub> = 4.1175 bits (H<sub>sys</sub> = 5.1293 bits); 1,000 Monte Carlo trials per L<sub>0</sub> edit distance k increase strictly monotonically from 3.7641 &plusmn; 0.0394 bits (k=1) to 4.1274 &plusmn; 0.0124 bits (k=40). To isolate pure topological diagnostic power from fault scale, our <b>matched-&rho; benchmark</b> solves the exact quadratic ||&Pi;<sub>Z</sub>(&alpha;&delta;)||<sup>2</sup> / ||g + &alpha;&delta;||<sup>2</sup> = &rho;<sub>0</sub> for every localized (k=1) and systemic sample so both classes have identical &rho; = &rho;<sub>0</sub> (forcing ROC-AUC(&rho;) = 0.5000).",
            body_style,
        )
    )

    table1_data = [
        ["Synthetic Topology", "|V|", "|E|", "beta_1", "|Lambda|", "H(k=1)", "H_iso", "H_sys", "AUC(H)", "Unique Loc."],
        ["Complete Graph K_8", "8", "28", "21", "1", "0.000", "0.000", "0.000", "0.5000", "100.0%"],
        ["Modular League (4x5)*", "20", "38", "19", "5", "0.491", "1.328", "1.563", "0.8966", "94.3%"],
        ["Small-World (NWS 16)", "16", "45", "30", "26", "2.961", "3.645", "4.520", "0.8427", "100.0%"],
        ["Erdos-Renyi G(15, 0.4)", "15", "49", "35", "35", "3.751", "4.118", "5.129", "0.7580", "100.0%"],
        ["Triangular Grid (4x4)", "12", "23", "12", "10", "2.775", "2.463", "3.252", "0.1746", "82.6%"],
    ]
    t1 = Table(table1_data, colWidths=[39*mm, 10*mm, 10*mm, 12*mm, 14*mm, 15*mm, 14*mm, 14*mm, 16*mm, 20*mm])
    t1.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, 0), "Times-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Times-Roman"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.0),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("ALIGN", (0, 0), (0, -1), "LEFT"),
        ("LINEABOVE", (0, 0), (-1, 0), 1.0, colors.black),
        ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.black),
        ("LINEBELOW", (0, -1), (-1, -1), 1.0, colors.black),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2),
        ("TOPPADDING", (0, 0), (-1, -1), 2.2),
    ]))
    story.append(t1)
    story.append(
        Paragraph(
            "<i>Table 1.</i> Synthetic cross-topology benchmark and matched-&rho; ROC-AUC (AUC(&rho;) = 0.5000 throughout). *v1.1.0 correction: two NetworkX rewiring self-loops [(2,2), (11,11)] in relaxed_caveman_graph(4,5,0.15,seed=42) are now excluded as invalid in antisymmetric pairwise graphs, and Unique Loc. reports strict unique identifiability (arbitrary tie-break on the 4x4 grid is 91.3%). On the regular triangular lattice, delocalized Bloch modes invert H(k=1) &gt; H<sub>iso</sub> (AUC = 0.1746, or 0.8254 inverted).",
            caption_style,
        )
    )

    if os.path.exists(fig1_path):
        story.append(_scaled_image(fig1_path, 172))
        story.append(
            Paragraph(
                "<i>Figure 1.</i> L<sub>0</sub> edit-distance convergence toward the analytical Dirichlet–Digamma asymptote H<sub>iso</sub>(G) on (a) LMArena Chatbot Arena 55k and (b) NFL 2025 &amp; G(15, 0.4), together with (c) matched-&rho; regime classification ROC-AUC comparing H against classical HodgeRank &rho; (dashed vertical line, AUC = 0.500).",
                caption_style,
            )
        )

    story.append(Paragraph("4. Real-World Empirical Audits across Three Domains", h1_style))
    story.append(
        Paragraph(
            "We audit four public real-world pairwise comparison datasets bundled in data/ for offline reproduction: <b>LMArena Chatbot Arena 55k</b> (57,477 human LLM preference battles; Chiang et al., 2024), <b>NFL 2024 &amp; 2025 Regular Seasons</b> (32 teams in 8 four-team divisions, 272 games, 224 unique matchups per season; nflverse), and <b>PrefLib Sushi-10 &amp; Sushi-100</b> (5,000 human ballots; Kamishima, 2003; Mattei &amp; Walsh, 2013).",
            body_style,
        )
    )

    table2_data = [
        ["Real-World Dataset", "|V|", "|E|", "b_1", "|Lam|", "rho", "H(k=1)", "H_obs", "H_iso", "z", "AUC(H)", "Loc"],
        ["Chatbot Arena (n>=50, log-odds)", "54", "323", "270", "266", "0.074", "4.281", "6.811", "7.013", "-2.58", "1.000", "99.4%"],
        ["Chatbot Arena (n>=50, win-rate)", "54", "323", "270", "266", "0.076", "4.281", "6.933", "7.013", "-1.02", "1.000", "99.4%"],
        ["NFL 2024 Regular Season", "32", "224", "193", "52", "0.567", "3.514", "4.711", "4.537", "+1.09", "0.881", "100%"],
        ["NFL 2025 Regular Season", "32", "224", "193", "59", "0.616", "3.407", "4.963", "4.767", "+1.26", "1.000", "100%"],
        ["PrefLib Sushi-10 (K_10)", "10", "45", "36", "1", "0.044", "0.000", "0.000", "0.000", "0.00", "0.500", "100%"],
        ["PrefLib Sushi-100 (n>=80)", "54", "849", "796", "318", "0.051", "1.781", "6.990", "7.008", "-0.26", "1.000", "100%"],
    ]
    t2 = Table(table2_data, colWidths=[44*mm, 9*mm, 10*mm, 10*mm, 11*mm, 11*mm, 13*mm, 12*mm, 12*mm, 12*mm, 13*mm, 13*mm])
    t2.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, 0), "Times-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Times-Roman"),
        ("FONTSIZE", (0, 0), (-1, -1), 7.6),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("ALIGN", (0, 0), (0, -1), "LEFT"),
        ("LINEABOVE", (0, 0), (-1, 0), 1.0, colors.black),
        ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.black),
        ("LINEBELOW", (0, -1), (-1, -1), 1.0, colors.black),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2),
        ("TOPPADDING", (0, 0), (-1, -1), 2.2),
    ]))
    story.append(t2)
    story.append(
        Paragraph(
            "<i>Table 2.</i> Real-world pairwise comparison audits across three domains (matched-&rho; AUC(&rho;) = 0.5000 on every dataset).",
            caption_style,
        )
    )

    if os.path.exists(fig2_path):
        story.append(_scaled_image(fig2_path, 160))
        story.append(
            Paragraph(
                "<i>Figure 2.</i> (a) Normalized real-world audits comparing single-edge H(k=1) boxplots, observed H<sub>obs</sub> (diamonds), analytical isotropic null H<sub>iso</sub> (&plusmn;2&sigma; shaded band), and Jensen capacity H<sub>sys</sub>. (b) Chatbot Arena cycle-leverage spotlight: Bradley–Terry log-odds saturation on dolly-v2-12b vs. gpt-4-0314 (0–53–3 votes) explains 10.6% of ||r||<sup>2</sup> and disappears (0.0%) under bounded linear net win-rates.",
                caption_style,
            )
        )

    story.append(
        Paragraph(
            "<b>1. Chatbot Arena 55k (Detecting a Real Log-Odds Saturation Artifact):</b> Retaining matchups with n &ge; 50 votes yields |V|=54 LLMs, |E|=323 matchups, &beta;<sub>1</sub>=270, |&Lambda;|=266, and dim H<sup>1</sup>=2 (2.4% harmonic, 97.6% curl). Single-edge faults average 4.281 &plusmn; 1.222 bits (max 6.122) versus H<sub>iso</sub> = 7.013 &plusmn; 0.078 bits, achieving perfect matched-&rho; ROC-AUC = 1.0000 and 99.4% unique localization. Under Haldane–Anscombe smoothed log-odds, observed entropy H<sub>obs</sub> = 6.811 bits falls significantly below the isotropic null (z = -2.58, p = 0.007, replicated at n &ge; 30 and n &ge; 100), and cycle-leverage alignment immediately pinpoints <b>dolly-v2-12b vs. gpt-4-0314</b> (cos = 0.3249, explaining 10.6% of ||r||<sup>2</sup>). Raw votes show a 0–53–3 blowout whose extreme log-odds (+3.314) induces a localized nonlinearity spike against intermediate model chains; switching to bounded linear net win-rates eliminates the spike (0.0% variance on that edge, H<sub>obs</sub> = 6.933 bits, z = -1.02, p = 0.158).",
            body_style,
        )
    )
    story.append(
        Paragraph(
            "<b>2. NFL 2024 &amp; 2025 (Modular Conference Degeneracy &amp; Systemic Parity):</b> Eight intra-division K<sub>4</sub> cliques coupled by sparse inter-division schedules compress &beta;<sub>1</sub> = 193 into only 52 (2024) and 59 (2025) distinct eigenvalues. Observed point differentials are strongly systemic (&rho; = 0.567 / 0.616; H<sub>obs</sub> = 4.711 / 4.963 vs. H<sub>iso</sub> = 4.537 / 4.767 bits), yet single-edge corruptions remain sharply separable at matched &rho; (AUC = 0.881 / 1.000) with 100.0% unique Top-1 localization on both seasons.",
            body_style,
        )
    )
    story.append(
        Paragraph(
            "<b>3. PrefLib Sushi &amp; Spectral-Gap Stability:</b> Sushi-10 (complete K<sub>10</sub>) provides a live real-world confirmation of Theorem 1 (H<sub>obs</sub> = 0.000 despite &rho; = 0.044, while localization stays 100.0% and flags ika vs. tekka-maki at 20.6% of ||r||<sup>2</sup>). Sushi-100 (n &ge; 80, |E|=849) matches H<sub>iso</sub> within 0.018 bits (6.990 vs. 7.008, AUC = 1.000). Sweeping eig_tol from 10<sup>-8</sup> to 10<sup>-4</sup> leaves Chatbot Arena (&Delta;&lambda;<sub>min</sub> = 1.17&times;10<sup>-3</sup>), NFL 2024 (5.98&times;10<sup>-4</sup>), and NFL 2025 (3.63&times;10<sup>-3</sup>) bit-for-bit invariant, whereas dense near-cliques like Sushi-100 (density 0.59) shift H<sub>obs</sub> and H<sub>iso</sub> smoothly together while preserving |H<sub>obs</sub> - H<sub>iso</sub>| &le; 0.13 bits and AUC = 1.000.",
            body_style,
        )
    )

    story.append(Paragraph("5. Conclusion & References", h1_style))
    story.append(
        Paragraph(
            "Spectral Inconsistency Entropy H(G, w) equips HodgeRank with a scale- and potential-invariant topological diagnostic on the cycle space Z = ker(B<sub>0</sub>). Paired with the Dirichlet–Digamma asymptote H<sub>iso</sub>(G) and cycle-leverage cosine localization, it cleanly separates localized faults from systemic noise where classical &rho; is blind (AUC 0.500 vs. 0.881–1.000 on real networks) and exposes concrete statistical-modeling anomalies in real human preference data. Extending L<sub>Z</sub> to sample-count weighted Hodge Laplacians is a promising direction for future work.",
            body_style,
        )
    )

    refs = [
        "[1] X. Jiang, L.-H. Lim, Y. Yao, and Y. Ye, 'Statistical ranking and combinatorial Hodge theory,' Mathematical Programming, 127(1):203–244, 2011.",
        "[2] B. Eckmann, 'Harmonische Funktionen und Randwertaufgaben in einem Komplex,' Commentarii Mathematici Helvetici, 17(1):240–255, 1944.",
        "[3] D. Horak and J. Jost, 'Spectra of combinatorial Laplace operators on simplicial complexes,' Advances in Mathematics, 244:303–336, 2013.",
        "[4] M. T. Schaub, A. R. Benson, P. Horn, G. Lippner, and A. Jadbabaie, 'Random walks on simplicial complexes and the normalized Hodge 1-Laplacian,' SIAM Review, 62(2):353–391, 2020.",
        "[5] W.-L. Chiang et al., 'Chatbot Arena: An Open Platform for Evaluating LLMs by Human Preference,' ICML 2024 (arXiv:2403.04132), 2024.",
        "[6] T. Kamishima, 'Nantonac Collaborative Filtering: Recommendation Based on Order Responses,' ACM SIGKDD, pp. 583–588, 2003.",
        "[7] N. Mattei and T. Walsh, 'PrefLib: A Library for Preferences,' Algorithmic Decision Theory (ADT 2013), LNCS 8176, pp. 259–270, 2013.",
        "[8] nflverse, 'nfldata: Open NFL Game and Schedule Data,' github.com/nflverse/nfldata, 2024–2025.",
    ]
    for r in refs:
        story.append(Paragraph(r, ref_style))

    doc.build(story)


if __name__ == "__main__":
    out = os.path.join(os.path.dirname(__file__), "Spectral_Inconsistency_Entropy.pdf")
    build_pdf(out)
    print(f"Generated PDF: {out} ({os.path.getsize(out)} bytes)")
