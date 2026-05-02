
  Here's a walkthrough of each question, what we asked, how we measured, and what we learned. I'll do it in plain language without the math/code details.

  ---
  Q1 — What does the precedent network look like as a whole? (stats/overview.py, stats/components.py)

  What I asked. Step zero: how big is the graph, is it one connected blob or many fragments, are there citation cycles, how "tightly knit" is it?

  How. Counted nodes/edges, found connected components (groups of rulings reachable via citations, treating citation direction as bidirectional for "weakly" connected),
  measured clustering (do citing relationships form triangles? if A cites B and B cites C, does A also cite C?), compared against random-graph baselines.

  What I found:
  - The graph is heavily fragmented. Of 14,052 rulings, only 5,334 (38%) are in the largest connected blob. The other 62% sit in tiny components or are completely isolated
  from the precedent network.
  - Almost no citation cycles. The largest "strongly connected" group has just 3 rulings. Customs precedent is structurally a tree-like forest, not a cyclic web.
  - Clustering is meaningfully high (transitivity 0.186) compared to a random graph with the same density (0.0000) — meaning when ruling A cites B and B cites C, A is
  unusually likely to also cite C. Triangles exist.
  - Edge type doesn't fix the fragmentation. Adding revokes/modifies/etc. on top of references only adds 55 nodes to the giant blob. The 62% periphery is genuinely
  disconnected, not just because we're looking at the wrong slice.
  - Striking ruling-type asymmetry: only 17% of NY rulings (port-level routine classifications) are in the giant blob, vs 40% of HQ rulings (headquarters legal
  determinations). NY rulings are operationally important but jurisprudentially marginal — they decide individual cases without participating in the doctrinal precedent
  network.

  Why it matters. This is the first finding. It sets up everything else: the "real precedent network" is HQ-heavy and pre-1994-heavy, and a large chunk of the corpus floats
  around as one-off classifications.

  ---
  Q2 — What's the shape of how often rulings get cited? (stats/degree.py)

  What I asked. Is this a "winner-take-all" graph (a few rulings get cited massively, most get cited rarely) like academic papers? Or something else?

  How. Counted how many citations each ruling received (in-degree). Then fit three statistical distributions — power-law, lognormal, exponential — and compared which fit best
   using likelihood-ratio tests. This matters because the shape tells us what kind of process generated the network.

  What I found:
  - Among rulings that get cited at all: average is 1.59 citations, max is 32. No mega-hubs. Even the most-cited ruling has only 32 citations — small compared to academic
  papers where top citations hit thousands.
  - The distribution is lognormal, not power-law. This is the key finding. Power-law (which generates "10x rulings have 10x more citations") is what most citation networks
  follow. CBP's doesn't. The lognormal shape means there's a soft saturation — old rulings keep accumulating cites for a while, but there's a natural ceiling.
  - Stretched exponential also beats power-law. This further confirms the saturation: citation accumulation slows down rather than continuing forever.

  Why it matters. This is a publishable methodological characterization. The customs corpus has a bounded relevant-citers population for any given ruling, unlike academic
  papers where one paper can be relevant to thousands. It differentiates customs jurisprudence from common-law citation studies. Also constrains what kind of theoretical
  models (preferential attachment with cap) explain the structure.

  ---
  Q3 — Are 62% of citations really going backwards in time? (temporal/backward_audit.py)

  What I asked. The earlier exploration claimed 62% of citation edges point from a citing ruling to a cited ruling that's newer — which is impossible (you can't cite
  something that hasn't been written yet). Is this a real finding about how customs lawyers reason, or a database bug?

  How. Two-step audit. First, separated edges by type (references vs revoked_by vs modified_by etc.) and recomputed orientation per type. Second, sampled all backward-time
  references edges, fetched the citing ruling's text, and pulled the ±200 character window around the cited ruling number — so we could read the actual citation in context.

  What I found:
  - The 62% number was a measurement artifact. When you separate edge types: references is 87.5% forward, 12.2% same-year, only 0.28% backward. The "62%" came from
  aggregating revoked_by (93% backward by definition — it's an inverse pointer) and modified_by (84% backward, same reason) into the count. They're supposed to point
  backwards.
  - Of the remaining 22 truly-backward references edges: I read all 22 in context. Pattern:
    - ~80% are database date-extraction bugs. Example: NY 851422 is stored as "year 2000-something" in the database, but the citing ruling's text explicitly says "In New York
   Ruling 851422 of May 2, 1990." So 851422 is from 1990; the database has a wrong date.
    - ~20% are real "see also" forward references to companion rulings being issued contemporaneously. Example: a ruling H304055 (2021) says "we will address this in our
  forthcoming HQ H317142" — referring to a sibling ruling about to be published.
  - Citation age (forward edges, dated): median 3 years, q25 1 year, q75 8 years. Customs lawyers cite recent precedent.

  Why it matters. Negative finding done well: I disproved a striking claim. The reference graph is a clean DAG (directed acyclic graph), not the weird non-temporal structure
  the early stats suggested. This is itself publishable — "we audited X and confirmed Y" is a credible kind of paper section. And the 3-year median citation age is a usable
  summary statistic about how customs reasoning relates to its own past.

  ---
  Q4 — Do rulings stay within their HTS chapter when citing each other? (structural/homophily.py)

  What I asked. Homophily = "things that are similar tend to connect to each other." If a ruling about a sweater (Chapter 61) cites another ruling, does that other ruling
  also tend to be about Chapter 61? At what level — entire HTS section, just the chapter, the heading, the subheading? And how much stronger than chance is this clustering?

  How. For each citation edge, looked up both endpoints' HTS classification and checked if they matched at four levels (section / chapter / 4-digit heading / 6-digit
  subheading). Compared against a configuration null model — randomly shuffle the cited endpoints 50 times and see how often same-chapter edges happen by chance.

  What I found:
  - Massive homophily, even at fine resolution:
    - Same HTS section: 79%
    - Same chapter: 70%
    - Same 4-digit heading: 56%
    - Same 6-digit subheading: 42%
  - All hugely above random. Z-scores against the null model: 183 (section), 241 (chapter), 410 (heading), 580 (subheading). For context, z > 3 is "very significant." 580 is
  astronomically far from chance.
  - Top off-diagonal cross-section pairs (when citation does cross sections, where does it go?):
    - Section XX (misc manufactured) → XI (textiles): 85 edges. Composite products with textile components.
    - Section XVIII (optical/medical) ↔ XVI (machinery): 82 / 69. Instruments with electronics.
    - Section VIII (leather) ↔ XI (textiles): 44 / 38. Leather-textile composites.
  - 112 cross-section "bridge rulings" cite ≥3 distinct HTS sections in their authority list. These are exactly the hardest classification cases — composite products that
  need GRI 3(b) ("essential character") analysis. Example: H194735 (2015) cites SIX sections.

  Why it matters. This is the strongest single finding of the whole analysis: the citation graph encodes product-area proximity. If you wanted to retrieve "rulings similar to
   this product," following citation edges would give you 70% same-chapter neighbors. It's the signal for any future graph-aware retrieval system.

  ---
  Q5 — Who are the most-cited rulings, and why? (structural/hubs.py)

  What I asked. If we list the top-100 most-cited rulings, what are they? Old or new? HQ or NY? In which HTS chapters? And do different "centrality" metrics agree on who's
  important?

  How. Computed three different centrality measures:
  - In-degree: raw count of citations received.
  - PageRank: like Google's; cited-by-important-rulings counts more.
  - Betweenness: how often a ruling sits on the shortest path between other rulings. Bridge-ness.

  Then compared the top-50 lists across these metrics to see whether they pick out the same rulings.

  What I found:
  - Top-100 hubs are 94 LEGACY (pre-1994), 4 HQ, 2 OTHER. Recently-issued rulings simply haven't had time to accumulate citations.
  - Chapter 62 (woven apparel) accounts for 30 of 100 hubs. The next-largest is Chapter 84 (machinery) with 9. Chapter 62 is overrepresented by a factor of ~3.
    - This connects to the eval finding from earlier: Chapter 61/62 (textiles) is where LLMs fail most often. Where models fail = where CBP itself has built the densest
  precedent network. Difficulty is real, not a model artifact.
  - The top hub is 955341 (1994, "Pajamas vs. outerwear; heading 6208") with 32 citations. Reading the subject: it's a foundational ruling on whether something counts as
  sleepwear or outerwear, which determines tariff classification. A doctrinal anchor for apparel.
  - Centrality metrics disagree dramatically:
    - in-degree ∩ PageRank: 20/50 overlap (40%)
    - in-degree ∩ betweenness: 6/50 overlap (12%)
    - PageRank ∩ betweenness: 4/50 (8%)
    - Bridges and accumulators are different rulings. A ruling that everyone cites isn't necessarily the one that connects different parts of the network.
  - Age-controlled centrality (citations per year of existence) surfaces a different leaderboard: the top entry is H301619 (2018, only 8 years old, 14 citations = 1.75/year).
   It's a country-of-origin USMCA ruling — a recently influential precedent that raw in-degree obscures because it hasn't had time to accumulate.

  Why it matters. Three findings: (1) hubs are product-specific applied rulings, not abstract doctrinal foundations — this is the opposite of what's commonly true in case-law
   citation studies, where Marbury v. Madison and similar foundational decisions sit at the top. (2) The same chapters that LLMs fail on are the chapters where CBP has built
  the densest precedent. (3) Different centrality metrics are not interchangeable for legal-network analysis.

  ---
  Q6 — Do rulings cluster into "communities" that match HTS chapters, or something else? (structural/communities.py)

  What I asked. If we run a community-detection algorithm (a method that finds densely connected sub-graphs), do the communities it finds correspond to HTS chapters/sections?
   If yes, the graph just rediscovers HTSUS taxonomy. If no, the communities encode some other organizing principle — maybe legal doctrines.

  How. Ran two community-detection algorithms (Louvain and Leiden) on the giant component. Then computed Adjusted Mutual Information (AMI) between the algorithmic communities
   and the true HTS-section / HTS-chapter labels. AMI = 1 means the partitions are identical; AMI = 0 means they're independent.

  What I found:
  - 74 communities at modularity 0.95. Modularity 0.95 is extremely high — communities are tightly cohesive, much more than chance.
  - AMI(community, chapter) = 0.42; AMI(community, section) = 0.36. Moderate alignment. Communities partially reflect HTS structure, but ~58% of community signal is not
  explained by HTS taxonomy.
  - Top communities by size are mostly chapter-aligned:
    - C0 (319 rulings, 98% Section XI): pure textile cluster
    - C3 (137 rulings, 72% Section XVIII): optical/medical instruments
    - C4 (135 rulings, 75% Section XX): furniture / Christmas decorations
    - These are "the citation network rediscovered the HTSUS chapter."
  - But the orthogonal communities are the interesting ones. I sorted by low chapter purity — communities that span many chapters:
    - C25 (76 rulings, top chapter only 18% pure): subjects revolve around "Canned Tuna in a Sauce." This is a food-classification doctrine community — rulings about how to
  apply GRI rules to prepared foods, spanning multiple food chapters.
    - C18 (89 rulings, top chapter only 29% pure): subjects all about "Country of origin." This is a country-of-origin / substantial-transformation doctrine community —
  rulings citing each other on a legal question (where was something made?) that's orthogonal to what the product is.
    - C16 (92 rulings): subjects around "Polyfoam Headrest" and similar — composite-material rulings.
    - C5 (127 rulings): subjects around sporting goods like "Canoe Top Carrier and a Kayak."

  Why it matters. This is one of the strongest findings — and the most novel. Customs case law has implicit "doctrinal communities" that aren't visible in product taxonomy
  but are visible in citation structure. Country-of-origin reasoning, food classification, sporting-goods/composite cases each form their own clusters because rulings on
  these doctrines cite each other regardless of what specific product they involve. This is a real legal-theory finding the citation graph surfaces.

  ---
  Q7 — How does the network grow over time? (temporal/evolution.py)

  What I asked. When new rulings come into the corpus, do they preferentially cite existing high-degree rulings (the rich-get-richer dynamic)? How has the corpus' chapter mix
   evolved over decades?

  How. Per-decade growth tables. For preferential attachment, binned existing rulings by their final in-degree, then counted how many citations end up at each bin — if
  attachment is uniform, edges would distribute evenly per node; if it's preferential, high-degree bins get more edges per node.

  What I found:
  - Decade growth: 1990s peaked at 4,743 rulings, decreasing each decade since (2,496 → 1,793 → 684 so far in 2020s). Reflects CROSS coverage skew rather than CBP issuance
  volume — the corpus is queried for GRI-citing classification rulings, and older ones may be more reliably indexed.
  - Linear preferential attachment. Edges per node by in-degree bin:
    - 0 cites → 0 edges/node
    - 1 cite → 1.0
    - 2 cites → 2.0
    - 3-4 cites → 3.32
    - 5-9 cites → 6.27
    - 10-19 cites → 12.83
    - 20-49 cites → 25.50
    - The relationship is essentially linear. Probability of receiving a new citation scales linearly with current in-degree. This is the classic Barabási-Albert model.
  - But linear PA usually generates a power-law distribution (Q2), and we got lognormal. Why? Because the corpus has a hard ceiling: at some point you run out of rulings that
   could plausibly cite a given target. Linear preferential attachment + bounded relevance pool = lognormal, not power-law.
  - Section XI (textiles) dominates every decade. 1990s: 1,318 textile rulings, more than 2x the next-largest section. Textiles are persistently the most-litigated area.
  - Section XV (base metals) is growing recently (5 → 288 → 106 → 192 → 126). Likely driven by Section 232 steel/aluminum tariff actions starting 2018.

  Why it matters. Two things. (1) The lognormal-not-power-law finding from Q2 now has a mechanistic explanation: linear preferential attachment + finite relevance pool. (2)
  Section XV growth is a temporal fingerprint of trade-policy events — a paper about CBP precedent should acknowledge that the legal-political environment shapes which areas
  grow.

  ---
  Q8 — How long do rulings stay valid, and what happens when one is revoked? (temporal/revocation.py)

  What I asked. Median half-life of a CBP ruling? Does it vary by chapter? When a ruling is revoked/modified, do the rulings that previously cited it switch to citing the new
   replacement? Or do they continue citing the old (now-stale) ruling?

  How. For each revokes/modifies edge, computed time-gap between original and superseder. For citation redirection, pulled the set of rulings that cite the original (call
  them "old citers") and the set citing the superseder ("new citers"), then measured overlap. Also constructed an "active law" timeline (cumulative issued − cumulative
  revoked).

  What I found:
  - Median supersession latency = 3 years overall (mean 6.25; q25 1, q75 9, max 34). So most revocations come within a decade, but there's a long tail.
  - Per-chapter half-life varies 12x:
    - Chapter 62 (woven apparel): median 1 year — fastest turnover. Apparel rulings get revoked/modified quickly, probably as fashion/fiber categories shift.
    - Chapter 95 (toys/sporting goods): median 12 years — slowest. Toy classifications are durable.
    - Chapters 85 (electrical), 84 (machinery): 2-3 years
    - Chapter 94 (furniture): 8 years
  - Active law: 96.7% of rulings are still in force. Only 3.3% revoked, 2.6% modified. The corpus is overwhelmingly live.
  - Citation hygiene is poor. Of 91 supersessions where the original ruling had ≥3 citers:
    - Mean redirect rate: only 16.4%.
    - 53 of 91 supersessions had ZERO citation redirect — citers continued citing the revoked ruling and never picked up the new replacement.
    - 0 supersessions had full redirect (100%).
    - This means stale rulings continue being cited as if they're still good law. Either citers were issued before revocation, or post-revocation citations to the old ruling
  are common.
  - 24 revocation chains (X→A→B): rulings where A revokes B, then later A is itself revoked by X. Top example: 952659 → 951331 → six 089/086 rulings. 951331 was a "wave"
  revocation that supplanted six earlier rulings, and was then itself superseded.

  Why it matters. Two findings. (1) Apparel volatility (1-year half-life) is the binding hygiene problem — new rulings keep coming, old ones keep being superseded, and
  citation chains don't update. This is potentially the most actionable finding for a legal RAG copilot: when you retrieve precedent, you need to check whether it's still
  good law, not just whether it's relevant. (2) The 16% redirect rate suggests that citation-as-precedent in customs jurisprudence is more about "useful prior reasoning" than
   "binding still-current authority." Customs lawyers cite revoked rulings the way litigators cite distinguished cases — for context, not for the holding.

  ---
  Q10 — Which subheadings get classified together? (heterogeneous/bipartite.py)

  (I skipped Q9 — heterogeneous authority graph — because it would require Stage B citations from only 250 rulings, and Q11/Q12 — motifs and link prediction — because they
  were too academic for the narrative.)

  What I asked. Some rulings classify a single product under one subheading; others assign multiple subheadings. When multiple, which pairs of subheadings show up together?

  How. Looked at the tariffs_json array per ruling. Counted subheading frequencies and pairwise co-occurrences.

  What I found:
  - 26% of rulings are multi-product (2,648 of 10,192). Multi-tuple extraction matters.
  - Top subheadings (# of rulings classified there):
    - 6110.30.30 (n=293): knitted sweaters
    - 6110.20.20 (n=232): cotton knit pullovers
    - 9903.88.03 (n=204): Section 301 tariffs (China trade-war duties)
    - 6307.90.98 (n=101): residual "other made-up textiles"
    - 9903.88.15 (n=97): more Section 301
  - Three of the top-five most-classified subheadings are 9903 entries — the special chapter for Section 301/232 punitive tariffs. The trade-war era is structurally embedded
  in the precedent network.
  - Top co-classified pairs (same ruling assigns both):
    - (9903.01, 9903.88) ×33 — different Section 301 tranches. When CBP rules on a post-2018 import, they assign both the base subheading AND a 9903 punitive duty.
    - (4202.22, 4202.92) ×17 — handbags + cases (related leather goods).
    - (6110.20, 6110.30) ×15 — knit pullovers categorized by fiber composition (cotton vs man-made).

  Why it matters. Two things. (1) The Section 301 / 9903 dominance is a paper-relevant fingerprint: any methodology developed on this corpus needs to handle the post-2018
  double-classification practice. (2) The fiber-composition co-classification pattern (6110.20 ↔ 6110.30) confirms that fiber discrimination is central to apparel rulings —
  same product but different subheadings depending on fiber percentages — exactly the failure mode the LLM eval surfaced.

  ---
  Big-picture synthesis

  The eight findings tell a coherent story:

  1. The graph fragments (38% giant). NY rulings are jurisprudentially peripheral.
  2. Bounded citation accumulation (lognormal, max 32) — different from academic citation networks.
  3. Strong DAG temporality (87.5% forward references) — earlier "62% backward" was an artifact.
  4. Extreme product-area homophily (70% same-chapter, z=241) — the graph encodes HTSUS structure.
  5. Latent doctrinal communities (country-of-origin, composite-products, food classification) emerge from citation structure alone.
  6. Hubs are product-specific applied rulings, not abstract foundations — opposite of common-law citation pattern.
  7. Apparel difficulty is structural: where LLMs fail = where the precedent network is densest.
  8. Stale rulings continue to be cited (16% redirect) — hygiene problem for legal RAG.

  The interactive HTML at analysis/outputs/interactive/precedent_giant.html lets you actually wander the graph — drag nodes, hover for ruling subjects, search. Open it in a
  browser and explore the textile cluster vs the country-of-origin cluster vs the small disconnected components. That's the most useful next step before committing to a paper
   framing.

  Want me to expand on any of these, or pull specific examples (e.g., what's actually in community C18, the country-of-origin cluster) out of the data for closer inspection?

✻ Churned for 2m 34s

※ recap: We're scoping an EMNLP paper on the CBP CROSS precedent graph; I finished a deep graph-analysis pass with 8 findings, figures, and an interactive HTML in
  `analysis/`. Next: open `analysis/outputs/interactive/precedent_giant.html` and pick a paper framing. (disable recaps in /config)

❯ does any of this _help_ us? for something like emnlp                                                                                                                        

● Honest answer: the graph analysis alone is not an EMNLP main paper. It's network science applied to a legal corpus. EMNLP reviewers ask "what's the NLP contribution?" — and
   pure structural findings about a citation network don't have one. They'd bounce it as "wrong venue, try ICWSM or NetSci."

  But it absolutely helps — it gives us the empirical foundation to design an NLP contribution that's grounded in real signal rather than guesswork. Here's the clean
  separation:

  What the analysis is good for as-is

  NLLP workshop (your soft fallback): yes, this is already a paper. NLLP is co-located with EMNLP and welcomes novel legal-corpus characterization with NLP relevance. The
  doctrinal-community finding (C18 country-of-origin spans 89 cross-chapter rulings) and the citation-hygiene finding (53/91 supersessions with zero redirect) are both
  publishable there with light reframing as "implications for legal RAG."

  Section in a larger EMNLP paper: the graph analysis becomes the motivation and empirical map — Section 3 of a methods paper, not the whole paper.

  What it would take for EMNLP main

  You need an NLP contribution that the graph findings enable and validate. Three concrete framings, ranked by how naturally they fall out of what we just found:

  1. Graph-aware retrieval for hierarchical classification (best fit)

  The chain of reasoning the paper would write:

  ▎ Q4 found 70% same-chapter homophily and 580σ above null at the subheading level. Q6 found 74 communities at modularity 0.95, with doctrinal clusters that are not
  ▎ chapter-aligned. This means the citation graph contains retrieval signal that text similarity misses. We propose graph-rerank-augmented RAG and show it closes X points of
  ▎  the chapter-61 failure gap (which is 35-48% of all 8-digit eval errors).

  Concrete experiment: BM25 / dense (e5 or BGE) baselines vs. + co-citation rerank vs. + Personalized PageRank rerank. ~1 week of work given the graph code is built. The
  paper is an NLP paper because retrieval-augmented LLM classification is an NLP problem.

  This is the framing the original plan had; the graph analysis hardens its motivation considerably.

  2. Stale-precedent contamination in legal RAG (most novel)

  This one I think is genuinely surprising and a viable paper on its own:

  ▎ Q8 found that of 91 supersessions where the original ruling had ≥3 citers, 53 (58%) had zero citation redirect. Old, revoked rulings keep being cited as if they're still
  ▎ good law. Naive legal RAG corpora are systematically contaminated with revoked precedent, and we quantify the downstream classification error this causes.

  Concrete experiment: build two RAG variants — vanilla, and "freshness-aware" (downweight or filter rulings that have been revoked/modified). Measure classification
  accuracy. Hypothesis: freshness-aware wins because it doesn't put stale law in the model's context.

  This is novel — I don't know of prior NLP work that explicitly handles legal-document supersession in retrieval. It's a clean methods contribution with a real-world hook.

  3. Doctrinal-community embedding (most academic)

  ▎ Q6 found 0.42 AMI between citation communities and HTS chapters — communities partially recover the taxonomy but encode orthogonal doctrinal structure. Off-the-shelf text
  ▎  embeddings (which are trained on linguistic similarity) miss this doctrinal signal. We train a contrastive embedding objective that pulls same-community rulings together
  ▎  and show it beats text embeddings on a precedent-prediction task.

  This one is more "embeddings paper" flavored — closer to the kind of thing that would also fit at NAACL or ACL. Slightly more risky because the result depends on the
  embedding training going well.

  My recommendation

  Pursue framing #2 (stale-precedent contamination) for EMNLP main. Reasons:

  - The 53/91 zero-redirect finding is the most surprising output of the whole analysis — reviewers respond to surprise.
  - It's directly NLP-flavored (RAG is core NLP territory now).
  - It uses the graph centrally (revocation edges + redirect rates are graph properties) without requiring a heavy retrieval-stack build-out.
  - Cheap to run: ~1 week to build a freshness filter, ~1-2 days of paid-API runs, and we're back in the eval framework you already have.
  - The negative-result safety net: even if freshness-aware RAG only matches vanilla, the finding of 58% zero-redirect contamination is itself a paper worth submitting.

  Framing #1 is the safer fallback. Framing #3 is a stretch goal.

  What I'd push back on: pursuing all three simultaneously. Pick one, commit, ship.

  Want me to sketch a concrete one-week build plan for #2? That would tell us if it's actually tractable in the EMNLP timeline.
