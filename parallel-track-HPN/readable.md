                                                                                                                                
● Yes, this is HTSUS retrieval. Concretely:                                                                                        
                                      
  The task. Given a product description (the subject + first ~1000 chars of a CBP ruling, with citations stripped so we can't      
  cheat), return a ranked list of HTSUS 8-digit codes. The candidate set is 2,493 codes — every distinct 8-digit HTSUS leaf that
  appears in our corpus. The gold answer is whatever code the ruling was actually assigned to (its tariffs[0] field). So if the    
  gold is 61091000 ("T-shirts, of cotton, knitted") and our retriever returns it at rank 3, that's a hit at R@3. We measure how
  often the gold is in the top-K, both at the exact 8-digit level and at the coarser 6-digit and 4-digit prefix levels.

  This is exactly what a customs broker wants: a shortlist of candidate codes for a product, not an LLM-generated answer with no   
  shortlist.
                                                                                                                                   
  ---                                                                                                                              
  The baselines. Four text-only retrievers, all scoring the same 2,493 leaves:
                                                                                                                                   
  - bm25_leaf — BM25 with the leaf description as the only "document text." Each leaf is just 5–10 words like "Pullovers, knitted:
  Of cotton: Other." Weakest baseline. R@10/H8 = 0.113.                                                                            
  - bm25_notes — BM25 where each leaf's "document" is its description plus its breadcrumb path (chapter description, heading
  description, subheading description, leaf description, all concatenated). Much more text per leaf. Strongest text baseline.      
  R@10/H8 = 0.248.                                       
  - dense_leaf — BGE-M3 dense embeddings over leaf description only. Underperforms BM25 (consistent with what parallel-track/      
  already found on this corpus). R@10/H8 = 0.095.                                                                                  
  - dense_notes — BGE-M3 over leaf + breadcrumbs. Better than dense_leaf but still loses to BM25-notes. R@10/H8 = 0.160.
                                                                                                                                   
  So the headline number to beat is R@10/H8 = 0.248 from bm25_notes. Translation: even the best text retriever, given a top-10     
  budget, fails to surface the right HTSUS code 75% of the time.                                                                   
                                                                                                                                   
  ---                                                    
  The novelty. Three pieces, in order of how much they actually contribute:
                                                                                                                                   
  1. The graph construction. The CBP corpus already has a typed citation graph of rulings (12,500 references edges). We extend that
   graph with two new node types — HTSUS leaves (2,493 nodes) and the H6/H4 taxonomy ancestors (2,291 nodes) — and three new edge  
  classes:                                               
                                                                                                                                   
  - Classification edges (bidirectional, ruling ↔ leaf). Built from tariffs[0]. Says "this ruling was classified into this code,   
  and this code was used by this ruling." About 17,800 edges.
  - Taxonomy edges (bidirectional, leaf ↔ subheading ↔ heading). Built from digit prefixes. Says "this 8-digit code lives under    
  this 6-digit subheading, which lives under this 4-digit heading."                                                                
  - We did not add edge weights, attention, or any learned components — every edge has weight 1 before row normalization.
                                                                                                                                   
  The whole construction is built from data that already exists in the corpus (the tariffs[] field and the digit structure of HTSUS
   itself). No annotation, no LLM.                                                                                                 
                                                                                                                                   
  2. The retriever. Take a query, find its top-20 BM25-similar rulings (the "seeds"), and run masked Personalized PageRank on the  
  combined graph. After convergence, look only at the leaf-block of the PPR vector and rank by score. The mask is essential:
  without it, the query's own classification edge leaks the gold answer in one hop. With it, the query node's outgoing contribution
   is zeroed at every iteration, so PPR has to reach the gold leaf through its precedent neighborhood rather than directly.

  The algorithm itself (Personalized PageRank) is from 1999; we are not claiming to invent it. The contribution is what we run it  
  on — the heterogeneous graph above — and the leak-fix discipline.
                                                                                                                                   
  3. The empirical demonstration. With the construction above, R@10/H8 jumps from 0.248 to 0.666 — a 41.8-percentage-point absolute
   lift, paired-Wilcoxon p < 10⁻⁶⁶. The lift holds across every era (1990s through 2020+), across every chapter
  (textile/electrical/machinery), and across every level of the hierarchy (H4, H6, H8). The dense baselines, both off-the-shelf    
  BGE-M3, lose to BM25 — which by itself is a finding worth reporting.

  ---
  What is not novel and we should not claim:
                                                                                                                                   
  - Personalized PageRank itself (Jeh & Widom 2003).
  - The general idea of "classification as retrieval" (well-trodden in IR — METR, dense retrieval for classification, etc.).       
  - Adding extra node types to a graph (heterogeneous graph methods are a whole subfield).                                         
  - Masking the gold edge during evaluation (parallel-track already does this for ruling retrieval; we extend the discipline to a  
  new edge type).                                                                                                                  
                                                                                                                                   
  What is novel and worth claiming:                                                                                                
                                                         
  - The specific heterogeneous graph construction for HTSUS classification — the precedent network plus taxonomy plus bipartite    
  classification edges, all assembled from data the corpus already provides.
  - The empirical demonstration that on this corpus, this construction beats every text-only retriever by roughly 3× absolute      
  Recall@10, and that the lift comes from where text retrieval is weakest (textile chapters, generic-vocabulary leaves).           
  - A reproducible benchmark — the corpus, the splits, the retrievers, the ablations — that future legal-NLP work can build on.
                                                                                                                                   
  The honest framing is: we are not introducing a new algorithm. We are demonstrating that a 25-year-old algorithm, applied to a   
  graph that the corpus already provides, dominates the text-only baselines that current legal RAG defaults to. The headline is the
   empirical claim, not the methodological one. That's defensible at EMNLP main if we can isolate the source of the lift through   
  the ablations we just discussed (edge-class ablation, chapter-vote, PPR-alternatives) — which is the work that's left.
