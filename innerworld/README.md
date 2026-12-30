# `innerworld/` — Internal Thoughts, Impressions, Sentiments & Interlocutor Models

`innerworld/` represents `euglena`'s internal cognitive & affective state, kept strictly separate from `../outsideworld/` canonical reality:

- **`thoughts.tsv`:** Continuous thoughts, cross-file discoveries, blocked `adn` compositions (`adn_block`), inferred tentative words, and self-analysis reflections.
- **`impressions.tsv`:** Holistic first impressions produced by the background self-analysis thread (`novelty_ratio`, `clarity`, `concept_density`, surprise).
- **`sentiments.tsv`:** Enduring affective attitudes (`curiosity`, `trust`, `caution`, `confusion`, `interest`) toward specific concepts, files, and interlocutors (`valence` in `[-1.0, +1.0]`).
- **`interlocutors.tsv`:** Distinct profiles per speaker (`user`, `alice`, etc.) tracking interaction count, rapport/sentiment, quarantine state, and preferred topic concepts.
- **`staging.tsv`:** Quarantined two-tier interaction staging buffer (`STAGED_CONCEPT`, `STAGED_EDGE` with speaker provenance and `k-of-n` corroboration tracking before canonical promotion).
- **`dictionary_state.tsv`:** Format-v3 crash-safe snapshot (`atomic_write` via temp+`fsync`+rename) of deterministic content-hashed concepts, links, vertex provenance/coordinates (`VERTEX_META`, `VERTEX_COUPLE`), multi-value `NODE_ATTR`, `FILE_META`, `FILE_CLAUSE_SEQ` token sequences, and `FILE_DELTA` revisions, hydrated cleanly on startup.
- **`graphs/`:** Structured dual-topology on-disk representation of `euglena`'s live graphs:
  - `nodes.tsv` — concept nodes with human surface, POS, provenance (`prior`, `staged`, `consolidated`, `counterfactual`), grounding, confidence, frequency, and `vec_l2`
  - `edges.tsv` — directed edges tagged by vector-classified topology (`taxonomic`, `causal`, `morphological`, `associative`) with weights & TransE plausibility
  - `attributes.tsv` — multi-value node attributes (`key -> val`) stored on `NumericConcept::attrs`
  - `deltas.tsv` — per-file revision deltas (added/removed clauses decoded at display boundary, edge deltas, vector delta counts)
  - `file_subgraphs.tsv` — per-file subgraphs and revision `ADD`/`DEL` edge deltas
  - `graph.json` — full JSON graph bundle (`nodes` with `attrs`, `edges`, `staged_edges`, `file_subgraphs` with `deltas`)
  - `graph.dot` — Graphviz DOT file color-coded by topology (`blue`=taxonomic, `crimson`=causal, `darkgreen`=morphological, `gray40`=associative)
