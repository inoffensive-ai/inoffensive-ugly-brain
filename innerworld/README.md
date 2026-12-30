# `innerworld/` — Internal Thoughts, Impressions, Sentiments & Interlocutor Models

`innerworld/` represents `euglena`'s internal cognitive & affective state, kept strictly separate from `../outsideworld/` canonical reality:

- **`thoughts.tsv`:** Continuous thoughts, cross-file discoveries, blocked `adn` compositions (`adn_block`), inferred tentative words, and self-analysis reflections.
- **`impressions.tsv`:** Holistic first impressions produced by the background self-analysis thread (`novelty_ratio`, `clarity`, `concept_density`, surprise).
- **`sentiments.tsv`:** Enduring affective attitudes (`curiosity`, `trust`, `caution`, `confusion`, `interest`) toward specific concepts, files, and interlocutors (`valence` in `[-1.0, +1.0]`).
- **`interlocutors.tsv`:** Distinct profiles per speaker (`user`, `alice`, etc.) tracking interaction count, rapport/sentiment, quarantine state, and preferred topic concepts.
- **`staging.tsv`:** Quarantined two-tier interaction staging buffer (`STAGED_CONCEPT`, `STAGED_EDGE` with speaker provenance and `k-of-n` corroboration tracking before canonical promotion).
- **`dictionary_state.tsv`:** Format-v2 crash-safe snapshot (`atomic_write` via temp+`fsync`+rename) of deterministic content-hashed `ConceptDictionary` entries, attributes, links, and ingested file/graph deltas, hydrated cleanly on startup.
