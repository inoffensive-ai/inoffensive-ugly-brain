# `innerworld/` — Internal Thoughts, Impressions, Sentiments & Interlocutor Models

`innerworld/` represents `euglena`'s internal cognitive & affective state, kept strictly separate from `../outsideworld/` canonical reality:

- **`thoughts.tsv`:** Continuous thoughts, cross-file discoveries, blocked `adn` compositions (`adn_block`), inferred tentative words, and self-analysis reflections.
- **`impressions.tsv`:** Holistic first impressions produced by the background self-analysis thread (`novelty_ratio`, `clarity`, `concept_density`, surprise).
- **`sentiments.tsv`:** Enduring affective attitudes (`curiosity`, `trust`, `caution`, `confusion`, `interest`) toward specific concepts, files, and interlocutors (`valence` in `[-1.0, +1.0]`).
- **`interlocutors.tsv`:** Distinct profiles per speaker (`user`, `alice`, etc.) tracking interaction count, rapport/sentiment, and preferred topic concepts.
- **`dictionary_state.tsv`:** Snapshot of the live Vector+Graph `ConceptDictionary` and ingested file/graph delta state.
