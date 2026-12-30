# `innerworld/` — Internal Thoughts, Impressions, Sentiments & Interlocutor Models

`innerworld/` stores `euglena`'s evolving internal state, kept strictly separate from read-only `../adn/` and `../outsideworld/` boot priors:

- **`snapshot/` (Primary Atomic Binary State):** `concepts.f32.bin`, `centroids.f32.bin`, `csr_graph.bin` (CSR graph + vertex couplings), `attrs.bin`, `files_clauses.bin`, and `staging.bin` written atomically with little-endian headers & checksums.
- **`rings/` (Fixed-Stride Round-Robin Binary Rings):** `telemetry_ring.bin` (`[K, 6]`), `state_ring.bin` (`[K, 8]`), `vector_delta_ring.bin` (`[K, 64]`), and `audit_scalar_ring.bin` (`[K, 4]`).
- **Opt-In Debug / Inspection Exports (`euglena export-debug` / `euglena export-graphs`):**
  - `thoughts.tsv`, `impressions.tsv`, `sentiments.tsv`, `interlocutors.tsv`, `staging.tsv`, `dictionary_state.tsv`
  - `graphs/` (`nodes.tsv`, `edges.tsv`, `attributes.tsv`, `deltas.tsv`, `file_subgraphs.tsv`, `graph.json`, `graph.dot`)
