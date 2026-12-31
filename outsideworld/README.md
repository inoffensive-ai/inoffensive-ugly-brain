# `outsideworld/` — Grounded Real-Life World, Domains & Canonical Concepts

`outsideworld/` stores **canonical, externally grounded knowledge** about physical reality, sensory phenomena, biological organisms, kinship/social roles, real-world activity domains (topics), and causal laws.

- **Boundary Rule:** Only knowledge validated by repeated multi-sensory consistency, explicit verified ontology, or external natural corrections enters `outsideworld/`. Internal guesses, dreams/imagination, and unverified unknown words stay quarantined in `../innerworld/`.
- **World Ontology & Domains:** Loaded by `paramecio` (and compatibility alias `euglena`) at startup from `world-ontology.tsv`, `activity-domains.tsv`, and the remaining `outsideworld/*.tsv` files to populate the base concept manifold, causal graph, and contextual domain registry (`DomainProfile`).
