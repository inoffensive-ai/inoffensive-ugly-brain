# 02 — Perceptions, Representations, Concept Vectors & Memory

## 1. Sensations → Perceptions → Abstract Representations

1. **Sensations** are fragmented, modality-specific readings (edge luminance, 440 Hz tone, pressure on finger, balance tilt).
2. **Perceptions** bind co-occurring sensations across modalities and time into **unified whole objects and events** (*"a heavy red cup sliding off the edge"* — visual shape + motion + tactile weight + equilibrium anticipation).
3. **Abstract Perceptions (Basic Meanings / Representations):** Strip away accidental surface details (lighting angle, exact pixel coordinates, exact pitch) to retain an **invariant structural schema**:
   - *Object permanence & identity* (still the same cup when rotated or briefly occluded)
   - *Affordance & causal meaning* (*"graspable container"*, *"breakable if dropped"*)
   - *Proto-symbolic grounding* prior to words

Every representation keeps **weighted provenance** across the adaptability stack so the system knows *which sensors grounded it* (`visual`, `tactile`, `pain`, etc.) and how reliable it is.

---

## 2. Thinking Operations → Dual-Structure Concept Vectors

Cognitive operations act on representations to construct and refine **Concept Vectors** (`C_i`):

- **Classification:** Grouping items by shared invariant features into classes.
- **Analysis:** Decomposing a complex whole into constituent parts, attributes, and relations.
- **Synthesis:** Recombining analyzed parts into a coherent higher-order model.
- **Comparison:** Measuring similarity, contrast, and distance along feature dimensions.
- **Abstraction:** Extracting essential laws/patterns while discarding irrelevant context.
- **Generalization:** Extending a rule from observed instances to a broader class (bounded by prediction error).
- **Concretization / Specialization:** Instantiating an abstract concept back down into specific actionable constraints.

### Why Concept Vectors Must Be Both Hierarchical AND Interconnected

A purely tree-shaped taxonomy is too brittle; a purely flat similarity graph lacks depth and inheritance. Concepts therefore inhabit a **dual topology**:

1. **Taxonomic Hierarchy (`is_a` / `part_of`):** Enables inheritance of properties and fast top-down abstraction/concretization (e.g., `Animal -> Mammal -> Dog`, or `Action -> BrowserClick -> CheckoutSubmit`).
2. **Associative Interconnected Graph (`causes`, `affords`, `contradicts`, `co_occurs`, `reminds_of`):** Connects distant branches across contexts via weighted semantic/episodic edges (e.g., `Fire -> Heat (property)`, `Fire -> Pain (nociception)`, `Fire -> Cooking/Food (utility)`, `Fire -> Alarm (audio)`).
3. **Vector Embedding Projection:** Each concept maintains a multi-axis vector encoding sensory-grounded features + affective valence + relational neighborhood, enabling rapid holistic similarity lookup alongside strict logical traversal.

---

## 3. Memory & Forgetting Architecture

Memory is not a static disk archive; it is an **active metabolic filter** paired with **Forgetting**.

| Layer | Retention & Function | Update / Consolidation |
| --- | --- | --- |
| **Sensory Buffer** | Sub-second raw echo/iconic trace | Overwritten immediately unless gated by Attention |
| **Working Memory** | Bounded active scratchpad (`~4–7` chunks) holding current perceptions, active goals, and analytics | Volatile; refreshed by rehearsal or cleared on context switch |
| **Episodic Memory** | Time-stamped autobiographical trace (*what happened, where, emotional weight, prediction error*) | Tagged with salience; high emotion/pain/surprise prioritized |
| **Semantic Memory** | Decontextualized Concept Vectors, laws, language meanings, world model | Consolidated from repeated episodes during offline compression |
| **Procedural Memory** | Standardized action sequences, motor habits, reflexes, fast skills | Strengthened by successful low-effort repetition (automatization) |

### Why Forgetting Is Mandatory (Not a Bug)
Without active forgetting, retrieval degrades, false correlations accumulate, and old traumas/outliers bias novel adaptation:
- **Time-based decay:** Unreinforced transient details fade from episodic trace.
- **Consolidation compression:** Multiple specific episodes merge into one clean semantic concept + one standardized procedure, then drop redundant raw frames.
- **Interference & supersession:** Corrected beliefs invalidate stale representations (`needs_review` / revision tags).
- **Noise pruning (behavioral cleanup):** Redundant micro-events (noise clicks, jitter moves) are stripped while preserving causal milestones.
