# `inoffensive-ugly-brain` — Closed-Loop, Math-First Cognitive Architecture (`euglena`)

> **Core Principle:** Internal reality is purely **vectors ($\mathbb{R}^{64}$), graphs, typed relation operators, epistemic confidence scalars, and continuous affect/drive states**. Surface text enters and exits only at the outer lexical boundary (`src/lexicon.rs` / `src/loops.rs`).

---

## 1. Layout

```text
inoffensive-ugly-brain/
├── docs/                  # 01-04 psychology/cybernetics specs + 05 math contracts
├── adn/                   # Immutable boot priors: morphemes, composition rules, noise bounds
├── outsideworld/          # Immutable boot priors: grounded world ontology, relations, attrs
├── sensors/inbox/         # Watched stimulus dropzone (SHA-256 deduplicated)
├── innerworld/            # Runtime state: thoughts, sentiments, interlocutors, snapshots, graphs/
├── interactions/          # Append-only Q&A audit/episodic log
├── Cargo.toml             # Zero external crates (pure Rust std)
├── euglena.rs             # Standalone rustc CLI wrapper
└── src/
    ├── lib.rs             # Library root exporting the 4 core modules
    ├── euglena.rs         # Daemon: adaptive sleep, inotify watch, low-power throttling, CLI
    ├── math_core.rs       # Vector/graph/operator math, confidence, drive arbitration, map-reduce index
    ├── lexicon.rs         # Expression-first tokenizer, ADN rules, staging/quarantine, tool probes
    └── loops.rs           # Efference error, coarse-to-fine Q&A chain, sleep consolidation, persistence
```

---

## 2. Core Execution Chain

1. **Sleep & Power Gating (`src/euglena.rs`, `src/math_core.rs`):** Adaptive backoff (`Active -> Resting -> Dormant`) modulated by `InteroceptiveState` (low power / high pain lengthens sleep intervals, lowers `SearchBudget`, and skips non-essential background work).
2. **Arrival & Dedup (`src/euglena.rs`, `src/loops.rs`):** `inotify` wakes `euglena`; compute **SHA-256** first. Unchanged hash -> skip (`UnchangedDuplicate`); changed hash on existing path -> numeric `FileDelta` only; unknown extension -> `file --brief --mime-type` probe with quarantine for unresolved binaries.
3. **Expression-First Tokenization (`adn/` + `src/lexicon.rs`):** Longest multi-word expressions map to **1 concept ID** before single words; valid `adn` compositions (`pre + conscience -> preconscience`) synthesize vectors and block invalid pairs (`pre + table`); unknown/random terms enter quarantined `StagingMemory` first.
4. **Vector + Graph + Multi-Attr Object (`src/math_core.rs`, `src/loops.rs`):** Each ingested file stores a semantic blob vector + weighted relation edges + multi-value token attributes (`rel -> {aunt, sister}`), indexed in `InvertedConceptIndex` for map-reduce candidate retrieval.
5. **Question -> Intent -> Coarse-to-Fine Reasoning Chain (`src/loops.rs`):** Tokenize query -> infer intent, affect, meta-confidence, and drive-gated `SearchBudget` -> map-reduce vector candidate retrieval -> coarse-to-fine graph & attribute traversal terminating on `ConfidenceReached`, `DiminishingGain`, `DepthLimit`, `ExpansionLimit`, or `PowerThrottled` -> decode boundary reply.
6. **Closed-Loop Self-Correction (`src/loops.rs`):** Compare predicted vs. actual post-action/ingest vectors (`SelfAgencyModel`), gate learning promotion via `StagingMemory` corroboration & `TemperamentAndMorals`, and enforce sleep-time consolidation & asymmetric forgetting.

---

## 3. Specification Map

| Document | Scope Covered |
| --- | --- |
| [01-sensations-and-sensors.md](./docs/01-sensations-and-sensors.md) | Sensory channels, adaptability weights, interoception, attention gating |
| [02-perception-representation-and-concepts.md](./docs/02-perception-representation-and-concepts.md) | Perceptions, abstract representations, concept vectors, memory & forgetting |
| [03-intelligence-language-and-imagination.md](./docs/03-intelligence-language-and-imagination.md) | Intelligence (`value / effort`), holistic vs. analytic modes, imagination, language |
| [04-affect-morals-reality-and-self.md](./docs/04-affect-morals-reality-and-self.md) | Temperament vs. character, PAD affect, moral vetoes, reality boundaries, `"I am"` |
| [05-math-contracts.md](./docs/05-math-contracts.md) | Epistemic meta-confidence, drive conflict arbitration, map-reduce retrieval, termination rules |
| [adn/](./adn/README.md) | Morpheme rules & semantic composition DNA ([morphemes-and-composition.tsv](./adn/morphemes-and-composition.tsv)) |
| [outsideworld/](./outsideworld/README.md) | Canonical real-world priors ([world-ontology.tsv](./outsideworld/world-ontology.tsv)) |
| [innerworld/](./innerworld/README.md) | Internal runtime state, snapshots, and `graphs/` exports |
| [interactions/](./interactions/README.md) | Timestamped interlocutor-tagged episodic Q&A log |
| [sensors/](./sensors/README.md) | Watched `sensors/inbox/` stimulus folder |
