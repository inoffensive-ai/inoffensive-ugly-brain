# Mathematical & Control-System Contracts (`ugly_brain`)

> **Rule:** Internal cognitive state uses numeric IDs (`u64`), fixed vectors ($\mathbb{R}^{64}$), POS simplices ($\Delta^{11}$), continuous PAD affect, epistemic confidence scalars, and weighted graphs. Human text exists only at input encoding and final boundary decoding (`lexicon.rs`, `loops.rs`).

---

## 1. Epistemic Meta-Confidence (`[0.0, 1.0]`)

Separate from emotional valence (`AffectPAD`) or raw lexical similarity, every `NumericConcept`, `EdgeEntry`, and retrieved `ReasoningChain` carries an explicit **epistemic confidence** score:

$$
c_{\text{concept}} = \text{clamp}\left(0.60 \cdot \text{grounding} + 0.40 \cdot \left(1 - e^{-0.35 \cdot \text{freq}}\right), \; 0, \; 1\right)
$$

$$
c_{\text{answer}} = \text{clamp}\left(0.45 \cdot s_{\text{retrieval}} + 0.35 \cdot \bar{c}_{\text{evidence}} + 0.20 \cdot \max(0, \text{plausibility}), \; 0, \; 1\right) \cdot \eta_{\text{noise}}
$$

Low-evidence or staged-only matches expose low meta-confidence rather than impersonating canonical certainty.

---

## 2. Interoceptive Power Gating & Goal Conflict Arbitration

Internal bodily telemetry (`InteroceptiveState`):
- `power_level` $\in [0, 1]$ (low power below `0.30`)
- `thermal_load` $\in [0, 1]$
- `fatigue` $\in [0, 1]$

Given competing drives (`curiosity_drive`, `pain_interrupt`, `power_deficit`), `DriveArbitrator::resolve(...)` selects one active mode:
1. **`PreserveEnergy` (High pain $\ge 0.55$ or critical power $\le 0.20$):** Suppresses external tool exploration, forces deeper sleep backoff, caps retrieval depth to `1` and candidates to `2`, and skips background self-analysis writes.
2. **`ThrottledAnalytic` (Low power $< 0.35$ or high fatigue $\ge 0.70$):** Caps retrieval depth to `1`, candidates to `4`, increases sleep multiplier, and skips external tool probes.
3. **`ExploreNovelty` (Curiosity > effort/pain threshold):** Permits coarse-to-fine multi-hop traversal (`depth <= 3`), full map-reduce candidate retrieval (`top_k = 8`), and corroboration/tool probing.
4. **`ConserveStable` (Default resting equilibrium):** Standard shallow-to-medium retrieval (`depth <= 2`, `top_k = 6`).

---

## 3. Map-Reduce Vector Index & Coarse-to-Fine Reasoning Chain

1. **Map-Reduce Candidate Fan-Out (`InvertedConceptIndex::map_reduce_candidates`):** Query concept weights fan out across posting shards in parallel (`std::thread::scope` when posting sets grow large) and reduce partial dot-product accumulators into bounded `top_k` candidate IDs.
2. **Coarse-to-Fine Graph Traversal (`ReasoningChain`):**
   - Start from coarse matched document/concept IDs.
   - Traverse incident typed relation edges (`RelTopology`: `taxonomic`, `causal`, `morphological`, `associative`) and multi-value concept attributes (`attrs`).
   - **Explicit Search Termination Criteria (`SearchBudget`):** Terminate traversal immediately when any stop condition triggers:
     - `hops >= max_depth` (modulated by `InteroceptiveState` / `DriveMode`), OR
     - `expansions >= max_expansions`, OR
     - `chain_confidence >= target_confidence` (early sufficient certainty stop), OR
     - incremental marginal score gain `< min_gain`.
3. **Boundary Decoding:** Return numeric `ReasoningChain { mode, confidence, stop_reason, hops, attr_hits }` and decode node/relation/attribute IDs to text strictly at output serialization.
