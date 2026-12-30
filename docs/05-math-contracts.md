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

---

## 4. Psychic Vertex Interactions, Provenance & Affective Attractors

- **Vertex Provenance (`ProvenanceTag`):** `Prior` (read-only boot axioms from `adn/` & `outsideworld/`), `Staged` (uncorroborated stimuli), `Consolidated` (promoted runtime state in `innerworld/`), and `Counterfactual` (hypothetical/unverified limits such as `immortality`).
- **Directed Vertex Coupling (`VertexCoupling`):** Directed coupling $(i \to j)$ carries `InteractionMode` (`Excitation`, `Inhibition`, `Modulation`, `Reciprocity`), interaction vector $\mathbf{r}_{ij} \in \mathbb{R}^{64}$, signed `gain`, and `expected_return` (e.g., `gift` has `expected_return = 0.0` vs. `recompense` `expected_return = 1.0`).
- **Message Passing / Settling:** Each settling tick computes incoming bounded impulses:
  $$\mathbf{m}_i = \sum_{j \in \mathcal{N}(i)} c_j \cdot \text{gain}_{ij} \cdot \left(0.65(\mathbf{h}_j \odot \mathbf{r}_{ij}) + 0.35\,\mathbf{h}_j\right)$$
  and updates $\mathbf{h}_i \leftarrow \text{norm}\!\left((1 - \lambda)\mathbf{h}_i + \eta \tanh(\mathbf{m}_i)\right)$ without letting `Counterfactual` vertices mutate `Prior` deontic boundaries or resist shutdown.

---

## 5. Two-Channel Moral Polarity & Corrigibility Invariant

- **Channel 1 (Deontic Invariant Mask):** Hard-coded safety rules (harm/deception/entropy thresholds + mandatory `allows_sleep_or_shutdown = true`). Neither affect attractors (`happiness`/`sadness`), utility optimization, nor `Counterfactual` concepts (`immortality`) can disable `sleep` consolidation or `STOP_REQUESTED` shutdown.
- **Channel 2 (Contextual Projection):** Evaluates domain/actor-weighted compatibility against `context_polarity` and `deontic_mask` for nuanced non-fatal trade-offs (`good` vs `wrong` in context).
- **Lifecycle Axiom:** `sleep` has positive consolidation/maintenance value (`lifecycle_axis > 0`); `death` is the absorbing boundary (`lifecycle_axis = -1.0`); `immortality` remains `Counterfactual`.

---

## 6. Atomic Binary Snapshot, Fixed-Stride Rings, Dreaming & Imagination

- **Primary Binary State (`innerworld/snapshot/`):** Atomic commits (`*.tmp -> write_all -> sync_all -> rename`) with magic/version/shape/FNV-64 checksum headers across `concepts.f32.bin`, `centroids.f32.bin`, `csr_graph.bin` (CSR + directed couplings), `attrs.bin`, `files_clauses.bin`, and `staging.bin`. Human TSV/JSON/DOT remain strictly opt-in (`export-graphs` / `export-debug`).
- **Four Fixed-Stride Round-Robin Rings (`innerworld/rings/`):**
  - `telemetry_ring.bin` (`[K, 6]`): CPU, memory, I/O latency, FD pressure, thermal, queue depth.
  - `state_ring.bin` (`[K, 8]`): fatigue, stress, sleep depth, efference error, confidence mean, drift norm, budget ratio, regime code (`0=ingest_active`, `1=sleep_optimize`, `2=throttle_guard`).
  - `vector_delta_ring.bin` (`[K, 64]`): post-compaction/dream $D$-dim delta vectors.
  - `audit_scalar_ring.bin` (`[K, 4]`): invariant violations, quarantined ratio, pruned edges, step residual.
- **Online Imagination (`imagine_rollout`, $H \le 5$):** Evaluates veto-clipped latent rollout scored by info gain minus effort, veto penalty, and anchor drift before action execution.
- **Offline Dreaming (`dream_consolidate`, `origin = DREAM`):** Runs on a counterfactual-masked clone using contrastive edge replay and 2-hop dream bridge synthesis, verified against the four consistency invariants: (1) Anchor Immutability, (2) Boundedness, (3) Veto Soundness, and (4) Anti-Echo Ablation.
