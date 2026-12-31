# `paramecio` (`ugly_brain v0.3.0`) Summary & Next Milestone Spec (`v0.4.0`)

## 1. Current Baseline (`paramecio` v0.3.0)

- **Core Identity & Priors:** Upgraded from `euglena` to `paramecio` (`ParamecioBrain`, backward-compatible `EuglenaBrain` alias), grounded by read-only `adn/` guardrails/morphology and `outsideworld/` ontology + 12 real-world activity domains (`activity-domains.tsv` + `DOMAIN` / `<domain_tags>`).
- **Contextual Lexical Filtering:** `noise_probability_in_context` modulates token noise by inferred `DomainNoiseContext` (technical/chemical infix tokens pass inside matching domains while true gibberish stays blocked across all domains).
- **Observed Bottleneck in Live State (`innerworld/snapshot/`):**
  - Currently serialized as **6 flat files totaling ~195 MB** (`files_clauses.bin` `107M`, `concepts.f32.bin` `52M`, `csr_graph.bin` `36M`, plus `centroids.f32.bin` `438K`, `attrs.bin` `88K`, `staging.bin` `18K`) for `198` files, `86,346` concepts, and `816,907` edges.

---

## 2. Pinned Architectural Contracts (`v0.4.0`)

### A. Hierarchical Sharded Math & 2PC Storage Contract (Step 1)
Replaces the monolithic `195M` snapshot while preserving holistic cross-shard integrity via an explicit **2-Phase Commit + `manifest.prev` contract**:

```text
innerworld/
├── manifest.bin                  # Active epoch root: global Merkle hash, shard table, domain directory, L0 zone filters
├── manifest.prev                 # Previous verified epoch root (read-only fallback until next epoch commits cleanly)
├── tx/<epoch>/                   # 2PC staging directory for dirty shards + staged manifest before cutover
├── hot_index/                    # Always-resident compact RAM directory (id -> shard+offset, L0/L1 router, coarse signatures)
├── domains/<domain_id>/
│   ├── domain_meta.bin           # Domain centroid Vec64, syntax tolerances, L1 cluster centroids
│   ├── concepts.bin              # Partitioned concept vectors (int8 coarse + f32 scale/Vec64)
│   ├── csr_local.bin             # Intra-domain CSR edges & couplings
│   └── experts/<file_shard>.bin  # Bounded (~1–4 MB) FileKnowledge + clauses + code_spans
├── cross_bridges.bin             # Cross-domain / cross-shard bridges, couplings & conflict ledger
├── rings/                        # Fixed-stride telemetry, state, vector_delta, audit_scalar rings
└── archive/                      # Cold forgotten shards (populated ONLY after Step 2 auto-healing is proven)
```

1. **2PC Staging Directory & `manifest.prev` Commit Protocol:**
   - **Prepare (`tx/<epoch>/`):** Write only dirty shard files + updated `cross_bridges.bin` + candidate `manifest.next` inside `innerworld/tx/<epoch>/`, computing FNV-64 / Merkle leaf hashes per shard and calling `write_all` + `sync_all`.
   - **Preserve Fallback:** Before cutover, ensure current verified `manifest.bin` (and any shard generation referenced exclusively by `manifest.prev`) remains intact as `manifest.prev` (`sync_all` directory entry). Keep `<= 2` active shard generations (`curr`, `prev`) so rollback never hits missing shards.
   - **Atomic Cutover:** Atomically promote staged shards into `domains/<domain_id>/` (versioned by generation suffix `<shard>.g<epoch>.bin` so readers/fallback are never overwritten in place!), `sync_all`, then `rename(tx/<epoch>/manifest.next -> manifest.bin)`.
   - **Crash Recovery:** On startup, if `manifest.bin` fails Merkle verification or a shard checksum mismatches, recover cleanly from `manifest.prev` and purge incomplete `innerworld/tx/*` staging dirs without failing boot.
2. **`cross_bridges.bin` Promotion Boundary Contract:**
   - **Intra-Domain vs. Cross-Domain Split:** Keep edges/couplings where `src.primary_domain == dst.primary_domain` inside `domains/<dom>/csr_local.bin`. Place an edge/coupling in `cross_bridges.bin` **only if**:
     1. `src_domain != dst_domain` (or explicit cross-file `InterExpertBridge`), **AND**
     2. Provenance/evidence passes threshold (`Prior`, OR `Consolidated` with `confidence >= 0.45` and `reinforcement >= 2`), OR it is an active `ExpertConflict` / `adn/` coupling.
   - Staged, quarantined, and uncorroborated `Dream` edges below threshold remain strictly local or ephemeral and **never** enter `cross_bridges.bin`, capping cross-shard traversal fan-out.
3. **Multi-Resolution Parallel Map-Reduce:**
   - Map `hot_index/` + coarse quantized `i8` domain subspaces (`64B` aligned) across active `domains/` shards via `std::thread::scope`, then refine top-$k$ candidates using exact `f32` `Vec64` + TransE + `EdgeEntry` operators.

---

### B. Auto-Healing & Zero-Restart Evolution Paths (Step 2 — Gate Before Forgetting)
Auto-healing **must** be implemented and verified before any cold archival ("forgetting") deletes hot payloads:
1. **Per-Shard Verification & `snap.prev` Fallback:** Checksum failure on a single shard falls back to that shard's `manifest.prev` generation (or quarantines the bad non-critical shard + emits `ThoughtMetric`) while keeping healthy domains online.
2. **Off-Lock Double-Buffered Generation Swap:** Construct rebuilt routers, centroids, or schema-upcasted shards outside the read path; run the **4 mandatory invariants** before flipping `state_epoch`:
   - *Anchor Immutability:* `adn/` + `outsideworld/` priors delta == `0`.
   - *Boundedness:* zero `NaN`/`Inf`, capped `Vec64` / ring norms.
   - *Veto Soundness:* zero deontic-vetoed or counterfactual-as-fact promotions.
   - *Cross-Shard Merkle Integrity:* `manifest.bin` root hash matches all live shard hashes + `cross_bridges.bin`.
   Any violation aborts `tx/<epoch>/` and leaves the prior epoch live with zero daemon restart.
3. **Hot Prior & Format Upcast:** Detect `priors_digest` changes in `adn/` / `outsideworld/` on idle ticks to hot-reload new domains/rules, and upcast legacy `v1..v4` shard layouts cleanly in memory.

---

### C. Periodic "Forgetting" with Always-Hot Index (Step 3 — Enabled Only After Step 2)
Once `manifest.prev` rollback and invariant-gated recovery pass crash-injection tests:
1. **Retention Score & Exemptions:** During `SleepOptimize` / high memory pressure, score files and non-anchor concepts by grounding, recency decay, frequency, and graph centrality:
   $$\text{retention}(x) = w_1 \cdot \text{grounding} + w_2 \cdot \text{recency\_decay}(t) + w_3 \cdot \ln(1 + \text{freq}) + w_4 \cdot \text{centrality}$$
   Strictly exempt `ProvenanceTag::Prior` and `adn/` guardrail anchors (`never_forget`).
2. **2PC Cold Eviction:** Move lowest-retention `raw_text`, `code_spans`, verbose `clause_seqs`, and tail edges into immutable `innerworld/archive/<epoch>_<shard>.bin` via the same 2PC `tx/<epoch>/` commit so a crash mid-eviction rolls back cleanly to `manifest.prev`.
3. **Compact Always-Hot Index (`hot_index/`):** Keep a `32–64B` summary descriptor (`id`, coarse quantized signature, `domain_id`, `confidence`, `archive_shard_ref`) hot in RAM. On recall above threshold, lazily fault in only the referenced archive shard and refresh recency.

---

### D. Closed-Loop Self-Improvement with Disjoint Validation (Step 4)
1. **Disjoint Replay vs. Held-Out Splits:** Partition recent `interactions.tsv` queries deterministically (e.g., `hash(query_id) % 5`) into:
   - **Replay Tuning Split (80%):** Updates `rel_operators`, IDF damping, domain centroids, and retrieval weights.
   - **Disjoint Held-Out Evaluation Split (20%):** Never used for parameter updates; used solely by the **anti-echo ablation gate** so weight updates commit only when both prediction error and MRR/recall improve on unseen held-out queries (zero memorization/self-echo).
2. **Structured Audit Telemetry:** Record ranking mismatches, domain misclassifications, and held-out vs. replay deltas into `audit_scalar_ring.bin`.

---

### E. Budgeted Sleep-Time Real-World Browsing (Step 5)
Run strictly inside `SleepOptimize` when `InteroceptiveState` has healthy headroom (`power_level >= 0.45`, thermal load low, `sensors/inbox` idle):
1. **Target Selection:** Pick thin domains (`doc_count == 0` in `outsideworld/activity-domains.tsv`), low-confidence concepts (`confidence < 0.45`), or recurring uncorroborated `StagingMemory` terms from clean speakers.
2. **Hard Crawl, Time & Safety Budgets (`SleepBrowseBudget`):**
   - **Max pages per sleep cycle:** hard cap `<= 3` pages (`<= 1` query batch / cycle).
   - **Max fetched payload per page:** `<= 256 KB` plain extracted text (strip scripts/blobs).
   - **Hard per-probe wall timeout:** `<= 15s` per page, `<= 40s` total cycle budget; immediately abort if `inotify` wakes `sensors/inbox` or `power_level` drops below `0.40`.
   - **Cooldown & Domain Policy:** Minimum cooldown per topic/URL (`>= 6h`), no auth/login/captcha bypass, all queries and fetched text screened by `TemperamentAndMorals` deontic veto rules before touching memory.
3. **Quarantined Ingestion:** Write extracted spans exclusively into `StagingMemory` (`source = web_sleep_probe`, low initial trust); promotion requires alignment with `Prior` anchors and zero `SEMANTIC_DIVERGENCE` conflict.

---

## 3. Execution Order (Dependency-Safe)
1. **Pin 2PC (`tx/<epoch>/` + `manifest.prev`) & `cross_bridges.bin` threshold, then shard `195M` snapshot** (`A`)
2. **Auto-healing (`snap.prev` fallback, per-shard checksums, 4 invariants, hot prior reload)** (`B`) — *required gate before any payload deletion/archival*
3. **Periodic "Forgetting" (`hot_index/` + 2PC `archive/` eviction + lazy recall fault-in)** (`C`)
4. **Closed-loop replay tuning with disjoint 80/20 held-out split** (`D`)
5. **Budget-capped `agent-browser` sleep probes into quarantined staging** (`E`)
