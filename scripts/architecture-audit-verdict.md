# `ugly_brain` / `euglena` Architecture Audit — Point-by-Point Verdict & Action Plan

> Recorded from external architecture audit review (`2026-12-30`).
> See [../Cargo.toml](../Cargo.toml), [../src/math_model.rs](../src/math_model.rs), and [../src/brain.rs](../src/brain.rs).

---

## Point-by-Point Verdict

1. **`petgraph` contradiction — Confirmed.**
   - Telling you to `"Adopt now"` in the matrix and `"wait until >5k benchmark fails"` in the sequence was sloppy.
   - For `<5k` concepts, `KnowledgeManifold` + `InvertedConceptIndex` already avoids external overhead.
   - Bring in `petgraph` (`0.8.x`) **only** when you actually need cycle detection on multi-hop `is_a`/`part_of` DAGs, SCCs, or graph algorithms you don't want to hand-maintain.

2. **`nalgebra` redundancy — Confirmed.**
   - Fixed stack arrays (`[f32; 64]`, `[f32; 6]`, `[f32; 11]`) in `math_model.rs` are already optimal for L1/L4 state vectors.
   - Adding `nalgebra` just buys compile time and trait indirection; keep `faer` strictly as a later offline consolidation option if SVD/PCA ever becomes real.

3. **Stale `Mutex` note — Confirmed.**
   - That critique applied to the v1 single-file prototype (`euglena.rs`), not `Arc<RwLock<EuglenaBrain>>` + `render_all_state()` + off-lock `atomic_write` in `brain.rs`.
   - The real concurrency risk now is read/write contention during bursts and **snapshot-to-disk ordering**, not holding a `Mutex` across serialization.
   - *(Implemented in `d809c41`: monotonic `state_epoch` + `write_atomic_ordered` gate.)*

4. **`rusqlite` / `bundled` trade-off — Confirmed, with one extra caveat.**
   - With `NO_SQLITE3_DEV` and zero external crates today, jumping straight to `rusqlite` (`bundled`) changes the build contract from pure-Rust `std` to C compilation + transitive crates.
   - **Extra security caveat:** If you do enable `bundled`, pin a patched `rusqlite` / `libsqlite3-sys` release — older bundled SQLite versions were hit by `RUSTSEC-2026-0459` (WAL / uninitialized-memory exposure when opening untrusted DB/WAL files; system linking avoids the bundled copy's exposure).

---

## Revised Action Plan (Zero Premature Crates)

- **Keep `Cargo.toml` at 0 external crates for now:** `atomic_write` + compact binary/snapshot framing + `sqlite3` CLI bridge (`export-sqlite` via `/usr/bin/sqlite3`) covers immediate crash safety without C build friction.
- **Gate every future crate on a measured trigger:**
  - **`rusqlite` (patched, `bundled`):** only when TSV/replay + linear scans become the actual bottleneck past `~5k` records.
  - **`petgraph`:** only when DAG inheritance/reachability/SCC queries outgrow `KnowledgeManifold`.
  - **`fastembed` / `faer`:** only after `Vec64` + inverted-index recall fails on real corpora.
