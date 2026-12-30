# `adn/` — Core Genetic & Semantic DNA Rules

> **Purpose:** Analogous to biological DNA, `adn/` holds the invariant rules governing how `euglena` tokenizes language into **meaningful concepts** (unlike statistical LLM subword tokens), validates token combinations, infers unknown words, and quarantines random noise.

---

## 1. Semantic Tokens vs. LLM Tokens

| Aspect | LLM Subword Tokens (BPE / WordPiece) | `euglena` Semantic Tokens (`ConceptId`) |
| --- | --- | --- |
| **Optimization target** | Byte-stream compression frequency | Grounded meaning, morphology, & ontology links |
| **Granularity** | Arbitrary chunks (`"bel"`, `"iev"`, `"able"`) | Atomic morphemes (`pre`, `conscience`), full words, or whole expressions (`"artificial intelligence"` = 1 token) |
| **Dictionary entry** | Flat integer ↔ string | **Vector + Graph node** (meaning vector, POS, clause affinity, attributes, ontology edges) |
| **Unknown input** | Splits into blind character/byte fallback | Decomposes via morphology → infers from context/online → creates tentative concept or flags random noise |

---

## 2. Word Resolution & New-Word Acquisition Pipeline

When `euglena` encounters surface text:

1. **Longest Multi-Word Expression Match:** If registered in `ConceptDictionary`, collapse the entire phrase into **1 concept ID** (`"natural correction"` → single ID).
2. **Exact Dictionary Lookup:** Match normalized word / lemma.
3. **Morphological Composition / Decomposition (`adn` rules):**
   - Check adjacent pair composition (`token_a` + `token_b` → combined concept, e.g. `pre` + `conscience` → `preconscience`), **only if `CompositionRule` marks the pair valid**.
   - Check prefix + stem (`pre-`, `un-`, `re-`, `dis-`, `sub-`, `anti-`, `non-`, `meta-`, `self-`) and stem + suffix (`-ness`, `-tion`, `-ment`, `-able`, `-less`, `-ful`, `-ly`, `-ist`, `-ize`).
   - Synthesize the combined meaning vector from component vectors (`norm(0.35 * prefix_vec + 0.65 * stem_vec)`) and attach `derived_from` graph edges.
4. **Online / External Schema Hook (Optional):** If unknown and online lookup is available, query lexical/semantic definition to ground the entry.
5. **Context Inference & Noise Check:**
   - Check structural validity (pronounceable syllable/entropy bounds + grammatical context from `Subject / Predicate / Object` neighbors).
   - **Valid new word:** Insert into `ConceptDictionary` marked `status=tentative`, compute initial `meaning_vec` from neighbor context vectors, link to co-occurring concepts, and record a thought in `innerworld/`.
   - **Random / gibberish token** (e.g., `"zxqkv9"` or isolated noise): Mark `status=unresolved_noise`, assign minimal weight, and quarantine in `innerworld/` so it never pollutes `outsideworld/` ground truth unless reinforced repeatedly with coherent context.

---

## 3. Files in `adn/`

- [morphemes-and-composition.tsv](./morphemes-and-composition.tsv) — Machine-readable DNA seed loaded by `euglena`: prefixes, suffixes, valid/blocked combination rules, and grammatical compatibility rules.
