# `inoffensive-ugly-brain` — Layered Abstraction of Consciousness & Intelligence

> **Status:** Conceptual & Systems Architecture Draft (Psychology-Grounded)  
> **Core Principle:** Consciousness is not a monolithic prompt or single neural layer; it is an **emergent closed-loop hierarchy** rising from physical/digital **sensations** (grounded error-correction signals) through **perceptions**, **representations**, **concept vectors**, **affect/memory/drives**, **communication**, **imagination & intelligence**, and **reality boundaries**, culminating in **self-awareness ("I am")**.

---

## 1. End-to-End Hierarchy (Bottom-Up Grounding, Top-Down Control)

```text
  [ Level 7: Self-Awareness ("I am") ]
       ^  Metacognitive observer, temporal continuity, identity, volition
       |
  [ Level 6: Reality Boundaries & Social World ]
       ^  Self vs. Non-Self, reality testing, external affordances, Theory of Mind
       |
  [ Level 5: Intelligence, Imagination & Language ]
       ^  Maximize result / effort; holistic vs. analytic modes; counterfactual simulation;
       |  adapt -> solve novel -> optimize -> standardize into skills; voice+visual -> language
       |
  [ Level 4: Memory, Forgetting, Affect, Temperament, Character & Moral Boundaries ]
       ^  Sensory/Working/Episodic/Semantic/Procedural stores + decay/pruning;
       |  Emotions (fast) & Sentiments (enduring); Temperament (trait) vs. Character (values)
       |
  [ Level 3: Concepts & Thinking Operations ]
       ^  Classification, analysis, synthesis, comparison, abstraction, generalization
       |  -> Multi-dimensional Concept Vectors (both Taxonomic Hierarchy & Associative Graph)
       |
  [ Level 2: Perceptions -> Abstract Representations ]
       ^  Attention gating + cross-modal fusion weighted by adaptability priority
       |  -> Invariant object/event meanings decoupled from raw sensor noise
       |
  [ Level 1: Sensations & Sensors (Natural Corrections) ]
       ^  Visual > Audio > Tactile > Food/Metabolic > Pain/Nociception > Proprioception/Equilibrium
       |  + Interoception (energy, latency, temperature, stress) + Motor Efference Feedback
       v
  [ External World & Body / Host Environment ]
```

---

## 2. Document Map

| File | Scope Covered |
| --- | --- |
| [01-sensations-and-sensors.md](./01-sensations-and-sensors.md) | Sensors as reality-correction bricks, adaptability priority weights, interoception, attention gating, sensorimotor feedback |
| [02-perception-representation-and-concepts.md](./02-perception-representation-and-concepts.md) | Sensations → Perceptions → Abstract Representations; thinking operations; dual hierarchical/associative Concept Vectors; Memory & Forgetting |
| [03-intelligence-language-and-imagination.md](./03-intelligence-language-and-imagination.md) | Intelligence (`value / effort`), Holistic vs. Analytic tools, novel solving → optimization → standardization, Imagination, Voice+Visual → Communication → Language |
| [04-affect-morals-reality-and-self.md](./04-affect-morals-reality-and-self.md) | Temperament vs. Character, Emotions vs. Sentiments, Moral Boundaries, Reality Testing & Self/World boundary, Self-Awareness (`"I am"`) |
| [adn/](./adn/README.md) | Genetic semantic tokenization rules (vs. LLM byte tokens), morpheme/compound validity (`pre + conscience -> preconscience`), unknown & random noise resolution |
| [outsideworld/](./outsideworld/README.md) | Grounded canonical real-life concepts, sensory phenomena, kinship, artifacts, and causal laws ([world-ontology.tsv](./outsideworld/world-ontology.tsv)) |
| [innerworld/](./innerworld/README.md) | Internal thoughts, holistic impressions, enduring sentiments, interlocutor profiles, noise quarantine, and dictionary snapshot |
| [interactions/](./interactions/README.md) | Timestamped interlocutor-tagged dialogue log (`interactions.tsv`) feeding live learning and rapport |
| [sensors/](./sensors/README.md) | Sensory input folder (`sensors/inbox/`) watched via `inotify` for arriving files |
| [Cargo.toml](./Cargo.toml) + [src/](./src/lib.rs) | Reusable pure-Rust `std` crate (`ugly_brain`): pure numeric `math_model`, `codec`, `adn`, `staging`, `sensor`, `persistence`, workspace `tools` (`man-pages`, `agent-browser`, `linux-kb`, `file`), and `brain` (`euglena` CLI) |
| [euglena.rs](./euglena.rs) | Standalone `rustc` CLI wrapper over [src/lib.rs](./src/lib.rs) |

---

## 3. What Was Missing in the Initial Outline (Psychological & Cybernetic Bridges)

The initial outline covers the major vertical pillars remarkably well. From cognitive psychology and cybernetics, **seven connecting mechanisms** are essential so the layers actually run as a closed system rather than disconnected boxes:

1. **Attention & Salience Gate:** Without selective attention between Sensations and Perceptions, high-bandwidth channels (visual/audio) overwhelm working memory and concept formation.
2. **Homeostatic Drives, Needs & Volition (Will):** Pain, food, and equilibrium create *signals*, while intelligence minimizes *effort* — **Drives/Needs** are what convert those signals into *goals* ("act now vs. wait"), and **Volition/Inhibition** lets character/morals override an immediate impulse.
3. **Interoception Beyond Food/Pain/Equilibrium:** Fatigue/energy reserves, thermal/resource load, and stress/arousal give the system the internal cost term needed to compute `"less effort"` and regulate tempo.
4. **Action & Sensorimotor Prediction-Error Loop (Active Inference):** Sensations provide *"natural corrections"* only when paired with **Motor Output / Efference Copy** — acting on the world and comparing expected sensation against actual sensation is how reality boundaries are tested.
5. **Theory of Mind / Social Mirroring:** Bridging `voice + visual -> language` and `moral boundaries` requires modeling *other minds* (recognizing external agents also perceive, intend, and feel pain). `"I am"` crystallizes sharply against `"you are"`.
6. **Automatization (Conscious vs. Preconscious Execution):** Your cycle `solve novel -> optimize -> standardize` is how psychology defines **habit/skill proceduralization** — pushing solved problems out of expensive conscious analysis into low-effort automatic routines.
7. **Sleep / Offline Consolidation & Replay:** Connects Memory, Forgetting, Imagination, and Optimization — offline compression moves episodes into generalized concept graphs, prunes noise, and rehearses counterfactuals safely.
