# 01 — Sensations, Sensors & Natural Corrections

## 1. Core Principle: Why Sensors Come First

A brain cannot bootstrap grounded knowledge from symbols alone; **sensations** are the atomic, pre-linguistic bricks through which the outside world and internal body impose **natural corrections** on internal beliefs. Whenever an internal expectation diverges from raw sensation, the mismatch produces a prediction-error signal that forces adaptation.

Every sensation packet carries:
- `channel`: sensory modality identifier
- `raw_signal` / `magnitude` + `delta` (change rate — nervous systems respond strongest to *change*)
- `timestamp_ms` (temporal alignment for causality)
- `confidence` / `signal_to_noise`
- `adaptability_weight` (salience prior used when fusing meanings)

---

## 2. Adaptability-Ordered Sensory Stack

Multiple modalities contribute simultaneously to meaning, **not equally**, but weighted by their adaptive role (broad environmental reach down to immediate survival & body integrity):

| Rank | Modality / Sensor | Adaptive Role & Natural Correction | AI / Agent System Equivalent |
| --- | --- | --- | --- |
| **1** | **Visual clues** | High-bandwidth, long-range spatial layout, shape, motion, gaze, threats/opportunities before contact | Rendered viewport frames, DOM spatial geometry, cameras, charts |
| **2** | **Audio clues** | Omnidirectional, low-latency alerts around occlusions, prosody/tone, speech stream | Audio/speech stream, alerts, system chimes, event/interrupt listeners |
| **3** | **Tactile clues** (discriminative touch) | Direct physical verification of boundary, texture, weight, contact resistance | Direct I/O probing, focus/hover/click response, file/socket read-back |
| **4** | **Food / Chemical-Nutritive** (gustatory, olfactory, metabolic intake) | Distinguishes nourishing vs. toxic inputs; drives resource acquisition | Data ingestion validation, energy/power/token-budget intake & quality checks |
| **5** | **Tactile-Pain (Nociception)** | High-priority damage/hazard interrupt; overrides routine goals immediately to force withdrawal/correction | Hard safety traps, crash/OOM/permission/integrity violations, redline alerts |
| **6** | **Proprioceptors & Equilibrium** (kinesthetic & vestibular) | Self-posture, limb position, balance, acceleration; separates *self-motion* from *world-motion* | Self-state telemetry: process/thread health, CPU/RAM load, window/cursor coordinates, orientation |

### Note on Weighting vs. Interrupt Override
- Under normal exploration, **visual + audio + tactile** dominate semantic representation (rich structure).
- Under acute threat or resource collapse, **nociception (pain), equilibrium loss, and metabolic deficit** trigger **pre-emptive interrupts** (`salience override`) regardless of how rich the visual scene is — ensuring survival before optimization.

---

## 3. Interoception & Homeostatic Error Signals

Beyond external exteroceptors, internal **interoception** provides the cost baseline required for intelligence ("less effort"):
- Energy / battery / compute budget reserve
- Arousal / stress / load saturation
- Thermal / latency pressure

Without interoception, an agent cannot feel what counts as *"high effort"* vs. *"low effort"*.

---

## 4. Sensorimotor Loop & Attention Gate

```text
  Action (Efference Copy: "I expect visual shift + tactile contact at t+100ms")
        |
        v
  External World / Body
        |
        v
  Raw Sensations ---> [ Attention / Salience Gate ] ---> Focused Sensation Stream
        |                   (Drops noise; passes surprises, pain,
        |                    and task-relevant clues)
        v
  Prediction Error = Expected_Sensation - Actual_Sensation  --> Natural Correction Signal
```

- **Attention Gate (Bottom-Up + Top-Down):** Compresses raw high-rate sensations into a bounded stream so downstream perception does not saturate.
- **Natural Correction:** If `Expected_Sensation != Actual_Sensation`, downstream perceptions and reality-boundary estimates update automatically.
