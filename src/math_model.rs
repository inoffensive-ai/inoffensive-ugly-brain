//! Pure mathematical cognitive substrate (zero string manipulation inside core equations).
//!
//! Coordinates sensory adaptability vectors, predictive state error $\mathbf{e}_t = \mathbf{z}_t - \hat{\mathbf{z}}_t$,
//! concept vector spaces $\mathbf{v}_i \in \mathbb{R}^{64}$, TransE-style relation operators $\mathbf{m}_r \in \mathbb{R}^{64}$,
//! sparse weighted relation tensors with asymmetric forgetting half-lives, and continuous PAD affect/moral constraints.

use std::collections::{BTreeMap, BTreeSet};

pub const DIMS: usize = 64;
pub const POS_DIMS: usize = 11;
pub const SENSORY_CHANNELS: usize = 6;

pub type ConceptId = u64;
pub type RelationId = u64;
pub type ActorId = u64;

/// Adaptability-ordered sensory channel weights:
/// `[0]=Visual (1.00), [1]=Audio (0.85), [2]=Tactile (0.75), [3]=Metabolic (0.65), [4]=Pain/Nociception (1.35), [5]=Proprioception/Equilibrium (0.90)`.
pub const ADAPTABILITY_WEIGHTS: [f32; SENSORY_CHANNELS] = [1.00, 0.85, 0.75, 0.65, 1.35, 0.90];

/// Normalized 64-dimensional semantic vector.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Vec64(pub [f32; DIMS]);

impl Default for Vec64 {
    fn default() -> Self {
        Self([0.0; DIMS])
    }
}

impl Vec64 {
    pub fn zero() -> Self {
        Self([0.0; DIMS])
    }

    /// Deterministically project a numeric seed into a dense normalized 64-D signature.
    pub fn from_seed(seed: u64, weight: f32) -> Self {
        let mut out = [0.0f32; DIMS];
        let mut x = seed ^ 0x9e37_79b9_7f4a_7c15;
        for slot in &mut out {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let sign = if ((x >> 63) & 1) == 0 { 1.0 } else { -1.0 };
            let amp = (((x >> 32) & 0xFF) as f32) / 255.0;
            *slot = sign * (0.25 + 0.75 * amp) * weight;
        }
        let mut v = Self(out);
        v.normalize();
        v
    }

    pub fn add_scaled(&mut self, other: &Self, scale: f32) {
        for (a, &b) in self.0.iter_mut().zip(other.0.iter()) {
            *a += b * scale;
        }
    }

    pub fn dot(&self, other: &Self) -> f32 {
        self.0.iter().zip(other.0.iter()).map(|(a, b)| a * b).sum()
    }

    pub fn l2_norm(&self) -> f32 {
        self.0.iter().map(|v| v * v).sum::<f32>().sqrt()
    }

    pub fn distance_l2(&self, other: &Self) -> f32 {
        self.0
            .iter()
            .zip(other.0.iter())
            .map(|(a, b)| {
                let d = a - b;
                d * d
            })
            .sum::<f32>()
            .sqrt()
    }

    pub fn normalize(&mut self) {
        let n = self.l2_norm();
        if n > 1e-8 {
            for v in &mut self.0 {
                *v /= n;
            }
        }
    }

    pub fn cosine(&self, other: &Self) -> f32 {
        let n1 = self.l2_norm();
        let n2 = other.l2_norm();
        if n1 <= 1e-8 || n2 <= 1e-8 {
            0.0
        } else {
            (self.dot(other) / (n1 * n2)).clamp(-1.0, 1.0)
        }
    }

    /// Hadamard product (`a * b`) used for bilinear/operator projection.
    pub fn hadamard(&self, other: &Self) -> Self {
        let mut out = [0.0f32; DIMS];
        for i in 0..DIMS {
            out[i] = self.0[i] * other.0[i];
        }
        Self(out)
    }

    /// TransE-style shifted target vector: `normalize(self + op)`.
    pub fn translate(&self, op: &Self) -> Self {
        let mut out = *self;
        out.add_scaled(op, 1.0);
        out.normalize();
        out
    }
}

/// Grammatical POS probability simplex $\Delta^{11}$ inside pure mathematical processing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PosSimplex(pub [f32; POS_DIMS]);

impl Default for PosSimplex {
    fn default() -> Self {
        let mut p = [0.0f32; POS_DIMS];
        p[POS_DIMS - 1] = 1.0; // index 10 = Unknown
        Self(p)
    }
}

impl PosSimplex {
    pub fn one_hot(idx: usize) -> Self {
        let mut p = [0.0f32; POS_DIMS];
        p[idx.min(POS_DIMS - 1)] = 1.0;
        Self(p)
    }

    pub fn argmax(&self) -> usize {
        self.0
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i)
            .unwrap_or(POS_DIMS - 1)
    }

    pub fn dot(&self, other: &Self) -> f32 {
        self.0.iter().zip(other.0.iter()).map(|(a, b)| a * b).sum()
    }
}

/// Sensory excitation vector $\mathbf{s} \in \mathbb{R}^6_{\ge 0}$ and attention gate.
#[derive(Debug, Clone, Copy, Default)]
pub struct SensoryVector {
    pub channels: [f32; SENSORY_CHANNELS],
}

impl SensoryVector {
    pub fn weighted_salience(&self) -> f32 {
        self.channels
            .iter()
            .zip(ADAPTABILITY_WEIGHTS.iter())
            .map(|(c, w)| c.max(0.0) * w)
            .sum()
    }

    /// Pain/nociception interrupt gain: nonlinear spike on channel[4].
    pub fn pain_interrupt(&self) -> f32 {
        let p = self.channels[4].max(0.0);
        if p <= 0.0 {
            0.0
        } else {
            1.0 - (-2.2 * p).exp()
        }
    }
}

/// Predictive coding observer tracking expected state $\hat{\mathbf{z}}_t$ and surprise $S_t$.
#[derive(Debug, Clone, Copy)]
pub struct PredictiveObserver {
    pub expected_latent: Vec64,
    pub last_surprise: f32,
    pub moving_effort: f32,
    pub learning_rate: f32,
}

impl Default for PredictiveObserver {
    fn default() -> Self {
        Self {
            expected_latent: Vec64::zero(),
            last_surprise: 0.0,
            moving_effort: 0.0,
            learning_rate: 0.25,
        }
    }
}

impl PredictiveObserver {
    /// Observe new latent state $\mathbf{z}_t$, returning `(l2_error, cosine_surprise, attention_gate)`.
    pub fn observe(&mut self, observed: &Vec64, effort_cost: f32) -> (f32, f32, f32) {
        let has_prior = self.expected_latent.l2_norm() > 1e-6;
        let (err, surprise) = if has_prior {
            (
                observed.distance_l2(&self.expected_latent),
                (1.0 - observed.cosine(&self.expected_latent)).clamp(0.0, 2.0),
            )
        } else {
            (1.0, 1.0)
        };
        let gate = 1.0 / (1.0 + (-3.5 * (surprise - 0.35)).exp());
        for i in 0..DIMS {
            self.expected_latent.0[i] =
                (1.0 - self.learning_rate) * self.expected_latent.0[i] + self.learning_rate * observed.0[i];
        }
        self.expected_latent.normalize();
        self.last_surprise = surprise;
        self.moving_effort = 0.75 * self.moving_effort + 0.25 * effort_cost.max(0.0);
        (err, surprise, gate)
    }

    /// Intelligence efficiency metric: $\mathcal{I} = \frac{\Delta R}{E_{\text{cost}} + \epsilon} - \lambda H$.
    pub fn intelligence_efficiency(delta_reward: f32, effort_cost: f32, harm_penalty: f32) -> f32 {
        (delta_reward / (effort_cost.max(0.0) + 1e-3)) - 1.5 * harm_penalty.max(0.0)
    }
}

/// Continuous Affective Space `(Valence, Arousal, Dominance)` $\in [-1,1]\times[0,1]\times[-1,1]$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AffectPAD {
    pub valence: f32,
    pub arousal: f32,
    pub dominance: f32,
}

impl Default for AffectPAD {
    fn default() -> Self {
        Self {
            valence: 0.15,
            arousal: 0.25,
            dominance: 0.20,
        }
    }
}

impl AffectPAD {
    pub fn clamp(self) -> Self {
        Self {
            valence: self.valence.clamp(-1.0, 1.0),
            arousal: self.arousal.clamp(0.0, 1.0),
            dominance: self.dominance.clamp(-1.0, 1.0),
        }
    }

    pub fn blend(&self, target: Self, alpha: f32) -> Self {
        let a = alpha.clamp(0.0, 1.0);
        Self {
            valence: (1.0 - a) * self.valence + a * target.valence,
            arousal: (1.0 - a) * self.arousal + a * target.arousal,
            dominance: (1.0 - a) * self.dominance + a * target.dominance,
        }
        .clamp()
    }

    pub fn intensity(&self) -> f32 {
        (0.5 * self.valence.abs() + 0.5 * self.arousal).clamp(0.0, 1.0)
    }
}

/// Innate temperament reactivity matrix + moral inhibition hyperplane.
#[derive(Debug, Clone, Copy)]
pub struct TemperamentAndMorals {
    pub emotional_gain: f32,
    pub sentiment_decay: f32,
    /// Moral half-space threshold on `(harm_risk, deception_risk, chaos_risk)`: above => veto/quarantine.
    pub moral_veto_threshold: f32,
}

impl Default for TemperamentAndMorals {
    fn default() -> Self {
        Self {
            emotional_gain: 0.40,
            sentiment_decay: 0.20,
            moral_veto_threshold: 0.65,
        }
    }
}

impl TemperamentAndMorals {
    /// Evaluate linear harm dot product $\mathbf{n}_m^\top [h, d, c]$ against boundary threshold.
    pub fn moral_violation_score(&self, harm: f32, deception: f32, entropy: f32) -> f32 {
        0.50 * harm.max(0.0) + 0.35 * deception.max(0.0) + 0.25 * entropy.max(0.0)
    }

    pub fn violates(&self, harm: f32, deception: f32, entropy: f32) -> bool {
        self.moral_violation_score(harm, deception, entropy) > self.moral_veto_threshold
    }
}

/// Four structural relation topologies evaluated in concept/operator vector space.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub enum RelTopology {
    Taxonomic = 0,
    Causal = 1,
    Morphological = 2,
    Associative = 3,
}

impl RelTopology {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Taxonomic => "taxonomic",
            Self::Causal => "causal",
            Self::Morphological => "morphological",
            Self::Associative => "associative",
        }
    }

    pub fn from_index(i: usize) -> Self {
        match i {
            0 => Self::Taxonomic,
            1 => Self::Causal,
            2 => Self::Morphological,
            _ => Self::Associative,
        }
    }
}

/// Mathematical representation of an abstract concept node in $\mathbb{R}^{64}$ with attached
/// multi-value ontological attributes and scalar affect prior.
#[derive(Debug, Clone)]
pub struct NumericConcept {
    pub id: ConceptId,
    pub pos: PosSimplex,
    pub grounding: f32, // in [0.0, 1.0]: 1.0 Canonical, 0.85 Composed, 0.55 Inferred, 0.05 Noise
    pub vec: Vec64,
    pub attrs: BTreeMap<RelationId, BTreeSet<ConceptId>>,
    pub valence_prior: f32,
    pub frequency: u32,
    pub last_ts_ms: u128,
}

/// Weighted relation edge in the sparse hyper-tensor $\mathcal{A}_{(s, r, o)}$ with temporal decay parameters.
#[derive(Debug, Clone, Copy)]
pub struct EdgeEntry {
    pub weight: f32,
    pub grounding: f32,
    pub reinforcement: u32,
    pub last_ts_ms: u128,
}

impl EdgeEntry {
    /// Asymmetric half-life retention: canonical/reinforced edges decay far slower than noisy single-shot edges.
    pub fn effective_weight(&self, now_ts_ms: u128, base_half_life_ms: f32) -> f32 {
        let dt_ms = now_ts_ms.saturating_sub(self.last_ts_ms) as f32;
        if dt_ms <= 0.0 || base_half_life_ms <= 0.0 {
            return self.weight;
        }
        let tau = base_half_life_ms
            * (1.0 + (self.reinforcement as f32).ln_1p())
            * (0.15 + 0.85 * self.grounding.clamp(0.0, 1.0));
        self.weight * (-dt_ms / tau.max(1.0)).exp()
    }
}

/// Hybrid sparse+dense mathematical state vector for any clause, document, or query.
#[derive(Debug, Clone, Default)]
pub struct HybridStateVector {
    pub sparse: BTreeMap<ConceptId, f32>,
    pub dense: Vec64,
}

impl HybridStateVector {
    pub fn from_weighted_concepts(
        weights: BTreeMap<ConceptId, f32>,
        vectors: &BTreeMap<ConceptId, NumericConcept>,
    ) -> Self {
        let mut dense = Vec64::zero();
        for (&cid, &w) in &weights {
            if let Some(c) = vectors.get(&cid) {
                dense.add_scaled(&c.vec, w);
            } else {
                dense.add_scaled(&Vec64::from_seed(cid, 1.0), w);
            }
        }
        dense.normalize();
        Self {
            sparse: weights,
            dense,
        }
    }

    pub fn cosine(&self, other: &Self) -> f32 {
        let dot: f32 = self
            .sparse
            .iter()
            .filter_map(|(k, v)| other.sparse.get(k).map(|ov| v * ov))
            .sum();
        let n1 = self.sparse.values().map(|v| v * v).sum::<f32>().sqrt();
        let n2 = other.sparse.values().map(|v| v * v).sum::<f32>().sqrt();
        let sparse_cos = if n1 > 1e-8 && n2 > 1e-8 {
            dot / (n1 * n2)
        } else {
            0.0
        };
        let dense_cos = self.dense.cosine(&other.dense);
        (0.70 * sparse_cos + 0.30 * dense_cos).clamp(-1.0, 1.0)
    }

    pub fn diff(&self, prev: &Self) -> BTreeMap<ConceptId, f32> {
        let mut keys: BTreeSet<ConceptId> = self.sparse.keys().copied().collect();
        keys.extend(prev.sparse.keys().copied());
        let mut delta = BTreeMap::new();
        for k in keys {
            let d = self.sparse.get(&k).copied().unwrap_or(0.0)
                - prev.sparse.get(&k).copied().unwrap_or(0.0);
            if d.abs() > 1e-5 {
                delta.insert(k, d);
            }
        }
        delta
    }
}

/// Pure mathematical graph manifold storing numeric relation triples `(s, r, o)`, multi-value node attributes,
/// TransE operators $\mathbf{m}_r$, and orthogonal relation-topology centroids $\mathbf{B}_0..\mathbf{B}_3$.
#[derive(Debug, Clone)]
pub struct KnowledgeManifold {
    pub concepts: BTreeMap<ConceptId, NumericConcept>,
    pub rel_operators: BTreeMap<RelationId, Vec64>,
    pub rel_classes: BTreeMap<RelationId, RelTopology>,
    pub topology_centroids: [Vec64; 4],
    pub edges: BTreeMap<(ConceptId, RelationId, ConceptId), EdgeEntry>,
}

impl Default for KnowledgeManifold {
    fn default() -> Self {
        Self {
            concepts: BTreeMap::new(),
            rel_operators: BTreeMap::new(),
            rel_classes: BTreeMap::new(),
            topology_centroids: [
                Vec64::from_seed(0x1001_0001, 1.0),
                Vec64::from_seed(0x1002_0002, 1.0),
                Vec64::from_seed(0x1003_0003, 1.0),
                Vec64::from_seed(0x1004_0004, 1.0),
            ],
            edges: BTreeMap::new(),
        }
    }
}

impl KnowledgeManifold {
    /// Attach a multi-value numerical attribute `(key_id, val_id)` to concept `cid` and fold it into `concept.vec`.
    pub fn add_concept_attr(&mut self, cid: ConceptId, attr_key: RelationId, attr_val: ConceptId) {
        let key_vec = self
            .concepts
            .get(&attr_key)
            .map(|c| c.vec)
            .unwrap_or_else(|| Vec64::from_seed(attr_key, 1.0));
        let val_vec = self
            .concepts
            .get(&attr_val)
            .map(|c| c.vec)
            .unwrap_or_else(|| Vec64::from_seed(attr_val, 1.0));
        let bound = key_vec.hadamard(&val_vec);
        if let Some(c) = self.concepts.get_mut(&cid) {
            let inserted = c.attrs.entry(attr_key).or_default().insert(attr_val);
            if inserted {
                c.vec.add_scaled(&bound, 0.25);
                c.vec.add_scaled(&val_vec, 0.15);
                c.vec.normalize();
            }
        }
    }

    pub fn bind_relation_topology(&mut self, rel: RelationId, topo: RelTopology) {
        self.rel_classes.insert(rel, topo);
        let centroid = self.topology_centroids[topo as usize];
        let mut op = self
            .rel_operators
            .get(&rel)
            .copied()
            .unwrap_or_else(|| Vec64::from_seed(rel, 1.0));
        op.add_scaled(&centroid, 0.65);
        op.normalize();
        self.rel_operators.insert(rel, op);
    }

    /// Classify any relation purely in vector/operator space (`rel_classes` or max cosine with topology centroids).
    pub fn classify_relation(&self, rel: RelationId) -> RelTopology {
        if let Some(&t) = self.rel_classes.get(&rel) {
            return t;
        }
        let op = self
            .rel_operators
            .get(&rel)
            .copied()
            .unwrap_or_else(|| Vec64::from_seed(rel, 1.0));
        let mut best_idx = 3usize;
        let mut best_sim = f32::NEG_INFINITY;
        for (idx, centroid) in self.topology_centroids.iter().enumerate() {
            let sim = op.cosine(centroid);
            if sim > best_sim {
                best_sim = sim;
                best_idx = idx;
            }
        }
        RelTopology::from_index(best_idx)
    }

    /// Compute PAD affect impulse purely from numeric `concept.valence_prior` + unresolved noise ratio.
    pub fn compute_affect_impulse(&self, token_ids: &[ConceptId], noise_ratio: f32) -> AffectPAD {
        let mut val_sum = 0.0f32;
        let mut hits = 0usize;
        for &cid in token_ids {
            if let Some(c) = self.concepts.get(&cid) {
                if c.valence_prior.abs() > 1e-4 {
                    val_sum += c.valence_prior;
                    hits += 1;
                }
            }
        }
        let base_v = if hits > 0 { (val_sum / (hits as f32).sqrt()).clamp(-1.0, 1.0) } else { 0.0 };
        let v = (base_v - 0.80 * noise_ratio.clamp(0.0, 1.0)).clamp(-1.0, 1.0);
        let a = (0.25 + 0.15 * (hits as f32).min(3.0) * base_v.abs() + 0.50 * noise_ratio.clamp(0.0, 1.0)).clamp(0.0, 1.0);
        let d = (0.20 + 0.25 * base_v - 0.50 * noise_ratio).clamp(-1.0, 1.0);
        AffectPAD {
            valence: v,
            arousal: a,
            dominance: d,
        }
    }
    pub fn insert_edge(
        &mut self,
        src: ConceptId,
        rel: RelationId,
        dst: ConceptId,
        weight: f32,
        grounding: f32,
        ts_ms: u128,
    ) {
        let e = self
            .edges
            .entry((src, rel, dst))
            .or_insert(EdgeEntry {
                weight: 0.0,
                grounding,
                reinforcement: 0,
                last_ts_ms: ts_ms,
            });
        e.weight = e.weight.max(weight);
        e.grounding = e.grounding.max(grounding);
        e.reinforcement = e.reinforcement.saturating_add(1);
        e.last_ts_ms = e.last_ts_ms.max(ts_ms);

        // Update TransE relation operator m_r <- normalize(m_r + eta * (v_dst - v_src))
        if let (Some(vs), Some(vd)) = (
            self.concepts.get(&src).map(|c| c.vec),
            self.concepts.get(&dst).map(|c| c.vec),
        ) {
            let mut op = self
                .rel_operators
                .get(&rel)
                .copied()
                .unwrap_or_else(|| Vec64::from_seed(rel, 1.0));
            op.add_scaled(&vd, 0.25 * weight);
            op.add_scaled(&vs, -0.25 * weight);
            op.normalize();
            self.rel_operators.insert(rel, op);
        }
    }

    /// Rehydrate a snapshot edge deterministically without re-accumulating reinforcement or TransE shift.
    pub fn insert_edge_snapshot(
        &mut self,
        src: ConceptId,
        rel: RelationId,
        dst: ConceptId,
        weight: f32,
        grounding: f32,
        ts_ms: u128,
    ) {
        self.edges.entry((src, rel, dst)).or_insert(EdgeEntry {
            weight,
            grounding,
            reinforcement: 1,
            last_ts_ms: ts_ms,
        });
        if let (Some(vs), Some(vd)) = (
            self.concepts.get(&src).map(|c| c.vec),
            self.concepts.get(&dst).map(|c| c.vec),
        ) {
            let mut op = Vec64::from_seed(rel, 1.0);
            op.add_scaled(&vd, 0.25 * weight);
            op.add_scaled(&vs, -0.25 * weight);
            op.normalize();
            self.rel_operators.entry(rel).or_insert(op);
        }
    }

    /// TransE plausibility $\cos(\mathbf{v}_s + \mathbf{m}_r, \mathbf{v}_o) \in [-1, 1]$.
    pub fn transe_plausibility(&self, src: ConceptId, rel: RelationId, dst: ConceptId) -> f32 {
        let vs = self
            .concepts
            .get(&src)
            .map(|c| c.vec)
            .unwrap_or_else(|| Vec64::from_seed(src, 1.0));
        let vd = self
            .concepts
            .get(&dst)
            .map(|c| c.vec)
            .unwrap_or_else(|| Vec64::from_seed(dst, 1.0));
        let mr = self
            .rel_operators
            .get(&rel)
            .copied()
            .unwrap_or_else(|| Vec64::from_seed(rel, 1.0));
        vs.translate(&mr).cosine(&vd)
    }

    /// Prune decayed non-canonical edges below `min_weight`; canonical ontology edges (`grounding >= 0.99`) are preserved.
    pub fn apply_forgetting(&mut self, now_ts_ms: u128, base_half_life_ms: f32, min_weight: f32) -> usize {
        let before = self.edges.len();
        self.edges.retain(|_, entry| {
            if entry.grounding >= 0.99 {
                return true;
            }
            entry.effective_weight(now_ts_ms, base_half_life_ms) >= min_weight
        });
        before - self.edges.len()
    }

    pub fn edge_jaccard(
        a: &BTreeMap<(ConceptId, RelationId, ConceptId), f32>,
        b: &BTreeMap<(ConceptId, RelationId, ConceptId), f32>,
    ) -> f32 {
        if a.is_empty() && b.is_empty() {
            return 1.0;
        }
        if a.is_empty() || b.is_empty() {
            return 0.0;
        }
        let inter = a.keys().filter(|k| b.contains_key(*k)).count() as f32;
        let union = a.keys().chain(b.keys()).collect::<BTreeSet<_>>().len() as f32;
        if union == 0.0 {
            0.0
        } else {
            inter / union
        }
    }
}

/// Inverted posting index (`ConceptId -> weighted entity keys`) avoiding $O(N)$ linear candidate scans.
#[derive(Debug, Clone, Default)]
pub struct InvertedConceptIndex {
    postings: BTreeMap<ConceptId, BTreeMap<u64, f32>>,
}

impl InvertedConceptIndex {
    pub fn index_entity(&mut self, entity_key: u64, sparse: &BTreeMap<ConceptId, f32>) {
        // Remove prior postings for re-indexed entity
        for bucket in self.postings.values_mut() {
            bucket.remove(&entity_key);
        }
        for (&cid, &w) in sparse {
            self.postings.entry(cid).or_default().insert(entity_key, w);
        }
    }

    /// Return candidate entity IDs ordered by dot-product overlap with `query`.
    pub fn candidates(&self, query: &BTreeMap<ConceptId, f32>, top_k: usize) -> Vec<(u64, f32)> {
        let mut acc: BTreeMap<u64, f32> = BTreeMap::new();
        for (&cid, &qw) in query {
            if let Some(bucket) = self.postings.get(&cid) {
                for (&ek, &dw) in bucket {
                    *acc.entry(ek).or_insert(0.0) += qw * dw;
                }
            }
        }
        let mut ranked: Vec<(u64, f32)> = acc.into_iter().collect();
        ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        ranked.truncate(top_k);
        ranked
    }
}

/// Recorded sensorimotor efference copy (`action_id`, predicted state, observed outcome, prediction error).
#[derive(Debug, Clone, Copy)]
pub struct ActionEfferenceRecord {
    pub action_id: u64,
    pub target_id: u64,
    pub predicted_vec: Vec64,
    pub actual_vec: Vec64,
    pub error_l2: f32,
    pub surprise: f32,
    pub allowed: bool,
    pub ts_ms: u128,
}

/// Closed-loop agency & reality-boundary tracker measuring self-initiated expectation vs actual tool/world response.
#[derive(Debug, Clone, Default)]
pub struct SelfAgencyModel {
    pub history: Vec<ActionEfferenceRecord>,
    pub avg_efference_error: f32,
    pub vetoed_actions: usize,
}

impl SelfAgencyModel {
    pub fn record_efference(
        &mut self,
        action_id: u64,
        target_id: u64,
        predicted: Vec64,
        actual: Vec64,
        allowed: bool,
        ts_ms: u128,
    ) -> (f32, f32) {
        let error_l2 = if allowed { actual.distance_l2(&predicted) } else { 0.0 };
        let surprise = if allowed { (1.0 - actual.cosine(&predicted)).clamp(0.0, 2.0) } else { 1.0 };
        if !allowed {
            self.vetoed_actions += 1;
        } else {
            self.avg_efference_error = 0.75 * self.avg_efference_error + 0.25 * error_l2;
        }
        self.history.push(ActionEfferenceRecord {
            action_id,
            target_id,
            predicted_vec: predicted,
            actual_vec: actual,
            error_l2,
            surprise,
            allowed,
            ts_ms,
        });
        if self.history.len() > 512 {
            let drain = self.history.len() - 512;
            self.history.drain(..drain);
        }
        (error_l2, surprise)
    }
}
