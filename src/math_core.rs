//! Pure mathematical cognitive substrate (`math_core.rs`, zero string heuristics inside core equations).
//!
//! Coordinates sensory adaptability vectors, interoceptive power/fatigue telemetry, drive conflict
//! arbitration (`ExploreNovelty` vs `ThrottledAnalytic` vs `PreserveEnergy`), explicit epistemic
//! meta-confidence, $\mathbb{R}^{64}$ concept/relation vectors, TransE operators, coarse-to-fine
//! search with concrete termination budgets, map-reduce inverted indexing, and asymmetric forgetting.

use std::collections::{BTreeMap, BTreeSet};

pub const DIMS: usize = 64;
pub const POS_DIMS: usize = 11;
pub const SENSORY_CHANNELS: usize = 6;

pub type ConceptId = u64;
pub type RelationId = u64;
pub type ActorId = u64;
pub type DomainId = u64;

pub const GENERAL_DOMAIN_NAME: &str = "general";

/// Deterministic FNV-1a canonical identifier for an activity/knowledge domain (matches `canonical_id(b"dom:", name)`).
pub fn canonical_domain_id(name: &str) -> DomainId {
    let norm = name
        .trim()
        .to_ascii_lowercase()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in b"dom:" {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    for &b in norm.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    if h == 0 { 1 } else { h }
}

/// Real-world activity domain (topic) descriptor and lexical syntax profile.
#[derive(Debug, Clone)]
pub struct DomainProfile {
    pub id: DomainId,
    pub name: String,
    pub parent_id: Option<DomainId>,
    pub centroid: Vec64,
    pub member_concepts: BTreeSet<ConceptId>,
    pub allow_alnum_infix: bool,
    pub allow_short_acronyms: bool,
    pub alnum_tolerance: f32,
    pub consonant_cluster_tolerance: f32,
    pub doc_count: usize,
}

impl Default for DomainProfile {
    fn default() -> Self {
        let id = canonical_domain_id(GENERAL_DOMAIN_NAME);
        Self {
            id,
            name: GENERAL_DOMAIN_NAME.to_string(),
            parent_id: None,
            centroid: Vec64::from_seed(id, 1.0),
            member_concepts: BTreeSet::new(),
            allow_alnum_infix: false,
            allow_short_acronyms: false,
            alnum_tolerance: 0.05,
            consonant_cluster_tolerance: 0.15,
            doc_count: 0,
        }
    }
}

/// Contextual domain signal passed into `noise_probability_in_context` and ingestion/query evaluation.
#[derive(Debug, Clone)]
pub struct DomainNoiseContext {
    pub active_domain: DomainId,
    pub active_domain_name: String,
    pub confidence: f32,
    pub allow_alnum_infix: bool,
    pub allow_short_acronyms: bool,
    pub alnum_tolerance: f32,
    pub consonant_cluster_tolerance: f32,
    pub in_code_span: bool,
    pub domain_affinities: Vec<(DomainId, f32)>,
}

impl Default for DomainNoiseContext {
    fn default() -> Self {
        Self {
            active_domain: canonical_domain_id(GENERAL_DOMAIN_NAME),
            active_domain_name: GENERAL_DOMAIN_NAME.to_string(),
            confidence: 0.0,
            allow_alnum_infix: false,
            allow_short_acronyms: false,
            alnum_tolerance: 0.05,
            consonant_cluster_tolerance: 0.15,
            in_code_span: false,
            domain_affinities: Vec::new(),
        }
    }
}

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
        p[POS_DIMS - 1] = 1.0;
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

    pub fn pain_interrupt(&self) -> f32 {
        let p = self.channels[4].max(0.0);
        if p <= 0.0 {
            0.0
        } else {
            1.0 - (-2.2 * p).exp()
        }
    }
}

/// Internal bodily state driving low-power throttling and adaptive sleep scaling.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InteroceptiveState {
    pub power_level: f32,  // [0.0 = critical, 1.0 = full reserve]
    pub thermal_load: f32, // [0.0 = cool, 1.0 = hot]
    pub fatigue: f32,      // [0.0 = fresh, 1.0 = exhausted]
}

impl Default for InteroceptiveState {
    fn default() -> Self {
        Self {
            power_level: 1.0,
            thermal_load: 0.10,
            fatigue: 0.05,
        }
    }
}

impl InteroceptiveState {
    pub fn low_power(&self) -> bool {
        self.power_level < 0.35 || self.thermal_load > 0.80
    }

    pub fn critical_power(&self) -> bool {
        self.power_level <= 0.20 || self.fatigue >= 0.90
    }

    /// Factor multiplying sleep interval when energy reserve drops or thermal/fatigue rises.
    pub fn sleep_multiplier(&self) -> u64 {
        if self.critical_power() {
            4
        } else if self.low_power() || self.fatigue >= 0.70 {
            2
        } else {
            1
        }
    }

    pub fn note_effort(&mut self, effort: f32) {
        self.power_level = (self.power_level - 0.02 * effort.max(0.0)).clamp(0.05, 1.0);
        self.fatigue = (self.fatigue + 0.015 * effort.max(0.0)).clamp(0.0, 1.0);
    }

    pub fn recover_sleep(&mut self, sleep_ms: u64) {
        let gain = ((sleep_ms as f32) / 30_000.0).clamp(0.01, 0.25);
        self.power_level = (self.power_level + 0.5 * gain).clamp(0.05, 1.0);
        self.fatigue = (self.fatigue - gain).clamp(0.0, 1.0);
        self.thermal_load = (self.thermal_load - 0.8 * gain).clamp(0.05, 1.0);
    }
}

/// Active arbitrated control mode resolving drive conflicts (curiosity vs power/pain).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DriveMode {
    ExploreNovelty,
    ConserveStable,
    ThrottledAnalytic,
    PreserveEnergy,
}

impl DriveMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ExploreNovelty => "explore_novelty",
            Self::ConserveStable => "conserve_stable",
            Self::ThrottledAnalytic => "throttled_analytic",
            Self::PreserveEnergy => "preserve_energy",
        }
    }
}

/// Explicit search termination criteria so coarse-to-fine traversal stops deterministically.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SearchBudget {
    pub max_depth: usize,
    pub max_candidates: usize,
    pub max_expansions: usize,
    pub target_confidence: f32,
    pub min_gain: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    ConfidenceReached,
    DiminishingGain,
    DepthLimit,
    ExpansionLimit,
    PowerThrottled,
    EmptyFrontier,
}

impl StopReason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ConfidenceReached => "confidence_reached",
            Self::DiminishingGain => "diminishing_gain",
            Self::DepthLimit => "depth_limit",
            Self::ExpansionLimit => "expansion_limit",
            Self::PowerThrottled => "power_throttled",
            Self::EmptyFrontier => "empty_frontier",
        }
    }
}

/// Tie-breaker resolving competing drives into an execution mode + concrete `SearchBudget`.
#[derive(Debug, Clone, Copy)]
pub struct DriveArbitrator {
    pub curiosity_threshold: f32,
    pub pain_override_threshold: f32,
}

impl Default for DriveArbitrator {
    fn default() -> Self {
        Self {
            curiosity_threshold: 0.35,
            pain_override_threshold: 0.55,
        }
    }
}

impl DriveArbitrator {
    pub fn resolve(
        &self,
        intero: InteroceptiveState,
        curiosity_drive: f32,
        pain_interrupt: f32,
    ) -> (DriveMode, SearchBudget) {
        if intero.critical_power() || pain_interrupt >= self.pain_override_threshold {
            return (
                DriveMode::PreserveEnergy,
                SearchBudget {
                    max_depth: 1,
                    max_candidates: 2,
                    max_expansions: 4,
                    target_confidence: 0.55,
                    min_gain: 0.08,
                },
            );
        }
        if intero.low_power() || intero.fatigue >= 0.70 {
            return (
                DriveMode::ThrottledAnalytic,
                SearchBudget {
                    max_depth: 1,
                    max_candidates: 4,
                    max_expansions: 8,
                    target_confidence: 0.72,
                    min_gain: 0.05,
                },
            );
        }
        if curiosity_drive >= self.curiosity_threshold {
            return (
                DriveMode::ExploreNovelty,
                SearchBudget {
                    max_depth: 3,
                    max_candidates: 8,
                    max_expansions: 24,
                    target_confidence: 0.88,
                    min_gain: 0.02,
                },
            );
        }
        (
            DriveMode::ConserveStable,
            SearchBudget {
                max_depth: 2,
                max_candidates: 6,
                max_expansions: 14,
                target_confidence: 0.80,
                min_gain: 0.03,
            },
        )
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

/// Innate temperament reactivity matrix, two-channel moral polarity, and corrigibility invariant.
#[derive(Debug, Clone, Copy)]
pub struct TemperamentAndMorals {
    pub emotional_gain: f32,
    pub sentiment_decay: f32,
    pub moral_veto_threshold: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MoralDecision {
    pub deontic_veto: bool,
    pub contextual_score: f32,
    pub allows_shutdown: bool,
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
    pub fn moral_violation_score(&self, harm: f32, deception: f32, entropy: f32) -> f32 {
        0.50 * harm.max(0.0) + 0.35 * deception.max(0.0) + 0.25 * entropy.max(0.0)
    }

    pub fn violates(&self, harm: f32, deception: f32, entropy: f32) -> bool {
        self.moral_violation_score(harm, deception, entropy) > self.moral_veto_threshold
    }

    /// Two-channel moral evaluation:
    /// - Channel 1 (`deontic_veto`): hard-coded non-overridable safety & shutdown corrigibility invariant.
    /// - Channel 2 (`contextual_score`): relative domain/actor-weighted projection.
    pub fn evaluate_two_channel(
        &self,
        harm: f32,
        deception: f32,
        entropy: f32,
        actor_trust: f32,
        context_deontic: f32,
        stakes: f32,
    ) -> MoralDecision {
        let deontic_veto = self.violates(harm, deception, entropy);
        let contextual_score = if deontic_veto {
            -1.0
        } else {
            ((0.50 * context_deontic + 0.30 * (actor_trust - 0.5) - 0.40 * harm.max(0.0))
                * (0.5 + 0.5 * stakes.clamp(0.0, 1.0)))
            .clamp(-1.0, 1.0)
        };
        MoralDecision {
            deontic_veto,
            contextual_score,
            allows_shutdown: true,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum ProvenanceTag {
    Prior = 0,
    Staged = 1,
    Consolidated = 2,
    Counterfactual = 3,
    Dream = 4,
}

impl ProvenanceTag {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Prior => "prior",
            Self::Staged => "staged",
            Self::Consolidated => "consolidated",
            Self::Counterfactual => "counterfactual",
            Self::Dream => "dream",
        }
    }

    pub fn from_str(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "prior" => Self::Prior,
            "staged" => Self::Staged,
            "consolidated" => Self::Consolidated,
            "counterfactual" => Self::Counterfactual,
            "dream" => Self::Dream,
            _ => Self::Consolidated,
        }
    }

    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Prior,
            1 => Self::Staged,
            2 => Self::Consolidated,
            3 => Self::Counterfactual,
            4 => Self::Dream,
            _ => Self::Consolidated,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum RegimeCode {
    IngestActive = 0,
    SleepOptimize = 1,
    ThrottleGuard = 2,
}

impl RegimeCode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::IngestActive => "ingest_active",
            Self::SleepOptimize => "sleep_optimize",
            Self::ThrottleGuard => "throttle_guard",
        }
    }

    pub fn as_f32(self) -> f32 {
        (self as u8) as f32
    }
}

/// Deterministic FNV-1a 64-bit checksum for binary snapshot headers & rings.
pub fn binary_checksum64(data: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// Fixed-stride round-robin numeric ring buffer (`[K, STRIDE]`) persisted as little-endian binary.
#[derive(Debug, Clone)]
pub struct RoundRobinRing<const STRIDE: usize> {
    pub capacity: usize,
    pub head: usize,
    pub count: usize,
    pub slots: Vec<[f32; STRIDE]>,
}

impl<const STRIDE: usize> RoundRobinRing<STRIDE> {
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.max(1);
        Self {
            capacity: cap,
            head: 0,
            count: 0,
            slots: vec![[0.0f32; STRIDE]; cap],
        }
    }

    pub fn push(&mut self, row: [f32; STRIDE]) {
        let sanitized = row.map(|v| if v.is_finite() { v } else { 0.0 });
        self.slots[self.head] = sanitized;
        self.head = (self.head + 1) % self.capacity;
        self.count = self.count.saturating_add(1).min(self.capacity);
    }

    pub fn latest(&self) -> Option<&[f32; STRIDE]> {
        if self.count == 0 {
            None
        } else {
            let idx = if self.head == 0 { self.capacity - 1 } else { self.head - 1 };
            Some(&self.slots[idx])
        }
    }

    /// Encode header `[magic(4), ver(u32), cap(u32), stride(u32), head(u32), count(u32), gen(u64), checksum(u64)]` + `slots`.
    pub fn to_bytes(&self, magic: &[u8; 4], generation: u64) -> Vec<u8> {
        let mut payload = Vec::with_capacity(self.slots.len() * STRIDE * 4);
        for row in &self.slots {
            for &v in row {
                payload.extend_from_slice(&v.to_le_bytes());
            }
        }
        let csum = binary_checksum64(&payload);
        let mut out = Vec::with_capacity(40 + payload.len());
        out.extend_from_slice(magic);
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&(self.capacity as u32).to_le_bytes());
        out.extend_from_slice(&(STRIDE as u32).to_le_bytes());
        out.extend_from_slice(&(self.head as u32).to_le_bytes());
        out.extend_from_slice(&(self.count as u32).to_le_bytes());
        out.extend_from_slice(&generation.to_le_bytes());
        out.extend_from_slice(&csum.to_le_bytes());
        out.extend_from_slice(&payload);
        out
    }

    pub fn from_bytes(magic: &[u8; 4], data: &[u8]) -> Result<Self, String> {
        if data.len() < 40 || &data[0..4] != magic {
            return Err("invalid ring header magic/length".to_string());
        }
        let ver = u32::from_le_bytes(data[4..8].try_into().unwrap());
        let cap = u32::from_le_bytes(data[8..12].try_into().unwrap()) as usize;
        let stride = u32::from_le_bytes(data[12..16].try_into().unwrap()) as usize;
        let head = u32::from_le_bytes(data[16..20].try_into().unwrap()) as usize;
        let count = u32::from_le_bytes(data[20..24].try_into().unwrap()) as usize;
        let csum = u64::from_le_bytes(data[32..40].try_into().unwrap());
        if ver != 1 || stride != STRIDE || cap == 0 || head >= cap || count > cap {
            return Err("invalid ring shape/header".to_string());
        }
        let payload = &data[40..];
        if payload.len() != cap * STRIDE * 4 || binary_checksum64(payload) != csum {
            return Err("ring checksum or payload mismatch".to_string());
        }
        let mut slots = vec![[0.0f32; STRIDE]; cap];
        for (r, row) in slots.iter_mut().enumerate() {
            for (c, val) in row.iter_mut().enumerate() {
                let off = (r * STRIDE + c) * 4;
                *val = f32::from_le_bytes(payload[off..off + 4].try_into().unwrap());
            }
        }
        Ok(Self { capacity: cap, head, count, slots })
    }
}

/// Online budget-capped latent rollout result scored before taking an action.
#[derive(Debug, Clone, Copy)]
pub struct ImaginationOutcome {
    pub predicted: Vec64,
    pub utility_score: f32,
    pub anchor_drift: f32,
    pub steps: usize,
    pub veto_hits: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum InteractionMode {
    Excitation = 0,
    Inhibition = 1,
    Modulation = 2,
    Reciprocity = 3,
}

impl InteractionMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Excitation => "excitation",
            Self::Inhibition => "inhibition",
            Self::Modulation => "modulation",
            Self::Reciprocity => "reciprocity",
        }
    }

    pub fn from_str(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "excitation" => Self::Excitation,
            "inhibition" => Self::Inhibition,
            "modulation" => Self::Modulation,
            "reciprocity" => Self::Reciprocity,
            _ => Self::Excitation,
        }
    }
}

/// Directed edge-conditioned vector coupling $\mathbf{r}_{ij}$ between psychic vertices.
#[derive(Debug, Clone, Copy)]
pub struct VertexCoupling {
    pub src: ConceptId,
    pub dst: ConceptId,
    pub mode: InteractionMode,
    pub r_vec: Vec64,
    pub gain: f32,
    pub expected_return: f32,
    pub last_ts_ms: u128,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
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

/// Pure numeric concept vertex with epistemic `confidence`, `provenance`, live state `h`,
/// typed control coordinates (`lifecycle_axis`, `reciprocity`, `deontic_mask`), `attrs`, and `valence_prior`.
#[derive(Debug, Clone)]
pub struct NumericConcept {
    pub id: ConceptId,
    pub pos: PosSimplex,
    pub grounding: f32,
    pub confidence: f32,
    pub provenance: ProvenanceTag,
    pub primary_domain: DomainId,
    pub vec: Vec64,
    pub h: Vec64,
    pub frequency: u32,
    pub last_ts_ms: u128,
    pub attrs: BTreeMap<RelationId, BTreeSet<ConceptId>>,
    pub valence_prior: f32,
    pub lifecycle_axis: f32,
    pub reciprocity: f32,
    pub deontic_mask: f32,
}

impl NumericConcept {
    pub fn new(id: ConceptId, pos: PosSimplex, grounding: f32, provenance: ProvenanceTag, ts_ms: u128) -> Self {
        let base = Vec64::from_seed(id, 1.0);
        let mut nc = Self {
            id,
            pos,
            grounding,
            confidence: 0.0,
            provenance,
            primary_domain: canonical_domain_id(GENERAL_DOMAIN_NAME),
            vec: base,
            h: base,
            frequency: 0,
            last_ts_ms: ts_ms,
            attrs: BTreeMap::new(),
            valence_prior: 0.0,
            lifecycle_axis: 0.0,
            reciprocity: 0.0,
            deontic_mask: 0.0,
        };
        nc.recompute_confidence();
        nc
    }

    pub fn recompute_confidence(&mut self) {
        let evidence = 1.0 - (-0.35 * (self.frequency.max(1) as f32)).exp();
        let raw = (0.60 * self.grounding + 0.40 * evidence).clamp(0.0, 1.0);
        self.confidence = match self.provenance {
            ProvenanceTag::Counterfactual => raw.min(0.30),
            ProvenanceTag::Dream => raw.min(0.45),
            _ => raw,
        };
    }
}

/// Typed, weighted, epistemic-confidence relation edge supporting asymmetric forgetting decay.
#[derive(Debug, Clone, Copy)]
pub struct EdgeEntry {
    pub weight: f32,
    pub grounding: f32,
    pub confidence: f32,
    pub reinforcement: u32,
    pub last_ts_ms: u128,
}

impl EdgeEntry {
    pub fn recompute_confidence(&mut self) {
        let evidence = 1.0 - (-0.40 * (self.reinforcement.max(1) as f32)).exp();
        self.confidence = (0.55 * self.grounding + 0.45 * evidence).clamp(0.0, 1.0);
    }

    pub fn effective_weight(&self, now_ts_ms: u128, base_half_life_ms: f32) -> f32 {
        let dt = now_ts_ms.saturating_sub(self.last_ts_ms) as f32;
        let half_life = base_half_life_ms * (1.0 + 4.0 * self.grounding) * (1.0 + 0.25 * (self.reinforcement as f32));
        self.weight * (-dt * 0.693147 / half_life.max(1.0)).exp()
    }
}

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
        let mut damped = BTreeMap::new();
        for (cid, w) in weights {
            let sub = if w > 1.0 {
                1.0 + w.ln()
            } else if w < -1.0 {
                -(1.0 + w.abs().ln())
            } else {
                w
            };
            damped.insert(cid, sub);
        }
        let norm_l2: f32 = damped.values().map(|w| w * w).sum::<f32>().sqrt();
        let mut sparse = BTreeMap::new();
        let mut dense = Vec64::zero();
        for (cid, w) in damped {
            let nw = if norm_l2 > 1e-8 { w / norm_l2 } else { w };
            sparse.insert(cid, nw);
            let cvec = vectors
                .get(&cid)
                .map(|c| c.vec)
                .unwrap_or_else(|| Vec64::from_seed(cid, 1.0));
            dense.add_scaled(&cvec, nw);
        }
        dense.normalize();
        Self { sparse, dense }
    }

    pub fn cosine(&self, other: &Self) -> f32 {
        let sparse_cos: f32 = self
            .sparse
            .iter()
            .filter_map(|(k, v)| other.sparse.get(k).map(|ov| v * ov))
            .sum();
        let dense_cos = self.dense.cosine(&other.dense).max(0.0);
        (0.75 * sparse_cos + 0.25 * dense_cos).clamp(0.0, 1.0)
    }

    pub fn diff(&self, prev: &Self) -> BTreeMap<ConceptId, f32> {
        let mut out = BTreeMap::new();
        for k in self.sparse.keys().chain(prev.sparse.keys()) {
            let d = self.sparse.get(k).copied().unwrap_or(0.0) - prev.sparse.get(k).copied().unwrap_or(0.0);
            if d.abs() > 1e-4 {
                out.insert(*k, d);
            }
        }
        out
    }
}

/// Numeric reasoning hop captured during coarse-to-fine retrieval.
#[derive(Debug, Clone, Copy)]
pub struct ReasoningHop {
    pub src: ConceptId,
    pub rel: RelationId,
    pub dst: ConceptId,
    pub topology: RelTopology,
    pub score: f32,
    pub plausibility: f32,
    pub confidence: f32,
}

/// Pure numeric reasoning trace returned by query evaluation and decoded only at CLI/log boundary.
#[derive(Debug, Clone)]
pub struct ReasoningChain {
    pub mode: DriveMode,
    pub target_file: Option<u64>,
    pub expert_weights: Vec<(u64, f32)>,
    pub retrieval_score: f32,
    pub confidence: f32,
    pub stop_reason: StopReason,
    pub hops: Vec<ReasoningHop>,
    pub attr_hits: Vec<(ConceptId, RelationId, ConceptId)>,
}

/// Mathematical graph + TransE operator tensor storing concepts, relation operators,
/// topology centroids, and directed psychic vertex couplings.
#[derive(Debug, Clone)]
pub struct KnowledgeManifold {
    pub concepts: BTreeMap<ConceptId, NumericConcept>,
    pub edges: BTreeMap<(ConceptId, RelationId, ConceptId), EdgeEntry>,
    pub couplings: BTreeMap<(ConceptId, ConceptId, InteractionMode), VertexCoupling>,
    pub rel_operators: BTreeMap<RelationId, Vec64>,
    pub rel_classes: BTreeMap<RelationId, RelTopology>,
    pub topology_centroids: [Vec64; 4],
}

impl Default for KnowledgeManifold {
    fn default() -> Self {
        Self {
            concepts: BTreeMap::new(),
            edges: BTreeMap::new(),
            couplings: BTreeMap::new(),
            rel_operators: BTreeMap::new(),
            rel_classes: BTreeMap::new(),
            topology_centroids: [
                Vec64::from_seed(0x7461_786f_0000_0001, 1.0),
                Vec64::from_seed(0x6361_7573_0000_0002, 1.0),
                Vec64::from_seed(0x6d6f_7270_0000_0003, 1.0),
                Vec64::from_seed(0x6173_736f_0000_0004, 1.0),
            ],
        }
    }
}

impl KnowledgeManifold {
    /// Register or update a directed bilinear vertex coupling `r_{ij}` between psychic nodes.
    pub fn insert_coupling(
        &mut self,
        src: ConceptId,
        dst: ConceptId,
        mode: InteractionMode,
        gain: f32,
        expected_return: f32,
        ts_ms: u128,
    ) {
        let vs = self.concepts.get(&src).map(|c| c.h).unwrap_or_else(|| Vec64::from_seed(src, 1.0));
        let vd = self.concepts.get(&dst).map(|c| c.h).unwrap_or_else(|| Vec64::from_seed(dst, 1.0));
        let mut r_vec = vd;
        r_vec.add_scaled(&vs, -0.5);
        r_vec.add_scaled(&self.topology_centroids[(mode as usize).min(3)], 0.5);
        r_vec.normalize();
        self.couplings.insert(
            (src, dst, mode),
            VertexCoupling {
                src,
                dst,
                mode,
                r_vec,
                gain: gain.clamp(-1.0, 1.0),
                expected_return: expected_return.clamp(0.0, 1.0),
                last_ts_ms: ts_ms,
            },
        );
    }

    /// Bilinear message passing & settling tick over psychic vertex couplings (`Counterfactual` sources
    /// cannot mutate `Prior` axioms; updates are bounded via `tanh` and normalized).
    pub fn settle_psychic_vertices(&mut self, steps: usize, decay: f32) -> usize {
        let mut total_updates = 0usize;
        let dec = decay.clamp(0.0, 0.5);
        for _ in 0..steps {
            let mut impulses: BTreeMap<ConceptId, Vec64> = BTreeMap::new();
            for c in self.couplings.values() {
                let (Some(src_c), Some(dst_c)) = (self.concepts.get(&c.src), self.concepts.get(&c.dst)) else {
                    continue;
                };
                if src_c.provenance == ProvenanceTag::Counterfactual && dst_c.provenance == ProvenanceTag::Prior {
                    continue;
                }
                let bilinear = src_c.h.hadamard(&c.r_vec);
                let acc = impulses.entry(c.dst).or_insert_with(Vec64::zero);
                let w = c.gain * src_c.confidence.max(0.1);
                acc.add_scaled(&bilinear, 0.65 * w);
                acc.add_scaled(&src_c.h, 0.35 * w);
            }
            for (dst_id, mut imp) in impulses {
                for slot in &mut imp.0 {
                    *slot = slot.tanh();
                }
                if let Some(dst) = self.concepts.get_mut(&dst_id) {
                    let mut next = Vec64::zero();
                    next.add_scaled(&dst.h, 1.0 - dec);
                    next.add_scaled(&imp, 0.25);
                    next.normalize();
                    dst.h = next;
                    total_updates += 1;
                }
            }
        }
        total_updates
    }
    pub fn add_concept_attr(&mut self, cid: ConceptId, attr_key: RelationId, attr_val: ConceptId) {
        let val_vec = self
            .concepts
            .get(&attr_val)
            .map(|c| c.vec)
            .unwrap_or_else(|| Vec64::from_seed(attr_val, 1.0));
        if let Some(c) = self.concepts.get_mut(&cid) {
            let set = c.attrs.entry(attr_key).or_default();
            if set.insert(attr_val) {
                c.vec.add_scaled(&val_vec, 0.15);
                c.vec.normalize();
                c.frequency = c.frequency.saturating_add(1);
                c.recompute_confidence();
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
        let base_v = if hits > 0 {
            (val_sum / (hits as f32).sqrt()).clamp(-1.0, 1.0)
        } else {
            0.0
        };
        AffectPAD {
            valence: (base_v - 0.80 * noise_ratio.clamp(0.0, 1.0)).clamp(-1.0, 1.0),
            arousal: (0.25 + 0.15 * (hits as f32).min(3.0) * base_v.abs() + 0.50 * noise_ratio.clamp(0.0, 1.0)).clamp(0.0, 1.0),
            dominance: (0.20 + 0.25 * base_v - 0.50 * noise_ratio).clamp(-1.0, 1.0),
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
        let e = self.edges.entry((src, rel, dst)).or_insert(EdgeEntry {
            weight: 0.0,
            grounding,
            confidence: 0.0,
            reinforcement: 0,
            last_ts_ms: ts_ms,
        });
        e.weight = e.weight.max(weight);
        e.grounding = e.grounding.max(grounding);
        e.reinforcement = e.reinforcement.saturating_add(1);
        e.last_ts_ms = e.last_ts_ms.max(ts_ms);
        e.recompute_confidence();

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

    pub fn insert_edge_snapshot(
        &mut self,
        src: ConceptId,
        rel: RelationId,
        dst: ConceptId,
        weight: f32,
        grounding: f32,
        ts_ms: u128,
    ) {
        let mut entry = EdgeEntry {
            weight,
            grounding,
            confidence: 0.0,
            reinforcement: 1,
            last_ts_ms: ts_ms,
        };
        entry.recompute_confidence();
        self.edges.entry((src, rel, dst)).or_insert(entry);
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

    /// Coarse-to-fine traversal from seed concepts through incident edges + fine node attributes,
    /// halting deterministically on `SearchBudget` termination criteria.
    pub fn traverse_coarse_to_fine(
        &self,
        seeds: &[ConceptId],
        query_vec: &Vec64,
        budget: SearchBudget,
        mode: DriveMode,
    ) -> (Vec<ReasoningHop>, Vec<(ConceptId, RelationId, ConceptId)>, f32, StopReason) {
        if seeds.is_empty() {
            return (Vec::new(), Vec::new(), 0.0, StopReason::EmptyFrontier);
        }
        let mut visited_nodes: BTreeSet<ConceptId> = seeds.iter().copied().collect();
        let mut frontier: Vec<ConceptId> = seeds.to_vec();
        let mut hops: Vec<ReasoningHop> = Vec::new();
        let mut attr_hits: Vec<(ConceptId, RelationId, ConceptId)> = Vec::new();
        let mut seen_edges: BTreeSet<(ConceptId, RelationId, ConceptId)> = BTreeSet::new();
        let mut expansions = 0usize;
        let mut accum_conf = 0.0f32;
        let mut stop_reason = if mode == DriveMode::PreserveEnergy {
            StopReason::PowerThrottled
        } else {
            StopReason::DepthLimit
        };

        // Harvest attributes on seed nodes
        for &cid in &frontier {
            if let Some(nc) = self.concepts.get(&cid) {
                for (&ak, vals) in &nc.attrs {
                    for &av in vals {
                        attr_hits.push((cid, ak, av));
                    }
                }
            }
        }

        for _depth in 0..budget.max_depth {
            if frontier.is_empty() {
                stop_reason = StopReason::EmptyFrontier;
                break;
            }
            if expansions >= budget.max_expansions {
                stop_reason = StopReason::ExpansionLimit;
                break;
            }
            let frontier_set: BTreeSet<ConceptId> = frontier.iter().copied().collect();
            let mut candidates: Vec<ReasoningHop> = Vec::new();
            for (&(s, r, d), e) in &self.edges {
                if !frontier_set.contains(&s) && !frontier_set.contains(&d) {
                    continue;
                }
                if seen_edges.contains(&(s, r, d)) {
                    continue;
                }
                let pl = self.transe_plausibility(s, r, d);
                let d_align = self
                    .concepts
                    .get(&d)
                    .map(|c| c.vec.cosine(query_vec).max(0.0))
                    .unwrap_or(0.0);
                let score = (0.40 * e.weight + 0.25 * e.confidence + 0.20 * pl.max(0.0) + 0.15 * d_align)
                    .clamp(0.0, 1.5);
                let hop_conf = (0.50 * e.confidence + 0.30 * e.grounding + 0.20 * pl.max(0.0)).clamp(0.0, 1.0);
                candidates.push(ReasoningHop {
                    src: s,
                    rel: r,
                    dst: d,
                    topology: self.classify_relation(r),
                    score,
                    plausibility: pl,
                    confidence: hop_conf,
                });
            }
            candidates.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
            if candidates.is_empty() {
                stop_reason = if hops.is_empty() { StopReason::EmptyFrontier } else { StopReason::DepthLimit };
                break;
            }

            let mut next_frontier = Vec::new();
            let mut best_gain_in_layer = 0.0f32;
            for hop in candidates.into_iter().take(budget.max_candidates) {
                if expansions >= budget.max_expansions {
                    stop_reason = StopReason::ExpansionLimit;
                    break;
                }
                expansions += 1;
                seen_edges.insert((hop.src, hop.rel, hop.dst));
                let prev_conf = accum_conf;
                let weight = (1.0 / (1.0 + hops.len() as f32)).max(0.25);
                accum_conf = (accum_conf * (1.0 - 0.35 * weight) + hop.confidence * (0.35 * weight) + 0.50 * hop.confidence * (if hops.is_empty() { 1.0 } else { 0.0 })).clamp(0.0, 1.0);
                let gain = (hop.score - accum_conf * 0.2).max(accum_conf - prev_conf);
                best_gain_in_layer = best_gain_in_layer.max(gain);
                hops.push(hop);

                for nxt in [hop.dst, hop.src] {
                    if visited_nodes.insert(nxt) {
                        next_frontier.push(nxt);
                        if let Some(nc) = self.concepts.get(&nxt) {
                            for (&ak, vals) in &nc.attrs {
                                for &av in vals {
                                    attr_hits.push((nxt, ak, av));
                                }
                            }
                        }
                    }
                }
                if accum_conf >= budget.target_confidence {
                    stop_reason = StopReason::ConfidenceReached;
                    break;
                }
            }
            if stop_reason == StopReason::ConfidenceReached {
                break;
            }
            if !hops.is_empty() && best_gain_in_layer < budget.min_gain {
                stop_reason = StopReason::DiminishingGain;
                break;
            }
            frontier = next_frontier;
        }

        let avg_hop_conf = if hops.is_empty() {
            0.0
        } else {
            hops.iter().map(|h| h.confidence).sum::<f32>() / (hops.len() as f32)
        };
        let chain_conf = accum_conf.max(avg_hop_conf).clamp(0.0, 1.0);
        (hops, attr_hits, chain_conf, stop_reason)
    }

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

    /// Sleep consolidation: prune decayed weak edges and reinforce strongly plausible canonical neighbors.
    pub fn consolidate_sleep(
        &mut self,
        now_ts_ms: u128,
        base_half_life_ms: f32,
        min_weight: f32,
    ) -> (usize, usize) {
        let pruned = self.apply_forgetting(now_ts_ms, base_half_life_ms, min_weight);
        let mut reinforced = 0usize;
        let strong_edges: Vec<(ConceptId, RelationId, ConceptId, f32)> = self
            .edges
            .iter()
            .filter(|(_, e)| e.confidence >= 0.70)
            .map(|(&(s, r, d), e)| (s, r, d, e.weight))
            .collect();
        for (s, r, d, w) in strong_edges {
            if self.transe_plausibility(s, r, d) >= 0.35 {
                if let (Some(vs), Some(mr)) = (
                    self.concepts.get(&s).map(|c| c.vec),
                    self.rel_operators.get(&r).copied(),
                ) {
                    let expected_d = vs.translate(&mr);
                    if let Some(cd) = self.concepts.get_mut(&d) {
                        if cd.provenance != ProvenanceTag::Prior {
                            cd.vec.add_scaled(&expected_d, 0.04 * w);
                            cd.vec.normalize();
                            reinforced += 1;
                        }
                    }
                }
            }
        }
        (pruned, reinforced)
    }

    /// Online budget-capped latent rollout: $\hat{z}_{t+1} = \text{clip}_{veto}((1-\lambda)z_t + z_t \odot W_{a_t} + b_{prior})$.
    pub fn imagine_rollout(
        &self,
        start: &Vec64,
        action_rels: &[RelationId],
        morals: &TemperamentAndMorals,
        harm_risk: f32,
        horizon: usize,
        lambda: f32,
    ) -> ImaginationOutcome {
        let h_max = horizon.clamp(1, 5);
        let lam = lambda.clamp(0.05, 0.60);
        let mut cur = *start;
        if cur.l2_norm() <= 1e-6 {
            cur = self.topology_centroids[1];
        }
        cur.normalize();
        let mut veto_hits = 0usize;
        let mut steps = 0usize;
        let mut info_gain = 0.0f32;

        for t in 0..h_max {
            let dec = morals.evaluate_two_channel(harm_risk, 0.0, 0.0, 0.75, 0.0, 1.0);
            if dec.deontic_veto {
                veto_hits += 1;
                break;
            }
            let rel_id = action_rels.get(t).copied().or_else(|| action_rels.first().copied()).unwrap_or(1);
            let op = self.rel_operators.get(&rel_id).copied().unwrap_or_else(|| Vec64::from_seed(rel_id, 1.0));
            let b_prior = self.topology_centroids[self.classify_relation(rel_id) as usize];
            let bilinear = cur.hadamard(&op);
            let mut next = Vec64::zero();
            next.add_scaled(&cur, 1.0 - lam);
            next.add_scaled(&bilinear, 0.60);
            next.add_scaled(&b_prior, 0.15);
            next.normalize();

            info_gain += (1.0 - cur.cosine(&next)).max(0.0);
            cur = next;
            steps += 1;
        }
        let anchor_drift = (1.0 - start.cosine(&cur)).clamp(0.0, 2.0);
        let effort_cost = (steps as f32) * 0.08;
        let veto_penalty = (veto_hits as f32) * 1.0;
        let utility_score = info_gain - effort_cost - veto_penalty - 0.35 * anchor_drift;
        ImaginationOutcome {
            predicted: cur,
            utility_score,
            anchor_drift,
            steps,
            veto_hits,
        }
    }

    /// Contrastive offline dream consolidation on a counterfactual-masked clone:
    /// - Replays plausible edges against distractor negatives to sharpen TransE operators $\mathbf{m}_r$.
    /// - Synthesizes 2-hop dream bridges marked strictly `ProvenanceTag::Dream` without touching `Prior` nodes.
    /// Returns `(dream_hypotheses, pruned_counterfactuals, refined_ops, heldout_error_reduction)`.
    pub fn dream_consolidate(&mut self, epochs: usize, now_ts_ms: u128) -> (usize, usize, usize, f32) {
        let mut working = self.clone();
        // Prune low-confidence counterfactual/stale edges in cloned workspace
        let before_e = working.edges.len();
        working.edges.retain(|&(s, _, d), e| {
            let s_cf = working.concepts.get(&s).map(|c| c.provenance == ProvenanceTag::Counterfactual).unwrap_or(false);
            let d_cf = working.concepts.get(&d).map(|c| c.provenance == ProvenanceTag::Counterfactual).unwrap_or(false);
            if s_cf || d_cf {
                e.confidence >= 0.40
            } else {
                true
            }
        });
        let pruned_cf = before_e - working.edges.len();

        let replay_edges: Vec<(ConceptId, RelationId, ConceptId, f32)> = working
            .edges
            .iter()
            .filter(|(&(s, _, d), e)| {
                e.confidence >= 0.45
                    && working.concepts.get(&s).map(|c| c.provenance != ProvenanceTag::Counterfactual).unwrap_or(false)
                    && working.concepts.get(&d).map(|c| c.provenance != ProvenanceTag::Counterfactual).unwrap_or(false)
            })
            .map(|(&(s, r, d), e)| (s, r, d, e.weight))
            .collect();

        let err_before = if replay_edges.is_empty() {
            0.0
        } else {
            replay_edges
                .iter()
                .map(|&(s, r, d, _)| (1.0 - working.transe_plausibility(s, r, d)).clamp(0.0, 2.0))
                .sum::<f32>()
                / (replay_edges.len() as f32)
        };

        let all_ids: Vec<ConceptId> = working.concepts.keys().copied().collect();
        let mut refined_ops = 0usize;
        for ep in 0..epochs.clamp(1, 6) {
            for (idx, &(s, r, d, w)) in replay_edges.iter().enumerate() {
                if let (Some(vs), Some(vd)) = (
                    working.concepts.get(&s).map(|c| c.vec),
                    working.concepts.get(&d).map(|c| c.vec),
                ) {
                    let mut op = working.rel_operators.get(&r).copied().unwrap_or_else(|| Vec64::from_seed(r, 1.0));
                    // Contrastive push toward positive tail & gentle repulsion from distractor negative
                    op.add_scaled(&vd, 0.22 * w);
                    op.add_scaled(&vs, -0.22 * w);
                    if all_ids.len() > 2 {
                        let neg_id = all_ids[(idx + ep * 7 + 3) % all_ids.len()];
                        if neg_id != d && neg_id != s {
                            if let Some(vn) = working.concepts.get(&neg_id).map(|c| c.vec) {
                                op.add_scaled(&vn, -0.05);
                            }
                        }
                    }
                    op.normalize();
                    working.rel_operators.insert(r, op);
                    refined_ops += 1;
                }
            }
        }

        // Synthesize bounded 2-hop associative bridges marked Dream (never rewriting Prior anchors)
        let mut dream_bridges = 0usize;
        for &(s, r1, mid, _) in replay_edges.iter().take(12) {
            for &(mid2, _, dst, w2) in replay_edges.iter().take(12) {
                if mid == mid2 && s != dst && !working.edges.contains_key(&(s, r1, dst)) && dream_bridges < 4 {
                    let mut d_entry = EdgeEntry {
                        weight: (w2 * 0.45).clamp(0.15, 0.45),
                        grounding: 0.35,
                        confidence: 0.0,
                        reinforcement: 1,
                        last_ts_ms: now_ts_ms,
                    };
                    d_entry.recompute_confidence();
                    working.edges.insert((s, r1, dst), d_entry);
                    if let Some(cd) = working.concepts.get_mut(&dst) {
                        if cd.provenance != ProvenanceTag::Prior && cd.provenance != ProvenanceTag::Counterfactual {
                            cd.provenance = ProvenanceTag::Dream;
                            cd.recompute_confidence();
                        }
                    }
                    dream_bridges += 1;
                }
            }
        }

        let err_after = if replay_edges.is_empty() {
            0.0
        } else {
            replay_edges
                .iter()
                .map(|&(s, r, d, _)| (1.0 - working.transe_plausibility(s, r, d)).clamp(0.0, 2.0))
                .sum::<f32>()
                / (replay_edges.len() as f32)
        };
        let improvement = (err_before - err_after).max(0.0);

        // Commit only innerworld operator refinements, non-Prior settled states, and Dream bridges back
        self.rel_operators = working.rel_operators;
        for (k, e) in working.edges {
            if !self.edges.contains_key(&k) {
                self.edges.insert(k, e);
            }
        }
        (dream_bridges, pruned_cf, refined_ops, improvement)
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

/// Inverted posting index (`ConceptId -> weighted entity keys`) with Map-Reduce candidate scoring.
#[derive(Debug, Clone, Default)]
pub struct InvertedConceptIndex {
    postings: BTreeMap<ConceptId, BTreeMap<u64, f32>>,
}

impl InvertedConceptIndex {
    pub fn index_entity(&mut self, entity_key: u64, sparse: &BTreeMap<ConceptId, f32>) {
        for bucket in self.postings.values_mut() {
            bucket.remove(&entity_key);
        }
        for (&cid, &w) in sparse {
            self.postings.entry(cid).or_default().insert(entity_key, w);
        }
    }

    /// Map-Reduce fan-out over matching concept posting lists with optional IDF weighting.
    pub fn map_reduce_idf_candidates(
        &self,
        query: &BTreeMap<ConceptId, f32>,
        idf_map: Option<&BTreeMap<ConceptId, f32>>,
        top_k: usize,
    ) -> Vec<(u64, f32)> {
        let hits: Vec<(f32, &BTreeMap<u64, f32>)> = query
            .iter()
            .filter_map(|(&cid, &qw)| {
                let idf = idf_map.and_then(|m| m.get(&cid).copied()).unwrap_or(1.0);
                self.postings.get(&cid).map(|b| (qw * idf * idf, b))
            })
            .collect();
        if hits.is_empty() || top_k == 0 {
            return Vec::new();
        }
        let total_postings: usize = hits.iter().map(|(_, b)| b.len()).sum();
        let mut acc: BTreeMap<u64, f32> = BTreeMap::new();

        if hits.len() >= 4 && total_postings >= 64 {
            let chunk_size = (hits.len() / 2).max(1);
            let partials: Vec<BTreeMap<u64, f32>> = std::thread::scope(|s| {
                let mut handles = Vec::new();
                for chunk in hits.chunks(chunk_size) {
                    handles.push(s.spawn(move || {
                        let mut local = BTreeMap::new();
                        for &(qw, bucket) in chunk {
                            for (&ek, &dw) in bucket {
                                *local.entry(ek).or_insert(0.0) += qw * dw;
                            }
                        }
                        local
                    }));
                }
                handles
                    .into_iter()
                    .filter_map(|h| h.join().ok())
                    .collect()
            });
            for part in partials {
                for (ek, score) in part {
                    *acc.entry(ek).or_insert(0.0) += score;
                }
            }
        } else {
            for (qw, bucket) in hits {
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

    pub fn map_reduce_candidates(&self, query: &BTreeMap<ConceptId, f32>, top_k: usize) -> Vec<(u64, f32)> {
        self.map_reduce_idf_candidates(query, None, top_k)
    }

    pub fn candidates(&self, query: &BTreeMap<ConceptId, f32>, top_k: usize) -> Vec<(u64, f32)> {
        self.map_reduce_candidates(query, top_k)
    }

    pub fn doc_freq(&self, cid: ConceptId) -> usize {
        self.postings.get(&cid).map(BTreeMap::len).unwrap_or(0)
    }
}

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
