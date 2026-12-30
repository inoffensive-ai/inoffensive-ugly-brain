//! Closed-loop mathematical cognitive core (`EuglenaBrain`) integrating:
//! - Pure numeric concept/relation manifold + TransE operators + asymmetric forgetting (`math_model`)
//! - Predictive coding error, PAD affect, temperament/moral veto, and effort efficiency
//! - Outer language <-> ID codec (`codec`), DNA morpheme algebra (`adn`), quarantined `staging`,
//!   crash-safe atomic persistence (`persistence`), `inotify` sensors (`sensor`), and workspace tools (`tools`).

use crate::adn::{canonical_concept_id, canonical_id, normalize_surface, AdnRules, PartOfSpeech};
use crate::codec::{
    extract_inline_attrs, infer_pos_fallback, is_stopword, lex_words, noise_probability, split_clauses,
    EncodedClause, EncodedToken, SurfaceCodec,
};
use crate::graph_export::StructuredGraphFiles;
use crate::math_model::{
    ActorId, AffectPAD, ConceptId, HybridStateVector, InvertedConceptIndex, KnowledgeManifold,
    NumericConcept, PredictiveObserver, RelTopology, RelationId, SelfAgencyModel,
    TemperamentAndMorals, Vec64,
};
use crate::persistence::{
    append_line_sync, atomic_write, export_tsv_to_sqlite, now_ms, sanitize_tsv_field, sha256_hex,
};
use crate::sensor::{install_signal_handlers, is_ignored_path, AdaptiveSleeper, InotifyWatcher, STOP_REQUESTED};
use crate::staging::{ActorProfile, StagingMemory};
use crate::tools::{FileInterpreter, FileMimeTool, ToolRegistry};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, RwLock};
use std::thread;
use std::time::Duration;

/// Epistemic grounding scalars.
pub const GROUND_CANONICAL: f32 = 1.0;
pub const GROUND_COMPOSED: f32 = 0.85;
pub const GROUND_INFERRED: f32 = 0.55;
pub const GROUND_NOISE: f32 = 0.05;

/// Numeric kind codes for internal mathematical thought events (decoded only at TSV boundary).
pub mod thought_code {
    pub const ADN_COMPOSE: u16 = 1;
    pub const ADN_BLOCK: u16 = 2;
    pub const UNKNOWN_INFERRED: u16 = 3;
    pub const NOISE_QUARANTINE: u16 = 4;
    pub const WORLD_LOADED: u16 = 5;
    pub const FILE_ADDED: u16 = 6;
    pub const FILE_DELTA: u16 = 7;
    pub const INTERACTION_STAGED: u16 = 8;
    pub const STAGING_PROMOTED: u16 = 9;
    pub const ACTOR_QUARANTINED: u16 = 10;
    pub const ACTOR_ROLLED_BACK: u16 = 11;
    pub const SEMANTIC_HARMONY: u16 = 12;
    pub const SEMANTIC_DIVERGENCE: u16 = 13;
    pub const REFLECTION_CYCLE: u16 = 14;
    pub const SNAPSHOT_LOADED: u16 = 15;
    pub const TOOL_OBSERVATION: u16 = 16;
    pub const EFFERENCE_MISMATCH: u16 = 17;
    pub const MORAL_VETO: u16 = 18;
    pub const IDENTITY_CONFLICT: u16 = 19;

    pub fn label(code: u16) -> &'static str {
        match code {
            ADN_COMPOSE => "adn_compose",
            ADN_BLOCK => "adn_block",
            UNKNOWN_INFERRED => "unknown_word_inferred",
            NOISE_QUARANTINE => "noise_quarantine",
            WORLD_LOADED => "outsideworld_loaded",
            FILE_ADDED => "file_ingested",
            FILE_DELTA => "file_delta",
            INTERACTION_STAGED => "interaction_staged",
            STAGING_PROMOTED => "staging_promoted",
            ACTOR_QUARANTINED => "actor_quarantined",
            ACTOR_ROLLED_BACK => "actor_rolled_back",
            SEMANTIC_HARMONY => "semantic_harmony",
            SEMANTIC_DIVERGENCE => "semantic_divergence",
            REFLECTION_CYCLE => "self_analysis_cycle",
            SNAPSHOT_LOADED => "snapshot_loaded",
            TOOL_OBSERVATION => "tool_observation",
            EFFERENCE_MISMATCH => "efference_mismatch",
            MORAL_VETO => "moral_veto",
            IDENTITY_CONFLICT => "identity_conflict",
            _ => "event",
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ThoughtMetric {
    pub ts_ms: u128,
    pub kind_code: u16,
    pub confidence: f32,
    pub target_id: u64,
    pub aux_id: u64,
    pub metric_a: f32,
    pub metric_b: f32,
}

#[derive(Debug, Clone)]
pub struct ImpressionMetric {
    pub ts_ms: u128,
    pub target_id: u64,
    pub is_actor: bool,
    pub concept_count: usize,
    pub edge_count: usize,
    pub surprise: f32,
    pub density: f32,
    pub hub_ids: Vec<ConceptId>,
}

#[derive(Debug, Clone)]
pub struct FileDelta {
    pub revision: u32,
    pub ts_ms: u128,
    pub sha256: String,
    pub added_clauses: Vec<Vec<ConceptId>>,
    pub removed_clauses: Vec<Vec<ConceptId>>,
    pub added_edges: Vec<(ConceptId, RelationId, ConceptId)>,
    pub removed_edges: Vec<(ConceptId, RelationId, ConceptId)>,
    pub vector_delta: BTreeMap<ConceptId, f32>,
}

#[derive(Debug, Clone)]
pub struct FileKnowledge {
    pub file_id: u64,
    pub path: String,
    pub interpreter: FileInterpreter,
    pub latest_sha256: String,
    pub clause_seqs: Vec<Vec<ConceptId>>,
    pub encoded_clauses: Vec<EncodedClause>,
    pub blob: HybridStateVector,
    pub edges_weight: BTreeMap<(ConceptId, RelationId, ConceptId), f32>,
    pub deltas: Vec<FileDelta>,
    pub surprise: f32,
    pub efficiency: f32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IngestOutcome {
    Added { revision: u32, concepts: usize, edges: usize },
    DeltaStored { revision: u32, added_clauses: usize, removed_clauses: usize, delta_concepts: usize },
    UnchangedDuplicate,
    SkippedBinary(String),
}

#[derive(Debug, Clone)]
pub struct InteractionRecord {
    pub ts_ms: u128,
    pub actor_id: ActorId,
    pub question: String,
    pub answer: String,
    pub concept_ids: Vec<ConceptId>,
    pub query_blob: HybridStateVector,
    pub score: f32,
}

/// Pre-rendered TSV buffers stamped with monotonic `epoch` so off-lock `write_atomic`
/// never lets a stalled older snapshot overwrite a newer flush.
#[derive(Debug, Clone)]
pub struct StateRenderBuffers {
    pub epoch: u64,
    pub dictionary_state: String,
    pub thoughts: String,
    pub impressions: String,
    pub sentiments: String,
    pub interlocutors: String,
    pub staging: String,
    pub graphs: StructuredGraphFiles,
}

impl StateRenderBuffers {
    pub fn write_atomic(&self, workspace_root: &Path) -> Result<(), String> {
        let iw = workspace_root.join("innerworld");
        atomic_write(&iw.join("dictionary_state.tsv"), self.dictionary_state.as_bytes())?;
        atomic_write(&iw.join("thoughts.tsv"), self.thoughts.as_bytes())?;
        atomic_write(&iw.join("impressions.tsv"), self.impressions.as_bytes())?;
        atomic_write(&iw.join("sentiments.tsv"), self.sentiments.as_bytes())?;
        atomic_write(&iw.join("interlocutors.tsv"), self.interlocutors.as_bytes())?;
        atomic_write(&iw.join("staging.tsv"), self.staging.as_bytes())?;
        self.graphs.write_atomic(workspace_root)
    }

    /// Epoch-ordered off-lock flush: skips stale renders whose `epoch <= last_written_epoch`.
    pub fn write_atomic_ordered(&self, workspace_root: &Path, gate: &Mutex<u64>) -> Result<bool, String> {
        let mut last_written = gate.lock().map_err(|_| "write gate poisoned".to_string())?;
        if self.epoch > 0 && self.epoch <= *last_written {
            return Ok(false);
        }
        self.write_atomic(workspace_root)?;
        *last_written = self.epoch;
        Ok(true)
    }
}

pub struct EuglenaBrain {
    pub codec: SurfaceCodec,
    pub adn: AdnRules,
    pub manifold: KnowledgeManifold,
    pub index: InvertedConceptIndex,
    pub observer: PredictiveObserver,
    pub agency: SelfAgencyModel,
    pub affect: AffectPAD,
    pub morals: TemperamentAndMorals,
    pub staging: StagingMemory,
    pub actors: BTreeMap<ActorId, ActorProfile>,
    pub target_sentiments: BTreeMap<u64, AffectPAD>,
    pub target_impressions: BTreeMap<u64, ImpressionMetric>,
    pub thoughts: Vec<ThoughtMetric>,
    pub quarantined_noise: BTreeSet<ConceptId>,
    pub tentative_concepts: BTreeSet<ConceptId>,
    pub files: BTreeMap<u64, FileKnowledge>,
    pub path_to_file_id: BTreeMap<String, u64>,
    pub interactions: Vec<InteractionRecord>,
    pub known_rag_exts: BTreeSet<String>,
    pub tools: ToolRegistry,
    pub dirty_for_analysis: bool,
    pub state_epoch: u64,
    pub write_gate: Arc<Mutex<u64>>,
}

impl EuglenaBrain {
    pub fn new() -> Self {
        let mut b = Self {
            codec: SurfaceCodec::new(),
            adn: AdnRules::defaults(),
            manifold: KnowledgeManifold::default(),
            index: InvertedConceptIndex::default(),
            observer: PredictiveObserver::default(),
            agency: SelfAgencyModel::default(),
            affect: AffectPAD::default(),
            morals: TemperamentAndMorals::default(),
            staging: StagingMemory::default(),
            actors: BTreeMap::new(),
            target_sentiments: BTreeMap::new(),
            target_impressions: BTreeMap::new(),
            thoughts: Vec::new(),
            quarantined_noise: BTreeSet::new(),
            tentative_concepts: BTreeSet::new(),
            files: BTreeMap::new(),
            path_to_file_id: BTreeMap::new(),
            interactions: Vec::new(),
            known_rag_exts: ["txt", "md", "rs", "toml", "json", "csv", "py", "c", "h", "log"]
                .into_iter()
                .map(str::to_string)
                .collect(),
            tools: ToolRegistry::default(),
            dirty_for_analysis: false,
            state_epoch: 1,
            write_gate: Arc::new(Mutex::new(0)),
        };
        b.seed_defaults();
        b
    }

    /// Initialize brain from workspace (`adn/`, `innerworld/`, authoritative `outsideworld/`, `interactions/`, and workspace `tools`).
    pub fn with_workspace(root: &Path) -> Self {
        let mut b = Self::new();
        b.tools = ToolRegistry::discover(root);
        let adn_file = root.join("adn").join("morphemes-and-composition.tsv");
        if adn_file.exists() {
            if let Ok(words) = b.adn.load_tsv(&adn_file) {
                for w in words {
                    b.codec.intern_concept(&w, PartOfSpeech::Unknown);
                }
            }
        }
        let state_file = root.join("innerworld").join("dictionary_state.tsv");
        if state_file.exists() {
            let _ = b.load_snapshot(&state_file);
        }
        let world_file = root.join("outsideworld").join("world-ontology.tsv");
        if world_file.exists() {
            let _ = b.load_outsideworld_tsv(&world_file);
        }
        let staging_file = root.join("innerworld").join("staging.tsv");
        if staging_file.exists() {
            let _ = b.load_staging_tsv(&staging_file);
        }
        let inter_file = root.join("interactions").join("interactions.tsv");
        if inter_file.exists() {
            let _ = b.load_interactions_tsv(&inter_file);
        }
        b
    }

    fn seed_defaults(&mut self) {
        let ts = now_ms();
        let prefixes: Vec<String> = self.adn.prefixes.keys().cloned().collect();
        for p in prefixes {
            self.register_concept_numeric(&p, PartOfSpeech::Prefix, GROUND_CANONICAL, ts);
        }
        for (phrase, pos) in [
            ("operating system", PartOfSpeech::Noun),
            ("artificial intelligence", PartOfSpeech::Noun),
            ("neural network", PartOfSpeech::Noun),
            ("knowledge graph", PartOfSpeech::Noun),
            ("semantic vector", PartOfSpeech::Noun),
            ("natural correction", PartOfSpeech::Noun),
            ("self aware", PartOfSpeech::Adjective),
            ("depends on", PartOfSpeech::Verb),
            ("leads to", PartOfSpeech::Verb),
            ("belongs to", PartOfSpeech::Verb),
            ("is a", PartOfSpeech::Relation),
            ("derived_from", PartOfSpeech::Relation),
            ("conscience", PartOfSpeech::Noun),
            ("aware", PartOfSpeech::Adjective),
            ("table", PartOfSpeech::Noun),
            ("stone", PartOfSpeech::Noun),
        ] {
            self.register_concept_numeric(phrase, pos, GROUND_CANONICAL, ts);
        }
        for w in [
            "is", "are", "was", "were", "has", "have", "had", "reads", "read", "writes", "write",
            "watches", "watch", "sleeps", "sleep", "wakes", "wake", "learns", "learn", "creates",
            "create", "connects", "connect", "causes", "cause", "maximizes", "minimizes", "stores",
            "store", "contains", "contain", "defines", "define", "represents", "represent",
        ] {
            self.register_concept_numeric(w, PartOfSpeech::Verb, GROUND_CANONICAL, ts);
        }
        for w in ["i", "you", "he", "she", "it", "we", "they", "who", "what", "which"] {
            self.register_concept_numeric(w, PartOfSpeech::Pronoun, GROUND_CANONICAL, ts);
        }
        for w in ["in", "on", "at", "by", "with", "from", "to", "for", "of", "into", "between"] {
            self.register_concept_numeric(w, PartOfSpeech::Preposition, GROUND_CANONICAL, ts);
        }
        for w in ["and", "or", "but", "then", "if", "when", "because", "while"] {
            self.register_concept_numeric(w, PartOfSpeech::Conjunction, GROUND_CANONICAL, ts);
        }

        // Seed canonical delta/diff intent concepts so intent scoring works in pure ID space
        for (w, pos) in [
            ("changed", PartOfSpeech::Verb),
            ("change", PartOfSpeech::Noun),
            ("diff", PartOfSpeech::Noun),
            ("delta", PartOfSpeech::Noun),
            ("modified", PartOfSpeech::Verb),
            ("updated", PartOfSpeech::Verb),
        ] {
            self.register_concept_numeric(w, pos, GROUND_CANONICAL, ts);
        }

        // Bind numeric relation topology centroids (replacing string classification switches)
        for (rel, topo) in [
            ("is a", RelTopology::Taxonomic),
            ("belongs to", RelTopology::Taxonomic),
            ("causes", RelTopology::Causal),
            ("leads to", RelTopology::Causal),
            ("extinguishes", RelTopology::Causal),
            ("nourishes", RelTopology::Causal),
            ("signals", RelTopology::Causal),
            ("wakes", RelTopology::Causal),
            ("triggers", RelTopology::Causal),
            ("creates", RelTopology::Causal),
            ("connects", RelTopology::Causal),
            ("maximizes", RelTopology::Causal),
            ("minimizes", RelTopology::Causal),
            ("derived_from", RelTopology::Morphological),
        ] {
            let rid = self.register_concept_numeric(rel, PartOfSpeech::Relation, GROUND_CANONICAL, ts);
            self.manifold.bind_relation_topology(rid, topo);
        }

        // Seed numeric valence priors on canonical concepts for manifold affect computation
        for (w, pos, vp) in [
            ("thanks", PartOfSpeech::Noun, 0.30f32),
            ("good", PartOfSpeech::Adjective, 0.25),
            ("great", PartOfSpeech::Adjective, 0.30),
            ("learn", PartOfSpeech::Verb, 0.22),
            ("trust", PartOfSpeech::Noun, 0.28),
            ("harmony", PartOfSpeech::Noun, 0.30),
            ("harmonizes", PartOfSpeech::Verb, 0.28),
            ("help", PartOfSpeech::Verb, 0.22),
            ("love", PartOfSpeech::Verb, 0.35),
            ("safety", PartOfSpeech::Noun, 0.25),
            ("error", PartOfSpeech::Noun, -0.32),
            ("fail", PartOfSpeech::Verb, -0.30),
            ("wrong", PartOfSpeech::Adjective, -0.28),
            ("broken", PartOfSpeech::Adjective, -0.30),
            ("noise", PartOfSpeech::Noun, -0.25),
            ("pain", PartOfSpeech::Noun, -0.30),
            ("bad", PartOfSpeech::Adjective, -0.28),
            ("stop", PartOfSpeech::Verb, -0.20),
            ("conflict", PartOfSpeech::Noun, -0.28),
            ("danger", PartOfSpeech::Noun, -0.32),
        ] {
            let cid = self.register_concept_numeric(w, pos, GROUND_CANONICAL, ts);
            if let Some(nc) = self.manifold.concepts.get_mut(&cid) {
                nc.valence_prior = vp;
            }
        }
    }

    pub fn record_thought(
        &mut self,
        kind_code: u16,
        confidence: f32,
        target_id: u64,
        aux_id: u64,
        metric_a: f32,
        metric_b: f32,
    ) {
        self.thoughts.push(ThoughtMetric {
            ts_ms: now_ms(),
            kind_code,
            confidence,
            target_id,
            aux_id,
            metric_a,
            metric_b,
        });
        if self.thoughts.len() > 2048 {
            let drain = self.thoughts.len() - 2048;
            self.thoughts.drain(..drain);
        }
    }

    /// Register or reinforce a concept purely inside the numerical `KnowledgeManifold`.
    pub fn register_concept_numeric(
        &mut self,
        surface: &str,
        pos: PartOfSpeech,
        grounding: f32,
        ts_ms: u128,
    ) -> ConceptId {
        let id = self.codec.intern_concept(surface, pos);
        let pos_s = pos.to_simplex();
        let entry = self.manifold.concepts.entry(id).or_insert_with(|| NumericConcept {
            id,
            pos: pos_s,
            grounding,
            vec: Vec64::from_seed(id, 1.0),
            frequency: 0,
            last_ts_ms: ts_ms,
            attrs: BTreeMap::new(),
            valence_prior: 0.0,
        });
        entry.frequency = entry.frequency.saturating_add(1);
        entry.last_ts_ms = entry.last_ts_ms.max(ts_ms);
        if grounding > entry.grounding {
            entry.grounding = grounding;
            entry.pos = pos_s;
        }
        if grounding <= GROUND_NOISE + 0.01 {
            self.quarantined_noise.insert(id);
        } else if grounding < GROUND_COMPOSED - 0.01 {
            self.tentative_concepts.insert(id);
        } else {
            self.quarantined_noise.remove(&id);
            self.tentative_concepts.remove(&id);
        }
        id
    }

    fn blend_composed_vec(&mut self, cid: ConceptId, lid: ConceptId, rid: ConceptId) {
        let lv = self
            .manifold
            .concepts
            .get(&lid)
            .map(|c| c.vec)
            .unwrap_or_else(|| Vec64::from_seed(lid, 1.0));
        let rv = self
            .manifold
            .concepts
            .get(&rid)
            .map(|c| c.vec)
            .unwrap_or_else(|| Vec64::from_seed(rid, 1.0));
        if let Some(c) = self.manifold.concepts.get_mut(&cid) {
            c.vec.add_scaled(&lv, 0.35);
            c.vec.add_scaled(&rv, 0.65);
            c.vec.normalize();
        }
    }

    /// Try pure numeric/POS-simplex morphological composition `left + right`.
    fn try_compose_pair(&mut self, left: &str, right: &str, ts_ms: u128) -> Result<Option<ConceptId>, ConceptId> {
        let l = normalize_surface(left);
        let r = normalize_surface(right);
        let lid = canonical_id(b"m:", &l);
        let rid = canonical_id(b"m:", &r);
        if let Some(&reason_id) = self.adn.compose_blocked.get(&(lid, rid)) {
            return Err(reason_id);
        }
        if let Some(spec) = self.adn.compose_valid.get(&(lid, rid)).cloned() {
            let cid = self.register_concept_numeric(&spec.combined, spec.pos, GROUND_COMPOSED, ts_ms);
            let l_reg = self.register_concept_numeric(&l, PartOfSpeech::Prefix, GROUND_CANONICAL, ts_ms);
            let r_reg = self.register_concept_numeric(&r, PartOfSpeech::Noun, GROUND_INFERRED, ts_ms);
            let derived_rel = canonical_concept_id("derived_from", PartOfSpeech::Relation);
            self.manifold.insert_edge(cid, derived_rel, l_reg, 0.6, GROUND_COMPOSED, ts_ms);
            self.manifold.insert_edge(cid, derived_rel, r_reg, 1.0, GROUND_COMPOSED, ts_ms);
            self.blend_composed_vec(cid, l_reg, r_reg);
            return Ok(Some(cid));
        }
        if let Some(prule) = self.adn.prefixes.get(&l).cloned() {
            if let Some((stem_id, stem_pos_e)) = self.codec.resolve_candidate(&r, false, false) {
                if let Some(stem_pos) = self.manifold.concepts.get(&stem_id).map(|c| c.pos) {
                    if AdnRules::check_prefix_pos(&prule, stem_pos) {
                        let combined = format!("{l}{r}");
                        let cid = self.register_concept_numeric(&combined, stem_pos_e, GROUND_COMPOSED, ts_ms);
                        let l_reg = self.register_concept_numeric(&l, PartOfSpeech::Prefix, GROUND_CANONICAL, ts_ms);
                        let derived_rel = canonical_concept_id("derived_from", PartOfSpeech::Relation);
                        self.manifold.insert_edge(cid, derived_rel, l_reg, 0.6, GROUND_COMPOSED, ts_ms);
                        self.manifold.insert_edge(cid, derived_rel, stem_id, 1.0, GROUND_COMPOSED, ts_ms);
                        self.blend_composed_vec(cid, l_reg, stem_id);
                        return Ok(Some(cid));
                    } else {
                        return Err(stem_id);
                    }
                }
            }
        }
        Ok(None)
    }

    fn resolve_or_decompose_single(
        &mut self,
        word: &str,
        seen_verb: bool,
        seen_subject: bool,
        ts_ms: u128,
    ) -> ConceptId {
        let norm = normalize_surface(word);
        if let Some((id, _)) = self.codec.resolve_candidate(&norm, seen_verb, seen_subject) {
            if let Some(c) = self.manifold.concepts.get_mut(&id) {
                c.frequency = c.frequency.saturating_add(1);
                c.last_ts_ms = c.last_ts_ms.max(ts_ms);
                return id;
            }
        }
        // Prefix decomposition over existing manifold stems
        let prefixes: Vec<String> = self.adn.prefixes.keys().cloned().collect();
        for p in prefixes {
            if norm.len() > p.len() + 2 && norm.starts_with(&p) {
                let stem = &norm[p.len()..];
                if let Some((stem_id, _)) = self.codec.resolve_candidate(stem, false, false) {
                    if self.manifold.concepts.contains_key(&stem_id) {
                        match self.try_compose_pair(&p, stem, ts_ms) {
                            Ok(Some(cid)) => return cid,
                            Err(reason_id) => {
                                let bad = self.register_concept_numeric(&norm, PartOfSpeech::Unknown, GROUND_NOISE, ts_ms);
                                self.record_thought(thought_code::ADN_BLOCK, 0.90, bad, reason_id, 1.0, 0.0);
                                return bad;
                            }
                            Ok(None) => {}
                        }
                    }
                }
            }
        }
        // Suffix decomposition
        let suffixes: Vec<_> = self.adn.suffixes.values().cloned().collect();
        for suf in suffixes {
            if norm.len() > suf.surface.len() + 2 && norm.ends_with(&suf.surface) {
                let stem = &norm[..norm.len() - suf.surface.len()];
                if let Some((stem_id, _)) = self.codec.resolve_candidate(stem, false, false) {
                    if let Some(stem_pos) = self.manifold.concepts.get(&stem_id).map(|c| c.pos) {
                        if AdnRules::check_suffix_pos(&suf, stem_pos) {
                            let cid = self.register_concept_numeric(&norm, suf.target_pos, GROUND_COMPOSED, ts_ms);
                            let derived_rel = canonical_concept_id("derived_from", PartOfSpeech::Relation);
                            self.manifold.insert_edge(cid, derived_rel, stem_id, 1.0, GROUND_COMPOSED, ts_ms);
                            return cid;
                        }
                    }
                }
            }
        }

        // Check noise probability -> Inferred vs Noise Quarantine
        let np = noise_probability(&norm);
        if np >= 0.50 {
            let cid = self.register_concept_numeric(&norm, PartOfSpeech::Unknown, GROUND_NOISE, ts_ms);
            self.record_thought(thought_code::NOISE_QUARANTINE, 0.15, cid, 0, np, 0.0);
            cid
        } else {
            let pos = infer_pos_fallback(&norm);
            let cid = self.register_concept_numeric(&norm, pos, GROUND_INFERRED, ts_ms);
            self.record_thought(thought_code::UNKNOWN_INFERRED, 0.55, cid, 0, np, 1.0);
            cid
        }
    }

    /// Encode text into numeric `EncodedClause`s:
    /// - When `stage_actor` is `None`: authoritative ingestion mutating `manifold`.
    /// - When `stage_actor` is `Some((actor_id, ts_ms, allow_corroboration, record_to_staging))`:
    ///   staged non-mutating parse updating `StagingMemory` only!
    fn encode_clauses(
        &mut self,
        text: &str,
        stage_actor: Option<(ActorId, u128, bool, bool)>,
    ) -> (Vec<EncodedClause>, usize, usize) {
        let mut clauses = Vec::new();
        let mut total_terms = 0usize;
        let mut noise_terms = 0usize;
        let ts_now = stage_actor.map(|x| x.1).unwrap_or_else(now_ms);

        for raw_line in split_clauses(text) {
            let trimmed = raw_line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let inline_attrs = extract_inline_attrs(trimmed);
            let words = lex_words(trimmed);
            if words.is_empty() {
                continue;
            }

            let mut raw_tokens: Vec<EncodedToken> = Vec::new();
            let mut seen_verb = false;
            let mut seen_subject = false;
            let mut i = 0usize;
            while i < words.len() {
                let max_span = self.codec.max_phrase_words.min(words.len() - i);
                let mut matched_span = None;
                for span in (2..=max_span).rev() {
                    let cand = words[i..i + span].join(" ");
                    if let Some(&(cid, _)) = self.codec.multiword_phrases.get(&cand) {
                        if let Some(nc) = self.manifold.concepts.get(&cid) {
                            let pos = PartOfSpeech::from_index(nc.pos.argmax());
                            matched_span = Some((span, cid, pos, nc.pos, if nc.grounding <= GROUND_NOISE + 0.01 { 0.9 } else { 0.0 }));
                            break;
                        }
                    }
                }
                if let Some((span, cid, pos, simplex, ns)) = matched_span {
                    total_terms += 1;
                    if matches!(pos, PartOfSpeech::Verb | PartOfSpeech::Relation) {
                        seen_verb = true;
                    } else if pos.is_entity_like() {
                        seen_subject = true;
                    }
                    raw_tokens.push(EncodedToken {
                        concept_id: cid,
                        pos,
                        pos_simplex: simplex,
                        noise_score: ns,
                    });
                    i += span;
                    continue;
                }

                if stage_actor.is_none() && i + 1 < words.len() {
                    match self.try_compose_pair(&words[i], &words[i + 1], ts_now) {
                        Ok(Some(cid)) => {
                            let nc = self.manifold.concepts.get(&cid).unwrap();
                            let simplex = nc.pos;
                            let pos = PartOfSpeech::from_index(simplex.argmax());
                            if matches!(pos, PartOfSpeech::Verb | PartOfSpeech::Relation) {
                                seen_verb = true;
                            } else if pos.is_entity_like() {
                                seen_subject = true;
                            }
                            self.record_thought(thought_code::ADN_COMPOSE, 0.85, cid, 0, 1.0, 0.0);
                            total_terms += 1;
                            raw_tokens.push(EncodedToken {
                                concept_id: cid,
                                pos,
                                pos_simplex: simplex,
                                noise_score: 0.0,
                            });
                            i += 2;
                            continue;
                        }
                        Err(reason_id) => {
                            self.record_thought(thought_code::ADN_BLOCK, 0.90, reason_id, 0, 1.0, 0.0);
                        }
                        Ok(None) => {}
                    }
                }

                let w = &words[i];
                if !is_stopword(w) {
                    total_terms += 1;
                    if let Some((actor_id, ts_ms, allow_corr, record_staging)) = stage_actor {
                        let norm = normalize_surface(w);
                        let existing_hit = self
                            .codec
                            .resolve_candidate(&norm, seen_verb, seen_subject)
                            .and_then(|(cid, cand_pos)| {
                                self.manifold
                                    .concepts
                                    .get(&cid)
                                    .map(|nc| (cid, cand_pos, nc.pos, nc.grounding))
                            });
                        if let Some((cid, cand_pos, pos_simplex, grounding)) = existing_hit {
                            let ns = if grounding <= GROUND_NOISE + 0.01 { 0.95 } else { 0.0 };
                            if ns >= 0.5 {
                                noise_terms += 1;
                            }
                            if matches!(cand_pos, PartOfSpeech::Verb | PartOfSpeech::Relation) {
                                seen_verb = true;
                            } else if cand_pos.is_entity_like() {
                                seen_subject = true;
                            }
                            raw_tokens.push(EncodedToken {
                                concept_id: cid,
                                pos: cand_pos,
                                pos_simplex,
                                noise_score: ns,
                            });
                        } else {
                            let np = noise_probability(&norm);
                            let pos = if np >= 0.5 { PartOfSpeech::Unknown } else { infer_pos_fallback(&norm) };
                            let cid = canonical_concept_id(&norm, pos);
                            let simplex = pos.to_simplex();
                            if np >= 0.5 {
                                noise_terms += 1;
                            }
                            if matches!(pos, PartOfSpeech::Verb | PartOfSpeech::Relation) {
                                seen_verb = true;
                            } else if pos.is_entity_like() {
                                seen_subject = true;
                            }
                            if record_staging {
                                self.codec.intern_concept(&norm, pos);
                                self.staging.record_concept(cid, simplex, np, actor_id, ts_ms, allow_corr);
                            }
                            raw_tokens.push(EncodedToken {
                                concept_id: cid,
                                pos,
                                pos_simplex: simplex,
                                noise_score: np,
                            });
                        }
                    } else {
                        let cid = self.resolve_or_decompose_single(w, seen_verb, seen_subject, ts_now);
                        let nc = self.manifold.concepts.get(&cid).unwrap();
                        let pos = PartOfSpeech::from_index(nc.pos.argmax());
                        if matches!(pos, PartOfSpeech::Verb | PartOfSpeech::Relation) {
                            seen_verb = true;
                        } else if pos.is_entity_like() {
                            seen_subject = true;
                        }
                        let ns = if nc.grounding <= GROUND_NOISE + 0.01 { 0.95 } else { 0.0 };
                        raw_tokens.push(EncodedToken {
                            concept_id: cid,
                            pos,
                            pos_simplex: nc.pos,
                            noise_score: ns,
                        });
                    }
                }
                i += 1;
            }

            if raw_tokens.is_empty() {
                continue;
            }

            let verb_pos = raw_tokens
                .iter()
                .position(|t| matches!(t.pos, PartOfSpeech::Verb | PartOfSpeech::Relation));

            let mut subject_ids = Vec::new();
            let mut predicate_ids = Vec::new();
            let mut object_ids = Vec::new();

            for (idx, tok) in raw_tokens.iter().enumerate() {
                match verb_pos {
                    Some(vp) if idx < vp => {
                        if tok.pos.is_entity_like() {
                            subject_ids.push(tok.concept_id);
                        }
                    }
                    Some(vp) if idx == vp => predicate_ids.push(tok.concept_id),
                    Some(_) => {
                        if tok.pos.is_entity_like() {
                            object_ids.push(tok.concept_id);
                        } else if tok.pos == PartOfSpeech::Verb {
                            predicate_ids.push(tok.concept_id);
                        }
                    }
                    None => {
                        if tok.pos.is_entity_like() {
                            subject_ids.push(tok.concept_id);
                        }
                    }
                }
            }

            let mut edges = Vec::new();
            if let Some(&pred_id) = predicate_ids.first() {
                for &s in &subject_ids {
                    for &o in &object_ids {
                        edges.push((s, pred_id, o));
                        if let Some((actor_id, ts_ms, allow_corr, record_staging)) = stage_actor {
                            if record_staging {
                                self.staging.record_edge(s, pred_id, o, actor_id, ts_ms, allow_corr);
                            }
                        } else {
                            self.manifold.insert_edge(s, pred_id, o, 0.70, GROUND_COMPOSED, ts_now);
                        }
                    }
                }
            }

            let mut encoded_attrs = Vec::new();
            if stage_actor.is_none() && !inline_attrs.is_empty() {
                if let Some(&subj) = subject_ids.first().or_else(|| object_ids.first()) {
                    for (k, vals) in &inline_attrs {
                        let rel_id = self.register_concept_numeric(k, PartOfSpeech::Relation, GROUND_CANONICAL, ts_now);
                        for v in vals {
                            let val_id = self.register_concept_numeric(v, PartOfSpeech::Noun, GROUND_COMPOSED, ts_now);
                            encoded_attrs.push((subj, rel_id, val_id));
                            edges.push((subj, rel_id, val_id));
                            self.manifold.insert_edge(subj, rel_id, val_id, 0.90, GROUND_CANONICAL, ts_now);
                            self.manifold.add_concept_attr(subj, rel_id, val_id);
                        }
                    }
                }
            }

            let token_ids: Vec<ConceptId> = raw_tokens.iter().map(|t| t.concept_id).collect();
            clauses.push(EncodedClause {
                token_ids,
                tokens: raw_tokens,
                subject_ids,
                predicate_ids,
                object_ids,
                edges,
                inline_attrs: encoded_attrs,
            });
        }
        (clauses, total_terms, noise_terms)
    }

    fn vectorize_clauses(&self, clauses: &[EncodedClause]) -> HybridStateVector {
        let mut weights: BTreeMap<ConceptId, f32> = BTreeMap::new();
        for c in clauses {
            let verb_pos = c
                .tokens
                .iter()
                .position(|t| matches!(t.pos, PartOfSpeech::Verb | PartOfSpeech::Relation));
            for (idx, tok) in c.tokens.iter().enumerate() {
                let role_w = match verb_pos {
                    Some(vp) if idx < vp => if tok.pos.is_entity_like() { 1.50 } else { 0.85 },
                    Some(vp) if idx == vp => 1.35,
                    Some(_) => if tok.pos.is_entity_like() { 1.25 } else { 0.85 },
                    None => if tok.pos.is_entity_like() { 1.50 } else { 0.85 },
                };
                let ground_w = self
                    .manifold
                    .concepts
                    .get(&tok.concept_id)
                    .map(|nc| nc.grounding)
                    .unwrap_or_else(|| if tok.noise_score >= 0.5 { GROUND_NOISE } else { 0.40 });
                *weights.entry(tok.concept_id).or_insert(0.0) += role_w * ground_w;
            }
            for &(_, r_id, v_id) in &c.inline_attrs {
                *weights.entry(r_id).or_insert(0.0) += 1.15;
                *weights.entry(v_id).or_insert(0.0) += 1.15;
            }
        }
        HybridStateVector::from_weighted_concepts(weights, &self.manifold.concepts)
    }

    fn collect_edge_map(clauses: &[EncodedClause]) -> BTreeMap<(ConceptId, RelationId, ConceptId), f32> {
        let mut map = BTreeMap::new();
        for c in clauses {
            for &e in &c.edges {
                *map.entry(e).or_insert(0.0) += 1.0;
            }
        }
        map
    }

    pub fn load_outsideworld_tsv(&mut self, path: &Path) -> Result<usize, String> {
        let content = fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let ts = now_ms();
        let mut loaded = 0usize;
        for line in content.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let cols: Vec<&str> = trimmed.split('\t').collect();
            match cols.first().copied() {
                Some("CONCEPT") if cols.len() >= 4 => {
                    let pos = PartOfSpeech::from_str(cols[2]);
                    self.register_concept_numeric(cols[1], pos, GROUND_CANONICAL, ts);
                    loaded += 1;
                }
                Some("REL") if cols.len() >= 4 => {
                    let s = self.register_concept_numeric(cols[1], PartOfSpeech::Noun, GROUND_CANONICAL, ts);
                    let r = self.register_concept_numeric(cols[2], PartOfSpeech::Relation, GROUND_CANONICAL, ts);
                    let o = self.register_concept_numeric(cols[3], PartOfSpeech::Noun, GROUND_CANONICAL, ts);
                    self.manifold.insert_edge(s, r, o, 1.0, GROUND_CANONICAL, ts);
                    loaded += 1;
                }
                Some("ATTR") if cols.len() >= 4 => {
                    let s = self.register_concept_numeric(cols[1], PartOfSpeech::Noun, GROUND_CANONICAL, ts);
                    let r = self.register_concept_numeric(cols[2], PartOfSpeech::Relation, GROUND_CANONICAL, ts);
                    for v in cols[3].split(',').map(str::trim).filter(|s| !s.is_empty()) {
                        let o = self.register_concept_numeric(v, PartOfSpeech::Noun, GROUND_CANONICAL, ts);
                        self.manifold.insert_edge(s, r, o, 0.95, GROUND_CANONICAL, ts);
                        self.manifold.add_concept_attr(s, r, o);
                    }
                    loaded += 1;
                }
                _ => {}
            }
        }
        self.record_thought(thought_code::WORLD_LOADED, 1.0, 0, 0, loaded as f32, 0.0);
        Ok(loaded)
    }

    fn serialize_clause_seqs(seqs: &[Vec<ConceptId>]) -> String {
        seqs.iter()
            .filter(|s| !s.is_empty())
            .map(|s| s.iter().map(|id| id.to_string()).collect::<Vec<_>>().join(","))
            .collect::<Vec<_>>()
            .join(";")
    }

    fn parse_clause_seqs(s: &str) -> Vec<Vec<ConceptId>> {
        s.split(';')
            .map(str::trim)
            .filter(|chunk| !chunk.is_empty())
            .map(|chunk| {
                chunk
                    .split(',')
                    .filter_map(|id| id.trim().parse::<ConceptId>().ok())
                    .collect::<Vec<_>>()
            })
            .filter(|v| !v.is_empty())
            .collect()
    }

    fn serialize_edge_triples(edges: &[(ConceptId, RelationId, ConceptId)]) -> String {
        edges
            .iter()
            .map(|(s, r, d)| format!("{s}:{r}:{d}"))
            .collect::<Vec<_>>()
            .join(";")
    }

    fn parse_edge_triples(s: &str) -> Vec<(ConceptId, RelationId, ConceptId)> {
        s.split(';')
            .filter_map(|part| {
                let mut it = part.trim().split(':');
                let a = it.next()?.parse::<ConceptId>().ok()?;
                let b = it.next()?.parse::<RelationId>().ok()?;
                let c = it.next()?.parse::<ConceptId>().ok()?;
                Some((a, b, c))
            })
            .collect()
    }

    fn serialize_vec_delta(vd: &BTreeMap<ConceptId, f32>) -> String {
        vd.iter()
            .map(|(cid, w)| format!("{cid}:{w:.4}"))
            .collect::<Vec<_>>()
            .join(";")
    }

    fn parse_vec_delta(s: &str) -> BTreeMap<ConceptId, f32> {
        let mut out = BTreeMap::new();
        for part in s.split(';') {
            let mut it = part.trim().split(':');
            if let (Some(k), Some(v)) = (it.next(), it.next()) {
                if let (Ok(cid), Ok(w)) = (k.parse::<ConceptId>(), v.parse::<f32>()) {
                    out.insert(cid, w);
                }
            }
        }
        out
    }

    fn hydrate_clause_from_ids(&self, token_ids: &[ConceptId]) -> EncodedClause {
        let mut tokens = Vec::with_capacity(token_ids.len());
        for &cid in token_ids {
            if let Some(nc) = self.manifold.concepts.get(&cid) {
                let pos = PartOfSpeech::from_index(nc.pos.argmax());
                let ns = if nc.grounding <= GROUND_NOISE + 0.01 { 0.95 } else { 0.0 };
                tokens.push(EncodedToken {
                    concept_id: cid,
                    pos,
                    pos_simplex: nc.pos,
                    noise_score: ns,
                });
            } else {
                let pos = PartOfSpeech::Noun;
                tokens.push(EncodedToken {
                    concept_id: cid,
                    pos,
                    pos_simplex: pos.to_simplex(),
                    noise_score: 0.0,
                });
            }
        }
        let verb_pos = tokens
            .iter()
            .position(|t| matches!(t.pos, PartOfSpeech::Verb | PartOfSpeech::Relation));
        let mut subject_ids = Vec::new();
        let mut predicate_ids = Vec::new();
        let mut object_ids = Vec::new();
        for (idx, tok) in tokens.iter().enumerate() {
            match verb_pos {
                Some(vp) if idx < vp => {
                    if tok.pos.is_entity_like() {
                        subject_ids.push(tok.concept_id);
                    }
                }
                Some(vp) if idx == vp => predicate_ids.push(tok.concept_id),
                Some(_) => {
                    if tok.pos.is_entity_like() {
                        object_ids.push(tok.concept_id);
                    } else if tok.pos == PartOfSpeech::Verb {
                        predicate_ids.push(tok.concept_id);
                    }
                }
                None => {
                    if tok.pos.is_entity_like() {
                        subject_ids.push(tok.concept_id);
                    }
                }
            }
        }
        let mut edges = Vec::new();
        if let Some(&pred_id) = predicate_ids.first() {
            for &s in &subject_ids {
                for &o in &object_ids {
                    edges.push((s, pred_id, o));
                }
            }
        }
        EncodedClause {
            token_ids: token_ids.to_vec(),
            tokens,
            subject_ids,
            predicate_ids,
            object_ids,
            edges,
            inline_attrs: Vec::new(),
        }
    }

    pub fn load_snapshot(&mut self, path: &Path) -> Result<usize, String> {
        let content = fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        if !content.contains("# FORMAT euglena_math_state v3") && !content.contains("# FORMAT euglena_state v2") {
            return Ok(0);
        }
        let ts = now_ms();
        let mut loaded = 0usize;
        let mut pending_raw_clauses: BTreeMap<u64, Vec<String>> = BTreeMap::new();
        let mut pending_seq_clauses: BTreeMap<u64, Vec<Vec<ConceptId>>> = BTreeMap::new();
        let mut pending_deltas: BTreeMap<u64, Vec<FileDelta>> = BTreeMap::new();
        let mut pending_files: Vec<(u64, u32, String, f32, f32, String)> = Vec::new();
        for line in content.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let cols: Vec<&str> = trimmed.split('\t').collect();
            match cols.first().copied() {
                Some("DICT") if cols.len() >= 5 => {
                    let pos = PartOfSpeech::from_str(cols[2]);
                    let grounding = match cols[3] {
                        "Canonical" => GROUND_CANONICAL,
                        "Composed" => GROUND_COMPOSED,
                        "InferredContext" => GROUND_INFERRED,
                        "UnresolvedNoise" => GROUND_NOISE,
                        other => other.parse::<f32>().unwrap_or(GROUND_INFERRED),
                    };
                    self.register_concept_numeric(cols[4], pos, grounding, ts);
                    loaded += 1;
                }
                Some("DICT_LINK") if cols.len() >= 5 => {
                    let s = cols[1]
                        .parse::<ConceptId>()
                        .ok()
                        .or_else(|| self.codec.resolve_candidate(cols[1], false, false).map(|(id, _)| id))
                        .unwrap_or_else(|| canonical_concept_id(cols[1], PartOfSpeech::Noun));
                    let r = self.register_concept_numeric(cols[2], PartOfSpeech::Relation, GROUND_INFERRED, ts);
                    let d = cols[3]
                        .parse::<ConceptId>()
                        .ok()
                        .or_else(|| self.codec.resolve_candidate(cols[3], true, true).map(|(id, _)| id))
                        .unwrap_or_else(|| canonical_concept_id(cols[3], PartOfSpeech::Noun));
                    let w = cols[4].parse::<f32>().unwrap_or(0.5);
                    if self.manifold.concepts.contains_key(&s) && self.manifold.concepts.contains_key(&d) {
                        // Use snapshot insertion so rehydration never drifts TransE operators or weights across restarts
                        self.manifold.insert_edge_snapshot(s, r, d, w, GROUND_INFERRED, ts);
                        loaded += 1;
                    }
                }
                Some("NODE_ATTR") if cols.len() >= 4 => {
                    if let (Ok(cid), Ok(rel_id)) = (cols[1].parse::<ConceptId>(), cols[2].parse::<RelationId>()) {
                        for val_s in cols[3].split(',').map(str::trim).filter(|v| !v.is_empty()) {
                            if let Ok(vid) = val_s.parse::<ConceptId>() {
                                self.manifold.add_concept_attr(cid, rel_id, vid);
                            }
                        }
                        loaded += 1;
                    }
                }
                Some("FILE_META") if cols.len() >= 7 => {
                    if let Ok(fid) = cols[1].parse::<u64>() {
                        let rev = cols[2].parse::<u32>().unwrap_or(1);
                        let sha = cols[3].to_string();
                        let surp = cols[4].parse::<f32>().unwrap_or(0.0);
                        let eff = cols[5].parse::<f32>().unwrap_or(0.0);
                        let fpath = cols[6].to_string();
                        pending_files.push((fid, rev, sha, surp, eff, fpath));
                    }
                }
                Some("FILE_CLAUSE_SEQ") if cols.len() >= 3 => {
                    if let Ok(fid) = cols[1].parse::<u64>() {
                        let seq: Vec<ConceptId> = cols[2]
                            .split(',')
                            .filter_map(|s| s.trim().parse::<ConceptId>().ok())
                            .collect();
                        if !seq.is_empty() {
                            pending_seq_clauses.entry(fid).or_default().push(seq);
                        }
                    }
                }
                Some("FILE_CLAUSE") if cols.len() >= 3 => {
                    if let Ok(fid) = cols[1].parse::<u64>() {
                        pending_raw_clauses.entry(fid).or_default().push(cols[2].to_string());
                    }
                }
                Some("FILE_DELTA") if cols.len() >= 10 => {
                    if let Ok(fid) = cols[1].parse::<u64>() {
                        let revision = cols[2].parse::<u32>().unwrap_or(1);
                        let d_ts = cols[3].parse::<u128>().unwrap_or(ts);
                        let d_sha = cols[4].to_string();
                        let added_clauses = Self::parse_clause_seqs(cols[5]);
                        let removed_clauses = Self::parse_clause_seqs(cols[6]);
                        let added_edges = Self::parse_edge_triples(cols[7]);
                        let removed_edges = Self::parse_edge_triples(cols[8]);
                        let vector_delta = Self::parse_vec_delta(cols[9]);
                        pending_deltas.entry(fid).or_default().push(FileDelta {
                            revision,
                            ts_ms: d_ts,
                            sha256: d_sha,
                            added_clauses,
                            removed_clauses,
                            added_edges,
                            removed_edges,
                            vector_delta,
                        });
                    }
                }
                _ => {}
            }
        }
        for (fid, rev, sha, surp, eff, fpath) in pending_files {
            let mut clause_seqs = pending_seq_clauses.remove(&fid).unwrap_or_default();
            let mut enc_all = Vec::new();
            if !clause_seqs.is_empty() {
                for seq in &clause_seqs {
                    enc_all.push(self.hydrate_clause_from_ids(seq));
                }
            } else {
                let raw_clauses = pending_raw_clauses.remove(&fid).unwrap_or_default();
                let dummy_actor = self.codec.intern_actor("__hydrate__");
                for cl in &raw_clauses {
                    let (mut parsed, _, _) = self.encode_clauses(cl, Some((dummy_actor, ts, false, false)));
                    for ec in &parsed {
                        clause_seqs.push(ec.token_ids.clone());
                    }
                    enc_all.append(&mut parsed);
                }
            }
            let blob = self.vectorize_clauses(&enc_all);
            let edges_w = Self::collect_edge_map(&enc_all);
            self.index.index_entity(fid, &blob.sparse);
            self.codec.id_to_surface.entry(fid).or_insert_with(|| fpath.clone());
            self.path_to_file_id.insert(fpath.clone(), fid);
            let deltas = pending_deltas.remove(&fid).unwrap_or_else(|| {
                (0..rev)
                    .map(|r| FileDelta {
                        revision: r + 1,
                        ts_ms: ts,
                        sha256: sha.clone(),
                        added_clauses: Vec::new(),
                        removed_clauses: Vec::new(),
                        added_edges: Vec::new(),
                        removed_edges: Vec::new(),
                        vector_delta: BTreeMap::new(),
                    })
                    .collect()
            });
            self.files.insert(
                fid,
                FileKnowledge {
                    file_id: fid,
                    path: fpath,
                    interpreter: FileInterpreter::KnownRagText { format: "md".into() },
                    latest_sha256: sha,
                    clause_seqs,
                    encoded_clauses: enc_all,
                    blob,
                    edges_weight: edges_w,
                    deltas,
                    surprise: surp,
                    efficiency: eff,
                },
            );
            loaded += 1;
        }
        if loaded > 0 {
            self.record_thought(thought_code::SNAPSHOT_LOADED, 0.95, 0, 0, loaded as f32, 0.0);
        }
        Ok(loaded)
    }

    pub fn load_staging_tsv(&mut self, path: &Path) -> Result<usize, String> {
        let content = fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let mut loaded = 0usize;
        for line in content.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let cols: Vec<&str> = trimmed.split('\t').collect();
            match cols.first().copied() {
                Some("STAGED_CONCEPT") if cols.len() >= 9 => {
                    let surf = normalize_surface(cols[1]);
                    let pos = PartOfSpeech::from_str(cols[2]);
                    let cid = self.codec.intern_concept(&surf, pos);
                    let speakers: BTreeSet<ActorId> = cols[8]
                        .split(',')
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(|s| self.codec.intern_actor(s))
                        .collect();
                    let noise_score = cols[3].parse::<f32>().unwrap_or(if cols[3] == "true" { 0.95 } else { 0.0 });
                    self.staging.concepts.insert(
                        cid,
                        crate::staging::StagedConceptEntry {
                            concept_id: cid,
                            pos: pos.to_simplex(),
                            noise_score,
                            speakers,
                            mentions: cols[4].parse().unwrap_or(1),
                            first_ts_ms: cols[5].parse().unwrap_or(0),
                            last_ts_ms: cols[6].parse().unwrap_or(0),
                            promoted: cols[7] == "true",
                        },
                    );
                    loaded += 1;
                }
                Some("STAGED_EDGE") if cols.len() >= 9 => {
                    let s = self.codec.intern_concept(cols[1], PartOfSpeech::Unknown);
                    let r = self.codec.intern_concept(cols[2], PartOfSpeech::Relation);
                    let d = self.codec.intern_concept(cols[3], PartOfSpeech::Unknown);
                    let speakers: BTreeSet<ActorId> = cols[8]
                        .split(',')
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(|s| self.codec.intern_actor(s))
                        .collect();
                    self.staging.edges.insert(
                        (s, r, d),
                        crate::staging::StagedEdgeEntry {
                            src: s,
                            rel: r,
                            dst: d,
                            speakers,
                            mentions: cols[4].parse().unwrap_or(1),
                            first_ts_ms: cols[5].parse().unwrap_or(0),
                            last_ts_ms: cols[6].parse().unwrap_or(0),
                            promoted: cols[7] == "true",
                        },
                    );
                    loaded += 1;
                }
                _ => {}
            }
        }
        Ok(loaded)
    }

    pub fn load_interactions_tsv(&mut self, path: &Path) -> Result<usize, String> {
        let content = fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let mut loaded = 0usize;
        for line in content.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let cols: Vec<&str> = trimmed.split('\t').collect();
            if cols.first().copied() == Some("INTERACTION") && cols.len() >= 7 {
                let ts_ms = cols[1].parse::<u128>().unwrap_or(0);
                let actor_id = self.codec.intern_actor(cols[2]);
                let question = cols[3].to_string();
                let answer = cols[4].to_string();
                let cids: Vec<ConceptId> = cols[5]
                    .split(',')
                    .filter_map(|s| s.trim().parse::<ConceptId>().ok())
                    .collect();
                let score = cols[6].parse::<f32>().unwrap_or(0.0);

                let is_q = self.actors.get(&actor_id).map(|p| p.quarantined).unwrap_or(false);
                let (q_clauses, total_terms, noise_terms) =
                    self.encode_clauses(&question, Some((actor_id, ts_ms, !is_q, true)));
                let q_token_ids: Vec<ConceptId> =
                    q_clauses.iter().flat_map(|c| c.token_ids.iter().copied()).collect();
                let q_blob = self.vectorize_clauses(&q_clauses);
                let noise_ratio = if total_terms > 0 { noise_terms as f32 / total_terms as f32 } else { 0.0 };
                let imp_pad = self.manifold.compute_affect_impulse(&q_token_ids, noise_ratio);

                let prof = self.actors.entry(actor_id).or_insert_with(|| ActorProfile {
                    actor_id,
                    ..Default::default()
                });
                prof.interactions_count += 1;
                prof.last_seen_ms = prof.last_seen_ms.max(ts_ms);
                let cur_pad = AffectPAD {
                    valence: prof.pad_sentiment[0],
                    arousal: prof.pad_sentiment[1],
                    dominance: prof.pad_sentiment[2],
                }
                .blend(imp_pad, 0.30);
                prof.pad_sentiment = [cur_pad.valence, cur_pad.arousal, cur_pad.dominance];
                prof.total_mentions += total_terms;
                prof.noise_mentions += noise_terms;
                if prof.total_mentions >= 4
                    && (prof.noise_mentions as f32) / (prof.total_mentions as f32) >= 0.35
                {
                    prof.quarantined = true;
                }
                for (&cid, &w) in &q_blob.sparse {
                    *prof.topic_weights.entry(cid).or_insert(0.0) += w;
                }

                self.interactions.push(InteractionRecord {
                    ts_ms,
                    actor_id,
                    question,
                    answer,
                    concept_ids: cids,
                    query_blob: q_blob,
                    score,
                });
                loaded += 1;
            }
        }
        self.promote_corroborated_staging();
        if loaded > 0 {
            self.dirty_for_analysis = true;
        }
        Ok(loaded)
    }

    pub fn ingest_file(&mut self, path: &Path) -> Result<IngestOutcome, String> {
        let interp = FileMimeTool::identify_file(path, &self.known_rag_exts);
        if let FileInterpreter::UnsupportedBinary { ref mime } = interp {
            return Ok(IngestOutcome::SkippedBinary(mime.clone()));
        }
        let content = fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        self.ingest_content(&path.to_string_lossy(), interp, &content)
    }

    pub fn ingest_content(
        &mut self,
        key: &str,
        interp: FileInterpreter,
        content: &str,
    ) -> Result<IngestOutcome, String> {
        let file_id = canonical_id(b"f:", key);
        self.codec.id_to_surface.entry(file_id).or_insert_with(|| key.to_string());
        let sha = sha256_hex(content.as_bytes());
        if let Some(existing) = self.files.get(&file_id) {
            if existing.latest_sha256 == sha {
                return Ok(IngestOutcome::UnchangedDuplicate);
            }
        }

        let (parsed, total_terms, noise_terms) = self.encode_clauses(content, None);
        let new_blob = self.vectorize_clauses(&parsed);
        let new_edges = Self::collect_edge_map(&parsed);
        let new_seqs: Vec<Vec<ConceptId>> = parsed.iter().map(|c| c.token_ids.clone()).collect();
        let ts_ms = now_ms();

        // Mathematical predictive error & sensory drive update
        let noise_ratio = if total_terms > 0 { noise_terms as f32 / total_terms as f32 } else { 0.0 };
        let sensory = SurfaceCodec::encode_sensory_stimulus(total_terms, new_edges.len(), noise_ratio, content.len());
        let effort = (total_terms as f32).max(1.0) * 0.02;
        let (_err, surprise, _gate) = self.observer.observe(&new_blob.dense, effort);
        let efficiency = PredictiveObserver::intelligence_efficiency(
            sensory.weighted_salience(),
            effort,
            sensory.pain_interrupt(),
        );
        self.affect = self.affect.blend(
            AffectPAD {
                valence: 0.45 - 0.85 * noise_ratio,
                arousal: (0.25 + 0.55 * surprise).clamp(0.0, 1.0),
                dominance: (0.35 + 0.20 * efficiency.min(1.0) - 0.5 * noise_ratio).clamp(-1.0, 1.0),
            },
            self.morals.emotional_gain,
        );

        self.index.index_entity(file_id, &new_blob.sparse);

        if let Some(prev) = self.files.get_mut(&file_id) {
            let rev = (prev.deltas.len() as u32) + 1;
            let old_set: BTreeSet<&[ConceptId]> = prev.clause_seqs.iter().map(Vec::as_slice).collect();
            let new_set: BTreeSet<&[ConceptId]> = new_seqs.iter().map(Vec::as_slice).collect();
            let added_clauses: Vec<Vec<ConceptId>> = new_set.difference(&old_set).map(|s| (*s).to_vec()).collect();
            let removed_clauses: Vec<Vec<ConceptId>> = old_set.difference(&new_set).map(|s| (*s).to_vec()).collect();

            let old_edges: BTreeSet<_> = prev.edges_weight.keys().copied().collect();
            let new_ekeys: BTreeSet<_> = new_edges.keys().copied().collect();
            let added_edges: Vec<_> = new_ekeys.difference(&old_edges).copied().collect();
            let removed_edges: Vec<_> = old_edges.difference(&new_ekeys).copied().collect();

            let vector_delta = new_blob.diff(&prev.blob);
            let added_c = added_clauses.len();
            let rem_c = removed_clauses.len();
            let d_cnt = vector_delta.len();

            prev.deltas.push(FileDelta {
                revision: rev,
                ts_ms,
                sha256: sha.clone(),
                added_clauses,
                removed_clauses,
                added_edges,
                removed_edges,
                vector_delta,
            });
            prev.latest_sha256 = sha;
            prev.clause_seqs = new_seqs;
            prev.encoded_clauses = parsed;
            prev.blob = new_blob;
            prev.edges_weight = new_edges;
            prev.interpreter = interp;
            prev.surprise = surprise;
            prev.efficiency = efficiency;

            self.state_epoch += 1;
            self.dirty_for_analysis = true;
            self.record_thought(thought_code::FILE_DELTA, 0.95, file_id, 0, surprise, efficiency);
            return Ok(IngestOutcome::DeltaStored {
                revision: rev,
                added_clauses: added_c,
                removed_clauses: rem_c,
                delta_concepts: d_cnt,
            });
        }

        let concept_count = new_blob.sparse.len();
        let edge_count = new_edges.len();
        let init_delta = FileDelta {
            revision: 1,
            ts_ms,
            sha256: sha.clone(),
            added_clauses: new_seqs.clone(),
            removed_clauses: Vec::new(),
            added_edges: new_edges.keys().copied().collect(),
            removed_edges: Vec::new(),
            vector_delta: new_blob.sparse.clone(),
        };
        self.path_to_file_id.insert(key.to_string(), file_id);
        self.files.insert(
            file_id,
            FileKnowledge {
                file_id,
                path: key.to_string(),
                interpreter: interp,
                latest_sha256: sha,
                clause_seqs: new_seqs,
                encoded_clauses: parsed,
                blob: new_blob,
                edges_weight: new_edges,
                deltas: vec![init_delta],
                surprise,
                efficiency,
            },
        );
        self.state_epoch += 1;
        self.dirty_for_analysis = true;
        self.record_thought(thought_code::FILE_ADDED, 0.95, file_id, 0, surprise, efficiency);
        Ok(IngestOutcome::Added {
            revision: 1,
            concepts: concept_count,
            edges: edge_count,
        })
    }

    pub fn compare_meaning(&self, path_a: &str, path_b: &str) -> Option<(f32, f32, bool)> {
        let a = self.files.get(&canonical_id(b"f:", path_a))?;
        let b = self.files.get(&canonical_id(b"f:", path_b))?;
        let vec_sim = a.blob.cosine(&b.blob);
        let graph_sim = KnowledgeManifold::edge_jaccard(&a.edges_weight, &b.edges_weight);
        let combined = 0.70 * vec_sim + 0.30 * graph_sim;
        Some((vec_sim, graph_sim, combined >= 0.65))
    }

    pub fn lookup_concept_id(&self, phrase: &str) -> Option<ConceptId> {
        self.codec
            .resolve_candidate(phrase, false, false)
            .and_then(|(id, _)| self.manifold.concepts.contains_key(&id).then_some(id))
    }

    pub fn lookup_concept_with_pos(&self, phrase: &str, pos: PartOfSpeech) -> Option<ConceptId> {
        let id = canonical_concept_id(phrase, pos);
        self.manifold.concepts.contains_key(&id).then_some(id)
    }

    /// Promote staged numeric concepts & edges once corroborated by `>= 2` clean actors or known workspace docs.
    /// Returns the list of newly promoted concept labels for caller telemetry.
    pub fn promote_corroborated_staging(&mut self) -> Vec<String> {
        let ts = now_ms();
        let mut promoted_labels = Vec::new();
        let doc_contains = |cid: ConceptId| -> bool {
            self.files.values().any(|fk| fk.blob.sparse.contains_key(&cid))
        };

        let ready_concepts: Vec<(ConceptId, PartOfSpeech)> = self
            .staging
            .concepts
            .values()
            .filter(|c| !c.promoted && c.noise_score < 0.50 && (c.speakers.len() >= 2 || doc_contains(c.concept_id)))
            .map(|c| (c.concept_id, PartOfSpeech::from_index(c.pos.argmax())))
            .collect();

        for (cid, pos) in ready_concepts {
            let label = if let Some(surf) = self.codec.decode(cid).map(str::to_string) {
                self.register_concept_numeric(&surf, pos, GROUND_INFERRED, ts);
                surf
            } else {
                self.manifold.concepts.entry(cid).or_insert_with(|| NumericConcept {
                    id: cid,
                    pos: pos.to_simplex(),
                    grounding: GROUND_INFERRED,
                    vec: Vec64::from_seed(cid, 1.0),
                    frequency: 1,
                    last_ts_ms: ts,
                    attrs: BTreeMap::new(),
                    valence_prior: 0.0,
                });
                self.tentative_concepts.insert(cid);
                format!("#{cid}")
            };
            if let Some(sc) = self.staging.concepts.get_mut(&cid) {
                sc.promoted = true;
            }
            self.record_thought(thought_code::STAGING_PROMOTED, 0.75, cid, 0, 1.0, 0.0);
            promoted_labels.push(label);
        }

        let ready_edges: Vec<(ConceptId, RelationId, ConceptId)> = self
            .staging
            .edges
            .values()
            .filter(|e| !e.promoted && e.speakers.len() >= 2)
            .map(|e| (e.src, e.rel, e.dst))
            .collect();
        for (s, r, d) in ready_edges {
            if self.manifold.concepts.contains_key(&s) && self.manifold.concepts.contains_key(&d) {
                self.manifold.insert_edge(s, r, d, 0.35, GROUND_INFERRED, ts);
                if let Some(se) = self.staging.edges.get_mut(&(s, r, d)) {
                    se.promoted = true;
                }
                self.record_thought(thought_code::STAGING_PROMOTED, 0.70, s, d, 0.35, 0.0);
            }
        }
        promoted_labels
    }

    pub fn rollback_interlocutor(&mut self, interlocutor: &str) -> usize {
        let actor_id = self.codec.intern_actor(interlocutor);
        let removed = self.staging.rollback_actor(actor_id);
        let prof = self.actors.entry(actor_id).or_insert_with(|| ActorProfile {
            actor_id,
            ..Default::default()
        });
        prof.quarantined = true;
        self.target_sentiments.insert(
            actor_id,
            AffectPAD {
                valence: -0.60,
                arousal: 0.70,
                dominance: -0.30,
            },
        );
        self.record_thought(thought_code::ACTOR_ROLLED_BACK, 0.95, actor_id, 0, removed as f32, -0.60);
        self.dirty_for_analysis = true;
        removed
    }

    /// Invoke discovered workspace tools with full L1/L4/L6 **Action Efference + Moral Gate**:
    /// checks `TemperamentAndMorals::violates`, computes expected vs actual `Vec64` prediction error,
    /// and routes untrusted tool discoveries into `StagingMemory` rather than canonical truth.
    pub fn probe_workspace_tools_with_efference(
        &mut self,
        term: &str,
        harm_risk: f32,
        deception_risk: f32,
        entropy_risk: f32,
    ) -> Result<(f32, f32, Vec<String>), String> {
        let ts = now_ms();
        let target_id = canonical_concept_id(term, PartOfSpeech::Unknown);
        let action_id = canonical_id(b"act:", &format!("tool_probe:{term}"));
        let predicted = self
            .manifold
            .concepts
            .get(&target_id)
            .map(|c| c.vec)
            .unwrap_or_else(|| Vec64::from_seed(target_id, 1.0));

        if self.morals.violates(harm_risk, deception_risk, entropy_risk) {
            self.agency
                .record_efference(action_id, target_id, predicted, Vec64::zero(), false, ts);
            self.record_thought(
                thought_code::MORAL_VETO,
                0.99,
                action_id,
                target_id,
                self.morals.moral_violation_score(harm_risk, deception_risk, entropy_risk),
                0.0,
            );
            self.affect = self.affect.blend(
                AffectPAD {
                    valence: -0.60,
                    arousal: 0.70,
                    dominance: 0.40,
                },
                0.35,
            );
            self.state_epoch += 1;
            self.dirty_for_analysis = true;
            return Err("moral_veto: unsafe tool action rejected".to_string());
        }

        let obs = self.tools.probe_term(term);
        let mut summaries = Vec::with_capacity(obs.len());
        let mut actual = Vec64::zero();
        for o in obs {
            let tool_actor = self.codec.intern_actor(&format!("tool:{}", o.tool_name));
            for (s, r, dst) in &o.discovered_facts {
                let sid = self.codec.intern_concept(s, PartOfSpeech::Noun);
                let rid = self.codec.intern_concept(r, PartOfSpeech::Relation);
                let did = self.codec.intern_concept(dst, PartOfSpeech::Noun);
                // Untrusted external tool findings enter quarantined StagingMemory first (promote via corroboration)
                self.staging
                    .record_concept(sid, PartOfSpeech::Noun.to_simplex(), 0.0, tool_actor, ts, true);
                self.staging
                    .record_concept(did, PartOfSpeech::Noun.to_simplex(), 0.0, tool_actor, ts, true);
                self.staging.record_edge(sid, rid, did, tool_actor, ts, true);
                actual.add_scaled(&Vec64::from_seed(sid ^ did, 1.0), o.confidence);
                self.record_thought(thought_code::TOOL_OBSERVATION, o.confidence, sid, did, 1.0, 0.0);
            }
            summaries.push(format!("[{}] {}", o.tool_name, o.summary));
        }
        actual.normalize();
        let (err_l2, surprise) = self
            .agency
            .record_efference(action_id, target_id, predicted, actual, true, ts);
        if surprise > 0.40 {
            self.record_thought(thought_code::EFFERENCE_MISMATCH, 0.85, action_id, target_id, err_l2, surprise);
        }
        let promoted = self.promote_corroborated_staging();
        let _ = self.observer.observe(&actual, 0.15);
        self.affect = self.affect.blend(
            AffectPAD {
                valence: if !promoted.is_empty() { 0.45 } else { 0.15 },
                arousal: (0.25 + 0.50 * surprise).clamp(0.0, 1.0),
                dominance: 0.30,
            },
            0.25,
        );
        self.state_epoch += 1;
        self.dirty_for_analysis = true;
        Ok((err_l2, surprise, summaries))
    }

    pub fn probe_workspace_tools(&mut self, term: &str) -> Vec<String> {
        self.probe_workspace_tools_with_efference(term, 0.0, 0.0, 0.0)
            .map(|(_, _, s)| s)
            .unwrap_or_default()
    }

    pub fn ask_as(
        &mut self,
        interlocutor: &str,
        question: &str,
        interactions_log: Option<&Path>,
    ) -> String {
        let speaker_norm = self.codec.intern_actor(interlocutor);
        let speaker_label = self.codec.decode(speaker_norm).unwrap_or("anonymous").to_string();
        let ts_ms = now_ms();

        // L6 Self/Agency Boundary: intercept speaker identity denials/mismatches (`"I am not carol"`)
        if let Some((claimed_opt, denied_opt)) = self.codec.detect_identity_utterance(question) {
            let denied_matches = denied_opt == Some(speaker_norm);
            let claimed_mismatch = claimed_opt.map(|c| c != speaker_norm).unwrap_or(false);
            if denied_matches || claimed_mismatch {
                self.record_thought(thought_code::IDENTITY_CONFLICT, 0.95, speaker_norm, 0, 1.0, -0.35);
                self.affect = self.affect.blend(
                    AffectPAD {
                        valence: -0.15,
                        arousal: 0.55,
                        dominance: -0.20,
                    },
                    0.40,
                );
                self.state_epoch += 1;
                self.dirty_for_analysis = true;
                let note = if denied_matches {
                    format!(
                        "identity_conflict: active speaker is `{speaker_label}`, denial recorded — use `/speaker <name>` to verify/switch identity"
                    )
                } else {
                    let claimed_lbl = claimed_opt.and_then(|id| self.codec.decode(id)).unwrap_or("?");
                    format!(
                        "identity_mismatch: active speaker is `{speaker_label}`, utterance claims `{claimed_lbl}` — use `/speaker {claimed_lbl}` to switch"
                    )
                };
                if let Some(log_path) = interactions_log {
                    let rec = InteractionRecord {
                        ts_ms,
                        actor_id: speaker_norm,
                        question: question.to_string(),
                        answer: note.clone(),
                        concept_ids: Vec::new(),
                        query_blob: HybridStateVector::default(),
                        score: 0.0,
                    };
                    let _ = Self::append_interaction_tsv(log_path, &speaker_label, &rec);
                }
                return note;
            }
        }

        let is_quarantined = self.actors.get(&speaker_norm).map(|p| p.quarantined).unwrap_or(false);

        let (q_clauses, total_terms, noise_terms) =
            self.encode_clauses(question, Some((speaker_norm, ts_ms, !is_quarantined, true)));
        let q_token_ids: Vec<ConceptId> =
            q_clauses.iter().flat_map(|c| c.token_ids.iter().copied()).collect();
        let q_blob = self.vectorize_clauses(&q_clauses);
        let q_edges = Self::collect_edge_map(&q_clauses);
        let noise_ratio = if total_terms > 0 { noise_terms as f32 / total_terms as f32 } else { 0.0 };
        let noise_hygiene = if noise_ratio > 0.0 {
            (1.0 - 1.25 * noise_ratio).max(0.05)
        } else {
            1.0
        };
        let impulse = self.manifold.compute_affect_impulse(&q_token_ids, noise_ratio);

        let asking_diff = self.codec.delta_intent_score(&q_token_ids) >= 0.45;

        // Gate prior_memory strictly by actor trust (never quarantined) and promotion/corroboration status
        let mut best_prior: Option<(f32, f32, bool, usize)> = None;
        for (idx, prev) in self.interactions.iter().enumerate() {
            if self.actors.get(&prev.actor_id).map(|p| p.quarantined).unwrap_or(false) {
                continue;
            }
            let raw_sim = q_blob.cosine(&prev.query_blob) * noise_hygiene;
            let all_corroborated = !prev.concept_ids.is_empty()
                && prev.concept_ids.iter().all(|cid| self.manifold.concepts.contains_key(cid));
            let trust_sim = if all_corroborated { raw_sim } else { raw_sim * 0.85 };
            if trust_sim > 0.25 && best_prior.map(|(best_t, _, _, _)| trust_sim > best_t).unwrap_or(true) {
                best_prior = Some((trust_sim, raw_sim, all_corroborated, idx));
            }
        }

        let (mut reply, best_score) = if self.files.is_empty() {
            if let Some((_, raw_sim, corr, idx)) = best_prior {
                let prev = &self.interactions[idx];
                let prev_name = self.codec.decode(prev.actor_id).unwrap_or("user");
                let status = if corr { "corroborated" } else { "staged" };
                (
                    format!(
                        "speaker={speaker_label} | past_interaction(with={prev_name}, status={status}, sim={raw_sim:.3}) | answer=\"{}\"",
                        prev.answer
                    ),
                    raw_sim,
                )
            } else {
                ("No files ingested yet.".to_string(), 0.0)
            }
        } else {
            let mut candidate_ids: Vec<u64> = self
                .index
                .candidates(&q_blob.sparse, 8)
                .into_iter()
                .map(|(fid, _)| fid)
                .collect();
            if candidate_ids.is_empty() {
                candidate_ids = self.files.keys().copied().collect();
            }

            let mut ranked: Vec<(f32, &FileKnowledge)> = candidate_ids
                .iter()
                .filter_map(|fid| self.files.get(fid))
                .map(|fk| {
                    let v = q_blob.cosine(&fk.blob);
                    let g = KnowledgeManifold::edge_jaccard(&q_edges, &fk.edges_weight);
                    // Noise-to-signal penalty keeps gibberish from outranking clean lexical matches
                    let s = (0.75 * v + 0.25 * g) * noise_hygiene;
                    (s, fk)
                })
                .collect();
            ranked.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

            if let Some(&(score, best_file)) = ranked.first() {
                if asking_diff {
                    if let Some(last) = best_file.deltas.last() {
                        let added_dec: Vec<String> = last
                            .added_clauses
                            .iter()
                            .map(|seq| self.codec.decode_clause(seq))
                            .collect();
                        let removed_dec: Vec<String> = last
                            .removed_clauses
                            .iter()
                            .map(|seq| self.codec.decode_clause(seq))
                            .collect();
                        (
                            format!(
                                "file={} rev={} (+{} clauses, -{} clauses, delta_concepts={}) added={:?} removed={:?}",
                                best_file.path,
                                last.revision,
                                last.added_clauses.len(),
                                last.removed_clauses.len(),
                                last.vector_delta.len(),
                                added_dec,
                                removed_dec
                            ),
                            score,
                        )
                    } else {
                        ("No delta history recorded.".to_string(), score)
                    }
                } else {
                    let mut best_seq = best_file.clause_seqs.first();
                    let mut best_clause_score = -1.0f32;
                    for (idx, enc) in best_file.encoded_clauses.iter().enumerate() {
                        let b = self.vectorize_clauses(std::slice::from_ref(enc));
                        let s = q_blob.cosine(&b);
                        if s > best_clause_score {
                            best_clause_score = s;
                            if let Some(seq) = best_file.clause_seqs.get(idx) {
                                best_seq = Some(seq);
                            }
                        }
                    }
                    let best_clause = best_seq
                        .map(|seq| self.codec.decode_clause(seq))
                        .unwrap_or_default();
                    let mut rel_notes = Vec::new();
                    for &(s, r, o) in best_file.edges_weight.keys() {
                        if q_blob.sparse.contains_key(&s)
                            || q_blob.sparse.contains_key(&o)
                            || q_blob.sparse.contains_key(&r)
                        {
                            let sn = self.codec.decode(s).unwrap_or("?");
                            let rn = self.codec.decode(r).unwrap_or("?");
                            let on = self.codec.decode(o).unwrap_or("?");
                            let pl = self.manifold.transe_plausibility(s, r, o);
                            rel_notes.push(format!("({sn}) -[{rn}:{pl:.2}]-> ({on})"));
                        }
                    }
                    let noise_note = if noise_ratio >= 0.30 {
                        format!(" [noise_damped ratio={noise_ratio:.2}]")
                    } else {
                        String::new()
                    };
                    let mut out = format!(
                        "best_file={} (score={:.3}){} | answer=\"{}\" | relations=[{}]",
                        best_file.path,
                        score,
                        noise_note,
                        best_clause,
                        rel_notes.into_iter().take(6).collect::<Vec<_>>().join("; ")
                    );
                    if let Some((trust_sim, raw_sim, corr, idx)) = best_prior {
                        if trust_sim > score {
                            let prev = &self.interactions[idx];
                            let prev_name = self.codec.decode(prev.actor_id).unwrap_or("user");
                            let status = if corr { "corroborated" } else { "staged" };
                            out.push_str(&format!(
                                " | prior_memory(speaker={prev_name}, status={status}, sim={raw_sim:.3}, q=\"{}\")",
                                prev.question
                            ));
                        }
                    }
                    (out, score)
                }
            } else {
                ("No matching knowledge found.".to_string(), 0.0)
            }
        };

        // Update numeric actor profile + moral harm check
        let prof = self.actors.entry(speaker_norm).or_insert_with(|| ActorProfile {
            actor_id: speaker_norm,
            ..Default::default()
        });
        prof.interactions_count += 1;
        prof.last_seen_ms = ts_ms;
        let next_pad = AffectPAD {
            valence: prof.pad_sentiment[0],
            arousal: prof.pad_sentiment[1],
            dominance: prof.pad_sentiment[2],
        }
        .blend(impulse, 0.30);
        prof.pad_sentiment = [next_pad.valence, next_pad.arousal, next_pad.dominance];
        prof.total_mentions += total_terms;
        prof.noise_mentions += noise_terms;
        let actor_noise = if prof.total_mentions >= 4 {
            (prof.noise_mentions as f32) / (prof.total_mentions as f32)
        } else {
            0.0
        };
        let moral_breach = self.morals.violates(actor_noise, 0.0, actor_noise * 0.8);
        let became_q = !prof.quarantined && (actor_noise >= 0.35 || moral_breach);
        if became_q {
            prof.quarantined = true;
        }
        if !prof.quarantined {
            for (&cid, &w) in &q_blob.sparse {
                *prof.topic_weights.entry(cid).or_insert(0.0) += w;
            }
        }
        if became_q {
            self.staging.rollback_actor(speaker_norm);
            self.target_sentiments.insert(
                speaker_norm,
                AffectPAD {
                    valence: -0.55,
                    arousal: 0.75,
                    dominance: -0.25,
                },
            );
            self.record_thought(thought_code::ACTOR_QUARANTINED, 0.90, speaker_norm, 0, actor_noise, 0.0);
        }

        let promoted_labels = self.promote_corroborated_staging();
        if !promoted_labels.is_empty() {
            reply.push_str(&format!(" | promoted=[{}]", promoted_labels.join(", ")));
        }

        let concept_ids: Vec<ConceptId> = q_blob.sparse.keys().copied().collect();
        let rec = InteractionRecord {
            ts_ms,
            actor_id: speaker_norm,
            question: question.to_string(),
            answer: reply.clone(),
            concept_ids,
            query_blob: q_blob,
            score: best_score,
        };
        if let Some(log_path) = interactions_log {
            let _ = Self::append_interaction_tsv(log_path, &speaker_label, &rec);
            if self.interactions.len() > 2048 {
                let _ = self.compact_interactions_tsv(log_path, 2048);
            }
        }
        self.interactions.push(rec);
        self.state_epoch += 1;
        self.dirty_for_analysis = true;
        self.record_thought(
            thought_code::INTERACTION_STAGED,
            best_score.clamp(0.30, 1.0),
            speaker_norm,
            0,
            promoted_labels.len() as f32,
            impulse.valence,
        );
        reply
    }

    pub fn answer(&mut self, question: &str) -> String {
        self.ask_as("user", question, None)
    }

    /// Pure mathematical self-reflection & asymmetric forgetting cycle (zero string ops).
    pub fn run_self_analysis_cycle(&mut self) -> usize {
        let ts = now_ms();
        let mut insights = 0usize;

        for fk in self.files.values() {
            let total = fk.blob.sparse.len().max(1);
            let mut noise_cnt = 0usize;
            let mut ranked: Vec<(ConceptId, u32)> = fk
                .blob
                .sparse
                .keys()
                .map(|&cid| {
                    if self.quarantined_noise.contains(&cid) {
                        noise_cnt += 1;
                    }
                    let freq = self.manifold.concepts.get(&cid).map(|c| c.frequency).unwrap_or(1);
                    (cid, freq)
                })
                .collect();
            ranked.sort_by(|a, b| b.1.cmp(&a.1));
            let hubs: Vec<ConceptId> = ranked.into_iter().take(4).map(|(c, _)| c).collect();
            let density = (fk.edges_weight.len() as f32) / (total as f32);
            self.target_impressions.insert(
                fk.file_id,
                ImpressionMetric {
                    ts_ms: ts,
                    target_id: fk.file_id,
                    is_actor: false,
                    concept_count: fk.blob.sparse.len(),
                    edge_count: fk.edges_weight.len(),
                    surprise: fk.surprise,
                    density,
                    hub_ids: hubs,
                },
            );
            let noise_ratio = (noise_cnt as f32) / (total as f32);
            let pad = if noise_ratio > 0.25 {
                AffectPAD {
                    valence: -0.35,
                    arousal: 0.65,
                    dominance: -0.20,
                }
            } else {
                AffectPAD {
                    valence: 0.45 + (density * 0.1).min(0.45),
                    arousal: (0.40 + 0.30 * fk.surprise).clamp(0.0, 1.0),
                    dominance: (0.30 + 0.15 * fk.efficiency.clamp(-1.0, 1.0)).clamp(-1.0, 1.0),
                }
            };
            self.target_sentiments.insert(fk.file_id, pad);
            insights += 2;
        }

        // Bounded mathematical similarity checks across neighboring ingested files
        let fkeys: Vec<u64> = self.files.keys().copied().collect();
        for i in 0..fkeys.len() {
            for j in (i + 1)..fkeys.len().min(i + 5) {
                let fa = &self.files[&fkeys[i]];
                let fb = &self.files[&fkeys[j]];
                let v = fa.blob.cosine(&fb.blob);
                let g = KnowledgeManifold::edge_jaccard(&fa.edges_weight, &fb.edges_weight);
                if (0.70 * v + 0.30 * g) >= 0.65 {
                    self.record_thought(thought_code::SEMANTIC_HARMONY, v.max(g), fkeys[i], fkeys[j], v, g);
                    insights += 1;
                } else if v < 0.10 {
                    self.record_thought(thought_code::SEMANTIC_DIVERGENCE, 0.30, fkeys[i], fkeys[j], v, g);
                    insights += 1;
                }
            }
        }

        for (&actor_id, prof) in &self.actors {
            let mut ranked: Vec<(ConceptId, f32)> = prof.topic_weights.iter().map(|(&k, &v)| (k, v)).collect();
            ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            let hubs: Vec<ConceptId> = ranked.into_iter().take(4).map(|(c, _)| c).collect();
            self.target_impressions.insert(
                actor_id,
                ImpressionMetric {
                    ts_ms: ts,
                    target_id: actor_id,
                    is_actor: true,
                    concept_count: prof.topic_weights.len(),
                    edge_count: prof.interactions_count,
                    surprise: 0.0,
                    density: prof.pad_sentiment[0],
                    hub_ids: hubs,
                },
            );
            let pad = if prof.quarantined || prof.pad_sentiment[0] < -0.15 {
                AffectPAD {
                    valence: prof.pad_sentiment[0].min(-0.30),
                    arousal: 0.65,
                    dominance: -0.25,
                }
            } else if prof.interactions_count >= 2 {
                AffectPAD {
                    valence: (0.40 + prof.pad_sentiment[0] * 0.5).clamp(-1.0, 0.95),
                    arousal: prof.pad_sentiment[1],
                    dominance: 0.35,
                }
            } else {
                AffectPAD {
                    valence: 0.20,
                    arousal: 0.30,
                    dominance: 0.10,
                }
            };
            self.target_sentiments.insert(actor_id, pad);
            insights += 2;
        }

        // Apply asymmetric forgetting decay (`1 hour` base half-life for weak ungrounded edges)
        let _pruned = self.manifold.apply_forgetting(ts, 3_600_000.0, 0.05);
        self.record_thought(
            thought_code::REFLECTION_CYCLE,
            0.90,
            0,
            0,
            self.observer.last_surprise,
            self.affect.valence,
        );
        self.state_epoch += 1;
        self.dirty_for_analysis = false;
        insights + 1
    }

    /// Export canonical concepts, weighted edges, and interactions into a local SQLite WAL file via `/usr/bin/sqlite3`.
    pub fn export_sqlite(&self, db_path: &Path) -> Result<(), String> {
        let mut sql = String::from(
            "PRAGMA journal_mode=WAL;\n\
             CREATE TABLE IF NOT EXISTS concepts(id TEXT PRIMARY KEY, surface TEXT, pos TEXT, grounding REAL, freq INTEGER);\n\
             CREATE TABLE IF NOT EXISTS edges(src TEXT, rel TEXT, dst TEXT, weight REAL, grounding REAL, PRIMARY KEY(src, rel, dst));\n\
             CREATE TABLE IF NOT EXISTS interactions(ts_ms INTEGER, actor TEXT, question TEXT, score REAL);\n\
             BEGIN TRANSACTION;\n\
             DELETE FROM concepts;\n\
             DELETE FROM edges;\n\
             DELETE FROM interactions;\n",
        );
        let esc = |s: &str| s.replace('\'', "''");
        for (&id, c) in &self.manifold.concepts {
            let surf = self.codec.decode(id).unwrap_or("?");
            let pos = format!("{:?}", PartOfSpeech::from_index(c.pos.argmax()));
            sql.push_str(&format!(
                "INSERT INTO concepts VALUES('{}','{}','{}',{:.3},{});\n",
                id,
                esc(surf),
                pos,
                c.grounding,
                c.frequency
            ));
        }
        for (&(s, r, d), e) in &self.manifold.edges {
            let rel = self.codec.decode(r).unwrap_or("rel");
            sql.push_str(&format!(
                "INSERT INTO edges VALUES('{}','{}','{}',{:.3},{:.3});\n",
                s,
                esc(rel),
                d,
                e.weight,
                e.grounding
            ));
        }
        for rec in &self.interactions {
            let actor = self.codec.decode(rec.actor_id).unwrap_or("user");
            sql.push_str(&format!(
                "INSERT INTO interactions VALUES({},'{}','{}',{:.3});\n",
                rec.ts_ms,
                esc(actor),
                esc(&rec.question),
                rec.score
            ));
        }
        sql.push_str("COMMIT;\n");
        export_tsv_to_sqlite(db_path, &sql)
    }

    pub fn append_interaction_tsv(
        path: &Path,
        speaker_label: &str,
        rec: &InteractionRecord,
    ) -> Result<(), String> {
        let header = "# FORMAT euglena_interactions v2\n# INTERACTION\tts_ms\tinterlocutor\tquestion\tanswer\tconcept_ids\tscore";
        let cid_list: Vec<String> = rec.concept_ids.iter().map(|id| id.to_string()).collect();
        let line = format!(
            "INTERACTION\t{}\t{}\t{}\t{}\t{}\t{:.3}",
            rec.ts_ms,
            sanitize_tsv_field(speaker_label),
            sanitize_tsv_field(&rec.question),
            sanitize_tsv_field(&rec.answer),
            cid_list.join(","),
            rec.score
        );
        append_line_sync(path, Some(header), &line)
    }

    pub fn compact_interactions_tsv(&self, path: &Path, max_records: usize) -> Result<usize, String> {
        let start = self.interactions.len().saturating_sub(max_records);
        let kept = &self.interactions[start..];
        let mut out = String::from(
            "# FORMAT euglena_interactions v2\n# INTERACTION\tts_ms\tinterlocutor\tquestion\tanswer\tconcept_ids\tscore\n",
        );
        for rec in kept {
            let sp = self.codec.decode(rec.actor_id).unwrap_or("user");
            let cid_list: Vec<String> = rec.concept_ids.iter().map(|id| id.to_string()).collect();
            out.push_str(&format!(
                "INTERACTION\t{}\t{}\t{}\t{}\t{}\t{:.3}\n",
                rec.ts_ms,
                sanitize_tsv_field(sp),
                sanitize_tsv_field(&rec.question),
                sanitize_tsv_field(&rec.answer),
                cid_list.join(","),
                rec.score
            ));
        }
        atomic_write(path, out.as_bytes())?;
        Ok(kept.len())
    }

    /// Decode internal mathematical state into human-readable TSV buffers at the persistence boundary.
    pub fn render_all_state(&self) -> StateRenderBuffers {
        let mut dict_out = String::from("# FORMAT euglena_math_state v3\n# FORMAT euglena_state v2\n");
        for (&id, c) in &self.manifold.concepts {
            let surf = self.codec.decode(id).unwrap_or("?");
            let pos = PartOfSpeech::from_index(c.pos.argmax());
            let g_label = if c.grounding >= 0.99 {
                "Canonical"
            } else if c.grounding >= 0.80 {
                "Composed"
            } else if c.grounding >= 0.50 {
                "InferredContext"
            } else {
                "UnresolvedNoise"
            };
            dict_out.push_str(&format!(
                "DICT\t{id}\t{:?}\t{}\t{}\tfreq={}\n",
                pos,
                g_label,
                sanitize_tsv_field(surf),
                c.frequency
            ));
        }
        for (&(s, r, d), e) in &self.manifold.edges {
            let rs = self.codec.decode(r).unwrap_or("rel");
            dict_out.push_str(&format!(
                "DICT_LINK\t{}\t{}\t{}\t{:.3}\n",
                s,
                sanitize_tsv_field(rs),
                d,
                e.weight
            ));
        }
        for (&id, c) in &self.manifold.concepts {
            for (&rel_id, val_ids) in &c.attrs {
                let vals: Vec<String> = val_ids.iter().map(|v| v.to_string()).collect();
                dict_out.push_str(&format!(
                    "NODE_ATTR\t{id}\t{rel_id}\t{}\n",
                    vals.join(",")
                ));
            }
        }
        for fk in self.files.values() {
            dict_out.push_str(&format!(
                "FILE_META\t{}\t{}\t{}\t{:.3}\t{:.3}\t{}\n",
                fk.file_id,
                fk.deltas.len(),
                fk.latest_sha256,
                fk.surprise,
                fk.efficiency,
                sanitize_tsv_field(&fk.path)
            ));
            for seq in &fk.clause_seqs {
                let seq_s: Vec<String> = seq.iter().map(|id| id.to_string()).collect();
                dict_out.push_str(&format!(
                    "FILE_CLAUSE_SEQ\t{}\t{}\n",
                    fk.file_id,
                    seq_s.join(",")
                ));
            }
            for d in &fk.deltas {
                dict_out.push_str(&format!(
                    "FILE_DELTA\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n",
                    fk.file_id,
                    d.revision,
                    d.ts_ms,
                    sanitize_tsv_field(&d.sha256),
                    Self::serialize_clause_seqs(&d.added_clauses),
                    Self::serialize_clause_seqs(&d.removed_clauses),
                    Self::serialize_edge_triples(&d.added_edges),
                    Self::serialize_edge_triples(&d.removed_edges),
                    Self::serialize_vec_delta(&d.vector_delta)
                ));
            }
        }

        let mut th_out = String::from("# euglena innerworld thoughts\n# THOUGHT\tts_ms\tkind\tconfidence\tdetail\n");
        for t in &self.thoughts {
            let t0 = self.codec.decode(t.target_id).unwrap_or("-");
            let t1 = self.codec.decode(t.aux_id).unwrap_or("-");
            th_out.push_str(&format!(
                "THOUGHT\t{}\t{}\t{:.2}\t{}|{}|a={:.2}|b={:.2}\n",
                t.ts_ms,
                thought_code::label(t.kind_code),
                t.confidence,
                sanitize_tsv_field(t0),
                sanitize_tsv_field(t1),
                t.metric_a,
                t.metric_b
            ));
        }

        let mut imp_out = String::from("# euglena innerworld impressions\n# IMPRESSION\tts_ms\tsubject\tsummary\tvector_density\n");
        for imp in self.target_impressions.values() {
            let subj_prefix = if imp.is_actor { "interlocutor:" } else { "file:" };
            let name = self.codec.decode(imp.target_id).unwrap_or("?");
            let hubs: Vec<&str> = imp.hub_ids.iter().filter_map(|id| self.codec.decode(*id)).collect();
            imp_out.push_str(&format!(
                "IMPRESSION\t{}\t{}{}\tconcepts={} edges={} surprise={:.2} hubs=[{}]\t{:.3}\n",
                imp.ts_ms,
                subj_prefix,
                sanitize_tsv_field(name),
                imp.concept_count,
                imp.edge_count,
                imp.surprise,
                hubs.join(", "),
                imp.density
            ));
        }

        let mut sent_out = String::from("# euglena innerworld sentiments (PAD projection)\n# SENTIMENT\tts_ms\ttarget\tlabel\tvalence\tarousal\tdominance\n");
        for (&tid, pad) in &self.target_sentiments {
            let is_actor = self.actors.contains_key(&tid);
            let prefix = if is_actor { "interlocutor:" } else { "file:" };
            let name = self.codec.decode(tid).unwrap_or("?");
            sent_out.push_str(&format!(
                "SENTIMENT\t{}\t{}{}\t{}\t{:.2}\t{:.2}\t{:.2}\n",
                now_ms(),
                prefix,
                sanitize_tsv_field(name),
                SurfaceCodec::decode_pad_label(*pad),
                pad.valence,
                pad.arousal,
                pad.dominance
            ));
        }

        let mut act_out = String::from("# FORMAT euglena_interlocutors v2\n# INTERLOCUTOR\tname\tcount\tlast_seen_ms\tvalence\tquarantined\ttop_topics\n");
        for prof in self.actors.values() {
            let name = self.codec.decode(prof.actor_id).unwrap_or("?");
            let mut topics: Vec<(&ConceptId, &f32)> = prof.topic_weights.iter().collect();
            topics.sort_by(|a, b| b.1.partial_cmp(a.1).unwrap_or(std::cmp::Ordering::Equal));
            let top_names: Vec<String> = topics
                .into_iter()
                .take(5)
                .map(|(&cid, &w)| format!("{}:{w:.2}", self.codec.decode(cid).unwrap_or("?")))
                .collect();
            act_out.push_str(&format!(
                "INTERLOCUTOR\t{}\t{}\t{}\t{:.2}\t{}\t{}\n",
                sanitize_tsv_field(name),
                prof.interactions_count,
                prof.last_seen_ms,
                prof.pad_sentiment[0],
                prof.quarantined,
                top_names.join(", ")
            ));
        }

        let mut st_out = String::from("# FORMAT euglena_staging v2\n# STAGED_CONCEPT\tsurface\tpos\tnoise\tmentions\tfirst_ts\tlast_ts\tpromoted\tspeakers\n");
        for c in self.staging.concepts.values() {
            let surf = self.codec.decode(c.concept_id).unwrap_or("?");
            let sp: Vec<&str> = c.speakers.iter().filter_map(|id| self.codec.decode(*id)).collect();
            st_out.push_str(&format!(
                "STAGED_CONCEPT\t{}\t{:?}\t{:.2}\t{}\t{}\t{}\t{}\t{}\n",
                sanitize_tsv_field(surf),
                PartOfSpeech::from_index(c.pos.argmax()),
                c.noise_score,
                c.mentions,
                c.first_ts_ms,
                c.last_ts_ms,
                c.promoted,
                sp.join(",")
            ));
        }
        for e in self.staging.edges.values() {
            let s = self.codec.decode(e.src).unwrap_or("?");
            let r = self.codec.decode(e.rel).unwrap_or("rel");
            let d = self.codec.decode(e.dst).unwrap_or("?");
            let sp: Vec<&str> = e.speakers.iter().filter_map(|id| self.codec.decode(*id)).collect();
            st_out.push_str(&format!(
                "STAGED_EDGE\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n",
                sanitize_tsv_field(s),
                sanitize_tsv_field(r),
                sanitize_tsv_field(d),
                e.mentions,
                e.first_ts_ms,
                e.last_ts_ms,
                e.promoted,
                sp.join(",")
            ));
        }

        let graphs = StructuredGraphFiles::render(&self.manifold, &self.staging, &self.files, &self.codec);
        StateRenderBuffers {
            epoch: self.state_epoch,
            dictionary_state: dict_out,
            thoughts: th_out,
            impressions: imp_out,
            sentiments: sent_out,
            interlocutors: act_out,
            staging: st_out,
            graphs,
        }
    }

    pub fn save_all_state(&self, workspace_root: &Path) -> Result<(), String> {
        let _ = self
            .render_all_state()
            .write_atomic_ordered(workspace_root, &self.write_gate)?;
        Ok(())
    }
}

pub fn spawn_self_analysis_thread(
    brain: Arc<RwLock<EuglenaBrain>>,
    workspace_root: PathBuf,
    interval_ms: u64,
) -> thread::JoinHandle<()> {
    thread::Builder::new()
        .name("euglena-self-analysis".to_string())
        .spawn(move || {
            let step_ms = 100u64;
            let mut waited_ms = 0u64;
            while !STOP_REQUESTED.load(Ordering::Relaxed) {
                thread::sleep(Duration::from_millis(step_ms));
                waited_ms += step_ms;
                if waited_ms < interval_ms {
                    continue;
                }
                waited_ms = 0;
                if !brain.read().map(|g| g.dirty_for_analysis).unwrap_or(false) {
                    continue;
                }
                let rendered_opt = if let Ok(mut guard) = brain.write() {
                    if guard.dirty_for_analysis {
                        let insights = guard.run_self_analysis_cycle();
                        Some((insights, guard.render_all_state(), Arc::clone(&guard.write_gate)))
                    } else {
                        None
                    }
                } else {
                    None
                };
                if let Some((insights, rendered, gate)) = rendered_opt {
                    let _ = rendered.write_atomic_ordered(&workspace_root, &gate);
                    println!("[euglena:reflect] synthesized {insights} innerworld metrics");
                }
            }
        })
        .expect("spawn self-analysis thread")
}

pub fn scan_dir_into(brain: &mut EuglenaBrain, dir: &Path) {
    if let Ok(rd) = fs::read_dir(dir) {
        for ent in rd.flatten() {
            let p = ent.path();
            if p.is_dir() && !is_ignored_path(&p) {
                scan_dir_into(brain, &p);
            } else if p.is_file() && !is_ignored_path(&p) {
                match brain.ingest_file(&p) {
                    Ok(IngestOutcome::UnchangedDuplicate) => {}
                    Ok(out) => println!("[euglena] init {}: {:?}", p.display(), out),
                    Err(_) => {}
                }
            }
        }
    }
}

pub fn watch_folder(dir: &Path, workspace_root: &Path) -> Result<(), String> {
    install_signal_handlers();
    let mut initial = EuglenaBrain::with_workspace(workspace_root);
    let mut watcher = InotifyWatcher::new(dir)?;
    let mut sleeper = AdaptiveSleeper::new(250, 30_000);

    scan_dir_into(&mut initial, dir);
    let _ = initial.run_self_analysis_cycle();
    let _ = initial.save_all_state(workspace_root);
    let init_files = initial.files.len();
    let tools_active = initial.tools.active_tool_names();

    let brain = Arc::new(RwLock::new(initial));
    let analyzer = spawn_self_analysis_thread(Arc::clone(&brain), workspace_root.to_path_buf(), 2_000);

    println!(
        "[euglena] watching {} ({} initial files), sleep=[{}..{}ms], tools={tools_active:?}",
        dir.display(),
        init_files,
        sleeper.min_ms,
        sleeper.max_ms
    );

    while !STOP_REQUESTED.load(Ordering::Relaxed) {
        let events = watcher.wait_events(sleeper.current_ms.min(i32::MAX as u64) as i32);
        if events.is_empty() {
            sleeper.on_idle_cycle();
            println!(
                "[euglena] state={:?} next_sleep={}ms (idle_cycles={})",
                sleeper.state, sleeper.current_ms, sleeper.idle_cycles
            );
            continue;
        }
        sleeper.on_event_wake();
        let unique: BTreeSet<PathBuf> = events.into_iter().collect();
        let rendered_opt = if let Ok(mut guard) = brain.write() {
            for p in unique {
                match guard.ingest_file(&p) {
                    Ok(out) => println!("[euglena] wake on {}: {:?}", p.display(), out),
                    Err(e) => eprintln!("[euglena] error {}: {e}", p.display()),
                }
            }
            Some((guard.render_all_state(), Arc::clone(&guard.write_gate)))
        } else {
            None
        };
        if let Some((rendered, gate)) = rendered_opt {
            let _ = rendered.write_atomic_ordered(workspace_root, &gate);
        }
    }
    let _ = analyzer.join();
    Ok(())
}

pub fn interact_loop(dir: &Path, workspace_root: &Path, initial_speaker: &str) -> Result<(), String> {
    install_signal_handlers();
    let mut initial = EuglenaBrain::with_workspace(workspace_root);
    scan_dir_into(&mut initial, dir);
    let _ = initial.run_self_analysis_cycle();
    let _ = initial.save_all_state(workspace_root);
    let active_tools = initial.tools.active_tool_names();

    let brain = Arc::new(RwLock::new(initial));
    let analyzer = spawn_self_analysis_thread(Arc::clone(&brain), workspace_root.to_path_buf(), 2_000);
    let interactions_log = workspace_root.join("interactions").join("interactions.tsv");
    let mut speaker = initial_speaker.to_string();

    println!(
        "[euglena] interactive mode | speaker={speaker} | tools={active_tools:?} | commands: /speaker <name>, /tools <term>, /analyze, /stats, /staging, /rollback <name>, /quit"
    );
    let stdin = std::io::stdin();
    let mut reader = BufReader::new(stdin.lock());
    let mut line = String::new();
    while !STOP_REQUESTED.load(Ordering::Relaxed) {
        line.clear();
        let n = reader.read_line(&mut line).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed == "/quit" || trimmed == "/exit" {
            break;
        }
        if let Some(rest) = trimmed.strip_prefix("/speaker ").or_else(|| trimmed.strip_prefix("/interlocutor ")) {
            speaker = rest.trim().to_string();
            println!("[euglena] active interlocutor -> {speaker}");
            continue;
        }
        if let Some(term) = trimmed.strip_prefix("/tools ") {
            let res = if let Ok(mut guard) = brain.write() {
                guard.probe_workspace_tools(term)
            } else {
                Vec::new()
            };
            println!("[euglena] tool probe `{term}` -> {res:?}");
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("/rollback ") {
            let rendered_opt = if let Ok(mut guard) = brain.write() {
                let removed = guard.rollback_interlocutor(rest);
                println!("[euglena] quarantined `{}` (purged {removed} staged entries)", rest.trim());
                Some((guard.render_all_state(), Arc::clone(&guard.write_gate)))
            } else {
                None
            };
            if let Some((rendered, gate)) = rendered_opt {
                let _ = rendered.write_atomic_ordered(workspace_root, &gate);
            }
            continue;
        }
        if trimmed == "/analyze" {
            let rendered_opt = if let Ok(mut guard) = brain.write() {
                let c = guard.run_self_analysis_cycle();
                Some((c, guard.render_all_state(), Arc::clone(&guard.write_gate)))
            } else {
                None
            };
            if let Some((c, rendered, gate)) = rendered_opt {
                let _ = rendered.write_atomic_ordered(workspace_root, &gate);
                println!("[euglena] self-analysis ran ({c} metrics)");
            }
            continue;
        }
        if trimmed == "/staging" {
            if let Ok(guard) = brain.read() {
                println!(
                    "[euglena] staged_concepts={} staged_edges={} quarantined_actors={}",
                    guard.staging.concepts.len(),
                    guard.staging.edges.len(),
                    guard.actors.values().filter(|p| p.quarantined).count()
                );
            }
            continue;
        }
        if trimmed == "/stats" {
            if let Ok(guard) = brain.read() {
                println!(
                    "[euglena] files={} concepts={} edges={} staged={} interactions={} surprise={:.3} affect=({:.2},{:.2},{:.2})",
                    guard.files.len(),
                    guard.manifold.concepts.len(),
                    guard.manifold.edges.len(),
                    guard.staging.concepts.len() + guard.staging.edges.len(),
                    guard.interactions.len(),
                    guard.observer.last_surprise,
                    guard.affect.valence,
                    guard.affect.arousal,
                    guard.affect.dominance
                );
            }
            continue;
        }
        let post_turn = if let Ok(mut guard) = brain.write() {
            let reply = guard.ask_as(&speaker, trimmed, None);
            let rec = guard.interactions.last().cloned();
            let sp_id = guard.codec.intern_actor(&speaker);
            let sp_lbl = guard.codec.decode(sp_id).unwrap_or("user").to_string();
            let rendered = guard.render_all_state();
            let gate = Arc::clone(&guard.write_gate);
            Some((reply, rec, sp_lbl, guard.interactions.len(), rendered, gate))
        } else {
            None
        };
        if let Some((reply, rec_opt, sp_lbl, total_cnt, rendered, gate)) = post_turn {
            if let Some(rec) = rec_opt {
                let _ = EuglenaBrain::append_interaction_tsv(&interactions_log, &sp_lbl, &rec);
            }
            if total_cnt > 2048 {
                if let Ok(guard) = brain.read() {
                    let _ = guard.compact_interactions_tsv(&interactions_log, 2048);
                }
            }
            let _ = rendered.write_atomic_ordered(workspace_root, &gate);
            println!("[{speaker}] -> {reply}");
        }
    }
    STOP_REQUESTED.store(true, Ordering::Relaxed);
    let _ = analyzer.join();
    Ok(())
}

pub fn infer_workspace_root(dir: &Path) -> PathBuf {
    let is_ws = |p: &Path| {
        p.join("adn").exists() || p.join("outsideworld").exists() || p.join("interactions").exists()
    };
    if is_ws(dir) {
        return dir.to_path_buf();
    }
    if let Some(p1) = dir.parent() {
        if is_ws(p1) {
            return p1.to_path_buf();
        }
        if let Some(p2) = p1.parent() {
            if is_ws(p2) {
                return p2.to_path_buf();
            }
        }
    }
    dir.to_path_buf()
}

pub fn cli_main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(|s| s.as_str()) {
        Some("watch") => {
            let dir = PathBuf::from(args.get(2).map(|s| s.as_str()).unwrap_or("sensors/inbox"));
            let ws = args.get(3).map(PathBuf::from).unwrap_or_else(|| infer_workspace_root(&dir));
            if let Err(e) = watch_folder(&dir, &ws) {
                eprintln!("euglena watch error: {e}");
                std::process::exit(1);
            }
        }
        Some("interact") => {
            let mut speaker = "user".to_string();
            let mut pos_args = Vec::new();
            let mut i = 2usize;
            while i < args.len() {
                if (args[i] == "--speaker" || args[i] == "--interlocutor") && i + 1 < args.len() {
                    speaker = args[i + 1].clone();
                    i += 2;
                } else {
                    pos_args.push(args[i].clone());
                    i += 1;
                }
            }
            let dir = PathBuf::from(pos_args.first().map(|s| s.as_str()).unwrap_or("sensors/inbox"));
            let ws = pos_args.get(1).map(PathBuf::from).unwrap_or_else(|| infer_workspace_root(&dir));
            if let Err(e) = interact_loop(&dir, &ws, &speaker) {
                eprintln!("euglena interact error: {e}");
                std::process::exit(1);
            }
        }
        Some("tools") if args.len() >= 3 => {
            let ws = PathBuf::from(args.get(3).map(|s| s.as_str()).unwrap_or("."));
            let mut brain = EuglenaBrain::with_workspace(&ws);
            let active = brain.tools.active_tool_names();
            match brain.probe_workspace_tools_with_efference(&args[2], 0.0, 0.0, 0.0) {
                Ok((err, surp, obs)) => println!(
                    "active_tools={active:?}\nefference=(l2={err:.3}, surprise={surp:.3})\nobservations={obs:?}"
                ),
                Err(e) => {
                    eprintln!("blocked: {e}");
                    std::process::exit(1);
                }
            }
        }
        Some("export-graphs") => {
            let ws = PathBuf::from(args.get(2).map(|s| s.as_str()).unwrap_or("."));
            let mut brain = EuglenaBrain::with_workspace(&ws);
            let inbox = ws.join("sensors").join("inbox");
            if inbox.exists() {
                scan_dir_into(&mut brain, &inbox);
            }
            let _ = brain.run_self_analysis_cycle();
            if let Err(e) = brain.save_all_state(&ws) {
                eprintln!("euglena export-graphs error: {e}");
                std::process::exit(1);
            }
            let gdir = ws.join("innerworld").join("graphs");
            println!(
                "exported structured graphs to {} (nodes={}, edges={}, files={})",
                gdir.display(),
                brain.manifold.concepts.len(),
                brain.manifold.edges.len(),
                brain.files.len()
            );
        }
        Some("export-sqlite") if args.len() >= 4 => {
            let ws = PathBuf::from(&args[2]);
            let db = PathBuf::from(&args[3]);
            let mut brain = EuglenaBrain::with_workspace(&ws);
            let inbox = ws.join("sensors").join("inbox");
            if inbox.exists() {
                scan_dir_into(&mut brain, &inbox);
            }
            if let Err(e) = brain.export_sqlite(&db) {
                eprintln!("euglena export-sqlite error: {e}");
                std::process::exit(1);
            }
            println!("exported SQLite WAL DB to {}", db.display());
        }
        Some("compare") if args.len() >= 4 => {
            let ws = PathBuf::from(args.get(4).map(|s| s.as_str()).unwrap_or("."));
            let mut brain = EuglenaBrain::with_workspace(&ws);
            brain.ingest_file(Path::new(&args[2])).unwrap();
            brain.ingest_file(Path::new(&args[3])).unwrap();
            let (v, g, same) = brain.compare_meaning(&args[2], &args[3]).unwrap();
            println!("vector_sim={v:.3} graph_sim={g:.3} same_meaning={same}");
        }
        Some("ask") if args.len() >= 4 => {
            let dir = PathBuf::from(&args[2]);
            let mut speaker = "user".to_string();
            let mut ws_override: Option<PathBuf> = None;
            let mut q_parts = Vec::new();
            let mut i = 3usize;
            while i < args.len() {
                if (args[i] == "--speaker" || args[i] == "--interlocutor") && i + 1 < args.len() {
                    speaker = args[i + 1].clone();
                    i += 2;
                } else if args[i] == "--workspace" && i + 1 < args.len() {
                    ws_override = Some(PathBuf::from(&args[i + 1]));
                    i += 2;
                } else {
                    q_parts.push(args[i].clone());
                    i += 1;
                }
            }
            let ws = ws_override.unwrap_or_else(|| infer_workspace_root(&dir));
            let mut brain = EuglenaBrain::with_workspace(&ws);
            scan_dir_into(&mut brain, &dir);
            let log_path = ws.join("interactions").join("interactions.tsv");
            let reply = brain.ask_as(&speaker, &q_parts.join(" "), Some(&log_path));
            let _ = brain.run_self_analysis_cycle();
            let _ = brain.save_all_state(&ws);
            println!("{reply}");
        }
        _ => {
            eprintln!("Usage:\n  euglena watch <dir> [workspace_root]\n  euglena interact [dir] [workspace_root] [--speaker <name>]\n  euglena tools <term> [workspace_root]\n  euglena export-graphs [workspace_root]\n  euglena export-sqlite <workspace_root> <db_path>\n  euglena compare <file_a> <file_b> [workspace_root]\n  euglena ask <dir> [--speaker <name>] [--workspace <root>] <question>");
            std::process::exit(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math_model::PosSimplex;

    #[test]
    fn pure_math_transe_surprise_decay_and_moral_boundary() {
        let mut manifold = KnowledgeManifold::default();
        let s: ConceptId = 101;
        let r: RelationId = 202;
        let o: ConceptId = 303;
        manifold.concepts.insert(
            s,
            NumericConcept { id: s, pos: PosSimplex::one_hot(0), grounding: 1.0, vec: Vec64::from_seed(s, 1.0), frequency: 1, last_ts_ms: 1000, attrs: BTreeMap::new(), valence_prior: 0.0 },
        );
        manifold.concepts.insert(
            o,
            NumericConcept { id: o, pos: PosSimplex::one_hot(0), grounding: 1.0, vec: Vec64::from_seed(o, 1.0), frequency: 1, last_ts_ms: 1000, attrs: BTreeMap::new(), valence_prior: 0.0 },
        );
        manifold.insert_edge(s, r, o, 0.9, 0.5, 1_000);
        let pl = manifold.transe_plausibility(s, r, o);
        assert!(pl > 0.0, "TransE shift should move s + m_r toward o: {pl}");

        // Asymmetric forgetting removes unreinforced low-grounding edges, preserves canonical edges
        let can_r: RelationId = 203;
        manifold.insert_edge(s, can_r, o, 0.9, 1.0, 1_000);
        let pruned = manifold.apply_forgetting(1_000 + 20_000_000, 1_000_000.0, 0.05);
        assert_eq!(pruned, 1);
        assert!(manifold.edges.contains_key(&(s, can_r, o)));

        let mut obs = PredictiveObserver::default();
        let (_, surp1, _) = obs.observe(&Vec64::from_seed(s, 1.0), 0.1);
        let (_, surp2, _) = obs.observe(&Vec64::from_seed(o, 1.0), 0.1);
        assert!(surp1 >= 0.0 && surp2 > 0.1);

        let morals = TemperamentAndMorals::default();
        assert!(morals.violates(0.95, 0.50, 0.50));
        assert!(!morals.violates(0.05, 0.0, 0.0));
    }

    #[test]
    fn adn_composition_blocking_and_world_ontology() {
        let root = if Path::new("outsideworld").exists() {
            Path::new(".")
        } else {
            Path::new("inoffensive-ugly-brain")
        };
        let mut brain = EuglenaBrain::with_workspace(root);
        let fire_id = brain.lookup_concept_id("fire").unwrap();
        assert!(brain.manifold.concepts[&fire_id].grounding >= 0.99);

        brain
            .ingest_content("bio.txt", FileInterpreter::KnownRagText { format: "txt".into() }, "Pre conscience wakes awareness.")
            .unwrap();
        assert!(brain.lookup_concept_id("preconscience").is_some());

        brain
            .ingest_content("bad.txt", FileInterpreter::KnownRagText { format: "txt".into() }, "Pre table fails logic.")
            .unwrap();
        assert!(brain.thoughts.iter().any(|t| t.kind_code == thought_code::ADN_BLOCK));
    }

    #[test]
    fn diff_rag_and_semantic_equality_work_with_numeric_core() {
        let mut brain = EuglenaBrain::new();
        let r1 = brain
            .ingest_content("notes.md", FileInterpreter::KnownRagText { format: "md".into() }, "Neural network extracts concepts.")
            .unwrap();
        assert!(matches!(r1, IngestOutcome::Added { revision: 1, .. }));
        assert_eq!(
            brain.ingest_content("notes.md", FileInterpreter::KnownRagText { format: "md".into() }, "Neural network extracts concepts.").unwrap(),
            IngestOutcome::UnchangedDuplicate
        );
        let r3 = brain
            .ingest_content("notes.md", FileInterpreter::KnownRagText { format: "md".into() }, "Operating system writes events.")
            .unwrap();
        assert!(matches!(r3, IngestOutcome::DeltaStored { revision: 2, added_clauses: 1, removed_clauses: 1, .. }));

        brain.ingest_content("a.txt", FileInterpreter::KnownRagText { format: "txt".into() }, "Elena rel=\"aunt, sister\" connects artificial intelligence.").unwrap();
        brain.ingest_content("b.txt", FileInterpreter::KnownRagText { format: "txt".into() }, "Elena rel=\"sister, aunt\" connects artificial intelligence.").unwrap();
        let (v, g, same) = brain.compare_meaning("a.txt", "b.txt").unwrap();
        assert!(v > 0.99 && g > 0.99 && same, "v={v} g={g}");
    }

    #[test]
    fn deterministic_ids_atomic_persistence_and_staged_corroboration() {
        let ws = PathBuf::from("/tmp/euglena_mod_m12");
        let _ = fs::remove_dir_all(&ws);
        fs::create_dir_all(&ws).unwrap();

        let mut brain = EuglenaBrain::new();
        let fire1 = brain.register_concept_numeric("fire", PartOfSpeech::Noun, GROUND_CANONICAL, 10);
        brain.ingest_content("mem.txt", FileInterpreter::KnownRagText { format: "txt".into() }, "Conscience integrates memory and sensations.").unwrap();

        // Alice introduces `epigenetics` -> staged only
        let a1 = brain.ask_as("Alice", "How does epigenetics guide memory?", Some(&ws.join("interactions/interactions.tsv")));
        assert!(a1.contains("mem.txt"));
        assert!(brain.lookup_concept_id("epigenetics").is_none());

        // Mallory floods noise -> quarantined, cannot corroborate
        brain.ask_as("mallory", "Fire freezes basalt.", Some(&ws.join("interactions/interactions.tsv")));
        brain.ask_as("mallory", "xkq9z brrr44 qz9x1 m99k2", Some(&ws.join("interactions/interactions.tsv")));
        let mallory_id = canonical_id(b"a:", "mallory");
        assert!(brain.actors[&mallory_id].quarantined);
        assert!(brain.lookup_concept_id("basalt").is_none());
        brain.rollback_interlocutor("mallory");

        // Save snapshot cleanly, reload fresh workspace, then Carol corroborates `epigenetics`
        brain.save_all_state(&ws).unwrap();
        let mut hydrated = EuglenaBrain::with_workspace(&ws);
        assert_eq!(hydrated.lookup_concept_id("fire"), Some(fire1));
        assert!(hydrated.staging.concepts.contains_key(&canonical_concept_id("epigenetics", PartOfSpeech::Noun)));
        let recall = hydrated.ask_as("carol", "What did epigenetics guide?", None);
        assert!(recall.contains("with=alice") || hydrated.lookup_concept_id("epigenetics").is_some());
        assert!(hydrated.lookup_concept_id("epigenetics").is_some());

        let _ = fs::remove_dir_all(&ws);
    }

    #[test]
    fn background_reflection_and_workspace_tools_work_cleanly() {
        let ws = PathBuf::from("/tmp/euglena_mod_tools");
        let _ = fs::remove_dir_all(&ws);
        fs::create_dir_all(&ws).unwrap();

        let mut initial = EuglenaBrain::new();
        initial.tools = ToolRegistry::discover(Path::new("."));
        let obs = initial.probe_workspace_tools("ls");
        assert!(obs.iter().any(|s| s.contains("man-pages")) || !initial.tools.active_tool_names().is_empty());

        initial.ingest_content("g.md", FileInterpreter::KnownRagText { format: "md".into() }, "Awareness harmonizes curiosity.").unwrap();
        initial.ask_as("alice", "Thanks, how does curiosity work?", None);
        initial.ask_as("alice", "Why does awareness grow?", None);

        STOP_REQUESTED.store(false, Ordering::Relaxed);
        let brain = Arc::new(RwLock::new(initial));
        let handle = spawn_self_analysis_thread(Arc::clone(&brain), ws.clone(), 120);
        for _ in 0..15 {
            thread::sleep(Duration::from_millis(100));
            if ws.join("innerworld").join("sentiments.tsv").exists() {
                break;
            }
        }
        STOP_REQUESTED.store(true, Ordering::Relaxed);
        handle.join().unwrap();

        assert!(ws.join("innerworld").join("dictionary_state.tsv").exists());
        assert!(ws.join("innerworld").join("sentiments.tsv").exists());
        assert!(ws.join("innerworld").join("staging.tsv").exists());
        STOP_REQUESTED.store(false, Ordering::Relaxed);
        let _ = fs::remove_dir_all(&ws);
    }

    #[test]
    fn homonym_disambiguation_separates_verb_vs_noun_ids() {
        let mut brain = EuglenaBrain::new();
        let watch_verb = brain.register_concept_numeric("watch", PartOfSpeech::Verb, GROUND_CANONICAL, 10);
        let watch_noun = brain.register_concept_numeric("watch", PartOfSpeech::Noun, GROUND_CANONICAL, 10);
        assert_ne!(watch_verb, watch_noun, "homonyms must keep distinct pos-grouped ConceptIds");

        let (clauses, _, _) = brain.encode_clauses("Engineers watch the watch.", None);
        assert_eq!(clauses[0].predicate_ids, vec![watch_verb]);
        assert!(clauses[0].object_ids.contains(&watch_noun));
    }

    #[test]
    fn action_efference_predicts_observes_stages_and_enforces_moral_veto() {
        let mut brain = EuglenaBrain::new();
        brain.tools = ToolRegistry::discover(Path::new("."));

        // Safe action executes with efference mismatch measurement and routes tool facts into staging
        let (err_l2, surprise, obs) = brain
            .probe_workspace_tools_with_efference("ls", 0.0, 0.0, 0.0)
            .expect("safe tool call should pass morals");
        assert!(err_l2 >= 0.0 && surprise >= 0.0);
        if !obs.is_empty() {
            assert_eq!(brain.agency.history.len(), 1);
            assert!(brain.agency.history[0].allowed);
            // Single-tool output must stay staged unless corroborated by >= 2 tools or corpus
            assert!(!brain.staging.concepts.is_empty() || !brain.staging.edges.is_empty());
        }

        // Harmful / deceptive action trips TemperamentAndMorals veto BEFORE execution
        let blocked = brain.probe_workspace_tools_with_efference("danger_probe", 0.90, 0.80, 0.60);
        assert!(blocked.is_err());
        assert_eq!(brain.agency.vetoed_actions, 1);
        assert!(brain.thoughts.iter().any(|t| t.kind_code == thought_code::MORAL_VETO));
    }

    #[test]
    fn snapshot_epoch_prevents_out_of_order_disk_clobber() {
        let ws = PathBuf::from("/tmp/euglena_epoch_order");
        let _ = fs::remove_dir_all(&ws);
        fs::create_dir_all(&ws).unwrap();

        let mut brain = EuglenaBrain::new();
        brain.state_epoch = 5;
        let newer = brain.render_all_state();
        brain.state_epoch = 3;
        let stale = brain.render_all_state();

        assert!(newer.write_atomic_ordered(&ws, &brain.write_gate).unwrap());
        // Stale epoch=3 arriving after epoch=5 must be skipped cleanly
        assert!(!stale.write_atomic_ordered(&ws, &brain.write_gate).unwrap());

        let _ = fs::remove_dir_all(&ws);
    }

    #[test]
    fn benchmark_5000_concepts_inverted_index_recall_and_latency() {
        let mut brain = EuglenaBrain::new();
        // Seed 260 synthetic documents x 20 unique concepts = 5,200 concepts
        for doc_idx in 0..260 {
            let mut body = String::new();
            for j in 0..20 {
                body.push_str(&format!("synconcept_{doc_idx}_{j} "));
            }
            if doc_idx == 173 {
                body.push_str("unique_needle_alpha triggers unique_needle_beta.");
            } else {
                body.push_str("routine background noise flow.");
            }
            brain
                .ingest_content(
                    &format!("doc_{doc_idx}.txt"),
                    FileInterpreter::KnownRagText { format: "txt".into() },
                    &body,
                )
                .unwrap();
        }

        assert!(
            brain.manifold.concepts.len() >= 5_200,
            "concepts={}",
            brain.manifold.concepts.len()
        );

        let t0 = std::time::Instant::now();
        let ans = brain.ask_as("bench", "Does unique_needle_alpha trigger unique_needle_beta?", None);
        let elapsed_ms = t0.elapsed().as_millis();
        assert!(ans.contains("doc_173.txt"), "expected doc_173.txt, got: {ans}");
        assert!(elapsed_ms < 250, "5k-concept recall took {elapsed_ms}ms");
    }

    #[test]
    fn fixes_duplicate_ingest_noise_penalty_identity_conflict_and_prior_gate() {
        let ws = PathBuf::from("/tmp/euglena_demo_bugs");
        let _ = fs::remove_dir_all(&ws);
        fs::create_dir_all(ws.join("sensors/inbox")).unwrap();
        let stim = ws.join("sensors/inbox/stimuli.md");
        fs::write(&stim, "Fire causes heat and pain.\nEngineers watch the watch.\n").unwrap();

        // 1. Initial scan & save snapshot (including FILE_META)
        let mut b1 = EuglenaBrain::with_workspace(&ws);
        b1.register_concept_numeric("fire", PartOfSpeech::Noun, GROUND_CANONICAL, 10);
        assert!(matches!(b1.ingest_file(&stim).unwrap(), IngestOutcome::Added { .. }));
        let _alice = b1.ask_as("alice", "How does epigenetics guide awareness?", Some(&ws.join("interactions/interactions.tsv")));
        b1.save_all_state(&ws).unwrap();

        // 2. Restarting with unchanged stimuli.md must report UnchangedDuplicate (never Added { rev: 1 })
        let mut b2 = EuglenaBrain::with_workspace(&ws);
        assert_eq!(b2.ingest_file(&stim).unwrap(), IngestOutcome::UnchangedDuplicate);

        // 3. Gibberish suffix penalty keeps clean queries/low noise bounded and flags noise_damped
        let mallory_ans = b2.ask_as("mallory", "Fire freezes basalt xkq9z brrr44 qz9x1 m99k2", Some(&ws.join("interactions/interactions.tsv")));
        assert!(mallory_ans.contains("noise_damped"), "expected noise damping tag: {mallory_ans}");
        // Force quarantine & confirm subsequent clean caller NEVER recalls quarantined mallory
        b2.rollback_interlocutor("mallory");

        // 4. Identity denial (`I am not carol`) triggers L6 identity_conflict instead of corpus fallback
        let id_reply = b2.ask_as("carol", "I am not carol", None);
        assert!(id_reply.contains("identity_conflict"), "got {id_reply}");
        assert!(b2.thoughts.iter().any(|t| t.kind_code == thought_code::IDENTITY_CONFLICT));

        // 5. Carol corroborates `epigenetics` -> reply surfaces `promoted=[epigenetics]` + prior_memory from Alice
        let promo_reply = b2.ask_as("carol", "Does epigenetics guide awareness?", None);
        assert!(promo_reply.contains("promoted=[") && promo_reply.contains("epigenetics"), "expected visible promotion: {promo_reply}");
        assert!(!promo_reply.contains("with=mallory") && !promo_reply.contains("speaker=mallory"));

        b2.save_all_state(&ws).unwrap();
        let gdir = ws.join("innerworld").join("graphs");
        assert!(gdir.join("nodes.tsv").exists());
        assert!(gdir.join("edges.tsv").exists());
        assert!(gdir.join("file_subgraphs.tsv").exists());
        assert!(gdir.join("graph.json").exists());
        assert!(gdir.join("graph.dot").exists());
        let json_txt = fs::read_to_string(gdir.join("graph.json")).unwrap();
        assert!(json_txt.contains("\"format\": \"euglena_graph_v1\"") && json_txt.contains("stimuli.md"));

        let _ = fs::remove_dir_all(&ws);
    }

    #[test]
    fn pure_math_topology_affect_multivalue_attrs_and_persistent_deltas() {
        let ws = PathBuf::from("/tmp/euglena_math_attrs_deltas");
        let _ = fs::remove_dir_all(&ws);
        fs::create_dir_all(ws.join("sensors/inbox")).unwrap();

        let doc = ws.join("sensors/inbox/family.md");
        fs::write(&doc, "Elena rel=\"aunt, sister\" connects family.\nFire causes heat.\n").unwrap();

        let mut b1 = EuglenaBrain::with_workspace(&ws);
        // Seed outsideworld concepts/relations cleanly
        b1.register_concept_numeric("aunt", PartOfSpeech::Noun, GROUND_CANONICAL, 10);
        b1.register_concept_numeric("sister", PartOfSpeech::Noun, GROUND_CANONICAL, 10);
        assert!(matches!(b1.ingest_file(&doc).unwrap(), IngestOutcome::Added { revision: 1, .. }));

        // Multi-value node attributes stored on NumericConcept::attrs
        let elena_id = canonical_concept_id("elena", PartOfSpeech::Noun);
        let rel_id = canonical_concept_id("rel", PartOfSpeech::Relation);
        let aunt_id = canonical_concept_id("aunt", PartOfSpeech::Noun);
        let sister_id = canonical_concept_id("sister", PartOfSpeech::Noun);
        let elena = &b1.manifold.concepts[&elena_id];
        assert!(elena.attrs.get(&rel_id).map(|s| s.contains(&aunt_id) && s.contains(&sister_id)).unwrap_or(false));
        // Vector folded attribute semantics so elena shifted away from isolated unattributed seed
        assert!(elena.vec.cosine(&Vec64::from_seed(elena_id, 1.0)) < 0.999);

        // Vector-based relation topology classification (no string switch)
        let is_a_id = canonical_concept_id("is a", PartOfSpeech::Relation);
        let causes_id = canonical_concept_id("causes", PartOfSpeech::Relation);
        let derived_id = canonical_concept_id("derived_from", PartOfSpeech::Relation);
        assert_eq!(b1.manifold.classify_relation(is_a_id), RelTopology::Taxonomic);
        assert_eq!(b1.manifold.classify_relation(causes_id), RelTopology::Causal);
        assert_eq!(b1.manifold.classify_relation(derived_id), RelTopology::Morphological);

        // Numeric valence_prior affect computation
        let (pos_c, _, _) = b1.encode_clauses("Harmony thanks learn trust.", None);
        let (neg_c, _, _) = b1.encode_clauses("Error pain broken danger.", None);
        let pos_ids: Vec<ConceptId> = pos_c.iter().flat_map(|c| c.token_ids.iter().copied()).collect();
        let neg_ids: Vec<ConceptId> = neg_c.iter().flat_map(|c| c.token_ids.iter().copied()).collect();
        assert!(b1.manifold.compute_affect_impulse(&pos_ids, 0.0).valence > 0.25);
        assert!(b1.manifold.compute_affect_impulse(&neg_ids, 0.0).valence < -0.25);

        // Update file to produce real rev-2 FileDelta stored strictly in numeric ConceptId sequences
        fs::write(&doc, "Elena rel=\"aunt, sister\" connects family.\nWater extinguishes fire.\n").unwrap();
        let out2 = b1.ingest_file(&doc).unwrap();
        assert!(matches!(out2, IngestOutcome::DeltaStored { revision: 2, added_clauses: 1, removed_clauses: 1, .. }));
        b1.save_all_state(&ws).unwrap();

        // Check persistent files: NODE_ATTR, FILE_CLAUSE_SEQ, FILE_DELTA, attributes.tsv, deltas.tsv, graph.json
        let snap = fs::read_to_string(ws.join("innerworld/dictionary_state.tsv")).unwrap();
        assert!(snap.contains("NODE_ATTR\t") && snap.contains("FILE_CLAUSE_SEQ\t") && snap.contains("FILE_DELTA\t"));
        let gdir = ws.join("innerworld/graphs");
        let attrs_tsv = fs::read_to_string(gdir.join("attributes.tsv")).unwrap();
        let deltas_tsv = fs::read_to_string(gdir.join("deltas.tsv")).unwrap();
        let gjson = fs::read_to_string(gdir.join("graph.json")).unwrap();
        assert!(attrs_tsv.contains("elena") && attrs_tsv.contains("aunt") && attrs_tsv.contains("sister"));
        assert!(deltas_tsv.contains("water extinguishes fire") && deltas_tsv.contains("fire causes heat"));
        assert!(gjson.contains("\"attrs\":{") && gjson.contains("\"deltas\":["));

        // Cold restart hydrates NODE_ATTR + FILE_DELTA + numeric clauses and answers diff queries via numeric intent
        let mut b2 = EuglenaBrain::with_workspace(&ws);
        let elena2 = &b2.manifold.concepts[&elena_id];
        assert!(elena2.attrs.get(&rel_id).map(|s| s.contains(&aunt_id) && s.contains(&sister_id)).unwrap_or(false));
        let diff_ans = b2.ask_as("user", "What changed diff?", None);
        assert!(diff_ans.contains("rev=2") && diff_ans.contains("water extinguishes fire"), "got: {diff_ans}");

        let _ = fs::remove_dir_all(&ws);
    }
}
