//! Pure numeric quarantined staging memory (`ActorId` + `ConceptId` + `RelationId` provenance).
//! User questions never mutate canonical memory on single-turn claims; promotion requires `k-of-n` corroboration.

use crate::math_model::{ActorId, ConceptId, PosSimplex, RelationId};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone)]
pub struct StagedConceptEntry {
    pub concept_id: ConceptId,
    pub pos: PosSimplex,
    pub noise_score: f32,
    pub speakers: BTreeSet<ActorId>,
    pub mentions: usize,
    pub first_ts_ms: u128,
    pub last_ts_ms: u128,
    pub promoted: bool,
}

#[derive(Debug, Clone)]
pub struct StagedEdgeEntry {
    pub src: ConceptId,
    pub rel: RelationId,
    pub dst: ConceptId,
    pub speakers: BTreeSet<ActorId>,
    pub mentions: usize,
    pub first_ts_ms: u128,
    pub last_ts_ms: u128,
    pub promoted: bool,
}

#[derive(Debug, Clone, Default)]
pub struct ActorProfile {
    pub actor_id: ActorId,
    pub interactions_count: usize,
    pub last_seen_ms: u128,
    pub topic_weights: BTreeMap<ConceptId, f32>,
    pub pad_sentiment: [f32; 3], // continuous [valence, arousal, dominance]
    pub quarantined: bool,
    pub total_mentions: usize,
    pub noise_mentions: usize,
}

#[derive(Debug, Clone, Default)]
pub struct StagingMemory {
    pub concepts: BTreeMap<ConceptId, StagedConceptEntry>,
    pub edges: BTreeMap<(ConceptId, RelationId, ConceptId), StagedEdgeEntry>,
}

impl StagingMemory {
    pub fn record_concept(
        &mut self,
        concept_id: ConceptId,
        pos: PosSimplex,
        noise_score: f32,
        speaker_id: ActorId,
        ts_ms: u128,
        allow_corroboration: bool,
    ) {
        let e = self.concepts.entry(concept_id).or_insert_with(|| StagedConceptEntry {
            concept_id,
            pos,
            noise_score,
            speakers: BTreeSet::new(),
            mentions: 0,
            first_ts_ms: ts_ms,
            last_ts_ms: ts_ms,
            promoted: false,
        });
        e.mentions += 1;
        e.last_ts_ms = e.last_ts_ms.max(ts_ms);
        e.noise_score = e.noise_score.max(noise_score);
        if allow_corroboration {
            e.speakers.insert(speaker_id);
        }
    }

    pub fn record_edge(
        &mut self,
        src: ConceptId,
        rel: RelationId,
        dst: ConceptId,
        speaker_id: ActorId,
        ts_ms: u128,
        allow_corroboration: bool,
    ) {
        let key = (src, rel, dst);
        let e = self.edges.entry(key).or_insert_with(|| StagedEdgeEntry {
            src,
            rel,
            dst,
            speakers: BTreeSet::new(),
            mentions: 0,
            first_ts_ms: ts_ms,
            last_ts_ms: ts_ms,
            promoted: false,
        });
        e.mentions += 1;
        e.last_ts_ms = e.last_ts_ms.max(ts_ms);
        if allow_corroboration {
            e.speakers.insert(speaker_id);
        }
    }

    pub fn rollback_actor(&mut self, actor_id: ActorId) -> usize {
        let mut removed = 0usize;
        self.concepts.retain(|_, c| {
            let had = c.speakers.remove(&actor_id);
            if had && c.speakers.is_empty() && !c.promoted {
                removed += 1;
                false
            } else {
                true
            }
        });
        self.edges.retain(|_, e| {
            let had = e.speakers.remove(&actor_id);
            if had && e.speakers.is_empty() && !e.promoted {
                removed += 1;
                false
            } else {
                true
            }
        });
        removed
    }
}
