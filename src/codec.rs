//! Outer surface codec ($\Phi: \Sigma^* \leftrightarrow \mathbb{Z}_{>0}$): translates between human words /
//! text clauses and the pure mathematical concept/relation/affect IDs used inside the cognitive core.

use crate::adn::{canonical_concept_id, canonical_id, normalize_surface, PartOfSpeech};
use crate::math_model::{ActorId, AffectPAD, ConceptId, PosSimplex, RelationId, SensoryVector};
use std::collections::{BTreeMap, HashMap};

#[derive(Debug, Clone)]
pub struct EncodedToken {
    pub concept_id: ConceptId,
    pub pos: PartOfSpeech,
    pub pos_simplex: PosSimplex,
    pub noise_score: f32,
}

#[derive(Debug, Clone)]
pub struct EncodedClause {
    pub token_ids: Vec<ConceptId>,
    pub tokens: Vec<EncodedToken>,
    pub subject_ids: Vec<ConceptId>,
    pub predicate_ids: Vec<ConceptId>,
    pub object_ids: Vec<ConceptId>,
    pub edges: Vec<(ConceptId, RelationId, ConceptId)>,
    pub inline_attrs: Vec<(ConceptId, ConceptId, ConceptId)>, // (target, attr_rel, attr_val)
}

const STOPWORDS: &[&str] = &["the", "a", "an", "this", "that", "these", "those", "very", "just"];

/// Bidirectional outer codec mapping words and speaker names to canonical `u64` IDs.
#[derive(Debug, Clone, Default)]
pub struct SurfaceCodec {
    pub id_to_surface: BTreeMap<u64, String>,
    pub surface_candidates: HashMap<String, Vec<(ConceptId, PartOfSpeech)>>,
    pub multiword_phrases: HashMap<String, (ConceptId, PartOfSpeech)>,
    pub max_phrase_words: usize,
}

impl SurfaceCodec {
    pub fn new() -> Self {
        Self {
            id_to_surface: BTreeMap::new(),
            surface_candidates: HashMap::new(),
            multiword_phrases: HashMap::new(),
            max_phrase_words: 1,
        }
    }

    pub fn intern_concept(&mut self, phrase: &str, pos: PartOfSpeech) -> ConceptId {
        let norm = normalize_surface(phrase);
        let id = canonical_concept_id(&norm, pos);
        self.id_to_surface.entry(id).or_insert_with(|| norm.clone());
        let list = self.surface_candidates.entry(norm.clone()).or_default();
        if !list.iter().any(|&(existing_id, _)| existing_id == id) {
            list.push((id, pos));
        }
        let wc = norm.split_whitespace().count();
        if wc >= 2 {
            self.multiword_phrases.insert(norm, (id, pos));
            self.max_phrase_words = self.max_phrase_words.max(wc);
        }
        id
    }

    /// Resolve a surface token contextually across registered homonyms (e.g., `watch` Verb vs Noun).
    pub fn resolve_candidate(&self, surface: &str, seen_verb: bool, seen_subject: bool) -> Option<(ConceptId, PartOfSpeech)> {
        let norm = normalize_surface(surface);
        let cands = self.surface_candidates.get(&norm)?;
        if cands.len() == 1 {
            return Some(cands[0]);
        }
        // Prefer Verb/Relation when a subject has appeared and no verb yet; prefer Entity once a verb already appeared
        if !seen_verb && seen_subject {
            if let Some(&v) = cands.iter().find(|&&(_, p)| matches!(p, PartOfSpeech::Verb | PartOfSpeech::Relation)) {
                return Some(v);
            }
        }
        if seen_verb {
            if let Some(&n) = cands.iter().find(|&&(_, p)| p.is_entity_like()) {
                return Some(n);
            }
        }
        cands.first().copied()
    }

    pub fn intern_actor(&mut self, raw: &str) -> ActorId {
        let trimmed = raw.trim().to_ascii_lowercase();
        let norm: String = if trimmed.is_empty() {
            "anonymous".to_string()
        } else {
            trimmed
                .chars()
                .map(|c| {
                    if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                        c
                    } else {
                        '_'
                    }
                })
                .collect()
        };
        let id = canonical_id(b"a:", &norm);
        self.id_to_surface.entry(id).or_insert(norm);
        id
    }

    pub fn decode(&self, id: u64) -> Option<&str> {
        self.id_to_surface.get(&id).map(String::as_str)
    }

    pub fn decode_clause(&self, token_ids: &[ConceptId]) -> String {
        token_ids
            .iter()
            .filter_map(|id| self.decode(*id))
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// Map surface valence cues into a numerical `AffectPAD` impulse rather than string sentiment labels.
    pub fn encode_affect_impulse(text: &str, noise_ratio: f32) -> AffectPAD {
        let lower = text.to_ascii_lowercase();
        const POS: &[&str] = &[
            "thanks", "good", "great", "learn", "trust", "harmony", "help", "love", "why", "how",
        ];
        const NEG: &[&str] = &[
            "error", "fail", "wrong", "broken", "noise", "pain", "bad", "stop", "conflict",
        ];
        let mut valence = 0.0f32;
        let mut arousal = 0.25f32;
        for p in POS {
            if lower.contains(p) {
                valence += 0.22;
                arousal += 0.08;
            }
        }
        for n in NEG {
            if lower.contains(n) {
                valence -= 0.28;
                arousal += 0.15;
            }
        }
        valence -= 0.8 * noise_ratio.clamp(0.0, 1.0);
        arousal += 0.5 * noise_ratio.clamp(0.0, 1.0);
        AffectPAD {
            valence: valence.clamp(-1.0, 1.0),
            arousal: arousal.clamp(0.0, 1.0),
            dominance: (0.20 - 0.5 * noise_ratio).clamp(-1.0, 1.0),
        }
    }

    /// Derive a 6-channel sensory vector (`Visual, Audio, Tactile, Metabolic, Pain, Equilibrium`)
    /// mathematically from numeric structural measurements of an incoming stimulus.
    pub fn encode_sensory_stimulus(token_count: usize, edge_count: usize, noise_ratio: f32, doc_len: usize) -> SensoryVector {
        let t = (token_count as f32).min(128.0) / 128.0;
        let e = (edge_count as f32).min(64.0) / 64.0;
        let b = (doc_len as f32).min(8192.0) / 8192.0;
        SensoryVector {
            channels: [
                0.5 * t + 0.5 * b,           // visual/structural bandwidth
                0.3 * t,                      // audio/speech proxy
                0.4 * e,                      // tactile/operational contact
                0.6 * t * (1.0 - noise_ratio), // metabolic useful knowledge yield
                noise_ratio.clamp(0.0, 1.0),  // nociception/pain from unresolved noise
                (1.0 - (t - e).abs()).max(0.0), // equilibrium/balance
            ],
        }
    }

    /// Human-readable projection ONLY at telemetry output boundary: maps continuous `(V, A, D)` coordinates to a concise label.
    pub fn decode_pad_label(pad: AffectPAD) -> &'static str {
        if pad.valence < -0.25 {
            if pad.arousal > 0.55 {
                "alarm_caution"
            } else {
                "caution"
            }
        } else if pad.valence > 0.30 && pad.dominance > 0.10 {
            "trust"
        } else if pad.arousal > 0.35 {
            "curiosity"
        } else {
            "interest"
        }
    }

    /// Parse explicit speaker-identity assertions or denials (`"I am not carol"`, `"My name is alice"`)
    /// into numeric `ActorId` claims so L6 agency handling intercepts them instead of corpus lookup.
    pub fn detect_identity_utterance(&mut self, text: &str) -> Option<(Option<ActorId>, Option<ActorId>)> {
        let lower = normalize_surface(text);
        let stripped = lower.trim_end_matches(|c: char| matches!(c, '.' | '!' | '?'));
        if let Some(rest) = stripped
            .strip_prefix("i am not ")
            .or_else(|| stripped.strip_prefix("im not "))
            .or_else(|| stripped.strip_prefix("i'm not "))
        {
            let tok = rest.split_whitespace().next().unwrap_or("");
            if !tok.is_empty() {
                let denied = self.intern_actor(tok);
                return Some((None, Some(denied)));
            }
        }
        if let Some(rest) = stripped
            .strip_prefix("my name is ")
            .or_else(|| stripped.strip_prefix("i am "))
            .or_else(|| stripped.strip_prefix("i'm "))
        {
            let words: Vec<&str> = rest.split_whitespace().collect();
            if words.len() == 1 && !words[0].is_empty() {
                let claimed = self.intern_actor(words[0]);
                return Some((Some(claimed), None));
            }
        }
        None
    }

    /// Compute numeric delta/diff intent activation strictly from encoded `ConceptId` tokens.
    pub fn delta_intent_score(&self, token_ids: &[ConceptId]) -> f32 {
        use crate::adn::canonical_concept_id;
        const TERMS: &[&str] = &["changed", "change", "diff", "delta", "modified", "updated"];
        let mut hits = 0usize;
        for &cid in token_ids {
            let matched = TERMS.iter().any(|t| {
                cid == canonical_concept_id(t, PartOfSpeech::Verb)
                    || cid == canonical_concept_id(t, PartOfSpeech::Noun)
                    || cid == canonical_concept_id(t, PartOfSpeech::Adjective)
                    || cid == canonical_concept_id(t, PartOfSpeech::Unknown)
            });
            if matched {
                hits += 1;
            }
        }
        if hits == 0 {
            0.0
        } else {
            ((hits as f32) * 0.5).min(1.0)
        }
    }
}

pub fn noise_probability(w: &str) -> f32 {
    if w.len() <= 1 {
        return 0.0;
    }
    let has_digit = w.chars().any(|c| c.is_ascii_digit());
    let has_alpha = w.chars().any(|c| c.is_ascii_alphabetic());
    if has_digit && has_alpha {
        return 0.95;
    }
    let vowels = w
        .chars()
        .filter(|c| matches!(c, 'a' | 'e' | 'i' | 'o' | 'u' | 'y'))
        .count();
    if w.len() >= 4 && vowels == 0 {
        return 0.90;
    }
    let mut streak = 0usize;
    for ch in w.chars() {
        if ch.is_ascii_alphabetic() && !matches!(ch, 'a' | 'e' | 'i' | 'o' | 'u' | 'y') {
            streak += 1;
            if streak >= 5 {
                return 0.85;
            }
        } else {
            streak = 0;
        }
    }
    0.0
}

pub fn infer_pos_fallback(w: &str) -> PartOfSpeech {
    if w.ends_with("ly") {
        PartOfSpeech::Adverb
    } else if w.ends_with("able") || w.ends_with("ful") || w.ends_with("less") {
        PartOfSpeech::Adjective
    } else if w.ends_with("ize") || w.ends_with("ates") || w.ends_with("ing") {
        PartOfSpeech::Verb
    } else {
        PartOfSpeech::Noun
    }
}

pub fn split_clauses(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    for ch in text.chars() {
        if ch == '"' {
            in_quotes = !in_quotes;
            cur.push(ch);
        } else if !in_quotes && matches!(ch, '.' | '!' | '?' | ';' | '\n') {
            let s = cur.trim();
            if !s.is_empty() {
                out.push(s.to_string());
            }
            cur.clear();
        } else {
            cur.push(ch);
        }
    }
    let tail = cur.trim();
    if !tail.is_empty() {
        out.push(tail.to_string());
    }
    out
}

pub fn extract_inline_attrs(line: &str) -> BTreeMap<String, Vec<String>> {
    let mut map = BTreeMap::new();
    let bytes = line.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'=' && i + 1 < bytes.len() && bytes[i + 1] == b'"' {
            let mut k_start = i;
            while k_start > 0
                && (bytes[k_start - 1].is_ascii_alphanumeric() || bytes[k_start - 1] == b'_')
            {
                k_start -= 1;
            }
            let key = line[k_start..i].trim().to_ascii_lowercase();
            let v_start = i + 2;
            if let Some(rel_end) = line[v_start..].find('"') {
                let raw_vals = &line[v_start..v_start + rel_end];
                if !key.is_empty() {
                    let vals: Vec<String> = raw_vals
                        .split(',')
                        .map(|s| normalize_surface(s))
                        .filter(|s| !s.is_empty())
                        .collect();
                    if !vals.is_empty() {
                        map.insert(key, vals);
                    }
                }
                i = v_start + rel_end + 1;
                continue;
            }
        }
        i += 1;
    }
    map
}

pub fn lex_words(clause: &str) -> Vec<String> {
    let mut cleaned = String::with_capacity(clause.len());
    let mut in_quotes = false;
    let chars: Vec<char> = clause.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == '"' {
            in_quotes = !in_quotes;
            cleaned.push(' ');
        } else if !in_quotes && i + 1 < chars.len() && chars[i] == '=' && chars[i + 1] == '"' {
            while let Some(c) = cleaned.pop() {
                if !c.is_ascii_alphanumeric() && c != '_' {
                    cleaned.push(c);
                    break;
                }
            }
            in_quotes = true;
            i += 1;
        } else if !in_quotes {
            cleaned.push(chars[i]);
        }
        i += 1;
    }
    cleaned
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '-')
        .map(|w| w.trim_matches(|c: char| c == '-' || c == '_').to_ascii_lowercase())
        .filter(|w| !w.is_empty())
        .collect()
}

pub fn is_stopword(w: &str) -> bool {
    STOPWORDS.contains(&w)
}
