//! Genetic (`adn/`) morphological operators over numeric IDs and POS simplices.

use crate::math_model::{ConceptId, PosSimplex};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[repr(usize)]
pub enum PartOfSpeech {
    Noun = 0,
    Verb = 1,
    Adjective = 2,
    Adverb = 3,
    Pronoun = 4,
    Preposition = 5,
    Conjunction = 6,
    Relation = 7,
    Prefix = 8,
    Suffix = 9,
    Unknown = 10,
}

impl PartOfSpeech {
    pub fn from_str(s: &str) -> Self {
        match s.trim() {
            "Noun" => Self::Noun,
            "Verb" => Self::Verb,
            "Adjective" => Self::Adjective,
            "Adverb" => Self::Adverb,
            "Pronoun" => Self::Pronoun,
            "Preposition" => Self::Preposition,
            "Conjunction" => Self::Conjunction,
            "Relation" => Self::Relation,
            "Prefix" => Self::Prefix,
            "Suffix" => Self::Suffix,
            _ => Self::Unknown,
        }
    }

    pub fn from_index(idx: usize) -> Self {
        match idx {
            0 => Self::Noun,
            1 => Self::Verb,
            2 => Self::Adjective,
            3 => Self::Adverb,
            4 => Self::Pronoun,
            5 => Self::Preposition,
            6 => Self::Conjunction,
            7 => Self::Relation,
            8 => Self::Prefix,
            9 => Self::Suffix,
            _ => Self::Unknown,
        }
    }

    pub fn to_simplex(self) -> PosSimplex {
        PosSimplex::one_hot(self as usize)
    }

    pub fn is_entity_like(self) -> bool {
        matches!(self, Self::Noun | Self::Pronoun | Self::Unknown)
    }

    /// Canonical homonym bucket so `watch (Verb)` vs `watch (Noun)` occupy distinct IDs
    /// without fragmenting inflections inside the same syntactic class.
    pub fn pos_group(self) -> &'static str {
        match self {
            Self::Noun | Self::Pronoun | Self::Unknown => "entity",
            Self::Verb | Self::Relation => "action",
            Self::Adjective | Self::Adverb => "mod",
            Self::Preposition | Self::Conjunction => "conn",
            Self::Prefix | Self::Suffix => "morph",
        }
    }
}

/// Deterministic FNV-1a 64-bit canonical hash for arbitrary normalized surface symbols.
pub fn fnv1a_64(domain: &[u8], payload: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in domain {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    for &b in payload {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    if h == 0 { 1 } else { h }
}

pub fn normalize_surface(s: &str) -> String {
    s.trim()
        .to_ascii_lowercase()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

pub fn canonical_id(domain: &[u8], surface: &str) -> ConceptId {
    let norm = normalize_surface(surface);
    fnv1a_64(domain, norm.as_bytes())
}

/// Homonym-safe canonical ID keyed by `(namespace="c:", pos_group, normalized_lemma)`.
pub fn canonical_concept_id(surface: &str, pos: PartOfSpeech) -> ConceptId {
    let norm = normalize_surface(surface);
    let key = format!("{}:{}", pos.pos_group(), norm);
    fnv1a_64(b"c:", key.as_bytes())
}

#[derive(Debug, Clone)]
pub struct PrefixRule {
    pub op_id: ConceptId,
    pub tag_id: ConceptId,
    pub allowed_mask: PosSimplex,
    pub surface: String,
    pub tag: String,
}

#[derive(Debug, Clone)]
pub struct SuffixRule {
    pub op_id: ConceptId,
    pub target_pos: PartOfSpeech,
    pub allowed_mask: PosSimplex,
    pub surface: String,
}

#[derive(Debug, Clone)]
pub struct CompositionSpec {
    pub combined_id: ConceptId,
    pub combined: String,
    pub pos: PartOfSpeech,
    pub tags: Vec<String>,
}

/// Algebraic DNA composition table indexed by numeric `(left_id, right_id)` and morpheme IDs.
#[derive(Debug, Clone, Default)]
pub struct AdnRules {
    pub prefixes: BTreeMap<String, PrefixRule>,
    pub suffixes: BTreeMap<String, SuffixRule>,
    pub compose_valid: HashMap<(ConceptId, ConceptId), CompositionSpec>,
    pub compose_blocked: HashMap<(ConceptId, ConceptId), u64>,
}

fn mask_from_pos_list(list: &str) -> PosSimplex {
    let mut m = [0.0f32; 11];
    for p in list.split(',') {
        let pos = PartOfSpeech::from_str(p);
        m[pos as usize] = 1.0;
    }
    PosSimplex(m)
}

impl AdnRules {
    pub fn defaults() -> Self {
        let mut r = Self::default();
        for (p, tag, allowed) in [
            ("pre", "temporal_before", "Noun,Verb,Adjective"),
            ("un", "negation", "Adjective,Verb"),
            ("re", "repetition", "Verb,Noun"),
            ("dis", "reversal", "Verb,Adjective"),
            ("sub", "hierarchy_below", "Noun,Adjective"),
            ("anti", "opposition", "Noun,Adjective"),
            ("non", "exclusion", "Noun,Adjective"),
            ("meta", "self_reference", "Noun,Adjective"),
            ("self", "reflexive_agent", "Noun,Adjective"),
        ] {
            r.insert_prefix(p, tag, allowed);
        }
        for (s, target, allowed) in [
            ("ness", "Noun", "Adjective"),
            ("tion", "Noun", "Verb"),
            ("ment", "Noun", "Verb"),
            ("able", "Adjective", "Verb,Noun"),
            ("less", "Adjective", "Noun"),
            ("ful", "Adjective", "Noun"),
            ("ly", "Adverb", "Adjective"),
            ("ize", "Verb", "Noun,Adjective"),
        ] {
            r.insert_suffix(s, PartOfSpeech::from_str(target), allowed);
        }
        r.insert_valid(
            "pre",
            "conscience",
            "preconscience",
            PartOfSpeech::Noun,
            vec!["cognition".into(), "proto_awareness".into()],
        );
        r.insert_valid(
            "self",
            "aware",
            "selfaware",
            PartOfSpeech::Adjective,
            vec!["consciousness".into(), "metacognition".into()],
        );
        r.insert_blocked("un", "between", "invalid_non_gradable_preposition");
        r.insert_blocked("pre", "table", "no_temporal_process_semantics");
        r.insert_blocked("re", "stone", "non_actionable_material_noun");
        r
    }

    pub fn insert_prefix(&mut self, surf: &str, tag: &str, allowed_csv: &str) {
        let norm = normalize_surface(surf);
        self.prefixes.insert(
            norm.clone(),
            PrefixRule {
                op_id: canonical_id(b"c:", &norm),
                tag_id: canonical_id(b"t:", tag),
                allowed_mask: mask_from_pos_list(allowed_csv),
                surface: norm,
                tag: tag.trim().to_string(),
            },
        );
    }

    pub fn insert_suffix(&mut self, surf: &str, target_pos: PartOfSpeech, allowed_csv: &str) {
        let norm = normalize_surface(surf);
        self.suffixes.insert(
            norm.clone(),
            SuffixRule {
                op_id: canonical_id(b"c:", &norm),
                target_pos,
                allowed_mask: mask_from_pos_list(allowed_csv),
                surface: norm,
            },
        );
    }

    pub fn insert_valid(
        &mut self,
        left: &str,
        right: &str,
        combined: &str,
        pos: PartOfSpeech,
        tags: Vec<String>,
    ) {
        let l_id = canonical_id(b"m:", left);
        let r_id = canonical_id(b"m:", right);
        let comb_norm = normalize_surface(combined);
        self.compose_valid.insert(
            (l_id, r_id),
            CompositionSpec {
                combined_id: canonical_concept_id(&comb_norm, pos),
                combined: comb_norm,
                pos,
                tags,
            },
        );
    }

    pub fn insert_blocked(&mut self, left: &str, right: &str, reason: &str) {
        let l_id = canonical_id(b"m:", left);
        let r_id = canonical_id(b"m:", right);
        let reason_id = canonical_id(b"b:", reason);
        self.compose_blocked.insert((l_id, r_id), reason_id);
    }

    /// Algebraic POS compatibility: `allowed_mask.dot(stem_pos) > 0.5`.
    pub fn check_prefix_pos(rule: &PrefixRule, stem_pos: PosSimplex) -> bool {
        rule.allowed_mask.dot(&stem_pos) > 0.5
    }

    pub fn check_suffix_pos(rule: &SuffixRule, stem_pos: PosSimplex) -> bool {
        rule.allowed_mask.dot(&stem_pos) > 0.5
    }

    pub fn load_tsv(&mut self, path: &Path) -> Result<BTreeSet<String>, String> {
        let content = fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let mut loaded_words = BTreeSet::new();
        for line in content.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let cols: Vec<&str> = trimmed.split('\t').collect();
            match cols.first().copied() {
                Some("PREFIX") if cols.len() >= 4 => {
                    self.insert_prefix(cols[1], cols[2], cols[3]);
                    loaded_words.insert(normalize_surface(cols[1]));
                }
                Some("SUFFIX") if cols.len() >= 4 => {
                    self.insert_suffix(cols[1], PartOfSpeech::from_str(cols[2]), cols[3]);
                    loaded_words.insert(normalize_surface(cols[1]));
                }
                Some("COMPOSE_VALID") if cols.len() >= 6 => {
                    let tags = cols[5]
                        .split(',')
                        .map(|s| s.trim().to_string())
                        .filter(|s| !s.is_empty())
                        .collect();
                    self.insert_valid(cols[1], cols[2], cols[3], PartOfSpeech::from_str(cols[4]), tags);
                    loaded_words.insert(normalize_surface(cols[3]));
                }
                Some("COMPOSE_BLOCK") if cols.len() >= 4 => {
                    self.insert_blocked(cols[1], cols[2], cols[3]);
                }
                _ => {}
            }
        }
        Ok(loaded_words)
    }
}
