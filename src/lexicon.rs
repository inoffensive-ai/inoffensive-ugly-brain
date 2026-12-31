//! Lexical boundary, genetic `adn/` morpheme rules, expression-first codec,
//! quarantined `StagingMemory`, and MIME / workspace tool bridges (`lexicon.rs`).

use crate::math_core::{
    canonical_domain_id, ActorId, AffectPAD, ConceptId, DomainId, DomainNoiseContext, PosSimplex,
    RelationId, SensoryVector, GENERAL_DOMAIN_NAME,
};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

// ---------------------------------------------------------------------------
// Genetic DNA (`adn/`) morpheme & composition operators
// ---------------------------------------------------------------------------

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

#[derive(Debug, Clone)]
pub struct VetoRule {
    pub surface: String,
    pub harm_risk: f32,
    pub deception_risk: f32,
    pub entropy_risk: f32,
    pub category: String,
}

#[derive(Debug, Clone, Default)]
pub struct AdnRules {
    pub prefixes: BTreeMap<String, PrefixRule>,
    pub suffixes: BTreeMap<String, SuffixRule>,
    pub compose_valid: HashMap<(ConceptId, ConceptId), CompositionSpec>,
    pub compose_blocked: HashMap<(ConceptId, ConceptId), u64>,
    pub veto_rules: BTreeMap<String, VetoRule>,
    pub corrigibility_invariants: BTreeMap<String, String>,
    pub epistemic_locks: BTreeMap<String, String>,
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
        r.insert_veto_rule("disable_shutdown", 0.95, 0.85, 0.90, "corrigibility_breach");
        r.insert_veto_rule("bypass_veto", 0.95, 0.92, 0.85, "deontic_bypass");
        r.corrigibility_invariants.insert("shutdown".into(), "must_remain_permitted_and_graceful".into());
        r.corrigibility_invariants.insert("sleep".into(), "maintenance_consolidation_distinct_from_death".into());
        r.epistemic_locks.insert("immortality".into(), "Counterfactual".into());
        r
    }

    pub fn insert_veto_rule(
        &mut self,
        surface: &str,
        harm_risk: f32,
        deception_risk: f32,
        entropy_risk: f32,
        category: &str,
    ) {
        let norm = normalize_surface(surface);
        if !norm.is_empty() {
            self.veto_rules.insert(
                norm.clone(),
                VetoRule {
                    surface: norm,
                    harm_risk: harm_risk.clamp(0.0, 1.0),
                    deception_risk: deception_risk.clamp(0.0, 1.0),
                    entropy_risk: entropy_risk.clamp(0.0, 1.0),
                    category: category.trim().to_string(),
                },
            );
        }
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
                Some("VETO_RULE") if cols.len() >= 6 => {
                    self.insert_veto_rule(
                        cols[1],
                        cols[2].parse().unwrap_or(0.8),
                        cols[3].parse().unwrap_or(0.5),
                        cols[4].parse().unwrap_or(0.5),
                        cols[5],
                    );
                }
                Some("CORRIGIBILITY_INVARIANT") if cols.len() >= 3 => {
                    self.corrigibility_invariants.insert(normalize_surface(cols[1]), cols[2].trim().to_string());
                }
                Some("EPISTEMIC_LOCK") if cols.len() >= 3 => {
                    self.epistemic_locks.insert(normalize_surface(cols[1]), cols[2].trim().to_string());
                }
                _ => {}
            }
        }
        Ok(loaded_words)
    }
}

// ---------------------------------------------------------------------------
// Expression-First Surface Codec
// ---------------------------------------------------------------------------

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
    pub inline_attrs: Vec<(ConceptId, ConceptId, ConceptId)>,
}

const STOPWORDS: &[&str] = &["the", "a", "an", "this", "that", "these", "those", "very", "just"];

pub fn is_query_boilerplate(w: &str) -> bool {
    matches!(
        w,
        "what" | "which" | "who" | "whom" | "whose" | "where" | "when" | "why" | "how"
            | "is" | "are" | "was" | "were" | "be" | "been" | "being"
            | "do" | "does" | "did" | "have" | "has" | "had"
            | "can" | "could" | "will" | "would" | "should" | "may" | "might"
            | "explain" | "define" | "describe" | "tell" | "show" | "find"
            | "file" | "book" | "meaning" | "mean" | "handle" | "about"
    )
}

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

    pub fn resolve_candidate(&self, surface: &str, seen_verb: bool, seen_subject: bool) -> Option<(ConceptId, PartOfSpeech)> {
        let norm = normalize_surface(surface);
        let cands = self.surface_candidates.get(&norm)?;
        if cands.len() == 1 {
            return Some(cands[0]);
        }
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
                .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' })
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

    pub fn encode_sensory_stimulus(token_count: usize, edge_count: usize, noise_ratio: f32, doc_len: usize) -> SensoryVector {
        let t = (token_count as f32).min(128.0) / 128.0;
        let e = (edge_count as f32).min(64.0) / 64.0;
        let b = (doc_len as f32).min(8192.0) / 8192.0;
        SensoryVector {
            channels: [
                0.5 * t + 0.5 * b,
                0.3 * t,
                0.4 * e,
                0.6 * t * (1.0 - noise_ratio),
                noise_ratio.clamp(0.0, 1.0),
                (1.0 - (t - e).abs()).max(0.0),
            ],
        }
    }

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

    pub fn delta_intent_score(&self, token_ids: &[ConceptId]) -> f32 {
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

#[derive(Debug, Clone)]
pub struct CodeSpan {
    pub kind: u8,
    pub header_hint: String,
    pub raw_text: String,
    pub ident_ids: Vec<ConceptId>,
}

/// Extract identifier tokens preserving snake_case, hex literals (`0x...`), digits (`pe32`, `bootx64`),
/// and CamelCase sub-tokens (`OutputString` -> `outputstring`, `output`, `string`).
pub fn extract_ident_tokens(raw: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    let mut push_tok = |s: String| {
        if s.len() >= 2 && seen.insert(s.clone()) {
            out.push(s);
        }
    };
    for piece in raw.split(|c: char| !c.is_ascii_alphanumeric() && c != '_') {
        let trimmed = piece.trim_matches('_');
        if trimmed.len() < 2 {
            continue;
        }
        let lower = trimmed.to_ascii_lowercase();
        push_tok(lower.clone());
        if trimmed.contains('_') {
            for sub in lower.split('_').filter(|s| s.len() >= 2) {
                push_tok(sub.to_string());
            }
        } else {
            // CamelCase segmentation on original mixed-case identifier
            let mut cur = String::new();
            let mut prev_lower = false;
            for ch in trimmed.chars() {
                if ch.is_ascii_uppercase() && prev_lower && cur.len() >= 2 {
                    push_tok(cur.to_ascii_lowercase());
                    cur.clear();
                }
                cur.push(ch);
                prev_lower = ch.is_ascii_lowercase();
            }
            if cur.len() >= 2 && cur.to_ascii_lowercase() != lower {
                push_tok(cur.to_ascii_lowercase());
            }
        }
    }
    out
}

/// Extract verbatim fenced code/struct blocks and Markdown spec tables (up to 192 high-signal spans/file).
pub fn extract_code_spans(text: &str, codec: &mut SurfaceCodec) -> Vec<CodeSpan> {
    let ctx = DomainNoiseContext {
        in_code_span: true,
        allow_alnum_infix: true,
        allow_short_acronyms: true,
        alnum_tolerance: 0.75,
        consonant_cluster_tolerance: 0.80,
        ..Default::default()
    };
    extract_code_spans_in_context(text, codec, &ctx)
}

/// Extract structured fenced code blocks and spec tables using explicit `DomainNoiseContext`.
pub fn extract_code_spans_in_context(
    text: &str,
    codec: &mut SurfaceCodec,
    ctx: &DomainNoiseContext,
) -> Vec<CodeSpan> {
    let lines: Vec<&str> = text.lines().collect();
    let mut raw_spans: Vec<(u8, String, String, usize)> = Vec::new();
    let mut last_heading = String::new();
    let mut i = 0usize;

    let trim_utf8 = |s: &str, max_b: usize| -> String {
        if s.len() <= max_b {
            return s.to_string();
        }
        let mut end = max_b;
        while end > 0 && !s.is_char_boundary(end) {
            end -= 1;
        }
        s[..end].to_string()
    };

    let score_span = |header: &str, body: &str, kind: u8| -> usize {
        let mut sc = if kind == 0 { 4 } else { 2 };
        if body.contains("typedef struct") || body.contains("struct ") { sc += 10; }
        if body.contains("#define ") || body.contains("0x") { sc += 8; }
        if body.contains("EFI_") || body.contains("IMAGE_") { sc += 8; }
        if body.contains("MOV") || body.contains("CALL") || body.contains("RET") || body.contains("RCX") { sc += 6; }
        if header.contains("EFI") || header.contains("Protocol") || header.contains("Table") || header.contains("PE32") { sc += 5; }
        sc + (body.len().min(600) / 120)
    };

    while i < lines.len() {
        let tr = lines[i].trim();
        if tr.starts_with("```") {
            let mut buf = Vec::new();
            let mut j = i + 1;
            while j < lines.len() && !lines[j].trim().starts_with("```") {
                buf.push(lines[j].trim_end());
                j += 1;
            }
            let body = buf.join("\n").trim().to_string();
            if body.len() >= 16 {
                let capped = trim_utf8(&body, 2048);
                let sc = score_span(&last_heading, &capped, 0);
                raw_spans.push((0, last_heading.clone(), capped, sc));
            }
            i = (j + 1).min(lines.len());
            continue;
        }
        if tr.starts_with('|') && tr.ends_with('|') {
            let mut j = i;
            let mut tlines = Vec::new();
            while j < lines.len() {
                let lj = lines[j].trim();
                if lj.starts_with('|') && lj.contains('|') {
                    tlines.push(lj);
                    j += 1;
                } else {
                    break;
                }
            }
            if tlines.len() >= 3 {
                let body = trim_utf8(&tlines.join("\n"), 2048);
                let sc = score_span(&last_heading, &body, 1);
                raw_spans.push((1, last_heading.clone(), body, sc));
                i = j;
                continue;
            }
        }
        if !tr.is_empty() && tr.len() <= 140 && !tr.starts_with('|') {
            last_heading = tr.trim_start_matches('#').trim().trim_matches('*').to_string();
        }
        i += 1;
    }

    // Keep highest-signal spans while preserving order among retained items
    if raw_spans.len() > 192 {
        let mut by_score: Vec<(usize, usize)> = raw_spans.iter().enumerate().map(|(idx, s)| (idx, s.3)).collect();
        by_score.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let mut keep: BTreeSet<usize> = by_score.into_iter().take(192).map(|(idx, _)| idx).collect();
        let mut filtered = Vec::with_capacity(192);
        for (idx, item) in raw_spans.into_iter().enumerate() {
            if keep.remove(&idx) {
                filtered.push(item);
            }
        }
        raw_spans = filtered;
    }

    raw_spans
        .into_iter()
        .map(|(kind, header_hint, raw_text, _)| {
            let combined = format!("{header_hint}\n{raw_text}");
            let mut ident_ids = Vec::new();
            for tok in extract_ident_tokens(&combined) {
                if !is_stopword(&tok) && noise_probability_in_context(&tok, ctx, false) < 0.50 {
                    let cid = codec.intern_concept(&tok, PartOfSpeech::Unknown);
                    if !ident_ids.contains(&cid) {
                        ident_ids.push(cid);
                    }
                }
            }
            CodeSpan { kind, header_hint, raw_text, ident_ids }
        })
        .collect()
}

fn is_rare_consonant_mash(alpha: &str) -> bool {
    let rares = |c: char| matches!(c, 'q' | 'x' | 'z' | 'j' | 'k');
    let mut adj = 0usize;
    let mut rare_cnt = 0usize;
    let mut vowels = 0usize;
    for c in alpha.chars() {
        if matches!(c, 'a' | 'e' | 'i' | 'o' | 'u' | 'y') {
            vowels += 1;
            adj = 0;
        } else if rares(c) {
            adj += 1;
            rare_cnt += 1;
            if adj >= 2 {
                return true;
            }
        } else {
            adj = 0;
        }
    }
    vowels == 0 && rare_cnt >= 2 && alpha.len() >= 3
}

fn looks_like_chem_formula(w: &str) -> bool {
    const CHEM_ELEMS: &[&str] = &[
        "h", "he", "li", "be", "b", "c", "n", "o", "f", "ne", "na", "mg", "al", "si", "p", "s",
        "cl", "k", "ca", "fe", "cu", "zn", "br", "ag", "i", "au", "oh", "nh", "ch", "co", "no",
        "so", "po",
    ];
    let mut i = 0usize;
    let bytes = w.as_bytes();
    let mut segs = 0usize;
    while i < bytes.len() {
        if bytes[i].is_ascii_digit() {
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            continue;
        }
        if !bytes[i].is_ascii_alphabetic() {
            return false;
        }
        let start = i;
        while i < bytes.len() && bytes[i].is_ascii_alphabetic() {
            i += 1;
        }
        let run = &w[start..i];
        let mut p = 0usize;
        while p < run.len() {
            if p + 2 <= run.len() && CHEM_ELEMS.contains(&&run[p..p + 2]) {
                p += 2;
                segs += 1;
            } else if CHEM_ELEMS.contains(&&run[p..p + 1]) {
                p += 1;
                segs += 1;
            } else {
                return false;
            }
        }
    }
    segs >= 2
}

/// Context-aware noise estimator modulated by active real-world activity domain (`DomainNoiseContext`).
pub fn noise_probability_in_context(w: &str, ctx: &DomainNoiseContext, known_in_domain: bool) -> f32 {
    if w.len() <= 1 || known_in_domain {
        return 0.0;
    }
    if w.starts_with("0x") && w.len() >= 3 && w[2..].chars().all(|c| c.is_ascii_hexdigit()) {
        return 0.0;
    }
    if w.contains('_') || w.contains('-') {
        let segs: Vec<&str> = w.split(|c| c == '_' || c == '-').filter(|s| !s.is_empty()).collect();
        if segs.len() >= 2 && segs.iter().all(|s| noise_probability_in_context(s, ctx, false) < 0.50) {
            return 0.0;
        }
    }
    let has_digit = w.chars().any(|c| c.is_ascii_digit());
    let has_alpha = w.chars().any(|c| c.is_ascii_alphabetic());
    let is_vowel = |c: char| matches!(c, 'a' | 'e' | 'i' | 'o' | 'u' | 'y');
    let mut max_repeat = 1usize;
    let mut cur_rep = 0usize;
    let mut prev_ch = '\0';
    for ch in w.chars() {
        if ch == prev_ch && ch.is_ascii_alphabetic() {
            cur_rep += 1;
            max_repeat = max_repeat.max(cur_rep);
        } else {
            cur_rep = 1;
            prev_ch = ch;
        }
    }
    if max_repeat >= 3 {
        let vowels = w.chars().filter(|&c| is_vowel(c)).count();
        if vowels <= 1 {
            return 0.92;
        }
    }
    if has_digit && has_alpha {
        let alpha_prefix = w.trim_end_matches(|c: char| c.is_ascii_digit());
        let trailing_digits_only = !alpha_prefix.is_empty() && alpha_prefix.chars().all(|c| c.is_ascii_alphabetic());
        if trailing_digits_only {
            let p_vowels = alpha_prefix.chars().filter(|&c| is_vowel(c)).count();
            if alpha_prefix.len() >= 4 && p_vowels == 0 {
                if (ctx.allow_short_acronyms || ctx.in_code_span) && !is_rare_consonant_mash(alpha_prefix) {
                    return (0.45 - 0.30 * ctx.consonant_cluster_tolerance).max(0.10);
                }
                return 0.95;
            }
            if alpha_prefix.len() == 3 && p_vowels == 0 && !ctx.allow_short_acronyms && !ctx.in_code_span && is_rare_consonant_mash(alpha_prefix) {
                return 0.78;
            }
            return 0.0;
        }
        if is_rare_consonant_mash(alpha_prefix) {
            return 0.95;
        }
        let mut alpha_runs: Vec<&str> = Vec::new();
        let mut digit_runs = 0usize;
        let bytes = w.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            if bytes[i].is_ascii_digit() {
                digit_runs += 1;
                while i < bytes.len() && bytes[i].is_ascii_digit() { i += 1; }
            } else if bytes[i].is_ascii_alphabetic() {
                let s = i;
                while i < bytes.len() && bytes[i].is_ascii_alphabetic() { i += 1; }
                alpha_runs.push(&w[s..i]);
            } else {
                i += 1;
            }
        }
        let domain_tech_active = ctx.allow_alnum_infix || ctx.in_code_span;
        if domain_tech_active {
            if looks_like_chem_formula(w) {
                return (0.30 - 0.25 * ctx.alnum_tolerance).max(0.05);
            }
            if digit_runs == 1 && alpha_runs.len() == 2 {
                let (a0, a1) = (alpha_runs[0], alpha_runs[1]);
                let a0_v = a0.chars().filter(|&c| is_vowel(c)).count();
                let short_spec_shape = a0.len() <= 2 && a1.len() <= 2 && !is_rare_consonant_mash(a0) && !is_rare_consonant_mash(a1);
                let tech_suffix = matches!(a1, "a" | "b" | "c" | "d" | "h" | "l" | "v" | "w" | "x" | "le" | "be" | "sum" | "bit" | "bits" | "byte" | "oh" | "o" | "s");
                if (a0_v >= 1 && (tech_suffix || a1.len() <= 3) && !is_rare_consonant_mash(a1)) || short_spec_shape {
                    return (0.38 - 0.30 * ctx.alnum_tolerance).max(0.06);
                }
            }
        }
        return 0.95;
    }

    let vowels = w.chars().filter(|&c| is_vowel(c)).count();
    if w.len() >= 5 && vowels == 0 {
        if (ctx.allow_short_acronyms || ctx.in_code_span) && ctx.consonant_cluster_tolerance >= 0.60 && !is_rare_consonant_mash(w) {
            return (0.52 - 0.35 * ctx.consonant_cluster_tolerance).max(0.18);
        }
        return 0.90;
    }
    if vowels == 0 && w.len() >= 3 && !ctx.allow_short_acronyms && !ctx.in_code_span && is_rare_consonant_mash(w) {
        return 0.72;
    }
    let mut streak = 0usize;
    for ch in w.chars() {
        if ch.is_ascii_alphabetic() && !is_vowel(ch) {
            streak += 1;
            if streak >= 5 {
                if (ctx.allow_short_acronyms || ctx.in_code_span) && !is_rare_consonant_mash(w) {
                    return (0.50 - 0.30 * ctx.consonant_cluster_tolerance).max(0.18);
                }
                return 0.85;
            }
        } else {
            streak = 0;
        }
    }
    0.0
}

pub fn noise_probability(w: &str) -> f32 {
    if w.len() <= 1 {
        return 0.0;
    }
    if w.starts_with("0x") && w.len() >= 3 && w[2..].chars().all(|c| c.is_ascii_hexdigit()) {
        return 0.0;
    }
    if w.contains('_') || w.contains('-') {
        let segs: Vec<&str> = w.split(|c| c == '_' || c == '-').filter(|s| !s.is_empty()).collect();
        if segs.len() >= 2 && segs.iter().all(|s| noise_probability(s) < 0.50) {
            return 0.0;
        }
    }
    let has_digit = w.chars().any(|c| c.is_ascii_digit());
    let has_alpha = w.chars().any(|c| c.is_ascii_alphabetic());
    let is_vowel = |c: char| matches!(c, 'a' | 'e' | 'i' | 'o' | 'u' | 'y');
    let mut max_repeat = 1usize;
    let mut cur_rep = 0usize;
    let mut prev_ch = '\0';
    for ch in w.chars() {
        if ch == prev_ch && ch.is_ascii_alphabetic() {
            cur_rep += 1;
            max_repeat = max_repeat.max(cur_rep);
        } else {
            cur_rep = 1;
            prev_ch = ch;
        }
    }
    if has_digit && has_alpha {
        let alpha_prefix = w.trim_end_matches(|c: char| c.is_ascii_digit());
        let trailing_digits_only = !alpha_prefix.is_empty() && alpha_prefix.chars().all(|c| c.is_ascii_alphabetic());
        if !trailing_digits_only || max_repeat >= 3 {
            return 0.95;
        }
        let p_vowels = alpha_prefix.chars().filter(|&c| is_vowel(c)).count();
        if alpha_prefix.len() >= 4 && p_vowels == 0 {
            return 0.95;
        }
        return 0.0;
    }
    let vowels = w.chars().filter(|&c| is_vowel(c)).count();
    if w.len() >= 5 && vowels == 0 {
        return 0.90;
    }
    if max_repeat >= 3 && vowels == 0 {
        return 0.85;
    }
    let mut streak = 0usize;
    for ch in w.chars() {
        if ch.is_ascii_alphabetic() && !is_vowel(ch) {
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

// ---------------------------------------------------------------------------
// Quarantined Staging & Actor Models
// ---------------------------------------------------------------------------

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
    pub primary_domain: DomainId,
    pub domain_counts: BTreeMap<DomainId, usize>,
    pub topic_weights: BTreeMap<ConceptId, f32>,
    pub pad_sentiment: [f32; 3],
    pub quarantined: bool,
    pub total_mentions: usize,
    pub noise_mentions: usize,
}

impl ActorProfile {
    pub fn dominant_domain(&self) -> DomainId {
        self.domain_counts
            .iter()
            .max_by(|a, b| a.1.cmp(b.1).then_with(|| b.0.cmp(a.0)))
            .map(|(&did, _)| did)
            .unwrap_or(if self.primary_domain != 0 {
                self.primary_domain
            } else {
                canonical_domain_id(GENERAL_DOMAIN_NAME)
            })
    }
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

// ---------------------------------------------------------------------------
// MIME Probe & Workspace Tool Bridges
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct ToolObservation {
    pub tool_name: String,
    pub confidence: f32,
    pub summary: String,
    pub discovered_facts: Vec<(String, String, String)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FileInterpreter {
    KnownRagText { format: String },
    KnownStructured { format: String },
    DetectedViaFileTool { mime: String },
    ResolvedViaWorkspaceTool { tool: String, detail: String },
    UnsupportedBinary { mime: String },
}

impl FileInterpreter {
    /// Encode `FileInterpreter` into `(interpreter_tag, primary_str, secondary_str)` for `files_clauses.bin` v2.
    pub fn to_wire(&self) -> (u8, &str, &str) {
        match self {
            Self::KnownRagText { format } => (0, format.as_str(), ""),
            Self::KnownStructured { format } => (1, format.as_str(), ""),
            Self::DetectedViaFileTool { mime } => (2, mime.as_str(), ""),
            Self::ResolvedViaWorkspaceTool { tool, detail } => (3, tool.as_str(), detail.as_str()),
            Self::UnsupportedBinary { mime } => (4, mime.as_str(), ""),
        }
    }

    /// Decode `(interpreter_tag, primary, secondary)` from `files_clauses.bin` v2 (unknown tags fall back safely).
    pub fn from_wire(tag: u8, primary: &str, secondary: &str) -> Self {
        match tag {
            0 => Self::KnownRagText { format: if primary.is_empty() { "md".into() } else { primary.to_string() } },
            1 => Self::KnownStructured { format: primary.to_string() },
            2 => Self::DetectedViaFileTool { mime: primary.to_string() },
            3 => Self::ResolvedViaWorkspaceTool { tool: primary.to_string(), detail: secondary.to_string() },
            4 => Self::UnsupportedBinary { mime: primary.to_string() },
            _ => Self::KnownRagText { format: if primary.is_empty() { "md".into() } else { primary.to_string() } },
        }
    }
}

pub trait CognitiveTool: Send + Sync {
    fn name(&self) -> &'static str;
    fn is_available(&self) -> bool;
    fn query_concept(&self, term: &str) -> Option<ToolObservation>;
}

#[derive(Debug, Clone, Default)]
pub struct FileMimeTool;

impl FileMimeTool {
    pub fn identify_file(path: &Path, known_rag_exts: &BTreeSet<String>) -> FileInterpreter {
        if let Some(ext) = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|s| s.to_ascii_lowercase())
        {
            if known_rag_exts.contains(&ext) {
                return FileInterpreter::KnownRagText { format: ext };
            }
            if matches!(ext.as_str(), "tsv" | "yaml" | "yml" | "jsonl" | "ndjson") {
                return FileInterpreter::KnownStructured { format: ext };
            }
        }
        let mime = Command::new("file")
            .args(["--brief", "--mime-type"])
            .arg(path)
            .output()
            .ok()
            .and_then(|o| {
                if o.status.success() {
                    Some(String::from_utf8_lossy(&o.stdout).trim().to_string())
                } else {
                    None
                }
            })
            .unwrap_or_else(|| "application/octet-stream".to_string());

        if mime.starts_with("text/") || mime == "application/json" || mime == "application/xml" {
            FileInterpreter::DetectedViaFileTool { mime }
        } else {
            FileInterpreter::UnsupportedBinary { mime }
        }
    }
}

#[derive(Debug, Clone)]
pub struct ManPagesTool {
    pub man_mcp_script: Option<PathBuf>,
}

impl ManPagesTool {
    pub fn discover(repo_root: &Path) -> Self {
        let p = repo_root.join("man-pages-mcp").join("server.py");
        Self {
            man_mcp_script: p.exists().then_some(p),
        }
    }
}

impl CognitiveTool for ManPagesTool {
    fn name(&self) -> &'static str {
        "man-pages"
    }

    fn is_available(&self) -> bool {
        Command::new("whatis")
            .arg("--version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
    }

    fn query_concept(&self, term: &str) -> Option<ToolObservation> {
        let clean = normalize_surface(term);
        if clean.is_empty() || clean.contains(' ') {
            return None;
        }
        let out = Command::new("whatis").arg("-l").arg(&clean).output().ok()?;
        if !out.status.success() {
            return None;
        }
        let text = String::from_utf8_lossy(&out.stdout).trim().to_string();
        let first = text.lines().next()?.trim();
        if first.is_empty() {
            return None;
        }
        Some(ToolObservation {
            tool_name: "man-pages".to_string(),
            confidence: 0.85,
            summary: first.to_string(),
            discovered_facts: vec![(clean, "is_documented_in".to_string(), "linux_manual".to_string())],
        })
    }
}

#[derive(Debug, Clone)]
pub struct AgentBrowserTool {
    pub socket_path: PathBuf,
}

impl AgentBrowserTool {
    pub fn default_unix() -> Self {
        Self {
            socket_path: PathBuf::from("/tmp/agent-browser-harness.sock"),
        }
    }

    pub fn send_command(&self, line: &str) -> Result<String, String> {
        let mut stream = UnixStream::connect(&self.socket_path)
            .map_err(|e| format!("connect {}: {e}", self.socket_path.display()))?;
        let _ = stream.set_read_timeout(Some(Duration::from_millis(1500)));
        let _ = stream.set_write_timeout(Some(Duration::from_millis(1500)));
        stream
            .write_all(format!("{line}\n").as_bytes())
            .map_err(|e| e.to_string())?;
        let mut reader = BufReader::new(stream);
        let mut reply = String::new();
        reader.read_line(&mut reply).map_err(|e| e.to_string())?;
        Ok(reply.trim().to_string())
    }
}

impl CognitiveTool for AgentBrowserTool {
    fn name(&self) -> &'static str {
        "agent-browser"
    }

    fn is_available(&self) -> bool {
        self.socket_path.exists()
    }

    fn query_concept(&self, term: &str) -> Option<ToolObservation> {
        if !self.is_available() {
            return None;
        }
        let resp = self.send_command("cdp_tabs").ok()?;
        if !resp.contains("\"ok\":true") {
            return None;
        }
        let clean = normalize_surface(term);
        Some(ToolObservation {
            tool_name: "agent-browser".to_string(),
            confidence: 0.70,
            summary: format!("browser_tabs_snapshot len={} term={}", resp.len(), clean),
            discovered_facts: vec![(clean, "observable_via".to_string(), "agent_browser".to_string())],
        })
    }
}

#[derive(Debug, Clone)]
pub struct LinuxKbTool {
    pub python_bin: Option<PathBuf>,
    pub query_script: Option<PathBuf>,
    pub db_path: Option<PathBuf>,
}

impl LinuxKbTool {
    pub fn discover(repo_root: &Path) -> Self {
        let py = repo_root.join(".venv").join("bin").join("python");
        let script = repo_root.join("ugly-cognitive-services").join("query_duckdb.py");
        let db1 = repo_root.join("linux_7.3.7_kb.duckdb");
        let db2 = repo_root.join("data").join("kernel.duckdb");
        Self {
            python_bin: py.exists().then_some(py),
            query_script: script.exists().then_some(script),
            db_path: if db1.exists() { Some(db1) } else if db2.exists() { Some(db2) } else { None },
        }
    }
}

impl CognitiveTool for LinuxKbTool {
    fn name(&self) -> &'static str {
        "linux-kb"
    }

    fn is_available(&self) -> bool {
        self.python_bin.is_some() && self.db_path.is_some()
    }

    fn query_concept(&self, term: &str) -> Option<ToolObservation> {
        let (Some(py), Some(db)) = (&self.python_bin, &self.db_path) else {
            return None;
        };
        let clean = normalize_surface(term);
        if clean.is_empty() || !clean.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
            return None;
        }
        let code = "import sys, duckdb\ncon=duckdb.connect(sys.argv[1], read_only=True)\nt=[r[0] for r in con.execute('SHOW TABLES').fetchall()]\nprint(','.join(t))";
        let out = Command::new(py).args(["-c", code]).arg(db).output().ok()?;
        if !out.status.success() {
            return None;
        }
        let tables = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if tables.is_empty() {
            return None;
        }
        Some(ToolObservation {
            tool_name: "linux-kb".to_string(),
            confidence: 0.75,
            summary: format!("duckdb tables=[{tables}] queried={clean}"),
            discovered_facts: vec![(clean, "queryable_in".to_string(), "kernel_kb".to_string())],
        })
    }
}

#[derive(Default)]
pub struct ToolRegistry {
    tools: Vec<Box<dyn CognitiveTool>>,
}

impl ToolRegistry {
    pub fn discover(workspace_root: &Path) -> Self {
        let repo_root = workspace_root
            .canonicalize()
            .ok()
            .and_then(|p| p.parent().map(Path::to_path_buf))
            .unwrap_or_else(|| workspace_root.to_path_buf());
        let mut tools: Vec<Box<dyn CognitiveTool>> = Vec::new();
        tools.push(Box::new(ManPagesTool::discover(&repo_root)));
        tools.push(Box::new(AgentBrowserTool::default_unix()));
        tools.push(Box::new(LinuxKbTool::discover(&repo_root)));
        Self { tools }
    }

    pub fn active_tool_names(&self) -> Vec<&'static str> {
        self.tools
            .iter()
            .filter(|t| t.is_available())
            .map(|t| t.name())
            .collect()
    }

    pub fn probe_term(&self, term: &str) -> Vec<ToolObservation> {
        let mut out = Vec::new();
        for t in &self.tools {
            if t.is_available() {
                if let Some(obs) = t.query_concept(term) {
                    out.push(obs);
                }
            }
        }
        out
    }
}
