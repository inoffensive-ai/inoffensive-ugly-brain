//! `euglena` — Adaptive filesystem organism & ontology-aware semantic RAG daemon (pure Rust `std`).
//!
//! Lifecycle:
//! - Dormant/Resting -> exponentially increases sleep interval when nothing changes (`min_sleep` -> `max_sleep`),
//!   while listening on Linux `inotify` (`IN_CLOSE_WRITE | IN_CREATE | IN_MODIFY | IN_MOVED_TO`) via `poll()`.
//! - Active -> wakes immediately on an `fs.file` write event (or poll cycle), identifies file type
//!   (known registry -> `file --brief --mime-type` -> optional online resolver hook), parses text into
//!   a **Semantic Blob Vector** + **Token-Indexed Concept Ontology Graph**.
//! - Multi-word expression dictionary collapses known expressions into single concept IDs, categorizes
//!   grammatical (`Noun`/`Verb`/...) + clause (`Subject`/`Predicate`/`Object`) roles, attaches multi-value
//!   ontology attributes per node (e.g. `rel="aunt, sister"`), stores **only diffs** when re-ingested,
//!   detects semantic equivalence across files, and answers natural-language queries.
//!
//! Build & Test:
//!   rustc --edition 2021 -O euglena.rs -o euglena
//!   rustc --edition 2021 --test euglena.rs -o euglena_test && ./euglena_test
//!   ./euglena watch <dir> [--state euglena_state.tsv]
//!   ./euglena compare <file_a> <file_b>
//!   ./euglena ask <dir> "<question>"

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{self, Command};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

// ============================================================================
// 1. Linux `inotify` + `poll` + `SIGINT/SIGTERM` FFI (Zero External Crates)
// ============================================================================

const IN_MODIFY: u32 = 0x0000_0002;
const IN_CLOSE_WRITE: u32 = 0x0000_0008;
const IN_MOVED_TO: u32 = 0x0000_0080;
const IN_CREATE: u32 = 0x0000_0100;
const IN_NONBLOCK: i32 = 0x0000_0800;
const IN_CLOEXEC: i32 = 0x0008_0000;
const POLLIN: i16 = 0x0001;

#[repr(C)]
struct PollFd {
    fd: i32,
    events: i16,
    revents: i16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct InotifyEventHeader {
    wd: i32,
    mask: u32,
    cookie: u32,
    len: u32,
}

#[link(name = "c")]
extern "C" {
    fn inotify_init1(flags: i32) -> i32;
    fn inotify_add_watch(fd: i32, pathname: *const u8, mask: u32) -> i32;
    fn poll(fds: *mut PollFd, nfds: usize, timeout: i32) -> i32;
    fn read(fd: i32, buf: *mut std::ffi::c_void, count: usize) -> isize;
    fn close(fd: i32) -> i32;
    fn signal(sig: i32, handler: extern "C" fn(i32)) -> usize;
}

static STOP_REQUESTED: AtomicBool = AtomicBool::new(false);

extern "C" fn on_signal(_sig: i32) {
    STOP_REQUESTED.store(true, Ordering::SeqCst);
}

struct InotifyWatcher {
    fd: i32,
    watch_to_dir: HashMap<i32, PathBuf>,
}

impl InotifyWatcher {
    fn new(root: &Path) -> Result<Self, String> {
        let fd = unsafe { inotify_init1(IN_NONBLOCK | IN_CLOEXEC) };
        if fd < 0 {
            return Err("inotify_init1 failed".to_string());
        }
        let mut w = Self {
            fd,
            watch_to_dir: HashMap::new(),
        };
        w.add_tree(root)?;
        Ok(w)
    }

    fn add_dir(&mut self, dir: &Path) -> Result<(), String> {
        let mut cpath = dir.to_string_lossy().as_bytes().to_vec();
        cpath.push(0);
        let mask = IN_CLOSE_WRITE | IN_CREATE | IN_MODIFY | IN_MOVED_TO;
        let wd = unsafe { inotify_add_watch(self.fd, cpath.as_ptr(), mask) };
        if wd < 0 {
            return Err(format!("inotify_add_watch failed for {}", dir.display()));
        }
        self.watch_to_dir.insert(wd, dir.to_path_buf());
        Ok(())
    }

    fn add_tree(&mut self, dir: &Path) -> Result<(), String> {
        self.add_dir(dir)?;
        if let Ok(rd) = fs::read_dir(dir) {
            for ent in rd.flatten() {
                let p = ent.path();
                if p.is_dir() && !is_ignored_name(&p) {
                    let _ = self.add_tree(&p);
                }
            }
        }
        Ok(())
    }

    /// Sleep up to `timeout_ms`, waking immediately if an `fs.file` write event arrives.
    fn wait_events(&mut self, timeout_ms: i32) -> Vec<PathBuf> {
        let mut pfd = PollFd {
            fd: self.fd,
            events: POLLIN,
            revents: 0,
        };
        let rc = unsafe { poll(&mut pfd as *mut PollFd, 1, timeout_ms) };
        if rc <= 0 || (pfd.revents & POLLIN) == 0 {
            return Vec::new();
        }
        let mut buf = [0u8; 8192];
        let mut changed = Vec::new();
        let hdr_sz = std::mem::size_of::<InotifyEventHeader>();
        loop {
            let n = unsafe { read(self.fd, buf.as_mut_ptr() as *mut std::ffi::c_void, buf.len()) };
            if n <= 0 {
                break;
            }
            let n = n as usize;
            let mut off = 0usize;
            while off + hdr_sz <= n {
                let hdr = unsafe { *(buf.as_ptr().add(off) as *const InotifyEventHeader) };
                off += hdr_sz;
                let name_len = hdr.len as usize;
                let name_end = (off + name_len).min(n);
                let raw_name = &buf[off..name_end];
                off = name_end;
                let nul_pos = raw_name.iter().position(|&b| b == 0).unwrap_or(raw_name.len());
                let fname = String::from_utf8_lossy(&raw_name[..nul_pos]).to_string();
                if let Some(base) = self.watch_to_dir.get(&hdr.wd).cloned() {
                    let full = if fname.is_empty() { base } else { base.join(&fname) };
                    if full.is_dir() && !is_ignored_name(&full) {
                        let _ = self.add_tree(&full);
                    } else if full.is_file() && !is_ignored_name(&full) {
                        changed.push(full);
                    }
                }
            }
        }
        changed
    }
}

impl Drop for InotifyWatcher {
    fn drop(&mut self) {
        if self.fd >= 0 {
            unsafe {
                close(self.fd);
            }
        }
    }
}

fn is_ignored_name(p: &Path) -> bool {
    p.file_name()
        .and_then(|s| s.to_str())
        .map(|s| s.starts_with('.') || s.ends_with(".tmp") || s.ends_with(".swp"))
        .unwrap_or(false)
}

// ============================================================================
// 2. Adaptive Organism State & File Type Discovery (`known -> file -> online`)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrganismState {
    Active,
    Resting,
    Dormant,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FileInterpreter {
    KnownRagText { format: String },
    KnownStructured { format: String },
    DetectedViaFileTool { mime: String },
    ResolvedOnline { schema_url: String },
    UnsupportedBinary { mime: String },
}

pub trait OnlineSchemaResolver {
    fn lookup_interpreter(&self, mime_or_ext: &str) -> Option<String>;
}

pub struct DefaultOnlineResolver;

impl OnlineSchemaResolver for DefaultOnlineResolver {
    /// Checks local/curated MIME knowledge; hook point for live HTTP fetch when enabled.
    fn lookup_interpreter(&self, mime_or_ext: &str) -> Option<String> {
        match mime_or_ext {
            "application/x-ndjson" | "application/jsonl" => Some("https://jsonlines.org/".to_string()),
            "text/x-rst" => Some("https://docutils.sourceforge.io/rst.html".to_string()),
            _ => None,
        }
    }
}

pub fn identify_file_type(
    path: &Path,
    known_rag_exts: &BTreeSet<String>,
    resolver: &dyn OnlineSchemaResolver,
) -> FileInterpreter {
    if let Some(ext) = path.extension().and_then(|e| e.to_str()).map(|s| s.to_ascii_lowercase()) {
        if matches!(ext.as_str(), "json" | "toml" | "csv" | "xml") {
            return FileInterpreter::KnownStructured { format: ext };
        }
        if known_rag_exts.contains(&ext) {
            return FileInterpreter::KnownRagText { format: ext };
        }
    }

    // Fallback 1: invoke system `file --brief --mime-type`
    if let Ok(out) = Command::new("file")
        .args(["--brief", "--mime-type"])
        .arg(path)
        .output()
    {
        if out.status.success() {
            let mime = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if mime.starts_with("text/") || mime == "application/json" || mime == "application/xml" {
                return FileInterpreter::DetectedViaFileTool { mime };
            }
            if let Some(url) = resolver.lookup_interpreter(&mime) {
                return FileInterpreter::ResolvedOnline { schema_url: url };
            }
            return FileInterpreter::UnsupportedBinary { mime };
        }
    }

    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        if let Some(url) = resolver.lookup_interpreter(ext) {
            return FileInterpreter::ResolvedOnline { schema_url: url };
        }
    }
    FileInterpreter::UnsupportedBinary {
        mime: "application/octet-stream".to_string(),
    }
}

// ============================================================================
// 3. Dictionary, Multi-Word Expression Tokenizer, POS + Clause Categorization
// ============================================================================

pub type ConceptId = u32;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum PartOfSpeech {
    Noun,
    Verb,
    Adjective,
    Adverb,
    Pronoun,
    Preposition,
    Conjunction,
    Relation,
    Unknown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ClauseRole {
    Subject,
    Predicate,
    Object,
    Modifier,
    Attribute,
}

#[derive(Debug, Clone)]
pub struct DictionaryEntry {
    pub id: ConceptId,
    pub surface: String,
    pub pos: PartOfSpeech,
    pub ontology_tags: Vec<String>,
}

/// Token-ID dictionary supporting multi-word phrase collapse (`"artificial intelligence"` -> 1 ID)
/// and ontological tag attachment.
pub struct ConceptDictionary {
    next_id: ConceptId,
    phrase_to_id: HashMap<String, ConceptId>,
    entries: BTreeMap<ConceptId, DictionaryEntry>,
    max_phrase_words: usize,
}

impl ConceptDictionary {
    pub fn with_defaults() -> Self {
        let mut d = Self {
            next_id: 1,
            phrase_to_id: HashMap::new(),
            entries: BTreeMap::new(),
            max_phrase_words: 1,
        };
        // Seed common multi-word expressions as single atomic concepts
        d.register("operating system", PartOfSpeech::Noun, &["system", "software"]);
        d.register("artificial intelligence", PartOfSpeech::Noun, &["ai", "cognition"]);
        d.register("neural network", PartOfSpeech::Noun, &["ai", "model"]);
        d.register("knowledge graph", PartOfSpeech::Noun, &["rag", "structure"]);
        d.register("semantic vector", PartOfSpeech::Noun, &["rag", "embedding"]);
        d.register("natural correction", PartOfSpeech::Noun, &["feedback", "sensor"]);
        d.register("self aware", PartOfSpeech::Adjective, &["consciousness"]);
        d.register("depends on", PartOfSpeech::Verb, &["dependency", "causal"]);
        d.register("leads to", PartOfSpeech::Verb, &["causal", "progression"]);
        d.register("belongs to", PartOfSpeech::Verb, &["ownership", "hierarchy"]);
        d.register("is a", PartOfSpeech::Relation, &["taxonomy", "inheritance"]);

        // Seed core verbs, pronouns, prepositions, conjunctions
        for w in [
            "is", "are", "was", "were", "has", "have", "had", "reads", "read", "writes", "write",
            "watches", "watch", "sleeps", "sleep", "wakes", "wake", "learns", "learn", "creates",
            "create", "connects", "connect", "causes", "cause", "maximizes", "minimizes", "stores",
            "store", "contains", "contain", "defines", "define", "represents", "represent",
        ] {
            d.register(w, PartOfSpeech::Verb, &["action"]);
        }
        for w in ["i", "you", "he", "she", "it", "we", "they", "who", "what", "which"] {
            d.register(w, PartOfSpeech::Pronoun, &["entity_ref"]);
        }
        for w in ["in", "on", "at", "by", "with", "from", "to", "for", "of", "into", "between"] {
            d.register(w, PartOfSpeech::Preposition, &["relation_marker"]);
        }
        for w in ["and", "or", "but", "then", "if", "when", "because", "while"] {
            d.register(w, PartOfSpeech::Conjunction, &["connector"]);
        }
        d
    }

    pub fn register(&mut self, phrase: &str, pos: PartOfSpeech, tags: &[&str]) -> ConceptId {
        let norm = normalize_phrase(phrase);
        if let Some(&id) = self.phrase_to_id.get(&norm) {
            if let Some(e) = self.entries.get_mut(&id) {
                for t in tags {
                    let ts = (*t).to_string();
                    if !e.ontology_tags.contains(&ts) {
                        e.ontology_tags.push(ts);
                    }
                }
            }
            return id;
        }
        let words = norm.split_whitespace().count();
        if words > self.max_phrase_words {
            self.max_phrase_words = words;
        }
        let id = self.next_id;
        self.next_id += 1;
        self.phrase_to_id.insert(norm.clone(), id);
        self.entries.insert(
            id,
            DictionaryEntry {
                id,
                surface: norm,
                pos,
                ontology_tags: tags.iter().map(|s| (*s).to_string()).collect(),
            },
        );
        id
    }

    pub fn register_or_infer(&mut self, word: &str) -> ConceptId {
        let norm = normalize_phrase(word);
        if let Some(&id) = self.phrase_to_id.get(&norm) {
            return id;
        }
        let pos = infer_pos(&norm);
        self.register(&norm, pos, &[])
    }

    pub fn get(&self, id: ConceptId) -> Option<&DictionaryEntry> {
        self.entries.get(&id)
    }

    pub fn lookup_id(&self, phrase: &str) -> Option<ConceptId> {
        self.phrase_to_id.get(&normalize_phrase(phrase)).copied()
    }
}

fn normalize_phrase(s: &str) -> String {
    s.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase()
}

fn infer_pos(w: &str) -> PartOfSpeech {
    if w.ends_with("ly") && w.len() > 3 {
        PartOfSpeech::Adverb
    } else if w.ends_with("ous") || w.ends_with("ful") || w.ends_with("able") || w.ends_with("ive") {
        PartOfSpeech::Adjective
    } else if w.ends_with("ing") || w.ends_with("ed") || w.ends_with("izes") || w.ends_with("ize") {
        PartOfSpeech::Verb
    } else {
        PartOfSpeech::Noun
    }
}

#[derive(Debug, Clone)]
pub struct AnalyzedToken {
    pub concept_id: ConceptId,
    pub surface: String,
    pub pos: PartOfSpeech,
    pub role: ClauseRole,
    pub attrs: BTreeMap<String, Vec<String>>,
}

#[derive(Debug, Clone)]
pub struct ParsedClause {
    pub raw: String,
    pub tokens: Vec<AnalyzedToken>,
    pub subject_ids: Vec<ConceptId>,
    pub predicate_ids: Vec<ConceptId>,
    pub object_ids: Vec<ConceptId>,
    pub edges: Vec<(ConceptId, ConceptId, ConceptId)>,
}

const STOPWORDS: &[&str] = &["the", "a", "an", "this", "that", "these", "those", "very", "just"];

/// Split raw text into clauses/sentences, collapsing multi-word dictionary expressions into 1 concept ID,
/// extracting inline `key="val, val2"` attributes (such as `rel="aunt, sister"`), and assigning POS + clause roles.
pub fn parse_text_into_clauses(dict: &mut ConceptDictionary, text: &str) -> Vec<ParsedClause> {
    let mut clauses = Vec::new();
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

        // Longest-match greedy multi-word expression collapsing
        let mut raw_concepts: Vec<(ConceptId, String, PartOfSpeech)> = Vec::new();
        let mut i = 0usize;
        while i < words.len() {
            let max_span = dict.max_phrase_words.min(words.len() - i);
            let mut matched: Option<(usize, ConceptId)> = None;
            for span in (2..=max_span).rev() {
                let candidate = words[i..i + span].join(" ");
                if let Some(id) = dict.lookup_id(&candidate) {
                    matched = Some((span, id));
                    break;
                }
            }
            if let Some((span, id)) = matched {
                let e = dict.get(id).unwrap().clone();
                raw_concepts.push((id, e.surface, e.pos));
                i += span;
            } else {
                let w = &words[i];
                if !STOPWORDS.contains(&w.as_str()) {
                    let id = dict.register_or_infer(w);
                    let e = dict.get(id).unwrap().clone();
                    raw_concepts.push((id, e.surface, e.pos));
                }
                i += 1;
            }
        }

        if raw_concepts.is_empty() {
            continue;
        }

        // Categorize Subject -> Predicate -> Object around the primary Verb/Relation pivot
        let verb_pos = raw_concepts
            .iter()
            .position(|(_, _, p)| matches!(p, PartOfSpeech::Verb | PartOfSpeech::Relation));

        let mut tokens = Vec::with_capacity(raw_concepts.len());
        let mut subject_ids = Vec::new();
        let mut predicate_ids = Vec::new();
        let mut object_ids = Vec::new();

        for (idx, (cid, surf, pos)) in raw_concepts.into_iter().enumerate() {
            let role = match verb_pos {
                Some(vp) if idx < vp => {
                    if matches!(pos, PartOfSpeech::Noun | PartOfSpeech::Pronoun) {
                        subject_ids.push(cid);
                        ClauseRole::Subject
                    } else {
                        ClauseRole::Modifier
                    }
                }
                Some(vp) if idx == vp => {
                    predicate_ids.push(cid);
                    ClauseRole::Predicate
                }
                Some(_) => {
                    if matches!(pos, PartOfSpeech::Noun | PartOfSpeech::Pronoun) {
                        object_ids.push(cid);
                        ClauseRole::Object
                    } else if matches!(pos, PartOfSpeech::Verb) {
                        predicate_ids.push(cid);
                        ClauseRole::Predicate
                    } else {
                        ClauseRole::Modifier
                    }
                }
                None => {
                    if matches!(pos, PartOfSpeech::Noun | PartOfSpeech::Pronoun) {
                        subject_ids.push(cid);
                        ClauseRole::Subject
                    } else {
                        ClauseRole::Modifier
                    }
                }
            };

            let mut attrs = BTreeMap::new();
            if !inline_attrs.is_empty() && matches!(role, ClauseRole::Subject | ClauseRole::Object) {
                for (k, vals) in &inline_attrs {
                    attrs.insert(k.clone(), vals.clone());
                }
            }
            tokens.push(AnalyzedToken {
                concept_id: cid,
                surface: surf,
                pos,
                role,
                attrs,
            });
        }

        let mut edges = Vec::new();
        if let Some(&pred) = predicate_ids.first() {
            for &s in &subject_ids {
                for &o in &object_ids {
                    edges.push((s, pred, o));
                }
            }
        }

        // Also turn inline attributes like `rel="aunt, sister"` into token-based graph edges
        if !inline_attrs.is_empty() {
            if let Some(&subj) = subject_ids.first().or_else(|| object_ids.first()) {
                for (k, vals) in &inline_attrs {
                    let rel_id = dict.register(k, PartOfSpeech::Relation, &["ontology_attr"]);
                    for v in vals {
                        let val_id = dict.register_or_infer(v);
                        edges.push((subj, rel_id, val_id));
                    }
                }
            }
        }

        clauses.push(ParsedClause {
            raw: trimmed.to_string(),
            tokens,
            subject_ids,
            predicate_ids,
            object_ids,
            edges,
        });
    }
    clauses
}

fn split_clauses(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    for ch in text.chars() {
        if ch == '"' {
            in_quotes = !in_quotes;
            cur.push(ch);
            continue;
        }
        if !in_quotes && matches!(ch, '\n' | '.' | '!' | '?' | ';') {
            if !cur.trim().is_empty() {
                out.push(cur.trim().to_string());
            }
            cur.clear();
        } else {
            cur.push(ch);
        }
    }
    if !cur.trim().is_empty() {
        out.push(cur.trim().to_string());
    }
    out
}

/// Extract `key="val1, val2"` ontology annotations from text.
fn extract_inline_attrs(line: &str) -> BTreeMap<String, Vec<String>> {
    let mut map: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let bytes = line.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'=' && i + 1 < bytes.len() && bytes[i + 1] == b'"' {
            let mut k_start = i;
            while k_start > 0 && (bytes[k_start - 1].is_ascii_alphanumeric() || bytes[k_start - 1] == b'_') {
                k_start -= 1;
            }
            let key = String::from_utf8_lossy(&bytes[k_start..i]).to_ascii_lowercase();
            let v_start = i + 2;
            if let Some(rel_end) = line[v_start..].find('"') {
                let raw_vals = &line[v_start..v_start + rel_end];
                let vals: Vec<String> = raw_vals
                    .split(',')
                    .map(|s| normalize_phrase(s))
                    .filter(|s| !s.is_empty())
                    .collect();
                if !key.is_empty() && !vals.is_empty() {
                    map.entry(key).or_default().extend(vals);
                }
                i = v_start + rel_end + 1;
                continue;
            }
        }
        i += 1;
    }
    map
}

fn lex_words(clause: &str) -> Vec<String> {
    let mut cleaned = String::with_capacity(clause.len());
    let mut in_quotes = false;
    // Strip inline `key="..."` metadata segments before word tokenization so `"aunt, sister"` isn't double-counted as prose
    let bytes = clause.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'=' && i + 1 < bytes.len() && bytes[i + 1] == b'"' {
            // Backtrack key in `cleaned`
            while cleaned.chars().last().map(|c| c.is_ascii_alphanumeric() || c == '_').unwrap_or(false) {
                cleaned.pop();
            }
            if let Some(end_q) = clause[i + 2..].find('"') {
                i = i + 2 + end_q + 1;
                continue;
            }
        }
        let ch = clause[i..].chars().next().unwrap();
        if ch == '"' {
            in_quotes = !in_quotes;
        }
        if ch.is_alphanumeric() || ch == '_' {
            cleaned.push(ch.to_ascii_lowercase());
        } else {
            cleaned.push(' ');
        }
        i += ch.len_utf8();
    }
    let _ = in_quotes;
    cleaned.split_whitespace().map(|s| s.to_string()).collect()
}

// ============================================================================
// 4. Semantic Blob Vector + Token Concept Graph + Incremental Diff RAG Store
// ============================================================================

const BLOB_DIMS: usize = 64;

#[derive(Debug, Clone)]
pub struct SemanticBlobVector {
    /// Sparse token-ID weights (concept_id -> weighted frequency).
    pub sparse: BTreeMap<ConceptId, f32>,
    /// Compact fixed-width dense hash projection (L2-normalized) for O(1) blob similarity.
    pub dense: [f32; BLOB_DIMS],
}

impl SemanticBlobVector {
    pub fn from_clauses(clauses: &[ParsedClause]) -> Self {
        let mut sparse: BTreeMap<ConceptId, f32> = BTreeMap::new();
        for c in clauses {
            for t in &c.tokens {
                let role_w = match t.role {
                    ClauseRole::Subject => 1.5,
                    ClauseRole::Predicate => 1.35,
                    ClauseRole::Object => 1.25,
                    ClauseRole::Attribute => 1.15,
                    ClauseRole::Modifier => 0.85,
                };
                *sparse.entry(t.concept_id).or_insert(0.0) += role_w;
            }
        }
        let mut dense = [0.0f32; BLOB_DIMS];
        for (&cid, &w) in &sparse {
            let bucket = ((cid as usize).wrapping_mul(2654435761)) % BLOB_DIMS;
            let sign = if ((cid ^ (cid >> 3)) & 1) == 0 { 1.0 } else { -1.0 };
            dense[bucket] += sign * w;
        }
        let norm: f32 = dense.iter().map(|v| v * v).sum::<f32>().sqrt();
        if norm > 0.0 {
            for v in &mut dense {
                *v /= norm;
            }
        }
        Self { sparse, dense }
    }

    pub fn cosine(&self, other: &Self) -> f32 {
        // Blend exact sparse concept overlap (70%) + dense blob signature (30%)
        let sparse_dot: f32 = self
            .sparse
            .iter()
            .filter_map(|(k, v)| other.sparse.get(k).map(|ov| v * ov))
            .sum();
        let n1: f32 = self.sparse.values().map(|v| v * v).sum::<f32>().sqrt();
        let n2: f32 = other.sparse.values().map(|v| v * v).sum::<f32>().sqrt();
        let sparse_cos = if n1 > 0.0 && n2 > 0.0 { sparse_dot / (n1 * n2) } else { 0.0 };
        let dense_cos: f32 = self.dense.iter().zip(other.dense.iter()).map(|(a, b)| a * b).sum();
        (0.70 * sparse_cos + 0.30 * dense_cos).clamp(-1.0, 1.0)
    }

    /// Difference vector `new - old` (only non-zero changed concepts).
    pub fn diff(&self, previous: &Self) -> BTreeMap<ConceptId, f32> {
        let mut delta = BTreeMap::new();
        let mut keys: BTreeSet<ConceptId> = self.sparse.keys().copied().collect();
        keys.extend(previous.sparse.keys().copied());
        for k in keys {
            let d = self.sparse.get(&k).copied().unwrap_or(0.0)
                - previous.sparse.get(&k).copied().unwrap_or(0.0);
            if d.abs() > 1e-5 {
                delta.insert(k, d);
            }
        }
        delta
    }
}

#[derive(Debug, Clone, Default)]
pub struct GraphNode {
    pub concept_id: ConceptId,
    pub roles: BTreeSet<ClauseRole>,
    pub pos_set: BTreeSet<PartOfSpeech>,
    /// Multi-value attributes per node, e.g. `rel -> {"aunt", "sister"}`
    pub attrs: BTreeMap<String, BTreeSet<String>>,
    pub frequency: u32,
}

#[derive(Debug, Clone)]
pub struct ConceptGraph {
    pub nodes: BTreeMap<ConceptId, GraphNode>,
    /// Token-ID triples: `(subject_id, relation_or_predicate_id, object_id) -> occurrence_count`
    pub edges: BTreeMap<(ConceptId, ConceptId, ConceptId), u32>,
}

impl ConceptGraph {
    pub fn from_clauses(clauses: &[ParsedClause]) -> Self {
        let mut nodes: BTreeMap<ConceptId, GraphNode> = BTreeMap::new();
        let mut edges: BTreeMap<(ConceptId, ConceptId, ConceptId), u32> = BTreeMap::new();
        for c in clauses {
            for t in &c.tokens {
                let n = nodes.entry(t.concept_id).or_insert_with(|| GraphNode {
                    concept_id: t.concept_id,
                    ..Default::default()
                });
                n.roles.insert(t.role);
                n.pos_set.insert(t.pos);
                n.frequency += 1;
                for (k, vals) in &t.attrs {
                    n.attrs.entry(k.clone()).or_default().extend(vals.iter().cloned());
                }
            }
            for &edge in &c.edges {
                *edges.entry(edge).or_insert(0) += 1;
            }
        }
        Self { nodes, edges }
    }

    pub fn edge_jaccard(&self, other: &Self) -> f32 {
        if self.edges.is_empty() && other.edges.is_empty() {
            return 0.0;
        }
        let s1: BTreeSet<_> = self.edges.keys().collect();
        let s2: BTreeSet<_> = other.edges.keys().collect();
        let inter = s1.intersection(&s2).count() as f32;
        let union = s1.union(&s2).count() as f32;
        if union == 0.0 { 0.0 } else { inter / union }
    }
}

#[derive(Debug, Clone)]
pub struct FileDelta {
    pub revision: u32,
    pub ts_ms: u128,
    pub sha256: String,
    pub added_clauses: Vec<String>,
    pub removed_clauses: Vec<String>,
    pub added_edges: Vec<(ConceptId, ConceptId, ConceptId)>,
    pub removed_edges: Vec<(ConceptId, ConceptId, ConceptId)>,
    pub vector_delta: BTreeMap<ConceptId, f32>,
}

#[derive(Debug, Clone)]
pub struct FileKnowledge {
    pub path: String,
    pub interpreter: FileInterpreter,
    pub latest_sha256: String,
    pub latest_clauses: Vec<String>,
    pub blob: SemanticBlobVector,
    pub graph: ConceptGraph,
    pub deltas: Vec<FileDelta>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IngestOutcome {
    Added { revision: u32, concepts: usize, edges: usize },
    DeltaStored { revision: u32, added_clauses: usize, removed_clauses: usize, delta_concepts: usize },
    UnchangedDuplicate,
    SkippedBinary(String),
}

pub struct EuglenaBrain {
    pub dict: ConceptDictionary,
    pub known_rag_exts: BTreeSet<String>,
    pub files: BTreeMap<String, FileKnowledge>,
    pub resolver: Box<dyn OnlineSchemaResolver>,
}

impl EuglenaBrain {
    pub fn new() -> Self {
        let exts = ["txt", "md", "rs", "toml", "json", "csv", "py", "c", "h", "log"]
            .into_iter()
            .map(str::to_string)
            .collect();
        Self {
            dict: ConceptDictionary::with_defaults(),
            known_rag_exts: exts,
            files: BTreeMap::new(),
            resolver: Box::new(DefaultOnlineResolver),
        }
    }

    pub fn ingest_file(&mut self, path: &Path) -> Result<IngestOutcome, String> {
        let interp = identify_file_type(path, &self.known_rag_exts, self.resolver.as_ref());
        if let FileInterpreter::UnsupportedBinary { ref mime } = interp {
            return Ok(IngestOutcome::SkippedBinary(mime.clone()));
        }

        let content = fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        self.ingest_content(&path.to_string_lossy(), interp, &content)
    }

    /// Ingest content with strict deduplication: identical SHA-256 stores zero new data;
    /// updated files store ONLY `FileDelta` (clause diff, edge diff, vector delta).
    pub fn ingest_content(
        &mut self,
        key: &str,
        interp: FileInterpreter,
        content: &str,
    ) -> Result<IngestOutcome, String> {
        let sha = sha256_hex(content.as_bytes());
        if let Some(existing) = self.files.get(key) {
            if existing.latest_sha256 == sha {
                return Ok(IngestOutcome::UnchangedDuplicate);
            }
        }

        let parsed = parse_text_into_clauses(&mut self.dict, content);
        let new_blob = SemanticBlobVector::from_clauses(&parsed);
        let new_graph = ConceptGraph::from_clauses(&parsed);
        let new_clauses: Vec<String> = parsed.iter().map(|c| c.raw.clone()).collect();
        let ts_ms = now_ms();

        if let Some(prev) = self.files.get_mut(key) {
            let rev = (prev.deltas.len() as u32) + 1;
            let old_set: BTreeSet<&str> = prev.latest_clauses.iter().map(String::as_str).collect();
            let new_set: BTreeSet<&str> = new_clauses.iter().map(String::as_str).collect();
            let added_clauses: Vec<String> = new_set.difference(&old_set).map(|s| (*s).to_string()).collect();
            let removed_clauses: Vec<String> = old_set.difference(&new_set).map(|s| (*s).to_string()).collect();

            let old_edges: BTreeSet<_> = prev.graph.edges.keys().copied().collect();
            let new_edges: BTreeSet<_> = new_graph.edges.keys().copied().collect();
            let added_edges: Vec<_> = new_edges.difference(&old_edges).copied().collect();
            let removed_edges: Vec<_> = old_edges.difference(&new_edges).copied().collect();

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
            prev.latest_clauses = new_clauses;
            prev.blob = new_blob;
            prev.graph = new_graph;
            prev.interpreter = interp;

            return Ok(IngestOutcome::DeltaStored {
                revision: rev,
                added_clauses: added_c,
                removed_clauses: rem_c,
                delta_concepts: d_cnt,
            });
        }

        let concept_count = new_graph.nodes.len();
        let edge_count = new_graph.edges.len();
        let initial_edges: Vec<_> = new_graph.edges.keys().copied().collect();
        let initial_delta = FileDelta {
            revision: 1,
            ts_ms,
            sha256: sha.clone(),
            added_clauses: new_clauses.clone(),
            removed_clauses: Vec::new(),
            added_edges: initial_edges,
            removed_edges: Vec::new(),
            vector_delta: new_blob.sparse.clone(),
        };

        self.files.insert(
            key.to_string(),
            FileKnowledge {
                path: key.to_string(),
                interpreter: interp,
                latest_sha256: sha,
                latest_clauses: new_clauses,
                blob: new_blob,
                graph: new_graph,
                deltas: vec![initial_delta],
            },
        );

        Ok(IngestOutcome::Added {
            revision: 1,
            concepts: concept_count,
            edges: edge_count,
        })
    }

    /// Check whether two files share semantic meaning (`cosine_similarity + graph_jaccard`).
    pub fn compare_meaning(&self, path_a: &str, path_b: &str) -> Option<(f32, f32, bool)> {
        let a = self.files.get(path_a)?;
        let b = self.files.get(path_b)?;
        let vec_sim = a.blob.cosine(&b.blob);
        let graph_sim = a.graph.edge_jaccard(&b.graph);
        let combined = 0.70 * vec_sim + 0.30 * graph_sim;
        Some((vec_sim, graph_sim, combined >= 0.65))
    }

    /// Answer a question using Semantic Blob similarity + Concept Graph overlap, including diff queries.
    pub fn answer(&mut self, question: &str) -> String {
        if self.files.is_empty() {
            return "No files ingested yet.".to_string();
        }
        let q_clauses = parse_text_into_clauses(&mut self.dict, question);
        let q_blob = SemanticBlobVector::from_clauses(&q_clauses);
        let q_graph = ConceptGraph::from_clauses(&q_clauses);
        let q_lower = question.to_ascii_lowercase();
        let asking_diff = q_lower.contains("changed") || q_lower.contains("diff");

        let mut ranked: Vec<(f32, &FileKnowledge)> = self
            .files
            .values()
            .map(|fk| {
                let v = q_blob.cosine(&fk.blob);
                let g = q_graph.edge_jaccard(&fk.graph);
                let score = 0.75 * v + 0.25 * g;
                (score, fk)
            })
            .collect();
        ranked.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

        let Some((best_score, best_file)) = ranked.first() else {
            return "No matching knowledge found.".to_string();
        };

        if asking_diff {
            if let Some(last) = best_file.deltas.last() {
                return format!(
                    "file={} rev={} (+{} clauses, -{} clauses, delta_concepts={}) added={:?} removed={:?}",
                    best_file.path,
                    last.revision,
                    last.added_clauses.len(),
                    last.removed_clauses.len(),
                    last.vector_delta.len(),
                    last.added_clauses,
                    last.removed_clauses
                );
            }
        }

        // Find best matching clause inside top file
        let mut best_clause = best_file.latest_clauses.first().cloned().unwrap_or_default();
        let mut best_clause_score = -1.0f32;
        for cl in &best_file.latest_clauses {
            let parsed = parse_text_into_clauses(&mut self.dict, cl);
            let b = SemanticBlobVector::from_clauses(&parsed);
            let s = q_blob.cosine(&b);
            if s > best_clause_score {
                best_clause_score = s;
                best_clause = cl.clone();
            }
        }

        // Gather relevant ontology relations
        let mut rel_notes = Vec::new();
        for &(s, r, o) in best_file.graph.edges.keys() {
            if q_blob.sparse.contains_key(&s) || q_blob.sparse.contains_key(&o) || q_blob.sparse.contains_key(&r) {
                let sn = self.dict.get(s).map(|e| e.surface.as_str()).unwrap_or("?");
                let rn = self.dict.get(r).map(|e| e.surface.as_str()).unwrap_or("?");
                let on = self.dict.get(o).map(|e| e.surface.as_str()).unwrap_or("?");
                rel_notes.push(format!("({sn}) -[{rn}]-> ({on})"));
            }
        }

        format!(
            "best_file={} (score={:.3}) | answer=\"{}\" | relations=[{}]",
            best_file.path,
            best_score,
            best_clause,
            rel_notes.into_iter().take(6).collect::<Vec<_>>().join("; ")
        )
    }

    pub fn save_snapshot(&self, path: &Path) -> Result<(), String> {
        let mut out = String::new();
        out.push_str("# euglena semantic state\n");
        for (id, e) in &self.dict.entries {
            out.push_str(&format!("DICT\t{id}\t{:?}\t{}\t{}\n", e.pos, e.surface, e.ontology_tags.join(",")));
        }
        for fk in self.files.values() {
            out.push_str(&format!(
                "FILE\t{}\t{}\trevs={}\tconcepts={}\tedges={}\n",
                fk.path,
                fk.latest_sha256,
                fk.deltas.len(),
                fk.graph.nodes.len(),
                fk.graph.edges.len()
            ));
            for (nid, n) in &fk.graph.nodes {
                for (k, vals) in &n.attrs {
                    let joined: Vec<_> = vals.iter().cloned().collect();
                    out.push_str(&format!("ATTR\t{}\t{nid}\t{k}={}\n", fk.path, joined.join(", ")));
                }
            }
            for ((s, r, o), cnt) in &fk.graph.edges {
                out.push_str(&format!("EDGE\t{}\t{s}\t{r}\t{o}\t{cnt}\n", fk.path));
            }
        }
        fs::write(path, out).map_err(|e| e.to_string())
    }
}

// ============================================================================
// 5. Adaptive Sleep Watcher Loop + Helpers + CLI
// ============================================================================

#[derive(Debug, Clone)]
pub struct AdaptiveSleeper {
    pub state: OrganismState,
    pub min_ms: u64,
    pub max_ms: u64,
    pub current_ms: u64,
    pub idle_cycles: u32,
}

impl AdaptiveSleeper {
    pub fn new(min_ms: u64, max_ms: u64) -> Self {
        Self {
            state: OrganismState::Active,
            min_ms,
            max_ms,
            current_ms: min_ms,
            idle_cycles: 0,
        }
    }

    pub fn on_event_wake(&mut self) {
        self.state = OrganismState::Active;
        self.current_ms = self.min_ms;
        self.idle_cycles = 0;
    }

    pub fn on_idle_cycle(&mut self) {
        self.idle_cycles += 1;
        self.current_ms = (self.current_ms * 2).min(self.max_ms);
        self.state = if self.current_ms >= self.max_ms / 2 {
            OrganismState::Dormant
        } else {
            OrganismState::Resting
        };
    }
}

fn watch_folder(dir: &Path, state_file: &Path) -> Result<(), String> {
    unsafe {
        signal(2, on_signal);
        signal(15, on_signal);
    }
    let mut brain = EuglenaBrain::new();
    let mut watcher = InotifyWatcher::new(dir)?;
    let mut sleeper = AdaptiveSleeper::new(250, 30_000);

    // Initial scan
    scan_dir_into(&mut brain, dir);
    let _ = brain.save_snapshot(state_file);
    println!(
        "[euglena] watching {} ({} initial files), sleep=[{}..{}ms]",
        dir.display(),
        brain.files.len(),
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
        for p in unique {
            match brain.ingest_file(&p) {
                Ok(out) => println!("[euglena] wake on {}: {:?}", p.display(), out),
                Err(e) => eprintln!("[euglena] error {}: {e}", p.display()),
            }
        }
        let _ = brain.save_snapshot(state_file);
    }
    Ok(())
}

fn scan_dir_into(brain: &mut EuglenaBrain, dir: &Path) {
    if let Ok(rd) = fs::read_dir(dir) {
        for ent in rd.flatten() {
            let p = ent.path();
            if p.is_dir() && !is_ignored_name(&p) {
                scan_dir_into(brain, &p);
            } else if p.is_file() && !is_ignored_name(&p) {
                if let Ok(out) = brain.ingest_file(&p) {
                    println!("[euglena] init {}: {:?}", p.display(), out);
                }
            }
        }
    }
}

fn now_ms() -> u128 {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_millis()
}

fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut s: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let mut msg = data.to_vec();
    let bit_len = (data.len() as u64) * 8;
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes(chunk[i * 4..i * 4 + 4].try_into().unwrap());
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = s;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            h = g; g = f; f = e; e = d.wrapping_add(t1);
            d = c; c = b; b = a; a = t1.wrapping_add(t2);
        }
        s[0] = s[0].wrapping_add(a); s[1] = s[1].wrapping_add(b);
        s[2] = s[2].wrapping_add(c); s[3] = s[3].wrapping_add(d);
        s[4] = s[4].wrapping_add(e); s[5] = s[5].wrapping_add(f);
        s[6] = s[6].wrapping_add(g); s[7] = s[7].wrapping_add(h);
    }
    let mut hex = String::with_capacity(64);
    for v in s {
        hex.push_str(&format!("{v:08x}"));
    }
    hex
}

fn main() {
    let args: Vec<String> = env::args().collect();
    match args.get(1).map(|s| s.as_str()) {
        Some("watch") => {
            let dir = PathBuf::from(args.get(2).map(|s| s.as_str()).unwrap_or("."));
            let state = PathBuf::from(args.get(3).map(|s| s.as_str()).unwrap_or("euglena_state.tsv"));
            if let Err(e) = watch_folder(&dir, &state) {
                eprintln!("euglena watch error: {e}");
                process::exit(1);
            }
        }
        Some("compare") if args.len() >= 4 => {
            let mut brain = EuglenaBrain::new();
            let p1 = PathBuf::from(&args[2]);
            let p2 = PathBuf::from(&args[3]);
            brain.ingest_file(&p1).unwrap();
            brain.ingest_file(&p2).unwrap();
            let (v, g, same) = brain.compare_meaning(&args[2], &args[3]).unwrap();
            println!("vector_sim={v:.3} graph_sim={g:.3} same_meaning={same}");
        }
        Some("ask") if args.len() >= 4 => {
            let dir = PathBuf::from(&args[2]);
            let q = args[3..].join(" ");
            let mut brain = EuglenaBrain::new();
            scan_dir_into(&mut brain, &dir);
            println!("{}", brain.answer(&q));
        }
        _ => {
            eprintln!("Usage:\n  euglena watch <dir> [state_file]\n  euglena compare <file_a> <file_b>\n  euglena ask <dir> <question>");
            process::exit(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adaptive_sleep_backs_off_and_resets_on_wake() {
        let mut s = AdaptiveSleeper::new(200, 3200);
        assert_eq!(s.state, OrganismState::Active);
        s.on_idle_cycle();
        assert_eq!(s.current_ms, 400);
        assert_eq!(s.state, OrganismState::Resting);
        s.on_idle_cycle();
        s.on_idle_cycle();
        assert_eq!(s.current_ms, 1600);
        assert_eq!(s.state, OrganismState::Dormant);
        s.on_event_wake();
        assert_eq!(s.state, OrganismState::Active);
        assert_eq!(s.current_ms, 200);
    }

    #[test]
    fn tokenizes_multiword_expression_as_single_concept_and_ontology_attrs() {
        let mut dict = ConceptDictionary::with_defaults();
        let clauses = parse_text_into_clauses(
            &mut dict,
            "Maria rel=\"aunt, sister\" creates artificial intelligence.",
        );
        assert_eq!(clauses.len(), 1);
        let c = &clauses[0];
        let ai_id = dict.lookup_id("artificial intelligence").unwrap();
        // Multi-word expression "artificial intelligence" collapsed into a single concept ID
        assert!(c.object_ids.contains(&ai_id));
        assert!(dict.lookup_id("artificial").is_none());

        let graph = ConceptGraph::from_clauses(&clauses);
        let maria_id = dict.lookup_id("maria").unwrap();
        let node = &graph.nodes[&maria_id];
        assert!(node.roles.contains(&ClauseRole::Subject));
        assert!(node.attrs["rel"].contains("aunt"));
        assert!(node.attrs["rel"].contains("sister"));
    }

    #[test]
    fn stores_only_diff_on_duplicate_or_updated_file() {
        let mut brain = EuglenaBrain::new();
        let r1 = brain
            .ingest_content(
                "notes.md",
                FileInterpreter::KnownRagText { format: "md".into() },
                "Euglena watches folders. Neural network extracts concepts.",
            )
            .unwrap();
        assert!(matches!(r1, IngestOutcome::Added { revision: 1, .. }));

        // Exact same file added twice -> no redundant storage
        let r2 = brain
            .ingest_content(
                "notes.md",
                FileInterpreter::KnownRagText { format: "md".into() },
                "Euglena watches folders. Neural network extracts concepts.",
            )
            .unwrap();
        assert_eq!(r2, IngestOutcome::UnchangedDuplicate);

        // Updated file -> stores ONLY delta
        let r3 = brain
            .ingest_content(
                "notes.md",
                FileInterpreter::KnownRagText { format: "md".into() },
                "Euglena watches folders. Operating system writes events.",
            )
            .unwrap();
        match r3 {
            IngestOutcome::DeltaStored {
                revision,
                added_clauses,
                removed_clauses,
                ..
            } => {
                assert_eq!(revision, 2);
                assert_eq!(added_clauses, 1);
                assert_eq!(removed_clauses, 1);
            }
            other => panic!("expected DeltaStored, got {other:?}"),
        }

        let diff_ans = brain.answer("what changed in notes.md?");
        assert!(diff_ans.contains("Operating system writes events"));
        assert!(diff_ans.contains("Neural network extracts concepts"));
    }

    #[test]
    fn detects_same_meaning_and_answers_questions() {
        let mut brain = EuglenaBrain::new();
        brain
            .ingest_content(
                "a.txt",
                FileInterpreter::KnownRagText { format: "txt".into() },
                "Elena rel=\"aunt, sister\" connects artificial intelligence.",
            )
            .unwrap();
        brain
            .ingest_content(
                "b.txt",
                FileInterpreter::KnownRagText { format: "txt".into() },
                "Elena rel=\"sister, aunt\" connects artificial intelligence.",
            )
            .unwrap();
        let (v, g, same) = brain.compare_meaning("a.txt", "b.txt").unwrap();
        assert!(v > 0.99 && g > 0.99 && same, "v={v} g={g}");

        let ans = brain.answer("What does Elena connect?");
        assert!(ans.contains("artificial intelligence"));
        assert!(ans.contains("(elena) -[connects]-> (artificial intelligence)"));
    }

    #[test]
    fn inotify_wakes_up_on_real_file_write() {
        let dir = PathBuf::from("/tmp/euglena_inotify_test");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let mut watcher = InotifyWatcher::new(&dir).unwrap();
        let target = dir.join("signal.md");
        fs::write(&target, "Natural correction triggers adaptation.").unwrap();
        let evs = watcher.wait_events(500);
        assert!(evs.iter().any(|p| p == &target), "evs={evs:?}");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn identifies_unknown_extension_via_file_tool() {
        let dir = PathBuf::from("/tmp/euglena_mime_test");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let odd = dir.join("mystery.weirdext");
        fs::write(&odd, "Sensations lead to perceptions.\n").unwrap();
        let known = BTreeSet::new();
        let interp = identify_file_type(&odd, &known, &DefaultOnlineResolver);
        assert!(
            matches!(interp, FileInterpreter::DetectedViaFileTool { .. }),
            "got {interp:?}"
        );
        let _ = fs::remove_dir_all(&dir);
    }
}
