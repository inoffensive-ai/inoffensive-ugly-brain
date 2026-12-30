//! `euglena` — Adaptive filesystem organism, DNA (`adn`) semantic tokenizer, Vector+Graph
//! dictionary, `outsideworld`/`innerworld` separation, and diff-based RAG daemon (pure Rust `std`).
//!
//! Build & Test:
//!   rustc --edition 2021 -O euglena.rs -o euglena
//!   rustc --edition 2021 --test euglena.rs -o euglena_test && ./euglena_test
//!   ./euglena watch <dir> [workspace_root]
//!   ./euglena interact [dir] [workspace_root] [--speaker <name>]
//!   ./euglena compare <file_a> <file_b> [workspace_root]
//!   ./euglena ask <dir> [--speaker <name>] "<question>"

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::env;
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{self, Command};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

// ============================================================================
// 1. Linux `inotify` + `poll` + `SIGINT/SIGTERM` FFI (Zero External Crates)
// ============================================================================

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
        // Prefer IN_CLOSE_WRITE | IN_MOVED_TO over IN_MODIFY so half-written files aren't read mid-flush
        let mask = IN_CLOSE_WRITE | IN_CREATE | IN_MOVED_TO;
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
    let fname_ignored = p
        .file_name()
        .and_then(|s| s.to_str())
        .map(|s| s.starts_with('.') || s.ends_with(".tmp") || s.ends_with(".swp"))
        .unwrap_or(false);
    let inner_output = p
        .components()
        .any(|c| c.as_os_str() == "innerworld" || c.as_os_str() == "interactions");
    fname_ignored || inner_output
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

pub trait OnlineSchemaResolver: Send + Sync {
    fn lookup_interpreter(&self, mime_or_ext: &str) -> Option<String>;
    fn lookup_word_semantics(&self, _word: &str) -> Option<(PartOfSpeech, Vec<String>)> {
        None
    }
}

pub struct DefaultOnlineResolver;

impl OnlineSchemaResolver for DefaultOnlineResolver {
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
// 3. `adn/` Genetic Semantic Tokenization & Morpheme Composition Rules
// ============================================================================

pub type ConceptId = u32;
const BLOB_DIMS: usize = 64;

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
    Prefix,
    Suffix,
    Unknown,
}

impl PartOfSpeech {
    fn from_str(s: &str) -> Self {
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
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ClauseRole {
    Subject,
    Predicate,
    Object,
    Modifier,
    Attribute,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum WordGrounding {
    Canonical,
    Composed,
    InferredContext,
    UnresolvedNoise,
}

impl WordGrounding {
    fn from_str(s: &str) -> Self {
        match s.trim() {
            "Canonical" => Self::Canonical,
            "Composed" => Self::Composed,
            "InferredContext" => Self::InferredContext,
            _ => Self::UnresolvedNoise,
        }
    }
}

static ATOMIC_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

/// Crash-safe file replacement: write sibling temp file -> fsync file -> atomic rename -> best-effort dir fsync.
pub fn atomic_write(path: &Path, data: &[u8]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("create_dir_all {}: {e}", parent.display()))?;
    }
    let parent = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or_else(|| Path::new("."));
    let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("euglena");
    let seq = ATOMIC_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = parent.join(format!(".{fname}.tmp.{}.{seq}", process::id()));

    {
        let mut f = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&tmp)
            .map_err(|e| format!("open tmp {}: {e}", tmp.display()))?;
        f.write_all(data).map_err(|e| format!("write tmp {}: {e}", tmp.display()))?;
        f.sync_all().map_err(|e| format!("sync tmp {}: {e}", tmp.display()))?;
    }
    fs::rename(&tmp, path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!("rename {} -> {}: {e}", tmp.display(), path.display())
    })?;
    if let Ok(dir) = File::open(parent) {
        let _ = dir.sync_all();
    }
    Ok(())
}

#[derive(Debug, Clone)]
pub struct PrefixRule {
    pub tag: String,
    pub allowed_stem_pos: BTreeSet<PartOfSpeech>,
}

#[derive(Debug, Clone)]
pub struct SuffixRule {
    pub target_pos: PartOfSpeech,
    pub allowed_stem_pos: BTreeSet<PartOfSpeech>,
}

#[derive(Debug, Clone)]
pub struct CompositionSpec {
    pub combined: String,
    pub pos: PartOfSpeech,
    pub tags: Vec<String>,
}

/// Genetic tokenization rules (`adn/`): unlike statistical LLM byte/BPE chunks,
/// every rule preserves/verifies real semantic morpheme composition.
#[derive(Debug, Clone)]
pub struct AdnRules {
    pub prefixes: BTreeMap<String, PrefixRule>,
    pub suffixes: BTreeMap<String, SuffixRule>,
    pub compose_valid: HashMap<(String, String), CompositionSpec>,
    pub compose_blocked: HashMap<(String, String), String>,
}

impl AdnRules {
    pub fn defaults() -> Self {
        let mut r = Self {
            prefixes: BTreeMap::new(),
            suffixes: BTreeMap::new(),
            compose_valid: HashMap::new(),
            compose_blocked: HashMap::new(),
        };
        let def_prefixes = [
            ("pre", "temporal_before", [PartOfSpeech::Noun, PartOfSpeech::Verb, PartOfSpeech::Adjective].as_slice()),
            ("un", "negation", [PartOfSpeech::Adjective, PartOfSpeech::Verb].as_slice()),
            ("re", "repetition", [PartOfSpeech::Verb, PartOfSpeech::Noun].as_slice()),
            ("dis", "reversal", [PartOfSpeech::Verb, PartOfSpeech::Adjective].as_slice()),
            ("sub", "hierarchy_below", [PartOfSpeech::Noun, PartOfSpeech::Adjective].as_slice()),
            ("anti", "opposition", [PartOfSpeech::Noun, PartOfSpeech::Adjective].as_slice()),
            ("non", "exclusion", [PartOfSpeech::Noun, PartOfSpeech::Adjective].as_slice()),
            ("meta", "self_reference", [PartOfSpeech::Noun, PartOfSpeech::Adjective].as_slice()),
            ("self", "reflexive_agent", [PartOfSpeech::Noun, PartOfSpeech::Adjective].as_slice()),
        ];
        for (p, tag, allowed) in def_prefixes {
            r.prefixes.insert(
                p.to_string(),
                PrefixRule {
                    tag: tag.to_string(),
                    allowed_stem_pos: allowed.iter().copied().collect(),
                },
            );
        }
        let def_suffixes = [
            ("ness", PartOfSpeech::Noun, [PartOfSpeech::Adjective].as_slice()),
            ("tion", PartOfSpeech::Noun, [PartOfSpeech::Verb].as_slice()),
            ("ment", PartOfSpeech::Noun, [PartOfSpeech::Verb].as_slice()),
            ("able", PartOfSpeech::Adjective, [PartOfSpeech::Verb, PartOfSpeech::Noun].as_slice()),
            ("less", PartOfSpeech::Adjective, [PartOfSpeech::Noun].as_slice()),
            ("ful", PartOfSpeech::Adjective, [PartOfSpeech::Noun].as_slice()),
            ("ly", PartOfSpeech::Adverb, [PartOfSpeech::Adjective].as_slice()),
            ("ize", PartOfSpeech::Verb, [PartOfSpeech::Noun, PartOfSpeech::Adjective].as_slice()),
        ];
        for (suf, tgt, allowed) in def_suffixes {
            r.suffixes.insert(
                suf.to_string(),
                SuffixRule {
                    target_pos: tgt,
                    allowed_stem_pos: allowed.iter().copied().collect(),
                },
            );
        }
        r.compose_valid.insert(
            ("pre".into(), "conscience".into()),
            CompositionSpec {
                combined: "preconscience".into(),
                pos: PartOfSpeech::Noun,
                tags: vec!["cognition".into(), "proto_awareness".into(), "temporal_before".into()],
            },
        );
        r.compose_valid.insert(
            ("self".into(), "aware".into()),
            CompositionSpec {
                combined: "selfaware".into(),
                pos: PartOfSpeech::Adjective,
                tags: vec!["consciousness".into(), "metacognition".into()],
            },
        );
        r.compose_blocked.insert(("un".into(), "between".into()), "invalid_non_gradable_preposition".into());
        r.compose_blocked.insert(("pre".into(), "table".into()), "no_temporal_process_semantics".into());
        r.compose_blocked.insert(("re".into(), "stone".into()), "non_actionable_material_noun".into());
        r
    }

    pub fn load_tsv(&mut self, path: &Path) -> Result<(), String> {
        let content = fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        for line in content.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let cols: Vec<&str> = trimmed.split('\t').collect();
            match cols.first().copied() {
                Some("PREFIX") if cols.len() >= 4 => {
                    let allowed = cols[3].split(',').map(PartOfSpeech::from_str).collect();
                    self.prefixes.insert(
                        normalize_phrase(cols[1]),
                        PrefixRule {
                            tag: cols[2].trim().to_string(),
                            allowed_stem_pos: allowed,
                        },
                    );
                }
                Some("SUFFIX") if cols.len() >= 4 => {
                    let allowed = cols[3].split(',').map(PartOfSpeech::from_str).collect();
                    self.suffixes.insert(
                        normalize_phrase(cols[1]),
                        SuffixRule {
                            target_pos: PartOfSpeech::from_str(cols[2]),
                            allowed_stem_pos: allowed,
                        },
                    );
                }
                Some("COMPOSE_VALID") if cols.len() >= 6 => {
                    let tags = cols[5].split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();
                    self.compose_valid.insert(
                        (normalize_phrase(cols[1]), normalize_phrase(cols[2])),
                        CompositionSpec {
                            combined: normalize_phrase(cols[3]),
                            pos: PartOfSpeech::from_str(cols[4]),
                            tags,
                        },
                    );
                }
                Some("COMPOSE_BLOCK") if cols.len() >= 4 => {
                    self.compose_blocked.insert(
                        (normalize_phrase(cols[1]), normalize_phrase(cols[2])),
                        cols[3].trim().to_string(),
                    );
                }
                _ => {}
            }
        }
        Ok(())
    }
}

/// Heuristic filter differentiating plausible natural/technical words from random gibberish strings.
pub fn looks_like_random_noise(w: &str) -> bool {
    if w.len() <= 1 {
        return false;
    }
    let has_digit = w.chars().any(|c| c.is_ascii_digit());
    let has_alpha = w.chars().any(|c| c.is_ascii_alphabetic());
    if has_digit && has_alpha {
        // Mixed alphanumeric strings like "zx9q2" not recognized as canonical words are treated cautiously
        return true;
    }
    let vowels = w.chars().filter(|c| matches!(c, 'a' | 'e' | 'i' | 'o' | 'u' | 'y')).count();
    if w.len() >= 4 && vowels == 0 {
        return true;
    }
    // Excessive consecutive consonants (> 4) usually indicates random keyboard mashing
    let mut streak = 0usize;
    for ch in w.chars() {
        if ch.is_ascii_alphabetic() && !matches!(ch, 'a' | 'e' | 'i' | 'o' | 'u' | 'y') {
            streak += 1;
            if streak >= 5 {
                return true;
            }
        } else {
            streak = 0;
        }
    }
    false
}

// ============================================================================
// 4. Dictionary as Semantic Vector + Graph + Rule Graph (`ConceptDictionary`)
// ============================================================================

#[derive(Debug, Clone)]
pub struct DictionaryEntry {
    pub id: ConceptId,
    pub surface: String,
    pub pos: PartOfSpeech,
    pub grounding: WordGrounding,
    pub ontology_tags: BTreeSet<String>,
    pub attrs: BTreeMap<String, BTreeSet<String>>,
    /// Dictionary-resident meaning vector (updated from tags, morphemes, and graph links).
    pub meaning_vec: [f32; BLOB_DIMS],
    /// Dictionary-resident semantic/ontology links: `(relation_id, target_id) -> weight`.
    pub links: BTreeMap<(ConceptId, ConceptId), f32>,
}

/// The dictionary itself is a semantic Vector + Graph with meanings, ontology attributes,
/// morpheme rules, and derived-concept links attached directly to deterministic content-hashed token IDs.
pub struct ConceptDictionary {
    phrase_to_id: HashMap<String, ConceptId>,
    entries: BTreeMap<ConceptId, DictionaryEntry>,
    max_phrase_words: usize,
    pub adn: AdnRules,
}

impl ConceptDictionary {
    /// Deterministic content-addressed 32-bit `ConceptId` derived from normalized phrase surface.
    pub fn canonical_id_for(phrase: &str) -> ConceptId {
        let norm = normalize_phrase(phrase);
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for &b in b"euglena:concept:v1:" {
            h ^= b as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        for &b in norm.as_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        let folded = ((h >> 32) as u32) ^ (h as u32);
        if folded == 0 { 1 } else { folded }
    }

    fn allocate_id_for_norm(&self, norm: &str) -> ConceptId {
        let mut id = Self::canonical_id_for(norm);
        while let Some(existing) = self.entries.get(&id) {
            if existing.surface == norm {
                return id;
            }
            id = if id == u32::MAX { 1 } else { id + 1 };
        }
        id
    }

    pub fn with_defaults() -> Self {
        let mut d = Self {
            phrase_to_id: HashMap::new(),
            entries: BTreeMap::new(),
            max_phrase_words: 1,
            adn: AdnRules::defaults(),
        };

        // Seed prefixes & suffixes in the dictionary so morphemes themselves carry concept IDs + vectors
        let prefixes: Vec<(String, String)> = d
            .adn
            .prefixes
            .iter()
            .map(|(k, v)| (k.clone(), v.tag.clone()))
            .collect();
        for (p, tag) in prefixes {
            d.register_with_grounding(&p, PartOfSpeech::Prefix, WordGrounding::Canonical, &[&tag, "morpheme"]);
        }

        // Multi-word expressions tokenized as 1 semantic concept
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
        for (w, pos, tag) in [
            ("derived_from", PartOfSpeech::Relation, "morphology"),
            ("conscience", PartOfSpeech::Noun, "psychology"),
            ("aware", PartOfSpeech::Adjective, "cognition"),
            ("table", PartOfSpeech::Noun, "artifact"),
            ("stone", PartOfSpeech::Noun, "matter"),
        ] {
            d.register(w, pos, &[tag]);
        }
        d
    }

    pub fn register(&mut self, phrase: &str, pos: PartOfSpeech, tags: &[&str]) -> ConceptId {
        self.register_with_grounding(phrase, pos, WordGrounding::Canonical, tags)
    }

    pub fn register_with_grounding(
        &mut self,
        phrase: &str,
        pos: PartOfSpeech,
        grounding: WordGrounding,
        tags: &[&str],
    ) -> ConceptId {
        let norm = normalize_phrase(phrase);
        if let Some(&id) = self.phrase_to_id.get(&norm) {
            if let Some(e) = self.entries.get_mut(&id) {
                for t in tags {
                    e.ontology_tags.insert((*t).to_string());
                }
                if grounding == WordGrounding::Canonical {
                    e.grounding = WordGrounding::Canonical;
                }
            }
            self.recompute_entry_vector(id);
            return id;
        }
        let words = norm.split_whitespace().count();
        if words > self.max_phrase_words {
            self.max_phrase_words = words;
        }
        let id = self.allocate_id_for_norm(&norm);
        let tag_set: BTreeSet<String> = tags.iter().map(|s| (*s).to_string()).collect();
        self.phrase_to_id.insert(norm.clone(), id);
        self.entries.insert(
            id,
            DictionaryEntry {
                id,
                surface: norm,
                pos,
                grounding,
                ontology_tags: tag_set,
                attrs: BTreeMap::new(),
                meaning_vec: [0.0; BLOB_DIMS],
                links: BTreeMap::new(),
            },
        );
        self.recompute_entry_vector(id);
        id
    }

    pub fn add_attr(&mut self, id: ConceptId, key: &str, vals: &[&str]) {
        if let Some(e) = self.entries.get_mut(&id) {
            let set = e.attrs.entry(key.to_string()).or_default();
            for v in vals {
                set.insert((*v).to_string());
            }
        }
        self.recompute_entry_vector(id);
    }

    pub fn add_link(&mut self, src: ConceptId, rel_surface: &str, dst: ConceptId, weight: f32) {
        let rel_id = self.register(rel_surface, PartOfSpeech::Relation, &["dict_rule"]);
        if let Some(e) = self.entries.get_mut(&src) {
            let entry = e.links.entry((rel_id, dst)).or_insert(0.0);
            if weight > *entry {
                *entry = weight;
            }
        }
        self.recompute_entry_vector(src);
    }

    fn recompute_entry_vector(&mut self, id: ConceptId) {
        let Some(entry) = self.entries.get(&id).cloned() else {
            return;
        };
        let mut vec = basis_vec_for_seed(id, 1.0);
        for tag in &entry.ontology_tags {
            let h = stable_hash(tag.as_bytes());
            add_hashed(&mut vec, h, 0.45);
        }
        for (k, vals) in &entry.attrs {
            add_hashed(&mut vec, stable_hash(k.as_bytes()), 0.30);
            for v in vals {
                add_hashed(&mut vec, stable_hash(v.as_bytes()), 0.35);
            }
        }
        for (&(rel, dst), &w) in &entry.links {
            add_hashed(&mut vec, rel, 0.25 * w);
            add_hashed(&mut vec, dst, 0.50 * w);
        }
        normalize_vec(&mut vec);
        if let Some(e) = self.entries.get_mut(&id) {
            e.meaning_vec = vec;
        }
    }

    /// Try combining `left + right` via `adn` composition rules (e.g. `pre` + `conscience` -> `preconscience`).
    /// Returns `Ok(Some(id))` if composed, `Ok(None)` if not a rule, or `Err(block_reason)` if explicitly invalid.
    pub fn try_compose_pair(&mut self, left: &str, right: &str) -> Result<Option<ConceptId>, String> {
        let l = normalize_phrase(left);
        let r = normalize_phrase(right);
        if let Some(reason) = self.adn.compose_blocked.get(&(l.clone(), r.clone())) {
            return Err(format!("blocked composition `{l}` + `{r}`: {reason}"));
        }
        if let Some(spec) = self.adn.compose_valid.get(&(l.clone(), r.clone())).cloned() {
            let tag_refs: Vec<&str> = spec.tags.iter().map(String::as_str).collect();
            let cid = self.register_with_grounding(&spec.combined, spec.pos, WordGrounding::Composed, &tag_refs);
            let lid = self.register_or_resolve(&l, None).0;
            let rid = self.register_or_resolve(&r, None).0;
            self.add_link(cid, "derived_from", lid, 0.6);
            self.add_link(cid, "derived_from", rid, 1.0);
            self.blend_composed_vec(cid, lid, rid);
            return Ok(Some(cid));
        }
        // Productive prefix rule: if `l` is a prefix and `r` is a known concept whose POS matches `allowed_stem_pos`
        if let Some(prule) = self.adn.prefixes.get(&l).cloned() {
            if let Some(rid) = self.lookup_id(&r) {
                let r_entry = self.get(rid).unwrap().clone();
                if prule.allowed_stem_pos.contains(&r_entry.pos) {
                    let combined = format!("{l}{r}");
                    let cid = self.register_with_grounding(
                        &combined,
                        r_entry.pos,
                        WordGrounding::Composed,
                        &[&prule.tag, "composed"],
                    );
                    let lid = self.register_or_resolve(&l, None).0;
                    self.add_link(cid, "derived_from", lid, 0.6);
                    self.add_link(cid, "derived_from", rid, 1.0);
                    self.blend_composed_vec(cid, lid, rid);
                    return Ok(Some(cid));
                } else {
                    return Err(format!(
                        "blocked prefix rule: `{l}` requires {:?}, got `{r}` ({:?})",
                        prule.allowed_stem_pos, r_entry.pos
                    ));
                }
            }
        }
        Ok(None)
    }

    fn blend_composed_vec(&mut self, cid: ConceptId, lid: ConceptId, rid: ConceptId) {
        let lv = self.entries.get(&lid).map(|e| e.meaning_vec).unwrap_or([0.0; BLOB_DIMS]);
        let rv = self.entries.get(&rid).map(|e| e.meaning_vec).unwrap_or([0.0; BLOB_DIMS]);
        if let Some(c) = self.entries.get_mut(&cid) {
            for i in 0..BLOB_DIMS {
                c.meaning_vec[i] = 0.35 * lv[i] + 0.65 * rv[i] + 0.20 * c.meaning_vec[i];
            }
            normalize_vec(&mut c.meaning_vec);
        }
    }

    /// Resolve a single surface word: exact lookup -> single-word morphological decomposition ->
    /// online resolver hook -> `InferredContext` vs `UnresolvedNoise` -> store into dictionary.
    pub fn register_or_resolve(
        &mut self,
        word: &str,
        resolver: Option<&dyn OnlineSchemaResolver>,
    ) -> (ConceptId, Option<String>) {
        let norm = normalize_phrase(word);
        if let Some(&id) = self.phrase_to_id.get(&norm) {
            return (id, None);
        }

        // Single-word morphological decomposition, e.g. "preconscience" -> ("pre", "conscience")
        let prefixes: Vec<String> = self.adn.prefixes.keys().cloned().collect();
        for p in prefixes {
            if norm.len() > p.len() + 2 && norm.starts_with(&p) {
                let stem = &norm[p.len()..];
                if self.lookup_id(stem).is_some() {
                    match self.try_compose_pair(&p, stem) {
                        Ok(Some(cid)) => {
                            return (cid, Some(format!("composed `{norm}` from `{p}` + `{stem}`")));
                        }
                        Err(reason) => {
                            let id = self.register_with_grounding(
                                &norm,
                                PartOfSpeech::Unknown,
                                WordGrounding::UnresolvedNoise,
                                &["blocked_composition"],
                            );
                            return (id, Some(reason));
                        }
                        Ok(None) => {}
                    }
                }
            }
        }

        // Suffix decomposition, e.g. "aware" + "ness"
        let suffixes: Vec<(String, SuffixRule)> =
            self.adn.suffixes.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
        for (suf, srule) in suffixes {
            if norm.len() > suf.len() + 2 && norm.ends_with(&suf) {
                let stem = &norm[..norm.len() - suf.len()];
                if let Some(sid) = self.lookup_id(stem) {
                    let spos = self.get(sid).unwrap().pos;
                    if srule.allowed_stem_pos.contains(&spos) {
                        let cid = self.register_with_grounding(
                            &norm,
                            srule.target_pos,
                            WordGrounding::Composed,
                            &["suffixed"],
                        );
                        self.add_link(cid, "derived_from", sid, 1.0);
                        return (cid, Some(format!("derived `{norm}` from `{stem}` + `-{suf}`")));
                    }
                }
            }
        }

        // Check optional online lexical hook
        if let Some(res) = resolver {
            if let Some((pos, tags)) = res.lookup_word_semantics(&norm) {
                let refs: Vec<&str> = tags.iter().map(String::as_str).collect();
                let cid = self.register_with_grounding(&norm, pos, WordGrounding::Canonical, &refs);
                return (cid, Some(format!("resolved `{norm}` online")));
            }
        }

        // Unknown word: distinguish random noise vs plausible new meaningful concept
        if looks_like_random_noise(&norm) {
            let cid = self.register_with_grounding(
                &norm,
                PartOfSpeech::Unknown,
                WordGrounding::UnresolvedNoise,
                &["noise_quarantine"],
            );
            return (cid, Some(format!("quarantined random/noise word `{norm}`")));
        }

        let pos = infer_pos(&norm);
        let cid = self.register_with_grounding(
            &norm,
            pos,
            WordGrounding::InferredContext,
            &["tentative_new_word"],
        );
        (cid, Some(format!("learned tentative new word `{norm}` ({pos:?})")))
    }

    pub fn get(&self, id: ConceptId) -> Option<&DictionaryEntry> {
        self.entries.get(&id)
    }

    pub fn lookup_id(&self, phrase: &str) -> Option<ConceptId> {
        self.phrase_to_id.get(&normalize_phrase(phrase)).copied()
    }
}

fn stable_hash(bytes: &[u8]) -> u32 {
    let mut h: u32 = 2166136261;
    for &b in bytes {
        h ^= b as u32;
        h = h.wrapping_mul(16777619);
    }
    h
}

fn add_hashed(vec: &mut [f32; BLOB_DIMS], seed: u32, w: f32) {
    let bucket = ((seed as usize).wrapping_mul(2654435761)) % BLOB_DIMS;
    let sign = if ((seed ^ (seed >> 3)) & 1) == 0 { 1.0 } else { -1.0 };
    vec[bucket] += sign * w;
}

fn basis_vec_for_seed(seed: u32, w: f32) -> [f32; BLOB_DIMS] {
    let mut v = [0.0f32; BLOB_DIMS];
    add_hashed(&mut v, seed, w);
    v
}

fn normalize_vec(v: &mut [f32; BLOB_DIMS]) {
    let n: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if n > 0.0 {
        for x in v.iter_mut() {
            *x /= n;
        }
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

// ============================================================================
// 5. Clause & Attribute Parsing + InnerWorld Thoughts
// ============================================================================

#[derive(Debug, Clone)]
pub struct ThoughtRecord {
    pub ts_ms: u128,
    pub kind: String,
    pub confidence: f32,
    pub detail: String,
}

#[derive(Debug, Clone)]
pub struct ImpressionRecord {
    pub ts_ms: u128,
    pub subject: String,
    pub summary: String,
    pub vector_density: f32,
}

#[derive(Debug, Clone)]
pub struct SentimentRecord {
    pub ts_ms: u128,
    pub target: String,
    pub label: String,
    pub valence: f32,
    pub intensity: f32,
}

#[derive(Debug, Clone)]
pub struct InteractionRecord {
    pub ts_ms: u128,
    pub interlocutor: String,
    pub question: String,
    pub answer: String,
    pub concept_ids: Vec<ConceptId>,
    pub score: f32,
}

#[derive(Debug, Clone, Default)]
pub struct InterlocutorProfile {
    pub name: String,
    pub interactions_count: usize,
    pub last_seen_ms: u128,
    pub topic_weights: BTreeMap<ConceptId, f32>,
    pub avg_sentiment: f32,
    pub quarantined: bool,
    pub total_mentions: usize,
    pub noise_mentions: usize,
}

#[derive(Debug, Clone)]
pub struct StagedConcept {
    pub surface: String,
    pub pos: PartOfSpeech,
    pub is_noise: bool,
    pub speakers: BTreeSet<String>,
    pub mentions: usize,
    pub first_ts_ms: u128,
    pub last_ts_ms: u128,
    pub promoted: bool,
}

#[derive(Debug, Clone)]
pub struct StagedEdge {
    pub src: String,
    pub rel: String,
    pub dst: String,
    pub speakers: BTreeSet<String>,
    pub mentions: usize,
    pub first_ts_ms: u128,
    pub last_ts_ms: u128,
    pub promoted: bool,
}

/// Quarantined two-tier learning buffer for interaction queries (`ask_as`): nothing written by
/// an external interlocutor mutates canonical `ConceptDictionary` or `ConceptGraph` without corroboration.
#[derive(Debug, Clone, Default)]
pub struct StagingMemory {
    pub staged_concepts: BTreeMap<String, StagedConcept>,
    pub staged_edges: BTreeMap<(String, String, String), StagedEdge>,
}

impl StagingMemory {
    pub fn record_concept(
        &mut self,
        surface: &str,
        pos: PartOfSpeech,
        is_noise: bool,
        speaker: &str,
        ts_ms: u128,
        allow_corroboration: bool,
    ) {
        let entry = self.staged_concepts.entry(surface.to_string()).or_insert_with(|| StagedConcept {
            surface: surface.to_string(),
            pos,
            is_noise,
            speakers: BTreeSet::new(),
            mentions: 0,
            first_ts_ms: ts_ms,
            last_ts_ms: ts_ms,
            promoted: false,
        });
        entry.mentions += 1;
        entry.last_ts_ms = entry.last_ts_ms.max(ts_ms);
        entry.is_noise |= is_noise;
        if allow_corroboration {
            entry.speakers.insert(speaker.to_string());
        }
    }

    pub fn record_edge(
        &mut self,
        src: &str,
        rel: &str,
        dst: &str,
        speaker: &str,
        ts_ms: u128,
        allow_corroboration: bool,
    ) {
        let key = (src.to_string(), rel.to_string(), dst.to_string());
        let entry = self.staged_edges.entry(key).or_insert_with(|| StagedEdge {
            src: src.to_string(),
            rel: rel.to_string(),
            dst: dst.to_string(),
            speakers: BTreeSet::new(),
            mentions: 0,
            first_ts_ms: ts_ms,
            last_ts_ms: ts_ms,
            promoted: false,
        });
        entry.mentions += 1;
        entry.last_ts_ms = entry.last_ts_ms.max(ts_ms);
        if allow_corroboration {
            entry.speakers.insert(speaker.to_string());
        }
    }

    pub fn rollback_speaker(&mut self, speaker: &str) -> usize {
        let mut removed = 0usize;
        self.staged_concepts.retain(|_, c| {
            let had = c.speakers.remove(speaker);
            if had && c.speakers.is_empty() && !c.promoted {
                removed += 1;
                false
            } else {
                true
            }
        });
        self.staged_edges.retain(|_, e| {
            let had = e.speakers.remove(speaker);
            if had && e.speakers.is_empty() && !e.promoted {
                removed += 1;
                false
            } else {
                true
            }
        });
        removed
    }

    pub fn render_tsv(&self) -> String {
        let mut out = String::from(
            "# FORMAT euglena_staging v2\n# STAGED_CONCEPT\tsurface\tpos\tis_noise\tmentions\tfirst_ts\tlast_ts\tpromoted\tspeakers\n# STAGED_EDGE\tsrc\trel\tdst\tmentions\tfirst_ts\tlast_ts\tpromoted\tspeakers\n",
        );
        for c in self.staged_concepts.values() {
            let sp: Vec<_> = c.speakers.iter().cloned().collect();
            out.push_str(&format!(
                "STAGED_CONCEPT\t{}\t{:?}\t{}\t{}\t{}\t{}\t{}\t{}\n",
                sanitize_tsv_field(&c.surface),
                c.pos,
                c.is_noise,
                c.mentions,
                c.first_ts_ms,
                c.last_ts_ms,
                c.promoted,
                sp.join(",")
            ));
        }
        for e in self.staged_edges.values() {
            let sp: Vec<_> = e.speakers.iter().cloned().collect();
            out.push_str(&format!(
                "STAGED_EDGE\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n",
                sanitize_tsv_field(&e.src),
                sanitize_tsv_field(&e.rel),
                sanitize_tsv_field(&e.dst),
                e.mentions,
                e.first_ts_ms,
                e.last_ts_ms,
                e.promoted,
                sp.join(",")
            ));
        }
        out
    }
}

/// Pre-rendered in-memory state snapshot so heavy `atomic_write` (`fsync` + `rename`) runs completely outside locks.
#[derive(Debug, Clone)]
pub struct StateRenderBuffers {
    pub dictionary_state: String,
    pub thoughts: String,
    pub impressions: String,
    pub sentiments: String,
    pub interlocutors: String,
    pub staging: String,
}

impl StateRenderBuffers {
    pub fn write_atomic(&self, workspace_root: &Path) -> Result<(), String> {
        let iw = workspace_root.join("innerworld");
        atomic_write(&iw.join("dictionary_state.tsv"), self.dictionary_state.as_bytes())?;
        atomic_write(&iw.join("thoughts.tsv"), self.thoughts.as_bytes())?;
        atomic_write(&iw.join("impressions.tsv"), self.impressions.as_bytes())?;
        atomic_write(&iw.join("sentiments.tsv"), self.sentiments.as_bytes())?;
        atomic_write(&iw.join("interlocutors.tsv"), self.interlocutors.as_bytes())?;
        atomic_write(&iw.join("staging.tsv"), self.staging.as_bytes())
    }
}

#[derive(Debug, Clone, Default)]
pub struct InnerWorld {
    pub thoughts: Vec<ThoughtRecord>,
    pub impressions: BTreeMap<String, ImpressionRecord>,
    pub sentiments: BTreeMap<String, SentimentRecord>,
    pub tentative_concepts: BTreeSet<ConceptId>,
    pub quarantined_noise: BTreeSet<ConceptId>,
}

fn sanitize_tsv_field(s: &str) -> String {
    s.replace(['\t', '\n', '\r'], " ")
}

impl InnerWorld {
    pub fn record(&mut self, kind: &str, confidence: f32, detail: String) {
        self.thoughts.push(ThoughtRecord {
            ts_ms: now_ms(),
            kind: kind.to_string(),
            confidence,
            detail,
        });
        if self.thoughts.len() > 2048 {
            let drain = self.thoughts.len() - 2048;
            self.thoughts.drain(..drain);
        }
    }

    pub fn record_impression(&mut self, subject: &str, summary: String, vector_density: f32) {
        self.impressions.insert(
            subject.to_string(),
            ImpressionRecord {
                ts_ms: now_ms(),
                subject: subject.to_string(),
                summary,
                vector_density,
            },
        );
    }

    pub fn record_sentiment(&mut self, target: &str, label: &str, valence: f32, intensity: f32) {
        self.sentiments.insert(
            target.to_string(),
            SentimentRecord {
                ts_ms: now_ms(),
                target: target.to_string(),
                label: label.to_string(),
                valence: valence.clamp(-1.0, 1.0),
                intensity: intensity.clamp(0.0, 1.0),
            },
        );
    }

    pub fn render_tsv(&self) -> String {
        let mut out = String::from("# euglena innerworld thoughts\n# THOUGHT\tts_ms\tkind\tconfidence\tdetail\n");
        for t in &self.thoughts {
            out.push_str(&format!(
                "THOUGHT\t{}\t{}\t{:.2}\t{}\n",
                t.ts_ms,
                t.kind,
                t.confidence,
                sanitize_tsv_field(&t.detail)
            ));
        }
        out
    }

    pub fn render_impressions_tsv(&self) -> String {
        let mut out = String::from(
            "# euglena innerworld holistic impressions\n# IMPRESSION\tts_ms\tsubject\tsummary\tvector_density\n",
        );
        for imp in self.impressions.values() {
            out.push_str(&format!(
                "IMPRESSION\t{}\t{}\t{}\t{:.3}\n",
                imp.ts_ms,
                sanitize_tsv_field(&imp.subject),
                sanitize_tsv_field(&imp.summary),
                imp.vector_density
            ));
        }
        out
    }

    pub fn render_sentiments_tsv(&self) -> String {
        let mut out = String::from(
            "# euglena innerworld enduring sentiments\n# SENTIMENT\tts_ms\ttarget\tlabel\tvalence\tintensity\n",
        );
        for s in self.sentiments.values() {
            out.push_str(&format!(
                "SENTIMENT\t{}\t{}\t{}\t{:.2}\t{:.2}\n",
                s.ts_ms,
                sanitize_tsv_field(&s.target),
                sanitize_tsv_field(&s.label),
                s.valence,
                s.intensity
            ));
        }
        out
    }

    pub fn save_tsv(&self, path: &Path) -> Result<(), String> {
        atomic_write(path, self.render_tsv().as_bytes())
    }

    pub fn save_impressions_tsv(&self, path: &Path) -> Result<(), String> {
        atomic_write(path, self.render_impressions_tsv().as_bytes())
    }

    pub fn save_sentiments_tsv(&self, path: &Path) -> Result<(), String> {
        atomic_write(path, self.render_sentiments_tsv().as_bytes())
    }
}

#[derive(Debug, Clone)]
pub struct AnalyzedToken {
    pub concept_id: ConceptId,
    pub surface: String,
    pub pos: PartOfSpeech,
    pub role: ClauseRole,
    pub grounding: WordGrounding,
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

struct QueryStageCtx<'a> {
    staging: &'a mut StagingMemory,
    speaker: &'a str,
    ts_ms: u128,
    allow_corroboration: bool,
    record_to_staging: bool,
    total_terms: usize,
    noise_terms: usize,
}

pub fn parse_text_into_clauses(
    dict: &mut ConceptDictionary,
    inner: &mut InnerWorld,
    resolver: Option<&dyn OnlineSchemaResolver>,
    text: &str,
) -> Vec<ParsedClause> {
    parse_clauses_internal(dict, inner, resolver, text, None)
}

fn parse_clauses_internal(
    dict: &mut ConceptDictionary,
    inner: &mut InnerWorld,
    resolver: Option<&dyn OnlineSchemaResolver>,
    text: &str,
    mut stage: Option<&mut QueryStageCtx<'_>>,
) -> Vec<ParsedClause> {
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

        let mut raw_concepts: Vec<(ConceptId, String, PartOfSpeech, WordGrounding)> = Vec::new();
        let mut id_surface_map: HashMap<ConceptId, String> = HashMap::new();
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
                if let Some(ctx) = stage.as_deref_mut() {
                    ctx.total_terms += 1;
                }
                id_surface_map.insert(id, e.surface.clone());
                raw_concepts.push((id, e.surface, e.pos, e.grounding));
                i += span;
                continue;
            }

            // Try adjacent 2-word ADN composition only on authoritative ingestion
            if stage.is_none() && i + 1 < words.len() {
                match dict.try_compose_pair(&words[i], &words[i + 1]) {
                    Ok(Some(cid)) => {
                        let e = dict.get(cid).unwrap().clone();
                        inner.record(
                            "adn_compose",
                            0.85,
                            format!("composed `{}` + `{}` -> `{}`", words[i], words[i + 1], e.surface),
                        );
                        id_surface_map.insert(cid, e.surface.clone());
                        raw_concepts.push((cid, e.surface, e.pos, e.grounding));
                        i += 2;
                        continue;
                    }
                    Err(reason) => {
                        inner.record("adn_block", 0.90, reason);
                    }
                    Ok(None) => {}
                }
            }

            let w = &words[i];
            if !STOPWORDS.contains(&w.as_str()) {
                if let Some(ctx) = stage.as_deref_mut() {
                    ctx.total_terms += 1;
                    let norm = normalize_phrase(w);
                    if let Some(id) = dict.lookup_id(&norm) {
                        let e = dict.get(id).unwrap().clone();
                        if e.grounding == WordGrounding::UnresolvedNoise {
                            ctx.noise_terms += 1;
                        }
                        id_surface_map.insert(id, e.surface.clone());
                        raw_concepts.push((id, e.surface, e.pos, e.grounding));
                    } else {
                        let is_noise = looks_like_random_noise(&norm);
                        let pos = if is_noise { PartOfSpeech::Unknown } else { infer_pos(&norm) };
                        let grounding = if is_noise {
                            ctx.noise_terms += 1;
                            WordGrounding::UnresolvedNoise
                        } else {
                            WordGrounding::InferredContext
                        };
                        if ctx.record_to_staging {
                            ctx.staging.record_concept(
                                &norm,
                                pos,
                                is_noise,
                                ctx.speaker,
                                ctx.ts_ms,
                                ctx.allow_corroboration,
                            );
                        }
                        let temp_id = ConceptDictionary::canonical_id_for(&norm);
                        id_surface_map.insert(temp_id, norm.clone());
                        raw_concepts.push((temp_id, norm, pos, grounding));
                    }
                } else {
                    let (id, note) = dict.register_or_resolve(w, resolver);
                    let e = dict.get(id).unwrap().clone();
                    if let Some(msg) = note {
                        match e.grounding {
                            WordGrounding::InferredContext => {
                                inner.tentative_concepts.insert(id);
                                inner.record("unknown_word_inferred", 0.55, msg);
                            }
                            WordGrounding::UnresolvedNoise => {
                                inner.quarantined_noise.insert(id);
                                inner.record("noise_quarantine", 0.15, msg);
                            }
                            WordGrounding::Composed => {
                                inner.record("adn_decompose", 0.85, msg);
                            }
                            WordGrounding::Canonical => {
                                inner.record("online_or_canonical", 0.95, msg);
                            }
                        }
                    }
                    id_surface_map.insert(id, e.surface.clone());
                    raw_concepts.push((id, e.surface, e.pos, e.grounding));
                }
            }
            i += 1;
        }

        if raw_concepts.is_empty() {
            continue;
        }

        let verb_pos = raw_concepts
            .iter()
            .position(|(_, _, p, _)| matches!(p, PartOfSpeech::Verb | PartOfSpeech::Relation));

        let mut tokens = Vec::with_capacity(raw_concepts.len());
        let mut subject_ids = Vec::new();
        let mut predicate_ids = Vec::new();
        let mut object_ids = Vec::new();

        for (idx, (cid, surf, pos, grounding)) in raw_concepts.into_iter().enumerate() {
            let role = match verb_pos {
                Some(vp) if idx < vp => {
                    if matches!(pos, PartOfSpeech::Noun | PartOfSpeech::Pronoun | PartOfSpeech::Unknown) {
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
                    if matches!(pos, PartOfSpeech::Noun | PartOfSpeech::Pronoun | PartOfSpeech::Unknown) {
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
                    if matches!(pos, PartOfSpeech::Noun | PartOfSpeech::Pronoun | PartOfSpeech::Unknown) {
                        subject_ids.push(cid);
                        ClauseRole::Subject
                    } else {
                        ClauseRole::Modifier
                    }
                }
            };

            let mut attrs = BTreeMap::new();
            if stage.is_none() && !inline_attrs.is_empty() && matches!(role, ClauseRole::Subject | ClauseRole::Object) {
                for (k, vals) in &inline_attrs {
                    attrs.insert(k.clone(), vals.clone());
                    let vrefs: Vec<&str> = vals.iter().map(String::as_str).collect();
                    dict.add_attr(cid, k, &vrefs);
                }
            }
            tokens.push(AnalyzedToken {
                concept_id: cid,
                surface: surf,
                pos,
                role,
                grounding,
                attrs,
            });
        }

        let mut edges = Vec::new();
        if let Some(&pred) = predicate_ids.first() {
            let pred_name = id_surface_map
                .get(&pred)
                .cloned()
                .or_else(|| dict.get(pred).map(|e| e.surface.clone()))
                .unwrap_or_else(|| "rel".into());
            for &s in &subject_ids {
                for &o in &object_ids {
                    edges.push((s, pred, o));
                    if let Some(ctx) = stage.as_deref_mut() {
                        if ctx.record_to_staging {
                            let s_surf = id_surface_map.get(&s).cloned().unwrap_or_default();
                            let o_surf = id_surface_map.get(&o).cloned().unwrap_or_default();
                            if !s_surf.is_empty() && !o_surf.is_empty() {
                                ctx.staging.record_edge(
                                    &s_surf,
                                    &pred_name,
                                    &o_surf,
                                    ctx.speaker,
                                    ctx.ts_ms,
                                    ctx.allow_corroboration,
                                );
                            }
                        }
                    } else {
                        dict.add_link(s, &pred_name, o, 0.7);
                    }
                }
            }
        }

        if stage.is_none() && !inline_attrs.is_empty() {
            if let Some(&subj) = subject_ids.first().or_else(|| object_ids.first()) {
                for (k, vals) in &inline_attrs {
                    let rel_id = dict.register(k, PartOfSpeech::Relation, &["ontology_attr"]);
                    for v in vals {
                        let (val_id, _) = dict.register_or_resolve(v, resolver);
                        edges.push((subj, rel_id, val_id));
                        dict.add_link(subj, k, val_id, 0.9);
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
                    .map(normalize_phrase)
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
    let bytes = clause.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'=' && i + 1 < bytes.len() && bytes[i + 1] == b'"' {
            while cleaned.chars().last().map(|c| c.is_ascii_alphanumeric() || c == '_').unwrap_or(false) {
                cleaned.pop();
            }
            if let Some(end_q) = clause[i + 2..].find('"') {
                i = i + 2 + end_q + 1;
                continue;
            }
        }
        let ch = clause[i..].chars().next().unwrap();
        if ch.is_alphanumeric() || ch == '_' {
            cleaned.push(ch.to_ascii_lowercase());
        } else {
            cleaned.push(' ');
        }
        i += ch.len_utf8();
    }
    cleaned.split_whitespace().map(|s| s.to_string()).collect()
}

// ============================================================================
// 6. File Semantic Blob Vector + Token Graph + Incremental Diff RAG Store
// ============================================================================

#[derive(Debug, Clone)]
pub struct SemanticBlobVector {
    pub sparse: BTreeMap<ConceptId, f32>,
    pub dense: [f32; BLOB_DIMS],
}

impl SemanticBlobVector {
    pub fn from_clauses(clauses: &[ParsedClause], dict: &ConceptDictionary) -> Self {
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
                // Unresolved noise contributes negligible weight so it never dominates meaning
                let ground_w = match t.grounding {
                    WordGrounding::UnresolvedNoise => 0.10,
                    WordGrounding::InferredContext => 0.70,
                    WordGrounding::Composed | WordGrounding::Canonical => 1.0,
                };
                *sparse.entry(t.concept_id).or_insert(0.0) += role_w * ground_w;
            }
        }
        let mut dense = [0.0f32; BLOB_DIMS];
        for (&cid, &w) in &sparse {
            if let Some(entry) = dict.get(cid) {
                for (i, d) in dense.iter_mut().enumerate() {
                    *d += entry.meaning_vec[i] * w;
                }
            } else {
                add_hashed(&mut dense, cid, w);
            }
        }
        normalize_vec(&mut dense);
        Self { sparse, dense }
    }

    pub fn cosine(&self, other: &Self) -> f32 {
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
    pub attrs: BTreeMap<String, BTreeSet<String>>,
    pub frequency: u32,
}

#[derive(Debug, Clone)]
pub struct ConceptGraph {
    pub nodes: BTreeMap<ConceptId, GraphNode>,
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
    pub inner: InnerWorld,
    pub staging: StagingMemory,
    pub known_rag_exts: BTreeSet<String>,
    pub files: BTreeMap<String, FileKnowledge>,
    pub interactions: Vec<InteractionRecord>,
    pub interlocutors: BTreeMap<String, InterlocutorProfile>,
    pub dirty_for_analysis: bool,
    pub resolver: Box<dyn OnlineSchemaResolver + Send + Sync>,
}

impl EuglenaBrain {
    pub fn new() -> Self {
        let exts = ["txt", "md", "rs", "toml", "json", "csv", "py", "c", "h", "log"]
            .into_iter()
            .map(str::to_string)
            .collect();
        Self {
            dict: ConceptDictionary::with_defaults(),
            inner: InnerWorld::default(),
            staging: StagingMemory::default(),
            known_rag_exts: exts,
            files: BTreeMap::new(),
            interactions: Vec::new(),
            interlocutors: BTreeMap::new(),
            dirty_for_analysis: false,
            resolver: Box::new(DefaultOnlineResolver),
        }
    }

    /// Initialize brain with workspace `adn/` rules, persisted `innerworld/` state snapshot,
    /// authoritative `outsideworld/` grounded ontology, staged memory, and timestamped `interactions/`.
    pub fn with_workspace(root: &Path) -> Self {
        let mut b = Self::new();
        let adn_file = root.join("adn").join("morphemes-and-composition.tsv");
        if adn_file.exists() {
            let _ = b.dict.adn.load_tsv(&adn_file);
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

    /// Hydrate `ConceptDictionary` (including deterministic IDs, attrs, links) from versioned `dictionary_state.tsv`.
    pub fn load_snapshot(&mut self, state_path: &Path) -> Result<usize, String> {
        let content = fs::read_to_string(state_path).map_err(|e| format!("read {}: {e}", state_path.display()))?;
        if !content.contains("# FORMAT euglena_state v2") {
            return Ok(0);
        }
        let mut loaded = 0usize;
        for line in content.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let cols: Vec<&str> = trimmed.split('\t').collect();
            match cols.first().copied() {
                Some("DICT") if cols.len() >= 6 => {
                    let pos = PartOfSpeech::from_str(cols[2]);
                    let grounding = WordGrounding::from_str(cols[3]);
                    let surface = cols[4];
                    let tags: Vec<&str> = cols[5]
                        .split(',')
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .collect();
                    let cid = self.dict.register_with_grounding(surface, pos, grounding, &tags);
                    match grounding {
                        WordGrounding::InferredContext => {
                            self.inner.tentative_concepts.insert(cid);
                        }
                        WordGrounding::UnresolvedNoise => {
                            self.inner.quarantined_noise.insert(cid);
                        }
                        _ => {}
                    }
                    loaded += 1;
                }
                Some("DICT_ATTR") if cols.len() >= 4 => {
                    let surface = cols[1];
                    let key = cols[2];
                    let vals: Vec<&str> = cols[3]
                        .split(',')
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .collect();
                    if let Some(cid) = self.dict.lookup_id(surface) {
                        self.dict.add_attr(cid, key, &vals);
                        loaded += 1;
                    }
                }
                Some("DICT_LINK") if cols.len() >= 5 => {
                    // Links may target a concept whose DICT row appears later in another snapshot order; handle after or here
                    let src_s = cols[1];
                    let rel_s = cols[2];
                    let dst_s = cols[3];
                    let w = cols[4].parse::<f32>().unwrap_or(0.5);
                    if let (Some(src), Some(dst)) = (self.dict.lookup_id(src_s), self.dict.lookup_id(dst_s)) {
                        self.dict.add_link(src, rel_s, dst, w);
                        loaded += 1;
                    }
                }
                _ => {}
            }
        }
        if loaded > 0 {
            self.inner.record(
                "snapshot_loaded",
                0.95,
                format!("hydrated {loaded} dictionary records from {}", state_path.display()),
            );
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
                    let surface = cols[1].to_string();
                    let speakers: BTreeSet<String> = cols[8]
                        .split(',')
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(str::to_string)
                        .collect();
                    self.staging.staged_concepts.insert(
                        surface.clone(),
                        StagedConcept {
                            surface,
                            pos: PartOfSpeech::from_str(cols[2]),
                            is_noise: cols[3] == "true",
                            mentions: cols[4].parse::<usize>().unwrap_or(1),
                            first_ts_ms: cols[5].parse::<u128>().unwrap_or(0),
                            last_ts_ms: cols[6].parse::<u128>().unwrap_or(0),
                            promoted: cols[7] == "true",
                            speakers,
                        },
                    );
                    loaded += 1;
                }
                Some("STAGED_EDGE") if cols.len() >= 9 => {
                    let key = (cols[1].to_string(), cols[2].to_string(), cols[3].to_string());
                    let speakers: BTreeSet<String> = cols[8]
                        .split(',')
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(str::to_string)
                        .collect();
                    self.staging.staged_edges.insert(
                        key.clone(),
                        StagedEdge {
                            src: key.0,
                            rel: key.1,
                            dst: key.2,
                            mentions: cols[4].parse::<usize>().unwrap_or(1),
                            first_ts_ms: cols[5].parse::<u128>().unwrap_or(0),
                            last_ts_ms: cols[6].parse::<u128>().unwrap_or(0),
                            promoted: cols[7] == "true",
                            speakers,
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
                let speaker = normalize_interlocutor(cols[2]);
                let question = cols[3].to_string();
                let answer = cols[4].to_string();
                let cids: Vec<ConceptId> = cols[5]
                    .split(',')
                    .filter_map(|s| s.trim().parse::<ConceptId>().ok())
                    .collect();
                let score = cols[6].parse::<f32>().unwrap_or(0.0);

                let already_quarantined = self
                    .interlocutors
                    .get(&speaker)
                    .map(|p| p.quarantined)
                    .unwrap_or(false);
                let mut ctx = QueryStageCtx {
                    staging: &mut self.staging,
                    speaker: &speaker,
                    ts_ms,
                    allow_corroboration: !already_quarantined,
                    record_to_staging: true,
                    total_terms: 0,
                    noise_terms: 0,
                };
                let q_clauses = parse_clauses_internal(
                    &mut self.dict,
                    &mut self.inner,
                    None,
                    &question,
                    Some(&mut ctx),
                );
                let total_terms = ctx.total_terms;
                let noise_terms = ctx.noise_terms;
                let q_blob = SemanticBlobVector::from_clauses(&q_clauses, &self.dict);
                let q_valence = infer_question_valence(&question.to_ascii_lowercase());
                let profile = self
                    .interlocutors
                    .entry(speaker.clone())
                    .or_insert_with(|| InterlocutorProfile {
                        name: speaker.clone(),
                        ..Default::default()
                    });
                profile.interactions_count += 1;
                profile.last_seen_ms = profile.last_seen_ms.max(ts_ms);
                profile.avg_sentiment = (profile.avg_sentiment * 0.7) + (q_valence * 0.3);
                profile.total_mentions += total_terms;
                profile.noise_mentions += noise_terms;
                if profile.total_mentions >= 4
                    && (profile.noise_mentions as f32) / (profile.total_mentions as f32) >= 0.35
                {
                    profile.quarantined = true;
                }
                for (&cid, &w) in &q_blob.sparse {
                    *profile.topic_weights.entry(cid).or_insert(0.0) += w;
                }

                self.interactions.push(InteractionRecord {
                    ts_ms,
                    interlocutor: speaker,
                    question,
                    answer,
                    concept_ids: cids,
                    score,
                });
                loaded += 1;
            }
        }
        self.promote_corroborated_staging();
        if loaded > 0 {
            self.dirty_for_analysis = true;
            self.inner.record(
                "interactions_loaded",
                0.95,
                format!("replayed {loaded} timestamped interactions from {}", path.display()),
            );
        }
        Ok(loaded)
    }

    pub fn load_outsideworld_tsv(&mut self, path: &Path) -> Result<usize, String> {
        let content = fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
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
                    let tags: Vec<&str> = cols[3].split(',').map(str::trim).filter(|s| !s.is_empty()).collect();
                    self.dict.register_with_grounding(cols[1], pos, WordGrounding::Canonical, &tags);
                    loaded += 1;
                }
                Some("REL") if cols.len() >= 4 => {
                    let s = self.dict.register(cols[1], PartOfSpeech::Noun, &["outsideworld"]);
                    let o = self.dict.register(cols[3], PartOfSpeech::Noun, &["outsideworld"]);
                    self.dict.add_link(s, cols[2].trim(), o, 1.0);
                    loaded += 1;
                }
                Some("ATTR") if cols.len() >= 4 => {
                    let id = self.dict.register(cols[1], PartOfSpeech::Noun, &["outsideworld"]);
                    let vals: Vec<&str> = cols[3].split(',').map(str::trim).filter(|s| !s.is_empty()).collect();
                    self.dict.add_attr(id, cols[2].trim(), &vals);
                    loaded += 1;
                }
                _ => {}
            }
        }
        self.inner.record(
            "outsideworld_loaded",
            1.0,
            format!("loaded {loaded} canonical entries from {}", path.display()),
        );
        Ok(loaded)
    }

    pub fn ingest_file(&mut self, path: &Path) -> Result<IngestOutcome, String> {
        let interp = identify_file_type(path, &self.known_rag_exts, self.resolver.as_ref());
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
        let sha = sha256_hex(content.as_bytes());
        if let Some(existing) = self.files.get(key) {
            if existing.latest_sha256 == sha {
                return Ok(IngestOutcome::UnchangedDuplicate);
            }
        }

        let parsed = parse_text_into_clauses(&mut self.dict, &mut self.inner, Some(self.resolver.as_ref()), content);
        let new_blob = SemanticBlobVector::from_clauses(&parsed, &self.dict);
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

            self.dirty_for_analysis = true;
            self.inner.record(
                "file_delta",
                0.95,
                format!("{key} rev={rev} (+{added_c}, -{rem_c} clauses, {d_cnt} concept deltas)"),
            );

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
        self.dirty_for_analysis = true;
        self.inner.record(
            "file_ingested",
            0.95,
            format!("{key} concepts={concept_count} edges={edge_count}"),
        );

        Ok(IngestOutcome::Added {
            revision: 1,
            concepts: concept_count,
            edges: edge_count,
        })
    }

    pub fn compare_meaning(&self, path_a: &str, path_b: &str) -> Option<(f32, f32, bool)> {
        let a = self.files.get(path_a)?;
        let b = self.files.get(path_b)?;
        let vec_sim = a.blob.cosine(&b.blob);
        let graph_sim = a.graph.edge_jaccard(&b.graph);
        let combined = 0.70 * vec_sim + 0.30 * graph_sim;
        Some((vec_sim, graph_sim, combined >= 0.65))
    }

    pub fn append_interaction_tsv(path: &Path, rec: &InteractionRecord) -> Result<(), String> {
        if let Some(p) = path.parent() {
            let _ = fs::create_dir_all(p);
        }
        let needs_header = !path.exists() || fs::metadata(path).map(|m| m.len() == 0).unwrap_or(true);
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .map_err(|e| format!("open {}: {e}", path.display()))?;
        if needs_header {
            writeln!(
                file,
                "# FORMAT euglena_interactions v2\n# INTERACTION\tts_ms\tinterlocutor\tquestion\tanswer\tconcept_ids\tscore"
            )
            .map_err(|e| e.to_string())?;
        }
        let cid_list: Vec<String> = rec.concept_ids.iter().map(|id| id.to_string()).collect();
        writeln!(
            file,
            "INTERACTION\t{}\t{}\t{}\t{}\t{}\t{:.3}",
            rec.ts_ms,
            sanitize_tsv_field(&rec.interlocutor),
            sanitize_tsv_field(&rec.question),
            sanitize_tsv_field(&rec.answer),
            cid_list.join(","),
            rec.score
        )
        .map_err(|e| e.to_string())?;
        file.sync_data().map_err(|e| e.to_string())
    }

    pub fn compact_interactions_tsv(&self, path: &Path, max_records: usize) -> Result<usize, String> {
        let start = self.interactions.len().saturating_sub(max_records);
        let kept = &self.interactions[start..];
        let mut out = String::from(
            "# FORMAT euglena_interactions v2\n# INTERACTION\tts_ms\tinterlocutor\tquestion\tanswer\tconcept_ids\tscore\n",
        );
        for rec in kept {
            let cid_list: Vec<String> = rec.concept_ids.iter().map(|id| id.to_string()).collect();
            out.push_str(&format!(
                "INTERACTION\t{}\t{}\t{}\t{}\t{}\t{:.3}\n",
                rec.ts_ms,
                sanitize_tsv_field(&rec.interlocutor),
                sanitize_tsv_field(&rec.question),
                sanitize_tsv_field(&rec.answer),
                cid_list.join(","),
                rec.score
            ));
        }
        atomic_write(path, out.as_bytes())?;
        Ok(kept.len())
    }

    pub fn render_interlocutors_tsv(&self) -> String {
        let mut out = String::from(
            "# FORMAT euglena_interlocutors v2\n# INTERLOCUTOR\tname\tcount\tlast_seen_ms\tavg_sentiment\tquarantined\ttop_topics\n",
        );
        for prof in self.interlocutors.values() {
            let mut topics: Vec<(&ConceptId, &f32)> = prof.topic_weights.iter().collect();
            topics.sort_by(|a, b| b.1.partial_cmp(a.1).unwrap_or(std::cmp::Ordering::Equal));
            let top_names: Vec<String> = topics
                .into_iter()
                .take(5)
                .map(|(&cid, &w)| {
                    let s = self.dict.get(cid).map(|e| e.surface.as_str()).unwrap_or("?");
                    format!("{s}:{w:.2}")
                })
                .collect();
            out.push_str(&format!(
                "INTERLOCUTOR\t{}\t{}\t{}\t{:.2}\t{}\t{}\n",
                sanitize_tsv_field(&prof.name),
                prof.interactions_count,
                prof.last_seen_ms,
                prof.avg_sentiment,
                prof.quarantined,
                top_names.join(", ")
            ));
        }
        out
    }

    pub fn save_interlocutors_tsv(&self, path: &Path) -> Result<(), String> {
        atomic_write(path, self.render_interlocutors_tsv().as_bytes())
    }

    fn files_contain_surface(&self, surface: &str) -> bool {
        let norm = normalize_phrase(surface);
        if norm.is_empty() {
            return false;
        }
        let cid = ConceptDictionary::canonical_id_for(&norm);
        self.files.values().any(|fk| fk.graph.nodes.contains_key(&cid))
    }

    /// Promote staged interaction concepts/edges ONLY when non-noise AND corroborated by `>= 2`
    /// distinct non-quarantined interlocutors or grounded by ingested workspace documents.
    pub fn promote_corroborated_staging(&mut self) -> usize {
        let mut promoted_count = 0usize;
        let to_promote_concepts: Vec<(String, PartOfSpeech)> = self
            .staging
            .staged_concepts
            .values()
            .filter(|c| !c.promoted && !c.is_noise && (c.speakers.len() >= 2 || self.files_contain_surface(&c.surface)))
            .map(|c| (c.surface.clone(), c.pos))
            .collect();

        for (surf, pos) in to_promote_concepts {
            let cid = self.dict.register_with_grounding(
                &surf,
                pos,
                WordGrounding::InferredContext,
                &["corroborated_staging"],
            );
            self.inner.tentative_concepts.insert(cid);
            if let Some(sc) = self.staging.staged_concepts.get_mut(&surf) {
                sc.promoted = true;
            }
            self.inner.record(
                "staging_concept_promoted",
                0.75,
                format!("promoted corroborated concept `{surf}`"),
            );
            promoted_count += 1;
        }

        let to_promote_edges: Vec<(String, String, String)> = self
            .staging
            .staged_edges
            .values()
            .filter(|e| !e.promoted && e.speakers.len() >= 2)
            .map(|e| (e.src.clone(), e.rel.clone(), e.dst.clone()))
            .collect();

        for (src_s, rel_s, dst_s) in to_promote_edges {
            if let (Some(src), Some(dst)) = (self.dict.lookup_id(&src_s), self.dict.lookup_id(&dst_s)) {
                self.dict.add_link(src, &rel_s, dst, 0.35);
                if let Some(se) = self.staging.staged_edges.get_mut(&(src_s.clone(), rel_s.clone(), dst_s.clone())) {
                    se.promoted = true;
                }
                self.inner.record(
                    "staging_edge_promoted",
                    0.70,
                    format!("promoted corroborated link `{src_s}` -[{rel_s}]-> `{dst_s}`"),
                );
                promoted_count += 1;
            }
        }
        promoted_count
    }

    pub fn rollback_interlocutor(&mut self, interlocutor: &str) -> usize {
        let speaker = normalize_interlocutor(interlocutor);
        let removed = self.staging.rollback_speaker(&speaker);
        let prof = self.interlocutors.entry(speaker.clone()).or_insert_with(|| InterlocutorProfile {
            name: speaker.clone(),
            ..Default::default()
        });
        prof.quarantined = true;
        self.inner.record_sentiment(&format!("interlocutor:{speaker}"), "caution", -0.60, 0.90);
        self.inner.record(
            "speaker_rolled_back",
            0.95,
            format!("quarantined `{speaker}` and purged {removed} uncorroborated staging entries"),
        );
        self.dirty_for_analysis = true;
        removed
    }

    /// Ask as a named interlocutor: parses without directly mutating canonical dictionary/graph,
    /// stages novel concepts/links with provenance, enforces noise/quarantine gating, promotes only
    /// corroborated concepts, searches files + prior interactions, and optionally logs interactions.
    pub fn ask_as(
        &mut self,
        interlocutor: &str,
        question: &str,
        interactions_log: Option<&Path>,
    ) -> String {
        let speaker = normalize_interlocutor(interlocutor);
        let ts_ms = now_ms();

        let is_quarantined = self
            .interlocutors
            .get(&speaker)
            .map(|p| p.quarantined)
            .unwrap_or(false);

        // Staged non-mutating parse of incoming question
        let (q_clauses, total_terms, noise_terms) = {
            let mut ctx = QueryStageCtx {
                staging: &mut self.staging,
                speaker: &speaker,
                ts_ms,
                allow_corroboration: !is_quarantined,
                record_to_staging: true,
                total_terms: 0,
                noise_terms: 0,
            };
            let parsed = parse_clauses_internal(
                &mut self.dict,
                &mut self.inner,
                Some(self.resolver.as_ref()),
                question,
                Some(&mut ctx),
            );
            (parsed, ctx.total_terms, ctx.noise_terms)
        };
        let q_blob = SemanticBlobVector::from_clauses(&q_clauses, &self.dict);
        let q_graph = ConceptGraph::from_clauses(&q_clauses);
        let q_lower = question.to_ascii_lowercase();
        let q_valence = infer_question_valence(&q_lower);
        let asking_diff = q_lower.contains("changed") || q_lower.contains("diff");

        let mut best_prior_interaction: Option<(f32, usize)> = None;
        for (idx, prev) in self.interactions.iter().enumerate() {
            let mut scan_ctx = QueryStageCtx {
                staging: &mut self.staging,
                speaker: &prev.interlocutor,
                ts_ms: prev.ts_ms,
                allow_corroboration: false,
                record_to_staging: false,
                total_terms: 0,
                noise_terms: 0,
            };
            let p_clauses = parse_clauses_internal(
                &mut self.dict,
                &mut self.inner,
                None,
                &prev.question,
                Some(&mut scan_ctx),
            );
            let p_blob = SemanticBlobVector::from_clauses(&p_clauses, &self.dict);
            let sim = q_blob.cosine(&p_blob);
            if sim > 0.25
                && best_prior_interaction
                    .map(|(best_s, _)| sim > best_s)
                    .unwrap_or(true)
            {
                best_prior_interaction = Some((sim, idx));
            }
        }

        let (reply, best_score) = if self.files.is_empty() {
            if let Some((sim, idx)) = best_prior_interaction {
                let prev = &self.interactions[idx];
                (
                    format!(
                        "speaker={speaker} | past_interaction(with={}, sim={sim:.3}) | answer=\"{}\"",
                        prev.interlocutor, prev.answer
                    ),
                    sim,
                )
            } else {
                ("No files ingested yet.".to_string(), 0.0)
            }
        } else {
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

            if let Some(&(score, best_file)) = ranked.first() {
                if asking_diff {
                    if let Some(last) = best_file.deltas.last() {
                        (
                            format!(
                                "file={} rev={} (+{} clauses, -{} clauses, delta_concepts={}) added={:?} removed={:?}",
                                best_file.path,
                                last.revision,
                                last.added_clauses.len(),
                                last.removed_clauses.len(),
                                last.vector_delta.len(),
                                last.added_clauses,
                                last.removed_clauses
                            ),
                            score,
                        )
                    } else {
                        ("No delta history recorded.".to_string(), score)
                    }
                } else {
                    let mut best_clause = best_file.latest_clauses.first().cloned().unwrap_or_default();
                    let mut best_clause_score = -1.0f32;
                    for cl in &best_file.latest_clauses {
                        let mut cl_ctx = QueryStageCtx {
                            staging: &mut self.staging,
                            speaker: &speaker,
                            ts_ms,
                            allow_corroboration: false,
                            record_to_staging: false,
                            total_terms: 0,
                            noise_terms: 0,
                        };
                        let parsed = parse_clauses_internal(
                            &mut self.dict,
                            &mut self.inner,
                            None,
                            cl,
                            Some(&mut cl_ctx),
                        );
                        let b = SemanticBlobVector::from_clauses(&parsed, &self.dict);
                        let s = q_blob.cosine(&b);
                        if s > best_clause_score {
                            best_clause_score = s;
                            best_clause = cl.clone();
                        }
                    }

                    let mut rel_notes = Vec::new();
                    for &(s, r, o) in best_file.graph.edges.keys() {
                        if q_blob.sparse.contains_key(&s)
                            || q_blob.sparse.contains_key(&o)
                            || q_blob.sparse.contains_key(&r)
                        {
                            let sn = self.dict.get(s).map(|e| e.surface.as_str()).unwrap_or("?");
                            let rn = self.dict.get(r).map(|e| e.surface.as_str()).unwrap_or("?");
                            let on = self.dict.get(o).map(|e| e.surface.as_str()).unwrap_or("?");
                            rel_notes.push(format!("({sn}) -[{rn}]-> ({on})"));
                        }
                    }

                    let mut out = format!(
                        "best_file={} (score={:.3}) | answer=\"{}\" | relations=[{}]",
                        best_file.path,
                        score,
                        best_clause,
                        rel_notes.into_iter().take(6).collect::<Vec<_>>().join("; ")
                    );
                    if let Some((sim, idx)) = best_prior_interaction {
                        if sim > score {
                            let prev = &self.interactions[idx];
                            out.push_str(&format!(
                                " | prior_memory(speaker={}, sim={sim:.3}, q=\"{}\")",
                                prev.interlocutor, prev.question
                            ));
                        }
                    }
                    (out, score)
                }
            } else {
                ("No matching knowledge found.".to_string(), 0.0)
            }
        };

        // Update interlocutor profile & noise-budget quarantine AFTER searching prior memory
        let is_new_speaker = !self.interlocutors.contains_key(&speaker);
        let profile = self
            .interlocutors
            .entry(speaker.clone())
            .or_insert_with(|| InterlocutorProfile {
                name: speaker.clone(),
                ..Default::default()
            });
        profile.interactions_count += 1;
        profile.last_seen_ms = ts_ms;
        profile.avg_sentiment = (profile.avg_sentiment * 0.7) + (q_valence * 0.3);
        profile.total_mentions += total_terms;
        profile.noise_mentions += noise_terms;
        let became_quarantined = !profile.quarantined
            && profile.total_mentions >= 4
            && (profile.noise_mentions as f32) / (profile.total_mentions as f32) >= 0.35;
        if became_quarantined {
            profile.quarantined = true;
        }
        if !profile.quarantined {
            for (&cid, &w) in &q_blob.sparse {
                *profile.topic_weights.entry(cid).or_insert(0.0) += w;
            }
        }
        let prof_count = profile.interactions_count;
        let prof_quarantined = profile.quarantined;

        if became_quarantined {
            self.staging.rollback_speaker(&speaker);
            self.inner.record_sentiment(&format!("interlocutor:{speaker}"), "caution", -0.55, 0.85);
            self.inner.record(
                "speaker_quarantined",
                0.90,
                format!("quarantined `{speaker}` due to excessive unresolved noise ratio"),
            );
        }

        let promoted = self.promote_corroborated_staging();

        let concept_ids: Vec<ConceptId> = q_blob.sparse.keys().copied().collect();
        let rec = InteractionRecord {
            ts_ms,
            interlocutor: speaker.clone(),
            question: question.to_string(),
            answer: reply.clone(),
            concept_ids,
            score: best_score,
        };
        if let Some(log_path) = interactions_log {
            let _ = Self::append_interaction_tsv(log_path, &rec);
            if self.interactions.len() > 2048 {
                let _ = self.compact_interactions_tsv(log_path, 2048);
            }
        }
        self.interactions.push(rec);
        self.dirty_for_analysis = true;
        self.inner.record(
            "interaction_staged",
            best_score.clamp(0.30, 1.0),
            format!(
                "speaker={speaker} (turn={prof_count}, new={is_new_speaker}, quarantined={prof_quarantined}, promoted={promoted}, valence={q_valence:.2}) q_concepts={}",
                q_blob.sparse.len()
            ),
        );
        reply
    }

    pub fn answer(&mut self, question: &str) -> String {
        self.ask_as("user", question, None)
    }

    /// Background/periodic self-reflection pass (holistic + analytic) producing innerworld
    /// thoughts, impressions, and sentiments from ingested files and interlocutor history.
    pub fn run_self_analysis_cycle(&mut self) -> usize {
        let mut insights = 0usize;

        for fk in self.files.values() {
            let total_nodes = fk.graph.nodes.len().max(1);
            let mut noise_cnt = 0usize;
            let mut degree_scores: Vec<(ConceptId, u32)> = fk
                .graph
                .nodes
                .iter()
                .map(|(&cid, n)| {
                    if self.inner.quarantined_noise.contains(&cid) {
                        noise_cnt += 1;
                    }
                    (cid, n.frequency)
                })
                .collect();
            degree_scores.sort_by(|a, b| b.1.cmp(&a.1));
            let top_terms: Vec<&str> = degree_scores
                .iter()
                .take(4)
                .filter_map(|(cid, _)| self.dict.get(*cid).map(|e| e.surface.as_str()))
                .collect();
            let density = (fk.graph.edges.len() as f32) / (total_nodes as f32);
            let summary = format!(
                "concepts={} edges={} revs={} hubs=[{}]",
                fk.graph.nodes.len(),
                fk.graph.edges.len(),
                fk.deltas.len(),
                top_terms.join(", ")
            );
            self.inner
                .record_impression(&format!("file:{}", fk.path), summary, density);
            insights += 1;

            let noise_ratio = (noise_cnt as f32) / (total_nodes as f32);
            if noise_ratio > 0.25 {
                self.inner.record_sentiment(
                    &format!("file:{}", fk.path),
                    "caution",
                    -0.35,
                    noise_ratio.min(1.0),
                );
            } else {
                self.inner.record_sentiment(
                    &format!("file:{}", fk.path),
                    "curiosity",
                    0.45 + (density * 0.1).min(0.45),
                    (0.35 + density * 0.2).min(0.95),
                );
            }
            insights += 1;
        }

        // Pairwise holistic similarity scan across ingested files
        let keys: Vec<String> = self.files.keys().cloned().collect();
        for i in 0..keys.len() {
            for j in (i + 1)..keys.len().min(i + 5) {
                if let Some((v, g, same)) = self.compare_meaning(&keys[i], &keys[j]) {
                    if same || v < 0.10 {
                        let kind = if same { "semantic_harmony" } else { "semantic_divergence" };
                        self.inner.record(
                            kind,
                            v.max(g).max(0.25),
                            format!("{} <-> {} (vec={v:.2}, graph={g:.2})", keys[i], keys[j]),
                        );
                        insights += 1;
                    }
                }
            }
        }

        // Interlocutor differentiation & sentiment synthesis
        for (name, prof) in &self.interlocutors {
            let mut ranked_topics: Vec<(ConceptId, f32)> =
                prof.topic_weights.iter().map(|(&k, &v)| (k, v)).collect();
            ranked_topics.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            let top_names: Vec<&str> = ranked_topics
                .iter()
                .take(4)
                .filter_map(|(cid, _)| self.dict.get(*cid).map(|e| e.surface.as_str()))
                .collect();
            self.inner.record_impression(
                &format!("interlocutor:{name}"),
                format!(
                    "turns={} avg_sentiment={:.2} favorite_topics=[{}]",
                    prof.interactions_count,
                    prof.avg_sentiment,
                    top_names.join(", ")
                ),
                ranked_topics.len() as f32,
            );
            let (label, valence) = if prof.avg_sentiment < -0.15 {
                ("caution", prof.avg_sentiment)
            } else if prof.interactions_count >= 2 {
                ("trust", (0.40 + prof.avg_sentiment * 0.5).min(0.95))
            } else {
                ("interest", 0.30)
            };
            let intensity = ((prof.interactions_count as f32) * 0.2).clamp(0.25, 1.0);
            self.inner
                .record_sentiment(&format!("interlocutor:{name}"), label, valence, intensity);
            insights += 2;
        }

        self.inner.record(
            "self_analysis_cycle",
            0.90,
            format!(
                "reflected on files={} dict={} interactions={} interlocutors={} noise={}",
                self.files.len(),
                self.dict.entries.len(),
                self.interactions.len(),
                self.interlocutors.len(),
                self.inner.quarantined_noise.len()
            ),
        );
        self.dirty_for_analysis = false;
        insights + 1
    }

    pub fn render_snapshot(&self) -> String {
        let mut out = String::new();
        out.push_str("# FORMAT euglena_state v2\n");
        out.push_str("# euglena Vector+Graph Dictionary & Semantic State\n");
        // Emit all DICT declarations before DICT_ATTR / DICT_LINK so single-pass hydration always resolves endpoints
        for (id, e) in &self.dict.entries {
            let tags: Vec<_> = e.ontology_tags.iter().cloned().collect();
            out.push_str(&format!(
                "DICT\t{id}\t{:?}\t{:?}\t{}\t{}\tlinks={}\n",
                e.pos,
                e.grounding,
                sanitize_tsv_field(&e.surface),
                tags.join(","),
                e.links.len()
            ));
        }
        for e in self.dict.entries.values() {
            for (k, vals) in &e.attrs {
                let joined: Vec<_> = vals.iter().cloned().collect();
                out.push_str(&format!(
                    "DICT_ATTR\t{}\t{}\t{}\n",
                    sanitize_tsv_field(&e.surface),
                    sanitize_tsv_field(k),
                    joined.join(", ")
                ));
            }
            for (&(rel_id, dst_id), &w) in &e.links {
                let rel_s = self.dict.get(rel_id).map(|x| x.surface.as_str()).unwrap_or("rel");
                let dst_s = self.dict.get(dst_id).map(|x| x.surface.as_str()).unwrap_or("?");
                out.push_str(&format!(
                    "DICT_LINK\t{}\t{}\t{}\t{w:.3}\n",
                    sanitize_tsv_field(&e.surface),
                    sanitize_tsv_field(rel_s),
                    sanitize_tsv_field(dst_s)
                ));
            }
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
        out
    }

    pub fn render_all_state(&self) -> StateRenderBuffers {
        StateRenderBuffers {
            dictionary_state: self.render_snapshot(),
            thoughts: self.inner.render_tsv(),
            impressions: self.inner.render_impressions_tsv(),
            sentiments: self.inner.render_sentiments_tsv(),
            interlocutors: self.render_interlocutors_tsv(),
            staging: self.staging.render_tsv(),
        }
    }

    pub fn save_all_state(&self, workspace_root: &Path) -> Result<(), String> {
        self.render_all_state().write_atomic(workspace_root)
    }

    pub fn save_snapshot(&self, state_path: &Path, innerworld_path: &Path) -> Result<(), String> {
        atomic_write(state_path, self.render_snapshot().as_bytes())?;
        self.inner.save_tsv(innerworld_path)
    }
}

// ============================================================================
// 7. Adaptive Sleep Watcher Loop + Helpers + CLI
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

fn normalize_interlocutor(raw: &str) -> String {
    let trimmed = raw.trim().to_ascii_lowercase();
    if trimmed.is_empty() {
        "anonymous".to_string()
    } else {
        trimmed
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' })
            .collect()
    }
}

fn infer_question_valence(q_lower: &str) -> f32 {
    const POS: &[&str] = &["thanks", "good", "great", "learn", "trust", "harmony", "help", "love", "why", "how"];
    const NEG: &[&str] = &["error", "fail", "wrong", "broken", "noise", "pain", "bad", "stop", "conflict"];
    let mut score = 0.0f32;
    for p in POS {
        if q_lower.contains(p) {
            score += 0.25;
        }
    }
    for n in NEG {
        if q_lower.contains(n) {
            score -= 0.30;
        }
    }
    score.clamp(-1.0, 1.0)
}

fn spawn_self_analysis_thread(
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

                // Cheap read check before taking write lock
                let is_dirty = brain.read().map(|g| g.dirty_for_analysis).unwrap_or(false);
                if !is_dirty {
                    continue;
                }

                // Synthesize insights + render TSV strings in RAM under write lock, then flush atomically outside lock
                let rendered_opt = if let Ok(mut guard) = brain.write() {
                    if guard.dirty_for_analysis {
                        let insights = guard.run_self_analysis_cycle();
                        let rendered = guard.render_all_state();
                        Some((insights, rendered))
                    } else {
                        None
                    }
                } else {
                    None
                };

                if let Some((insights, rendered)) = rendered_opt {
                    let _ = rendered.write_atomic(&workspace_root);
                    println!("[euglena:reflect] synthesized {insights} innerworld insights");
                }
            }
        })
        .expect("spawn self-analysis thread")
}

fn watch_folder(dir: &Path, workspace_root: &Path) -> Result<(), String> {
    unsafe {
        signal(2, on_signal);
        signal(15, on_signal);
    }
    let mut initial = EuglenaBrain::with_workspace(workspace_root);
    let mut watcher = InotifyWatcher::new(dir)?;
    let mut sleeper = AdaptiveSleeper::new(250, 30_000);

    scan_dir_into(&mut initial, dir);
    let _ = initial.run_self_analysis_cycle();
    let _ = initial.save_all_state(workspace_root);
    let init_files = initial.files.len();

    let brain = Arc::new(RwLock::new(initial));
    let analyzer = spawn_self_analysis_thread(Arc::clone(&brain), workspace_root.to_path_buf(), 2_000);

    println!(
        "[euglena] watching {} ({} initial files), sleep=[{}..{}ms], self-analysis thread active",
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
            Some(guard.render_all_state())
        } else {
            None
        };
        if let Some(rendered) = rendered_opt {
            let _ = rendered.write_atomic(workspace_root);
        }
    }
    let _ = analyzer.join();
    Ok(())
}

fn interact_loop(dir: &Path, workspace_root: &Path, initial_speaker: &str) -> Result<(), String> {
    unsafe {
        signal(2, on_signal);
        signal(15, on_signal);
    }
    let mut initial = EuglenaBrain::with_workspace(workspace_root);
    scan_dir_into(&mut initial, dir);
    let _ = initial.run_self_analysis_cycle();
    let _ = initial.save_all_state(workspace_root);

    let brain = Arc::new(RwLock::new(initial));
    let analyzer = spawn_self_analysis_thread(Arc::clone(&brain), workspace_root.to_path_buf(), 2_000);
    let interactions_log = workspace_root.join("interactions").join("interactions.tsv");
    let mut speaker = normalize_interlocutor(initial_speaker);

    println!(
        "[euglena] interactive mode | speaker={speaker} | commands: /speaker <name>, /analyze, /stats, /staging, /rollback <name>, /quit"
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
            speaker = normalize_interlocutor(rest);
            println!("[euglena] active interlocutor -> {speaker}");
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("/rollback ") {
            let rendered_opt = if let Ok(mut guard) = brain.write() {
                let removed = guard.rollback_interlocutor(rest);
                println!("[euglena] quarantined `{}` (purged {removed} uncorroborated staging entries)", normalize_interlocutor(rest));
                Some(guard.render_all_state())
            } else {
                None
            };
            if let Some(rendered) = rendered_opt {
                let _ = rendered.write_atomic(workspace_root);
            }
            continue;
        }
        if trimmed == "/analyze" {
            let rendered_opt = if let Ok(mut guard) = brain.write() {
                let c = guard.run_self_analysis_cycle();
                Some((c, guard.render_all_state()))
            } else {
                None
            };
            if let Some((c, rendered)) = rendered_opt {
                let _ = rendered.write_atomic(workspace_root);
                println!("[euglena] self-analysis ran ({c} insights)");
            }
            continue;
        }
        if trimmed == "/staging" {
            if let Ok(guard) = brain.read() {
                println!(
                    "[euglena] staged_concepts={} staged_edges={} quarantined_speakers={}",
                    guard.staging.staged_concepts.len(),
                    guard.staging.staged_edges.len(),
                    guard.interlocutors.values().filter(|p| p.quarantined).count()
                );
            }
            continue;
        }
        if trimmed == "/stats" {
            if let Ok(guard) = brain.read() {
                println!(
                    "[euglena] files={} dict={} staged_concepts={} staged_edges={} interactions={} interlocutors={} thoughts={} impressions={} sentiments={}",
                    guard.files.len(),
                    guard.dict.entries.len(),
                    guard.staging.staged_concepts.len(),
                    guard.staging.staged_edges.len(),
                    guard.interactions.len(),
                    guard.interlocutors.len(),
                    guard.inner.thoughts.len(),
                    guard.inner.impressions.len(),
                    guard.inner.sentiments.len()
                );
            }
            continue;
        }
        let post_turn = if let Ok(mut guard) = brain.write() {
            let reply = guard.ask_as(&speaker, trimmed, None);
            let rec = guard.interactions.last().cloned();
            let rendered = guard.render_all_state();
            Some((reply, rec, guard.interactions.len(), rendered))
        } else {
            None
        };
        if let Some((reply, rec_opt, total_cnt, rendered)) = post_turn {
            if let Some(rec) = rec_opt {
                let _ = EuglenaBrain::append_interaction_tsv(&interactions_log, &rec);
            }
            if total_cnt > 2048 {
                if let Ok(guard) = brain.read() {
                    let _ = guard.compact_interactions_tsv(&interactions_log, 2048);
                }
            }
            let _ = rendered.write_atomic(workspace_root);
            println!("[{speaker}] -> {reply}");
        }
    }
    STOP_REQUESTED.store(true, Ordering::Relaxed);
    let _ = analyzer.join();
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

fn infer_workspace_root(dir: &Path) -> PathBuf {
    let is_ws = |p: &Path| p.join("adn").exists() || p.join("outsideworld").exists() || p.join("interactions").exists();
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

fn main() {
    let args: Vec<String> = env::args().collect();
    match args.get(1).map(|s| s.as_str()) {
        Some("watch") => {
            let dir = PathBuf::from(args.get(2).map(|s| s.as_str()).unwrap_or("sensors/inbox"));
            let ws = args
                .get(3)
                .map(PathBuf::from)
                .unwrap_or_else(|| infer_workspace_root(&dir));
            if let Err(e) = watch_folder(&dir, &ws) {
                eprintln!("euglena watch error: {e}");
                process::exit(1);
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
            let ws = pos_args
                .get(1)
                .map(PathBuf::from)
                .unwrap_or_else(|| infer_workspace_root(&dir));
            if let Err(e) = interact_loop(&dir, &ws, &speaker) {
                eprintln!("euglena interact error: {e}");
                process::exit(1);
            }
        }
        Some("compare") if args.len() >= 4 => {
            let ws = PathBuf::from(args.get(4).map(|s| s.as_str()).unwrap_or("."));
            let mut brain = EuglenaBrain::with_workspace(&ws);
            let p1 = PathBuf::from(&args[2]);
            let p2 = PathBuf::from(&args[3]);
            brain.ingest_file(&p1).unwrap();
            brain.ingest_file(&p2).unwrap();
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
            eprintln!("Usage:\n  euglena watch <dir> [workspace_root]\n  euglena interact [dir] [workspace_root] [--speaker <name>]\n  euglena compare <file_a> <file_b> [workspace_root]\n  euglena ask <dir> [--speaker <name>] [--workspace <root>] <question>");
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
        let mut brain = EuglenaBrain::new();
        let clauses = parse_text_into_clauses(
            &mut brain.dict,
            &mut brain.inner,
            None,
            "Maria rel=\"aunt, sister\" creates artificial intelligence.",
        );
        assert_eq!(clauses.len(), 1);
        let c = &clauses[0];
        let ai_id = brain.dict.lookup_id("artificial intelligence").unwrap();
        assert!(c.object_ids.contains(&ai_id));
        assert!(brain.dict.lookup_id("artificial").is_none());

        let graph = ConceptGraph::from_clauses(&clauses);
        let maria_id = brain.dict.lookup_id("maria").unwrap();
        let node = &graph.nodes[&maria_id];
        assert!(node.roles.contains(&ClauseRole::Subject));
        assert!(node.attrs["rel"].contains("aunt"));
        assert!(node.attrs["rel"].contains("sister"));
        // Dictionary entry itself also stores the attached attributes & links
        let dict_maria = brain.dict.get(maria_id).unwrap();
        assert!(dict_maria.attrs["rel"].contains("aunt"));
        assert!(!dict_maria.links.is_empty());
    }

    #[test]
    fn composes_valid_tokens_and_rejects_invalid_combinations() {
        let mut brain = EuglenaBrain::new();
        let c1 = parse_text_into_clauses(&mut brain.dict, &mut brain.inner, None, "Pre conscience guides awareness.");
        let c2 = parse_text_into_clauses(&mut brain.dict, &mut brain.inner, None, "Preconscience guides awareness.");

        let id_split = brain.dict.lookup_id("preconscience").unwrap();
        assert_eq!(c1[0].tokens[0].concept_id, id_split);
        assert_eq!(c2[0].tokens[0].concept_id, id_split);
        let entry = brain.dict.get(id_split).unwrap();
        assert_eq!(entry.grounding, WordGrounding::Composed);
        assert!(!entry.links.is_empty());
        assert!(entry.meaning_vec.iter().map(|x| x * x).sum::<f32>() > 0.9);

        // Blocked combination (`un between`, `pre table`) must not create `pretable` / `unbetween`
        let _ = parse_text_into_clauses(&mut brain.dict, &mut brain.inner, None, "Un between pre table.");
        assert!(brain.dict.lookup_id("unbetween").is_none());
        assert!(brain.dict.lookup_id("pretable").is_none());
        assert!(brain.inner.thoughts.iter().any(|t| t.kind == "adn_block"));
    }

    #[test]
    fn infers_new_meaningful_word_and_quarantines_random_noise() {
        let mut brain = EuglenaBrain::new();
        let clauses = parse_text_into_clauses(
            &mut brain.dict,
            &mut brain.inner,
            None,
            "Myoblast connects zxqkv9.",
        );
        let myo_id = brain.dict.lookup_id("myoblast").unwrap();
        let noise_id = brain.dict.lookup_id("zxqkv9").unwrap();

        assert_eq!(brain.dict.get(myo_id).unwrap().grounding, WordGrounding::InferredContext);
        assert_eq!(brain.dict.get(noise_id).unwrap().grounding, WordGrounding::UnresolvedNoise);
        assert!(brain.inner.tentative_concepts.contains(&myo_id));
        assert!(brain.inner.quarantined_noise.contains(&noise_id));
        assert_eq!(clauses[0].subject_ids[0], myo_id);
    }

    #[test]
    fn loads_outsideworld_and_keeps_innerworld_separate() {
        let root = if Path::new("outsideworld").exists() {
            Path::new(".")
        } else {
            Path::new("inoffensive-ugly-brain")
        };
        let brain = EuglenaBrain::with_workspace(root);
        let fire_id = brain.dict.lookup_id("fire").unwrap();
        let fire_entry = brain.dict.get(fire_id).unwrap();
        assert_eq!(fire_entry.grounding, WordGrounding::Canonical);
        assert!(!fire_entry.links.is_empty());
        assert!(fire_entry.attrs["hazard"].contains("burn"));
        assert!(brain.inner.thoughts.iter().any(|t| t.kind == "outsideworld_loaded"));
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

        let r2 = brain
            .ingest_content(
                "notes.md",
                FileInterpreter::KnownRagText { format: "md".into() },
                "Euglena watches folders. Neural network extracts concepts.",
            )
            .unwrap();
        assert_eq!(r2, IngestOutcome::UnchangedDuplicate);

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

    #[test]
    fn learns_from_interactions_and_differentiates_interlocutors() {
        let ws = PathBuf::from("/tmp/euglena_inter_test");
        let _ = fs::remove_dir_all(&ws);
        fs::create_dir_all(ws.join("interactions")).unwrap();
        let log_path = ws.join("interactions").join("interactions.tsv");

        let mut brain = EuglenaBrain::new();
        brain
            .ingest_content(
                "memory.txt",
                FileInterpreter::KnownRagText { format: "txt".into() },
                "Conscience integrates memory and sensations into unified perception.",
            )
            .unwrap();

        // Alice introduces `epigenetics`: must stay in quarantined staging on 1st speaker alone!
        let a1 = brain.ask_as("Alice", "How does epigenetics guide memory?", Some(&log_path));
        assert!(a1.contains("memory.txt"), "got {a1}");
        assert!(
            brain.dict.lookup_id("epigenetics").is_none(),
            "single-speaker interaction must NOT mutate canonical dict directly"
        );
        assert!(brain.staging.staged_concepts.contains_key("epigenetics"));

        let _b1 = brain.ask_as("Bob!", "Why is this error broken?", Some(&log_path));
        assert!(brain.interlocutors.contains_key("alice"));
        assert!(brain.interlocutors.contains_key("bob_"));
        assert_eq!(brain.interlocutors["alice"].interactions_count, 1);
        assert_eq!(brain.interlocutors["bob_"].interactions_count, 1);
        assert!(brain.interlocutors["alice"].avg_sentiment > brain.interlocutors["bob_"].avg_sentiment);

        // Carol (2nd independent interlocutor) uses `epigenetics` -> corroborates & promotes to dict,
        // and recalls Alice's timestamped prior interaction!
        let mut reloaded = EuglenaBrain::new();
        let count = reloaded.load_interactions_tsv(&log_path).unwrap();
        assert_eq!(count, 2);
        assert_eq!(reloaded.interactions.len(), 2);
        assert!(reloaded.interactions[0].ts_ms > 0);
        let recall = reloaded.ask_as("carol", "What did epigenetics guide?", None);
        assert!(recall.contains("with=alice"), "expected recall from alice's question, got {recall}");
        assert!(
            reloaded.dict.lookup_id("epigenetics").is_some(),
            "corroborated term should promote after 2nd distinct speaker"
        );

        let _ = fs::remove_dir_all(&ws);
    }

    #[test]
    fn self_analysis_thread_writes_impressions_sentiments_and_stops_cleanly() {
        let ws = PathBuf::from("/tmp/euglena_reflect_test");
        let _ = fs::remove_dir_all(&ws);
        fs::create_dir_all(&ws).unwrap();

        let mut initial = EuglenaBrain::new();
        initial
            .ingest_content(
                "guide.md",
                FileInterpreter::KnownRagText { format: "md".into() },
                "Awareness harmonizes perception and curiosity.",
            )
            .unwrap();
        initial.ask_as("alice", "Thanks, how does curiosity work?", None);
        initial.ask_as("alice", "Why does awareness grow?", None);
        initial.ask_as("bob", "Why did error fail broken test?", None);
        assert!(initial.dirty_for_analysis);

        STOP_REQUESTED.store(false, Ordering::Relaxed);
        let brain = Arc::new(RwLock::new(initial));
        let handle = spawn_self_analysis_thread(Arc::clone(&brain), ws.clone(), 120);

        // Wait up to ~1.5s for background self-analysis thread to flush innerworld files
        for _ in 0..15 {
            thread::sleep(Duration::from_millis(100));
            if ws.join("innerworld").join("staging.tsv").exists() {
                break;
            }
        }
        STOP_REQUESTED.store(true, Ordering::Relaxed);
        handle.join().unwrap();

        let guard = brain.read().unwrap();
        assert!(!guard.dirty_for_analysis);
        assert!(guard.inner.impressions.contains_key("file:guide.md"));
        assert!(guard.inner.impressions.contains_key("interlocutor:alice"));
        assert_eq!(guard.inner.sentiments["interlocutor:alice"].label, "trust");
        assert_eq!(guard.inner.sentiments["interlocutor:bob"].label, "caution");
        assert!(ws.join("innerworld").join("impressions.tsv").exists());
        assert!(ws.join("innerworld").join("sentiments.tsv").exists());
        assert!(ws.join("innerworld").join("interlocutors.tsv").exists());
        assert!(ws.join("innerworld").join("staging.tsv").exists());

        STOP_REQUESTED.store(false, Ordering::Relaxed);
        let _ = fs::remove_dir_all(&ws);
    }

    #[test]
    fn deterministic_concept_ids_and_atomic_snapshot_roundtrip() {
        let ws = PathBuf::from("/tmp/euglena_m1_test");
        let _ = fs::remove_dir_all(&ws);
        fs::create_dir_all(&ws).unwrap();

        // IDs must stay identical regardless of registration order
        let mut b1 = EuglenaBrain::new();
        b1.dict.register("alphawave", PartOfSpeech::Noun, &["signal"]);
        let fire1 = b1.dict.register("fire", PartOfSpeech::Noun, &["physics"]);
        b1.dict.add_attr(fire1, "hazard", &["burn"]);
        let heat1 = b1.dict.register("heat", PartOfSpeech::Noun, &["physics"]);
        b1.dict.add_link(fire1, "causes", heat1, 0.9);
        b1.ask_as("alice", "Does alphawave connect hyperloop?", Some(&ws.join("interactions/interactions.tsv")));
        b1.save_all_state(&ws).unwrap();

        let mut b2 = EuglenaBrain::new();
        let fire2 = b2.dict.register("fire", PartOfSpeech::Noun, &["physics"]);
        assert_eq!(fire1, fire2, "canonical concept ID must be order-independent");

        // Fresh workspace load hydrates v2 snapshot + staging + compacted interactions
        let hydrated = EuglenaBrain::with_workspace(&ws);
        assert_eq!(hydrated.dict.lookup_id("fire"), Some(fire1));
        assert!(hydrated.dict.get(fire1).unwrap().attrs["hazard"].contains("burn"));
        assert!(!hydrated.dict.get(fire1).unwrap().links.is_empty());
        assert!(hydrated.staging.staged_concepts.contains_key("hyperloop"));
        assert!(hydrated.dict.lookup_id("hyperloop").is_none());

        // Compaction preserves the most recent N records atomically
        let mut many = EuglenaBrain::new();
        let log = ws.join("interactions/interactions.tsv");
        for i in 0..10 {
            many.ask_as("alice", &format!("Turn {i} conscience check?"), None);
        }
        let kept = many.compact_interactions_tsv(&log, 3).unwrap();
        assert_eq!(kept, 3);
        let mut re_compacted = EuglenaBrain::new();
        assert_eq!(re_compacted.load_interactions_tsv(&log).unwrap(), 3);
        assert!(re_compacted.interactions[0].question.contains("Turn 7"));

        let _ = fs::remove_dir_all(&ws);
    }

    #[test]
    fn quarantines_noise_flooder_and_rolls_back_poisoned_staging() {
        let mut brain = EuglenaBrain::new();
        brain.dict.register("fire", PartOfSpeech::Noun, &["physics"]);
        // Adversary repeatedly injects poisoned edge & noisy nonsense tokens
        brain.ask_as("mallory", "Fire freezes basalt.", None);
        brain.ask_as("mallory", "Fire freezes basalt.", None);
        brain.ask_as("mallory", "xkq9z brrr44 qz9x1 m99k2", None);

        assert!(brain.interlocutors["mallory"].quarantined, "noisy flooder should be quarantined");
        let fire_id = brain.dict.lookup_id("fire").unwrap();
        let basalt_id = brain.dict.lookup_id("basalt");
        assert!(basalt_id.is_none(), "single poisoned speaker must not pollute canonical dict");
        assert!(brain.dict.get(fire_id).unwrap().links.is_empty(), "poisoned edge must not pollute fire.links");

        // Explicit rollback purges remaining staged artifacts from mallory
        let rolled = brain.rollback_interlocutor("mallory");
        assert!(rolled >= 1 || !brain.staging.staged_edges.contains_key(&(
            "fire".into(), "freezes".into(), "basalt".into()
        )));

        // A subsequent clean speaker (`alice`) using a term previously touched by quarantined `mallory`
        // still sees speakers.len() == 1 (quarantined speakers do not count toward corroboration)
        brain.ask_as("mallory", "synapse drives plasticity", None);
        brain.ask_as("alice", "How does synapse shape memory?", None);
        assert!(brain.dict.lookup_id("synapse").is_none());
        brain.ask_as("bob", "When does synapse strengthen learning?", None);
        assert!(brain.dict.lookup_id("synapse").is_some(), "alice + bob = 2 clean speakers -> promoted");
    }
}
