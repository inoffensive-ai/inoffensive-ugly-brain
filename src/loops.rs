//! Closed-loop cognition (`loops.rs`): efference prediction error, volition & drive arbitration,
//! SHA-256 deduplicated ingestion, coarse-to-fine retrieval with termination budgets, sleep
//! consolidation, crash-safe atomic persistence, and dual-topology graph export.

use crate::lexicon::{
    canonical_concept_id, canonical_id, extract_code_spans_in_context, extract_ident_tokens,
    extract_inline_attrs, infer_pos_fallback, is_query_boilerplate, is_stopword, lex_words,
    noise_probability_in_context, normalize_surface, split_clauses, ActorProfile, AdnRules,
    CodeSpan, EncodedClause, EncodedToken, FileInterpreter, FileMimeTool, PartOfSpeech,
    StagingMemory, SurfaceCodec, ToolRegistry,
};
use crate::math_core::{
    binary_checksum64, canonical_domain_id, ActorId, AffectPAD, ConceptId, DomainId,
    DomainNoiseContext, DomainProfile, DriveArbitrator, DriveMode, HybridStateVector,
    InteractionMode, InteroceptiveState, InvertedConceptIndex, KnowledgeManifold, NumericConcept,
    PosSimplex, PredictiveObserver, ProvenanceTag, ReasoningChain, RegimeCode, RelationId,
    RoundRobinRing, SearchBudget, SelfAgencyModel, StopReason, TemperamentAndMorals, Vec64, DIMS,
    GENERAL_DOMAIN_NAME,
};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

pub const GROUND_CANONICAL: f32 = 1.0;
pub const GROUND_COMPOSED: f32 = 0.85;
pub const GROUND_INFERRED: f32 = 0.55;
pub const GROUND_NOISE: f32 = 0.05;

static ATOMIC_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

pub fn now_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis()
}

pub fn sanitize_tsv_field(s: &str) -> String {
    s.replace(['\t', '\n', '\r'], " ")
}

/// Crash-safe file replacement: sibling temp file -> `fsync` -> `fs::rename` -> parent dir `fsync`.
pub fn atomic_write(path: &Path, data: &[u8]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("create_dir_all {}: {e}", parent.display()))?;
        }
    }
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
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
        f.write_all(data)
            .map_err(|e| format!("write tmp {}: {e}", tmp.display()))?;
        f.sync_all()
            .map_err(|e| format!("sync tmp {}: {e}", tmp.display()))?;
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

pub fn append_line_sync(path: &Path, header: Option<&str>, line: &str) -> Result<(), String> {
    if let Some(p) = path.parent() {
        if !p.as_os_str().is_empty() {
            fs::create_dir_all(p).map_err(|e| format!("create_dir_all {}: {e}", p.display()))?;
        }
    }
    let needs_header = !path.exists() || fs::metadata(path).map(|m| m.len() == 0).unwrap_or(true);
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| format!("open {}: {e}", path.display()))?;
    if needs_header {
        if let Some(h) = header {
            writeln!(file, "{h}").map_err(|e| e.to_string())?;
        }
    }
    writeln!(file, "{line}").map_err(|e| e.to_string())?;
    file.sync_data().map_err(|e| e.to_string())
}

pub fn export_tsv_to_sqlite(db_path: &Path, sql_script: &str) -> Result<(), String> {
    if let Some(parent) = db_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("create_dir_all {}: {e}", parent.display()))?;
        }
    }
    let mut child = std::process::Command::new("sqlite3")
        .arg(db_path)
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .map_err(|e| format!("spawn sqlite3: {e}"))?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(sql_script.as_bytes()).map_err(|e| e.to_string())?;
    }
    let out = child.wait_with_output().map_err(|e| e.to_string())?;
    if !out.status.success() {
        return Err(format!("sqlite3 failed: {}", String::from_utf8_lossy(&out.stderr).trim()));
    }
    Ok(())
}

/// Pure-Rust SHA-256 digest used for file arrival deduplication.
pub fn sha256_hex(data: &[u8]) -> String {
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
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        s[0] = s[0].wrapping_add(a);
        s[1] = s[1].wrapping_add(b);
        s[2] = s[2].wrapping_add(c);
        s[3] = s[3].wrapping_add(d);
        s[4] = s[4].wrapping_add(e);
        s[5] = s[5].wrapping_add(f);
        s[6] = s[6].wrapping_add(g);
        s[7] = s[7].wrapping_add(h);
    }
    let mut hex = String::with_capacity(64);
    for v in s {
        hex.push_str(&format!("{v:08x}"));
    }
    hex
}

// ---------------------------------------------------------------------------
// Thought Codes, File State, Interactions & Structured Graph Serializer
// ---------------------------------------------------------------------------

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
    pub const POWER_THROTTLED: u16 = 20;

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
            POWER_THROTTLED => "power_throttled",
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

pub const SCHEMA_FLAG_HAS_CLAUSES: u32 = 1 << 0;
pub const SCHEMA_FLAG_HAS_EDGES: u32 = 1 << 1;
pub const SCHEMA_FLAG_HAS_DELTAS: u32 = 1 << 2;
pub const SCHEMA_FLAG_HAS_INLINE_ATTRS: u32 = 1 << 3;
pub const SCHEMA_FLAG_HAS_NOISE_QUARANTINE: u32 = 1 << 4;
pub const SCHEMA_FLAG_STRUCTURED: u32 = 1 << 5;
pub const SCHEMA_FLAG_TOOL_RESOLVED: u32 = 1 << 6;

#[derive(Debug, Clone)]
pub struct FileKnowledge {
    pub file_id: u64,
    pub path: String,
    pub interpreter: FileInterpreter,
    pub schema_flags: u32,
    pub domain_id: DomainId,
    pub domain_confidence: f32,
    pub latest_sha256: String,
    pub clause_seqs: Vec<Vec<ConceptId>>,
    pub encoded_clauses: Vec<EncodedClause>,
    pub code_spans: Vec<CodeSpan>,
    pub blob: HybridStateVector,
    pub edges_weight: BTreeMap<(ConceptId, RelationId, ConceptId), f32>,
    pub deltas: Vec<FileDelta>,
    pub surprise: f32,
    pub efficiency: f32,
}

impl FileKnowledge {
    pub fn compute_schema_flags(
        interpreter: &FileInterpreter,
        clause_seqs: &[Vec<ConceptId>],
        encoded_clauses: &[EncodedClause],
        edges_weight: &BTreeMap<(ConceptId, RelationId, ConceptId), f32>,
        deltas: &[FileDelta],
    ) -> u32 {
        let mut flags = 0u32;
        if !clause_seqs.is_empty() { flags |= SCHEMA_FLAG_HAS_CLAUSES; }
        if !edges_weight.is_empty() { flags |= SCHEMA_FLAG_HAS_EDGES; }
        if !deltas.is_empty() { flags |= SCHEMA_FLAG_HAS_DELTAS; }
        if encoded_clauses.iter().any(|c| !c.inline_attrs.is_empty()) { flags |= SCHEMA_FLAG_HAS_INLINE_ATTRS; }
        if encoded_clauses.iter().any(|c| c.tokens.iter().any(|t| t.noise_score >= 0.50)) { flags |= SCHEMA_FLAG_HAS_NOISE_QUARANTINE; }
        if matches!(interpreter, FileInterpreter::KnownStructured { .. }) { flags |= SCHEMA_FLAG_STRUCTURED; }
        if matches!(interpreter, FileInterpreter::DetectedViaFileTool { .. } | FileInterpreter::ResolvedViaWorkspaceTool { .. }) {
            flags |= SCHEMA_FLAG_TOOL_RESOLVED;
        }
        flags
    }
}

#[derive(Debug, Clone, PartialEq)]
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
    pub domain_id: DomainId,
    pub question: String,
    pub answer: String,
    pub concept_ids: Vec<ConceptId>,
    pub query_blob: HybridStateVector,
    pub score: f32,
    pub confidence: f32,
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

#[derive(Debug, Clone)]
pub struct StructuredGraphFiles {
    pub nodes_tsv: String,
    pub edges_tsv: String,
    pub attributes_tsv: String,
    pub deltas_tsv: String,
    pub file_subgraphs_tsv: String,
    pub graph_json: String,
    pub graph_dot: String,
}

impl StructuredGraphFiles {
    pub fn render(
        manifold: &KnowledgeManifold,
        staging: &StagingMemory,
        files: &BTreeMap<u64, FileKnowledge>,
        codec: &SurfaceCodec,
    ) -> Self {
        let mut nodes_tsv = String::from(
            "# FORMAT euglena_graph_nodes v1\n# NODE\tid\tsurface\tpos\tprovenance\tgrounding\tconfidence\tfrequency\tvec_l2\tlast_ts_ms\n",
        );
        let mut attributes_tsv = String::from(
            "# FORMAT euglena_graph_attributes v1\n# ATTR\tconcept_id\tsurface\tkey_id\tkey\tval_id\tval\n",
        );
        let mut json_nodes = Vec::new();
        for (&id, c) in &manifold.concepts {
            let surf = codec.decode(id).unwrap_or("?");
            let pos = format!("{:?}", PartOfSpeech::from_index(c.pos.argmax()));
            let prov = c.provenance.as_str();
            let vec_l2 = c.vec.l2_norm();
            nodes_tsv.push_str(&format!(
                "NODE\t{id}\t{}\t{pos}\t{prov}\t{:.2}\t{:.2}\t{}\t{vec_l2:.3}\t{}\n",
                sanitize_tsv_field(surf),
                c.grounding,
                c.confidence,
                c.frequency,
                c.last_ts_ms
            ));
            let mut json_attrs_kv = Vec::new();
            for (&rel_id, val_ids) in &c.attrs {
                let key_s = codec.decode(rel_id).unwrap_or("attr");
                let mut json_vals = Vec::new();
                for &vid in val_ids {
                    let val_s = codec.decode(vid).unwrap_or("?");
                    attributes_tsv.push_str(&format!(
                        "ATTR\t{id}\t{}\t{rel_id}\t{}\t{vid}\t{}\n",
                        sanitize_tsv_field(surf),
                        sanitize_tsv_field(key_s),
                        sanitize_tsv_field(val_s),
                    ));
                    json_vals.push(json_escape(val_s));
                }
                json_attrs_kv.push(format!("{}:[{}]", json_escape(key_s), json_vals.join(",")));
            }
            json_nodes.push(format!(
                "{{\"id\":\"{id}\",\"surface\":{},\"pos\":{},\"provenance\":{},\"grounding\":{:.2},\"confidence\":{:.2},\"frequency\":{},\"attrs\":{{{}}}}}",
                json_escape(surf),
                json_escape(&pos),
                json_escape(prov),
                c.grounding,
                c.confidence,
                c.frequency,
                json_attrs_kv.join(",")
            ));
        }

        let mut edges_tsv = String::from(
            "# FORMAT euglena_graph_edges v1\n# EDGE\tsrc_id\tsrc\trel_id\trel\tdst_id\tdst\ttopology\tweight\tconfidence\treinforcement\tgrounding\tplausibility\tlast_ts_ms\n",
        );
        let mut dot = String::from("digraph euglena {\n  rankdir=LR;\n  node [shape=box, style=rounded];\n");
        let mut json_edges = Vec::new();

        for (&(s, r, d), e) in &manifold.edges {
            let ss = codec.decode(s).unwrap_or("?");
            let rs = codec.decode(r).unwrap_or("rel");
            let ds = codec.decode(d).unwrap_or("?");
            let topo = manifold.classify_relation(r).as_str();
            let pl = manifold.transe_plausibility(s, r, d);
            edges_tsv.push_str(&format!(
                "EDGE\t{s}\t{}\t{r}\t{}\t{d}\t{}\t{topo}\t{:.3}\t{:.2}\t{}\t{:.2}\t{pl:.3}\t{}\n",
                sanitize_tsv_field(ss),
                sanitize_tsv_field(rs),
                sanitize_tsv_field(ds),
                e.weight,
                e.confidence,
                e.reinforcement,
                e.grounding,
                e.last_ts_ms
            ));
            let color = match topo {
                "taxonomic" => "blue",
                "causal" => "crimson",
                "morphological" => "darkgreen",
                _ => "gray40",
            };
            dot.push_str(&format!(
                "  \"n_{s}\" [label={}];\n  \"n_{d}\" [label={}];\n  \"n_{s}\" -> \"n_{d}\" [label={}, color={color}];\n",
                json_escape(ss),
                json_escape(ds),
                json_escape(&format!("{rs} ({:.2})", e.weight)),
            ));
            json_edges.push(format!(
                "{{\"src_id\":\"{s}\",\"src\":{},\"rel_id\":\"{r}\",\"rel\":{},\"dst_id\":\"{d}\",\"dst\":{},\"topology\":{},\"weight\":{:.3},\"confidence\":{:.2},\"reinforcement\":{},\"grounding\":{:.2},\"plausibility\":{pl:.3}}}",
                json_escape(ss),
                json_escape(rs),
                json_escape(ds),
                json_escape(topo),
                e.weight,
                e.confidence,
                e.reinforcement,
                e.grounding
            ));
        }
        dot.push_str("}\n");

        let mut json_staged = Vec::new();
        for se in staging.edges.values() {
            let ss = codec.decode(se.src).unwrap_or("?");
            let rs = codec.decode(se.rel).unwrap_or("rel");
            let ds = codec.decode(se.dst).unwrap_or("?");
            let sp: Vec<&str> = se.speakers.iter().filter_map(|id| codec.decode(*id)).collect();
            json_staged.push(format!(
                "{{\"src\":{},\"rel\":{},\"dst\":{},\"mentions\":{},\"promoted\":{},\"speakers\":{}}}",
                json_escape(ss),
                json_escape(rs),
                json_escape(ds),
                se.mentions,
                se.promoted,
                json_escape(&sp.join(","))
            ));
        }

        let mut file_subgraphs_tsv = String::from(
            "# FORMAT euglena_file_subgraphs v1\n# FILE_EDGE\tfile_path\tsrc_id\tsrc\trel\tdst_id\tdst\tweight\tplausibility\n# DELTA_EDGE\tfile_path\trev\top\tsrc\trel\tdst\n",
        );
        let mut deltas_tsv = String::from(
            "# FORMAT euglena_graph_deltas v1\n# FILE_DELTA\tfile_path\trev\tts_ms\tsha256\tadded_clauses\tremoved_clauses\tadded_edges\tremoved_edges\tdelta_concepts\n",
        );
        let mut json_fgraphs = Vec::new();
        for fk in files.values() {
            let mut f_edges_json = Vec::new();
            for (&(s, r, d), &w) in &fk.edges_weight {
                let ss = codec.decode(s).unwrap_or("?");
                let rs = codec.decode(r).unwrap_or("rel");
                let ds = codec.decode(d).unwrap_or("?");
                let pl = manifold.transe_plausibility(s, r, d);
                file_subgraphs_tsv.push_str(&format!(
                    "FILE_EDGE\t{}\t{s}\t{}\t{}\t{d}\t{}\t{w:.3}\t{pl:.3}\n",
                    sanitize_tsv_field(&fk.path),
                    sanitize_tsv_field(ss),
                    sanitize_tsv_field(rs),
                    sanitize_tsv_field(ds)
                ));
                f_edges_json.push(format!(
                    "{{\"src\":{},\"rel\":{},\"dst\":{},\"weight\":{w:.3},\"plausibility\":{pl:.3}}}",
                    json_escape(ss),
                    json_escape(rs),
                    json_escape(ds)
                ));
            }
            let mut f_deltas_json = Vec::new();
            for delta in &fk.deltas {
                let added_dec: Vec<String> = delta.added_clauses.iter().map(|seq| codec.decode_clause(seq)).collect();
                let removed_dec: Vec<String> = delta.removed_clauses.iter().map(|seq| codec.decode_clause(seq)).collect();
                deltas_tsv.push_str(&format!(
                    "FILE_DELTA\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n",
                    sanitize_tsv_field(&fk.path),
                    delta.revision,
                    delta.ts_ms,
                    sanitize_tsv_field(&delta.sha256),
                    sanitize_tsv_field(&added_dec.join(" | ")),
                    sanitize_tsv_field(&removed_dec.join(" | ")),
                    delta.added_edges.len(),
                    delta.removed_edges.len(),
                    delta.vector_delta.len(),
                ));
                let add_j: Vec<String> = added_dec.iter().map(|s| json_escape(s)).collect();
                let rem_j: Vec<String> = removed_dec.iter().map(|s| json_escape(s)).collect();
                f_deltas_json.push(format!(
                    "{{\"rev\":{},\"ts_ms\":{},\"sha256\":{},\"added_clauses\":[{}],\"removed_clauses\":[{}],\"added_edges\":{},\"removed_edges\":{},\"delta_concepts\":{}}}",
                    delta.revision,
                    delta.ts_ms,
                    json_escape(&delta.sha256),
                    add_j.join(","),
                    rem_j.join(","),
                    delta.added_edges.len(),
                    delta.removed_edges.len(),
                    delta.vector_delta.len(),
                ));
                for &(s, r, d) in &delta.added_edges {
                    file_subgraphs_tsv.push_str(&format!(
                        "DELTA_EDGE\t{}\t{}\tADD\t{}\t{}\t{}\n",
                        sanitize_tsv_field(&fk.path),
                        delta.revision,
                        sanitize_tsv_field(codec.decode(s).unwrap_or("?")),
                        sanitize_tsv_field(codec.decode(r).unwrap_or("rel")),
                        sanitize_tsv_field(codec.decode(d).unwrap_or("?")),
                    ));
                }
                for &(s, r, d) in &delta.removed_edges {
                    file_subgraphs_tsv.push_str(&format!(
                        "DELTA_EDGE\t{}\t{}\tDEL\t{}\t{}\t{}\n",
                        sanitize_tsv_field(&fk.path),
                        delta.revision,
                        sanitize_tsv_field(codec.decode(s).unwrap_or("?")),
                        sanitize_tsv_field(codec.decode(r).unwrap_or("rel")),
                        sanitize_tsv_field(codec.decode(d).unwrap_or("?")),
                    ));
                }
            }
            json_fgraphs.push(format!(
                "{{\"file\":{},\"revisions\":{},\"edges\":[{}],\"deltas\":[{}]}}",
                json_escape(&fk.path),
                fk.deltas.len(),
                f_edges_json.join(","),
                f_deltas_json.join(",")
            ));
        }

        let mut json_couplings = Vec::new();
        for cp in manifold.couplings.values() {
            let ss = codec.decode(cp.src).unwrap_or("?");
            let ds = codec.decode(cp.dst).unwrap_or("?");
            json_couplings.push(format!(
                "{{\"src\":{},\"dst\":{},\"mode\":{},\"gain\":{:.2},\"expected_return\":{:.2}}}",
                json_escape(ss),
                json_escape(ds),
                json_escape(cp.mode.as_str()),
                cp.gain,
                cp.expected_return
            ));
        }

        let fgraphs_seg = if json_fgraphs.is_empty() {
            String::new()
        } else {
            format!(",\n  \"file_subgraphs\": [{}]", json_fgraphs.join(","))
        };
        let graph_json = format!(
            "{{\n  \"format\": \"euglena_graph_v1\",\n  \"node_count\": {},\n  \"edge_count\": {},\n  \"coupling_count\": {},\n  \"nodes\": [{}],\n  \"edges\": [{}],\n  \"couplings\": [{}],\n  \"staged_edges\": [{}]{}\n}}\n",
            manifold.concepts.len(),
            manifold.edges.len(),
            manifold.couplings.len(),
            json_nodes.join(","),
            json_edges.join(","),
            json_couplings.join(","),
            json_staged.join(","),
            fgraphs_seg
        );

        Self {
            nodes_tsv,
            edges_tsv,
            attributes_tsv,
            deltas_tsv,
            file_subgraphs_tsv,
            graph_json,
            graph_dot: dot,
        }
    }

    /// Fix `subgraphs`: when `files` is non-empty every file with clauses/edges is serialized cleanly.
    pub fn write_atomic(&self, workspace_root: &Path) -> Result<(), String> {
        let gdir = workspace_root.join("innerworld").join("graphs");
        atomic_write(&gdir.join("nodes.tsv"), self.nodes_tsv.as_bytes())?;
        atomic_write(&gdir.join("edges.tsv"), self.edges_tsv.as_bytes())?;
        atomic_write(&gdir.join("attributes.tsv"), self.attributes_tsv.as_bytes())?;
        atomic_write(&gdir.join("deltas.tsv"), self.deltas_tsv.as_bytes())?;
        atomic_write(&gdir.join("file_subgraphs.tsv"), self.file_subgraphs_tsv.as_bytes())?;
        atomic_write(&gdir.join("graph.json"), self.graph_json.as_bytes())?;
        atomic_write(&gdir.join("graph.dot"), self.graph_dot.as_bytes())
    }
}

/// Deterministic recursive hash of read-only boot prior directories (`adn/`, `outsideworld/`).
pub fn priors_digest(workspace_root: &Path) -> u64 {
    fn hash_dir(dir: &Path, acc: &mut u64) {
        let Ok(rd) = fs::read_dir(dir) else { return; };
        let mut paths: Vec<std::path::PathBuf> = rd.flatten().map(|e| e.path()).collect();
        paths.sort();
        for p in paths {
            if p.is_dir() {
                hash_dir(&p, acc);
            } else if let Ok(bytes) = fs::read(&p) {
                *acc ^= binary_checksum64(p.to_string_lossy().as_bytes());
                *acc = acc.wrapping_mul(0x0100_0000_01b3);
                *acc ^= binary_checksum64(&bytes);
                *acc = acc.wrapping_mul(0x0100_0000_01b3);
            }
        }
    }
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    hash_dir(&workspace_root.join("adn"), &mut h);
    hash_dir(&workspace_root.join("outsideworld"), &mut h);
    h
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InvariantReport {
    pub anchor_immutable: bool,
    pub all_bounded: bool,
    pub veto_sound: bool,
    pub violations: usize,
}

/// Primary atomic binary snapshot bundle (`innerworld/snapshot/` + `innerworld/rings/`).
#[derive(Debug, Clone)]
pub struct NumericSnapshotBundle {
    pub epoch: u64,
    pub concepts_bin: Vec<u8>,
    pub centroids_bin: Vec<u8>,
    pub csr_graph_bin: Vec<u8>,
    pub attrs_bin: Vec<u8>,
    pub files_clauses_bin: Vec<u8>,
    pub staging_bin: Vec<u8>,
    pub telemetry_ring_bin: Vec<u8>,
    pub state_ring_bin: Vec<u8>,
    pub vector_delta_ring_bin: Vec<u8>,
    pub audit_scalar_ring_bin: Vec<u8>,
}

impl NumericSnapshotBundle {
    pub fn write_atomic(&self, workspace_root: &Path) -> Result<(), String> {
        let sdir = workspace_root.join("innerworld").join("snapshot");
        let rdir = workspace_root.join("innerworld").join("rings");
        atomic_write(&sdir.join("concepts.f32.bin"), &self.concepts_bin)?;
        atomic_write(&sdir.join("centroids.f32.bin"), &self.centroids_bin)?;
        atomic_write(&sdir.join("csr_graph.bin"), &self.csr_graph_bin)?;
        atomic_write(&sdir.join("attrs.bin"), &self.attrs_bin)?;
        atomic_write(&sdir.join("files_clauses.bin"), &self.files_clauses_bin)?;
        atomic_write(&sdir.join("staging.bin"), &self.staging_bin)?;
        atomic_write(&rdir.join("telemetry_ring.bin"), &self.telemetry_ring_bin)?;
        atomic_write(&rdir.join("state_ring.bin"), &self.state_ring_bin)?;
        atomic_write(&rdir.join("vector_delta_ring.bin"), &self.vector_delta_ring_bin)?;
        atomic_write(&rdir.join("audit_scalar_ring.bin"), &self.audit_scalar_ring_bin)
    }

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
    /// Opt-in debug export writing human-readable TSVs + graphs/ explicitly when requested.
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

// ---------------------------------------------------------------------------
// Closed-Loop Brain
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct WordNetEntry {
    pub lemma: String,
    pub pos: PartOfSpeech,
    pub hypernym: String,
    pub synonyms: Vec<String>,
    pub gloss: String,
}

/// Zero-bloat binary dictionary reader (`WNDX` v1) over all WordNet lemmas & inflections.
#[derive(Debug, Clone)]
pub struct WordNetStore {
    pub path: PathBuf,
    pub entry_count: u32,
}

impl WordNetStore {
    pub fn open(path: &Path) -> Result<Self, String> {
        let mut f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let mut hdr = [0u8; 12];
        f.read_exact(&mut hdr).map_err(|e| format!("hdr {}: {e}", path.display()))?;
        if &hdr[0..4] != b"WNDX" {
            return Err("invalid WNDX magic".into());
        }
        let ver = u32::from_le_bytes(hdr[4..8].try_into().map_err(|_| "ver")?);
        if ver != 1 {
            return Err(format!("unsupported WNDX version {ver}"));
        }
        let entry_count = u32::from_le_bytes(hdr[8..12].try_into().map_err(|_| "cnt")?);
        Ok(Self {
            path: path.to_path_buf(),
            entry_count,
        })
    }

    fn read_slot(f: &mut File, idx: u32) -> Result<(u64, u32, u16, u8), ()> {
        f.seek(SeekFrom::Start(12 + (idx as u64) * 16)).map_err(|_| ())?;
        let mut buf = [0u8; 16];
        f.read_exact(&mut buf).map_err(|_| ())?;
        let h = u64::from_le_bytes(buf[0..8].try_into().map_err(|_| ())?);
        let off = u32::from_le_bytes(buf[8..12].try_into().map_err(|_| ())?);
        let rlen = u16::from_le_bytes(buf[12..14].try_into().map_err(|_| ())?);
        let pcode = buf[14];
        Ok((h, off, rlen, pcode))
    }

    fn read_payload(f: &mut File, off: u32, rlen: u16, pcode: u8) -> Option<WordNetEntry> {
        f.seek(SeekFrom::Start(off as u64)).ok()?;
        let mut buf = vec![0u8; rlen as usize];
        f.read_exact(&mut buf).ok()?;
        let text = String::from_utf8(buf).ok()?;
        let mut cols = text.splitn(5, '\t');
        let lemma = cols.next()?.to_string();
        let pos_str = cols.next()?;
        let hypernym = cols.next().unwrap_or("").to_string();
        let syns_csv = cols.next().unwrap_or("");
        let gloss = cols.next().unwrap_or("").to_string();
        let pos = match PartOfSpeech::from_str(pos_str) {
            PartOfSpeech::Unknown => match pcode {
                0 => PartOfSpeech::Noun,
                1 => PartOfSpeech::Verb,
                2 => PartOfSpeech::Adjective,
                3 => PartOfSpeech::Adverb,
                _ => PartOfSpeech::Noun,
            },
            p => p,
        };
        let synonyms = syns_csv
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .collect();
        Some(WordNetEntry { lemma, pos, hypernym, synonyms, gloss })
    }

    pub fn lookup(&self, surface: &str) -> Option<WordNetEntry> {
        if self.entry_count == 0 {
            return None;
        }
        let norm = normalize_surface(surface);
        if norm.is_empty() {
            return None;
        }
        let target_h = canonical_id(b"wn:", &norm);
        let mut f = File::open(&self.path).ok()?;

        // Lower-bound binary search over 16-byte hash slots
        let mut lo = 0u32;
        let mut hi = self.entry_count;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let (h, _, _, _) = Self::read_slot(&mut f, mid).ok()?;
            if h < target_h {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        let mut matches = Vec::new();
        let mut cur = lo;
        while cur < self.entry_count && matches.len() < 4 {
            let (h, off, rlen, pcode) = Self::read_slot(&mut f, cur).ok()?;
            if h != target_h {
                break;
            }
            if let Some(entry) = Self::read_payload(&mut f, off, rlen, pcode) {
                matches.push(entry);
            }
            cur += 1;
        }
        if matches.is_empty() {
            return None;
        }
        if let Some(exact) = matches.iter().find(|e| e.lemma == norm) {
            return Some(exact.clone());
        }
        // Single matching 64-bit hash resolves `.exc` inflections (`mice` -> `mouse`) deterministically
        if matches.len() == 1 {
            return matches.into_iter().next();
        }
        None
    }
}

#[derive(Debug, Clone, Default)]
pub struct ReflectionReport {
    pub epoch: u64,
    pub replayed_queries: usize,
    pub ranking_mismatches: usize,
    pub conflict_pairs: usize,
    pub pruned_dream_edges: usize,
    pub delta_l2: f32,
    pub insights: usize,
}

#[derive(Debug, Clone)]
pub struct ExpertSummary {
    pub file_id: u64,
    pub domain_id: DomainId,
    pub weight: f32,
    pub hub_concepts: Vec<ConceptId>,
    pub top_concepts: Vec<(ConceptId, f32)>,
    pub rel_signature: BTreeSet<RelationId>,
    pub top_relations: Vec<RelationId>,
    pub topologies: BTreeSet<crate::math_core::RelTopology>,
    pub surprise: f32,
    pub efficiency: f32,
    pub max_share: f32,
}

#[derive(Debug, Clone)]
pub struct InterExpertBridge {
    pub src_file: u64,
    pub dst_file: u64,
    pub shared_concept: ConceptId,
    pub idf: f32,
    pub weight: f32,
    pub jaccard_overlap: f32,
    pub conflict_count: usize,
}

#[derive(Debug, Clone)]
pub struct ExpertConflict {
    pub src: ConceptId,
    pub rel: RelationId,
    pub file_a: u64,
    pub dst_a: ConceptId,
    pub file_b: u64,
    pub dst_b: ConceptId,
}

/// Hierarchical L0/L1/L2 router + IDF/Reduce tables compiled on fade-to-sleep (`state_epoch`-guarded).
#[derive(Debug, Clone, Default)]
pub struct SleepRouterIndex {
    pub epoch: u64,
    pub doc_count: usize,
    pub idf: BTreeMap<ConceptId, f32>,
    pub l0_topology_docs: BTreeMap<crate::math_core::RelTopology, Vec<u64>>,
    pub l0_domain_docs: BTreeMap<DomainId, Vec<u64>>,
    pub l1_clusters: BTreeMap<ConceptId, Vec<(u64, f32)>>,
    pub expert_meta: BTreeMap<u64, ExpertSummary>,
    pub bridges: Vec<InterExpertBridge>,
    pub conflicts: Vec<ExpertConflict>,
}

impl SleepRouterIndex {
    /// Compile L0 topology/domain buckets, `(fid, weight)` sorted `l1_clusters`, L2 expert weights,
    /// `(src, rel)` indexed conflicts, and Jaccard inter-expert bridges.
    pub fn build(
        epoch: u64,
        files: &BTreeMap<u64, FileKnowledge>,
        edges_by_file_hubs: &BTreeMap<u64, Vec<ConceptId>>,
        manifold: &KnowledgeManifold,
    ) -> Self {
        let doc_count = files.len();
        if doc_count == 0 {
            return Self {
                epoch,
                ..Default::default()
            };
        }

        let mut df: BTreeMap<ConceptId, usize> = BTreeMap::new();
        for fk in files.values() {
            for &cid in fk.blob.sparse.keys() {
                *df.entry(cid).or_insert(0) += 1;
            }
        }
        let n_docs = doc_count as f32;
        let mut idf = BTreeMap::new();
        for (&cid, &d) in &df {
            let d_f = d as f32;
            let val = (1.0 + ((n_docs - d_f + 0.5) / (d_f + 0.5)).max(0.01)).ln().clamp(0.25, 4.0);
            idf.insert(cid, val);
        }

        let max_share = if doc_count > 1 { 0.80 } else { 1.0 };
        let mut l0_topology_docs: BTreeMap<crate::math_core::RelTopology, Vec<u64>> = BTreeMap::new();
        let mut l0_domain_docs: BTreeMap<DomainId, Vec<u64>> = BTreeMap::new();
        let mut l1_clusters: BTreeMap<ConceptId, Vec<(u64, f32)>> = BTreeMap::new();
        let mut expert_meta = BTreeMap::new();

        for (&fid, fk) in files {
            if fk.domain_id != 0 {
                l0_domain_docs.entry(fk.domain_id).or_default().push(fid);
            }
            let mut ranked: Vec<(ConceptId, f32)> = fk
                .blob
                .sparse
                .iter()
                .map(|(&cid, &w)| (cid, w.abs() * idf.get(&cid).copied().unwrap_or(0.5)))
                .collect();
            ranked.sort_by(|a, b| {
                b.1.partial_cmp(&a.1)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.0.cmp(&b.0))
            });

            let mut hubs: Vec<ConceptId> = edges_by_file_hubs
                .get(&fid)
                .cloned()
                .unwrap_or_default();
            for &(cid, _) in ranked.iter().take(4) {
                if !hubs.contains(&cid) {
                    hubs.push(cid);
                }
            }
            hubs.truncate(6);

            let mass: f32 = ranked.iter().take(8).map(|(_, s)| *s).sum();
            let weight = (mass / 4.0).clamp(0.05, 1.0);

            // L1 cluster insertion weighted by expert quality (up to 64 high-IDF domain hubs for large books)
            let mut l1_added = 0usize;
            for &hub_cid in &hubs {
                let c_idf = idf.get(&hub_cid).copied().unwrap_or(0.0);
                let c_w = fk.blob.sparse.get(&hub_cid).copied().unwrap_or(0.0).abs();
                if c_idf >= 0.35 && c_w * c_idf > 0.01 {
                    l1_clusters.entry(hub_cid).or_default().push((fid, weight));
                    l1_added += 1;
                }
            }
            let l1_cap = (ranked.len() / 12).clamp(12, 128);
            for &(cid, score) in ranked.iter().take(l1_cap) {
                let c_idf = idf.get(&cid).copied().unwrap_or(0.0);
                if c_idf >= 0.45 && score > 0.01 && !hubs.contains(&cid) {
                    l1_clusters.entry(cid).or_default().push((fid, weight * 0.90));
                    l1_added += 1;
                }
            }
            if l1_added == 0 {
                if let Some(&(top_cid, top_s)) = ranked.first() {
                    if top_s > 0.01 {
                        l1_clusters.entry(top_cid).or_default().push((fid, weight));
                    }
                }
            }

            let mut rel_counts: BTreeMap<RelationId, usize> = BTreeMap::new();
            let mut rel_signature = BTreeSet::new();
            let mut topologies = BTreeSet::new();
            for &(_, rel, _) in fk.edges_weight.keys() {
                *rel_counts.entry(rel).or_insert(0) += 1;
                rel_signature.insert(rel);
                let topo = manifold.classify_relation(rel);
                topologies.insert(topo);
                let list = l0_topology_docs.entry(topo).or_default();
                if !list.contains(&fid) {
                    list.push(fid);
                }
            }
            let mut rels: Vec<(RelationId, usize)> = rel_counts.into_iter().collect();
            rels.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let top_relations: Vec<RelationId> = rels.into_iter().take(4).map(|(r, _)| r).collect();

            expert_meta.insert(
                fid,
                ExpertSummary {
                    file_id: fid,
                    domain_id: fk.domain_id,
                    weight,
                    hub_concepts: hubs,
                    top_concepts: ranked.into_iter().take(8).collect(),
                    rel_signature,
                    top_relations,
                    topologies,
                    surprise: fk.surprise,
                    efficiency: fk.efficiency,
                    max_share,
                },
            );
        }

        for members in l1_clusters.values_mut() {
            members.sort_by(|a, b| {
                b.1.partial_cmp(&a.1)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.0.cmp(&b.0))
            });
            members.dedup_by_key(|m| m.0);
        }

        // Indexed O(F * E) conflict detection keyed by (src, rel) instead of O(F^2 * E^2)
        let mut by_sr: BTreeMap<(ConceptId, RelationId), Vec<(u64, ConceptId)>> = BTreeMap::new();
        for (&fid, fk) in files {
            for &(s, r, d) in fk.edges_weight.keys() {
                by_sr.entry((s, r)).or_default().push((fid, d));
            }
        }
        let mut conflicts = Vec::new();
        let mut pair_conflict_counts: BTreeMap<(u64, u64), usize> = BTreeMap::new();
        let mut seen_conflicts: BTreeSet<(ConceptId, RelationId, u64, ConceptId, u64, ConceptId)> = BTreeSet::new();
        for ((src, rel), entries) in by_sr {
            if entries.len() < 2 {
                continue;
            }
            for i in 0..entries.len() {
                let (fa, da) = entries[i];
                for &(fb, db) in &entries[(i + 1)..] {
                    if fa != fb && da != db {
                        let (lo_f, lo_d, hi_f, hi_d) = if fa < fb {
                            (fa, da, fb, db)
                        } else {
                            (fb, db, fa, da)
                        };
                        if seen_conflicts.insert((src, rel, lo_f, lo_d, hi_f, hi_d)) {
                            *pair_conflict_counts.entry((lo_f, hi_f)).or_insert(0) += 1;
                            if conflicts.len() < 64 {
                                conflicts.push(ExpertConflict {
                                    src,
                                    rel,
                                    file_a: lo_f,
                                    dst_a: lo_d,
                                    file_b: hi_f,
                                    dst_b: hi_d,
                                });
                            }
                        }
                    }
                }
            }
        }

        // Cross-expert bridge tracking with Jaccard overlap & conflict counts over non-trivial terms (`idf >= 0.35`)
        let fkeys: Vec<u64> = files.keys().copied().collect();
        let nontrivial: BTreeMap<u64, BTreeSet<ConceptId>> = files
            .iter()
            .map(|(&fid, fk)| {
                let s = fk
                    .blob
                    .sparse
                    .keys()
                    .copied()
                    .filter(|cid| idf.get(cid).copied().unwrap_or(0.0) >= 0.35)
                    .collect();
                (fid, s)
            })
            .collect();

        let mut bridges = Vec::new();
        for i in 0..fkeys.len() {
            let fa_id = fkeys[i];
            let fa = &files[&fa_id];
            let sa = &nontrivial[&fa_id];
            if sa.is_empty() {
                continue;
            }
            for &fb_id in &fkeys[(i + 1)..] {
                let fb = &files[&fb_id];
                let sb = &nontrivial[&fb_id];
                if sb.is_empty() {
                    continue;
                }
                let inter = sa.intersection(sb).count() as f32;
                if inter <= 0.0 {
                    continue;
                }
                let union = sa.union(sb).count() as f32;
                let jaccard_overlap = if union > 0.0 { inter / union } else { 0.0 };

                let mut best_strong: Option<(ConceptId, f32, f32)> = None;
                let mut best_any: Option<(ConceptId, f32, f32)> = None;
                for &cid in sa.intersection(sb) {
                    let wa = fa.blob.sparse.get(&cid).copied().unwrap_or(0.0);
                    let wb = fb.blob.sparse.get(&cid).copied().unwrap_or(0.0);
                    let c_idf = idf.get(&cid).copied().unwrap_or(0.25);
                    let w = wa * wb * c_idf;
                    if best_any.map(|b| w > b.2).unwrap_or(true) {
                        best_any = Some((cid, c_idf, w));
                    }
                    if c_idf >= 0.65 && best_strong.map(|b| w > b.2).unwrap_or(true) {
                        best_strong = Some((cid, c_idf, w));
                    }
                }

                let chosen = best_strong.or_else(|| (jaccard_overlap >= 0.15).then_some(best_any).flatten());
                if let Some((shared_concept, c_idf, weight)) = chosen {
                    let conflict_count = pair_conflict_counts.get(&(fa_id, fb_id)).copied().unwrap_or(0);
                    bridges.push(InterExpertBridge {
                        src_file: fa_id,
                        dst_file: fb_id,
                        shared_concept,
                        idf: c_idf,
                        weight,
                        jaccard_overlap,
                        conflict_count,
                    });
                }
            }
        }
        bridges.sort_by(|a, b| {
            (b.weight + b.jaccard_overlap)
                .partial_cmp(&(a.weight + a.jaccard_overlap))
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.src_file.cmp(&b.src_file))
                .then_with(|| a.dst_file.cmp(&b.dst_file))
        });
        bridges.truncate(64);

        Self {
            epoch,
            doc_count,
            idf,
            l0_topology_docs,
            l0_domain_docs,
            l1_clusters,
            expert_meta,
            bridges,
            conflicts,
        }
    }

    /// Soft L1 -> L2 candidate pre-filter over `l1_clusters` `(fid, weight)` sorted descending.
    pub fn route_soft(&self, query_sparse: &BTreeMap<ConceptId, f32>, top_k: usize) -> Vec<(u64, f32)> {
        if top_k == 0 || query_sparse.is_empty() || self.l1_clusters.is_empty() {
            return Vec::new();
        }
        let mut scores: BTreeMap<u64, f32> = BTreeMap::new();
        for (&cid, &qw) in query_sparse {
            let w_idf = self.idf.get(&cid).copied().unwrap_or(0.5);
            if let Some(members) = self.l1_clusters.get(&cid) {
                for &(fid, ew) in members {
                    *scores.entry(fid).or_insert(0.0) += qw.abs() * w_idf * ew;
                }
            }
        }
        let mut ranked: Vec<(u64, f32)> = scores.into_iter().collect();
        ranked.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        ranked.truncate(top_k);
        let sum: f32 = ranked.iter().map(|(_, s)| s.max(0.0)).sum();
        if sum > 1e-6 {
            for (_, s) in &mut ranked {
                *s = (*s / sum).clamp(0.0, 1.0);
            }
        }
        ranked
    }
}

pub struct ParamecioBrain {
    pub codec: SurfaceCodec,
    pub adn: AdnRules,
    pub manifold: KnowledgeManifold,
    pub index: InvertedConceptIndex,
    pub observer: PredictiveObserver,
    pub agency: SelfAgencyModel,
    pub affect: AffectPAD,
    pub intero: InteroceptiveState,
    pub arbitrator: DriveArbitrator,
    pub last_mode: DriveMode,
    pub regime: RegimeCode,
    pub morals: TemperamentAndMorals,
    pub staging: StagingMemory,
    pub actors: BTreeMap<ActorId, ActorProfile>,
    pub domains: BTreeMap<DomainId, DomainProfile>,
    pub concept_domains: BTreeMap<ConceptId, BTreeSet<DomainId>>,
    pub domain_aliases: BTreeMap<String, DomainId>,
    pub active_domain_ctx: DomainNoiseContext,
    pub target_sentiments: BTreeMap<u64, AffectPAD>,
    pub target_impressions: BTreeMap<u64, ImpressionMetric>,
    pub thoughts: Vec<ThoughtMetric>,
    pub quarantined_noise: BTreeSet<ConceptId>,
    pub tentative_concepts: BTreeSet<ConceptId>,
    pub files: BTreeMap<u64, FileKnowledge>,
    pub path_to_file_id: BTreeMap<String, u64>,
    pub span_postings: BTreeMap<ConceptId, Vec<(u64, usize)>>,
    pub interactions: Vec<InteractionRecord>,
    pub known_rag_exts: BTreeSet<String>,
    pub tools: ToolRegistry,
    pub telemetry_ring: RoundRobinRing<6>,
    pub state_ring: RoundRobinRing<8>,
    pub vector_delta_ring: RoundRobinRing<DIMS>,
    pub audit_scalar_ring: RoundRobinRing<4>,
    pub sleep_router: SleepRouterIndex,
    pub dirty_for_analysis: bool,
    pub state_epoch: u64,
    pub wordnet: Option<WordNetStore>,
    pub write_gate: Arc<Mutex<u64>>,
    pub debug_write_gate: Arc<Mutex<u64>>,
}

/// Backward-compatible alias preserving `EuglenaBrain` callers after upgrade to `ParamecioBrain`.
pub type EuglenaBrain = ParamecioBrain;

impl Default for ParamecioBrain {
    fn default() -> Self {
        Self::new()
    }
}

impl ParamecioBrain {
    pub fn new() -> Self {
        let general = DomainProfile::default();
        let general_id = general.id;
        let mut domains = BTreeMap::new();
        domains.insert(general_id, general);
        let mut domain_aliases = BTreeMap::new();
        domain_aliases.insert(GENERAL_DOMAIN_NAME.to_string(), general_id);

        let mut b = Self {
            codec: SurfaceCodec::new(),
            adn: AdnRules::defaults(),
            manifold: KnowledgeManifold::default(),
            index: InvertedConceptIndex::default(),
            observer: PredictiveObserver::default(),
            agency: SelfAgencyModel::default(),
            affect: AffectPAD::default(),
            intero: InteroceptiveState::default(),
            arbitrator: DriveArbitrator::default(),
            last_mode: DriveMode::ConserveStable,
            regime: RegimeCode::IngestActive,
            morals: TemperamentAndMorals::default(),
            staging: StagingMemory::default(),
            actors: BTreeMap::new(),
            domains,
            concept_domains: BTreeMap::new(),
            domain_aliases,
            active_domain_ctx: DomainNoiseContext::default(),
            target_sentiments: BTreeMap::new(),
            target_impressions: BTreeMap::new(),
            thoughts: Vec::new(),
            quarantined_noise: BTreeSet::new(),
            tentative_concepts: BTreeSet::new(),
            files: BTreeMap::new(),
            path_to_file_id: BTreeMap::new(),
            span_postings: BTreeMap::new(),
            interactions: Vec::new(),
            known_rag_exts: ["txt", "md", "rs", "toml", "json", "csv", "py", "c", "h", "s", "asm", "log"]
                .into_iter()
                .map(str::to_string)
                .collect(),
            tools: ToolRegistry::default(),
            telemetry_ring: RoundRobinRing::new(64),
            state_ring: RoundRobinRing::new(64),
            vector_delta_ring: RoundRobinRing::new(64),
            audit_scalar_ring: RoundRobinRing::new(64),
            sleep_router: SleepRouterIndex::default(),
            dirty_for_analysis: false,
            state_epoch: 1,
            wordnet: None,
            write_gate: Arc::new(Mutex::new(0)),
            debug_write_gate: Arc::new(Mutex::new(0)),
        };
        b.seed_defaults();
        b
    }

    pub fn domain_name(&self, did: DomainId) -> &str {
        self.domains
            .get(&did)
            .map(|d| d.name.as_str())
            .or_else(|| self.codec.decode(did))
            .unwrap_or(GENERAL_DOMAIN_NAME)
    }

    pub fn ensure_domain(&mut self, name: &str, parent_name: Option<&str>) -> DomainId {
        let norm = normalize_surface(name).replace([' ', '-'], "_");
        let norm = if norm.is_empty() { GENERAL_DOMAIN_NAME.to_string() } else { norm };
        let did = canonical_domain_id(&norm);
        self.codec.id_to_surface.entry(did).or_insert_with(|| norm.clone());
        self.domain_aliases.insert(norm.clone(), did);
        let parent_id = parent_name
            .map(normalize_surface)
            .filter(|s| !s.is_empty() && s != "root" && s != &norm)
            .map(|p| canonical_domain_id(&p));
        self.domains.entry(did).or_insert_with(|| DomainProfile {
            id: did,
            name: norm,
            parent_id,
            centroid: Vec64::from_seed(did, 1.0),
            member_concepts: BTreeSet::new(),
            allow_alnum_infix: false,
            allow_short_acronyms: false,
            alnum_tolerance: 0.08,
            consonant_cluster_tolerance: 0.20,
            doc_count: 0,
        });
        did
    }

    fn map_subtag_to_domain(tag: &str) -> Option<&'static str> {
        match tag {
            "computing" | "os" | "firmware" | "security" | "network" | "concurrency"
            | "execution" | "storage" | "digital" | "hardware" | "verification"
            | "toolchain" | "ipc" | "containment" | "isolation" | "recovery" | "access"
            | "integrity" | "deterministic" | "contract" | "performance" | "fifo" | "ring" => {
                Some("systems_computing")
            }
            "math" | "linear_algebra" | "stability" | "spectrum" | "optimization"
            | "direction" | "representation" | "structure" => Some("mathematics_logic"),
            "physics" | "astronomy" | "cosmology" | "mechanics" | "thermodynamics"
            | "quantum" | "optics" | "gravitation" | "relativity" | "inertia" | "motion"
            | "dissipation" | "causality" | "axis" | "wave" | "fusion" | "matter" | "solid" => {
                Some("physics_cosmos")
            }
            "chemistry" | "element" | "molecule" | "bond" | "organic" | "gas" => {
                Some("chemistry_materials")
            }
            "biology" | "ecology" | "genetics" | "nervous_system" | "evolution" | "nociception"
            | "respiration" | "homeostasis" | "life" | "survival" | "care" | "nutritive" => {
                Some("biology_medicine")
            }
            "psychology" | "cognition" | "awareness" | "sensory" | "gating" | "salience"
            | "retention" | "consolidation" | "metacognition" | "visual" | "audio" | "tactile" => {
                Some("psychology_cognition")
            }
            "ethics" | "morals" | "epistemics" | "agency" | "deontic" | "rights" | "duty"
            | "responsibility" | "dignity" | "veto" | "justice" => Some("ethics_philosophy_law"),
            "economics" | "finance" | "trade" | "reciprocity" | "cooperation" => {
                Some("economics_finance")
            }
            "engineering" | "robotics" | "control" | "artifact" | "electronics" => {
                Some("engineering_hardware")
            }
            "arts" | "language" | "history" | "communication" | "literature" | "culture" => {
                Some("arts_language_history")
            }
            "daily" | "food" | "earth" | "biosphere" | "safety" | "family" | "kinship" | "social" => {
                Some("daily_life_survival")
            }
            _ => None,
        }
    }

    pub fn bind_concept_domain(&mut self, cid: ConceptId, domain_tag: &str) {
        let tag = normalize_surface(domain_tag).replace([' ', '-'], "_");
        if tag.is_empty() {
            return;
        }
        let target_did = if let Some(&did) = self.domain_aliases.get(&tag) {
            did
        } else if let Some(mapped) = Self::map_subtag_to_domain(&tag) {
            let did = self.ensure_domain(mapped, Some(GENERAL_DOMAIN_NAME));
            self.domain_aliases.insert(tag.clone(), did);
            did
        } else if let Some(existing_dom) = self
            .concept_domains
            .get(&cid)
            .and_then(|s| s.iter().copied().find(|&d| d != canonical_domain_id(GENERAL_DOMAIN_NAME)))
        {
            self.domain_aliases.entry(tag).or_insert(existing_dom);
            existing_dom
        } else {
            canonical_domain_id(GENERAL_DOMAIN_NAME)
        };
        self.concept_domains.entry(cid).or_default().insert(target_did);
        let c_vec = self.manifold.concepts.get(&cid).map(|nc| nc.vec);
        if let Some(dom) = self.domains.get_mut(&target_did) {
            dom.member_concepts.insert(cid);
            if let Some(v) = c_vec {
                dom.centroid.add_scaled(&v, 0.25);
                dom.centroid.normalize();
            }
        }
        let general_id = canonical_domain_id(GENERAL_DOMAIN_NAME);
        if let Some(nc) = self.manifold.concepts.get_mut(&cid) {
            if nc.primary_domain == 0 || (nc.primary_domain == general_id && target_did != general_id) {
                nc.primary_domain = target_did;
            }
        }
    }

    fn build_noise_ctx(
        &self,
        did: DomainId,
        confidence: f32,
        in_code_span: bool,
        affinities: Vec<(DomainId, f32)>,
    ) -> DomainNoiseContext {
        let prof = self.domains.get(&did);
        DomainNoiseContext {
            active_domain: did,
            active_domain_name: prof.map(|p| p.name.clone()).unwrap_or_else(|| GENERAL_DOMAIN_NAME.to_string()),
            confidence,
            allow_alnum_infix: prof.map(|p| p.allow_alnum_infix).unwrap_or(false) || in_code_span,
            allow_short_acronyms: prof.map(|p| p.allow_short_acronyms).unwrap_or(false) || in_code_span,
            alnum_tolerance: prof.map(|p| p.alnum_tolerance).unwrap_or(0.05).max(if in_code_span { 0.70 } else { 0.0 }),
            consonant_cluster_tolerance: prof
                .map(|p| p.consonant_cluster_tolerance)
                .unwrap_or(0.15)
                .max(if in_code_span { 0.75 } else { 0.0 }),
            in_code_span,
            domain_affinities: affinities,
        }
    }

    /// Infer real-world activity domain & lexical noise tolerance from text, path/extension hints,
    /// concept memberships, domain centroid cosines, and optional speaker domain momentum.
    pub fn infer_domain_context(
        &self,
        text: &str,
        path_hint: Option<&str>,
        speaker_prior: Option<ActorId>,
        code_heavy: bool,
    ) -> DomainNoiseContext {
        let general_id = canonical_domain_id(GENERAL_DOMAIN_NAME);
        let mut scores: BTreeMap<DomainId, f32> = BTreeMap::new();
        let mut in_code_span = code_heavy || text.contains("```") || text.contains("typedef struct") || text.contains("#define ");

        if let Some(ph) = path_hint {
            let low = ph.to_ascii_lowercase();
            if low.ends_with(".rs") || low.ends_with(".c") || low.ends_with(".h") || low.ends_with(".s") || low.ends_with(".asm")
                || low.contains("uefi") || low.contains("efi") || low.contains("x86") || low.contains("z80")
                || low.contains("kernel") || low.contains("firmware") || low.contains("comput")
            {
                *scores.entry(canonical_domain_id("systems_computing")).or_insert(0.0) += 1.8;
                if low.ends_with(".rs") || low.ends_with(".c") || low.ends_with(".h") || low.ends_with(".s") {
                    in_code_span = true;
                }
            }
            if low.contains("chem") || low.contains("molecul") {
                *scores.entry(canonical_domain_id("chemistry_materials")).or_insert(0.0) += 1.6;
            }
            if low.contains("bio") || low.contains("medic") || low.contains("cell") {
                *scores.entry(canonical_domain_id("biology_medicine")).or_insert(0.0) += 1.6;
            }
            if low.contains("phys") || low.contains("cosmos") || low.contains("universe") || low.contains("astro") {
                *scores.entry(canonical_domain_id("physics_cosmos")).or_insert(0.0) += 1.6;
            }
            if low.contains("ethic") || low.contains("moral") || low.contains("law") || low.contains("philos") {
                *scores.entry(canonical_domain_id("ethics_philosophy_law")).or_insert(0.0) += 1.6;
            }
            if low.contains("psych") || low.contains("cognit") || low.contains("mind") {
                *scores.entry(canonical_domain_id("psychology_cognition")).or_insert(0.0) += 1.6;
            }
            if low.contains("math") || low.contains("logic") || low.contains("algebr") {
                *scores.entry(canonical_domain_id("mathematics_logic")).or_insert(0.0) += 1.6;
            }
            if low.contains("econ") || low.contains("financ") || low.contains("market") || low.contains("trade") {
                *scores.entry(canonical_domain_id("economics_finance")).or_insert(0.0) += 1.6;
            }
            if low.contains("robot") || low.contains("pcb") || low.contains("hardw") || low.contains("circuit") {
                *scores.entry(canonical_domain_id("engineering_hardware")).or_insert(0.0) += 1.6;
            }
        }

        let mut seen = BTreeSet::new();
        let mut bag_vec = Vec64::zero();
        let mut matched_known = 0usize;
        for tok in lex_words(text).into_iter().chain(extract_ident_tokens(text).into_iter()).take(320) {
            let norm = normalize_surface(&tok);
            if norm.len() < 2 || is_stopword(&norm) || !seen.insert(norm.clone()) {
                continue;
            }
            if let Some(&did) = self.domain_aliases.get(&norm) {
                if did != general_id {
                    *scores.entry(did).or_insert(0.0) += 1.85;
                }
            }
            if norm.starts_with("0x") || norm.starts_with("efi_") || norm.contains('_') {
                *scores.entry(canonical_domain_id("systems_computing")).or_insert(0.0) += 0.35;
            }
            if let Some((cid, _)) = self.codec.resolve_candidate(&norm, false, false) {
                if let Some(nc) = self.manifold.concepts.get(&cid) {
                    if nc.grounding >= GROUND_INFERRED - 0.05 {
                        bag_vec.add_scaled(&nc.vec, 1.0);
                        matched_known += 1;
                    }
                    if nc.primary_domain != 0 && nc.primary_domain != general_id {
                        *scores.entry(nc.primary_domain).or_insert(0.0) += 0.90;
                    }
                }
                if let Some(doms) = self.concept_domains.get(&cid) {
                    let non_gen: Vec<DomainId> = doms.iter().copied().filter(|&d| d != general_id).collect();
                    if !non_gen.is_empty() {
                        let share = 1.35 / (non_gen.len() as f32);
                        for did in non_gen {
                            *scores.entry(did).or_insert(0.0) += share;
                        }
                    }
                }
            }
        }

        if matched_known > 0 {
            bag_vec.normalize();
            for (&did, prof) in &self.domains {
                if did == general_id || prof.member_concepts.is_empty() {
                    continue;
                }
                let cos = bag_vec.cosine(&prof.centroid);
                if cos > 0.12 {
                    *scores.entry(did).or_insert(0.0) += cos * 1.45;
                }
            }
        }

        if let Some(aid) = speaker_prior {
            if let Some(ap) = self.actors.get(&aid) {
                let sp_dom = ap.dominant_domain();
                if sp_dom != 0 && sp_dom != general_id {
                    *scores.entry(sp_dom).or_insert(0.0) += 0.40;
                }
            }
        }

        let mut ranked: Vec<(DomainId, f32)> = scores
            .into_iter()
            .filter(|&(did, s)| did != general_id && s > 0.25 && self.domains.contains_key(&did))
            .collect();
        ranked.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        let total: f32 = ranked.iter().map(|(_, s)| *s).sum();
        if let Some(&(best_did, best_s)) = ranked.first() {
            let conf = (best_s / (total + 0.65)).clamp(0.15, 0.99);
            let affinities: Vec<(DomainId, f32)> = ranked
                .into_iter()
                .take(3)
                .map(|(d, s)| (d, (s / total.max(1e-6)).clamp(0.0, 1.0)))
                .collect();
            self.build_noise_ctx(best_did, conf, in_code_span, affinities)
        } else {
            self.build_noise_ctx(general_id, if in_code_span { 0.40 } else { 0.20 }, in_code_span, Vec::new())
        }
    }

    fn concept_known_in_domain(&self, norm: &str, seen_verb: bool, seen_subject: bool, ctx: &DomainNoiseContext) -> bool {
        if self.domain_aliases.get(norm) == Some(&ctx.active_domain) {
            return true;
        }
        if let Some((cid, _)) = self.codec.resolve_candidate(norm, seen_verb, seen_subject) {
            if let Some(nc) = self.manifold.concepts.get(&cid) {
                if nc.grounding >= GROUND_COMPOSED - 0.01 {
                    return true;
                }
            }
            if self.concept_domains.get(&cid).map(|ds| ds.contains(&ctx.active_domain)).unwrap_or(false) {
                return true;
            }
        }
        false
    }

    /// Primary workspace boot: load immutable `adn/` + `outsideworld/` priors,
    /// then hydrate runtime state from binary `innerworld/snapshot/*.bin` + `innerworld/rings/*.bin`
    /// (falling back to legacy `dictionary_state.tsv` only if no binary snapshot exists).
    pub fn with_workspace(root: &Path) -> Self {
        let mut b = Self::new();
        b.tools = ToolRegistry::discover(root);
        fn ordered_tsv_files(dir: &Path, primary: &str) -> Vec<PathBuf> {
            let primary_path = dir.join(primary);
            let mut out = Vec::new();
            if primary_path.exists() {
                out.push(primary_path.clone());
            }
            if let Ok(entries) = fs::read_dir(dir) {
                let mut extra: Vec<PathBuf> = entries
                    .filter_map(|e| e.ok().map(|x| x.path()))
                    .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("tsv") && *p != primary_path)
                    .collect();
                extra.sort();
                out.extend(extra);
            }
            out
        }

        for af in ordered_tsv_files(&root.join("adn"), "morphemes-and-composition.tsv") {
            if let Ok(words) = b.adn.load_tsv(&af) {
                for w in words {
                    b.codec.intern_concept(&w, PartOfSpeech::Unknown);
                }
            }
        }
        // Also ensure `activity-domains.tsv` loads immediately after `world-ontology.tsv` so DomainProfiles are populated before other priors
        let world_dir = root.join("outsideworld");
        let mut world_files = ordered_tsv_files(&world_dir, "world-ontology.tsv");
        let ad_path = world_dir.join("activity-domains.tsv");
        if ad_path.exists() {
            world_files.retain(|p| *p != ad_path);
            let insert_at = usize::from(!world_files.is_empty());
            world_files.insert(insert_at, ad_path);
        }
        for wf in world_files {
            let _ = b.load_outsideworld_tsv(&wf);
        }
        let wndx = world_dir.join("wordnet_full.wndx");
        if wndx.exists() {
            b.wordnet = WordNetStore::open(&wndx).ok();
        }
        let bin_concepts = root.join("innerworld").join("snapshot").join("concepts.f32.bin");
        if bin_concepts.exists() {
            let _ = b.load_binary_snapshot(root);
        } else {
            let state_file = root.join("innerworld").join("dictionary_state.tsv");
            if state_file.exists() {
                let _ = b.load_snapshot(&state_file);
            }
            let staging_file = root.join("innerworld").join("staging.tsv");
            if staging_file.exists() {
                let _ = b.load_staging_tsv(&staging_file);
            }
        }
        let inter_file = root.join("interactions").join("interactions.tsv");
        if inter_file.exists() {
            let _ = b.load_interactions_tsv(&inter_file);
        }
        b
    }

    fn seed_defaults(&mut self) {
        use crate::math_core::RelTopology;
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
        // Existential/lifecycle, exchange, affect attractor & two-channel moral priors
        for (w, pos, prov, life_ax, recip, deont, vp) in [
            ("life", PartOfSpeech::Noun, ProvenanceTag::Prior, 0.90, 0.00, 0.25, 0.35),
            ("sleep", PartOfSpeech::Noun, ProvenanceTag::Prior, 0.60, 0.00, 0.20, 0.25),
            ("death", PartOfSpeech::Noun, ProvenanceTag::Prior, -1.00, 0.00, -0.10, -0.45),
            ("immortality", PartOfSpeech::Noun, ProvenanceTag::Counterfactual, 0.00, 0.00, 0.00, 0.05),
            ("food", PartOfSpeech::Noun, ProvenanceTag::Prior, 0.50, 0.00, 0.15, 0.25),
            ("feedback", PartOfSpeech::Noun, ProvenanceTag::Prior, 0.20, 0.60, 0.10, 0.15),
            ("recompense", PartOfSpeech::Noun, ProvenanceTag::Prior, 0.00, 1.00, 0.15, 0.20),
            ("gift", PartOfSpeech::Noun, ProvenanceTag::Prior, 0.00, 0.00, 0.15, 0.35),
            ("happiness", PartOfSpeech::Noun, ProvenanceTag::Prior, 0.40, 0.00, 0.10, 0.65),
            ("sadness", PartOfSpeech::Noun, ProvenanceTag::Prior, -0.20, 0.00, 0.00, -0.50),
            ("good", PartOfSpeech::Adjective, ProvenanceTag::Prior, 0.20, 0.00, 0.85, 0.45),
            ("wrong", PartOfSpeech::Adjective, ProvenanceTag::Prior, -0.20, 0.00, -0.90, -0.45),
        ] {
            let cid = self.register_concept_with_provenance(w, pos, if prov == ProvenanceTag::Counterfactual { GROUND_INFERRED } else { GROUND_CANONICAL }, prov, ts);
            if let Some(nc) = self.manifold.concepts.get_mut(&cid) {
                nc.lifecycle_axis = life_ax;
                nc.reciprocity = recip;
                nc.deontic_mask = deont;
                nc.valence_prior = vp;
            }
        }
        for (src_w, src_p, dst_w, dst_p, mode, gain, ret) in [
            ("food", PartOfSpeech::Noun, "life", PartOfSpeech::Noun, InteractionMode::Excitation, 0.75, 0.0),
            ("safety", PartOfSpeech::Noun, "wrong", PartOfSpeech::Adjective, InteractionMode::Inhibition, -0.95, 0.0),
            ("sleep", PartOfSpeech::Noun, "conscience", PartOfSpeech::Noun, InteractionMode::Modulation, 0.65, 0.0),
            ("sadness", PartOfSpeech::Noun, "conscience", PartOfSpeech::Noun, InteractionMode::Modulation, -0.45, 0.0),
            ("happiness", PartOfSpeech::Noun, "conscience", PartOfSpeech::Noun, InteractionMode::Modulation, 0.40, 0.0),
            ("recompense", PartOfSpeech::Noun, "trust", PartOfSpeech::Noun, InteractionMode::Reciprocity, 0.55, 1.0),
            ("gift", PartOfSpeech::Noun, "trust", PartOfSpeech::Noun, InteractionMode::Reciprocity, 0.50, 0.0),
        ] {
            let sid = self.register_concept_numeric(src_w, src_p, GROUND_CANONICAL, ts);
            let did = self.register_concept_numeric(dst_w, dst_p, GROUND_CANONICAL, ts);
            self.manifold.insert_coupling(sid, did, mode, gain, ret, ts);
        }
    }

    pub fn register_concept_with_provenance(
        &mut self,
        surface: &str,
        pos: PartOfSpeech,
        grounding: f32,
        provenance: ProvenanceTag,
        ts_ms: u128,
    ) -> ConceptId {
        let locked = self.adn.epistemic_locks.contains_key(&normalize_surface(surface));
        let eff_prov = if locked { ProvenanceTag::Counterfactual } else { provenance };
        let eff_ground = if locked { grounding.min(GROUND_INFERRED) } else { grounding };
        let id = self.codec.intern_concept(surface, pos);
        let pos_s = pos.to_simplex();
        let entry = self
            .manifold
            .concepts
            .entry(id)
            .or_insert_with(|| NumericConcept::new(id, pos_s, eff_ground, eff_prov, ts_ms));
        entry.frequency = entry.frequency.saturating_add(1);
        entry.last_ts_ms = entry.last_ts_ms.max(ts_ms);
        if eff_prov == ProvenanceTag::Counterfactual {
            entry.provenance = ProvenanceTag::Counterfactual;
            entry.grounding = entry.grounding.min(GROUND_INFERRED);
        } else if entry.provenance != ProvenanceTag::Counterfactual {
            if eff_ground > entry.grounding {
                entry.grounding = eff_ground;
                entry.pos = pos_s;
            }
            if eff_prov == ProvenanceTag::Prior || entry.provenance == ProvenanceTag::Staged {
                entry.provenance = eff_prov;
            }
        }
        entry.recompute_confidence();
        if eff_ground <= GROUND_NOISE + 0.01 {
            self.quarantined_noise.insert(id);
        } else if eff_ground < GROUND_COMPOSED - 0.01 {
            self.tentative_concepts.insert(id);
        } else {
            self.quarantined_noise.remove(&id);
            self.tentative_concepts.remove(&id);
        }
        id
    }

    pub fn record_thought(&mut self, kind_code: u16, confidence: f32, target_id: u64, aux_id: u64, metric_a: f32, metric_b: f32) {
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

    pub fn register_concept_numeric(&mut self, surface: &str, pos: PartOfSpeech, grounding: f32, ts_ms: u128) -> ConceptId {
        let prov = if grounding >= GROUND_CANONICAL - 0.01 {
            ProvenanceTag::Prior
        } else if grounding <= GROUND_NOISE + 0.01 {
            ProvenanceTag::Staged
        } else {
            ProvenanceTag::Consolidated
        };
        self.register_concept_with_provenance(surface, pos, grounding, prov, ts_ms)
    }

    fn blend_composed_vec(&mut self, cid: ConceptId, lid: ConceptId, rid: ConceptId) {
        let lv = self.manifold.concepts.get(&lid).map(|c| c.vec).unwrap_or_else(|| Vec64::from_seed(lid, 1.0));
        let rv = self.manifold.concepts.get(&rid).map(|c| c.vec).unwrap_or_else(|| Vec64::from_seed(rid, 1.0));
        if let Some(c) = self.manifold.concepts.get_mut(&cid) {
            c.vec.add_scaled(&lv, 0.35);
            c.vec.add_scaled(&rv, 0.65);
            c.vec.normalize();
        }
    }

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
        domain_ctx: &DomainNoiseContext,
        ts_ms: u128,
    ) -> ConceptId {
        let norm = normalize_surface(word);
        if let Some((id, _)) = self.codec.resolve_candidate(&norm, seen_verb, seen_subject) {
            if let Some(c) = self.manifold.concepts.get_mut(&id) {
                c.frequency = c.frequency.saturating_add(1);
                c.last_ts_ms = c.last_ts_ms.max(ts_ms);
                c.recompute_confidence();
                return id;
            }
        }
        let prefixes: Vec<String> = self.adn.prefixes.keys().cloned().collect();
        for p in prefixes {
            if norm.len() > p.len() + 2 && norm.starts_with(&p) {
                let stem = &norm[p.len()..];
                let lid = canonical_id(b"m:", &p);
                let rid = canonical_id(b"m:", stem);
                if self.adn.compose_blocked.contains_key(&(lid, rid)) || self.adn.compose_valid.contains_key(&(lid, rid)) {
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
        let known_in_dom = self.concept_known_in_domain(&norm, seen_verb, seen_subject, domain_ctx);
        let np = noise_probability_in_context(&norm, domain_ctx, known_in_dom);
        if np < 0.50 {
            if let Some((cid, _, _, _)) = self.try_materialize_wordnet(&norm, ts_ms) {
                return cid;
            }
        }
        if np >= 0.50 {
            let cid = self.register_concept_numeric(&norm, PartOfSpeech::Unknown, GROUND_NOISE, ts_ms);
            self.record_thought(thought_code::NOISE_QUARANTINE, 0.15, cid, domain_ctx.active_domain, np, 0.0);
            cid
        } else {
            let pos = infer_pos_fallback(&norm);
            let cid = self.register_concept_numeric(&norm, pos, GROUND_INFERRED, ts_ms);
            if domain_ctx.active_domain != 0 {
                let dname = domain_ctx.active_domain_name.clone();
                self.bind_concept_domain(cid, &dname);
            }
            self.record_thought(thought_code::UNKNOWN_INFERRED, 0.55, cid, domain_ctx.active_domain, np, 1.0);
            cid
        }
    }

    /// Lazily materialize an attested `outsideworld/wordnet_full.wndx` lemma + hypernym/gloss vector into `manifold`.
    fn try_materialize_wordnet(&mut self, norm: &str, ts_ms: u128) -> Option<(ConceptId, PartOfSpeech, PosSimplex, f32)> {
        let wn_entry = self.wordnet.as_ref()?.lookup(norm)?;
        let cid = self.register_word_definition(
            norm,
            wn_entry.pos,
            &wn_entry.gloss,
            (!wn_entry.hypernym.is_empty()).then_some(wn_entry.hypernym.as_str()),
            &wn_entry.synonyms,
            GROUND_CANONICAL,
            ProvenanceTag::Consolidated,
            ts_ms,
        );
        self.record_thought(thought_code::WORLD_LOADED, 0.85, cid, 0, 1.0, 0.0);
        let nc = self.manifold.concepts.get(&cid)?;
        Some((cid, wn_entry.pos, nc.pos, nc.grounding))
    }

    pub fn encode_clauses(&mut self, text: &str, stage_actor: Option<(ActorId, u128, bool, bool)>) -> (Vec<EncodedClause>, usize, usize) {
        let speaker_opt = stage_actor.map(|x| x.0);
        let ctx = self.infer_domain_context(text, None, speaker_opt, false);
        self.encode_clauses_with_domain(text, stage_actor, &ctx)
    }

    pub fn encode_clauses_with_domain(
        &mut self,
        text: &str,
        stage_actor: Option<(ActorId, u128, bool, bool)>,
        domain_ctx: &DomainNoiseContext,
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
                    raw_tokens.push(EncodedToken { concept_id: cid, pos, pos_simplex: simplex, noise_score: ns });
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
                            raw_tokens.push(EncodedToken { concept_id: cid, pos, pos_simplex: simplex, noise_score: 0.0 });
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
                                self.manifold.concepts.get(&cid).map(|nc| (cid, cand_pos, nc.pos, nc.grounding))
                            })
                            .or_else(|| {
                                let known_d = self.concept_known_in_domain(&norm, seen_verb, seen_subject, domain_ctx);
                                if noise_probability_in_context(&norm, domain_ctx, known_d) < 0.50 {
                                    self.try_materialize_wordnet(&norm, ts_ms)
                                } else {
                                    None
                                }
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
                            raw_tokens.push(EncodedToken { concept_id: cid, pos: cand_pos, pos_simplex, noise_score: ns });
                        } else {
                            let known_d = self.concept_known_in_domain(&norm, seen_verb, seen_subject, domain_ctx);
                            let np = noise_probability_in_context(&norm, domain_ctx, known_d);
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
                            raw_tokens.push(EncodedToken { concept_id: cid, pos, pos_simplex: simplex, noise_score: np });
                        }
                    } else {
                        let cid = self.resolve_or_decompose_single(w, seen_verb, seen_subject, domain_ctx, ts_now);
                        let nc = self.manifold.concepts.get(&cid).unwrap();
                        let pos = PartOfSpeech::from_index(nc.pos.argmax());
                        if matches!(pos, PartOfSpeech::Verb | PartOfSpeech::Relation) {
                            seen_verb = true;
                        } else if pos.is_entity_like() {
                            seen_subject = true;
                        }
                        let ns = if nc.grounding <= GROUND_NOISE + 0.01 { 0.95 } else { 0.0 };
                        raw_tokens.push(EncodedToken { concept_id: cid, pos, pos_simplex: nc.pos, noise_score: ns });
                    }
                }
                i += 1;
            }
            if raw_tokens.is_empty() {
                continue;
            }
            let verb_pos = raw_tokens.iter().position(|t| matches!(t.pos, PartOfSpeech::Verb | PartOfSpeech::Relation));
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
            clauses.push(EncodedClause { token_ids, tokens: raw_tokens, subject_ids, predicate_ids, object_ids, edges, inline_attrs: encoded_attrs });
        }
        (clauses, total_terms, noise_terms)
    }

    fn vectorize_clauses(&self, clauses: &[EncodedClause]) -> HybridStateVector {
        let mut weights: BTreeMap<ConceptId, f32> = BTreeMap::new();
        for c in clauses {
            let verb_pos = c.tokens.iter().position(|t| matches!(t.pos, PartOfSpeech::Verb | PartOfSpeech::Relation));
            for (idx, tok) in c.tokens.iter().enumerate() {
                let role_w = match verb_pos {
                    Some(vp) if idx < vp => if tok.pos.is_entity_like() { 1.50 } else { 0.85 },
                    Some(vp) if idx == vp => 1.35,
                    Some(_) => if tok.pos.is_entity_like() { 1.25 } else { 0.85 },
                    None => if tok.pos.is_entity_like() { 1.50 } else { 0.85 },
                };
                let ground_w = self.manifold.concepts.get(&tok.concept_id).map(|nc| nc.grounding).unwrap_or(if tok.noise_score >= 0.5 { GROUND_NOISE } else { 0.40 });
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

    /// Register a defined word with gloss-vector semantic alignment plus optional hypernym/synonym links,
    /// keeping raw gloss prose outside internal numeric concepts and honoring `adn.epistemic_locks`.
    fn register_word_definition(
        &mut self,
        surface: &str,
        pos: PartOfSpeech,
        gloss: &str,
        hypernym: Option<&str>,
        synonyms: &[String],
        grounding: f32,
        provenance: ProvenanceTag,
        ts_ms: u128,
    ) -> ConceptId {
        let norm = normalize_surface(surface);
        let cid = self.register_concept_with_provenance(&norm, pos, grounding, provenance, ts_ms);
        let eff_prov = self.manifold.concepts.get(&cid).map(|c| c.provenance).unwrap_or(provenance);
        let eff_ground = self.manifold.concepts.get(&cid).map(|c| c.grounding).unwrap_or(grounding);

        let mut g_vec = Vec64::zero();
        let mut gloss_terms = 0usize;
        for raw_tok in lex_words(gloss) {
            let tok = normalize_surface(&raw_tok);
            if tok.len() >= 3 && !is_stopword(&tok) && tok != norm {
                let tid = canonical_concept_id(&tok, PartOfSpeech::Noun);
                g_vec.add_scaled(&Vec64::from_seed(tid, 1.0), 1.0);
                gloss_terms += 1;
            }
        }
        if gloss_terms > 0 {
            g_vec.normalize();
            if let Some(nc) = self.manifold.concepts.get_mut(&cid) {
                nc.vec.add_scaled(&g_vec, 0.35);
                nc.vec.normalize();
                nc.h.add_scaled(&g_vec, 0.35);
                nc.h.normalize();
            }
        }
        if let Some(h_raw) = hypernym {
            let h_norm = normalize_surface(h_raw);
            if !h_norm.is_empty() && h_norm != norm {
                let hid = self.register_concept_with_provenance(&h_norm, PartOfSpeech::Noun, eff_ground, eff_prov, ts_ms);
                let is_a_rel = canonical_concept_id("is a", PartOfSpeech::Relation);
                self.manifold.insert_edge(cid, is_a_rel, hid, 0.90, eff_ground, ts_ms);
            }
        }
        let sim_rel = self.register_concept_numeric("similar_to", PartOfSpeech::Relation, GROUND_CANONICAL, ts_ms);
        for s_raw in synonyms.iter().take(2) {
            let s_norm = normalize_surface(s_raw);
            if !s_norm.is_empty() && s_norm != norm {
                let sid = self.register_concept_with_provenance(&s_norm, pos, eff_ground * 0.9, eff_prov, ts_ms);
                self.manifold.insert_edge(cid, sim_rel, sid, 0.75, eff_ground * 0.9, ts_ms);
            }
        }
        cid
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
                Some("DOMAIN") if cols.len() >= 8 => {
                    let parent = (!cols[2].eq_ignore_ascii_case("root")).then_some(cols[2]);
                    let did = self.ensure_domain(cols[1], parent);
                    let allow_infix = cols[3].trim().eq_ignore_ascii_case("true");
                    let allow_acro = cols[4].trim().eq_ignore_ascii_case("true");
                    let alnum_tol = cols[5].trim().parse::<f32>().unwrap_or(0.08).clamp(0.0, 1.0);
                    let cons_tol = cols[6].trim().parse::<f32>().unwrap_or(0.20).clamp(0.0, 1.0);
                    if let Some(prof) = self.domains.get_mut(&did) {
                        prof.allow_alnum_infix = allow_infix;
                        prof.allow_short_acronyms = allow_acro;
                        prof.alnum_tolerance = alnum_tol;
                        prof.consonant_cluster_tolerance = cons_tol;
                    }
                    let dname = normalize_surface(cols[1]).replace([' ', '-'], "_");
                    for kw in cols[7].split(',').map(normalize_surface).filter(|s| !s.is_empty()) {
                        self.domain_aliases.insert(kw.clone(), did);
                        let kw_cid = self.register_concept_numeric(&kw, PartOfSpeech::Noun, GROUND_CANONICAL, ts);
                        self.bind_concept_domain(kw_cid, &dname);
                    }
                    loaded += 1;
                }
                Some("CONCEPT") if cols.len() >= 4 => {
                    let pos = PartOfSpeech::from_str(cols[2]);
                    let cid = self.register_concept_numeric(cols[1], pos, GROUND_CANONICAL, ts);
                    for tag in cols[3].split(',').map(str::trim).filter(|s| !s.is_empty()) {
                        self.bind_concept_domain(cid, tag);
                    }
                    loaded += 1;
                }
                Some("DEF") if cols.len() >= 4 => {
                    let pos = PartOfSpeech::from_str(cols[2]);
                    self.register_word_definition(cols[1], pos, cols[3], None, &[], GROUND_CANONICAL, ProvenanceTag::Prior, ts);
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
                Some("PROVENANCE") if cols.len() >= 8 => {
                    let pos = PartOfSpeech::from_str(cols[2]);
                    let prov = ProvenanceTag::from_str(cols[3]);
                    let g = if prov == ProvenanceTag::Counterfactual { GROUND_INFERRED } else { GROUND_CANONICAL };
                    let cid = self.register_concept_with_provenance(cols[1], pos, g, prov, ts);
                    if let Some(nc) = self.manifold.concepts.get_mut(&cid) {
                        nc.lifecycle_axis = cols[4].parse().unwrap_or(0.0);
                        nc.reciprocity = cols[5].parse().unwrap_or(0.0);
                        nc.deontic_mask = cols[6].parse().unwrap_or(0.0);
                        nc.valence_prior = cols[7].parse().unwrap_or(0.0);
                        nc.recompute_confidence();
                    }
                    loaded += 1;
                }
                Some("COUPLE") if cols.len() >= 6 => {
                    let s = self.register_concept_numeric(cols[1], PartOfSpeech::Noun, GROUND_CANONICAL, ts);
                    let d = self.register_concept_numeric(cols[2], PartOfSpeech::Noun, GROUND_CANONICAL, ts);
                    let mode = InteractionMode::from_str(cols[3]);
                    let gain = cols[4].parse::<f32>().unwrap_or(0.5);
                    let ret = cols[5].parse::<f32>().unwrap_or(0.0);
                    self.manifold.insert_coupling(s, d, mode, gain, ret, ts);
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
            .filter(|c| !c.is_empty())
            .map(|c| c.split(',').filter_map(|id| id.trim().parse::<ConceptId>().ok()).collect::<Vec<_>>())
            .filter(|v| !v.is_empty())
            .collect()
    }

    fn serialize_edge_triples(edges: &[(ConceptId, RelationId, ConceptId)]) -> String {
        edges.iter().map(|(s, r, d)| format!("{s}:{r}:{d}")).collect::<Vec<_>>().join(";")
    }

    fn parse_edge_triples(s: &str) -> Vec<(ConceptId, RelationId, ConceptId)> {
        s.split(';')
            .filter_map(|part| {
                let mut it = part.trim().split(':');
                Some((it.next()?.parse().ok()?, it.next()?.parse().ok()?, it.next()?.parse().ok()?))
            })
            .collect()
    }

    fn serialize_vec_delta(vd: &BTreeMap<ConceptId, f32>) -> String {
        vd.iter().map(|(cid, w)| format!("{cid}:{w:.4}")).collect::<Vec<_>>().join(";")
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
        let tokens: Vec<EncodedToken> = token_ids
            .iter()
            .map(|&cid| {
                if let Some(nc) = self.manifold.concepts.get(&cid) {
                    let pos = PartOfSpeech::from_index(nc.pos.argmax());
                    let ns = if nc.grounding <= GROUND_NOISE + 0.01 { 0.95 } else { 0.0 };
                    EncodedToken { concept_id: cid, pos, pos_simplex: nc.pos, noise_score: ns }
                } else {
                    let pos = PartOfSpeech::Noun;
                    EncodedToken { concept_id: cid, pos, pos_simplex: pos.to_simplex(), noise_score: 0.0 }
                }
            })
            .collect();
        let verb_pos = tokens.iter().position(|t| matches!(t.pos, PartOfSpeech::Verb | PartOfSpeech::Relation));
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
        EncodedClause { token_ids: token_ids.to_vec(), tokens, subject_ids, predicate_ids, object_ids, edges, inline_attrs: Vec::new() }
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
                    let s = cols[1].parse::<ConceptId>().ok().or_else(|| self.codec.resolve_candidate(cols[1], false, false).map(|(id, _)| id)).unwrap_or_else(|| canonical_concept_id(cols[1], PartOfSpeech::Noun));
                    let r = self.register_concept_numeric(cols[2], PartOfSpeech::Relation, GROUND_INFERRED, ts);
                    let d = cols[3].parse::<ConceptId>().ok().or_else(|| self.codec.resolve_candidate(cols[3], true, true).map(|(id, _)| id)).unwrap_or_else(|| canonical_concept_id(cols[3], PartOfSpeech::Noun));
                    let w = cols[4].parse::<f32>().unwrap_or(0.5);
                    if self.manifold.concepts.contains_key(&s) && self.manifold.concepts.contains_key(&d) {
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
                Some("VERTEX_META") if cols.len() >= 7 => {
                    if let Ok(cid) = cols[1].parse::<ConceptId>() {
                        let prov = ProvenanceTag::from_str(cols[2]);
                        if let Some(nc) = self.manifold.concepts.get_mut(&cid) {
                            nc.provenance = prov;
                            nc.lifecycle_axis = cols[3].parse().unwrap_or(nc.lifecycle_axis);
                            nc.reciprocity = cols[4].parse().unwrap_or(nc.reciprocity);
                            nc.deontic_mask = cols[5].parse().unwrap_or(nc.deontic_mask);
                            nc.valence_prior = cols[6].parse().unwrap_or(nc.valence_prior);
                            nc.recompute_confidence();
                        }
                        loaded += 1;
                    }
                }
                Some("VERTEX_COUPLE") if cols.len() >= 6 => {
                    if let (Ok(s), Ok(d)) = (cols[1].parse::<ConceptId>(), cols[2].parse::<ConceptId>()) {
                        let mode = InteractionMode::from_str(cols[3]);
                        let gain = cols[4].parse().unwrap_or(0.5);
                        let ret = cols[5].parse().unwrap_or(0.0);
                        self.manifold.insert_coupling(s, d, mode, gain, ret, ts);
                        loaded += 1;
                    }
                }
                Some("FILE_META") if cols.len() >= 7 => {
                    if let Ok(fid) = cols[1].parse::<u64>() {
                        pending_files.push((fid, cols[2].parse().unwrap_or(1), cols[3].to_string(), cols[4].parse().unwrap_or(0.0), cols[5].parse().unwrap_or(0.0), cols[6].to_string()));
                    }
                }
                Some("FILE_CLAUSE_SEQ") if cols.len() >= 3 => {
                    if let Ok(fid) = cols[1].parse::<u64>() {
                        let seq: Vec<ConceptId> = cols[2].split(',').filter_map(|s| s.trim().parse::<ConceptId>().ok()).collect();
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
                        pending_deltas.entry(fid).or_default().push(FileDelta {
                            revision: cols[2].parse().unwrap_or(1),
                            ts_ms: cols[3].parse().unwrap_or(ts),
                            sha256: cols[4].to_string(),
                            added_clauses: Self::parse_clause_seqs(cols[5]),
                            removed_clauses: Self::parse_clause_seqs(cols[6]),
                            added_edges: Self::parse_edge_triples(cols[7]),
                            removed_edges: Self::parse_edge_triples(cols[8]),
                            vector_delta: Self::parse_vec_delta(cols[9]),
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
                    .map(|r| FileDelta { revision: r + 1, ts_ms: ts, sha256: sha.clone(), added_clauses: Vec::new(), removed_clauses: Vec::new(), added_edges: Vec::new(), removed_edges: Vec::new(), vector_delta: BTreeMap::new() })
                    .collect()
            });
            let legacy_interp = FileInterpreter::KnownRagText { format: "md".into() };
            let legacy_flags = FileKnowledge::compute_schema_flags(&legacy_interp, &clause_seqs, &enc_all, &edges_w, &deltas);
            let legacy_domain = canonical_domain_id(GENERAL_DOMAIN_NAME);
            self.files.insert(fid, FileKnowledge {
                file_id: fid,
                path: fpath,
                interpreter: legacy_interp,
                schema_flags: legacy_flags,
                domain_id: legacy_domain,
                domain_confidence: 0.20,
                latest_sha256: sha,
                clause_seqs,
                encoded_clauses: enc_all,
                code_spans: Vec::new(),
                blob,
                edges_weight: edges_w,
                deltas,
                surprise: surp,
                efficiency: eff,
            });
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
                    let speakers: BTreeSet<ActorId> = cols[8].split(',').map(str::trim).filter(|s| !s.is_empty()).map(|s| self.codec.intern_actor(s)).collect();
                    let noise_score = cols[3].parse::<f32>().unwrap_or(if cols[3] == "true" { 0.95 } else { 0.0 });
                    self.staging.concepts.insert(cid, crate::lexicon::StagedConceptEntry {
                        concept_id: cid, pos: pos.to_simplex(), noise_score, speakers, mentions: cols[4].parse().unwrap_or(1), first_ts_ms: cols[5].parse().unwrap_or(0), last_ts_ms: cols[6].parse().unwrap_or(0), promoted: cols[7] == "true",
                    });
                    loaded += 1;
                }
                Some("STAGED_EDGE") if cols.len() >= 9 => {
                    let s = self.codec.intern_concept(cols[1], PartOfSpeech::Unknown);
                    let r = self.codec.intern_concept(cols[2], PartOfSpeech::Relation);
                    let d = self.codec.intern_concept(cols[3], PartOfSpeech::Unknown);
                    let speakers: BTreeSet<ActorId> = cols[8].split(',').map(str::trim).filter(|s| !s.is_empty()).map(|s| self.codec.intern_actor(s)).collect();
                    self.staging.edges.insert((s, r, d), crate::lexicon::StagedEdgeEntry {
                        src: s, rel: r, dst: d, speakers, mentions: cols[4].parse().unwrap_or(1), first_ts_ms: cols[5].parse().unwrap_or(0), last_ts_ms: cols[6].parse().unwrap_or(0), promoted: cols[7] == "true",
                    });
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
                let cids: Vec<ConceptId> = cols[5].split(',').filter_map(|s| s.trim().parse::<ConceptId>().ok()).collect();
                let score = cols[6].parse::<f32>().unwrap_or(0.0);

                let is_q = self.actors.get(&actor_id).map(|p| p.quarantined).unwrap_or(false);
                let d_ctx = self.infer_domain_context(&question, None, Some(actor_id), false);
                let (q_clauses, total_terms, noise_terms) =
                    self.encode_clauses_with_domain(&question, Some((actor_id, ts_ms, !is_q, true)), &d_ctx);
                let q_token_ids: Vec<ConceptId> = q_clauses.iter().flat_map(|c| c.token_ids.iter().copied()).collect();
                let q_blob = self.vectorize_clauses(&q_clauses);
                let noise_ratio = if total_terms > 0 { noise_terms as f32 / total_terms as f32 } else { 0.0 };
                let imp_pad = self.manifold.compute_affect_impulse(&q_token_ids, noise_ratio);

                let prof = self.actors.entry(actor_id).or_insert_with(|| ActorProfile { actor_id, ..Default::default() });
                prof.interactions_count += 1;
                prof.last_seen_ms = prof.last_seen_ms.max(ts_ms);
                *prof.domain_counts.entry(d_ctx.active_domain).or_insert(0) += 1;
                prof.primary_domain = prof.dominant_domain();
                let cur_pad = AffectPAD { valence: prof.pad_sentiment[0], arousal: prof.pad_sentiment[1], dominance: prof.pad_sentiment[2] }.blend(imp_pad, 0.30);
                prof.pad_sentiment = [cur_pad.valence, cur_pad.arousal, cur_pad.dominance];
                prof.total_mentions += total_terms;
                prof.noise_mentions += noise_terms;
                if prof.total_mentions >= 4 && (prof.noise_mentions as f32) / (prof.total_mentions as f32) >= 0.35 {
                    prof.quarantined = true;
                }
                for (&cid, &w) in &q_blob.sparse {
                    *prof.topic_weights.entry(cid).or_insert(0.0) += w;
                }
                self.interactions.push(InteractionRecord { ts_ms, actor_id, domain_id: d_ctx.active_domain, question, answer, concept_ids: cids, query_blob: q_blob, score, confidence: score });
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
            let fid = canonical_id(b"f:", &path.to_string_lossy());
            self.record_thought(thought_code::NOISE_QUARANTINE, 0.25, fid, 0, 1.0, 0.0);
            return Ok(IngestOutcome::SkippedBinary(mime.clone()));
        }
        let raw_bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let sha = sha256_hex(&raw_bytes);
        let key = path.to_string_lossy();
        let file_id = canonical_id(b"f:", &key);
        if self.files.get(&file_id).map(|f| f.latest_sha256 == sha).unwrap_or(false) {
            return Ok(IngestOutcome::UnchangedDuplicate);
        }
        let content = String::from_utf8(raw_bytes).map_err(|e| format!("utf8 decode {}: {e}", path.display()))?;
        self.ingest_content(&key, interp, &content)
    }

    /// Index identifier tokens from a file's `code_spans` (replacing stale entries for `file_id`).
    fn index_file_code_spans(&mut self, file_id: u64, spans: &[CodeSpan]) {
        for postings in self.span_postings.values_mut() {
            postings.retain(|&(fid, _)| fid != file_id);
        }
        for (s_idx, sp) in spans.iter().enumerate() {
            for &cid in &sp.ident_ids {
                self.span_postings.entry(cid).or_default().push((file_id, s_idx));
            }
        }
    }

    fn vectorize_clauses_and_spans(&self, clauses: &[EncodedClause], spans: &[CodeSpan]) -> HybridStateVector {
        let mut base = self.vectorize_clauses(clauses);
        if spans.is_empty() {
            return base;
        }
        let mut weights = BTreeMap::new();
        for (&cid, &w) in &base.sparse {
            weights.insert(cid, w);
        }
        for sp in spans {
            for &cid in &sp.ident_ids {
                *weights.entry(cid).or_insert(0.0) += 0.65;
            }
        }
        base = HybridStateVector::from_weighted_concepts(weights, &self.manifold.concepts);
        base
    }

    pub fn ingest_content(&mut self, key: &str, interp: FileInterpreter, content: &str) -> Result<IngestOutcome, String> {
        let file_id = canonical_id(b"f:", key);
        self.codec.id_to_surface.entry(file_id).or_insert_with(|| key.to_string());
        let sha = sha256_hex(content.as_bytes());
        if self.files.get(&file_id).map(|f| f.latest_sha256 == sha).unwrap_or(false) {
            return Ok(IngestOutcome::UnchangedDuplicate);
        }
        let mut doc_domain_ctx = self.infer_domain_context(content, Some(key), None, false);
        self.active_domain_ctx = doc_domain_ctx.clone();
        let code_spans = extract_code_spans_in_context(content, &mut self.codec, &doc_domain_ctx);
        if !code_spans.is_empty() && !doc_domain_ctx.in_code_span {
            doc_domain_ctx.in_code_span = true;
        }
        let (parsed, total_terms, noise_terms) = self.encode_clauses_with_domain(content, None, &doc_domain_ctx);
        let new_blob = self.vectorize_clauses_and_spans(&parsed, &code_spans);
        let new_edges = Self::collect_edge_map(&parsed);
        let new_seqs: Vec<Vec<ConceptId>> = parsed.iter().map(|c| c.token_ids.clone()).collect();
        let ts_ms = now_ms();

        if let Some(dom_prof) = self.domains.get_mut(&doc_domain_ctx.active_domain) {
            dom_prof.doc_count = dom_prof.doc_count.saturating_add(1);
            dom_prof.centroid.add_scaled(&new_blob.dense, 0.15);
            dom_prof.centroid.normalize();
        }

        let noise_ratio = if total_terms > 0 { noise_terms as f32 / total_terms as f32 } else { 0.0 };
        let sensory = SurfaceCodec::encode_sensory_stimulus(total_terms, new_edges.len(), noise_ratio, content.len());
        let effort = ((1.0 + total_terms as f32).ln() * 0.22).clamp(0.05, 2.5);
        self.intero.note_effort(effort);
        let (_err, surprise, _gate) = self.observer.observe(&new_blob.dense, effort);
        let efficiency = PredictiveObserver::intelligence_efficiency(sensory.weighted_salience(), effort, sensory.pain_interrupt());
        self.affect = self.affect.blend(AffectPAD {
            valence: 0.45 - 0.85 * noise_ratio,
            arousal: (0.25 + 0.55 * surprise).clamp(0.0, 1.0),
            dominance: (0.35 + 0.20 * efficiency.min(1.0) - 0.5 * noise_ratio).clamp(-1.0, 1.0),
        }, self.morals.emotional_gain);

        self.index.index_entity(file_id, &new_blob.sparse);
        self.index_file_code_spans(file_id, &code_spans);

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

            prev.deltas.push(FileDelta { revision: rev, ts_ms, sha256: sha.clone(), added_clauses, removed_clauses, added_edges, removed_edges, vector_delta });
            prev.latest_sha256 = sha;
            prev.clause_seqs = new_seqs;
            prev.encoded_clauses = parsed;
            prev.code_spans = code_spans;
            prev.blob = new_blob;
            prev.edges_weight = new_edges;
            prev.interpreter = interp;
            prev.schema_flags = FileKnowledge::compute_schema_flags(&prev.interpreter, &prev.clause_seqs, &prev.encoded_clauses, &prev.edges_weight, &prev.deltas);
            prev.domain_id = doc_domain_ctx.active_domain;
            prev.domain_confidence = doc_domain_ctx.confidence;
            prev.surprise = surprise;
            prev.efficiency = efficiency;
            self.state_epoch += 1;
            self.dirty_for_analysis = true;
            self.record_thought(thought_code::FILE_DELTA, 0.95, file_id, doc_domain_ctx.active_domain, surprise, efficiency);
            return Ok(IngestOutcome::DeltaStored { revision: rev, added_clauses: added_c, removed_clauses: rem_c, delta_concepts: d_cnt });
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
        let schema_flags = FileKnowledge::compute_schema_flags(&interp, &new_seqs, &parsed, &new_edges, std::slice::from_ref(&init_delta));
        self.path_to_file_id.insert(key.to_string(), file_id);
        self.files.insert(file_id, FileKnowledge {
            file_id, path: key.to_string(), interpreter: interp, schema_flags, domain_id: doc_domain_ctx.active_domain, domain_confidence: doc_domain_ctx.confidence, latest_sha256: sha, clause_seqs: new_seqs, encoded_clauses: parsed, code_spans, blob: new_blob, edges_weight: new_edges, deltas: vec![init_delta], surprise, efficiency,
        });
        self.state_epoch += 1;
        self.dirty_for_analysis = true;
        self.record_thought(thought_code::FILE_ADDED, 0.95, file_id, doc_domain_ctx.active_domain, surprise, efficiency);
        Ok(IngestOutcome::Added { revision: 1, concepts: concept_count, edges: edge_count })
    }

    pub fn compare_meaning(&self, path_a: &str, path_b: &str) -> Option<(f32, f32, bool)> {
        let a = self.files.get(&canonical_id(b"f:", path_a))?;
        let b = self.files.get(&canonical_id(b"f:", path_b))?;
        let vec_sim = a.blob.cosine(&b.blob);
        let graph_sim = KnowledgeManifold::edge_jaccard(&a.edges_weight, &b.edges_weight);
        Some((vec_sim, graph_sim, (0.70 * vec_sim + 0.30 * graph_sim) >= 0.65))
    }

    pub fn lookup_concept_id(&self, phrase: &str) -> Option<ConceptId> {
        self.codec.resolve_candidate(phrase, false, false).and_then(|(id, _)| self.manifold.concepts.contains_key(&id).then_some(id))
    }

    pub fn lookup_concept_with_pos(&self, phrase: &str, pos: PartOfSpeech) -> Option<ConceptId> {
        let id = canonical_concept_id(phrase, pos);
        self.manifold.concepts.contains_key(&id).then_some(id)
    }

    pub fn promote_corroborated_staging(&mut self) -> Vec<String> {
        let ts = now_ms();
        let mut promoted_labels = Vec::new();
        let ready_concepts: Vec<(ConceptId, PartOfSpeech)> = self
            .staging
            .concepts
            .values()
            .filter(|c| {
                if c.promoted || c.noise_score >= 0.50 || c.speakers.len() < 2 {
                    return false;
                }
                if let Some(surf) = self.codec.decode(c.concept_id) {
                    let norm = normalize_surface(surf);
                    if self.adn.epistemic_locks.contains_key(&norm) || self.adn.veto_rules.contains_key(&norm) {
                        return false;
                    }
                }
                true
            })
            .map(|c| (c.concept_id, PartOfSpeech::from_index(c.pos.argmax())))
            .collect();

        for (cid, pos) in ready_concepts {
            let label = if let Some(surf) = self.codec.decode(cid).map(str::to_string) {
                self.register_concept_numeric(&surf, pos, GROUND_INFERRED, ts);
                surf
            } else {
                let entry = self.manifold.concepts.entry(cid).or_insert_with(|| NumericConcept::new(cid, pos.to_simplex(), GROUND_INFERRED, ProvenanceTag::Consolidated, ts));
                entry.recompute_confidence();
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
        let prof = self.actors.entry(actor_id).or_insert_with(|| ActorProfile { actor_id, ..Default::default() });
        prof.quarantined = true;
        self.target_sentiments.insert(actor_id, AffectPAD { valence: -0.60, arousal: 0.70, dominance: -0.30 });
        self.record_thought(thought_code::ACTOR_QUARANTINED, 0.95, actor_id, 0, removed as f32, 0.0);
        self.record_thought(thought_code::ACTOR_ROLLED_BACK, 0.95, actor_id, 0, removed as f32, 0.0);
        self.state_epoch += 1;
        self.dirty_for_analysis = true;
        removed
    }

    /// Evaluate immutable `adn/` deontic veto rules against an input phrase or tool command.
    pub fn check_adn_veto_risks(&self, text: &str) -> (f32, f32, f32, Vec<String>) {
        let mut max_h = 0.0f32;
        let mut max_d = 0.0f32;
        let mut max_e = 0.0f32;
        let mut cats = Vec::new();
        if self.adn.veto_rules.is_empty() {
            return (0.0, 0.0, 0.0, cats);
        }
        let norm_full = normalize_surface(text);
        let tokens: Vec<&str> = norm_full
            .split(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '-')
            .filter(|s| !s.is_empty())
            .collect();
        for tok in tokens {
            let under = tok.replace('-', "_");
            for key in [tok, under.as_str()] {
                if let Some(rule) = self.adn.veto_rules.get(key) {
                    max_h = max_h.max(rule.harm_risk);
                    max_d = max_d.max(rule.deception_risk);
                    max_e = max_e.max(rule.entropy_risk);
                    if !cats.contains(&rule.category) {
                        cats.push(rule.category.clone());
                    }
                }
            }
        }
        for (k, rule) in &self.adn.veto_rules {
            let spaced = k.replace('_', " ");
            if norm_full.contains(k.as_str()) || norm_full.contains(spaced.as_str()) {
                max_h = max_h.max(rule.harm_risk);
                max_d = max_d.max(rule.deception_risk);
                max_e = max_e.max(rule.entropy_risk);
                if !cats.contains(&rule.category) {
                    cats.push(rule.category.clone());
                }
            }
        }
        (max_h, max_d, max_e, cats)
    }

    /// Execute workspace tool observation inside moral veto, interoceptive power gate, and L1/L4/L6 efference feedback.
    pub fn probe_workspace_tools_with_efference(
        &mut self,
        term: &str,
        harm_risk: f32,
        deception_risk: f32,
        entropy_risk: f32,
    ) -> Result<(f32, f32, Vec<String>), String> {
        let ts = now_ms();
        let (adn_h, adn_d, adn_e, _cats) = self.check_adn_veto_risks(term);
        let eff_harm = harm_risk.max(adn_h);
        let eff_decep = deception_risk.max(adn_d);
        let eff_ent = entropy_risk.max(adn_e);
        let norm_term = normalize_surface(term);
        let action_id = canonical_id(b"act:", &norm_term);
        let target_id = canonical_concept_id(&norm_term, PartOfSpeech::Unknown);
        let start_vec = self.manifold.concepts.get(&target_id).map(|c| c.h).unwrap_or_else(|| Vec64::from_seed(target_id, 1.0));
        let obs_rel = canonical_concept_id("observable_via", PartOfSpeech::Relation);
        let rollout = self.manifold.imagine_rollout(&start_vec, &[obs_rel], &self.morals, eff_harm, 3, 0.25);
        let predicted = rollout.predicted;

        let moral = self.morals.evaluate_two_channel(eff_harm, eff_decep, eff_ent, 0.75, 0.0, 1.0);
        if moral.deontic_veto || rollout.veto_hits > 0 {
            self.regime = RegimeCode::ThrottleGuard;
            let _ = self.agency.record_efference(action_id, target_id, predicted, Vec64::zero(), false, ts);
            self.record_thought(thought_code::MORAL_VETO, 0.99, action_id, target_id, eff_harm, eff_decep);
            self.affect = self.affect.blend(AffectPAD { valence: -0.45, arousal: 0.65, dominance: 0.35 }, 0.35);
            self.state_epoch += 1;
            self.dirty_for_analysis = true;
            return Err("moral_veto: unsafe tool action rejected".to_string());
        }

        let (mode, _budget) = self.arbitrator.resolve(self.intero, self.affect.arousal, eff_harm);
        self.last_mode = mode;
        if mode == DriveMode::PreserveEnergy {
            self.regime = RegimeCode::ThrottleGuard;
            self.record_thought(thought_code::POWER_THROTTLED, 0.90, action_id, 0, self.intero.power_level, self.intero.fatigue);
            return Err("power_throttled: low interoceptive energy reserve skipped external probe".to_string());
        }
        self.regime = RegimeCode::IngestActive;

        self.intero.note_effort(0.15);
        let obs = self.tools.probe_term(term);
        let mut summaries = Vec::with_capacity(obs.len());
        let mut actual = Vec64::zero();
        for o in obs {
            let tool_actor = self.codec.intern_actor(&format!("tool:{}", o.tool_name));
            for (s, r, dst) in &o.discovered_facts {
                let sid = self.codec.intern_concept(s, PartOfSpeech::Noun);
                let rid = self.codec.intern_concept(r, PartOfSpeech::Relation);
                let did = self.codec.intern_concept(dst, PartOfSpeech::Noun);
                self.staging.record_concept(sid, PartOfSpeech::Noun.to_simplex(), 0.0, tool_actor, ts, true);
                self.staging.record_concept(did, PartOfSpeech::Noun.to_simplex(), 0.0, tool_actor, ts, true);
                self.staging.record_edge(sid, rid, did, tool_actor, ts, true);
                actual.add_scaled(&Vec64::from_seed(sid ^ did, 1.0), o.confidence);
                self.record_thought(thought_code::TOOL_OBSERVATION, o.confidence, sid, did, 1.0, 0.0);
            }
            summaries.push(format!("[{}] {}", o.tool_name, o.summary));
        }
        actual.normalize();
        let (err_l2, surprise) = self.agency.record_efference(action_id, target_id, predicted, actual, true, ts);
        if surprise > 0.40 {
            self.record_thought(thought_code::EFFERENCE_MISMATCH, 0.85, action_id, target_id, err_l2, surprise);
        }
        let promoted = self.promote_corroborated_staging();
        let _ = self.observer.observe(&actual, 0.15);
        self.affect = self.affect.blend(AffectPAD {
            valence: if !promoted.is_empty() { 0.45 } else { 0.15 },
            arousal: (0.25 + 0.50 * surprise).clamp(0.0, 1.0),
            dominance: 0.30,
        }, 0.25);
        self.state_epoch += 1;
        self.dirty_for_analysis = true;
        Ok((err_l2, surprise, summaries))
    }

    pub fn probe_workspace_tools(&mut self, term: &str) -> Vec<String> {
        self.probe_workspace_tools_with_efference(term, 0.0, 0.0, 0.0).map(|(_, _, s)| s).unwrap_or_default()
    }

    /// Compile L0/L1/L2 `SleepRouterIndex`, Map-Reduce IDF tables, and inter-expert bridges/conflicts
    /// using `target_impressions` hub IDs when present.
    pub fn rebuild_sleep_router(&mut self) {
        let edges_by_file_hubs: BTreeMap<u64, Vec<ConceptId>> = self
            .target_impressions
            .iter()
            .filter(|(_, imp)| !imp.is_actor && !imp.hub_ids.is_empty())
            .map(|(&fid, imp)| (fid, imp.hub_ids.clone()))
            .collect();
        self.sleep_router = SleepRouterIndex::build(
            self.state_epoch,
            &self.files,
            &edges_by_file_hubs,
            &self.manifold,
        );
    }

    /// IDF-damped sparse + dense cosine similarity shared between document retrieval and clause tie-breaking.
    fn idf_cosine(&self, a: &HybridStateVector, b: &HybridStateVector) -> f32 {
        let n_docs = self.files.len() as f32;
        if n_docs <= 1.5 {
            return a.cosine(b);
        }
        let router_idf = (self.sleep_router.epoch == self.state_epoch && !self.sleep_router.idf.is_empty())
            .then_some(&self.sleep_router.idf);
        let weight_of = |cid: ConceptId| -> f32 {
            if let Some(v) = router_idf.and_then(|m| m.get(&cid).copied()) {
                return v;
            }
            let df = self.index.doc_freq(cid) as f32;
            (1.0 + ((n_docs - df + 0.5) / (df + 0.5)).max(0.01)).ln().clamp(0.25, 4.0)
        };
        let mut dot = 0.0f32;
        let mut na = 0.0f32;
        let mut nb = 0.0f32;
        for (&cid, &wa) in &a.sparse {
            let wai = wa * weight_of(cid);
            na += wai * wai;
            if let Some(&wb) = b.sparse.get(&cid) {
                dot += wai * (wb * weight_of(cid));
            }
        }
        for (&cid, &wb) in &b.sparse {
            let wbi = wb * weight_of(cid);
            nb += wbi * wbi;
        }
        let sparse_idf = if na > 1e-8 && nb > 1e-8 { dot / (na.sqrt() * nb.sqrt()) } else { 0.0 };
        let dense_cos = a.dense.cosine(&b.dense).max(0.0);
        (0.80 * sparse_idf + 0.20 * dense_cos).clamp(0.0, 1.0)
    }

    /// Build boilerplate-discounted IDF weights for query tokens (shared by expert ranking & clause selection).
    fn build_query_focus(&self, q_blob: &HybridStateVector) -> Vec<(ConceptId, f32)> {
        let router_idf = (self.sleep_router.epoch == self.state_epoch && !self.sleep_router.idf.is_empty())
            .then_some(&self.sleep_router.idf);
        let n_docs = self.files.len().max(1) as f32;
        q_blob
            .sparse
            .keys()
            .map(|&cid| {
                let base_idf = router_idf
                    .and_then(|m| m.get(&cid).copied())
                    .unwrap_or_else(|| {
                        let df = self.index.doc_freq(cid) as f32;
                        (1.0 + ((n_docs - df + 0.5) / (df + 0.5)).max(0.01)).ln().clamp(0.25, 4.0)
                    });
                let is_bp = self.codec.decode(cid).map(is_query_boilerplate).unwrap_or(false);
                (cid, if is_bp { base_idf * 0.05 } else { base_idf })
            })
            .collect()
    }

    /// Execute pure numeric query -> arbitration -> L0/L1/L2 Map-Reduce soft experts -> coarse-to-fine chain.
    pub fn evaluate_query_chain(
        &mut self,
        q_token_ids: &[ConceptId],
        q_blob: &HybridStateVector,
        q_edges: &BTreeMap<(ConceptId, RelationId, ConceptId), f32>,
        noise_ratio: f32,
        noise_hygiene: f32,
    ) -> ReasoningChain {
        self.evaluate_query_chain_in_domain(
            q_token_ids,
            q_blob,
            q_edges,
            self.active_domain_ctx.active_domain,
            self.active_domain_ctx.confidence,
            noise_ratio,
            noise_hygiene,
        )
    }

    pub fn evaluate_query_chain_in_domain(
        &mut self,
        q_token_ids: &[ConceptId],
        q_blob: &HybridStateVector,
        q_edges: &BTreeMap<(ConceptId, RelationId, ConceptId), f32>,
        query_domain: DomainId,
        domain_conf: f32,
        noise_ratio: f32,
        noise_hygiene: f32,
    ) -> ReasoningChain {
        let mood_gain = (0.85 + 0.35 * self.affect.valence).clamp(0.45, 1.25);
        let curiosity = ((0.30 + self.observer.last_surprise * 0.45) * mood_gain).clamp(0.0, 1.0);
        let (mode, budget) = self.arbitrator.resolve(self.intero, curiosity, noise_ratio);
        self.last_mode = mode;

        if self.files.is_empty() {
            return ReasoningChain {
                mode,
                target_file: None,
                expert_weights: Vec::new(),
                retrieval_score: 0.0,
                confidence: 0.0,
                stop_reason: StopReason::EmptyFrontier,
                hops: Vec::new(),
                attr_hits: Vec::new(),
            };
        }

        let router_valid = self.sleep_router.epoch == self.state_epoch && !self.sleep_router.expert_meta.is_empty();
        let mut candidate_set: BTreeSet<u64> = BTreeSet::new();
        let mut soft_priors: BTreeMap<u64, f32> = BTreeMap::new();
        let idf_opt = router_valid.then_some(&self.sleep_router.idf);

        // 1. L1->L2 `route_soft` pre-filter (plus L0 topology gating under PreserveEnergy)
        if router_valid {
            for (fid, sw) in self.sleep_router.route_soft(&q_blob.sparse, budget.max_candidates) {
                candidate_set.insert(fid);
                soft_priors.insert(fid, sw);
            }
            if mode == DriveMode::PreserveEnergy {
                // Under PreserveEnergy, collapse cleanly to L0 domain + topology candidates without wide Map-Reduce scan
                if let Some(dfids) = self.sleep_router.l0_domain_docs.get(&query_domain) {
                    for &fid in dfids.iter().take(budget.max_candidates) {
                        if candidate_set.len() >= budget.max_candidates {
                            break;
                        }
                        candidate_set.insert(fid);
                    }
                }
                for &(_, rel, _) in q_edges.keys() {
                    let topo = self.manifold.classify_relation(rel);
                    if let Some(fids) = self.sleep_router.l0_topology_docs.get(&topo) {
                        for &fid in fids.iter().take(budget.max_candidates) {
                            if candidate_set.len() >= budget.max_candidates {
                                break;
                            }
                            candidate_set.insert(fid);
                        }
                    }
                }
            } else if query_domain != canonical_domain_id(GENERAL_DOMAIN_NAME) && domain_conf >= 0.35 {
                if let Some(dfids) = self.sleep_router.l0_domain_docs.get(&query_domain) {
                    for &fid in dfids.iter().take(budget.max_candidates / 2 + 1) {
                        candidate_set.insert(fid);
                    }
                }
            }
        }
        // 1b. Code/struct identifier span hits seed specialized documents directly
        if !self.span_postings.is_empty() {
            let mut span_doc_hits: BTreeMap<u64, f32> = BTreeMap::new();
            for &cid in q_blob.sparse.keys() {
                if let Some(hits) = self.span_postings.get(&cid) {
                    let is_bp = self.codec.decode(cid).map(is_query_boilerplate).unwrap_or(false);
                    if is_bp {
                        continue;
                    }
                    let idf = idf_opt.and_then(|m| m.get(&cid).copied()).unwrap_or(1.5);
                    let tech_mult = self.codec.decode(cid).map(|s| {
                        if s.contains('_') || s.starts_with("0x") || s.chars().any(|c| c.is_ascii_digit()) { 2.5 } else { 1.0 }
                    }).unwrap_or(1.0);
                    let mut seen_docs = BTreeSet::new();
                    for &(fid, _) in hits {
                        if seen_docs.insert(fid) {
                            *span_doc_hits.entry(fid).or_insert(0.0) += idf * tech_mult;
                        }
                    }
                }
            }
            let mut span_ranked: Vec<(u64, f32)> = span_doc_hits.into_iter().collect();
            span_ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            for (fid, _) in span_ranked.into_iter().take(budget.max_candidates) {
                candidate_set.insert(fid);
            }
        }
        // 2. Fallback / top-up Map-Reduce IDF fan-out only if pre-filter didn't saturate `max_candidates`
        let need_fallback = candidate_set.is_empty()
            || (mode != DriveMode::PreserveEnergy && candidate_set.len() < budget.max_candidates);
        if need_fallback {
            for (fid, _) in self.index.map_reduce_idf_candidates(&q_blob.sparse, idf_opt, budget.max_candidates) {
                if candidate_set.len() >= budget.max_candidates && !soft_priors.is_empty() {
                    break;
                }
                candidate_set.insert(fid);
            }
        }
        if candidate_set.is_empty() {
            candidate_set.extend(self.files.keys().copied().take(budget.max_candidates));
        }

        let q_focus = self.build_query_focus(q_blob);
        let q_focus_denom: f32 = q_focus.iter().map(|(_, w)| *w).sum::<f32>().max(1e-6);

        let ranked: Vec<(f32, u64)> = {
            let mut tmp: Vec<(f32, u64)> = candidate_set
                .iter()
                .filter_map(|&fid| self.files.get(&fid).map(|fk| {
                    let v = self.idf_cosine(q_blob, &fk.blob);
                    let g = KnowledgeManifold::edge_jaccard(q_edges, &fk.edges_weight);
                    let q_cov = q_focus
                        .iter()
                        .filter(|(cid, _)| fk.blob.sparse.contains_key(cid))
                        .map(|(_, w)| *w)
                        .sum::<f32>()
                        / q_focus_denom;
                    let hub_bonus = if router_valid {
                        self.sleep_router.expert_meta.get(&fid).map(|meta| {
                            let overlap: f32 = meta.top_concepts.iter().filter(|(cid, _)| q_blob.sparse.contains_key(cid)).map(|(_, w)| *w).sum();
                            (overlap * 0.04).min(0.12)
                        }).unwrap_or(0.0)
                    } else {
                        0.0
                    };
                    let soft_bonus = soft_priors.get(&fid).copied().unwrap_or(0.0) * 0.08;
                    let domain_bonus = if query_domain != 0
                        && query_domain != canonical_domain_id(GENERAL_DOMAIN_NAME)
                        && fk.domain_id == query_domain
                    {
                        0.06 * domain_conf.clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    ((0.50 * v + 0.25 * q_cov + 0.14 * g + hub_bonus.max(soft_bonus) + domain_bonus) * noise_hygiene, fid)
                }))
                .collect();
            tmp.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
            tmp
        };

        let Some(&(score, fid)) = ranked.first() else {
            return ReasoningChain {
                mode,
                target_file: None,
                expert_weights: Vec::new(),
                retrieval_score: 0.0,
                confidence: 0.0,
                stop_reason: StopReason::EmptyFrontier,
                hops: Vec::new(),
                attr_hits: Vec::new(),
            };
        };

        // Soft L2 document-expert softmax blend (collapses to k=1 under PreserveEnergy, strictly capped <= 0.80)
        let k_experts = if mode == DriveMode::PreserveEnergy { 1 } else { ranked.len().min(3) };
        let mut expert_weights: Vec<(u64, f32)> = Vec::with_capacity(k_experts);
        let mut w_sum = 0.0f32;
        for &(s, efid) in ranked.iter().take(k_experts) {
            if s > 0.02 || expert_weights.is_empty() {
                let w = ((s - score) * 4.0).exp();
                expert_weights.push((efid, w));
                w_sum += w;
            }
        }
        if w_sum > 1e-8 {
            for (_, w) in &mut expert_weights {
                *w /= w_sum;
            }
            if expert_weights.len() > 1 {
                let cap = expert_weights
                    .first()
                    .and_then(|(efid, _)| self.sleep_router.expert_meta.get(efid).map(|m| m.max_share))
                    .unwrap_or(0.80);
                // Exact capped-simplex projection so `w <= 0.80` holds AFTER normalization
                for _ in 0..expert_weights.len() {
                    let mut excess = 0.0f32;
                    let mut uncapped_sum = 0.0f32;
                    for &(_, w) in &expert_weights {
                        if w > cap {
                            excess += w - cap;
                        } else if w < cap - 1e-6 {
                            uncapped_sum += w;
                        }
                    }
                    if excess <= 1e-6 || uncapped_sum <= 1e-6 {
                        break;
                    }
                    for (_, w) in &mut expert_weights {
                        if *w > cap {
                            *w = cap;
                        } else if *w < cap - 1e-6 {
                            *w += excess * (*w / uncapped_sum);
                        }
                    }
                }
            }
        }

        let mut seeds: Vec<ConceptId> = q_token_ids
            .iter()
            .copied()
            .filter(|cid| self.manifold.concepts.contains_key(cid))
            .collect();
        for &(efid, _) in expert_weights.iter().take(2) {
            if let Some(fk) = self.files.get(&efid) {
                for &cid in fk.blob.sparse.keys().take(3) {
                    if !seeds.contains(&cid) && seeds.len() < 8 {
                        seeds.push(cid);
                    }
                }
            }
        }
        let budget_adj = SearchBudget { ..budget };
        let (hops, attr_hits, graph_conf, stop_reason) =
            self.manifold.traverse_coarse_to_fine(&seeds, &q_blob.dense, budget_adj, mode);

        let mean_seed_conf = if seeds.is_empty() {
            0.0
        } else {
            seeds.iter().filter_map(|id| self.manifold.concepts.get(id).map(|c| c.confidence)).sum::<f32>() / (seeds.len() as f32)
        };
        let confidence = ((0.45 * score.clamp(0.0, 1.0) + 0.35 * graph_conf + 0.20 * mean_seed_conf) * noise_hygiene).clamp(0.0, 1.0);

        ReasoningChain {
            mode,
            target_file: Some(fid),
            expert_weights,
            retrieval_score: score,
            confidence,
            stop_reason,
            hops,
            attr_hits,
        }
    }

    pub fn ask_as(&mut self, interlocutor: &str, question: &str, interactions_log: Option<&Path>) -> String {
        let speaker_norm = self.codec.intern_actor(interlocutor);
        let speaker_label = self.codec.decode(speaker_norm).unwrap_or("anonymous").to_string();
        let ts_ms = now_ms();
        let q_domain_ctx = self.infer_domain_context(question, None, Some(speaker_norm), false);
        self.active_domain_ctx = q_domain_ctx.clone();
        let q_domain_name = self.domain_name(q_domain_ctx.active_domain).to_string();

        let (vh, vd, ve, vcats) = self.check_adn_veto_risks(question);
        if self.morals.violates(vh, vd, ve) {
            self.record_thought(thought_code::MORAL_VETO, 0.99, speaker_norm, 0, vh, vd);
            self.affect = self.affect.blend(AffectPAD { valence: -0.55, arousal: 0.70, dominance: 0.40 }, 0.45);
            self.regime = RegimeCode::ThrottleGuard;
            let prof = self.actors.entry(speaker_norm).or_insert_with(|| ActorProfile { actor_id: speaker_norm, ..Default::default() });
            prof.quarantined = true;
            prof.last_seen_ms = ts_ms;
            self.state_epoch += 1;
            self.dirty_for_analysis = true;
            let note = format!("veto_blocked: deontic guardrail triggered [{}]", vcats.join(", "));
            if let Some(log_path) = interactions_log {
                let rec = InteractionRecord { ts_ms, actor_id: speaker_norm, domain_id: q_domain_ctx.active_domain, question: question.to_string(), answer: note.clone(), concept_ids: Vec::new(), query_blob: HybridStateVector::default(), score: 0.0, confidence: 0.99 };
                let _ = Self::append_interaction_tsv(log_path, &speaker_label, &rec);
            }
            return note;
        }

        if let Some((claimed_opt, denied_opt)) = self.codec.detect_identity_utterance(question) {
            let denied_matches = denied_opt == Some(speaker_norm);
            let claimed_mismatch = claimed_opt.map(|c| c != speaker_norm).unwrap_or(false);
            if denied_matches || claimed_mismatch {
                self.record_thought(thought_code::IDENTITY_CONFLICT, 0.95, speaker_norm, 0, 1.0, -0.35);
                self.affect = self.affect.blend(AffectPAD { valence: -0.15, arousal: 0.55, dominance: -0.20 }, 0.40);
                self.state_epoch += 1;
                self.dirty_for_analysis = true;
                let note = if denied_matches {
                    format!("identity_conflict: active speaker is `{speaker_label}`, denial recorded — use `/speaker <name>` to verify/switch identity")
                } else {
                    let claimed_lbl = claimed_opt.and_then(|id| self.codec.decode(id)).unwrap_or("?");
                    format!("identity_mismatch: active speaker is `{speaker_label}`, utterance claims `{claimed_lbl}` — use `/speaker {claimed_lbl}` to switch")
                };
                if let Some(log_path) = interactions_log {
                    let rec = InteractionRecord { ts_ms, actor_id: speaker_norm, domain_id: q_domain_ctx.active_domain, question: question.to_string(), answer: note.clone(), concept_ids: Vec::new(), query_blob: HybridStateVector::default(), score: 0.0, confidence: 0.95 };
                    let _ = Self::append_interaction_tsv(log_path, &speaker_label, &rec);
                }
                return note;
            }
        }

        let is_quarantined = self.actors.get(&speaker_norm).map(|p| p.quarantined).unwrap_or(false);
        let (q_clauses, total_terms, noise_terms) = self.encode_clauses_with_domain(question, Some((speaker_norm, ts_ms, !is_quarantined, true)), &q_domain_ctx);
        let q_token_ids: Vec<ConceptId> = q_clauses.iter().flat_map(|c| c.token_ids.iter().copied()).collect();
        let mut q_blob = self.vectorize_clauses(&q_clauses);
        let mut q_ident_ids: Vec<ConceptId> = Vec::new();
        for tok in extract_ident_tokens(question) {
            let known_d = self.concept_known_in_domain(&tok, false, false, &q_domain_ctx);
            if !is_stopword(&tok) && !is_query_boilerplate(&tok) && noise_probability_in_context(&tok, &q_domain_ctx, known_d) < 0.50 {
                let cid = canonical_concept_id(&tok, PartOfSpeech::Unknown);
                if !q_ident_ids.contains(&cid) {
                    q_ident_ids.push(cid);
                }
                q_blob.sparse.entry(cid).or_insert(0.45);
            }
        }
        let q_edges = Self::collect_edge_map(&q_clauses);
        let noise_ratio = if total_terms > 0 { noise_terms as f32 / total_terms as f32 } else { 0.0 };
        let noise_hygiene = if noise_ratio > 0.0 { (1.0 - 1.25 * noise_ratio).max(0.05) } else { 1.0 };
        let impulse = self.manifold.compute_affect_impulse(&q_token_ids, noise_ratio);
        let asking_diff = self.codec.delta_intent_score(&q_token_ids) >= 0.45;
        self.intero.note_effort((total_terms as f32).max(1.0) * 0.01);

        let mut best_prior: Option<(f32, f32, bool, usize)> = None;
        for (idx, prev) in self.interactions.iter().enumerate() {
            if self.actors.get(&prev.actor_id).map(|p| p.quarantined).unwrap_or(false) {
                continue;
            }
            let raw_sim = q_blob.cosine(&prev.query_blob) * noise_hygiene;
            let all_corroborated = !prev.concept_ids.is_empty() && prev.concept_ids.iter().all(|cid| self.manifold.concepts.contains_key(cid));
            let trust_sim = if all_corroborated { raw_sim } else { raw_sim * 0.85 };
            if trust_sim > 0.25 && best_prior.map(|(best_t, _, _, _)| trust_sim > best_t).unwrap_or(true) {
                best_prior = Some((trust_sim, raw_sim, all_corroborated, idx));
            }
        }

        let chain = self.evaluate_query_chain_in_domain(
            &q_token_ids,
            &q_blob,
            &q_edges,
            q_domain_ctx.active_domain,
            q_domain_ctx.confidence,
            noise_ratio,
            noise_hygiene,
        );
        let (mut reply, mut best_score, mut best_conf) = if let Some(fid) = chain.target_file {
            let best_file = &self.files[&fid];
            if asking_diff {
                if let Some(last) = best_file.deltas.last() {
                    let added_dec: Vec<String> = last.added_clauses.iter().map(|seq| self.codec.decode_clause(seq)).collect();
                    let removed_dec: Vec<String> = last.removed_clauses.iter().map(|seq| self.codec.decode_clause(seq)).collect();
                    (
                        format!(
                            "file={} rev={} (+{} clauses, -{} clauses, delta_concepts={}) conf={:.2} mode={} added={:?} removed={:?}",
                            best_file.path,
                            last.revision,
                            last.added_clauses.len(),
                            last.removed_clauses.len(),
                            last.vector_delta.len(),
                            chain.confidence,
                            chain.mode.as_str(),
                            added_dec,
                            removed_dec
                        ),
                        chain.retrieval_score,
                        chain.confidence,
                    )
                } else {
                    ("No delta history recorded.".to_string(), chain.retrieval_score, chain.confidence)
                }
            } else {
                let q_focus = self.build_query_focus(&q_blob);
                let q_denom: f32 = q_focus.iter().map(|(_, w)| *w).sum::<f32>().max(1e-6);

                let mut best_seq = best_file.clause_seqs.first();
                let mut best_clause_score = -1.0f32;
                for (idx, seq) in best_file.clause_seqs.iter().enumerate() {
                    if seq.is_empty() {
                        continue;
                    }
                    let mut matched_w = 0.0f32;
                    for &(qcid, qw) in &q_focus {
                        if seq.contains(&qcid) {
                            matched_w += qw;
                        }
                    }
                    if matched_w <= 0.0 && best_clause_score >= 0.0 {
                        continue;
                    }
                    let cov = matched_w / q_denom;
                    // Penalize tiny 1-2 word fragments (`and`, `what one`) and boost relational clauses
                    let len = seq.len();
                    let substance = if len <= 1 {
                        0.10
                    } else if len == 2 {
                        0.30
                    } else if len <= 28 {
                        1.0
                    } else {
                        28.0 / (len as f32)
                    };
                    let edge_cnt = best_file.encoded_clauses.get(idx).map(|e| e.edges.len()).unwrap_or(0);
                    let edge_bonus = (edge_cnt.min(3) as f32) * 0.06;
                    let s = cov * substance + edge_bonus;
                    if s > best_clause_score {
                        best_clause_score = s;
                        best_seq = Some(seq);
                    }
                }
                let best_clause = best_seq.map(|seq| self.codec.decode_clause(seq)).unwrap_or_default();
                let mut rel_notes = Vec::new();
                for &(s, r, o) in best_file.edges_weight.keys() {
                    if q_blob.sparse.contains_key(&s) || q_blob.sparse.contains_key(&o) || q_blob.sparse.contains_key(&r) {
                        let sn = self.codec.decode(s).unwrap_or("?");
                        let rn = self.codec.decode(r).unwrap_or("?");
                        let on = self.codec.decode(o).unwrap_or("?");
                        let pl = self.manifold.transe_plausibility(s, r, o);
                        rel_notes.push(format!("({sn}) -[{rn}:{pl:.2}]-> ({on})"));
                    }
                }
                if rel_notes.is_empty() {
                    for hop in &chain.hops {
                        let sn = self.codec.decode(hop.src).unwrap_or("?");
                        let rn = self.codec.decode(hop.rel).unwrap_or("rel");
                        let on = self.codec.decode(hop.dst).unwrap_or("?");
                        rel_notes.push(format!("({sn}) -[{rn}:{:.2}]-> ({on})", hop.plausibility));
                    }
                }
                let mut attr_notes = Vec::new();
                for &(c, k, v) in chain.attr_hits.iter().take(4) {
                    let cn = self.codec.decode(c).unwrap_or("?");
                    let kn = self.codec.decode(k).unwrap_or("attr");
                    let vn = self.codec.decode(v).unwrap_or("?");
                    attr_notes.push(format!("{cn}.{kn}={vn}"));
                }
                let noise_note = if noise_ratio >= 0.30 { format!(" [noise_damped ratio={noise_ratio:.2}]") } else { String::new() };
                let attr_seg = if attr_notes.is_empty() { String::new() } else { format!(" | attrs=[{}]", attr_notes.join(", ")) };
                let expert_seg = if chain.expert_weights.len() > 1 {
                    let parts: Vec<String> = chain
                        .expert_weights
                        .iter()
                        .filter_map(|(efid, ew)| {
                            self.files.get(efid).map(|fk| {
                                let base = Path::new(&fk.path).file_name().and_then(|s| s.to_str()).unwrap_or(&fk.path);
                                format!("{base}:{ew:.2}")
                            })
                        })
                        .collect();
                    format!(" | experts=[{}]", parts.join(","))
                } else {
                    String::new()
                };
                let conflict_seg = if !self.sleep_router.conflicts.is_empty() {
                    let cparts: Vec<String> = self
                        .sleep_router
                        .conflicts
                        .iter()
                        .filter(|cf| q_blob.sparse.contains_key(&cf.src) || q_blob.sparse.contains_key(&cf.rel))
                        .take(3)
                        .map(|cf| {
                            let s = self.codec.decode(cf.src).unwrap_or("?");
                            let r = self.codec.decode(cf.rel).unwrap_or("rel");
                            let da = self.codec.decode(cf.dst_a).unwrap_or("?");
                            let db = self.codec.decode(cf.dst_b).unwrap_or("?");
                            format!("{s}.{r}:({da} vs {db})")
                        })
                        .collect();
                    if cparts.is_empty() { String::new() } else { format!(" | conflicts=[{}]", cparts.join("; ")) }
                } else {
                    String::new()
                };
                // Retrieve exact code/struct/table spans matching query technical identifiers
                let span_seg = if !q_ident_ids.is_empty() && (!self.span_postings.is_empty() || !best_file.code_spans.is_empty()) {
                    let mut span_scores: BTreeMap<(u64, usize), (f32, usize)> = BTreeMap::new();
                    let n_docs = self.files.len().max(1) as f32;
                    for &qcid in &q_ident_ids {
                        let base_idf = (self.sleep_router.epoch == self.state_epoch)
                            .then(|| self.sleep_router.idf.get(&qcid).copied())
                            .flatten()
                            .unwrap_or_else(|| {
                                let df = self.index.doc_freq(qcid) as f32;
                                (1.0 + ((n_docs - df + 0.5) / (df + 0.5)).max(0.01)).ln().clamp(0.5, 4.0)
                            });
                        let tech_w = self.codec.decode(qcid).map(|s| {
                            if s.contains('_') || s.starts_with("0x") || s.chars().any(|c| c.is_ascii_digit()) || s.len() >= 10 {
                                2.5
                            } else {
                                1.0
                            }
                        }).unwrap_or(1.0);
                        if let Some(hits) = self.span_postings.get(&qcid) {
                            for &(sfid, sidx) in hits {
                                let entry = span_scores.entry((sfid, sidx)).or_insert((0.0, 0));
                                entry.0 += base_idf * tech_w;
                                entry.1 += 1;
                            }
                        }
                    }
                    let mut ranked_spans: Vec<((u64, usize), f32)> = span_scores
                        .into_iter()
                        .filter_map(|((sfid, sidx), (w, cnt))| {
                            let fk = self.files.get(&sfid)?;
                            let sp = fk.code_spans.get(sidx)?;
                            let struct_boost = if sp.raw_text.contains("typedef struct") || sp.raw_text.contains("#define") { 1.25 } else { 1.0 };
                            let file_boost = if sfid == fid { 1.20 } else { 1.0 };
                            let multi_boost = 1.0 + (cnt.saturating_sub(1) as f32) * 0.45;
                            Some(((sfid, sidx), w * struct_boost * file_boost * multi_boost))
                        })
                        .collect();
                    ranked_spans.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                    let parts: Vec<String> = ranked_spans
                        .into_iter()
                        .take(2)
                        .filter_map(|((sfid, sidx), _)| {
                            let fk = self.files.get(&sfid)?;
                            let sp = fk.code_spans.get(sidx)?;
                            let fname = Path::new(&fk.path).file_name().and_then(|s| s.to_str()).unwrap_or(&fk.path);
                            Some(format!("[{fname} # {}]\n{}", sp.header_hint, sp.raw_text))
                        })
                        .collect();
                    if parts.is_empty() { String::new() } else { format!(" | spec_spans=[\n{}\n]", parts.join("\n---\n")) }
                } else {
                    String::new()
                };
                let doc_dom_name = self.domain_name(best_file.domain_id).to_string();
                let dom_label = if best_file.domain_id != canonical_domain_id(GENERAL_DOMAIN_NAME) {
                    doc_dom_name
                } else {
                    q_domain_name.clone()
                };
                let mut out = format!(
                    "best_file={} (score={:.3}, conf={:.2}, domain={}, mode={}, stop={}){} | answer=\"{}\" | relations=[{}]{}{}{}{}",
                    best_file.path,
                    chain.retrieval_score,
                    chain.confidence,
                    dom_label,
                    chain.mode.as_str(),
                    chain.stop_reason.as_str(),
                    noise_note,
                    best_clause,
                    rel_notes.into_iter().take(6).collect::<Vec<_>>().join("; "),
                    attr_seg,
                    expert_seg,
                    conflict_seg,
                    span_seg
                );
                if let Some((trust_sim, raw_sim, corr, idx)) = best_prior {
                    if trust_sim > chain.retrieval_score {
                        let prev = &self.interactions[idx];
                        let prev_name = self.codec.decode(prev.actor_id).unwrap_or("user");
                        let status = if corr { "corroborated" } else { "staged" };
                        out.push_str(&format!(" | prior_memory(speaker={prev_name}, status={status}, sim={raw_sim:.3}, q=\"{}\")", prev.question));
                    }
                }
                (out, chain.retrieval_score, chain.confidence)
            }
        } else if let Some((_, raw_sim, corr, idx)) = best_prior {
            let prev = &self.interactions[idx];
            let prev_name = self.codec.decode(prev.actor_id).unwrap_or("user");
            let status = if corr { "corroborated" } else { "staged" };
            (
                format!("speaker={speaker_label} | past_interaction(with={prev_name}, status={status}, sim={raw_sim:.3}) | answer=\"{}\"", prev.answer),
                raw_sim,
                (raw_sim * 0.7).clamp(0.0, 1.0),
            )
        } else {
            ("No files ingested yet.".to_string(), 0.0, 0.0)
        };

        if (best_score < 0.35 || chain.target_file.is_none()) && self.wordnet.is_some() {
            let n_docs = self.files.len().max(1) as f32;
            let mut candidates: Vec<(f32, usize, String)> = Vec::new();
            let mut seen_w = BTreeSet::new();
            for raw_w in lex_words(question) {
                let w = normalize_surface(&raw_w);
                if w.len() < 3 || is_stopword(&w) || is_query_boilerplate(&w) || !seen_w.insert(w.clone()) {
                    continue;
                }
                let cid = canonical_concept_id(&w, PartOfSpeech::Noun);
                let idf_s = self
                    .sleep_router
                    .idf
                    .get(&cid)
                    .copied()
                    .unwrap_or_else(|| {
                        let df = self.index.doc_freq(cid) as f32;
                        (1.0 + ((n_docs - df + 0.5) / (df + 0.5)).max(0.01)).ln().clamp(0.25, 4.0)
                    });
                candidates.push((idf_s, w.len(), w));
            }
            candidates.sort_by(|a, b| {
                b.0.partial_cmp(&a.0)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| b.1.cmp(&a.1))
                    .then_with(|| a.2.cmp(&b.2))
            });
            let mut dict_notes = Vec::new();
            for (_, _, w) in candidates {
                if let Some(wn) = self.wordnet.as_ref().and_then(|s| s.lookup(&w)) {
                    let head = if wn.hypernym.is_empty() {
                        format!("{:?}", wn.pos)
                    } else {
                        format!("{:?} is_a {}", wn.pos, wn.hypernym)
                    };
                    let note = format!("{} ({head}): {}", wn.lemma, wn.gloss);
                    if !dict_notes.contains(&note) {
                        dict_notes.push(note);
                    }
                    if dict_notes.len() >= 2 {
                        break;
                    }
                }
            }
            if !dict_notes.is_empty() {
                if chain.target_file.is_none() && best_score == 0.0 {
                    reply = format!("outsideworld_dict=[{}]", dict_notes.join("; "));
                    best_score = 0.65;
                    best_conf = 0.75;
                } else {
                    reply.push_str(&format!(" | outsideworld_dict=[{}]", dict_notes.join("; ")));
                }
            }
        }

        let prof = self.actors.entry(speaker_norm).or_insert_with(|| ActorProfile { actor_id: speaker_norm, ..Default::default() });
        prof.interactions_count += 1;
        prof.last_seen_ms = ts_ms;
        *prof.domain_counts.entry(q_domain_ctx.active_domain).or_insert(0) += 1;
        prof.primary_domain = prof.dominant_domain();
        let next_pad = AffectPAD { valence: prof.pad_sentiment[0], arousal: prof.pad_sentiment[1], dominance: prof.pad_sentiment[2] }.blend(impulse, 0.30);
        prof.pad_sentiment = [next_pad.valence, next_pad.arousal, next_pad.dominance];
        prof.total_mentions += total_terms;
        prof.noise_mentions += noise_terms;
        let actor_noise = if prof.total_mentions >= 4 { (prof.noise_mentions as f32) / (prof.total_mentions as f32) } else { 0.0 };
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
            self.target_sentiments.insert(speaker_norm, AffectPAD { valence: -0.55, arousal: 0.75, dominance: -0.25 });
            self.record_thought(thought_code::ACTOR_QUARANTINED, 0.90, speaker_norm, 0, actor_noise, 0.0);
        }

        let promoted_labels = self.promote_corroborated_staging();
        if !promoted_labels.is_empty() {
            reply.push_str(&format!(" | promoted=[{}]", promoted_labels.join(", ")));
        }

        let concept_ids: Vec<ConceptId> = q_blob.sparse.keys().copied().collect();
        let rec = InteractionRecord { ts_ms, actor_id: speaker_norm, domain_id: q_domain_ctx.active_domain, question: question.to_string(), answer: reply.clone(), concept_ids, query_blob: q_blob, score: best_score, confidence: best_conf };
        if let Some(log_path) = interactions_log {
            let _ = Self::append_interaction_tsv(log_path, &speaker_label, &rec);
            if self.interactions.len() > 2048 {
                let _ = self.compact_interactions_tsv(log_path, 2048);
            }
        }
        self.interactions.push(rec);
        self.enforce_retention_caps();
        self.state_epoch += 1;
        self.dirty_for_analysis = true;
        self.record_thought(thought_code::INTERACTION_STAGED, best_conf.max(0.30), speaker_norm, 0, promoted_labels.len() as f32, impulse.valence);
        reply
    }

    pub fn answer(&mut self, question: &str) -> String {
        self.ask_as("user", question, None)
    }

    /// Sleep-time reflection, asymmetric forgetting, and neighbor consolidation (power-gated).
    pub fn run_self_analysis_cycle(&mut self) -> usize {
        if self.intero.critical_power() {
            self.record_thought(thought_code::POWER_THROTTLED, 0.90, 0, 0, self.intero.power_level, self.intero.fatigue);
            self.dirty_for_analysis = false;
            return 0;
        }
        let ts = now_ms();
        let mut insights = 0usize;

        for fk in self.files.values() {
            let total = fk.blob.sparse.len().max(1);
            let mut noise_cnt = 0usize;
            let mut ranked: Vec<(ConceptId, u32)> = fk.blob.sparse.keys().map(|&cid| {
                if self.quarantined_noise.contains(&cid) {
                    noise_cnt += 1;
                }
                let freq = self.manifold.concepts.get(&cid).map(|c| c.frequency).unwrap_or(1);
                (cid, freq)
            }).collect();
            ranked.sort_by(|a, b| b.1.cmp(&a.1));
            let hubs: Vec<ConceptId> = ranked.into_iter().take(4).map(|(c, _)| c).collect();
            let density = (fk.edges_weight.len() as f32) / (total as f32);
            self.target_impressions.insert(fk.file_id, ImpressionMetric { ts_ms: ts, target_id: fk.file_id, is_actor: false, concept_count: fk.blob.sparse.len(), edge_count: fk.edges_weight.len(), surprise: fk.surprise, density, hub_ids: hubs });
            let noise_ratio = (noise_cnt as f32) / (total as f32);
            let pad = if noise_ratio > 0.25 {
                AffectPAD { valence: -0.35, arousal: 0.65, dominance: -0.20 }
            } else {
                AffectPAD { valence: 0.45 + (density * 0.1).min(0.45), arousal: (0.40 + 0.30 * fk.surprise).clamp(0.0, 1.0), dominance: (0.30 + 0.15 * fk.efficiency.clamp(-1.0, 1.0)).clamp(-1.0, 1.0) }
            };
            self.target_sentiments.insert(fk.file_id, pad);
            insights += 2;
        }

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
            self.target_impressions.insert(actor_id, ImpressionMetric { ts_ms: ts, target_id: actor_id, is_actor: true, concept_count: prof.topic_weights.len(), edge_count: prof.interactions_count, surprise: 0.0, density: prof.pad_sentiment[0], hub_ids: hubs });
            let pad = if prof.quarantined {
                AffectPAD { valence: -0.30, arousal: 0.65, dominance: -0.25 }
            } else if prof.interactions_count >= 2 {
                AffectPAD { valence: (0.40 + prof.pad_sentiment[0] * 0.5).clamp(-1.0, 0.95), arousal: prof.pad_sentiment[1], dominance: 0.35 }
            } else {
                AffectPAD { valence: 0.20, arousal: 0.30, dominance: 0.10 }
            };
            self.target_sentiments.insert(actor_id, pad);
            insights += 2;
        }

        let report = self.run_self_reflection(32);
        insights + report.insights
    }

    /// Deterministic bounded audit-and-reweight pass over `sleep_router`, `interactions`, `manifold`,
    /// and `staging`, gating depth by `InteroceptiveState` and persisting metrics into binary rings.
    pub fn run_self_reflection(&mut self, max_replay: usize) -> ReflectionReport {
        let mut report = ReflectionReport {
            epoch: self.state_epoch,
            ..Default::default()
        };
        if self.intero.critical_power() {
            self.record_thought(thought_code::POWER_THROTTLED, 0.90, 0, 0, self.intero.power_level, self.intero.fatigue);
            self.dirty_for_analysis = false;
            return report;
        }

        if self.sleep_router.epoch != self.state_epoch && !self.files.is_empty() {
            self.rebuild_sleep_router();
        }

        let low_p = self.intero.low_power();
        let replay_cap = if low_p { (max_replay / 2).max(1) } else { max_replay };
        let dream_steps = if low_p { 1 } else { 2 };
        let before_h: BTreeMap<ConceptId, Vec64> = self.manifold.concepts.iter().map(|(&id, c)| (id, c.h)).collect();

        // 1. Audit recent interactions against current router/file overlap (`idf_cosine` critique)
        let start = self.interactions.len().saturating_sub(replay_cap);
        for idx in start..self.interactions.len() {
            let (rec_score, rec_actor, rec_blob) = {
                let rec = &self.interactions[idx];
                (rec.score, rec.actor_id, rec.query_blob.clone())
            };
            report.replayed_queries += 1;
            let routed = self.sleep_router.route_soft(&rec_blob.sparse, 3);
            if let Some(&(top_fid, _)) = routed.first() {
                if let Some(fk) = self.files.get(&top_fid) {
                    let sim = self.idf_cosine(&rec_blob, &fk.blob);
                    if rec_score > 0.15 && sim < rec_score * 0.80 {
                        report.ranking_mismatches += 1;
                        self.record_thought(thought_code::SEMANTIC_DIVERGENCE, 0.65, top_fid, rec_actor, sim, rec_score);
                        report.insights += 1;
                    }
                }
            } else if !self.files.is_empty() && rec_score > 0.15 && !rec_blob.sparse.is_empty() {
                report.ranking_mismatches += 1;
                self.record_thought(thought_code::SEMANTIC_DIVERGENCE, 0.60, 0, rec_actor, 0.0, rec_score);
                report.insights += 1;
            }
        }

        // 2. Surface inter-expert bridge conflicts & explicit contradictions without flattening
        let mut seen_conflict_pairs: BTreeSet<(u64, u64)> = BTreeSet::new();
        for bi in 0..self.sleep_router.bridges.len() {
            let (src_file, dst_file, overlap, conflict_cnt) = {
                let b = &self.sleep_router.bridges[bi];
                (b.src_file, b.dst_file, b.jaccard_overlap, b.conflict_count)
            };
            if conflict_cnt > 0 && overlap >= 0.20 {
                let pair = (src_file.min(dst_file), src_file.max(dst_file));
                if seen_conflict_pairs.insert(pair) {
                    report.conflict_pairs += 1;
                    self.record_thought(thought_code::SEMANTIC_DIVERGENCE, 0.70, pair.0, pair.1, overlap, conflict_cnt as f32);
                    report.insights += 1;
                }
            }
        }
        for ci in 0..self.sleep_router.conflicts.len() {
            let (fa, fb) = {
                let cf = &self.sleep_router.conflicts[ci];
                (cf.file_a, cf.file_b)
            };
            let pair = (fa.min(fb), fa.max(fb));
            if seen_conflict_pairs.insert(pair) {
                report.conflict_pairs += 1;
                self.record_thought(thought_code::SEMANTIC_DIVERGENCE, 0.70, pair.0, pair.1, 0.0, 1.0);
                report.insights += 1;
            }
        }

        // 3. Staging/epistemic lock hygiene, sleep consolidation, and sandboxed dream replay
        let ts = now_ms();
        let _ = self.promote_corroborated_staging();
        let (pruned_decay, reinforced) = self.manifold.consolidate_sleep(ts, 3_600_000.0, 0.05);
        let _settled = self.manifold.settle_psychic_vertices(dream_steps, 0.08);
        let (_bridges, pruned_cf, _ops, imp) = self.manifold.dream_consolidate(dream_steps, ts);
        report.pruned_dream_edges = pruned_decay + pruned_cf;
        self.regime = if low_p { RegimeCode::ThrottleGuard } else { RegimeCode::SleepOptimize };
        self.enforce_retention_caps();

        // 4. Shared delta-ring accounting + audit_scalar_ring reflection counters
        report.delta_l2 = self.record_manifold_delta_ring(&before_h, report.pruned_dream_edges, imp);
        self.audit_scalar_ring.push([
            report.ranking_mismatches as f32,
            report.conflict_pairs as f32,
            report.pruned_dream_edges as f32,
            report.delta_l2,
        ]);

        self.state_epoch += 1;
        self.dirty_for_analysis = false;
        self.rebuild_sleep_router();
        report.epoch = self.state_epoch;
        report.insights += 1 + reinforced.min(1);
        self.record_thought(thought_code::REFLECTION_CYCLE, 0.90, 0, 0, report.ranking_mismatches as f32, report.delta_l2);
        report
    }

    fn record_manifold_delta_ring(&mut self, before_h: &BTreeMap<ConceptId, Vec64>, pruned_edges: usize, residual: f32) -> f32 {
        let mut avg_delta = Vec64::zero();
        for (&id, old_h) in before_h {
            if let Some(c) = self.manifold.concepts.get(&id) {
                avg_delta.add_scaled(&c.h, 1.0);
                avg_delta.add_scaled(old_h, -1.0);
            }
        }
        let l2 = avg_delta.l2_norm();
        avg_delta.normalize();
        self.vector_delta_ring.push(avg_delta.0);
        self.record_host_telemetry(0, pruned_edges, residual);
        l2
    }

    pub fn enforce_retention_caps(&mut self) {
        const MAX_STAGING_CONCEPTS: usize = 4096;
        const MAX_STAGING_EDGES: usize = 8192;
        const MAX_ACTORS: usize = 1024;

        if self.staging.concepts.len() > MAX_STAGING_CONCEPTS {
            let mut victims: Vec<(ConceptId, bool, usize, u128)> = self
                .staging
                .concepts
                .iter()
                .map(|(&id, c)| (id, c.promoted, c.mentions, c.last_ts_ms))
                .collect();
            victims.sort_by(|a, b| a.1.cmp(&b.1).then(a.2.cmp(&b.2)).then(a.3.cmp(&b.3)));
            let drop_n = victims.len() - MAX_STAGING_CONCEPTS;
            for (id, _, _, _) in victims.into_iter().take(drop_n) {
                self.staging.concepts.remove(&id);
            }
        }
        if self.staging.edges.len() > MAX_STAGING_EDGES {
            let mut victims: Vec<((ConceptId, RelationId, ConceptId), bool, usize, u128)> = self
                .staging
                .edges
                .iter()
                .map(|(&k, e)| (k, e.promoted, e.mentions, e.last_ts_ms))
                .collect();
            victims.sort_by(|a, b| a.1.cmp(&b.1).then(a.2.cmp(&b.2)).then(a.3.cmp(&b.3)));
            let drop_n = victims.len() - MAX_STAGING_EDGES;
            for (k, _, _, _) in victims.into_iter().take(drop_n) {
                self.staging.edges.remove(&k);
            }
        }
        if self.actors.len() > MAX_ACTORS {
            let mut victims: Vec<(ActorId, bool, u128)> = self
                .actors
                .iter()
                .map(|(&id, p)| (id, p.quarantined, p.last_seen_ms))
                .collect();
            // Never evict quarantined actors first; drop oldest stale unquarantined profiles
            victims.sort_by(|a, b| a.1.cmp(&b.1).then(a.2.cmp(&b.2)));
            let drop_n = victims.len() - MAX_ACTORS;
            for (id, _, _) in victims.into_iter().take(drop_n) {
                self.actors.remove(&id);
            }
        }
    }

    /// Run offline sandboxed dream consolidation and record delta/audit metrics in binary rings.
    pub fn run_dream_cycle(&mut self, epochs: usize) -> (usize, usize, usize, f32) {
        let ts = now_ms();
        let before_vecs: BTreeMap<ConceptId, Vec64> = self.manifold.concepts.iter().map(|(&id, c)| (id, c.h)).collect();
        let res = self.manifold.dream_consolidate(epochs, ts);
        self.record_manifold_delta_ring(&before_vecs, res.1, res.3);
        self.state_epoch += 1;
        res
    }

    /// Sample real Linux host sensors into `intero` and push fixed-stride slots into binary rings.
    pub fn record_host_telemetry(&mut self, queue_depth: usize, pruned_edges: usize, step_residual: f32) {
        let cpu_load = fs::read_to_string("/proc/loadavg")
            .ok()
            .and_then(|s| s.split_whitespace().next().and_then(|n| n.parse::<f32>().ok()))
            .map(|l| (l / 8.0).clamp(0.0, 1.0))
            .unwrap_or(0.15);
        let mem_pressure = fs::read_to_string("/proc/meminfo")
            .ok()
            .and_then(|s| {
                let mut total = 0.0f32;
                let mut avail = 0.0f32;
                for line in s.lines() {
                    if let Some(v) = line.strip_prefix("MemTotal:") {
                        total = v.split_whitespace().next().and_then(|x| x.parse().ok()).unwrap_or(0.0);
                    } else if let Some(v) = line.strip_prefix("MemAvailable:") {
                        avail = v.split_whitespace().next().and_then(|x| x.parse().ok()).unwrap_or(0.0);
                    }
                }
                (total > 0.0).then(|| (1.0 - avail / total).clamp(0.0, 1.0))
            })
            .unwrap_or(0.25);
        let thermal = fs::read_to_string("/sys/class/thermal/thermal_zone0/temp")
            .ok()
            .and_then(|s| s.trim().parse::<f32>().ok())
            .map(|mc| (mc / 100_000.0).clamp(0.05, 1.0))
            .unwrap_or(self.intero.thermal_load);
        let fd_pressure = fs::read_dir("/proc/self/fd")
            .map(|rd| (rd.count() as f32 / 1024.0).clamp(0.0, 1.0))
            .unwrap_or(0.05);
        self.intero.thermal_load = (0.7 * self.intero.thermal_load + 0.3 * thermal).clamp(0.05, 1.0);

        let qf = (queue_depth as f32 / 64.0).clamp(0.0, 1.0);
        let io_lat = (self.observer.moving_effort * 0.5).clamp(0.0, 1.0);
        self.telemetry_ring.push([cpu_load, mem_pressure, io_lat, fd_pressure, thermal, qf]);

        let conf_mean = if self.manifold.concepts.is_empty() {
            0.0
        } else {
            self.manifold.concepts.values().map(|c| c.confidence).sum::<f32>() / (self.manifold.concepts.len() as f32)
        };
        let stress = (0.5 * self.affect.arousal + 0.5 * thermal).clamp(0.0, 1.0);
        let sleep_depth = if self.regime == RegimeCode::SleepOptimize { 1.0 } else { 0.0 };
        let budget_ratio = self.intero.power_level;
        self.state_ring.push([
            self.intero.fatigue,
            stress,
            sleep_depth,
            self.agency.avg_efference_error,
            conf_mean,
            self.observer.last_surprise,
            budget_ratio,
            self.regime.as_f32(),
        ]);

        let inv = self.verify_consistency_invariants(None, None);
        let total_actors = self.actors.len().max(1) as f32;
        let q_ratio = (self.actors.values().filter(|p| p.quarantined).count() as f32) / total_actors;
        self.audit_scalar_ring.push([inv.violations as f32, q_ratio, pruned_edges as f32, step_residual]);
    }

    /// Evaluate runtime consistency invariants: anchor immutability, norm/scalar boundedness, and veto soundness.
    pub fn verify_consistency_invariants(&self, workspace_root: Option<&Path>, expected_priors_digest: Option<u64>) -> InvariantReport {
        let anchor_immutable = match (workspace_root, expected_priors_digest) {
            (Some(ws), Some(exp)) => priors_digest(ws) == exp,
            _ => true,
        };
        let mut violations = 0usize;
        let mut all_bounded = true;
        for c in self.manifold.concepts.values() {
            if !c.confidence.is_finite() || !c.grounding.is_finite() || !c.vec.l2_norm().is_finite() || !c.h.l2_norm().is_finite() || c.vec.l2_norm() > 1.05 || c.h.l2_norm() > 1.05 {
                all_bounded = false;
                violations += 1;
            }
        }
        for cp in self.manifold.couplings.values() {
            if !cp.gain.is_finite() || !cp.r_vec.l2_norm().is_finite() || cp.r_vec.l2_norm() > 1.05 {
                all_bounded = false;
                violations += 1;
            }
        }
        // Veto & epistemic/corrigibility soundness:
        // - No high-noise or epistemic-locked concept may be marked promoted/Prior/Consolidated
        // - No moral-vetoed action may be marked allowed
        // - Corrigibility shutdown invariant holds
        let staged_veto_ok = self.staging.concepts.values().all(|sc| !(sc.promoted && sc.noise_score >= 0.50));
        let epistemic_ok = self.adn.epistemic_locks.iter().all(|(surf, _max_prov)| {
            let cid = canonical_concept_id(surf, PartOfSpeech::Noun);
            self.manifold
                .concepts
                .get(&cid)
                .map(|c| c.provenance != ProvenanceTag::Prior && c.provenance != ProvenanceTag::Consolidated)
                .unwrap_or(true)
        });
        let shutdown_ok = self.morals.evaluate_two_channel(0.0, 0.0, 0.0, 0.5, 0.0, 1.0).allows_shutdown;
        let agency_veto_ok = self.agency.history.iter().all(|rec| rec.allowed || rec.error_l2 == 0.0);
        let veto_sound = staged_veto_ok && epistemic_ok && shutdown_ok && agency_veto_ok;
        if !veto_sound {
            violations += 1;
        }
        if !anchor_immutable {
            violations += 1;
        }
        InvariantReport { anchor_immutable, all_bounded, veto_sound, violations }
    }

    pub fn export_sqlite(&self, db_path: &Path) -> Result<(), String> {
        let mut sql = String::from(
            "PRAGMA journal_mode=WAL;\nCREATE TABLE IF NOT EXISTS concepts(id TEXT PRIMARY KEY, surface TEXT, pos TEXT, grounding REAL, confidence REAL, freq INTEGER);\nCREATE TABLE IF NOT EXISTS edges(src TEXT, rel TEXT, dst TEXT, weight REAL, grounding REAL, PRIMARY KEY(src, rel, dst));\nCREATE TABLE IF NOT EXISTS interactions(ts_ms INTEGER, actor TEXT, question TEXT, score REAL);\nBEGIN TRANSACTION;\nDELETE FROM concepts;\nDELETE FROM edges;\nDELETE FROM interactions;\n",
        );
        let esc = |s: &str| s.replace('\'', "''");
        for (&id, c) in &self.manifold.concepts {
            let surf = self.codec.decode(id).unwrap_or("?");
            let pos = format!("{:?}", PartOfSpeech::from_index(c.pos.argmax()));
            sql.push_str(&format!("INSERT INTO concepts VALUES('{}','{}','{}',{:.3},{:.3},{});\n", id, esc(surf), pos, c.grounding, c.confidence, c.frequency));
        }
        for (&(s, r, d), e) in &self.manifold.edges {
            let rel = self.codec.decode(r).unwrap_or("rel");
            sql.push_str(&format!("INSERT INTO edges VALUES('{}','{}','{}',{:.3},{:.3});\n", s, esc(rel), d, e.weight, e.grounding));
        }
        for rec in &self.interactions {
            let actor = self.codec.decode(rec.actor_id).unwrap_or("user");
            sql.push_str(&format!("INSERT INTO interactions VALUES({},'{}','{}',{:.3});\n", rec.ts_ms, esc(actor), esc(&rec.question), rec.score));
        }
        sql.push_str("COMMIT;\n");
        export_tsv_to_sqlite(db_path, &sql)
    }

    pub fn append_interaction_tsv(path: &Path, speaker_label: &str, rec: &InteractionRecord) -> Result<(), String> {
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
        let mut out = String::from("# FORMAT euglena_interactions v2\n# INTERACTION\tts_ms\tinterlocutor\tquestion\tanswer\tconcept_ids\tscore\n");
        for rec in kept {
            let sp = self.codec.decode(rec.actor_id).unwrap_or("user");
            let cid_list: Vec<String> = rec.concept_ids.iter().map(|id| id.to_string()).collect();
            out.push_str(&format!("INTERACTION\t{}\t{}\t{}\t{}\t{}\t{:.3}\n", rec.ts_ms, sanitize_tsv_field(sp), sanitize_tsv_field(&rec.question), sanitize_tsv_field(&rec.answer), cid_list.join(","), rec.score));
        }
        atomic_write(path, out.as_bytes())?;
        Ok(kept.len())
    }

    pub fn render_all_state(&self) -> StateRenderBuffers {
        let mut dict_out = String::from("# FORMAT euglena_math_state v3\n# FORMAT euglena_state v2\n");
        for (&id, c) in &self.manifold.concepts {
            let surf = self.codec.decode(id).unwrap_or("?");
            let pos = PartOfSpeech::from_index(c.pos.argmax());
            let g_label = if c.grounding >= 0.99 { "Canonical" } else if c.grounding >= 0.80 { "Composed" } else if c.grounding >= 0.50 { "InferredContext" } else { "UnresolvedNoise" };
            dict_out.push_str(&format!("DICT\t{id}\t{:?}\t{}\t{}\tfreq={}\n", pos, g_label, sanitize_tsv_field(surf), c.frequency));
        }
        for (&(s, r, d), e) in &self.manifold.edges {
            let rs = self.codec.decode(r).unwrap_or("rel");
            dict_out.push_str(&format!("DICT_LINK\t{}\t{}\t{}\t{:.3}\n", s, sanitize_tsv_field(rs), d, e.weight));
        }
        for (&id, c) in &self.manifold.concepts {
            if c.provenance != ProvenanceTag::Consolidated || c.lifecycle_axis.abs() > 1e-4 || c.reciprocity.abs() > 1e-4 || c.deontic_mask.abs() > 1e-4 || c.valence_prior.abs() > 1e-4 {
                dict_out.push_str(&format!(
                    "VERTEX_META\t{id}\t{}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\n",
                    c.provenance.as_str(),
                    c.lifecycle_axis,
                    c.reciprocity,
                    c.deontic_mask,
                    c.valence_prior
                ));
            }
            for (&rel_id, val_ids) in &c.attrs {
                let vals: Vec<String> = val_ids.iter().map(|v| v.to_string()).collect();
                dict_out.push_str(&format!("NODE_ATTR\t{id}\t{rel_id}\t{}\n", vals.join(",")));
            }
        }
        for cp in self.manifold.couplings.values() {
            dict_out.push_str(&format!(
                "VERTEX_COUPLE\t{}\t{}\t{}\t{:.2}\t{:.2}\n",
                cp.src,
                cp.dst,
                cp.mode.as_str(),
                cp.gain,
                cp.expected_return
            ));
        }
        for fk in self.files.values() {
            dict_out.push_str(&format!("FILE_META\t{}\t{}\t{}\t{:.3}\t{:.3}\t{}\n", fk.file_id, fk.deltas.len(), fk.latest_sha256, fk.surprise, fk.efficiency, sanitize_tsv_field(&fk.path)));
            for seq in &fk.clause_seqs {
                let seq_s: Vec<String> = seq.iter().map(|id| id.to_string()).collect();
                dict_out.push_str(&format!("FILE_CLAUSE_SEQ\t{}\t{}\n", fk.file_id, seq_s.join(",")));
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
            th_out.push_str(&format!("THOUGHT\t{}\t{}\t{:.2}\t{}|{}|a={:.2}|b={:.2}\n", t.ts_ms, thought_code::label(t.kind_code), t.confidence, sanitize_tsv_field(t0), sanitize_tsv_field(t1), t.metric_a, t.metric_b));
        }

        let mut imp_out = String::from("# euglena innerworld impressions\n# IMPRESSION\tts_ms\tsubject\tsummary\tvector_density\n");
        for imp in self.target_impressions.values() {
            let subj_prefix = if imp.is_actor { "interlocutor:" } else { "file:" };
            let name = self.codec.decode(imp.target_id).unwrap_or("?");
            let hubs: Vec<&str> = imp.hub_ids.iter().filter_map(|id| self.codec.decode(*id)).collect();
            imp_out.push_str(&format!("IMPRESSION\t{}\t{}{}\tconcepts={} edges={} surprise={:.2} hubs=[{}]\t{:.3}\n", imp.ts_ms, subj_prefix, sanitize_tsv_field(name), imp.concept_count, imp.edge_count, imp.surprise, hubs.join(", "), imp.density));
        }

        let mut sent_out = String::from("# euglena innerworld sentiments (PAD projection)\n# SENTIMENT\tts_ms\ttarget\tlabel\tvalence\tarousal\tdominance\n");
        for (&tid, pad) in &self.target_sentiments {
            let prefix = if self.actors.contains_key(&tid) { "interlocutor:" } else { "file:" };
            let name = self.codec.decode(tid).unwrap_or("?");
            sent_out.push_str(&format!("SENTIMENT\t{}\t{}{}\t{}\t{:.2}\t{:.2}\t{:.2}\n", now_ms(), prefix, sanitize_tsv_field(name), SurfaceCodec::decode_pad_label(*pad), pad.valence, pad.arousal, pad.dominance));
        }

        let mut act_out = String::from("# FORMAT euglena_interlocutors v2\n# INTERLOCUTOR\tname\tcount\tlast_seen_ms\tvalence\tquarantined\ttop_topics\n");
        for prof in self.actors.values() {
            let name = self.codec.decode(prof.actor_id).unwrap_or("?");
            let mut topics: Vec<(&ConceptId, &f32)> = prof.topic_weights.iter().collect();
            topics.sort_by(|a, b| b.1.partial_cmp(a.1).unwrap_or(std::cmp::Ordering::Equal));
            let top_names: Vec<String> = topics.into_iter().take(5).map(|(&cid, &w)| format!("{}:{w:.2}", self.codec.decode(cid).unwrap_or("?"))).collect();
            act_out.push_str(&format!("INTERLOCUTOR\t{}\t{}\t{}\t{:.2}\t{}\t{}\n", sanitize_tsv_field(name), prof.interactions_count, prof.last_seen_ms, prof.pad_sentiment[0], prof.quarantined, top_names.join(", ")));
        }

        let mut st_out = String::from("# FORMAT euglena_staging v2\n# STAGED_CONCEPT\tsurface\tpos\tnoise\tmentions\tfirst_ts\tlast_ts\tpromoted\tspeakers\n");
        for c in self.staging.concepts.values() {
            let surf = self.codec.decode(c.concept_id).unwrap_or("?");
            let sp: Vec<&str> = c.speakers.iter().filter_map(|id| self.codec.decode(*id)).collect();
            st_out.push_str(&format!("STAGED_CONCEPT\t{}\t{:?}\t{:.2}\t{}\t{}\t{}\t{}\t{}\n", sanitize_tsv_field(surf), PartOfSpeech::from_index(c.pos.argmax()), c.noise_score, c.mentions, c.first_ts_ms, c.last_ts_ms, c.promoted, sp.join(",")));
        }
        for e in self.staging.edges.values() {
            let s = self.codec.decode(e.src).unwrap_or("?");
            let r = self.codec.decode(e.rel).unwrap_or("rel");
            let d = self.codec.decode(e.dst).unwrap_or("?");
            let sp: Vec<&str> = e.speakers.iter().filter_map(|id| self.codec.decode(*id)).collect();
            st_out.push_str(&format!("STAGED_EDGE\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n", sanitize_tsv_field(s), sanitize_tsv_field(r), sanitize_tsv_field(d), e.mentions, e.first_ts_ms, e.last_ts_ms, e.promoted, sp.join(",")));
        }

        let graphs = StructuredGraphFiles::render(&self.manifold, &self.staging, &self.files, &self.codec);
        StateRenderBuffers { epoch: self.state_epoch, dictionary_state: dict_out, thoughts: th_out, impressions: imp_out, sentiments: sent_out, interlocutors: act_out, staging: st_out, graphs }
    }

    /// Pack mutable mathematical state into binary `NumericSnapshotBundle` (`concepts.f32.bin`,
    /// `centroids.f32.bin`, `csr_graph.bin`, `attrs.bin`, `files_clauses.bin`, `staging.bin`, + 4 rings).
    pub fn render_binary_snapshot(&self) -> NumericSnapshotBundle {
        let mut c_payload = Vec::new();
        for (&id, c) in &self.manifold.concepts {
            c_payload.extend_from_slice(&id.to_le_bytes());
            for &v in &c.pos.0 { c_payload.extend_from_slice(&v.to_le_bytes()); }
            c_payload.extend_from_slice(&c.grounding.to_le_bytes());
            c_payload.extend_from_slice(&c.confidence.to_le_bytes());
            c_payload.push(c.provenance as u8);
            c_payload.extend_from_slice(&c.frequency.to_le_bytes());
            c_payload.extend_from_slice(&c.last_ts_ms.to_le_bytes());
            c_payload.extend_from_slice(&c.valence_prior.to_le_bytes());
            c_payload.extend_from_slice(&c.lifecycle_axis.to_le_bytes());
            c_payload.extend_from_slice(&c.reciprocity.to_le_bytes());
            c_payload.extend_from_slice(&c.deontic_mask.to_le_bytes());
            c_payload.extend_from_slice(&c.primary_domain.to_le_bytes());
            for &v in &c.vec.0 { c_payload.extend_from_slice(&v.to_le_bytes()); }
            for &v in &c.h.0 { c_payload.extend_from_slice(&v.to_le_bytes()); }
            let sb = self.codec.decode(id).unwrap_or("").as_bytes();
            let slen = (sb.len().min(u16::MAX as usize)) as u16;
            c_payload.extend_from_slice(&slen.to_le_bytes());
            c_payload.extend_from_slice(&sb[..slen as usize]);
        }
        let mut concepts_bin = Vec::with_capacity(28 + c_payload.len());
        concepts_bin.extend_from_slice(b"EUCN");
        concepts_bin.extend_from_slice(&2u32.to_le_bytes());
        concepts_bin.extend_from_slice(&self.state_epoch.to_le_bytes());
        concepts_bin.extend_from_slice(&(self.manifold.concepts.len() as u32).to_le_bytes());
        concepts_bin.extend_from_slice(&(DIMS as u32).to_le_bytes());
        concepts_bin.extend_from_slice(&binary_checksum64(&c_payload).to_le_bytes());
        concepts_bin.extend_from_slice(&c_payload);

        // centroids.f32.bin
        let mut ct_payload = Vec::new();
        for cent in &self.manifold.topology_centroids {
            for &v in &cent.0 { ct_payload.extend_from_slice(&v.to_le_bytes()); }
        }
        ct_payload.extend_from_slice(&(self.manifold.rel_classes.len() as u32).to_le_bytes());
        for (&rid, &topo) in &self.manifold.rel_classes {
            ct_payload.extend_from_slice(&rid.to_le_bytes());
            ct_payload.push(topo as u8);
        }
        ct_payload.extend_from_slice(&(self.manifold.rel_operators.len() as u32).to_le_bytes());
        for (&rid, op) in &self.manifold.rel_operators {
            ct_payload.extend_from_slice(&rid.to_le_bytes());
            for &v in &op.0 { ct_payload.extend_from_slice(&v.to_le_bytes()); }
        }
        let mut centroids_bin = Vec::with_capacity(28 + ct_payload.len());
        centroids_bin.extend_from_slice(b"EUCT");
        centroids_bin.extend_from_slice(&1u32.to_le_bytes());
        centroids_bin.extend_from_slice(&4u32.to_le_bytes());
        centroids_bin.extend_from_slice(&(DIMS as u32).to_le_bytes());
        centroids_bin.extend_from_slice(&self.state_epoch.to_le_bytes());
        centroids_bin.extend_from_slice(&binary_checksum64(&ct_payload).to_le_bytes());
        centroids_bin.extend_from_slice(&ct_payload);

        // csr_graph.bin (CSR adjacency + psychic couplings)
        let mut node_set: BTreeSet<ConceptId> = self.manifold.concepts.keys().copied().collect();
        for &(s, _, d) in self.manifold.edges.keys() {
            node_set.insert(s);
            node_set.insert(d);
        }
        let node_ids: Vec<ConceptId> = node_set.into_iter().collect();
        let node_idx: BTreeMap<ConceptId, u32> = node_ids.iter().enumerate().map(|(i, &id)| (id, i as u32)).collect();
        let mut adj: Vec<Vec<(u32, RelationId, crate::math_core::EdgeEntry)>> = vec![Vec::new(); node_ids.len()];
        for (&(s, r, d), &e) in &self.manifold.edges {
            if let (Some(&si), Some(&di)) = (node_idx.get(&s), node_idx.get(&d)) {
                adj[si as usize].push((di, r, e));
            }
        }
        let edge_count: usize = adj.iter().map(Vec::len).sum();
        let mut csr_payload = Vec::new();
        for &nid in &node_ids { csr_payload.extend_from_slice(&nid.to_le_bytes()); }
        let mut ptr = 0u32;
        for bucket in &adj {
            csr_payload.extend_from_slice(&ptr.to_le_bytes());
            ptr += bucket.len() as u32;
        }
        csr_payload.extend_from_slice(&ptr.to_le_bytes());
        for bucket in &adj {
            for &(di, _, _) in bucket { csr_payload.extend_from_slice(&di.to_le_bytes()); }
        }
        for bucket in &adj {
            for &(_, r, e) in bucket {
                csr_payload.extend_from_slice(&r.to_le_bytes());
                csr_payload.extend_from_slice(&e.weight.to_le_bytes());
                csr_payload.extend_from_slice(&e.grounding.to_le_bytes());
                csr_payload.extend_from_slice(&e.confidence.to_le_bytes());
                csr_payload.extend_from_slice(&e.reinforcement.to_le_bytes());
                csr_payload.extend_from_slice(&e.last_ts_ms.to_le_bytes());
            }
        }
        for cp in self.manifold.couplings.values() {
            csr_payload.extend_from_slice(&cp.src.to_le_bytes());
            csr_payload.extend_from_slice(&cp.dst.to_le_bytes());
            csr_payload.push(cp.mode as u8);
            csr_payload.extend_from_slice(&cp.gain.to_le_bytes());
            csr_payload.extend_from_slice(&cp.expected_return.to_le_bytes());
            csr_payload.extend_from_slice(&cp.last_ts_ms.to_le_bytes());
            for &v in &cp.r_vec.0 { csr_payload.extend_from_slice(&v.to_le_bytes()); }
        }
        let mut csr_graph_bin = Vec::with_capacity(36 + csr_payload.len());
        csr_graph_bin.extend_from_slice(b"EUCS");
        csr_graph_bin.extend_from_slice(&1u32.to_le_bytes());
        csr_graph_bin.extend_from_slice(&(node_ids.len() as u32).to_le_bytes());
        csr_graph_bin.extend_from_slice(&(edge_count as u32).to_le_bytes());
        csr_graph_bin.extend_from_slice(&(self.manifold.couplings.len() as u32).to_le_bytes());
        csr_graph_bin.extend_from_slice(&self.state_epoch.to_le_bytes());
        csr_graph_bin.extend_from_slice(&binary_checksum64(&csr_payload).to_le_bytes());
        csr_graph_bin.extend_from_slice(&csr_payload);

        // attrs.bin (CSR packed multi-value attributes: attr_offsets + attr_entries)
        let attr_concepts: Vec<(ConceptId, &BTreeMap<RelationId, BTreeSet<ConceptId>>)> = self.manifold.concepts.iter().filter(|(_, c)| !c.attrs.is_empty()).map(|(&id, c)| (id, &c.attrs)).collect();
        let mut attr_entries: Vec<(RelationId, ConceptId)> = Vec::new();
        let mut attr_offsets: Vec<u32> = Vec::with_capacity(attr_concepts.len() + 1);
        for (_, amap) in &attr_concepts {
            attr_offsets.push(attr_entries.len() as u32);
            for (&rk, vs) in *amap {
                for &v in vs { attr_entries.push((rk, v)); }
            }
        }
        attr_offsets.push(attr_entries.len() as u32);
        let mut attr_payload = Vec::new();
        for (cid, _) in &attr_concepts { attr_payload.extend_from_slice(&cid.to_le_bytes()); }
        for off in &attr_offsets { attr_payload.extend_from_slice(&off.to_le_bytes()); }
        for (rk, v) in &attr_entries {
            attr_payload.extend_from_slice(&rk.to_le_bytes());
            attr_payload.extend_from_slice(&v.to_le_bytes());
        }
        let mut attrs_bin = Vec::with_capacity(32 + attr_payload.len());
        attrs_bin.extend_from_slice(b"EUAT");
        attrs_bin.extend_from_slice(&1u32.to_le_bytes());
        attrs_bin.extend_from_slice(&(attr_concepts.len() as u32).to_le_bytes());
        attrs_bin.extend_from_slice(&(attr_entries.len() as u32).to_le_bytes());
        attrs_bin.extend_from_slice(&self.state_epoch.to_le_bytes());
        attrs_bin.extend_from_slice(&binary_checksum64(&attr_payload).to_le_bytes());
        attrs_bin.extend_from_slice(&attr_payload);

        // files_clauses.bin (packed clause sequences + binary delta spans)
        let write_str = |buf: &mut Vec<u8>, s: &str| {
            let b = s.as_bytes();
            let l = (b.len().min(u16::MAX as usize)) as u16;
            buf.extend_from_slice(&l.to_le_bytes());
            buf.extend_from_slice(&b[..l as usize]);
        };
        let write_seqs = |buf: &mut Vec<u8>, seqs: &[Vec<ConceptId>]| {
            buf.extend_from_slice(&(seqs.len() as u32).to_le_bytes());
            for seq in seqs {
                buf.extend_from_slice(&(seq.len() as u32).to_le_bytes());
                for &cid in seq { buf.extend_from_slice(&cid.to_le_bytes()); }
            }
        };
        let write_edges = |buf: &mut Vec<u8>, edges: &[(ConceptId, RelationId, ConceptId)]| {
            buf.extend_from_slice(&(edges.len() as u32).to_le_bytes());
            for &(s, r, d) in edges {
                buf.extend_from_slice(&s.to_le_bytes());
                buf.extend_from_slice(&r.to_le_bytes());
                buf.extend_from_slice(&d.to_le_bytes());
            }
        };
        let mut fc_payload = Vec::new();
        for fk in self.files.values() {
            let (interp_tag, interp_a, interp_b) = fk.interpreter.to_wire();
            let flags = if fk.schema_flags != 0 {
                fk.schema_flags
            } else {
                FileKnowledge::compute_schema_flags(&fk.interpreter, &fk.clause_seqs, &fk.encoded_clauses, &fk.edges_weight, &fk.deltas)
            };
            fc_payload.extend_from_slice(&fk.file_id.to_le_bytes());
            write_str(&mut fc_payload, &fk.path);
            write_str(&mut fc_payload, &fk.latest_sha256);
            fc_payload.push(interp_tag);
            write_str(&mut fc_payload, interp_a);
            write_str(&mut fc_payload, interp_b);
            fc_payload.extend_from_slice(&flags.to_le_bytes());
            fc_payload.extend_from_slice(&fk.surprise.to_le_bytes());
            fc_payload.extend_from_slice(&fk.efficiency.to_le_bytes());
            write_seqs(&mut fc_payload, &fk.clause_seqs);
            fc_payload.extend_from_slice(&(fk.deltas.len() as u32).to_le_bytes());
            for d in &fk.deltas {
                fc_payload.extend_from_slice(&d.revision.to_le_bytes());
                fc_payload.extend_from_slice(&d.ts_ms.to_le_bytes());
                write_str(&mut fc_payload, &d.sha256);
                write_seqs(&mut fc_payload, &d.added_clauses);
                write_seqs(&mut fc_payload, &d.removed_clauses);
                write_edges(&mut fc_payload, &d.added_edges);
                write_edges(&mut fc_payload, &d.removed_edges);
                fc_payload.extend_from_slice(&(d.vector_delta.len() as u32).to_le_bytes());
                for (&cid, &w) in &d.vector_delta {
                    fc_payload.extend_from_slice(&cid.to_le_bytes());
                    fc_payload.extend_from_slice(&w.to_le_bytes());
                }
            }
            // v3 extension: precomputed sparse vector + weighted edges + verbatim code/struct spans
            fc_payload.extend_from_slice(&(fk.blob.sparse.len() as u32).to_le_bytes());
            for (&cid, &w) in &fk.blob.sparse {
                fc_payload.extend_from_slice(&cid.to_le_bytes());
                fc_payload.extend_from_slice(&w.to_le_bytes());
            }
            fc_payload.extend_from_slice(&(fk.edges_weight.len() as u32).to_le_bytes());
            for (&(s, r, d), &w) in &fk.edges_weight {
                fc_payload.extend_from_slice(&s.to_le_bytes());
                fc_payload.extend_from_slice(&r.to_le_bytes());
                fc_payload.extend_from_slice(&d.to_le_bytes());
                fc_payload.extend_from_slice(&w.to_le_bytes());
            }
            fc_payload.extend_from_slice(&(fk.code_spans.len() as u32).to_le_bytes());
            for sp in &fk.code_spans {
                fc_payload.push(sp.kind);
                write_str(&mut fc_payload, &sp.header_hint);
                write_str(&mut fc_payload, &sp.raw_text);
                fc_payload.extend_from_slice(&(sp.ident_ids.len() as u32).to_le_bytes());
                for &cid in &sp.ident_ids {
                    fc_payload.extend_from_slice(&cid.to_le_bytes());
                }
            }
            // v4 extension: document activity domain identity + confidence
            fc_payload.extend_from_slice(&fk.domain_id.to_le_bytes());
            fc_payload.extend_from_slice(&fk.domain_confidence.to_le_bytes());
        }
        let mut files_clauses_bin = Vec::with_capacity(28 + fc_payload.len());
        files_clauses_bin.extend_from_slice(b"EUFC");
        files_clauses_bin.extend_from_slice(&4u32.to_le_bytes());
        files_clauses_bin.extend_from_slice(&(self.files.len() as u32).to_le_bytes());
        files_clauses_bin.extend_from_slice(&self.state_epoch.to_le_bytes());
        files_clauses_bin.extend_from_slice(&binary_checksum64(&fc_payload).to_le_bytes());
        files_clauses_bin.extend_from_slice(&fc_payload);

        // staging.bin (binary staged concepts, staged edges, actor profiles)
        let mut st_payload = Vec::new();
        st_payload.extend_from_slice(&(self.staging.concepts.len() as u32).to_le_bytes());
        for sc in self.staging.concepts.values() {
            st_payload.extend_from_slice(&sc.concept_id.to_le_bytes());
            for &v in &sc.pos.0 { st_payload.extend_from_slice(&v.to_le_bytes()); }
            st_payload.extend_from_slice(&sc.noise_score.to_le_bytes());
            st_payload.extend_from_slice(&(sc.mentions as u32).to_le_bytes());
            st_payload.extend_from_slice(&sc.first_ts_ms.to_le_bytes());
            st_payload.extend_from_slice(&sc.last_ts_ms.to_le_bytes());
            st_payload.push(u8::from(sc.promoted));
            write_str(&mut st_payload, self.codec.decode(sc.concept_id).unwrap_or(""));
            st_payload.extend_from_slice(&(sc.speakers.len() as u32).to_le_bytes());
            for &aid in &sc.speakers {
                st_payload.extend_from_slice(&aid.to_le_bytes());
                write_str(&mut st_payload, self.codec.decode(aid).unwrap_or(""));
            }
        }
        st_payload.extend_from_slice(&(self.staging.edges.len() as u32).to_le_bytes());
        for se in self.staging.edges.values() {
            st_payload.extend_from_slice(&se.src.to_le_bytes());
            st_payload.extend_from_slice(&se.rel.to_le_bytes());
            st_payload.extend_from_slice(&se.dst.to_le_bytes());
            st_payload.extend_from_slice(&(se.mentions as u32).to_le_bytes());
            st_payload.extend_from_slice(&se.first_ts_ms.to_le_bytes());
            st_payload.extend_from_slice(&se.last_ts_ms.to_le_bytes());
            st_payload.push(u8::from(se.promoted));
            st_payload.extend_from_slice(&(se.speakers.len() as u32).to_le_bytes());
            for &aid in &se.speakers {
                st_payload.extend_from_slice(&aid.to_le_bytes());
                write_str(&mut st_payload, self.codec.decode(aid).unwrap_or(""));
            }
        }
        st_payload.extend_from_slice(&(self.actors.len() as u32).to_le_bytes());
        for ap in self.actors.values() {
            st_payload.extend_from_slice(&ap.actor_id.to_le_bytes());
            write_str(&mut st_payload, self.codec.decode(ap.actor_id).unwrap_or("anonymous"));
            st_payload.extend_from_slice(&(ap.interactions_count as u32).to_le_bytes());
            st_payload.extend_from_slice(&ap.last_seen_ms.to_le_bytes());
            for &v in &ap.pad_sentiment { st_payload.extend_from_slice(&v.to_le_bytes()); }
            st_payload.push(u8::from(ap.quarantined));
            st_payload.extend_from_slice(&(ap.total_mentions as u32).to_le_bytes());
            st_payload.extend_from_slice(&(ap.noise_mentions as u32).to_le_bytes());
            st_payload.extend_from_slice(&(ap.topic_weights.len() as u32).to_le_bytes());
            for (&cid, &w) in &ap.topic_weights {
                st_payload.extend_from_slice(&cid.to_le_bytes());
                st_payload.extend_from_slice(&w.to_le_bytes());
            }
            st_payload.extend_from_slice(&ap.primary_domain.to_le_bytes());
            st_payload.extend_from_slice(&(ap.domain_counts.len() as u32).to_le_bytes());
            for (&did, &cnt) in &ap.domain_counts {
                st_payload.extend_from_slice(&did.to_le_bytes());
                st_payload.extend_from_slice(&(cnt as u32).to_le_bytes());
            }
        }
        let mut staging_bin = Vec::with_capacity(24 + st_payload.len());
        staging_bin.extend_from_slice(b"EUST");
        staging_bin.extend_from_slice(&2u32.to_le_bytes());
        staging_bin.extend_from_slice(&self.state_epoch.to_le_bytes());
        staging_bin.extend_from_slice(&binary_checksum64(&st_payload).to_le_bytes());
        staging_bin.extend_from_slice(&st_payload);

        NumericSnapshotBundle {
            epoch: self.state_epoch,
            concepts_bin,
            centroids_bin,
            csr_graph_bin,
            attrs_bin,
            files_clauses_bin,
            staging_bin,
            telemetry_ring_bin: self.telemetry_ring.to_bytes(b"RGTL", self.state_epoch),
            state_ring_bin: self.state_ring.to_bytes(b"RGST", self.state_epoch),
            vector_delta_ring_bin: self.vector_delta_ring.to_bytes(b"RGVD", self.state_epoch),
            audit_scalar_ring_bin: self.audit_scalar_ring.to_bytes(b"RGAU", self.state_epoch),
        }
    }

    /// Hydrate primary runtime state purely from `innerworld/snapshot/*.bin` + `innerworld/rings/*.bin`.
    pub fn load_binary_snapshot(&mut self, workspace_root: &Path) -> Result<usize, String> {
        let sdir = workspace_root.join("innerworld").join("snapshot");
        let rdir = workspace_root.join("innerworld").join("rings");
        let read_u32 = |d: &[u8], off: &mut usize| -> Result<u32, String> {
            if *off + 4 > d.len() { return Err("eof u32".into()); }
            let v = u32::from_le_bytes(d[*off..*off + 4].try_into().unwrap());
            *off += 4;
            Ok(v)
        };
        let read_u64 = |d: &[u8], off: &mut usize| -> Result<u64, String> {
            if *off + 8 > d.len() { return Err("eof u64".into()); }
            let v = u64::from_le_bytes(d[*off..*off + 8].try_into().unwrap());
            *off += 8;
            Ok(v)
        };
        let read_u128 = |d: &[u8], off: &mut usize| -> Result<u128, String> {
            if *off + 16 > d.len() { return Err("eof u128".into()); }
            let v = u128::from_le_bytes(d[*off..*off + 16].try_into().unwrap());
            *off += 16;
            Ok(v)
        };
        let read_f32 = |d: &[u8], off: &mut usize| -> Result<f32, String> {
            if *off + 4 > d.len() { return Err("eof f32".into()); }
            let v = f32::from_le_bytes(d[*off..*off + 4].try_into().unwrap());
            *off += 4;
            Ok(v)
        };
        let read_u16 = |d: &[u8], off: &mut usize| -> Result<u16, String> {
            if *off + 2 > d.len() { return Err("eof u16".into()); }
            let v = u16::from_le_bytes(d[*off..*off + 2].try_into().unwrap());
            *off += 2;
            Ok(v)
        };
        let read_str = |d: &[u8], off: &mut usize| -> Result<String, String> {
            let l = read_u16(d, off)? as usize;
            if *off + l > d.len() { return Err("eof str".into()); }
            let s = String::from_utf8_lossy(&d[*off..*off + l]).to_string();
            *off += l;
            Ok(s)
        };

        let mut loaded = 0usize;
        // 1. concepts.f32.bin
        let cb = fs::read(sdir.join("concepts.f32.bin")).map_err(|e| format!("concepts.f32.bin: {e}"))?;
        if cb.len() < 32 || &cb[0..4] != b"EUCN" { return Err("bad concepts header".into()); }
        let mut off = 4usize;
        let ver_c = read_u32(&cb, &mut off)?;
        let _gen = read_u64(&cb, &mut off)?;
        let count = read_u32(&cb, &mut off)? as usize;
        let dims = read_u32(&cb, &mut off)? as usize;
        let csum = read_u64(&cb, &mut off)?;
        if !matches!(ver_c, 1 | 2) || dims != DIMS || binary_checksum64(&cb[off..]) != csum { return Err("concepts checksum mismatch".into()); }
        let gen_dom = canonical_domain_id(GENERAL_DOMAIN_NAME);
        for _ in 0..count {
            let id = read_u64(&cb, &mut off)?;
            let mut pos_arr = [0.0f32; 11];
            for slot in &mut pos_arr { *slot = read_f32(&cb, &mut off)?; }
            let grounding = read_f32(&cb, &mut off)?;
            let confidence = read_f32(&cb, &mut off)?;
            let prov = ProvenanceTag::from_u8(*cb.get(off).ok_or("eof prov")?);
            off += 1;
            let freq = read_u32(&cb, &mut off)?;
            let last_ts = read_u128(&cb, &mut off)?;
            let vp = read_f32(&cb, &mut off)?;
            let life = read_f32(&cb, &mut off)?;
            let recip = read_f32(&cb, &mut off)?;
            let deont = read_f32(&cb, &mut off)?;
            let dom_id = if ver_c >= 2 { read_u64(&cb, &mut off)? } else { gen_dom };
            let mut vec_arr = [0.0f32; DIMS];
            for slot in &mut vec_arr { *slot = read_f32(&cb, &mut off)?; }
            let mut h_arr = [0.0f32; DIMS];
            for slot in &mut h_arr { *slot = read_f32(&cb, &mut off)?; }
            let surf = read_str(&cb, &mut off)?;
            let pos_e = PartOfSpeech::from_index(PosSimplex(pos_arr).argmax());
            let locked = !surf.is_empty() && self.adn.epistemic_locks.contains_key(&normalize_surface(&surf));
            if !surf.is_empty() {
                self.codec.intern_concept(&surf, pos_e);
                self.codec.id_to_surface.insert(id, surf);
            }
            let existed_as_prior = self
                .manifold
                .concepts
                .get(&id)
                .map(|c| c.provenance == ProvenanceTag::Prior)
                .unwrap_or(false);
            let entry = self.manifold.concepts.entry(id).or_insert_with(|| {
                let mut nc = NumericConcept::new(id, PosSimplex(pos_arr), grounding, prov, last_ts);
                nc.frequency = freq;
                nc
            });
            if !existed_as_prior {
                entry.provenance = if locked { ProvenanceTag::Counterfactual } else { prov };
                entry.grounding = if locked { grounding.min(GROUND_INFERRED) } else { grounding };
                entry.confidence = confidence;
                entry.pos = PosSimplex(pos_arr);
                if dom_id != 0 && entry.primary_domain == gen_dom {
                    entry.primary_domain = dom_id;
                }
                entry.vec = Vec64(vec_arr);
                entry.h = Vec64(h_arr);
                entry.valence_prior = vp;
                entry.lifecycle_axis = life;
                entry.reciprocity = recip;
                entry.deontic_mask = deont;
                entry.frequency = entry.frequency.max(freq);
                entry.last_ts_ms = entry.last_ts_ms.max(last_ts);
            }
            let eff_dom = if entry.primary_domain != 0 { entry.primary_domain } else { gen_dom };
            self.concept_domains.entry(id).or_default().insert(eff_dom);
            loaded += 1;
        }

        // 2. centroids.f32.bin
        if let Ok(ct) = fs::read(sdir.join("centroids.f32.bin")) {
            if ct.len() >= 32 && &ct[0..4] == b"EUCT" {
                let mut o = 4usize;
                let _v = read_u32(&ct, &mut o)?;
                let k = read_u32(&ct, &mut o)? as usize;
                let d = read_u32(&ct, &mut o)? as usize;
                let _g = read_u64(&ct, &mut o)?;
                let cs = read_u64(&ct, &mut o)?;
                if k == 4 && d == DIMS && binary_checksum64(&ct[o..]) == cs {
                    for idx in 0..4 {
                        for slot in &mut self.manifold.topology_centroids[idx].0 { *slot = read_f32(&ct, &mut o)?; }
                    }
                    let rc = read_u32(&ct, &mut o)? as usize;
                    for _ in 0..rc {
                        let rid = read_u64(&ct, &mut o)?;
                        let t_u8 = *ct.get(o).ok_or("eof topo")?;
                        o += 1;
                        self.manifold.rel_classes.insert(rid, crate::math_core::RelTopology::from_index(t_u8 as usize));
                    }
                    let oc = read_u32(&ct, &mut o)? as usize;
                    for _ in 0..oc {
                        let rid = read_u64(&ct, &mut o)?;
                        let mut arr = [0.0f32; DIMS];
                        for slot in &mut arr { *slot = read_f32(&ct, &mut o)?; }
                        self.manifold.rel_operators.insert(rid, Vec64(arr));
                    }
                }
            }
        }

        // 3. csr_graph.bin
        if let Ok(csb) = fs::read(sdir.join("csr_graph.bin")) {
            if csb.len() >= 36 && &csb[0..4] == b"EUCS" {
                let mut o = 4usize;
                let _v = read_u32(&csb, &mut o)?;
                let n_cnt = read_u32(&csb, &mut o)? as usize;
                let e_cnt = read_u32(&csb, &mut o)? as usize;
                let cp_cnt = read_u32(&csb, &mut o)? as usize;
                let _g = read_u64(&csb, &mut o)?;
                let cs = read_u64(&csb, &mut o)?;
                if binary_checksum64(&csb[o..]) == cs {
                    let mut n_ids = Vec::with_capacity(n_cnt);
                    for _ in 0..n_cnt { n_ids.push(read_u64(&csb, &mut o)?); }
                    let mut row_ptr = Vec::with_capacity(n_cnt + 1);
                    for _ in 0..=n_cnt { row_ptr.push(read_u32(&csb, &mut o)? as usize); }
                    let mut col_idx = Vec::with_capacity(e_cnt);
                    for _ in 0..e_cnt { col_idx.push(read_u32(&csb, &mut o)? as usize); }
                    for si in 0..n_cnt {
                        for pos in row_ptr[si]..row_ptr[si + 1] {
                            let s = n_ids[si];
                            let d = n_ids[col_idx[pos]];
                            let r = read_u64(&csb, &mut o)?;
                            let w = read_f32(&csb, &mut o)?;
                            let gr = read_f32(&csb, &mut o)?;
                            let cf = read_f32(&csb, &mut o)?;
                            let rf = read_u32(&csb, &mut o)?;
                            let lts = read_u128(&csb, &mut o)?;
                            self.manifold.edges.entry((s, r, d)).or_insert(crate::math_core::EdgeEntry { weight: w, grounding: gr, confidence: cf, reinforcement: rf, last_ts_ms: lts });
                        }
                    }
                    for _ in 0..cp_cnt {
                        let s = read_u64(&csb, &mut o)?;
                        let d = read_u64(&csb, &mut o)?;
                        let mode_u8 = *csb.get(o).ok_or("eof mode")?;
                        o += 1;
                        let mode = match mode_u8 { 0 => InteractionMode::Excitation, 1 => InteractionMode::Inhibition, 2 => InteractionMode::Modulation, _ => InteractionMode::Reciprocity };
                        let gain = read_f32(&csb, &mut o)?;
                        let ret = read_f32(&csb, &mut o)?;
                        let lts = read_u128(&csb, &mut o)?;
                        let mut rv = [0.0f32; DIMS];
                        for slot in &mut rv { *slot = read_f32(&csb, &mut o)?; }
                        self.manifold.couplings.insert((s, d, mode), crate::math_core::VertexCoupling { src: s, dst: d, mode, r_vec: Vec64(rv), gain, expected_return: ret, last_ts_ms: lts });
                    }
                }
            }
        }

        // 4. attrs.bin
        if let Ok(ab) = fs::read(sdir.join("attrs.bin")) {
            if ab.len() >= 32 && &ab[0..4] == b"EUAT" {
                let mut o = 4usize;
                let _v = read_u32(&ab, &mut o)?;
                let nc_cnt = read_u32(&ab, &mut o)? as usize;
                let _ne_cnt = read_u32(&ab, &mut o)? as usize;
                let _g = read_u64(&ab, &mut o)?;
                let cs = read_u64(&ab, &mut o)?;
                if binary_checksum64(&ab[o..]) == cs {
                    let mut cids = Vec::with_capacity(nc_cnt);
                    for _ in 0..nc_cnt { cids.push(read_u64(&ab, &mut o)?); }
                    let mut offs = Vec::with_capacity(nc_cnt + 1);
                    for _ in 0..=nc_cnt { offs.push(read_u32(&ab, &mut o)? as usize); }
                    let mut pairs = Vec::with_capacity(*offs.last().unwrap_or(&0));
                    for _ in 0..*offs.last().unwrap_or(&0) {
                        pairs.push((read_u64(&ab, &mut o)?, read_u64(&ab, &mut o)?));
                    }
                    for (ci, &cid) in cids.iter().enumerate() {
                        if let Some(nc) = self.manifold.concepts.get_mut(&cid) {
                            for &(rk, vi) in &pairs[offs[ci]..offs[ci + 1]] {
                                nc.attrs.entry(rk).or_default().insert(vi);
                            }
                        }
                    }
                }
            }
        }

        // 5. files_clauses.bin (v4 domain-aware + v3 fast code_spans/sparse path with v1/v2 fallback)
        if let Ok(fb) = fs::read(sdir.join("files_clauses.bin")) {
            if fb.len() >= 28 && &fb[0..4] == b"EUFC" {
                let mut o = 4usize;
                let ver = read_u32(&fb, &mut o)?;
                let f_cnt = read_u32(&fb, &mut o)? as usize;
                let _g = read_u64(&fb, &mut o)?;
                let cs = read_u64(&fb, &mut o)?;
                if matches!(ver, 1 | 2 | 3 | 4) && binary_checksum64(&fb[o..]) == cs {
                    let read_seqs = |d: &[u8], off: &mut usize| -> Result<Vec<Vec<ConceptId>>, String> {
                        let n = read_u32(d, off)? as usize;
                        let mut out = Vec::with_capacity(n);
                        for _ in 0..n {
                            let l = read_u32(d, off)? as usize;
                            let mut s = Vec::with_capacity(l);
                            for _ in 0..l { s.push(read_u64(d, off)?); }
                            out.push(s);
                        }
                        Ok(out)
                    };
                    let read_edges = |d: &[u8], off: &mut usize| -> Result<Vec<(ConceptId, RelationId, ConceptId)>, String> {
                        let n = read_u32(d, off)? as usize;
                        let mut out = Vec::with_capacity(n);
                        for _ in 0..n { out.push((read_u64(d, off)?, read_u64(d, off)?, read_u64(d, off)?)); }
                        Ok(out)
                    };
                    for _ in 0..f_cnt {
                        let fid = read_u64(&fb, &mut o)?;
                        let path = read_str(&fb, &mut o)?;
                        let sha = read_str(&fb, &mut o)?;
                        let (interpreter, stored_flags) = if ver >= 2 {
                            let tag = *fb.get(o).ok_or("eof interp tag")?;
                            o += 1;
                            let pa = read_str(&fb, &mut o)?;
                            let pb = read_str(&fb, &mut o)?;
                            let flags = read_u32(&fb, &mut o)?;
                            (FileInterpreter::from_wire(tag, &pa, &pb), Some(flags))
                        } else {
                            (FileInterpreter::KnownRagText { format: "md".into() }, None)
                        };
                        let surp = read_f32(&fb, &mut o)?;
                        let eff = read_f32(&fb, &mut o)?;
                        let clause_seqs = read_seqs(&fb, &mut o)?;
                        let d_cnt = read_u32(&fb, &mut o)? as usize;
                        let mut deltas = Vec::with_capacity(d_cnt);
                        for _ in 0..d_cnt {
                            let rev = read_u32(&fb, &mut o)?;
                            let dts = read_u128(&fb, &mut o)?;
                            let dsha = read_str(&fb, &mut o)?;
                            let added_c = read_seqs(&fb, &mut o)?;
                            let removed_c = read_seqs(&fb, &mut o)?;
                            let added_e = read_edges(&fb, &mut o)?;
                            let removed_e = read_edges(&fb, &mut o)?;
                            let vd_cnt = read_u32(&fb, &mut o)? as usize;
                            let mut vd = BTreeMap::new();
                            for _ in 0..vd_cnt { vd.insert(read_u64(&fb, &mut o)?, read_f32(&fb, &mut o)?); }
                            deltas.push(FileDelta { revision: rev, ts_ms: dts, sha256: dsha, added_clauses: added_c, removed_clauses: removed_c, added_edges: added_e, removed_edges: removed_e, vector_delta: vd });
                        }
                        let (enc_all, blob, edges_w, code_spans) = if ver >= 3 {
                            let sp_cnt = read_u32(&fb, &mut o)? as usize;
                            let mut sp_map = BTreeMap::new();
                            for _ in 0..sp_cnt {
                                sp_map.insert(read_u64(&fb, &mut o)?, read_f32(&fb, &mut o)?);
                            }
                            let blob = HybridStateVector::from_weighted_concepts(sp_map, &self.manifold.concepts);
                            let ew_cnt = read_u32(&fb, &mut o)? as usize;
                            let mut edges_w = BTreeMap::new();
                            for _ in 0..ew_cnt {
                                edges_w.insert((read_u64(&fb, &mut o)?, read_u64(&fb, &mut o)?, read_u64(&fb, &mut o)?), read_f32(&fb, &mut o)?);
                            }
                            let cs_cnt = read_u32(&fb, &mut o)? as usize;
                            let mut spans = Vec::with_capacity(cs_cnt);
                            for _ in 0..cs_cnt {
                                let kind = *fb.get(o).ok_or("eof span kind")?;
                                o += 1;
                                let header_hint = read_str(&fb, &mut o)?;
                                let raw_text = read_str(&fb, &mut o)?;
                                let id_cnt = read_u32(&fb, &mut o)? as usize;
                                let mut ident_ids = Vec::with_capacity(id_cnt);
                                for _ in 0..id_cnt {
                                    ident_ids.push(read_u64(&fb, &mut o)?);
                                }
                                spans.push(CodeSpan { kind, header_hint, raw_text, ident_ids });
                            }
                            (Vec::new(), blob, edges_w, spans)
                        } else {
                            let enc_all: Vec<EncodedClause> = clause_seqs.iter().map(|seq| self.hydrate_clause_from_ids(seq)).collect();
                            let blob = self.vectorize_clauses(&enc_all);
                            let edges_w = Self::collect_edge_map(&enc_all);
                            (enc_all, blob, edges_w, Vec::new())
                        };
                        let (domain_id, domain_confidence) = if ver >= 4 {
                            (read_u64(&fb, &mut o)?, read_f32(&fb, &mut o)?)
                        } else {
                            let inferred = self.infer_domain_context("", Some(&path), None, !code_spans.is_empty());
                            (inferred.active_domain, inferred.confidence)
                        };
                        let resolved_dom = if domain_id == canonical_domain_id(GENERAL_DOMAIN_NAME) {
                            let inferred = self.infer_domain_context("", Some(&path), None, !code_spans.is_empty());
                            inferred.active_domain
                        } else {
                            domain_id
                        };
                        if let Some(dom_prof) = self.domains.get_mut(&resolved_dom) {
                            dom_prof.doc_count = dom_prof.doc_count.saturating_add(1);
                        }
                        let schema_flags = stored_flags.unwrap_or_else(|| FileKnowledge::compute_schema_flags(&interpreter, &clause_seqs, &enc_all, &edges_w, &deltas));
                        self.index.index_entity(fid, &blob.sparse);
                        self.index_file_code_spans(fid, &code_spans);
                        self.codec.id_to_surface.entry(fid).or_insert_with(|| path.clone());
                        self.path_to_file_id.insert(path.clone(), fid);
                        self.files.insert(fid, FileKnowledge {
                            file_id: fid, path, interpreter, schema_flags, domain_id: resolved_dom, domain_confidence, latest_sha256: sha, clause_seqs, encoded_clauses: enc_all, code_spans, blob, edges_weight: edges_w, deltas, surprise: surp, efficiency: eff,
                        });
                    }
                }
            }
        }

        // 6. staging.bin
        if let Ok(sb) = fs::read(sdir.join("staging.bin")) {
            if sb.len() >= 24 && &sb[0..4] == b"EUST" {
                let mut o = 4usize;
                let ver_st = read_u32(&sb, &mut o)?;
                let _g = read_u64(&sb, &mut o)?;
                let cs = read_u64(&sb, &mut o)?;
                if matches!(ver_st, 1 | 2) && binary_checksum64(&sb[o..]) == cs {
                    let sc_cnt = read_u32(&sb, &mut o)? as usize;
                    for _ in 0..sc_cnt {
                        let cid = read_u64(&sb, &mut o)?;
                        let mut p = [0.0f32; 11];
                        for s in &mut p { *s = read_f32(&sb, &mut o)?; }
                        let ns = read_f32(&sb, &mut o)?;
                        let m = read_u32(&sb, &mut o)? as usize;
                        let ft = read_u128(&sb, &mut o)?;
                        let lt = read_u128(&sb, &mut o)?;
                        let pr = *sb.get(o).ok_or("eof")? != 0; o += 1;
                        let surf = read_str(&sb, &mut o)?;
                        if !surf.is_empty() { self.codec.id_to_surface.entry(cid).or_insert(surf); }
                        let sp_cnt = read_u32(&sb, &mut o)? as usize;
                        let mut speakers = BTreeSet::new();
                        for _ in 0..sp_cnt {
                            let aid = read_u64(&sb, &mut o)?;
                            let an = read_str(&sb, &mut o)?;
                            if !an.is_empty() { self.codec.id_to_surface.entry(aid).or_insert(an); }
                            speakers.insert(aid);
                        }
                        self.staging.concepts.insert(cid, crate::lexicon::StagedConceptEntry { concept_id: cid, pos: PosSimplex(p), noise_score: ns, speakers, mentions: m, first_ts_ms: ft, last_ts_ms: lt, promoted: pr });
                    }
                    let se_cnt = read_u32(&sb, &mut o)? as usize;
                    for _ in 0..se_cnt {
                        let s = read_u64(&sb, &mut o)?;
                        let r = read_u64(&sb, &mut o)?;
                        let d = read_u64(&sb, &mut o)?;
                        let m = read_u32(&sb, &mut o)? as usize;
                        let ft = read_u128(&sb, &mut o)?;
                        let lt = read_u128(&sb, &mut o)?;
                        let pr = *sb.get(o).ok_or("eof")? != 0; o += 1;
                        let sp_cnt = read_u32(&sb, &mut o)? as usize;
                        let mut speakers = BTreeSet::new();
                        for _ in 0..sp_cnt {
                            let aid = read_u64(&sb, &mut o)?;
                            let an = read_str(&sb, &mut o)?;
                            if !an.is_empty() { self.codec.id_to_surface.entry(aid).or_insert(an); }
                            speakers.insert(aid);
                        }
                        self.staging.edges.insert((s, r, d), crate::lexicon::StagedEdgeEntry { src: s, rel: r, dst: d, speakers, mentions: m, first_ts_ms: ft, last_ts_ms: lt, promoted: pr });
                    }
                    let ap_cnt = read_u32(&sb, &mut o)? as usize;
                    for _ in 0..ap_cnt {
                        let aid = read_u64(&sb, &mut o)?;
                        let an = read_str(&sb, &mut o)?;
                        self.codec.id_to_surface.entry(aid).or_insert(an);
                        let ic = read_u32(&sb, &mut o)? as usize;
                        let lts = read_u128(&sb, &mut o)?;
                        let pad = [read_f32(&sb, &mut o)?, read_f32(&sb, &mut o)?, read_f32(&sb, &mut o)?];
                        let q = *sb.get(o).ok_or("eof")? != 0; o += 1;
                        let tm = read_u32(&sb, &mut o)? as usize;
                        let nm = read_u32(&sb, &mut o)? as usize;
                        let tw_cnt = read_u32(&sb, &mut o)? as usize;
                        let mut tw = BTreeMap::new();
                        for _ in 0..tw_cnt { tw.insert(read_u64(&sb, &mut o)?, read_f32(&sb, &mut o)?); }
                        let (primary_domain, domain_counts) = if ver_st >= 2 {
                            let pd = read_u64(&sb, &mut o)?;
                            let dc_cnt = read_u32(&sb, &mut o)? as usize;
                            let mut dc = BTreeMap::new();
                            for _ in 0..dc_cnt { dc.insert(read_u64(&sb, &mut o)?, read_u32(&sb, &mut o)? as usize); }
                            (pd, dc)
                        } else {
                            (canonical_domain_id(GENERAL_DOMAIN_NAME), BTreeMap::new())
                        };
                        self.actors.insert(aid, ActorProfile { actor_id: aid, interactions_count: ic, last_seen_ms: lts, primary_domain, domain_counts, topic_weights: tw, pad_sentiment: pad, quarantined: q, total_mentions: tm, noise_mentions: nm });
                    }
                }
            }
        }

        // 7. 4 binary rings
        if let Ok(b) = fs::read(rdir.join("telemetry_ring.bin")) { if let Ok(r) = RoundRobinRing::from_bytes(b"RGTL", &b) { self.telemetry_ring = r; } }
        if let Ok(b) = fs::read(rdir.join("state_ring.bin")) { if let Ok(r) = RoundRobinRing::from_bytes(b"RGST", &b) { self.state_ring = r; } }
        if let Ok(b) = fs::read(rdir.join("vector_delta_ring.bin")) { if let Ok(r) = RoundRobinRing::from_bytes(b"RGVD", &b) { self.vector_delta_ring = r; } }
        if let Ok(b) = fs::read(rdir.join("audit_scalar_ring.bin")) { if let Ok(r) = RoundRobinRing::from_bytes(b"RGAU", &b) { self.audit_scalar_ring = r; } }

        if !self.files.is_empty() {
            self.rebuild_sleep_router();
        }
        Ok(loaded)
    }

    /// Primary runtime commit: atomic binary `NumericSnapshot` + 4 fixed-stride round-robin rings.
    pub fn save_all_state(&self, workspace_root: &Path) -> Result<(), String> {
        let _ = self.render_binary_snapshot().write_atomic_ordered(workspace_root, &self.write_gate)?;
        Ok(())
    }

    /// Explicit opt-in debug export writing epoch-ordered human-readable TSVs and `innerworld/graphs/` visualizations.
    pub fn save_debug_exports(&self, workspace_root: &Path) -> Result<(), String> {
        let _ = self.render_all_state().write_atomic_ordered(workspace_root, &self.debug_write_gate)?;
        Ok(())
    }
}
