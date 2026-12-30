//! Structured on-disk dual-topology graph serializer (`innerworld/graphs/`):
//! - `nodes.tsv`: human-readable + numeric concept nodes
//! - `edges.tsv`: taxonomic / causal / morphological / associative edges with TransE plausibility
//! - `attributes.tsv`: multi-value node attributes (`key -> vals`) stored on `NumericConcept::attrs`
//! - `deltas.tsv`: per-file revision diffs (added/removed decoded clauses, edges, vector delta counts)
//! - `file_subgraphs.tsv`: per-file subgraphs and revision edge deltas
//! - `graph.json`: portable JSON graph representation (`nodes`, `edges`, `staged_edges`, `file_subgraphs`)
//! - `graph.dot`: Graphviz `.dot` representation for visual graph tools

use crate::adn::PartOfSpeech;
use crate::brain::FileKnowledge;
use crate::codec::SurfaceCodec;
use crate::math_model::KnowledgeManifold;
use crate::persistence::{atomic_write, sanitize_tsv_field};
use crate::staging::StagingMemory;
use std::collections::BTreeMap;
use std::path::Path;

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

impl StructuredGraphFiles {
    pub fn render(
        manifold: &KnowledgeManifold,
        staging: &StagingMemory,
        files: &BTreeMap<u64, FileKnowledge>,
        codec: &SurfaceCodec,
    ) -> Self {
        // 1. nodes.tsv + attributes.tsv
        let mut nodes_tsv = String::from(
            "# FORMAT euglena_graph_nodes v1\n# NODE\tid\tsurface\tpos\tgrounding\tfrequency\tvec_l2\tlast_ts_ms\n",
        );
        let mut attributes_tsv = String::from(
            "# FORMAT euglena_graph_attributes v1\n# ATTR\tconcept_id\tsurface\tkey_id\tkey\tval_id\tval\n",
        );
        let mut json_nodes = Vec::new();
        for (&id, c) in &manifold.concepts {
            let surf = codec.decode(id).unwrap_or("?");
            let pos = format!("{:?}", PartOfSpeech::from_index(c.pos.argmax()));
            let vec_l2 = c.vec.l2_norm();
            nodes_tsv.push_str(&format!(
                "NODE\t{id}\t{}\t{pos}\t{:.2}\t{}\t{vec_l2:.3}\t{}\n",
                sanitize_tsv_field(surf),
                c.grounding,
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
                "{{\"id\":\"{id}\",\"surface\":{},\"pos\":{},\"grounding\":{:.2},\"frequency\":{},\"attrs\":{{{}}}}}",
                json_escape(surf),
                json_escape(&pos),
                c.grounding,
                c.frequency,
                json_attrs_kv.join(",")
            ));
        }

        // 2. edges.tsv + graph.dot + JSON edges (topology resolved via KnowledgeManifold vectors)
        let mut edges_tsv = String::from(
            "# FORMAT euglena_graph_edges v1\n# EDGE\tsrc_id\tsrc\trel_id\trel\tdst_id\tdst\ttopology\tweight\treinforcement\tgrounding\tplausibility\tlast_ts_ms\n",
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
                "EDGE\t{s}\t{}\t{r}\t{}\t{d}\t{}\t{topo}\t{:.3}\t{}\t{:.2}\t{pl:.3}\t{}\n",
                sanitize_tsv_field(ss),
                sanitize_tsv_field(rs),
                sanitize_tsv_field(ds),
                e.weight,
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
                "{{\"src_id\":\"{s}\",\"src\":{},\"rel_id\":\"{r}\",\"rel\":{},\"dst_id\":\"{d}\",\"dst\":{},\"topology\":{},\"weight\":{:.3},\"reinforcement\":{},\"grounding\":{:.2},\"plausibility\":{pl:.3}}}",
                json_escape(ss),
                json_escape(rs),
                json_escape(ds),
                json_escape(topo),
                e.weight,
                e.reinforcement,
                e.grounding
            ));
        }
        dot.push_str("}\n");

        // Staged edges in JSON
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

        // 3. file_subgraphs.tsv + deltas.tsv + JSON file_subgraphs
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
                let added_dec: Vec<String> = delta
                    .added_clauses
                    .iter()
                    .map(|seq| codec.decode_clause(seq))
                    .collect();
                let removed_dec: Vec<String> = delta
                    .removed_clauses
                    .iter()
                    .map(|seq| codec.decode_clause(seq))
                    .collect();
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

        let graph_json = format!(
            "{{\n  \"format\": \"euglena_graph_v1\",\n  \"node_count\": {},\n  \"edge_count\": {},\n  \"nodes\": [{}],\n  \"edges\": [{}],\n  \"staged_edges\": [{}],\n  \"file_subgraphs\": [{}]\n}}\n",
            manifold.concepts.len(),
            manifold.edges.len(),
            json_nodes.join(","),
            json_edges.join(","),
            json_staged.join(","),
            json_fgraphs.join(",")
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
