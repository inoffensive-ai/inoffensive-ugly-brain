//! Structured on-disk dual-topology graph serializer (`innerworld/graphs/`):
//! - `nodes.tsv`: human-readable + numeric concept nodes
//! - `edges.tsv`: taxonomic / causal / morphological / associative edges with TransE plausibility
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
    pub file_subgraphs_tsv: String,
    pub graph_json: String,
    pub graph_dot: String,
}

pub fn classify_edge_topology(rel_surface: &str) -> &'static str {
    match rel_surface.trim() {
        "is a" | "is_a" | "belongs to" | "belongs_to" | "part_of" | "part of" => "taxonomic",
        "derived_from" => "morphological",
        "causes" | "leads to" | "leads_to" | "signals" | "extinguishes" | "wakes" | "nourishes" | "depends on" => "causal",
        _ => "associative",
    }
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
        // 1. nodes.tsv
        let mut nodes_tsv = String::from(
            "# FORMAT euglena_graph_nodes v1\n# NODE\tid\tsurface\tpos\tgrounding\tfrequency\tvec_l2\tlast_ts_ms\n",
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
            json_nodes.push(format!(
                "{{\"id\":\"{id}\",\"surface\":{},\"pos\":{},\"grounding\":{:.2},\"frequency\":{}}}",
                json_escape(surf),
                json_escape(&pos),
                c.grounding,
                c.frequency
            ));
        }

        // 2. edges.tsv + graph.dot + JSON edges
        let mut edges_tsv = String::from(
            "# FORMAT euglena_graph_edges v1\n# EDGE\tsrc_id\tsrc\trel_id\trel\tdst_id\tdst\ttopology\tweight\treinforcement\tgrounding\tplausibility\tlast_ts_ms\n",
        );
        let mut dot = String::from("digraph euglena {\n  rankdir=LR;\n  node [shape=box, style=rounded];\n");
        let mut json_edges = Vec::new();

        for (&(s, r, d), e) in &manifold.edges {
            let ss = codec.decode(s).unwrap_or("?");
            let rs = codec.decode(r).unwrap_or("rel");
            let ds = codec.decode(d).unwrap_or("?");
            let topo = classify_edge_topology(rs);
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

        // 3. file_subgraphs.tsv + JSON file_subgraphs
        let mut file_subgraphs_tsv = String::from(
            "# FORMAT euglena_file_subgraphs v1\n# FILE_EDGE\tfile_path\tsrc_id\tsrc\trel\tdst_id\tdst\tweight\tplausibility\n# DELTA_EDGE\tfile_path\trev\top\tsrc\trel\tdst\n",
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
            for delta in &fk.deltas {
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
                "{{\"file\":{},\"revisions\":{},\"edges\":[{}]}}",
                json_escape(&fk.path),
                fk.deltas.len(),
                f_edges_json.join(",")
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
            file_subgraphs_tsv,
            graph_json,
            graph_dot: dot,
        }
    }

    pub fn write_atomic(&self, workspace_root: &Path) -> Result<(), String> {
        let gdir = workspace_root.join("innerworld").join("graphs");
        atomic_write(&gdir.join("nodes.tsv"), self.nodes_tsv.as_bytes())?;
        atomic_write(&gdir.join("edges.tsv"), self.edges_tsv.as_bytes())?;
        atomic_write(&gdir.join("file_subgraphs.tsv"), self.file_subgraphs_tsv.as_bytes())?;
        atomic_write(&gdir.join("graph.json"), self.graph_json.as_bytes())?;
        atomic_write(&gdir.join("graph.dot"), self.graph_dot.as_bytes())
    }
}
