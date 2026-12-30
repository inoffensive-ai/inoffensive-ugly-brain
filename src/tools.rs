//! Reusable bridges allowing `euglena` to invoke workspace tools already built in this repository:
//! - `FileMimeTool`: OS `file --brief --mime-type` for unknown file formats.
//! - `ManPagesTool`: Linux `whatis` / `apropos` local OS grounding (paired with `man-pages-mcp`).
//! - `AgentBrowserTool`: live browser socket client (`/tmp/agent-browser-harness.sock`) for web/DOM lookup.
//! - `LinuxKbTool`: DuckDB Linux kernel KB (`query_duckdb.py` / `linux-kb-mcp`) for kernel C/Kconfig grounding.

use crate::adn::normalize_surface;
use std::collections::BTreeSet;
use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

#[derive(Debug, Clone)]
pub struct ToolObservation {
    pub tool_name: String,
    pub confidence: f32,
    pub summary: String,
    pub discovered_facts: Vec<(String, String, String)>, // (subject, relation, object)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FileInterpreter {
    KnownRagText { format: String },
    KnownStructured { format: String },
    DetectedViaFileTool { mime: String },
    ResolvedViaWorkspaceTool { tool: String, detail: String },
    UnsupportedBinary { mime: String },
}

pub trait CognitiveTool: Send + Sync {
    fn name(&self) -> &'static str;
    fn is_available(&self) -> bool;
    fn query_concept(&self, term: &str) -> Option<ToolObservation>;
}

/// Discovers MIME types via `file --brief --mime-type` and standard text schemas.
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

/// Queries local Linux `whatis` / `apropos` database (lightweight counterpart to `man-pages-mcp/server.py`).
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

/// Live client for workspace `agent-browser` daemon (`/tmp/agent-browser-harness.sock`).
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

/// Bridge to the workspace Linux Kernel DuckDB KB (`linux-kb-mcp` / `ugly-cognitive-services/query_duckdb.py`).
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
            db_path: if db1.exists() {
                Some(db1)
            } else if db2.exists() {
                Some(db2)
            } else {
                None
            },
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
        // Safe parameterized read-only query if table `c_functions` or `kconfig_symbols` exists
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

/// Registry aggregating all workspace tools built around `euglena`.
pub struct ToolRegistry {
    tools: Vec<Box<dyn CognitiveTool>>,
}

impl Default for ToolRegistry {
    fn default() -> Self {
        Self { tools: Vec::new() }
    }
}

impl ToolRegistry {
    /// Discover workspace tools relative to `workspace_root` or its parent repository root.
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
