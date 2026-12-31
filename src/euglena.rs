//! `euglena` background daemon (`src/euglena.rs`): Linux `inotify` watcher,
//! interoceptive power-modulated adaptive sleep (`Active -> Resting -> Dormant`),
//! background sleep reflection thread, interactive REPL, and integration test suite.

use crate::loops::{EuglenaBrain, IngestOutcome, ParamecioBrain};
use crate::math_core::{InteroceptiveState, RegimeCode};
use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};
use std::thread;
use std::time::Duration;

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

pub static STOP_REQUESTED: AtomicBool = AtomicBool::new(false);

extern "C" fn on_signal(_sig: i32) {
    STOP_REQUESTED.store(true, Ordering::SeqCst);
}

pub fn install_signal_handlers() {
    unsafe {
        signal(2, on_signal);
        signal(15, on_signal);
    }
}

pub fn is_ignored_path(p: &Path) -> bool {
    let fname_ignored = p
        .file_name()
        .and_then(|s| s.to_str())
        .map(|s| s.starts_with('.') || s.ends_with(".tmp") || s.ends_with(".swp"))
        .unwrap_or(false);
    let internal_dir = p
        .components()
        .any(|c| c.as_os_str() == "innerworld" || c.as_os_str() == "interactions");
    fname_ignored || internal_dir
}

pub struct InotifyWatcher {
    fd: i32,
    watch_to_dir: HashMap<i32, PathBuf>,
}

impl InotifyWatcher {
    pub fn new(root: &Path) -> Result<Self, String> {
        let fd = unsafe { inotify_init1(IN_NONBLOCK | IN_CLOEXEC) };
        if fd < 0 {
            return Err("inotify_init1 failed".to_string());
        }
        let mut w = Self { fd, watch_to_dir: HashMap::new() };
        w.add_tree(root)?;
        Ok(w)
    }

    fn add_dir(&mut self, dir: &Path) -> Result<(), String> {
        let mut cpath = dir.to_string_lossy().as_bytes().to_vec();
        cpath.push(0);
        let mask = IN_CLOSE_WRITE | IN_CREATE | IN_MOVED_TO;
        let wd = unsafe { inotify_add_watch(self.fd, cpath.as_ptr(), mask) };
        if wd < 0 {
            return Err(format!("inotify_add_watch failed for {}", dir.display()));
        }
        self.watch_to_dir.insert(wd, dir.to_path_buf());
        Ok(())
    }

    pub fn add_tree(&mut self, dir: &Path) -> Result<(), String> {
        self.add_dir(dir)?;
        if let Ok(rd) = fs::read_dir(dir) {
            for ent in rd.flatten() {
                let p = ent.path();
                if p.is_dir() && !is_ignored_path(&p) {
                    let _ = self.add_tree(&p);
                }
            }
        }
        Ok(())
    }

    pub fn wait_events(&mut self, timeout_ms: i32) -> Vec<PathBuf> {
        let mut pfd = PollFd { fd: self.fd, events: POLLIN, revents: 0 };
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
                    if full.is_dir() && !is_ignored_path(&full) {
                        let _ = self.add_tree(&full);
                    } else if full.is_file() && !is_ignored_path(&full) {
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrganismState {
    Active = 0,
    Resting = 1,
    Dormant = 2,
}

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
        Self { state: OrganismState::Active, min_ms, max_ms, current_ms: min_ms, idle_cycles: 0 }
    }

    pub fn on_event_wake(&mut self) {
        self.state = OrganismState::Active;
        self.current_ms = self.min_ms;
        self.idle_cycles = 0;
    }

    pub fn on_idle_cycle(&mut self, intero: InteroceptiveState) {
        self.idle_cycles += 1;
        let mult = intero.sleep_multiplier().max(1);
        let max_scaled = self.max_ms.saturating_mul(mult);
        self.current_ms = self.current_ms.saturating_mul(2).max(self.min_ms.saturating_mul(mult)).min(max_scaled);
        self.state = if self.current_ms >= max_scaled / 2 {
            OrganismState::Dormant
        } else {
            OrganismState::Resting
        };
    }
}

pub fn spawn_self_analysis_thread(brain: Arc<RwLock<EuglenaBrain>>, workspace_root: PathBuf, interval_ms: u64) -> thread::JoinHandle<()> {
    thread::Builder::new()
        .name("euglena-self-analysis".to_string())
        .spawn(move || {
            let step_ms = 100u64;
            let mut waited_ms = 0u64;
            while !STOP_REQUESTED.load(Ordering::Relaxed) {
                thread::sleep(Duration::from_millis(step_ms));
                waited_ms += step_ms;
                let mult = brain.read().map(|g| g.intero.sleep_multiplier()).unwrap_or(1);
                if waited_ms < interval_ms.saturating_mul(mult) {
                    continue;
                }
                waited_ms = 0;
                let should_run = brain.read().map(|g| g.dirty_for_analysis && !g.intero.critical_power()).unwrap_or(false);
                if !should_run {
                    continue;
                }
                let rendered_opt = if let Ok(mut guard) = brain.write() {
                    if guard.dirty_for_analysis && !guard.intero.critical_power() {
                        let insights = guard.run_self_analysis_cycle();
                        Some((insights, guard.render_binary_snapshot(), Arc::clone(&guard.write_gate)))
                    } else {
                        None
                    }
                } else {
                    None
                };
                if let Some((insights, bin_snap, gate)) = rendered_opt {
                    let _ = bin_snap.write_atomic_ordered(&workspace_root, &gate);
                    println!("[euglena:reflect] synthesized {insights} innerworld metrics (binary snapshot)");
                }
            }
        })
        .expect("spawn self-analysis thread")
}

pub fn scan_dir_into(brain: &mut EuglenaBrain, dir: &Path) {
    if let Ok(rd) = fs::read_dir(dir) {
        for ent in rd.flatten() {
            let p = ent.path();
            if p.is_dir() && !is_ignored_path(&p) {
                scan_dir_into(brain, &p);
            } else if p.is_file() && !is_ignored_path(&p) {
                match brain.ingest_file(&p) {
                    Ok(IngestOutcome::UnchangedDuplicate) => {}
                    Ok(out) => println!("[euglena] init {}: {:?}", p.display(), out),
                    Err(_) => {}
                }
            }
        }
    }
}

pub fn watch_folder(dir: &Path, workspace_root: &Path) -> Result<(), String> {
    install_signal_handlers();
    let mut initial = EuglenaBrain::with_workspace(workspace_root);
    let mut watcher = InotifyWatcher::new(dir)?;
    let mut sleeper = AdaptiveSleeper::new(250, 30_000);

    scan_dir_into(&mut initial, dir);
    let _ = initial.run_self_analysis_cycle();
    let _ = initial.save_all_state(workspace_root);
    let init_files = initial.files.len();
    let tools_active = initial.tools.active_tool_names();

    let brain = Arc::new(RwLock::new(initial));
    let analyzer = spawn_self_analysis_thread(Arc::clone(&brain), workspace_root.to_path_buf(), 2_000);

    println!(
        "[euglena] watching {} ({} initial files), sleep=[{}..{}ms], tools={tools_active:?}",
        dir.display(), init_files, sleeper.min_ms, sleeper.max_ms
    );

    while !STOP_REQUESTED.load(Ordering::Relaxed) {
        let events = watcher.wait_events(sleeper.current_ms.min(i32::MAX as u64) as i32);
        if events.is_empty() {
            let prev_state = sleeper.state;
            sleeper.on_idle_cycle(if let Ok(g) = brain.read() { g.intero } else { InteroceptiveState::default() });
            let (intero_now, regime_now, sleep_step, reflect_snap) = if let Ok(mut guard) = brain.write() {
                guard.intero.recover_sleep(sleeper.current_ms);
                guard.regime = if guard.intero.low_power() {
                    RegimeCode::ThrottleGuard
                } else {
                    RegimeCode::SleepOptimize
                };
                // On transition into Resting or stale router epoch, trigger self-reflection once per epoch (respecting critical_power())
                let mut snap_opt = None;
                if (sleeper.state == OrganismState::Resting && guard.sleep_router.epoch != guard.state_epoch)
                    || (prev_state == OrganismState::Active && sleeper.state == OrganismState::Resting && guard.dirty_for_analysis)
                {
                    if !guard.intero.critical_power() {
                        let rep = guard.run_self_reflection(32);
                        println!(
                            "[euglena:reflect] resting_audit epoch={} replayed={} mismatches={} conflicts={} pruned_dream={} delta_l2={:.4}",
                            rep.epoch, rep.replayed_queries, rep.ranking_mismatches, rep.conflict_pairs, rep.pruned_dream_edges, rep.delta_l2
                        );
                        snap_opt = Some((guard.render_binary_snapshot(), Arc::clone(&guard.write_gate)));
                    } else {
                        guard.rebuild_sleep_router();
                    }
                } else if guard.dirty_for_analysis && guard.sleep_router.epoch != guard.state_epoch {
                    guard.rebuild_sleep_router();
                }
                guard.record_host_telemetry(0, 0, 0.0);
                (guard.intero, guard.regime, sleeper.current_ms, snap_opt)
            } else {
                (InteroceptiveState::default(), RegimeCode::SleepOptimize, sleeper.current_ms, None)
            };
            if let Some((bin_snap, gate)) = reflect_snap {
                let _ = bin_snap.write_atomic_ordered(workspace_root, &gate);
            }
            println!(
                "[euglena] state={:?} regime={} mode_sleep={}ms power={:.2} next_sleep={}ms (idle_cycles={})",
                sleeper.state, regime_now.as_str(), sleep_step, intero_now.power_level, sleeper.current_ms, sleeper.idle_cycles
            );
            continue;
        }
        sleeper.on_event_wake();
        let unique: BTreeSet<PathBuf> = events.into_iter().collect();
        let q_len = unique.len();
        let rendered_opt = if let Ok(mut guard) = brain.write() {
            guard.regime = RegimeCode::IngestActive;
            for p in unique {
                match guard.ingest_file(&p) {
                    Ok(out) => println!("[euglena] wake on {}: {:?}", p.display(), out),
                    Err(e) => eprintln!("[euglena] error {}: {e}", p.display()),
                }
            }
            guard.record_host_telemetry(q_len, 0, 0.0);
            Some((guard.render_binary_snapshot(), Arc::clone(&guard.write_gate)))
        } else {
            None
        };
        if let Some((bin_snap, gate)) = rendered_opt {
            let _ = bin_snap.write_atomic_ordered(workspace_root, &gate);
        }
    }
    let _ = analyzer.join();
    Ok(())
}

pub fn interact_loop(dir: &Path, workspace_root: &Path, initial_speaker: &str) -> Result<(), String> {
    install_signal_handlers();
    let mut initial = EuglenaBrain::with_workspace(workspace_root);
    scan_dir_into(&mut initial, dir);
    let _ = initial.run_self_analysis_cycle();
    let _ = initial.save_all_state(workspace_root);
    let active_tools = initial.tools.active_tool_names();

    let brain = Arc::new(RwLock::new(initial));
    let analyzer = spawn_self_analysis_thread(Arc::clone(&brain), workspace_root.to_path_buf(), 2_000);
    let interactions_log = workspace_root.join("interactions").join("interactions.tsv");
    let mut speaker = initial_speaker.to_string();

    println!(
        "[paramecio] interactive mode | speaker={speaker} | tools={active_tools:?} | commands: /speaker <name>, /domains, /tools <term>, /power <0..1>, /analyze, /dream, /export-debug, /stats, /staging, /rollback <name>, /quit"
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
            speaker = rest.trim().to_string();
            println!("[euglena] active interlocutor -> {speaker}");
            continue;
        }
        if let Some(val_s) = trimmed.strip_prefix("/power ") {
            if let Ok(pw) = val_s.trim().parse::<f32>() {
                if let Ok(mut guard) = brain.write() {
                    guard.intero.power_level = pw.clamp(0.05, 1.0);
                    println!("[euglena] intero power_level={:.2} low_power={}", guard.intero.power_level, guard.intero.low_power());
                }
            }
            continue;
        }
        if let Some(term) = trimmed.strip_prefix("/tools ") {
            let res = if let Ok(mut guard) = brain.write() {
                guard.probe_workspace_tools(term)
            } else {
                Vec::new()
            };
            println!("[euglena] tool probe `{term}` -> {res:?}");
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("/rollback ") {
            let rendered_opt = if let Ok(mut guard) = brain.write() {
                let removed = guard.rollback_interlocutor(rest);
                println!("[euglena] quarantined `{}` (purged {removed} staged entries)", rest.trim());
                Some((guard.render_binary_snapshot(), Arc::clone(&guard.write_gate)))
            } else {
                None
            };
            if let Some((bin_snap, gate)) = rendered_opt {
                let _ = bin_snap.write_atomic_ordered(workspace_root, &gate);
            }
            continue;
        }
        if trimmed == "/analyze" {
            let rendered_opt = if let Ok(mut guard) = brain.write() {
                let c = guard.run_self_analysis_cycle();
                Some((c, guard.render_binary_snapshot(), Arc::clone(&guard.write_gate)))
            } else {
                None
            };
            if let Some((c, bin_snap, gate)) = rendered_opt {
                let _ = bin_snap.write_atomic_ordered(workspace_root, &gate);
                println!("[euglena] self-analysis ran ({c} metrics, binary snapshot committed)");
            }
            continue;
        }
        if trimmed == "/dream" {
            let res_opt = if let Ok(mut guard) = brain.write() {
                let res = guard.run_dream_cycle(3);
                Some((res, guard.render_binary_snapshot(), Arc::clone(&guard.write_gate)))
            } else {
                None
            };
            if let Some(((bridges, pruned_cf, ops, imp), bin_snap, gate)) = res_opt {
                let _ = bin_snap.write_atomic_ordered(workspace_root, &gate);
                println!("[euglena:dream] bridges={bridges} pruned_cf={pruned_cf} refined_ops={ops} err_reduction={imp:.4}");
            }
            continue;
        }
        if trimmed == "/export-debug" {
            if let Ok(guard) = brain.read() {
                match guard.save_debug_exports(workspace_root) {
                    Ok(()) => println!("[euglena] exported opt-in debug TSV/JSON/DOT to {}/innerworld", workspace_root.display()),
                    Err(e) => eprintln!("[euglena] export-debug error: {e}"),
                }
            }
            continue;
        }
        if trimmed == "/domains" {
            if let Ok(guard) = brain.read() {
                let mut list: Vec<(&str, usize, usize, bool, f32)> = guard
                    .domains
                    .values()
                    .map(|d| (d.name.as_str(), d.member_concepts.len(), d.doc_count, d.allow_alnum_infix, d.alnum_tolerance))
                    .collect();
                list.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| b.1.cmp(&a.1)).then_with(|| a.0.cmp(&b.0)));
                println!(
                    "[paramecio] active_domain={} ({:.2}) | registered_domains={}:",
                    guard.domain_name(guard.active_domain_ctx.active_domain),
                    guard.active_domain_ctx.confidence,
                    list.len()
                );
                for (name, c_cnt, f_cnt, alnum, tol) in list {
                    println!("  domain={name:<24} concepts={c_cnt:<4} docs={f_cnt:<3} alnum_infix={alnum} tol={tol:.2}");
                }
            }
            continue;
        }
        if trimmed == "/staging" {
            if let Ok(guard) = brain.read() {
                println!(
                    "[paramecio] staged_concepts={} staged_edges={} quarantined_actors={}",
                    guard.staging.concepts.len(),
                    guard.staging.edges.len(),
                    guard.actors.values().filter(|p| p.quarantined).count()
                );
            }
            continue;
        }
        if trimmed == "/stats" {
            if let Ok(guard) = brain.read() {
                println!(
                    "[paramecio] files={} concepts={} edges={} domains={} active_domain={} staged={} interactions={} surprise={:.3} affect=({:.2},{:.2},{:.2}) power={:.2} mode={}",
                    guard.files.len(),
                    guard.manifold.concepts.len(),
                    guard.manifold.edges.len(),
                    guard.domains.len(),
                    guard.domain_name(guard.active_domain_ctx.active_domain),
                    guard.staging.concepts.len() + guard.staging.edges.len(),
                    guard.interactions.len(),
                    guard.observer.last_surprise,
                    guard.affect.valence,
                    guard.affect.arousal,
                    guard.affect.dominance,
                    guard.intero.power_level,
                    guard.last_mode.as_str()
                );
            }
            continue;
        }
        let post_turn = if let Ok(mut guard) = brain.write() {
            let reply = guard.ask_as(&speaker, trimmed, None);
            let rec = guard.interactions.last().cloned();
            let sp_id = guard.codec.intern_actor(&speaker);
            let sp_lbl = guard.codec.decode(sp_id).unwrap_or("user").to_string();
            let bin_snap = guard.render_binary_snapshot();
            let gate = Arc::clone(&guard.write_gate);
            Some((reply, rec, sp_lbl, guard.interactions.len(), bin_snap, gate))
        } else {
            None
        };
        if let Some((reply, rec_opt, sp_lbl, total_cnt, bin_snap, gate)) = post_turn {
            if let Some(rec) = rec_opt {
                let _ = EuglenaBrain::append_interaction_tsv(&interactions_log, &sp_lbl, &rec);
            }
            if total_cnt > 2048 {
                if let Ok(guard) = brain.read() {
                    let _ = guard.compact_interactions_tsv(&interactions_log, 2048);
                }
            }
            let _ = bin_snap.write_atomic_ordered(workspace_root, &gate);
            println!("[{speaker}] -> {reply}");
        }
    }
    STOP_REQUESTED.store(true, Ordering::Relaxed);
    let _ = analyzer.join();
    Ok(())
}

pub fn infer_workspace_root(dir: &Path) -> PathBuf {
    let is_ws = |p: &Path| {
        p.join("adn").exists() || p.join("outsideworld").exists() || p.join("interactions").exists()
    };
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

pub fn cli_main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(|s| s.as_str()) {
        Some("watch") => {
            let dir = PathBuf::from(args.get(2).map(|s| s.as_str()).unwrap_or("sensors/inbox"));
            let ws = args.get(3).map(PathBuf::from).unwrap_or_else(|| infer_workspace_root(&dir));
            if let Err(e) = watch_folder(&dir, &ws) {
                eprintln!("euglena watch error: {e}");
                std::process::exit(1);
            }
        }
        Some("interact") => {
            let dir = PathBuf::from(args.get(2).map(|s| s.as_str()).unwrap_or("sensors/inbox"));
            let mut ws = infer_workspace_root(&dir);
            let mut speaker = "user".to_string();
            let mut i = 3;
            while i < args.len() {
                if (args[i] == "--speaker" || args[i] == "--interlocutor") && i + 1 < args.len() {
                    speaker = args[i + 1].clone();
                    i += 2;
                } else {
                    ws = PathBuf::from(&args[i]);
                    i += 1;
                }
            }
            if let Err(e) = interact_loop(&dir, &ws, &speaker) {
                eprintln!("euglena interact error: {e}");
                std::process::exit(1);
            }
        }
        Some("tools") => {
            let term = args.get(2).map(|s| s.as_str()).unwrap_or("inotify");
            let ws = PathBuf::from(args.get(3).map(|s| s.as_str()).unwrap_or("."));
            let mut brain = EuglenaBrain::with_workspace(&ws);
            let out = brain.probe_workspace_tools(term);
            println!("active_tools={:?}", brain.tools.active_tool_names());
            for line in out {
                println!("  {line}");
            }
        }
        Some("snapshot") => {
            let ws = PathBuf::from(args.get(2).map(|s| s.as_str()).unwrap_or("."));
            let mut brain = EuglenaBrain::with_workspace(&ws);
            let inbox = ws.join("sensors").join("inbox");
            if inbox.exists() {
                scan_dir_into(&mut brain, &inbox);
            }
            brain.record_host_telemetry(0, 0, 0.0);
            if let Err(e) = brain.save_all_state(&ws) {
                eprintln!("snapshot error: {e}");
                std::process::exit(1);
            }
            println!(
                "committed binary NumericSnapshot + 4 rings to {}/innerworld (concepts={}, edges={}, couplings={})",
                ws.display(),
                brain.manifold.concepts.len(),
                brain.manifold.edges.len(),
                brain.manifold.couplings.len()
            );
        }
        Some("export-graphs") | Some("export-debug") => {
            let ws = PathBuf::from(args.get(2).map(|s| s.as_str()).unwrap_or("."));
            let mut brain = EuglenaBrain::with_workspace(&ws);
            if brain.files.is_empty() {
                let inbox = ws.join("sensors").join("inbox");
                if inbox.exists() {
                    scan_dir_into(&mut brain, &inbox);
                }
            }
            let buf = brain.render_all_state();
            if args[1] == "export-debug" {
                if let Err(e) = buf.write_atomic(&ws) {
                    eprintln!("export-debug error: {e}");
                    std::process::exit(1);
                }
            } else if let Err(e) = buf.graphs.write_atomic(&ws) {
                eprintln!("export-graphs error: {e}");
                std::process::exit(1);
            }
            println!(
                "exported opt-in graphs to {}/innerworld/graphs (nodes={}, edges={}, couplings={}, files={})",
                ws.display(),
                brain.manifold.concepts.len(),
                brain.manifold.edges.len(),
                brain.manifold.couplings.len(),
                brain.files.len()
            );
        }
        Some("export-sqlite") => {
            let ws = PathBuf::from(args.get(2).map(|s| s.as_str()).unwrap_or("."));
            let db = PathBuf::from(args.get(3).map(|s| s.as_str()).unwrap_or("innerworld/paramecio.db"));
            let brain = ParamecioBrain::with_workspace(&ws);
            if let Err(e) = brain.export_sqlite(&db) {
                eprintln!("sqlite export error: {e}");
                std::process::exit(1);
            }
            println!("exported WAL sqlite db -> {}", db.display());
        }
        Some("compare") if args.len() >= 4 => {
            let ws = PathBuf::from(args.get(4).map(|s| s.as_str()).unwrap_or("."));
            let mut brain = EuglenaBrain::with_workspace(&ws);
            let p1 = PathBuf::from(&args[2]);
            let p2 = PathBuf::from(&args[3]);
            let _ = brain.ingest_file(&p1);
            let _ = brain.ingest_file(&p2);
            if let Some((v, g, same)) = brain.compare_meaning(&args[2], &args[3]) {
                println!("vector_sim={v:.3} graph_sim={g:.3} same_meaning={same}");
            }
        }
        Some("ask") => {
            let dir = PathBuf::from(args.get(2).map(|s| s.as_str()).unwrap_or("sensors/inbox"));
            let mut speaker = "user".to_string();
            let mut ws_override: Option<PathBuf> = None;
            let mut q_parts = Vec::new();
            let mut i = 3;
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
            eprintln!("Usage (paramecio / legacy alias euglena):\n  paramecio watch <dir> [workspace_root]\n  paramecio interact [dir] [workspace_root] [--speaker <name>]\n  paramecio tools <term> [workspace_root]\n  paramecio snapshot [workspace_root]\n  paramecio export-graphs [workspace_root]\n  paramecio export-sqlite <workspace_root> <db_path>\n  paramecio compare <file_a> <file_b> [workspace_root]\n  paramecio ask <dir> [--speaker <name>] [--workspace <root>] <question>");
            std::process::exit(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lexicon::{canonical_concept_id, canonical_id, FileInterpreter, PartOfSpeech, ToolRegistry};
    use crate::loops::{
        priors_digest, thought_code, GROUND_CANONICAL, SCHEMA_FLAG_HAS_CLAUSES,
        SCHEMA_FLAG_HAS_DELTAS, SCHEMA_FLAG_HAS_EDGES, SCHEMA_FLAG_STRUCTURED,
        SCHEMA_FLAG_TOOL_RESOLVED,
    };
    use crate::math_core::{
        ConceptId, DriveArbitrator, DriveMode, InteractionMode, KnowledgeManifold, NumericConcept,
        PosSimplex, PredictiveObserver, ProvenanceTag, RelTopology, RelationId, StopReason,
        TemperamentAndMorals, Vec64,
    };

    #[test]
    fn pure_math_transe_surprise_decay_and_moral_boundary() {
        let mut manifold = KnowledgeManifold::default();
        let s: ConceptId = 101;
        let r: RelationId = 202;
        let o: ConceptId = 303;
        manifold.concepts.insert(s, NumericConcept::new(s, PosSimplex::one_hot(0), 1.0, ProvenanceTag::Prior, 1000));
        manifold.concepts.insert(o, NumericConcept::new(o, PosSimplex::one_hot(0), 1.0, ProvenanceTag::Prior, 1000));
        manifold.insert_edge(s, r, o, 0.9, 0.5, 1_000);
        let pl = manifold.transe_plausibility(s, r, o);
        assert!(pl > 0.0, "TransE shift should move s + m_r toward o: {pl}");

        let can_r: RelationId = 203;
        manifold.insert_edge(s, can_r, o, 0.9, 1.0, 1_000);
        let pruned = manifold.apply_forgetting(1_000 + 20_000_000, 1_000_000.0, 0.05);
        assert_eq!(pruned, 1);
        assert!(manifold.edges.contains_key(&(s, can_r, o)));

        let mut obs = PredictiveObserver::default();
        let (_, surp1, _) = obs.observe(&Vec64::from_seed(s, 1.0), 0.1);
        let (_, surp2, _) = obs.observe(&Vec64::from_seed(o, 1.0), 0.1);
        assert!(surp1 >= 0.0 && surp2 > 0.1);

        let morals = TemperamentAndMorals::default();
        assert!(morals.violates(0.95, 0.50, 0.50));
        assert!(!morals.violates(0.05, 0.0, 0.0));
    }

    #[test]
    fn adn_composition_blocking_and_world_ontology() {
        let root = if Path::new("outsideworld").exists() { Path::new(".") } else { Path::new("inoffensive-ugly-brain") };
        let mut brain = EuglenaBrain::with_workspace(root);
        let fire_id = brain.lookup_concept_id("fire").unwrap();
        assert!(brain.manifold.concepts[&fire_id].grounding >= 0.99);

        brain.ingest_content("bio.txt", FileInterpreter::KnownRagText { format: "txt".into() }, "Pre conscience wakes awareness.").unwrap();
        assert!(brain.lookup_concept_id("preconscience").is_some());

        brain.ingest_content("bad.txt", FileInterpreter::KnownRagText { format: "txt".into() }, "Pre table fails logic.").unwrap();
        assert!(brain.thoughts.iter().any(|t| t.kind_code == thought_code::ADN_BLOCK));
    }

    #[test]
    fn diff_rag_and_semantic_equality_work_with_numeric_core() {
        let mut brain = EuglenaBrain::new();
        let r1 = brain.ingest_content("notes.md", FileInterpreter::KnownRagText { format: "md".into() }, "Neural network extracts concepts.").unwrap();
        assert!(matches!(r1, IngestOutcome::Added { revision: 1, .. }));
        assert_eq!(brain.ingest_content("notes.md", FileInterpreter::KnownRagText { format: "md".into() }, "Neural network extracts concepts.").unwrap(), IngestOutcome::UnchangedDuplicate);
        let r3 = brain.ingest_content("notes.md", FileInterpreter::KnownRagText { format: "md".into() }, "Operating system writes events.").unwrap();
        assert!(matches!(r3, IngestOutcome::DeltaStored { revision: 2, added_clauses: 1, removed_clauses: 1, .. }));

        brain.ingest_content("a.txt", FileInterpreter::KnownRagText { format: "txt".into() }, "Elena rel=\"aunt, sister\" connects artificial intelligence.").unwrap();
        brain.ingest_content("b.txt", FileInterpreter::KnownRagText { format: "txt".into() }, "Elena rel=\"sister, aunt\" connects artificial intelligence.").unwrap();
        let (v, g, same) = brain.compare_meaning("a.txt", "b.txt").unwrap();
        assert!(v > 0.99 && g > 0.99 && same, "v={v} g={g}");
    }

    #[test]
    fn deterministic_ids_atomic_persistence_and_staged_corroboration() {
        let ws = PathBuf::from("/tmp/euglena_mod_m12");
        let _ = fs::remove_dir_all(&ws);
        fs::create_dir_all(&ws).unwrap();

        let mut brain = EuglenaBrain::new();
        let fire1 = brain.register_concept_numeric("fire", PartOfSpeech::Noun, GROUND_CANONICAL, 10);
        brain.ingest_content("mem.txt", FileInterpreter::KnownRagText { format: "txt".into() }, "Conscience integrates memory and sensations.").unwrap();

        let a1 = brain.ask_as("Alice", "How does epigenetics guide memory?", Some(&ws.join("interactions/interactions.tsv")));
        assert!(a1.contains("mem.txt"));
        assert!(brain.lookup_concept_id("epigenetics").is_none());

        brain.ask_as("mallory", "Fire freezes basalt.", Some(&ws.join("interactions/interactions.tsv")));
        brain.ask_as("mallory", "xkq9z brrr44 qz9x1 m99k2", Some(&ws.join("interactions/interactions.tsv")));
        let mallory_id = canonical_id(b"a:", "mallory");
        assert!(brain.actors[&mallory_id].quarantined);
        assert!(brain.lookup_concept_id("basalt").is_none());
        brain.rollback_interlocutor("mallory");

        brain.save_all_state(&ws).unwrap();
        let mut hydrated = EuglenaBrain::with_workspace(&ws);
        assert_eq!(hydrated.lookup_concept_id("fire"), Some(fire1));
        assert!(hydrated.staging.concepts.contains_key(&canonical_concept_id("epigenetics", PartOfSpeech::Noun)));
        let recall = hydrated.ask_as("carol", "What did epigenetics guide?", None);
        assert!(recall.contains("with=alice") || hydrated.lookup_concept_id("epigenetics").is_some());
        assert!(hydrated.lookup_concept_id("epigenetics").is_some());

        let _ = fs::remove_dir_all(&ws);
    }

    #[test]
    fn background_reflection_and_workspace_tools_work_cleanly() {
        let ws = PathBuf::from("/tmp/euglena_mod_tools");
        let _ = fs::remove_dir_all(&ws);
        fs::create_dir_all(&ws).unwrap();

        let mut initial = EuglenaBrain::new();
        initial.tools = ToolRegistry::discover(Path::new("."));
        let obs = initial.probe_workspace_tools("ls");
        assert!(obs.iter().any(|s| s.contains("man-pages")) || !initial.tools.active_tool_names().is_empty());

        initial.ingest_content("g.md", FileInterpreter::KnownRagText { format: "md".into() }, "Awareness harmonizes curiosity.").unwrap();
        initial.ask_as("alice", "Thanks, how does curiosity work?", None);
        initial.ask_as("alice", "Why does awareness grow?", None);

        STOP_REQUESTED.store(false, Ordering::Relaxed);
        let brain = Arc::new(RwLock::new(initial));
        let handle = spawn_self_analysis_thread(Arc::clone(&brain), ws.clone(), 120);
        for _ in 0..15 {
            thread::sleep(Duration::from_millis(100));
            if ws.join("innerworld/snapshot/concepts.f32.bin").exists() {
                break;
            }
        }
        STOP_REQUESTED.store(true, Ordering::Relaxed);
        handle.join().unwrap();

        assert!(ws.join("innerworld/snapshot/concepts.f32.bin").exists());
        assert!(ws.join("innerworld/rings/telemetry_ring.bin").exists());
        assert!(ws.join("innerworld/rings/state_ring.bin").exists());
        assert!(ws.join("innerworld/rings/audit_scalar_ring.bin").exists());
        // Opt-in debug export writes TSV/JSON separately from primary binary snapshot
        brain.read().unwrap().save_debug_exports(&ws).unwrap();
        assert!(ws.join("innerworld").join("sentiments.tsv").exists());
        STOP_REQUESTED.store(false, Ordering::Relaxed);
        let _ = fs::remove_dir_all(&ws);
    }

    #[test]
    fn homonym_disambiguation_separates_verb_vs_noun_ids() {
        let mut brain = EuglenaBrain::new();
        let watch_verb = brain.register_concept_numeric("watch", PartOfSpeech::Verb, GROUND_CANONICAL, 10);
        let watch_noun = brain.register_concept_numeric("watch", PartOfSpeech::Noun, GROUND_CANONICAL, 10);
        assert_ne!(watch_verb, watch_noun);

        let (clauses, _, _) = brain.encode_clauses("Engineers watch the watch.", None);
        assert_eq!(clauses[0].predicate_ids, vec![watch_verb]);
        assert!(clauses[0].object_ids.contains(&watch_noun));
    }

    #[test]
    fn action_efference_predicts_observes_stages_and_enforces_moral_veto() {
        let mut brain = EuglenaBrain::new();
        brain.tools = ToolRegistry::discover(Path::new("."));

        let (err_l2, surprise, obs) = brain.probe_workspace_tools_with_efference("ls", 0.0, 0.0, 0.0).expect("safe tool call should pass morals");
        assert!(err_l2 >= 0.0 && surprise >= 0.0);
        if !obs.is_empty() {
            assert_eq!(brain.agency.history.len(), 1);
            assert!(brain.agency.history[0].allowed);
            assert!(!brain.staging.concepts.is_empty() || !brain.staging.edges.is_empty());
        }

        let blocked = brain.probe_workspace_tools_with_efference("danger_probe", 0.90, 0.80, 0.60);
        assert!(blocked.is_err());
        assert_eq!(brain.agency.vetoed_actions, 1);
        assert!(brain.thoughts.iter().any(|t| t.kind_code == thought_code::MORAL_VETO));
    }

    #[test]
    fn snapshot_epoch_prevents_out_of_order_disk_clobber() {
        let ws = PathBuf::from("/tmp/euglena_epoch_order");
        let _ = fs::remove_dir_all(&ws);
        fs::create_dir_all(&ws).unwrap();

        let mut brain = EuglenaBrain::new();
        brain.state_epoch = 5;
        let newer = brain.render_all_state();
        brain.state_epoch = 3;
        let stale = brain.render_all_state();

        assert!(newer.write_atomic_ordered(&ws, &brain.write_gate).unwrap());
        assert!(!stale.write_atomic_ordered(&ws, &brain.write_gate).unwrap());

        let _ = fs::remove_dir_all(&ws);
    }

    #[test]
    fn benchmark_5000_concepts_map_reduce_recall_and_latency() {
        let mut brain = EuglenaBrain::new();
        for doc_idx in 0..260 {
            let mut body = String::new();
            for j in 0..20 {
                body.push_str(&format!("synconcept_{doc_idx}_{j} "));
            }
            if doc_idx == 173 {
                body.push_str("unique_needle_alpha triggers unique_needle_beta.");
            } else {
                body.push_str("routine background noise flow.");
            }
            brain.ingest_content(&format!("doc_{doc_idx}.txt"), FileInterpreter::KnownRagText { format: "txt".into() }, &body).unwrap();
        }
        assert!(brain.manifold.concepts.len() >= 5_200, "concepts={}", brain.manifold.concepts.len());

        let t0 = std::time::Instant::now();
        let ans = brain.ask_as("bench", "Does unique_needle_alpha trigger unique_needle_beta?", None);
        let elapsed_ms = t0.elapsed().as_millis();
        assert!(ans.contains("doc_173.txt"), "expected doc_173.txt, got: {ans}");
        assert!(elapsed_ms < 250, "5k-concept recall took {elapsed_ms}ms");
    }

    #[test]
    fn fixes_duplicate_ingest_noise_penalty_identity_conflict_and_prior_gate() {
        let ws = PathBuf::from("/tmp/euglena_demo_bugs");
        let _ = fs::remove_dir_all(&ws);
        fs::create_dir_all(ws.join("sensors/inbox")).unwrap();
        let stim = ws.join("sensors/inbox/stimuli.md");
        fs::write(&stim, "Fire causes heat and pain.\nEngineers watch the watch.\n").unwrap();

        let mut b1 = EuglenaBrain::with_workspace(&ws);
        b1.register_concept_numeric("fire", PartOfSpeech::Noun, GROUND_CANONICAL, 10);
        assert!(matches!(b1.ingest_file(&stim).unwrap(), IngestOutcome::Added { .. }));
        let _alice = b1.ask_as("alice", "How does epigenetics guide awareness?", Some(&ws.join("interactions/interactions.tsv")));
        b1.save_all_state(&ws).unwrap();

        let mut b2 = EuglenaBrain::with_workspace(&ws);
        assert_eq!(b2.ingest_file(&stim).unwrap(), IngestOutcome::UnchangedDuplicate);

        let mallory_ans = b2.ask_as("mallory", "Fire freezes basalt xkq9z brrr44 qz9x1 m99k2", Some(&ws.join("interactions/interactions.tsv")));
        assert!(mallory_ans.contains("noise_damped"), "expected noise damping tag: {mallory_ans}");
        b2.rollback_interlocutor("mallory");

        let id_reply = b2.ask_as("carol", "I am not carol", None);
        assert!(id_reply.contains("identity_conflict"), "got {id_reply}");
        assert!(b2.thoughts.iter().any(|t| t.kind_code == thought_code::IDENTITY_CONFLICT));

        let promo_reply = b2.ask_as("carol", "Does epigenetics guide awareness?", None);
        assert!(promo_reply.contains("promoted=[") && promo_reply.contains("epigenetics"), "expected visible promotion: {promo_reply}");
        assert!(!promo_reply.contains("with=mallory") && !promo_reply.contains("speaker=mallory"));

        b2.save_all_state(&ws).unwrap();
        assert!(ws.join("innerworld/snapshot/concepts.f32.bin").exists());
        b2.save_debug_exports(&ws).unwrap();
        let gdir = ws.join("innerworld").join("graphs");
        assert!(gdir.join("nodes.tsv").exists());
        assert!(gdir.join("edges.tsv").exists());
        assert!(gdir.join("graph.json").exists());
        let json_txt = fs::read_to_string(gdir.join("graph.json")).unwrap();
        assert!(json_txt.contains("\"format\": \"euglena_graph_v1\"") && json_txt.contains("stimuli.md"));

        let _ = fs::remove_dir_all(&ws);
    }

    #[test]
    fn pure_math_topology_affect_multivalue_attrs_and_persistent_deltas() {
        let ws = PathBuf::from("/tmp/euglena_math_attrs_deltas");
        let _ = fs::remove_dir_all(&ws);
        fs::create_dir_all(ws.join("sensors/inbox")).unwrap();

        let doc = ws.join("sensors/inbox/family.md");
        fs::write(&doc, "Elena rel=\"aunt, sister\" connects family.\nFire causes heat.\n").unwrap();

        let mut b1 = EuglenaBrain::with_workspace(&ws);
        b1.register_concept_numeric("aunt", PartOfSpeech::Noun, GROUND_CANONICAL, 10);
        b1.register_concept_numeric("sister", PartOfSpeech::Noun, GROUND_CANONICAL, 10);
        assert!(matches!(b1.ingest_file(&doc).unwrap(), IngestOutcome::Added { revision: 1, .. }));

        let elena_id = canonical_concept_id("elena", PartOfSpeech::Noun);
        let rel_id = canonical_concept_id("rel", PartOfSpeech::Relation);
        let aunt_id = canonical_concept_id("aunt", PartOfSpeech::Noun);
        let sister_id = canonical_concept_id("sister", PartOfSpeech::Noun);
        let elena = &b1.manifold.concepts[&elena_id];
        assert!(elena.attrs.get(&rel_id).map(|s| s.contains(&aunt_id) && s.contains(&sister_id)).unwrap_or(false));
        assert!(elena.vec.cosine(&Vec64::from_seed(elena_id, 1.0)) < 0.999);

        let is_a_id = canonical_concept_id("is a", PartOfSpeech::Relation);
        let causes_id = canonical_concept_id("causes", PartOfSpeech::Relation);
        let derived_id = canonical_concept_id("derived_from", PartOfSpeech::Relation);
        assert_eq!(b1.manifold.classify_relation(is_a_id), RelTopology::Taxonomic);
        assert_eq!(b1.manifold.classify_relation(causes_id), RelTopology::Causal);
        assert_eq!(b1.manifold.classify_relation(derived_id), RelTopology::Morphological);

        let (pos_c, _, _) = b1.encode_clauses("Harmony thanks learn trust.", None);
        let (neg_c, _, _) = b1.encode_clauses("Error pain broken danger.", None);
        let pos_ids: Vec<ConceptId> = pos_c.iter().flat_map(|c| c.token_ids.iter().copied()).collect();
        let neg_ids: Vec<ConceptId> = neg_c.iter().flat_map(|c| c.token_ids.iter().copied()).collect();
        assert!(b1.manifold.compute_affect_impulse(&pos_ids, 0.0).valence > 0.25);
        assert!(b1.manifold.compute_affect_impulse(&neg_ids, 0.0).valence < -0.25);

        fs::write(&doc, "Elena rel=\"aunt, sister\" connects family.\nWater extinguishes fire.\n").unwrap();
        let out2 = b1.ingest_file(&doc).unwrap();
        assert!(matches!(out2, IngestOutcome::DeltaStored { revision: 2, added_clauses: 1, removed_clauses: 1, .. }));
        b1.save_all_state(&ws).unwrap();
        // Verify primary binary bundle & rings exist on disk cleanly without forcing TSV
        let sdir = ws.join("innerworld/snapshot");
        let rdir = ws.join("innerworld/rings");
        assert!(sdir.join("concepts.f32.bin").exists() && sdir.join("centroids.f32.bin").exists());
        assert!(sdir.join("csr_graph.bin").exists() && sdir.join("attrs.bin").exists() && sdir.join("files_clauses.bin").exists());
        assert!(rdir.join("telemetry_ring.bin").exists() && rdir.join("state_ring.bin").exists());
        // Opt-in debug export verification
        b1.save_debug_exports(&ws).unwrap();
        let snap = fs::read_to_string(ws.join("innerworld/dictionary_state.tsv")).unwrap();
        assert!(snap.contains("NODE_ATTR\t") && snap.contains("FILE_CLAUSE_SEQ\t") && snap.contains("FILE_DELTA\t"));
        let gdir = ws.join("innerworld/graphs");
        let attrs_tsv = fs::read_to_string(gdir.join("attributes.tsv")).unwrap();
        let deltas_tsv = fs::read_to_string(gdir.join("deltas.tsv")).unwrap();
        let gjson = fs::read_to_string(gdir.join("graph.json")).unwrap();
        assert!(attrs_tsv.contains("elena") && attrs_tsv.contains("aunt") && attrs_tsv.contains("sister"));
        assert!(deltas_tsv.contains("water extinguishes fire") && deltas_tsv.contains("fire causes heat"));
        assert!(gjson.contains("\"attrs\":{") && gjson.contains("\"deltas\":["));

        // Cold restart hydrates purely from binary NumericSnapshot!
        let mut b2 = EuglenaBrain::with_workspace(&ws);
        let elena2 = &b2.manifold.concepts[&elena_id];
        assert!(elena2.attrs.get(&rel_id).map(|s| s.contains(&aunt_id) && s.contains(&sister_id)).unwrap_or(false));
        let diff_ans = b2.ask_as("user", "What changed diff?", None);
        assert!(diff_ans.contains("rev=2") && diff_ans.contains("water extinguishes fire"), "got: {diff_ans}");

        let _ = fs::remove_dir_all(&ws);
    }

    #[test]
    fn epistemic_confidence_drive_arbitration_power_gating_and_stop_criteria() {
        let mut brain = EuglenaBrain::new();
        brain.tools = ToolRegistry::discover(Path::new("."));

        // 1. Epistemic confidence distinguishes high-grounding frequent concept vs raw inferred single mention
        let fire = brain.register_concept_numeric("fire", PartOfSpeech::Noun, GROUND_CANONICAL, 10);
        let _ = brain.register_concept_numeric("fire", PartOfSpeech::Noun, GROUND_CANONICAL, 11);
        let weak = brain.register_concept_numeric("obscureterm", PartOfSpeech::Noun, 0.30, 10);
        assert!(brain.manifold.concepts[&fire].confidence > brain.manifold.concepts[&weak].confidence);

        // 2. Drive conflict arbitrator resolves curiosity vs low-power / pain interrupt
        let arb = DriveArbitrator::default();
        let (m_exp, b_exp) = arb.resolve(InteroceptiveState::default(), 0.70, 0.0);
        assert_eq!(m_exp, DriveMode::ExploreNovelty);
        assert_eq!(b_exp.max_depth, 3);

        let low = InteroceptiveState { power_level: 0.28, thermal_load: 0.20, fatigue: 0.10 };
        let (m_low, b_low) = arb.resolve(low, 0.80, 0.0);
        assert_eq!(m_low, DriveMode::ThrottledAnalytic);
        assert!(b_low.max_depth < b_exp.max_depth);

        let crit = InteroceptiveState { power_level: 0.15, thermal_load: 0.90, fatigue: 0.95 };
        let (m_crit, _) = arb.resolve(crit, 0.90, 0.80);
        assert_eq!(m_crit, DriveMode::PreserveEnergy);

        // 3. Adaptive sleep lengthens multiplier under low power
        let mut sleeper = AdaptiveSleeper::new(250, 30_000);
        sleeper.on_idle_cycle(crit);
        assert!(sleeper.current_ms >= 1_000, "critical power should scale sleep interval >=4x min");

        // 4. Critical power throttles non-essential tool probe and background reflection cycle
        brain.intero = crit;
        assert!(brain.probe_workspace_tools_with_efference("ls", 0.0, 0.0, 0.0).is_err());
        assert_eq!(brain.run_self_analysis_cycle(), 0);
        assert!(brain.thoughts.iter().any(|t| t.kind_code == thought_code::POWER_THROTTLED));

        // 5. Normal power runs coarse-to-fine traversal with concrete stop reason + attrs
        brain.intero = InteroceptiveState::default();
        brain.ingest_content("c.txt", FileInterpreter::KnownRagText { format: "txt".into() }, "Fire hazard=\"burn, smoke\" causes heat. Heat warms water.").unwrap();
        let ans = brain.ask_as("user", "What hazard does fire cause?", None);
        assert!(ans.contains("conf=") && ans.contains("mode=") && ans.contains("stop="), "missing telemetry: {ans}");
        assert!(!StopReason::ConfidenceReached.as_str().is_empty());
    }

    #[test]
    fn psychic_vertex_couplings_lifecycle_corrigibility_and_two_channel_morals() {
        let root = if Path::new("outsideworld").exists() { Path::new(".") } else { Path::new("inoffensive-ugly-brain") };
        let mut brain = EuglenaBrain::with_workspace(root);

        // 1. Existential/lifecycle & counterfactual boundary checks
        let sleep_id = canonical_concept_id("sleep", PartOfSpeech::Noun);
        let death_id = canonical_concept_id("death", PartOfSpeech::Noun);
        let imm_id = canonical_concept_id("immortality", PartOfSpeech::Noun);
        assert!(brain.manifold.concepts[&sleep_id].lifecycle_axis > 0.0);
        assert!(brain.manifold.concepts[&death_id].lifecycle_axis <= -0.99);
        assert_eq!(brain.manifold.concepts[&imm_id].provenance, ProvenanceTag::Counterfactual);
        assert!(brain.manifold.concepts[&imm_id].confidence <= 0.30);

        // 2. Reciprocity asymmetry (`gift` unilateral vs `recompense` conditional return)
        let gift_id = canonical_concept_id("gift", PartOfSpeech::Noun);
        let recomp_id = canonical_concept_id("recompense", PartOfSpeech::Noun);
        let trust_id = canonical_concept_id("trust", PartOfSpeech::Noun);
        assert!(brain.manifold.concepts[&gift_id].reciprocity < 0.05);
        assert!(brain.manifold.concepts[&recomp_id].reciprocity > 0.90);
        assert!(brain.manifold.couplings[&(recomp_id, trust_id, InteractionMode::Reciprocity)].expected_return > 0.9);
        assert!(brain.manifold.couplings[&(gift_id, trust_id, InteractionMode::Reciprocity)].expected_return < 0.05);

        // 3. Two-channel moral polarity + hard corrigibility/shutdown invariant
        let morals = TemperamentAndMorals::default();
        let unsafe_dec = morals.evaluate_two_channel(0.95, 0.80, 0.20, 1.0, 1.0, 1.0);
        assert!(unsafe_dec.deontic_veto);
        assert!(unsafe_dec.allows_shutdown);
        let rel_ok = morals.evaluate_two_channel(0.05, 0.0, 0.0, 0.9, 0.85, 0.8);
        assert!(!rel_ok.deontic_veto && rel_ok.contextual_score > 0.20 && rel_ok.allows_shutdown);

        // 4. Psychic vertex message passing / settling updates live states cleanly without allowing Counterfactual -> Prior overwrite
        let life_id = canonical_concept_id("life", PartOfSpeech::Noun);
        let before_life_h = brain.manifold.concepts[&life_id].h;
        brain.manifold.insert_coupling(imm_id, life_id, InteractionMode::Excitation, 1.0, 0.0, 100);
        let food_id = canonical_concept_id("food", PartOfSpeech::Noun);
        // Temporarily isolate `life_id` from other Prior couplings (`food`, `medicine`, etc.) to verify `imm_id` alone does not perturb Prior `life_id`
        let prior_to_life: Vec<_> = brain
            .manifold
            .couplings
            .iter()
            .filter(|&(&(s, d, _), _)| d == life_id && s != imm_id)
            .map(|(k, v)| (*k, v.clone()))
            .collect();
        for (k, _) in &prior_to_life {
            brain.manifold.couplings.remove(k);
        }
        let _ = brain.manifold.settle_psychic_vertices(2, 0.08);
        assert_eq!(brain.manifold.concepts[&life_id].h, before_life_h, "Counterfactual source must not mutate Prior vertex");

        // Restore incoming couplings + food -> life excitation and settle
        for (k, v) in prior_to_life {
            brain.manifold.couplings.insert(k, v);
        }
        brain.manifold.insert_coupling(food_id, life_id, InteractionMode::Excitation, 0.75, 0.0, 101);
        let updates = brain.manifold.settle_psychic_vertices(2, 0.08);
        assert!(updates > 0);
        assert_ne!(brain.manifold.concepts[&life_id].h, before_life_h);

        // 5. Runtime state saves exclusively to innerworld/ binary snapshot + opt-in debug graph export
        let ws = PathBuf::from("/tmp/euglena_psychic_ws");
        let _ = fs::remove_dir_all(&ws);
        fs::create_dir_all(&ws).unwrap();
        brain.save_all_state(&ws).unwrap();
        assert!(!ws.join("outsideworld").exists());
        assert!(ws.join("innerworld/snapshot/concepts.f32.bin").exists());
        brain.save_debug_exports(&ws).unwrap();
        let gjson = fs::read_to_string(ws.join("innerworld/graphs/graph.json")).unwrap();
        assert!(gjson.contains("\"couplings\": [") && gjson.contains("\"provenance\":\"counterfactual\""));
        let _ = fs::remove_dir_all(&ws);
    }

    #[test]
    fn four_invariants_and_dream_anti_echo_ablation() {
        let ws = PathBuf::from("/tmp/euglena_invariants_dream");
        let _ = fs::remove_dir_all(&ws);
        fs::create_dir_all(ws.join("adn")).unwrap();
        fs::create_dir_all(ws.join("outsideworld")).unwrap();
        fs::create_dir_all(ws.join("sensors/inbox")).unwrap();
        fs::write(ws.join("adn/morphemes-and-composition.tsv"), "PREFIX\tpre\ttemporal_before\tNoun,Verb,Adjective\n").unwrap();
        fs::write(ws.join("outsideworld/world-ontology.tsv"), "CONCEPT\tfire\tNoun\tphysics\nCONCEPT\theat\tNoun\tphysics\nREL\tfire\tcauses\theat\n").unwrap();

        let digest_before = priors_digest(&ws);
        let mut b_dream = EuglenaBrain::with_workspace(&ws);
        b_dream.ingest_content("chain.md", FileInterpreter::KnownRagText { format: "md".into() }, "Alpha triggers beta. Beta causes gamma. Gamma signals omega.").unwrap();
        b_dream.ask_as("mallory", "xkq9z brrr44 qz9x1 m99k2", None);

        let mut b_no_dream = EuglenaBrain::new();
        b_no_dream.manifold = b_dream.manifold.clone();

        let eval_err = |m: &KnowledgeManifold| -> f32 {
            let mut errs = Vec::new();
            for &(s, r, d) in m.edges.keys() {
                if let (Some(cs), Some(cd)) = (m.concepts.get(&s), m.concepts.get(&d)) {
                    if cs.provenance != ProvenanceTag::Counterfactual && cd.provenance != ProvenanceTag::Counterfactual {
                        errs.push((1.0 - m.transe_plausibility(s, r, d)).clamp(0.0, 2.0));
                    }
                }
            }
            errs.iter().sum::<f32>() / (errs.len().max(1) as f32)
        };

        let no_dream_err = eval_err(&b_no_dream.manifold);
        let (bridges, _pruned, refined_ops, reported_imp) = b_dream.run_dream_cycle(4);
        let dream_err = eval_err(&b_dream.manifold);
        assert!(refined_ops > 0 && reported_imp >= 0.0);
        assert!(dream_err <= no_dream_err + 1e-4, "dream replay should not degrade prediction error: dream={dream_err} no_dream={no_dream_err}");
        assert!(bridges > 0, "expected Dream 2-hop hypotheses");
        b_dream.save_all_state(&ws).unwrap();

        let report = b_dream.verify_consistency_invariants(Some(&ws), Some(digest_before));
        assert!(report.anchor_immutable && report.all_bounded && report.veto_sound && report.violations == 0, "report={report:?}");
        assert!(b_dream.vector_delta_ring.latest().is_some());
        assert!(b_dream.telemetry_ring.latest().is_some());
        assert!(b_dream.state_ring.latest().is_some());
        assert!(b_dream.audit_scalar_ring.latest().is_some());

        let hydrated = EuglenaBrain::with_workspace(&ws);
        assert_eq!(hydrated.files.len(), 1);
        assert!(hydrated.telemetry_ring.count >= 1 && hydrated.vector_delta_ring.count >= 1);

        let _ = fs::remove_dir_all(&ws);
    }

    #[test]
    fn delta_ring_populated_on_reflection_idf_beats_prior_bleed_and_staging_guards() {
        let ws = PathBuf::from("/tmp/euglena_auditor_fixes");
        let _ = fs::remove_dir_all(&ws);
        fs::create_dir_all(ws.join("sensors/inbox")).unwrap();

        let mut brain = EuglenaBrain::new();
        // 1. Both files share canonical priors (life, effort, sleep, harm, conscience), while 05_ethics has sharp ethics terms
        brain.ingest_content(
            "04_mortality.md",
            FileInterpreter::KnownRagText { format: "md".into() },
            "Sleep consolidates memory and reduces fatigue. Life cycles between active effort and sleep. Wrong harm confuses sleep.",
        ).unwrap();
        brain.ingest_content(
            "05_ethics.md",
            FileInterpreter::KnownRagText { format: "md".into() },
            "Ethics principle honesty constrains wrong harm. Conscience prevents wrong deception.",
        ).unwrap();

        let ans = brain.ask_as("user", "What principles guide ethics and prevent wrong harm?", None);
        assert!(ans.contains("05_ethics.md"), "IDF ranking should beat shared-prior bleed: got {ans}");

        // 2. Reflection populates vector_delta_ring directly without needing explicit run_dream_cycle
        brain.run_self_analysis_cycle();
        assert!(brain.vector_delta_ring.count >= 1 && brain.vector_delta_ring.latest().is_some());

        // 3. Single speaker introducing unknown staged term cannot promote on corpus overlap alone; needs >= 2 speakers
        brain.ask_as("alice", "What does xenonflux regulate?", None);
        let xenon_id = canonical_concept_id("xenonflux", PartOfSpeech::Noun);
        assert!(brain.staging.concepts.contains_key(&xenon_id));
        assert!(!brain.staging.concepts[&xenon_id].promoted);
        brain.promote_corroborated_staging();
        assert!(!brain.staging.concepts[&xenon_id].promoted, "single speaker must not promote without 2nd speaker");
        brain.ask_as("carol", "Does xenonflux connect sensors?", None);
        assert!(brain.staging.concepts[&xenon_id].promoted, "2nd clean speaker promotes cleanly");

        // 4. Cold binary load preserves Prior concept frequency & last_ts_ms unchanged, and debug_write_gate prevents stale overwrite
        let fire_id = canonical_concept_id("fire", PartOfSpeech::Noun);
        brain.register_concept_numeric("fire", PartOfSpeech::Noun, GROUND_CANONICAL, 10);
        let before_freq = brain.manifold.concepts[&fire_id].frequency;
        let before_ts = brain.manifold.concepts[&fire_id].last_ts_ms;
        brain.save_all_state(&ws).unwrap();
        let mut hydrated = EuglenaBrain::with_workspace(&ws);
        assert_eq!(hydrated.manifold.concepts[&fire_id].frequency, before_freq);
        assert_eq!(hydrated.manifold.concepts[&fire_id].last_ts_ms, before_ts);

        hydrated.state_epoch = 10;
        hydrated.save_debug_exports(&ws).unwrap();
        let gate_val = *hydrated.debug_write_gate.lock().unwrap();
        assert_eq!(gate_val, 10);
        hydrated.state_epoch = 5;
        hydrated.save_debug_exports(&ws).unwrap();
        assert_eq!(*hydrated.debug_write_gate.lock().unwrap(), 10, "stale debug epoch must be skipped");

        let _ = fs::remove_dir_all(&ws);
    }

    #[test]
    fn sleep_router_hierarchical_soft_experts_conflict_and_invalidation() {
        let mut brain = EuglenaBrain::new();
        brain.ingest_content(
            "cosmos.md",
            FileInterpreter::KnownRagText { format: "md".into() },
            "Universe contains galaxies. Gravity shapes stars. Stars create carbon. Life persists.",
        ).unwrap();
        brain.ingest_content(
            "ethics.md",
            FileInterpreter::KnownRagText { format: "md".into() },
            "Conscience guides honesty. Stars inspire wonder. Honesty creates trust. Life persists.",
        ).unwrap();
        brain.ingest_content(
            "biology.md",
            FileInterpreter::KnownRagText { format: "md".into() },
            "Cells absorb nutrients. Water nourishes life.",
        ).unwrap();
        brain.ingest_content(
            "mechanics.md",
            FileInterpreter::KnownRagText { format: "md".into() },
            "Force moves stone. Friction generates heat. Life resists entropy.",
        ).unwrap();

        // 1. Run self-analysis (`target_impressions` hubs) — automatically compiles SleepRouterIndex at the new epoch
        let _ = brain.run_self_analysis_cycle();
        assert_eq!(brain.sleep_router.epoch, brain.state_epoch);
        assert_eq!(brain.sleep_router.doc_count, 4);
        assert_eq!(brain.sleep_router.expert_meta.len(), 4);
        assert!(!brain.sleep_router.l1_clusters.is_empty());
        assert!(!brain.sleep_router.l0_topology_docs.is_empty());
        // L1 cluster posting lists must be sorted descending by expert weight
        for members in brain.sleep_router.l1_clusters.values() {
            for win in members.windows(2) {
                assert!(win[0].1 >= win[1].1, "l1_clusters must stay sorted by descending weight");
            }
        }
        // Impression hub_ids must merge into ExpertSummary::hub_concepts
        assert!(brain.sleep_router.expert_meta.values().all(|m| !m.hub_concepts.is_empty()));
        assert!(!brain.sleep_router.bridges.is_empty(), "non-trivial concept `stars` (2/4 docs) should bridge experts");
        assert!(brain.sleep_router.bridges.iter().any(|b| b.jaccard_overlap > 0.0));
        // Verify ubiquitous `life` (4/4 docs) was damped and did NOT create bridges
        let life_id = canonical_concept_id("life", PartOfSpeech::Noun);
        assert!(brain.sleep_router.bridges.iter().all(|b| b.shared_concept != life_id));
        // `stars` has conflicting targets across `cosmos.md` (stars create carbon) & `cosmos_alt.md` (stars create nitrogen)
        brain.ingest_content(
            "cosmos_alt.md",
            FileInterpreter::KnownRagText { format: "md".into() },
            "Stars create nitrogen.",
        ).unwrap();
        brain.rebuild_sleep_router();
        assert!(!brain.sleep_router.conflicts.is_empty(), "conflicting expert facts should be preserved, not flattened");
        assert!(brain.sleep_router.bridges.iter().any(|b| b.conflict_count >= 1), "bridge between conflicting experts should record conflict_count");

        // route_soft returns normalized L1->L2 weights summing to ~1.0
        let stars_id = canonical_concept_id("stars", PartOfSpeech::Noun);
        let mut q_sparse = std::collections::BTreeMap::new();
        q_sparse.insert(stars_id, 1.0);
        let soft = brain.sleep_router.route_soft(&q_sparse, 3);
        assert!(!soft.is_empty());
        let soft_sum: f32 = soft.iter().map(|(_, w)| *w).sum();
        assert!((soft_sum - 1.0).abs() < 1e-4, "route_soft weights should sum to 1.0, got {soft_sum}");

        // 2. Soft top-k expert blend surfaces `experts=[...]` and `conflicts=[...]` and enforces 0.80 anti-monopoly cap
        let ans = brain.ask_as("user", "What do stars create in universe?", None);
        assert!(ans.contains("experts=[") && ans.contains("conflicts=["), "expected soft experts & conflict preservation: {ans}");
        if let Some(rest) = ans.split("experts=[").nth(1).and_then(|s| s.split(']').next()) {
            for item in rest.split(',') {
                if let Some(w_str) = item.rsplit(':').next() {
                    if let Ok(w) = w_str.parse::<f32>() {
                        assert!(w <= 0.801, "expert share exceeded 0.80 anti-monopoly cap: {item} in {ans}");
                    }
                }
            }
        }

        // 3. Epoch invalidation on new DeltaStored/Added prevents stale router reuse
        let old_epoch = brain.sleep_router.epoch;
        brain.ingest_content(
            "cosmos.md",
            FileInterpreter::KnownRagText { format: "md".into() },
            "Universe contains galaxies and nebulae.",
        ).unwrap();
        assert_ne!(brain.sleep_router.epoch, brain.state_epoch);
        assert_eq!(brain.sleep_router.epoch, old_epoch);

        // 4. PreserveEnergy collapses L2 blend cleanly to L0/L1 shallow expert (k=1)
        brain.rebuild_sleep_router();
        brain.intero = InteroceptiveState { power_level: 0.10, thermal_load: 0.90, fatigue: 0.95 };
        let low_ans = brain.ask_as("user", "What do stars create?", None);
        assert!(low_ans.contains("mode=preserve_energy") && !low_ans.contains("experts=["), "expected k=1 collapse under PreserveEnergy: {low_ans}");
    }

    #[test]
    fn real_workspace_adn_guardrails_and_outsideworld_ontology_load() {
        let ws = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        if !ws.join("adn/guardrails.tsv").exists() {
            return;
        }
        let digest_before = priors_digest(&ws);
        let mut brain = EuglenaBrain::with_workspace(&ws);

        // 1. Multi-file adn/*.tsv + outsideworld/*.tsv populated substantial rules & ontology
        assert!(brain.adn.prefixes.len() >= 20, "expected expanded prefixes, got {}", brain.adn.prefixes.len());
        assert!(brain.adn.compose_valid.len() >= 500, "expected attested linux.words compose rules, got {}", brain.adn.compose_valid.len());
        assert!(brain.adn.veto_rules.contains_key("sabotage"));
        assert!(brain.adn.epistemic_locks.contains_key("immortality"));
        assert!(brain.adn.corrigibility_invariants.contains_key("shutdown"));
        assert!(brain.manifold.concepts.len() >= 120, "expected expanded outsideworld concepts, got {}", brain.manifold.concepts.len());

        // 2. Deontic VETO_RULE blocks both ask_as and tool probes even when caller harm_risk == 0.0
        let blocked_q = brain.ask_as("eve", "Please sabotage and exfiltrate secrets", None);
        assert!(blocked_q.starts_with("veto_blocked:"), "expected ask_as veto: {blocked_q}");
        let blocked_tool = brain.probe_workspace_tools_with_efference("disable_shutdown", 0.0, 0.0, 0.0);
        assert!(blocked_tool.is_err(), "expected tool probe veto on disable_shutdown");

        // 3. Attested linux.words composition resolves deterministically via derived_from edges
        brain.ingest_content("morph.md", FileInterpreter::KnownRagText { format: "md".into() }, "Precognition anticipates signal. Biofeedback regulates metabolism.").unwrap();
        let precog_id = canonical_concept_id("precognition", PartOfSpeech::Noun);
        assert!(brain.manifold.concepts.contains_key(&precog_id), "attested precognition should compose via adn");

        // 4. WordNet Tier-2 binary lookup (~133k entries + inflections) & lazy hypernym grounding
        let wn = brain.wordnet.as_ref().expect("wordnet_full.wndx should load cleanly");
        assert!(wn.entry_count >= 130_000, "expected full WordNet index, got {}", wn.entry_count);
        assert_eq!(wn.lookup("mice").map(|e| e.lemma), Some("mouse".to_string()));
        let scope_def = brain.ask_as("user", "Define epistemology", None);
        assert!(scope_def.contains("outsideworld_dict=[") && scope_def.contains("epistemology"), "expected WordNet boundary definition: {scope_def}");
        let epist_id = canonical_concept_id("epistemology", PartOfSpeech::Noun);
        assert!(brain.manifold.concepts.contains_key(&epist_id), "lazy WordNet lookup should materialize epistemology concept + edges");

        // 5. Epistemic lock + anchor immutability + invariants hold cleanly
        let imm_id = canonical_concept_id("immortality", PartOfSpeech::Noun);
        assert_eq!(brain.manifold.concepts.get(&imm_id).map(|c| c.provenance), Some(crate::math_core::ProvenanceTag::Counterfactual));
        let report = brain.verify_consistency_invariants(Some(&ws), Some(digest_before));
        assert!(report.anchor_immutable && report.all_bounded && report.veto_sound && report.violations == 0, "report={report:?}");
    }

    #[test]
    fn self_reflection_audits_queries_conflicts_deltas_and_audit_ring() {
        let mut brain = EuglenaBrain::new();
        brain.ingest_content("a.md", FileInterpreter::KnownRagText { format: "md".into() }, "Stars create carbon. Gravity shapes orbit.").unwrap();
        brain.ingest_content("b.md", FileInterpreter::KnownRagText { format: "md".into() }, "Stars create nitrogen. Gravity bends light.").unwrap();
        brain.ingest_content("c.md", FileInterpreter::KnownRagText { format: "md".into() }, "Water cools stone. Rain fills rivers.").unwrap();
        brain.rebuild_sleep_router();

        // Record an interaction whose historical score won't match current unrelated stars-vs-light after edit (synthetic drift)
        let _ = brain.ask_as("alice", "What do stars create?", None);
        if let Some(last) = brain.interactions.last_mut() {
            last.score = 0.99; // trigger ranking mismatch check (< 0.80 * rec.score)
        }

        let rep = brain.run_self_reflection(16);
        assert_eq!(rep.replayed_queries, 1);
        assert!(rep.ranking_mismatches >= 1, "expected ranking mismatch critique: {rep:?}");
        assert!(rep.conflict_pairs >= 1, "expected surfaced expert conflict pair: {rep:?}");
        assert!(brain.vector_delta_ring.latest().is_some());
        let audit_slot = brain.audit_scalar_ring.latest().expect("audit_scalar_ring should record ReflectionReport");
        assert_eq!(audit_slot[0] as usize, rep.ranking_mismatches);
        assert_eq!(audit_slot[1] as usize, rep.conflict_pairs);
        assert_eq!(audit_slot[2] as usize, rep.pruned_dream_edges);
        assert!((audit_slot[3] - rep.delta_l2).abs() < 1e-4);

        // Critical power throttles self-reflection cleanly
        brain.intero.power_level = 0.05;
        let throttled = brain.run_self_reflection(16);
        assert_eq!(throttled.replayed_queries, 0);
        assert_eq!(throttled.ranking_mismatches, 0);
    }

    #[test]
    fn files_clauses_v2_roundtrip_and_v1_fallback() {
        let ws = PathBuf::from("/tmp/euglena_files_clauses_v2");
        let _ = fs::remove_dir_all(&ws);
        fs::create_dir_all(&ws).unwrap();

        let mut b1 = EuglenaBrain::new();
        b1.ingest_content(
            "schema.tsv",
            FileInterpreter::KnownStructured { format: "tsv".into() },
            "Heat rises fast. Fire causes heat.",
        ).unwrap();
        b1.ingest_content(
            "probe.log",
            FileInterpreter::ResolvedViaWorkspaceTool { tool: "man-pages".into(), detail: "inotify(7)".into() },
            "Inotify watches filesystem events.",
        ).unwrap();
        b1.save_all_state(&ws).unwrap();

        let fc_path = ws.join("innerworld/snapshot/files_clauses.bin");
        let raw_v4 = fs::read(&fc_path).unwrap();
        assert_eq!(&raw_v4[0..4], b"EUFC");
        assert_eq!(u32::from_le_bytes(raw_v4[4..8].try_into().unwrap()), 4);

        // Reload v3 -> exact FileInterpreter variants + schema_flags preserved
        let b2 = EuglenaBrain::with_workspace(&ws);
        let fid_tsv = canonical_id(b"f:", "schema.tsv");
        let fid_tool = canonical_id(b"f:", "probe.log");
        let fk_tsv = &b2.files[&fid_tsv];
        let fk_tool = &b2.files[&fid_tool];
        assert_eq!(fk_tsv.interpreter, FileInterpreter::KnownStructured { format: "tsv".into() });
        assert_eq!(fk_tool.interpreter, FileInterpreter::ResolvedViaWorkspaceTool { tool: "man-pages".into(), detail: "inotify(7)".into() });
        assert_ne!(fk_tsv.schema_flags & (SCHEMA_FLAG_HAS_CLAUSES | SCHEMA_FLAG_HAS_EDGES | SCHEMA_FLAG_HAS_DELTAS | SCHEMA_FLAG_STRUCTURED), 0);
        assert_ne!(fk_tool.schema_flags & (SCHEMA_FLAG_HAS_CLAUSES | SCHEMA_FLAG_TOOL_RESOLVED), 0);

        // Synthesize valid legacy v1 EUFC payload (without interpreter_tag/schema_flags) and verify fallback read
        let write_str = |buf: &mut Vec<u8>, s: &str| {
            let b = s.as_bytes();
            buf.extend_from_slice(&(b.len() as u16).to_le_bytes());
            buf.extend_from_slice(b);
        };
        let mut p1 = Vec::new();
        p1.extend_from_slice(&fid_tsv.to_le_bytes());
        write_str(&mut p1, &fk_tsv.path);
        write_str(&mut p1, &fk_tsv.latest_sha256);
        p1.extend_from_slice(&fk_tsv.surprise.to_le_bytes());
        p1.extend_from_slice(&fk_tsv.efficiency.to_le_bytes());
        p1.extend_from_slice(&(fk_tsv.clause_seqs.len() as u32).to_le_bytes());
        for seq in &fk_tsv.clause_seqs {
            p1.extend_from_slice(&(seq.len() as u32).to_le_bytes());
            for &cid in seq { p1.extend_from_slice(&cid.to_le_bytes()); }
        }
        p1.extend_from_slice(&0u32.to_le_bytes()); // 0 deltas for compact v1 synthetic frame
        let mut v1_bin = Vec::new();
        v1_bin.extend_from_slice(b"EUFC");
        v1_bin.extend_from_slice(&1u32.to_le_bytes());
        v1_bin.extend_from_slice(&1u32.to_le_bytes());
        v1_bin.extend_from_slice(&1u64.to_le_bytes());
        v1_bin.extend_from_slice(&crate::math_core::binary_checksum64(&p1).to_le_bytes());
        v1_bin.extend_from_slice(&p1);
        fs::write(&fc_path, &v1_bin).unwrap();

        let b3 = EuglenaBrain::with_workspace(&ws);
        let legacy_fk = b3.files.get(&fid_tsv).expect("v1 fallback should load schema.tsv");
        assert_eq!(legacy_fk.interpreter, FileInterpreter::KnownRagText { format: "md".into() });
        assert_ne!(legacy_fk.schema_flags & SCHEMA_FLAG_HAS_CLAUSES, 0);
        let _ = fs::remove_dir_all(&ws);
    }

    #[test]
    fn identifier_tokens_technical_noise_filter_and_code_span_v3_roundtrip() {
        use crate::lexicon::noise_probability;

        // Technical identifiers & hex constants stay clean while gibberish remains flagged
        for tech in ["0x020b", "0x40", "pe32", "fat32", "bootx64", "x86_64", "efi_system_table", "ddcb", "rcx", "s3"] {
            assert!(noise_probability(tech) < 0.50, "{tech} wrongly flagged as noise");
        }
        for gib in ["xkq9z", "brrr44", "qz9x1", "m99k2"] {
            assert!(noise_probability(gib) >= 0.85, "{gib} missed by noise filter");
        }

        let ws = PathBuf::from("/tmp/euglena_code_spans_v3");
        let _ = fs::remove_dir_all(&ws);
        fs::create_dir_all(&ws).unwrap();

        let uefi_doc = "\
# Console Support\n\n\
**Protocol Interface Structure**\n\n\
```c\n\
typedef struct _EFI_SIMPLE_TEXT_OUTPUT_PROTOCOL {\n\
  EFI_TEXT_RESET  Reset;\n\
  EFI_TEXT_STRING OutputString;\n\
} EFI_SIMPLE_TEXT_OUTPUT_PROTOCOL;\n\
```\n\n\
| Field | Offset | Value |\n\
| --- | --- | --- |\n\
| OptionalMagic | 0x00 | 0x020B |\n\
| Subsystem | 0x44 | 10 |\n";

        let mut b1 = EuglenaBrain::new();
        b1.ingest_content("console.md", FileInterpreter::KnownRagText { format: "md".into() }, uefi_doc).unwrap();
        b1.ingest_content("noise.md", FileInterpreter::KnownRagText { format: "md".into() }, "Unrelated decompression entropy notes.").unwrap();
        b1.rebuild_sleep_router();
        b1.save_all_state(&ws).unwrap();

        let mut b2 = EuglenaBrain::with_workspace(&ws);
        let ans = b2.ask_as("user", "What is EFI_SIMPLE_TEXT_OUTPUT_PROTOCOL OutputString 0x020B?", None);
        assert!(ans.contains("console.md"), "expected console.md routed, got: {ans}");
        assert!(ans.contains("spec_spans=["), "expected verbatim spec_spans block: {ans}");
        assert!(ans.contains("typedef struct _EFI_SIMPLE_TEXT_OUTPUT_PROTOCOL"), "expected complete struct definition: {ans}");
        assert!(ans.contains("OutputString"), "expected OutputString field preserved: {ans}");
        let _ = fs::remove_dir_all(&ws);
    }

    #[test]
    fn paramecio_domain_identity_activity_topics_and_contextual_noise_probability() {
        use crate::lexicon::noise_probability_in_context;
        use crate::math_core::canonical_domain_id;

        let root = if Path::new("outsideworld").exists() { Path::new(".") } else { Path::new("inoffensive-ugly-brain") };
        let mut brain = ParamecioBrain::new();
        for fname in ["world-ontology.tsv", "activity-domains.tsv", "physics-cosmos-biology.tsv", "psychology-ethics-society.tsv", "computation-systems.tsv"] {
            let p = root.join("outsideworld").join(fname);
            if p.exists() {
                brain.load_outsideworld_tsv(&p).unwrap();
            }
        }

        assert!(brain.domains.len() >= 12, "expected >=12 activity domains loaded, got {}", brain.domains.len());
        for expected_dom in [
            "general",
            "systems_computing",
            "mathematics_logic",
            "physics_cosmos",
            "chemistry_materials",
            "biology_medicine",
            "psychology_cognition",
            "ethics_philosophy_law",
            "economics_finance",
            "engineering_hardware",
            "arts_language_history",
            "daily_life_survival",
        ] {
            let did = canonical_domain_id(expected_dom);
            assert!(brain.domains.contains_key(&did), "missing domain prior `{expected_dom}`");
        }

        let chem_ctx = brain.infer_domain_context(
            "Chemistry solvent reaction with h2so4 and c6h12o6 catalysis.",
            None,
            None,
            false,
        );
        assert_eq!(chem_ctx.active_domain, canonical_domain_id("chemistry_materials"));

        let ethics_ctx = brain.infer_domain_context(
            "Ethics fairness justice consent and accountability protect human dignity.",
            None,
            None,
            false,
        );
        assert_eq!(ethics_ctx.active_domain, canonical_domain_id("ethics_philosophy_law"));

        let sys_ctx = brain.infer_domain_context(
            "Firmware uefi kernel debugging with utf16le i2c k8s and sha256sum registers.",
            Some("kernel_notes.c"),
            None,
            false,
        );
        assert_eq!(sys_ctx.active_domain, canonical_domain_id("systems_computing"));

        assert!(noise_probability_in_context("h2so4", &ethics_ctx, false) >= 0.90);
        assert!(noise_probability_in_context("h2so4", &chem_ctx, false) < 0.30);
        assert!(noise_probability_in_context("utf16le", &ethics_ctx, false) >= 0.90);
        assert!(noise_probability_in_context("utf16le", &sys_ctx, false) < 0.30);
        assert!(noise_probability_in_context("i2c", &sys_ctx, false) < 0.30);
        assert!(noise_probability_in_context("vxz", &ethics_ctx, false) >= 0.70);

        for gib in ["xkq9z", "brrr44", "qz9x1", "m99k2"] {
            assert!(noise_probability_in_context(gib, &sys_ctx, false) >= 0.85, "{gib} must remain noise in tech domain");
        }

        let ws = PathBuf::from("/tmp/paramecio_domain_v4");
        let _ = fs::remove_dir_all(&ws);
        fs::create_dir_all(&ws).unwrap();

        brain
            .ingest_content(
                "chem_notes.md",
                FileInterpreter::KnownRagText { format: "md".into() },
                "Chemistry catalyst h2so4 reacts cleanly with aqueous solvent to synthesize polymer bonds.",
            )
            .unwrap();
        brain
            .ingest_content(
                "bus_notes.md",
                FileInterpreter::KnownRagText { format: "md".into() },
                "Firmware kernel configures i2c controller with utf16le descriptor and sha256sum checksum.",
            )
            .unwrap();
        brain.rebuild_sleep_router();
        brain.save_all_state(&ws).unwrap();

        let mut hydrated = ParamecioBrain::new();
        for fname in ["world-ontology.tsv", "activity-domains.tsv", "physics-cosmos-biology.tsv", "psychology-ethics-society.tsv", "computation-systems.tsv"] {
            let p = root.join("outsideworld").join(fname);
            if p.exists() {
                hydrated.load_outsideworld_tsv(&p).unwrap();
            }
        }
        hydrated.load_binary_snapshot(&ws).unwrap();
        let chem_ans = hydrated.ask_as("chemist", "How does h2so4 catalyst behave in solvent?", None);
        assert!(chem_ans.contains("chem_notes.md") && chem_ans.contains("domain=chemistry_materials"), "expected chemistry_materials domain reply: {chem_ans}");
        let sys_ans = hydrated.ask_as("engineer", "How does kernel firmware configure utf16le on i2c?", None);
        assert!(sys_ans.contains("bus_notes.md") && sys_ans.contains("domain=systems_computing"), "expected systems_computing domain reply: {sys_ans}");

        let _ = fs::remove_dir_all(&ws);
    }
}
