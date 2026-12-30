//! Linux `inotify` + `poll` filesystem watcher, adaptive sleep backoff, and signal handling.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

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

/// Register SIGINT and SIGTERM handlers for clean background thread shutdown.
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
        // Prefer IN_CLOSE_WRITE | IN_MOVED_TO over IN_MODIFY so half-written files are not scanned mid-flush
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
                    let full = if fname.is_empty() {
                        base
                    } else {
                        base.join(&fname)
                    };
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
