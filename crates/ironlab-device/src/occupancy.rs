//! Exclusive occupancy of the NPU tile array.
//!
//! An xclbin reconfigures the array. Two processes loading different designs
//! will clobber each other. v1 is an advisory flock plus a JSON state file.

use serde::{Deserialize, Serialize};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum OccupancyError {
    #[error("NPU is occupied by pid {pid} (bundle {bundle:?}, started_unix={since_unix})")]
    Occupied {
        pid: u32,
        bundle: Option<String>,
        since_unix: u64,
    },
    #[error("I/O: {0}")]
    Io(#[from] std::io::Error),
    #[error("lock state is corrupt: {0}")]
    Corrupt(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OccupancyState {
    pub pid: u32,
    pub bundle: Option<String>,
    pub started_unix: u64,
    pub exe: Option<String>,
}

impl OccupancyState {
    pub fn is_holder_alive(&self) -> bool {
        Path::new(&format!("/proc/{}", self.pid)).exists()
    }
}

pub struct Occupancy {
    dir: PathBuf,
}

impl Occupancy {
    pub fn default_dir() -> PathBuf {
        if let Ok(runtime) = std::env::var("XDG_RUNTIME_DIR") {
            PathBuf::from(runtime).join("ironlab")
        } else {
            std::env::temp_dir().join(format!("ironlab-{}", users_uid()))
        }
    }

    pub fn open() -> std::io::Result<Self> {
        let dir = Self::default_dir();
        fs::create_dir_all(&dir)?;
        Ok(Self { dir })
    }

    pub fn status(&self) -> Result<Option<OccupancyState>, OccupancyError> {
        let path = self.state_path();
        if !path.exists() {
            return Ok(None);
        }
        let mut f = File::open(&path)?;
        let mut buf = String::new();
        f.read_to_string(&mut buf)?;
        if buf.trim().is_empty() {
            return Ok(None);
        }
        let state: OccupancyState =
            serde_json::from_str(&buf).map_err(|e| OccupancyError::Corrupt(e.to_string()))?;
        if !state.is_holder_alive() {
            let _ = fs::remove_file(&path);
            return Ok(None);
        }
        Ok(Some(state))
    }

    /// Try to become the exclusive holder. Fails if another live process holds.
    pub fn claim(&self, bundle: Option<String>) -> Result<OccupancyGuard, OccupancyError> {
        fs::create_dir_all(&self.dir)?;
        let lock = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(self.lock_path())?;

        if !flock_exclusive_nb(&lock)? {
            if let Some(state) = self.status()? {
                return Err(OccupancyError::Occupied {
                    pid: state.pid,
                    bundle: state.bundle,
                    since_unix: state.started_unix,
                });
            }
            // Stale lock file with no live state — steal.
            flock_exclusive_block(&lock)?;
        }

        let state = OccupancyState {
            pid: std::process::id(),
            bundle,
            started_unix: now_unix(),
            exe: std::env::current_exe()
                .ok()
                .map(|p| p.display().to_string()),
        };
        let mut sf = File::create(self.state_path())?;
        sf.write_all(serde_json::to_string_pretty(&state).unwrap().as_bytes())?;
        sf.write_all(b"\n")?;
        Ok(OccupancyGuard {
            _lock: lock,
            dir: self.dir.clone(),
            pid: state.pid,
        })
    }

    fn lock_path(&self) -> PathBuf {
        self.dir.join("occupancy.lock")
    }
    fn state_path(&self) -> PathBuf {
        self.dir.join("occupancy.json")
    }
}

pub struct OccupancyGuard {
    _lock: File,
    dir: PathBuf,
    pid: u32,
}

impl OccupancyGuard {
    pub fn pid(&self) -> u32 {
        self.pid
    }
}

impl Drop for OccupancyGuard {
    fn drop(&mut self) {
        let state = self.dir.join("occupancy.json");
        if let Ok(txt) = fs::read_to_string(&state) {
            if let Ok(s) = serde_json::from_str::<OccupancyState>(&txt) {
                if s.pid == self.pid {
                    let _ = fs::remove_file(&state);
                }
            }
        }
    }
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn users_uid() -> u32 {
    unsafe { libc::geteuid() }
}

fn flock_exclusive_nb(f: &File) -> std::io::Result<bool> {
    use std::os::unix::io::AsRawFd;
    let rc = unsafe { libc::flock(f.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
    if rc == 0 {
        return Ok(true);
    }
    let err = std::io::Error::last_os_error();
    if err.raw_os_error() == Some(libc::EWOULDBLOCK) {
        Ok(false)
    } else {
        Err(err)
    }
}

fn flock_exclusive_block(f: &File) -> std::io::Result<()> {
    use std::os::unix::io::AsRawFd;
    let rc = unsafe { libc::flock(f.as_raw_fd(), libc::LOCK_EX) };
    if rc == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn claim_writes_live_state() {
        // flock is process-wide; a second claim in this process would succeed.
        // Cross-process refusal is covered by `ironlab load` / occupancy_probe.
        let occ = Occupancy {
            dir: std::env::temp_dir().join(format!("ironlab-occ-test-{}", std::process::id())),
        };
        let _ = fs::remove_dir_all(&occ.dir);
        let g1 = occ.claim(Some("hello".into())).unwrap();
        let s = occ.status().unwrap().expect("state after claim");
        assert_eq!(s.pid, std::process::id());
        assert_eq!(s.bundle.as_deref(), Some("hello"));
        drop(g1);
        assert!(occ.status().unwrap().is_none());
        let _ = fs::remove_dir_all(&occ.dir);
    }
}
