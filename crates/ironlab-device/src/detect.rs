//! Sysfs / device-node probes. Distro-agnostic: no package-manager calls.

use std::fs;
use std::path::{Path, PathBuf};

/// Known AMD NPU PCI identities.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NpuKind {
    PhoenixNpu1,
    StrixNpu4,
    HaloNpu5,
    KrackanNpu6,
    Unknown { device: u16, revision: u8 },
}

impl NpuKind {
    pub fn from_pci(device: u16, revision: u8) -> Self {
        match (device, revision) {
            (0x1502, _) => Self::PhoenixNpu1,
            (0x17f0, 0x10) => Self::StrixNpu4,
            (0x17f0, 0x11) => Self::HaloNpu5,
            (0x17f0, 0x20) => Self::KrackanNpu6,
            (dev, rev) => Self::Unknown {
                device: dev,
                revision: rev,
            },
        }
    }

    pub fn label(self) -> String {
        match self {
            Self::PhoenixNpu1 => "NPU1 / Phoenix Point".into(),
            Self::StrixNpu4 => "NPU4 / Strix Point".into(),
            Self::HaloNpu5 => "NPU5 / Strix Halo".into(),
            Self::KrackanNpu6 => "NPU6 / Krackan Point".into(),
            Self::Unknown { device, revision } => {
                format!("unknown AMD NPU (device {device:#06x} rev {revision:#04x})")
            }
        }
    }

    pub fn is_supported(self) -> bool {
        matches!(self, Self::KrackanNpu6)
    }

    /// mlir-aie / IRON device name for this part.
    pub fn iron_device(self) -> Option<&'static str> {
        match self {
            Self::KrackanNpu6 | Self::StrixNpu4 | Self::HaloNpu5 => Some("npu2"),
            Self::PhoenixNpu1 => Some("npu1"),
            Self::Unknown { .. } => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct DetectedNpu {
    pub kind: NpuKind,
    pub bdf: String,
    pub vendor: u16,
    pub device: u16,
    pub revision: u8,
}

#[derive(Debug, Clone)]
pub struct AccelNode {
    pub path: PathBuf,
    pub exists: bool,
}

pub fn scan_npus() -> Vec<DetectedNpu> {
    let mut out = Vec::new();
    let Ok(entries) = fs::read_dir("/sys/bus/pci/devices") else {
        return out;
    };
    for ent in entries.flatten() {
        let dir = ent.path();
        let vendor = read_hex(&dir.join("vendor"));
        let device = read_hex(&dir.join("device"));
        let revision = read_hex(&dir.join("revision")).unwrap_or(0) as u8;
        let (Some(vendor), Some(device)) = (vendor, device) else {
            continue;
        };
        if vendor != 0x1022 {
            continue;
        }
        if device != 0x17f0 && device != 0x1502 {
            continue;
        }
        let bdf = dir
            .file_name()
            .map(|s| s.to_string_lossy().trim_start_matches("0000:").to_string())
            .unwrap_or_default();
        out.push(DetectedNpu {
            kind: NpuKind::from_pci(device as u16, revision),
            bdf,
            vendor: vendor as u16,
            device: device as u16,
            revision,
        });
    }
    out.sort_by(|a, b| a.bdf.cmp(&b.bdf));
    out
}

pub fn accel_node() -> AccelNode {
    let path = PathBuf::from("/dev/accel/accel0");
    AccelNode {
        exists: path.exists(),
        path,
    }
}

pub fn firmware_base() -> &'static Path {
    Path::new("/lib/firmware/amdnpu")
}

pub fn amdxdna_loaded() -> bool {
    fs::read_to_string("/proc/modules")
        .map(|s| s.lines().any(|l| l.starts_with("amdxdna ")))
        .unwrap_or(false)
}

pub fn memlock_unlimited() -> bool {
    // SAFETY: getrlimit is a pure query.
    unsafe {
        let mut lim = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        if libc::getrlimit(libc::RLIMIT_MEMLOCK, &mut lim) != 0 {
            return false;
        }
        lim.rlim_cur == libc::RLIM_INFINITY
    }
}

pub fn memlock_current_kb() -> Option<u64> {
    unsafe {
        let mut lim = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        if libc::getrlimit(libc::RLIMIT_MEMLOCK, &mut lim) != 0 {
            return None;
        }
        if lim.rlim_cur == libc::RLIM_INFINITY {
            None
        } else {
            Some(lim.rlim_cur / 1024)
        }
    }
}

fn read_hex(path: &Path) -> Option<u32> {
    let s = fs::read_to_string(path).ok()?;
    let s = s.trim().trim_start_matches("0x");
    u32::from_str_radix(s, 16).ok()
}

pub fn detect_pkg_manager() -> Option<&'static str> {
    for (bin, name) in [
        ("pacman", "pacman"),
        ("apt-get", "apt"),
        ("dnf", "dnf"),
        ("zypper", "zypper"),
        ("apk", "apk"),
    ] {
        if which(bin) {
            return Some(name);
        }
    }
    None
}

fn which(bin: &str) -> bool {
    std::env::var_os("PATH")
        .map(|p| {
            std::env::split_paths(&p).any(|dir| dir.join(bin).is_file())
        })
        .unwrap_or(false)
}

pub fn xrt_smi_version() -> Option<String> {
    let out = std::process::Command::new("xrt-smi")
        .arg("--version")
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    text.lines()
        .find(|l| l.to_ascii_lowercase().contains("version"))
        .map(|l| l.trim().to_string())
        .or_else(|| {
            let t = text.trim();
            if t.is_empty() {
                None
            } else {
                Some(t.lines().next().unwrap_or(t).to_string())
            }
        })
}
