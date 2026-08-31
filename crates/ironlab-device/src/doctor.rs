//! Distro-agnostic doctor. Fix hints branch on the detected package manager.

use crate::detect::{
    accel_node, amdxdna_loaded, detect_pkg_manager, firmware_base, memlock_current_kb,
    memlock_unlimited, scan_npus, xrt_smi_version, NpuKind,
};
use crate::SUPPORTED_KIND;
use std::fs;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CheckStatus {
    Pass,
    Warn,
    Fail,
}

#[derive(Debug, Clone)]
pub struct Check {
    pub name: String,
    pub status: CheckStatus,
    pub detail: String,
    pub hint: Option<String>,
}

#[derive(Debug, Clone)]
pub struct DoctorReport {
    pub checks: Vec<Check>,
    pub pkg_manager: Option<&'static str>,
}

impl DoctorReport {
    pub fn overall(&self) -> CheckStatus {
        if self.checks.iter().any(|c| c.status == CheckStatus::Fail) {
            CheckStatus::Fail
        } else if self.checks.iter().any(|c| c.status == CheckStatus::Warn) {
            CheckStatus::Warn
        } else {
            CheckStatus::Pass
        }
    }

    pub fn exit_code(&self) -> i32 {
        match self.overall() {
            CheckStatus::Fail => 1,
            CheckStatus::Pass | CheckStatus::Warn => 0,
        }
    }
}

pub fn run() -> DoctorReport {
    let pkg = detect_pkg_manager();
    let mut checks = Vec::new();

    let npus = scan_npus();
    if npus.is_empty() {
        checks.push(Check {
            name: "PCI device".into(),
            status: CheckStatus::Fail,
            detail: "no AMD NPU (PCI 1022:17f0 / 1022:1502) in sysfs".into(),
            hint: Some("check BIOS: IPU/NPU enabled; lspci -nn | grep 1022".into()),
        });
    } else {
        for npu in &npus {
            let supported = npu.kind.is_supported();
            checks.push(Check {
                name: format!("PCI {}", npu.bdf),
                status: if supported {
                    CheckStatus::Pass
                } else {
                    CheckStatus::Warn
                },
                detail: format!(
                    "{} ({:#06x} rev {:#04x}) iron_device={}",
                    npu.kind.label(),
                    npu.device,
                    npu.revision,
                    npu.kind.iron_device().unwrap_or("none")
                ),
                hint: if supported {
                    None
                } else {
                    Some(format!(
                        "ironlab currently programs {}; this part is detected but not a supported target",
                        SUPPORTED_KIND.label()
                    ))
                },
            });
        }
        if !npus.iter().any(|n| n.kind == NpuKind::KrackanNpu6) {
            checks.push(Check {
                name: "supported target".into(),
                status: CheckStatus::Warn,
                detail: format!(
                    "no {} present — kernel compile/load is untested here",
                    SUPPORTED_KIND.label()
                ),
                hint: None,
            });
        }
    }

    let accel = accel_node();
    checks.push(if accel.exists {
        Check {
            name: "device node".into(),
            status: CheckStatus::Pass,
            detail: accel.path.display().to_string(),
            hint: None,
        }
    } else {
        Check {
            name: "device node".into(),
            status: CheckStatus::Fail,
            detail: format!("{} missing", accel.path.display()),
            hint: Some(udev_hint(pkg)),
        }
    });

    let fw = firmware_base();
    if fw.is_dir() {
        let kids: Vec<String> = fs::read_dir(fw)
            .map(|rd| {
                rd.flatten()
                    .filter(|e| e.path().is_dir())
                    .map(|e| e.file_name().to_string_lossy().into_owned())
                    .collect()
            })
            .unwrap_or_default();
        checks.push(Check {
            name: "firmware".into(),
            status: if kids.is_empty() {
                CheckStatus::Warn
            } else {
                CheckStatus::Pass
            },
            detail: format!("{} ({})", fw.display(), kids.join(", ")),
            hint: if kids.is_empty() {
                Some(firmware_hint(pkg))
            } else {
                None
            },
        });
    } else {
        checks.push(Check {
            name: "firmware".into(),
            status: CheckStatus::Fail,
            detail: format!("{} not found", fw.display()),
            hint: Some(firmware_hint(pkg)),
        });
    }

    checks.push(if amdxdna_loaded() {
        Check {
            name: "amdxdna".into(),
            status: CheckStatus::Pass,
            detail: "module loaded".into(),
            hint: None,
        }
    } else {
        Check {
            name: "amdxdna".into(),
            status: CheckStatus::Fail,
            detail: "module not loaded".into(),
            hint: Some("modprobe amdxdna — if that fails, the out-of-tree driver from amd/xdna-driver may be required for your XRT version".into()),
        }
    });

    if memlock_unlimited() {
        checks.push(Check {
            name: "memlock".into(),
            status: CheckStatus::Pass,
            detail: "RLIMIT_MEMLOCK unlimited".into(),
            hint: None,
        });
    } else {
        let kb = memlock_current_kb()
            .map(|k| format!("{k} kB"))
            .unwrap_or_else(|| "unknown".into());
        checks.push(Check {
            name: "memlock".into(),
            status: CheckStatus::Warn,
            detail: format!("ulimit -l is {kb}; XRT DMA needs unlimited"),
            hint: Some(memlock_hint()),
        });
    }

    match xrt_smi_version() {
        Some(v) => checks.push(Check {
            name: "XRT".into(),
            status: CheckStatus::Pass,
            detail: v,
            hint: None,
        }),
        None => checks.push(Check {
            name: "XRT".into(),
            status: CheckStatus::Warn,
            detail: "xrt-smi not on PATH".into(),
            hint: Some(xrt_hint(pkg)),
        }),
    }

    checks.push(Check {
        name: "toolchain pins".into(),
        status: CheckStatus::Pass,
        detail: pins_summary(),
        hint: Some("see toolchain-pins.toml; just fetch-sources checks these revs out".into()),
    });

    DoctorReport {
        checks,
        pkg_manager: pkg,
    }
}

const TOOLCHAIN_PINS: &str = include_str!("../../../toolchain-pins.toml");

fn pins_summary() -> String {
    TOOLCHAIN_PINS
        .lines()
        .filter(|l| {
            let t = l.trim();
            !t.is_empty() && !t.starts_with('#') && t.contains('=')
        })
        .collect::<Vec<_>>()
        .join("; ")
}

fn udev_hint(pkg: Option<&str>) -> String {
    match pkg {
        Some("apt") => "install xrt + amdxdna-dkms (AMD XRT PPA) and add your user to group render".into(),
        Some("pacman") => "install xrt xrt-plugin-amdxdna; gpasswd -a $USER render".into(),
        Some("dnf") => "install xrt / xdna-driver packages for your distro; add user to render".into(),
        _ => "need /dev/accel/accel0 from amdxdna; user in render group; matching XRT userspace".into(),
    }
}

fn firmware_hint(pkg: Option<&str>) -> String {
    match pkg {
        Some("apt") => "linux-firmware or the NPU blob named in amd/xdna-driver tools/info.json".into(),
        Some("pacman") => "linux-firmware-other, or npu.dev.sbin for the out-of-tree driver".into(),
        _ => "firmware lives under /lib/firmware/amdnpu/<pci>/. Match the driver protocol (in-tree vs out-of-tree).".into(),
    }
}

fn memlock_hint() -> String {
    "set DefaultLimitMEMLOCK=infinity in systemd (system.conf or a user drop-in), then re-login. Without it xclbin load fails with EPERM.".into()
}

fn xrt_hint(pkg: Option<&str>) -> String {
    match pkg {
        Some("apt") => "AMD XRT PPA: libxrt-npu2 / xrt packages, then source /opt/xilinx/xrt/setup.sh if present".into(),
        Some("pacman") => "xrt + xrt-plugin-amdxdna (must version-match the amdxdna module)".into(),
        _ => "install XRT userspace matching the amdxdna driver. See https://github.com/Xilinx/XRT".into(),
    }
}
