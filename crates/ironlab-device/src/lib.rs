//! Device layer for the IRON kernel lab.
//!
//! Detects AMD XDNA NPUs, runs doctor checks, holds an exclusive occupancy
//! lock so two clients cannot clobber a loaded design, and optionally loads
//! an xclbin through libxrt_coreutil.

mod detect;
pub mod doctor;
mod occupancy;
mod xrt;

pub use detect::{scan_npus, AccelNode, DetectedNpu, NpuKind};
pub use doctor::{Check, CheckStatus, DoctorReport};
pub use occupancy::{Occupancy, OccupancyError, OccupancyGuard, OccupancyState};
pub use xrt::{XrtDevice, XrtError};

use thiserror::Error;

#[derive(Debug, Error)]
pub enum DeviceError {
    #[error(transparent)]
    Occupancy(#[from] OccupancyError),
    #[error(transparent)]
    Xrt(#[from] XrtError),
    #[error("I/O: {0}")]
    Io(#[from] std::io::Error),
}

/// Krackan Point (NPU6) is the supported programming target today.
pub const SUPPORTED_KIND: NpuKind = NpuKind::KrackanNpu6;
